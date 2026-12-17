"""R3: split-specific draft generation, pinned G/V collection and one locked evaluation."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import urllib.request
from pathlib import Path

import numpy as np

from ..core.ltt import PRIMARY_EPSILON, accept, clopper_pearson_upper
from ..core.stats import bootstrap_indices, mean_diff_ci
from ..providers.api_client import (
    Client,
    api_key,
    call_key,
    make_jobs,
    model_dirname,
    request_body,
    response_text,
    returned_reasoning,
    top_logprobs,
    total_spend,
)
from ..tasks.answers import disagreement_label, is_correct, parse_answer, task_prompt, yes_no_log_odds
from . import r3_p4
from .fidelity import fidelity_report
from .prediction import compare, observe, predict
from .r3_runtime import MODEL_SPEC, model_spec
from .r3_sample import digest, prepare, question_hash, read_json, write_json
from .settings import training_free_score

CONFIG = Path("configs/advisor-revision/r3.json")
BATCH = 48


def checked_json(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return read_json(path)


def manifest_of(run):
    manifest = checked_json(run / "manifest.json", read_json(run / "manifest-lock.json")["sha256"])
    if digest(CONFIG) != manifest["config_sha256"]:
        raise ValueError("Frozen R3 configuration has changed")
    if "draft_revision" in manifest and manifest["draft_revision"] != model_spec()["revision"]:
        raise ValueError("Frozen R3 draft revision differs from the installed bundle")
    if "draft_snapshot_sha256" in manifest and manifest["draft_snapshot_sha256"] != digest(MODEL_SPEC):
        raise ValueError("Frozen R3 draft snapshot checksums differ from the installed bundle")
    for split, n in (("cal", 200), ("test", 2000)):
        if len(manifest["splits"][split]) != n:
            raise ValueError(f"Wrong {split} size")
    entries = manifest["splits"]["cal"] + manifest["splits"]["test"]
    if any(len({row[k] for row in entries}) != len(entries) for k in ("id", "question_sha256")):
        raise ValueError("Duplicate ID or question text in manifest")
    return manifest


def prediction_lock(run):
    path = run / "predictions.json"
    if not path.exists() or not (run / "prediction-lock.json").exists():
        raise ValueError("TEST requires the CAL prediction and its SHA-256")
    record = checked_json(path, read_json(run / "prediction-lock.json")["sha256"])
    if record["manifest_sha256"] != digest(run / "manifest.json"):
        raise ValueError("CAL prediction belongs to a different sample")
    if set(record["teachers"]) != set(read_json(CONFIG)["models"]):
        raise ValueError("CAL prediction does not cover all five teachers")
    manifest = read_json(run / "manifest.json")
    if "p4" in manifest:
        secondary = record.get("p4", {})
        if (
            secondary.get("scorers_sha256") != manifest["p4"]["scorers_sha256"]
            or secondary.get("proposal_sha256") != manifest["p4"]["proposal_sha256"]
            or set(secondary.get("thresholds", {})) != set(record["teachers"])
            or any(
                t is not None and (not math.isfinite(t) or not 0 <= t <= 1) for t in secondary["thresholds"].values()
            )
        ):
            raise ValueError("TEST requires locked P4 CAL thresholds for all five teachers")
    elif "p4" in record:
        raise ValueError("P4 requires approval in the frozen sample manifest")
    return record


def inputs_of(run, manifest, split):
    if split == "test":
        prediction_lock(run)
    rows = checked_json(run / "inputs" / f"{split}.json", manifest["input_sha256"][split])
    entries = [{"id": r["id"], "question_sha256": question_hash(r["question"])} for r in rows]
    if entries != manifest["splits"][split]:
        raise ValueError(f"{split} input IDs or text differ from frozen manifest")
    return rows


def draft(run, manifest, split):
    from ..api_cost.local_stage import INITIAL_BATCH, ApiCostLocalConfig, ApiCostLocalPipeline, generate_batched
    from ..core.verifier import hidden_mean_batch
    from ..providers.local.models import DecodeConfig

    rows = inputs_of(run, manifest, split)
    dest = run / "drafts" / split
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint_files = [dest / f"{i:04d}.json" for i in range(0, len(rows), BATCH)]
    use_p4 = "p4" in manifest
    p4_files = {}
    if (dest / "receipt.json").exists():
        draft_rows(run, manifest, split)
        return
    pipeline = None
    input_hash = manifest["input_sha256"][split]
    for start, path in zip(range(0, len(rows), BATCH), checkpoint_files):
        batch = rows[start : start + BATCH]
        ids = [r["id"] for r in batch]
        p4_path = dest / f"p4_{start:04d}.json"
        if path.exists():
            saved = read_json(path)
            if (
                saved["input_sha256"] != input_hash
                or [r["id"] for r in saved["rows"]] != ids
                or not math.isfinite(saved["seconds"])
                or saved["seconds"] <= 0
            ):
                raise ValueError(f"Draft checkpoint input mismatch: {path}")
        p4_ready = use_p4 and p4_path.exists()
        if p4_ready:
            r3_p4.read_batch(p4_path, ids, input_hash)
            p4_files[p4_path.name] = digest(p4_path)
        if path.exists() and (not use_p4 or p4_ready):
            continue
        if pipeline is None:
            import torch

            if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 16 * 1024**3:
                raise ValueError("R3 requires CUDA with sufficient VRAM for the original FP16 7B draft")
            pipeline = ApiCostLocalPipeline(
                ApiCostLocalConfig(out_dir=str(dest), datasets=["gsm8k"], revision=model_spec()["revision"])
            )
            pipeline.load_model()
        prompts = [pipeline.prompt_ids(task_prompt("gsm8k", r["question"])) for r in batch]
        if not path.exists():
            decode = DecodeConfig(pipeline.stop_ids, pipeline.cfg.max_new_tokens["gsm8k"])
            (results, batch_size), seconds = pipeline.timed_seconds(
                lambda: generate_batched(
                    pipeline.tok, pipeline.mod, prompts, INITIAL_BATCH["greedy"]["gsm8k"], decode, pipeline.run.log
                )
            )
            if len(results) != len(ids):
                raise ValueError("Incomplete draft batch")
            outputs = [
                {"id": ident, "text": pipeline.tok.decode(tokens, skip_special_tokens=True), "trunc": bool(truncated)}
                for ident, (tokens, _, truncated) in zip(ids, results)
            ]
            write_json(
                path,
                {
                    "input_sha256": input_hash,
                    "seconds": seconds,
                    "batch_size": batch_size,
                    "rows": outputs,
                },
            )
        if use_p4 and not p4_ready:
            (features, _), seconds = pipeline.timed_seconds(
                lambda: hidden_mean_batch(pipeline.mod, prompts, INITIAL_BATCH["hidden"], pipeline.run.log)
            )
            r3_p4.write_batch(p4_path, ids, features, seconds, input_hash)
            p4_files[p4_path.name] = digest(p4_path)
    write_json(
        dest / "receipt.json",
        {
            "input_sha256": manifest["input_sha256"][split],
            "manifest_sha256": digest(run / "manifest.json"),
            "files": {p.name: digest(p) for p in checkpoint_files},
            "environment_sha256": digest(dest / "env_C1.json"),
            **({"p4_files": p4_files} if use_p4 else {}),
        },
    )
    draft_rows(run, manifest, split)


def draft_rows(run, manifest, split):
    rows = inputs_of(run, manifest, split)
    dest = run / "drafts" / split
    receipt = read_json(dest / "receipt.json")
    if receipt["input_sha256"] != manifest["input_sha256"][split] or receipt["manifest_sha256"] != digest(
        run / "manifest.json"
    ):
        raise ValueError("Draft receipt belongs to different inputs")
    environment = checked_json(dest / "env_C1.json", receipt["environment_sha256"])
    if "draft_revision" in manifest and environment.get("revision") != manifest["draft_revision"]:
        raise ValueError("Draft checkpoint model revision differs from the frozen sample manifest")
    outputs, seconds = [], 0.0
    for name, sha in sorted(receipt["files"].items()):
        batch = checked_json(dest / name, sha)
        outputs.extend(batch["rows"])
        seconds += batch["seconds"]
    if not math.isfinite(seconds) or seconds <= 0 or [r["id"] for r in outputs] != [r["id"] for r in rows]:
        raise ValueError("Draft checkpoint is incomplete or has invalid timing")
    if "p4" in manifest:
        r3_p4.read_features(run, manifest, split, BATCH)
    return [
        r | d | {"qid": i, "prompt": task_prompt("gsm8k", r["question"])} for i, (r, d) in enumerate(zip(rows, outputs))
    ], seconds


def repair_cache_tail(path):
    if path.exists() and (content := path.read_bytes()) and not content.endswith(b"\n"):
        tail = content.split(b"\n")[-1]
        try:
            json.loads(tail)
        except ValueError:
            path.with_suffix(".interrupted").write_bytes(tail)
            with path.open("r+b") as target:
                target.truncate(len(content) - len(tail))
        else:
            with path.open("ab") as target:
                target.write(b"\n")


def key_budget(base, key):
    request = urllib.request.Request(base + "/key", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=20) as result:
        data = json.load(result)["data"]
    return data["limit"], data["limit_remaining"]


def budget_lock(run, cap):
    path = run / "budget.json"
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("Use the owner-approved positive finite spend cap")
    if path.exists():
        if read_json(path)["cap_usd"] != cap:
            raise ValueError("The R3 spend cap differs from the approved run budget")
    else:
        write_json(path, {"cap_usd": cap})


def collect(run, manifest, split, cap):
    rows, _ = draft_rows(run, manifest, split)
    config = read_json(CONFIG)
    budget_lock(run, cap)
    jobs = []
    for model in config["models"].values():
        model_id = model["id"]
        for call in ("G", "V"):
            repair_cache_tail(run / "api" / model_dirname(model_id) / f"gsm8k_{split}_{call}.jsonl")
        jobs.extend(make_jobs(str(run), model_id, "gsm8k", split, rows, ["G", "V"], model["no_think"]))
    if not jobs:
        print(f"{split}: all planned calls already cached")
        return
    spent = sum(total_spend(str(run)).values())
    client = Client(config["api_base"], api_key(), config, cap, spent)
    limit, remaining = key_budget(config["api_base"], client.key)
    if limit != cap or not isinstance(remaining, (int, float)) or remaining <= 0:
        raise ValueError("Use an owner-provided dedicated OpenRouter key with the same R3 spending limit")
    client.run(jobs)
    if client.abort or client.capped or client.failed:
        raise RuntimeError(
            f"R3 collection incomplete. {client.n_ok} saved, {len(client.failed)} failed, "
            f"spend cap reached={client.capped}, provider abort={bool(client.abort)}."
        )
    print(f"{split}: {client.n_ok} new calls; cumulative tracked spend USD {client.spent:.6f}", flush=True)


def api_records(run, split, model, call, rows, client):
    path = run / "api" / model_dirname(model["id"]) / f"gsm8k_{split}_{call}.jsonl"
    records = [json.loads(line) for line in path.open()]
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError(f"Incomplete or duplicate cache records: {path}")
    # Build the request from the one shared draft, exactly as in collection.
    ordered = []
    for row in rows:
        record = by_id[row["id"]]
        expected_key = call_key(model["id"], "gsm8k", split, call, row["qid"])
        request = request_body(model["id"], call, "gsm8k", row, model["no_think"])
        if record["key"] != expected_key or record["request"] != client.pin_provider(request):
            raise ValueError(f"Cache request mismatch: {path}, {row['id']}")
        provider = client.config["prices"][model["id"]]["provider"]
        if record["provider"] != provider or record["provider_model"] != model["id"]:
            raise ValueError(f"Unexpected provider or model: {path}, {row['id']}")
        usage = record["usage"]
        if (
            not usage
            or returned_reasoning(record["response"])
            or any(not isinstance(usage.get(k), int) or usage[k] <= 0 for k in ("prompt_tokens", "completion_tokens"))
        ):
            raise ValueError(f"Invalid usage or unexpected reasoning: {path}, {row['id']}")
        ordered.append(record)
    return ordered, path


def settings_for(run, manifest, split):
    config = read_json(CONFIG)
    client = Client(config["api_base"], "", config, 0)
    rows, seconds = draft_rows(run, manifest, split)
    draft_answers = [parse_answer("gsm8k", r["text"]) for r in rows]
    n = len(rows)
    small = seconds / n * config["RENT_USD_PER_HOUR"] / 3600
    settings = {}
    paths = [run / "drafts" / split / "receipt.json"]
    for label, model in config["models"].items():
        gen, gen_path = api_records(run, split, model, "G", rows, client)
        ver, ver_path = api_records(run, split, model, "V", rows, client)
        paths.extend((gen_path, ver_path))
        answers = [parse_answer("gsm8k", response_text(r)) for r in gen]
        odds = [yes_no_log_odds(top_logprobs(r)) for r in ver]
        scores = training_free_score(np.array([v for v, _ in odds]))
        # The registered V5 rule always rejects when both Yes and No are missing.
        scores[[kind == "neither" for _, kind in odds]] = -np.inf
        settings[label] = {
            "n": n,
            "model": model["id"],
            "D": np.array([disagreement_label("gsm8k", a, b) for a, b in zip(draft_answers, answers)]),
            "Zs": np.array([is_correct("gsm8k", a, r["gold"]) for a, r in zip(draft_answers, rows)]),
            "Zl": np.array([is_correct("gsm8k", a, r["gold"]) for a, r in zip(answers, rows)]),
            "small_unparsed": np.array([a is None for a in draft_answers]),
            "large_unparsed": np.array([a is None for a in answers]),
            "score": scores,
            "missing_v5": sum(kind == "neither" for _, kind in odds),
            "small_truncated": sum(r["trunc"] for r in rows),
            "large_truncated": sum(r["response"]["choices"][0].get("finish_reason") == "length" for r in gen),
            "cost_basis": "Study 2 pinned list prices and timed greedy GPU cost at USD 0.09/hour",
            "cost": {
                "small": np.full(n, small),
                "large": np.array([client.list_price_usd(model["id"], r["usage"]) for r in gen]),
                "verify": np.array([client.list_price_usd(model["id"], r["usage"]) for r in ver]),
            },
        }
    return settings, {str(p.relative_to(run)): digest(p) for p in paths}


def calibrate(run, manifest):
    path = run / "predictions.json"
    lock = run / "prediction-lock.json"
    if path.exists() and not lock.exists():
        saved = read_json(path)
        if saved["manifest_sha256"] != digest(run / "manifest.json"):
            raise ValueError("Unsealed CAL prediction belongs to a different sample")
        verify_hashes(run, saved["cal_sha256"])
        write_json(lock, {"sha256": digest(path)})
    if lock.exists():
        prediction_lock(run)
        return
    settings, hashes = settings_for(run, manifest, "cal")
    prediction = {
        "manifest_sha256": digest(run / "manifest.json"),
        "cal_sha256": hashes,
        "teachers": {label: predict(s, PRIMARY_EPSILON, s["n"]) for label, s in settings.items()},
    }
    if "p4" in manifest:
        hidden, seconds = r3_p4.read_features(run, manifest, "cal", BATCH)
        artifact = p4_scorers(run, manifest)
        prediction["p4"] = manifest["p4"] | {
            "thresholds": r3_p4.calibrate(hidden, artifact, settings),
            "cal_router_gpu_seconds": seconds,
        }
        hashes[r3_p4.SCORERS] = manifest["p4"]["scorers_sha256"]
    write_json(path, prediction)
    write_json(lock, {"sha256": digest(path)})


def p4_scorers(run, manifest):
    path = run / r3_p4.SCORERS
    if digest(path) != manifest["p4"]["scorers_sha256"]:
        raise ValueError("Historical P4 scorer hash mismatch")
    return r3_p4.validate_scorers(path, CONFIG)


def evaluate(run, manifest):
    dest = run / "report.json"
    if dest.exists():
        if not (run / "report-lock.json").exists():
            saved = read_json(dest)
            if saved["prediction_sha256"] != digest(run / "predictions.json"):
                raise ValueError("Unsealed report belongs to a different CAL prediction")
            verify_hashes(run, saved["test_sha256"])
            write_json(run / "report-lock.json", {"sha256": digest(dest)})
        return verify(run, manifest)
    locked = prediction_lock(run)
    verify_hashes(run, locked["cal_sha256"])
    settings, hashes = settings_for(run, manifest, "test")
    use_p4 = "p4" in locked
    if use_p4:
        hidden, router_seconds = r3_p4.read_features(run, manifest, "test", BATCH)
        artifact = p4_scorers(run, manifest)
        router_cost = router_seconds * read_json(CONFIG)["RENT_USD_PER_HOUR"] / (3600 * len(hidden))
    teachers = {}
    resamples = bootstrap_indices(next(iter(settings.values()))["n"])
    for label, setting in settings.items():
        prediction = locked["teachers"][label]
        threshold = prediction["t_hat"]
        accepted = accept(setting["score"], threshold)
        costs = setting["cost"]
        savings = mean_diff_ci(accepted * costs["large"], costs["small"] + costs["verify"], resamples, costs["large"])
        observation = observe(setting, threshold)
        comparison = compare(prediction, observation, [])
        comparison["sign_agreement"] = bool(
            np.sign(prediction["saving_percent"]) == np.sign(observation["saving_percent"])
        )
        fidelity = fidelity_report(
            accepted, setting["Zl"], setting["Zs"], setting["D"], setting["small_unparsed"], setting["large_unparsed"]
        )
        fidelity["audit_missing_parses"]["note"] = "A missing parse is scored as disagreement. Routing uses V5."
        k = int((accepted * setting["D"]).sum())
        if not accepted.any():
            fidelity["disagreement_given_acceptance"] = None
        teachers[label] = {
            "model": setting["model"],
            "prediction": prediction,
            "observation": observation,
            "comparison": comparison,
            "observed_saving_percent_95_ci": [100 * x for x in savings[1:]],
            "fidelity": fidelity,
            "accepted_disagreements": k,
            "risk_90_upper": float(clopper_pearson_upper(k, setting["n"])),
            "fidelity_pass": fidelity["bound_holds"] and fidelity["bound_EAD"] <= PRIMARY_EPSILON,
            "margin_pass": comparison["absolute_error_percentage_points"] < 2.0,
            "missing_v5": setting["missing_v5"],
            "small_truncated": setting["small_truncated"],
            "large_truncated": setting["large_truncated"],
        }
        if use_p4:
            secondary = r3_p4.paired(
                setting,
                accepted,
                r3_p4.scores(hidden, artifact, label),
                locked["p4"]["thresholds"][label],
                router_cost,
                resamples,
            )
            secondary["both_meet_fidelity_target"] = teachers[label]["fidelity_pass"] and secondary["p4_fidelity_pass"]
            teachers[label]["p4"] = secondary
    registered_pass = all(t["margin_pass"] and t["comparison"]["sign_agreement"] for t in teachers.values())
    fidelity_pass = all(t["fidelity_pass"] for t in teachers.values())
    write_json(
        dest,
        {
            "prediction_sha256": digest(run / "predictions.json"),
            "test_sha256": hashes,
            "teachers": teachers,
            "registered_sign_and_margin_pass": registered_pass,
            "fidelity_pass": fidelity_pass,
            "all_frozen_criteria_met": registered_pass and fidelity_pass,
            "openrouter_reported_usd": sum(total_spend(str(run), "usd_reported").values()),
            **({"p4_test_router_gpu_seconds": router_seconds} if use_p4 else {}),
        },
    )
    write_json(run / "report-lock.json", {"sha256": digest(dest)})
    return verify(run, manifest)


def verify_hashes(run, hashes):
    for path, checksum in hashes.items():
        if digest(run / path) != checksum:
            raise ValueError(f"Changed run artifact: {path}")


def verify(run, manifest):
    locked = prediction_lock(run)
    report = checked_json(run / "report.json", read_json(run / "report-lock.json")["sha256"])
    if report["prediction_sha256"] != digest(run / "predictions.json"):
        raise ValueError("Report CAL prediction hash mismatched")
    verify_hashes(run, locked["cal_sha256"])
    verify_hashes(run, report["test_sha256"])
    for split in ("cal", "test"):
        draft_rows(run, manifest, split)
    return report


def report_text(report):
    verdict = "passed" if report["all_frozen_criteria_met"] else "failed"
    precision = "met" if report["registered_sign_and_margin_pass"] else "missed"
    fidelity = "met" if report["fidelity_pass"] else "missed"
    with_p4 = "p4_test_router_gpu_seconds" in report
    header = "| Teacher | Predicted | Observed saving (95% CI) | Error (pp) | Same sign | TEST risk | Accuracy loss |"
    separator = "| --- | ---: | ---: | ---: | :---: | ---: | ---: |"
    if with_p4:
        header += (
            " VtE saving vs P4 (pp of direct cost, 95% CI) | P4 TEST risk | P4 accuracy loss | Both meet fidelity |"
        )
        separator += " ---: | ---: | ---: | :---: |"
    lines = [
        "# R3 prospective GSM8K result",
        "",
        f"R3 {verdict} the full frozen criteria. It {precision} the all-teacher sign and margin rule "
        f"and {fidelity} the fidelity criteria.",
        "",
        header,
        separator,
    ]
    for teacher, row in report["teachers"].items():
        result = row["comparison"]
        lo, hi = row["observed_saving_percent_95_ci"]
        sign = "Yes" if result["sign_agreement"] else "No"
        risk = row["fidelity"]["bound_EAD"]
        loss = row["fidelity"]["delta_accuracy_loss"]
        line = (
            f"| {teacher} {row['model']} | {result['predicted_saving_percent']:+.2f}% | "
            f"{result['observed_saving_percent']:+.2f}% [{lo:+.2f}, {hi:+.2f}] | "
            f"{result['error_percentage_points']:+.2f} | {sign} | "
            f"{100 * risk:.2f}% ({row['accepted_disagreements']}/{row['fidelity']['n']}) | {100 * loss:+.2f} pp |"
        )
        if with_p4:
            p4 = row["p4"]
            p4_lo, p4_hi = p4["p4_minus_vte_pp_of_direct_cost_ci95"]
            both = "Yes" if p4["both_meet_fidelity_target"] else "No"
            line += (
                f" {p4['p4_minus_vte_pp_of_direct_cost']:+.2f} [{p4_lo:+.2f}, {p4_hi:+.2f}] | "
                f"{100 * p4['p4_risk']:.2f}% | {100 * p4['p4_accuracy_loss']:+.2f} pp | {both} |"
            )
        lines.append(line)
    lines += [
        "",
        "Primary savings compare with direct teacher generation. Intervals use 1,000 paired TEST row resamples "
        "with each CAL threshold held fixed. The five teachers share the same questions and local drafts.",
        "",
        "R1 found no local latency case against direct teacher in its timed DEV pilot. R2 measured live API "
        "latencies on previously used GSM8K CAL questions. R3 tests whether CAL predicts direct-teacher cost "
        "savings on an untouched GSM8K sample.",
        "",
        "The advisor’s requirement for two independent wins over the best eligible rival at comparable fidelity "
        "still needs independent evidence.",
    ]
    if with_p4:
        lines += [
            "",
            "Positive savings against P4 favor VtE. The secondary comparison reports paired differences "
            "with uncertainty and a common fidelity target. It has no rival-win margin.",
        ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "draft", "collect", "calibrate", "lock-check", "evaluate", "verify", "draft-check")
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("cal", "test"))
    parser.add_argument("--cap", type=float)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--train-arrow", type=Path)
    parser.add_argument("--official-test-arrow", type=Path)
    parser.add_argument(
        "--p4-scorers", type=Path, help="Historical DEV scorers for the separately approved P4 comparison"
    )
    args = parser.parse_args()
    run = args.run
    if args.stage == "prepare":
        if not all((args.approval, args.train_arrow, args.official_test_arrow)):
            parser.error("prepare requires approval and both cached Arrow paths")
        print(json.dumps(prepare(run, args.train_arrow, args.official_test_arrow, args.approval, args.p4_scorers)))
        return
    if args.stage in ("draft", "draft-check", "collect") and not args.split:
        parser.error("this stage requires --split")
    if args.stage == "collect" and args.cap is None:
        parser.error("collect requires the approved --cap")
    with (run / ".r3-stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = manifest_of(run)
        if args.stage == "collect":
            collect(run, manifest, args.split, args.cap)
        elif args.stage == "draft-check":
            rows, seconds = draft_rows(run, manifest, args.split)
            summary = {"rows": len(rows), "gpu_seconds": seconds}
            if "p4" in manifest:
                _, summary["p4_router_gpu_seconds"] = r3_p4.read_features(run, manifest, args.split, BATCH)
            print(json.dumps(summary))
        elif args.stage == "draft":
            draft(run, manifest, args.split)
        elif args.stage == "calibrate":
            calibrate(run, manifest)
        elif args.stage == "lock-check":
            record = prediction_lock(run)
            verify_hashes(run, record["cal_sha256"])
            draft_rows(run, manifest, "cal")
            print(json.dumps({"sha256": digest(run / "predictions.json"), "p4": "p4" in record}))
        elif args.stage == "evaluate":
            print(report_text(evaluate(run, manifest)))
        else:
            report = verify(run, manifest)
            print(f"Verified R3 artifacts for all {len(report['teachers'])} teachers")


if __name__ == "__main__":
    main()
