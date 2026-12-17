"""Study 2 API stages (Study 2 SPEC 5.2, 5.6-5.10): smoke, DEV/CAL + prediction file, TEST, L5.

Order enforced by the code: DEV/CAL calls -> ``predictions_C.json`` written and hashed -> TEST calls
(refused without the hashed file) -> L5 chosen from that hash -> L5 DEV/CAL -> ``predictions_C_L5.json``
-> L5 TEST.
"""

from __future__ import annotations

import json
import os
import shutil
import sys

from ..core.ltt import PRIMARY_EPSILON
from ..core.regime import api_regime_prediction
from ..providers.api_client import (
    CALLS,
    PROBE_TIMEOUT_S,
    PROBE_TRIES,
    Client,
    api_key,
    append_status,
    check_config,
    dump_json,
    execute,
    frozen_config,
    load_json,
    make_jobs,
    now,
    request_body,
    response_text,
    returned_reasoning,
    stop,
    total_spend,
)
from ..registration.prediction_files import prediction_record, require_prediction_file, write_prediction_file
from ..tasks.answers import DATASETS, MATH_SUFFIX, yes_no_log_odds
from .methods import api_cost_scores, fit_api_cost_scorers, logprob_availability
from .setting import load_setting, read_small_outputs

REPEAT_N = 100  # check C9: G repeated on DEV[0:100]
C10_MIN_SHARE = 0.98
MIN_L5_CANDIDATES = 3
TOY_ROW = {
    "prompt": "What is 2+3?" + MATH_SUFFIX,
    "text": "2 + 3 = 5. The answer is \\boxed{5}.",
    "short_prompt": "What is 2+3?\nGive only the final answer within \\boxed{}, with no explanation.",
}


# ---------------------------------------------------------------- smoke (SPEC 5.2; <= 60 calls)
def probe_model(client: Client, model: str, no_think: bool) -> dict:
    """Two calls: a 1-token V reply with top logprobs, and a short G reply (reasoning check).

    ``ok`` requires >= 5 top logprobs, ``usage`` and ``usage.cost`` in both replies, and no reasoning.
    """
    result = {"model": model, "no_think": no_think}
    print(f"  probing {model} ({(client.config['prices'].get(model) or {}).get('provider_tag')}) ...", flush=True)
    verify, latency = client.call(
        {"call": "V", "body": request_body(model, "V", "gsm8k", TOY_ROW, no_think)}, PROBE_TIMEOUT_S, PROBE_TRIES
    )
    if verify is None:
        return result | {"ok": False, "reason": f"V call failed: {latency}"}
    tops = []
    if verify.get("choices"):
        content = (((verify.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or [{}])[0]
        tops = [(t["token"], t["logprob"]) for t in content.get("top_logprobs", [])]
    client.spent += client.spend_usd(model, verify)[0]
    gen, latency2 = client.call(
        {"call": "G", "body": dict(request_body(model, "G", "gsm8k", TOY_ROW, no_think), max_tokens=64)},
        PROBE_TIMEOUT_S,
        PROBE_TRIES,
    )
    if gen is None:
        return result | {"ok": False, "reason": f"G call failed: {latency2}"}
    client.spent += client.spend_usd(model, gen)[0]
    tag = (client.config["prices"].get(model) or {}).get("provider_tag")
    result.update(
        provider_model=verify.get("model"),
        provider=verify.get("provider"),
        provider_tag=tag,
        n_top=len(tops),
        yes_no=yes_no_log_odds(tops)[1] if tops else "none",
        usage=bool(verify.get("usage")) and bool(gen.get("usage")),
        cost_reported=client.spend_usd(model, verify)[2] is not None and client.spend_usd(model, gen)[2] is not None,
        thinking=returned_reasoning(gen) or returned_reasoning(verify),
        g_text=response_text({"response": gen})[:120],
    )
    result["ok"] = result["n_top"] >= 5 and result["usage"] and result["cost_reported"] and not result["thinking"]
    result["reason"] = (
        ""
        if result["ok"]
        else (
            f"n_top {result['n_top']}, usage {result['usage']}, usage.cost {result['cost_reported']}, "
            f"thinking/reasoning {result['thinking']}"
        )
    )
    return result


def smoke(run_dir: str, smoke_dir: str | None, config_path: str, models_only: bool) -> None:
    """API smoke test: probe L1-L4 (+ L4 fallbacks) and every L5 candidate, write models_resolved.json.

    Without ``models_only`` it also runs a tiny pipeline (GSM8K, L1, 4 questions per set) on the GPU
    smoke outputs in ``smoke_dir``: DEV/CAL calls, prediction file, guard, TEST calls.
    """
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(f"{run_dir}/predictions_C.json"):
        stop("API SMOKE FAIL: predictions_C.json already exists: models are frozen; the smoke test cannot change them.")
    config = json.load(open(config_path))
    models = config["models"]
    check_config(
        config, [models[k]["id"] for k in ("L1", "L2", "L3", "L4")] + config["L4_fallbacks"] + config["L5_candidates"]
    )
    client = Client(os.environ.get("API_BASE", config["api_base"]), api_key(), config, 1e9, 0.0, 1)
    n_calls = 0
    results = {}
    for role in ("L1", "L2", "L3"):
        results[role] = probe_model(client, models[role]["id"], False)
        n_calls += 2
        print(f"  {role} {results[role]}", flush=True)
        if client.abort:
            stop(f"API SMOKE FAIL: {client.abort}")
    chain = [(models["L4"]["id"], bool(models["L4"].get("no_think")))] + [(m, False) for m in config["L4_fallbacks"]]
    for model, no_think in chain:
        results["L4"] = probe_model(client, model, no_think)
        n_calls += 2
        print(f"  L4 try {results['L4']}", flush=True)
        if results["L4"]["ok"]:
            break
    used = {results[k]["model"] for k in ("L1", "L2", "L3", "L4")}
    candidates = []
    for model in config["L5_candidates"]:
        if model in used:
            print(f"  L5 candidate {model} skipped: it is one of L1-L4")
            continue
        r = probe_model(client, model, False)
        n_calls += 2
        print(f"  L5 candidate {r}", flush=True)
        results[f"L5:{model}"] = r
        if r["ok"]:
            candidates.append(model)
    bad = [k for k in ("L1", "L2", "L3", "L4") if not results[k]["ok"]]
    resolved = {
        "time": now(),
        "models": {
            k: {
                "id": results[k]["model"],
                "no_think": results[k]["no_think"],
                "provider_model": results[k].get("provider_model"),
                "provider": results[k].get("provider"),
                "provider_tag": results[k].get("provider_tag"),
            }
            for k in ("L1", "L2", "L3", "L4")
        },
        "L5_candidates_passed": candidates,
        "probe": results,
        "calls": n_calls,
        "spend_usd": client.spent,
    }
    if bad:
        print(
            f"API SMOKE FAIL: model(s) {bad} failed the availability / logprob / thinking check: "
            f"{[results[k]['reason'] for k in bad]}"
        )
        sys.exit(1)
    if len(candidates) < MIN_L5_CANDIDATES:
        print(
            f"API SMOKE FAIL: only {len(candidates)} L5 candidates passed (need >= 3, SPEC 5.7): "
            "add candidates to config_C.json"
        )
        sys.exit(1)
    dump_json(resolved, f"{run_dir}/models_resolved.json")
    print(
        f"  models resolved -> {run_dir}/models_resolved.json: L1-L4 "
        f"{[resolved['models'][k]['id'] for k in resolved['models']]}; L5 candidates {candidates}"
    )
    if models_only:  # availability / logprob part only (runs before any GPU output exists)
        assert n_calls <= 30, n_calls
        print(f"API models-only smoke calls: {n_calls} (limit 30); spend {client.spent:.4f} USD")
        print("API SMOKE PASS")
        return
    if smoke_dir and os.path.exists(f"{smoke_dir}/small/gsm8k_dev.jsonl"):
        os.makedirs(smoke_dir, exist_ok=True)
        shutil.copy(f"{run_dir}/models_resolved.json", f"{smoke_dir}/models_resolved.json")
        smoke_config = frozen_config(smoke_dir, config_path)
        l1 = resolved["models"]["L1"]["id"]
        jobs = []
        for split in ("dev", "cal"):  # same order as the real run: DEV/CAL -> prediction file -> guard -> TEST
            rows, _ = read_small_outputs(smoke_dir, "gsm8k", split, "SMOKE-DEVCAL")
            jobs += make_jobs(
                smoke_dir, l1, "gsm8k", split, rows[:4], CALLS + (["Grep"] if split == "dev" else []), False, 2
            )
        n_calls += len(jobs)
        execute(smoke_dir, smoke_config, jobs, "pipeline smoke DEV/CAL (GSM8K, L1, 4 per set)")
        if not prediction_record(f"{smoke_dir}/STATUS.txt", "predictions_C")[0]:
            write_predictions(smoke_dir, {"L1": resolved["models"]["L1"]}, ["gsm8k"], "predictions_C", n_max=4)
        require_prediction_file(f"{smoke_dir}/predictions_C.json", f"{smoke_dir}/STATUS.txt", "predictions_C")
        rows, _ = read_small_outputs(smoke_dir, "gsm8k", "test", "SMOKE-TEST")
        jobs = make_jobs(smoke_dir, l1, "gsm8k", "test", rows[:4], CALLS, False)
        n_calls += len(jobs)
        execute(smoke_dir, smoke_config, jobs, "pipeline smoke TEST (GSM8K, L1, 4)")
        print("  pipeline smoke: DEV/CAL calls, prediction file written and hashed, guard OK, TEST calls")
    else:
        print(f"  pipeline smoke skipped: {smoke_dir}/small/gsm8k_dev.jsonl not found (run the GPU smoke C1 first)")
    total = (
        client.spent + sum(total_spend(smoke_dir).values())
        if smoke_dir and os.path.exists(f"{smoke_dir}/api")
        else client.spent
    )
    print(f"API smoke calls: {n_calls} (limit 60); spend {total:.4f} USD")
    print("API SMOKE PASS")


# ---------------------------------------------------------------- prediction file (SPEC 5.9)
def write_predictions(run_dir: str, models: dict, datasets: list[str], name: str, n_max: int | None = None) -> str:
    """Fit C2 scorers on DEV and predict every setting from CAL only; write and hash ``<name>.json``."""
    payload = {"spec": "SPEC 5.9", "settings": {}, "models": models, "eps": PRIMARY_EPSILON}
    for role, model in models.items():
        for dataset in datasets:
            dev = load_setting(run_dir, model["id"], dataset, "dev", "C3-DEVCAL", n_max)
            cal = load_setting(run_dir, model["id"], dataset, "cal", "C3-DEVCAL", n_max)
            scorers = fit_api_cost_scorers(dev)
            c10 = min(logprob_availability(dev), logprob_availability(cal))
            payload["settings"][f"{role}|{dataset}"] = (
                {"model": model["id"], "role": role, "ds": dataset}
                | api_regime_prediction(dev, cal, scorers, api_cost_scores(cal, scorers))
                | {"c10_share_devcal": c10, "c10_ok_devcal": c10 >= C10_MIN_SHARE}
            )
    digest = write_prediction_file(f"{run_dir}/{name}.json", payload, f"{run_dir}/STATUS.txt", name)
    print(f"{name}.json written and hashed: sha256 {digest}", flush=True)
    return digest


# ---------------------------------------------------------------- stages
def resolved_models(run_dir: str) -> dict:
    resolved = load_json(f"{run_dir}/models_resolved.json")
    if resolved is None:
        stop("API STOPPED: models_resolved.json missing in the output folder: run the API smoke stage first.")
    return resolved


def devcal_jobs(run_dir: str, model: dict, datasets: list[str], stage: str, n_repeat: int = REPEAT_N) -> list[dict]:
    jobs = []
    for dataset in datasets:
        for split in ("dev", "cal"):
            rows, _ = read_small_outputs(run_dir, dataset, split, stage)
            calls = CALLS + (["Grep"] if split == "dev" else [])
            jobs += make_jobs(run_dir, model["id"], dataset, split, rows, calls, model.get("no_think", False), n_repeat)
    return jobs


def test_jobs(run_dir: str, model: dict, datasets: list[str], stage: str) -> list[dict]:
    jobs = []
    for dataset in datasets:
        rows, _ = read_small_outputs(run_dir, dataset, "test", stage)
        jobs += make_jobs(run_dir, model["id"], dataset, "test", rows, CALLS, model.get("no_think", False))
    return jobs


def devcal(run_dir: str, config_path: str, n_repeat: int = REPEAT_N) -> None:
    """C3-DEVCAL: G, V, S (+ C9 repeat) on DEV and CAL for L1-L4, then ``predictions_C.json``."""
    models = resolved_models(run_dir)["models"]
    config = frozen_config(run_dir, config_path)
    check_config(config, [models[k]["id"] for k in models])
    api_key()
    if prediction_record(f"{run_dir}/STATUS.txt", "predictions_C")[0]:
        print("predictions_C.json already written and hashed: DEV/CAL stage is complete")
        print("API DEVCAL DONE")
        return
    jobs = sum((devcal_jobs(run_dir, models[k], DATASETS, "C3-DEVCAL", n_repeat) for k in ("L1", "L2", "L3", "L4")), [])
    append_status(run_dir, "C3-DEVCAL START")
    execute(run_dir, config, jobs, "DEV/CAL L1-L4")  # spend order L1, L2, L3, L4
    write_predictions(run_dir, models, DATASETS, "predictions_C")
    append_status(run_dir, "C3-DEVCAL DONE")
    print("API DEVCAL DONE")


def test(run_dir: str) -> None:
    """C3-TEST: G, V, S on TEST for L1-L4; refuses without the hashed ``predictions_C.json``."""
    models = resolved_models(run_dir)["models"]
    digest, when = require_prediction_file(f"{run_dir}/predictions_C.json", f"{run_dir}/STATUS.txt", "predictions_C")
    print(f"prediction file OK: sha256 {digest[:16]}.. hashed {when}")
    config = frozen_config(run_dir, None)
    jobs = sum((test_jobs(run_dir, models[k], DATASETS, "C3-TEST") for k in ("L1", "L2", "L3", "L4")), [])
    append_status(run_dir, "C3-TEST START")
    execute(run_dir, config, jobs, "TEST L1-L4")
    append_status(run_dir, "C3-TEST DONE")
    print("API TEST DONE")


def choose_l5(run_dir: str, resolved: dict) -> tuple[str, int, str]:
    """L5 = candidate number int(first 8 hex digits of the predictions_C hash, 16) mod n (SPEC 5.7)."""
    digest, _ = require_prediction_file(f"{run_dir}/predictions_C.json", f"{run_dir}/STATUS.txt", "predictions_C")
    candidates = resolved["L5_candidates_passed"]
    index = int(digest[:8], 16) % len(candidates)
    return candidates[index], index, digest


def l5(run_dir: str, n_repeat: int = REPEAT_N) -> None:
    """C4-L5: choose L5 by the hash rule, DEV/CAL, ``predictions_C_L5.json`` (hashed), then TEST."""
    resolved = resolved_models(run_dir)
    model_id, index, digest = choose_l5(run_dir, resolved)
    model = {"id": model_id, "no_think": False}
    config = frozen_config(run_dir, None)
    check_config(config, [model_id])
    n = len(resolved["L5_candidates_passed"])
    status = open(f"{run_dir}/STATUS.txt").read() if os.path.exists(f"{run_dir}/STATUS.txt") else ""
    if f"L5_CHOSEN {model_id}" not in status:
        append_status(
            run_dir,
            f"L5_CHOSEN {model_id} index {index} of {n} = int('{digest[:8]}', 16) mod {n} from predictions_C sha256",
        )
    print(f"L5 = {model_id} (candidate {index}: int(first 8 hex of {digest[:16]}.., 16) mod {n})")
    if not prediction_record(f"{run_dir}/STATUS.txt", "predictions_C_L5")[0]:
        append_status(run_dir, "C4-L5-DEVCAL START")
        execute(run_dir, config, devcal_jobs(run_dir, model, DATASETS, "C4-L5-DEVCAL", n_repeat), "L5 DEV/CAL")
        write_predictions(run_dir, {"L5": model}, DATASETS, "predictions_C_L5")
    require_prediction_file(f"{run_dir}/predictions_C_L5.json", f"{run_dir}/STATUS.txt", "predictions_C_L5")
    append_status(run_dir, "C4-L5-TEST START")
    execute(run_dir, config, test_jobs(run_dir, model, DATASETS, "C4-L5-TEST"), "L5 TEST")
    append_status(run_dir, "C4-L5 DONE")
    print("API L5 DONE")
