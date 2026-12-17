"""CPU-only, grouped out-of-fold replay of selective verification on Study 2 DEV."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit

from vte_cascade.api_cost.methods import method_cost
from vte_cascade.core.ltt import PRIMARY_EPSILON, clopper_pearson_upper
from vte_cascade.core.scorers import apply_pca_logistic_scorer, fit_pca_logistic_scorer
from vte_cascade.providers.api_client import call_key, model_dirname, price_per_token, response_text, top_logprobs
from vte_cascade.tasks.answers import disagreement_label, is_correct, parse_answer, yes_no_log_odds

HERE = Path(__file__).resolve().parent
DATASETS = ("gsm8k", "math", "triviaqa")
POLICIES = ("selective", "p4", "vte")
GRID = (0.0, 0.25, 0.50, 0.75, 0.90, 0.97, math.inf)
SEED = 20261128
FOLDS = 5
DRAWS = 10_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def load_draft(study, dataset, timing, config, hashes):
    small = study / "small"
    row_path = small / f"{dataset}_dev.jsonl"
    feature_path = small / f"{dataset}_dev.npz"
    rows = load_rows(row_path)
    with np.load(feature_path, allow_pickle=False) as data:
        hidden = data["H"]
    ids = np.array([row["id"] for row in rows])
    if hidden.ndim != 2 or hidden.shape[0] != len(rows) or not np.isfinite(hidden).all():
        raise ValueError(f"Invalid DEV features for {dataset}")
    if list(range(len(rows))) != [row["qid"] for row in rows]:
        raise ValueError(f"Cannot align prompt features and DEV qids for {dataset}")
    costs = {}
    for name, component in (("s", "greedy"), ("router", "hidden")):
        timed = timing[dataset]["dev"][component]
        if timed["n"] != len(rows) or not math.isfinite(timed["seconds"]) or timed["seconds"] <= 0:
            raise ValueError(f"Invalid DEV timing for {dataset}/{component}")
        costs[name] = np.full(len(rows), timed["seconds"] / timed["n"] * config["RENT_USD_PER_HOUR"] / 3600)
    hashes.update({str(p): sha(p) for p in (row_path, feature_path)})
    return rows, ids, hidden, costs


def inventory(study, config):
    pairs = []
    missing = []
    for dataset in DATASETS:
        for model in sorted(config["prices"]):
            folder = study / "api" / model_dirname(model)
            files = {call: folder / f"{dataset}_dev_{call}.jsonl" for call in ("G", "V")}
            present = [call for call, path in files.items() if path.is_file()]
            if len(present) == 2:
                pairs.append((dataset, model, files))
            elif present:
                missing.append({"dataset": dataset, "model": model, "missing": sorted(set(files) - set(present))})
    return pairs, missing


def checked_records(path, drafts, dataset, model, call):
    records = load_rows(path)
    keyed = {(r["id"], r["qid"]): r for r in records}
    wanted = {(d["id"], d["qid"]) for d in drafts}
    if len(records) != len(keyed) or set(keyed) != wanted:
        raise ValueError(f"Missing or duplicate DEV call identities in {path}")
    ordered = [keyed[d["id"], d["qid"]] for d in drafts]
    for draft, record in zip(drafts, ordered):
        request = record["request"]
        messages = request["messages"]
        if (
            record["model"] != model
            or record["call"] != call
            or record["key"] != call_key(model, dataset, "dev", call, draft["qid"])
            or request["model"] != model
            or messages[0]["content"] != draft["prompt"]
            or (call == "V" and (len(messages) != 3 or messages[1]["content"] != draft["text"]))
            or (call == "G" and len(messages) != 1)
        ):
            raise ValueError(f"DEV cache request mismatch in {path} for {draft['id']}")
        usage = record["usage"]
        if (
            not isinstance(usage, dict)
            or any(type(usage.get(key)) is not int or usage[key] < 0 for key in ("prompt_tokens", "completion_tokens"))
            or usage["prompt_tokens"] == 0
        ):
            raise ValueError(f"Missing or invalid DEV token usage in {path}")
    return ordered


def load_pair(dataset, model, files, drafts, local_cost, config, hashes):
    gen = checked_records(files["G"], drafts, dataset, model, "G")
    ver = checked_records(files["V"], drafts, dataset, model, "V")
    hashes.update({str(p): sha(p) for p in files.values()})
    prices = price_per_token(config, model)
    costs = local_cost | {
        call: np.array(
            [r["usage"]["prompt_tokens"] * prices[0] + r["usage"]["completion_tokens"] * prices[1] for r in records]
        )
        for call, records in (("G", gen), ("V", ver))
    }
    if not all(np.isfinite(value).all() and (value >= 0).all() for value in costs.values()) or costs["G"].mean() <= 0:
        raise ValueError(f"Invalid costs for {dataset}/{model}")
    small = [r["answer"] for r in drafts]
    large = [parse_answer(dataset, response_text(r)) for r in gen]
    disagree = np.array(
        [disagreement_label(dataset, draft, teacher) for draft, teacher in zip(small, large)], dtype=bool
    )
    z_s = np.array([is_correct(dataset, ans, r["gold"]) for ans, r in zip(small, drafts)], dtype=float)
    z_l = np.array([is_correct(dataset, ans, r["gold"]) for ans, r in zip(large, drafts)], dtype=float)
    if not np.array_equal(z_s, [r["Zs"] for r in drafts]):
        raise ValueError(f"Saved draft correctness differs for {dataset}")
    odds = np.array([yes_no_log_odds(top_logprobs(r))[0] for r in ver])
    v5 = np.where(np.isfinite(odds), expit(odds), -np.inf)
    audit = {
        "missing_v5": int((~np.isfinite(odds)).sum()),
        "small_parse_failures": small.count(None),
        "teacher_parse_failures": large.count(None),
        "same_answer_different_correctness": int((~disagree & (z_s != z_l)).sum()),
        "providers": sorted({str(r["provider"]) for r in gen + ver}),
    }
    return v5, disagree, z_l - z_s, costs, audit


def fold_assignments(dataset, ids):
    ordered = sorted(set(ids), key=lambda id_: (hashlib.sha256(f"{SEED}|{dataset}|{id_}".encode()).digest(), id_))
    fold_map = {id_: i % FOLDS for i, id_ in enumerate(ordered)}
    return np.array([fold_map[id_] for id_ in ids])


@dataclass
class Decision:
    accept: np.ndarray
    draft: np.ndarray
    verify: np.ndarray
    cost: np.ndarray


def decide(policy, parameters, score, v5, costs):
    all_rows = np.ones(len(v5), dtype=bool)
    no_rows = ~all_rows
    if policy == "p4":
        accepted = score >= parameters[0]
        method_costs = defaultdict(lambda: 0.0, costs)
        return Decision(accepted, accepted, no_rows, method_cost("P4", accepted, method_costs))
    if policy == "vte":
        accepted = v5 >= parameters[0]
        method_costs = defaultdict(lambda: 0.0, costs)
        return Decision(accepted, all_rows, all_rows, method_cost("P2", accepted, method_costs))
    low, high, threshold = parameters
    middle = (score >= low) & (score < high)
    accepted = (score >= high) | (middle & (v5 >= threshold))
    draft = score >= low
    total = costs["router"] + draft * costs["s"] + middle * costs["V"] + (~accepted) * costs["G"]
    return Decision(accepted, draft, middle, total)


def candidates(policy):
    if policy in ("p4", "vte"):
        return [(threshold,) for threshold in GRID]
    zero_width = [(t, t, math.inf) for t in GRID]
    return zero_width + [(lo, hi, v) for lo, hi in combinations(GRID, 2) for v in GRID]


def choose(policy, score, v5, costs, disagreement):
    eligible = []
    for index, params in enumerate(candidates(policy)):
        d = decide(policy, params, score, v5, costs)
        k = int((d.accept & disagreement).sum())
        if clopper_pearson_upper(k, len(score)) <= PRIMARY_EPSILON:
            eligible.append((float(d.cost.mean()), k, int(d.verify.sum()), index, params))
    if eligible:
        cost, k, n_verify, _, params = min(eligible)
        return params, {"cost_usd": cost, "disagreements": k, "verified": n_verify, "fallback": False}
    params = candidates(policy)[len(GRID) - 1]
    return params, {"fallback": True}


def evaluate_folds(fold, hidden, v5, costs, disagreement):
    heldout = {p: Decision(*(np.zeros(len(fold), bool) for _ in range(3)), np.zeros(len(fold))) for p in POLICIES}
    notes = []
    for k in range(FOLDS):
        eva = fold == k
        tune = fold == (k + 1) % FOLDS
        train = ~eva & ~tune
        scorer = fit_pca_logistic_scorer(hidden[train], 1 - disagreement[train])
        tune_score = apply_pca_logistic_scorer(hidden[tune], scorer)
        tune_cost = {name: values[tune] for name, values in costs.items()}
        chosen = {p: choose(p, tune_score, v5[tune], tune_cost, disagreement[tune]) for p in POLICIES}
        score = apply_pca_logistic_scorer(hidden[eva], scorer)
        eva_cost = {name: values[eva] for name, values in costs.items()}
        for threshold in GRID:
            base = decide("p4", (threshold,), score, v5[eva], eva_cost)
            zero = decide("selective", (threshold, threshold, math.inf), score, v5[eva], eva_cost)
            for field in ("accept", "draft", "verify"):
                np.testing.assert_array_equal(getattr(zero, field), getattr(base, field))
            np.testing.assert_allclose(zero.cost, base.cost, rtol=0, atol=1e-18)
        entry = {
            "fold": k,
            "train_rows": int(train.sum()),
            "tune_rows": int(tune.sum()),
            "heldout_rows": int(eva.sum()),
        }
        for policy, (params, tuning) in chosen.items():
            result = decide(policy, params, score, v5[eva], eva_cost)
            for field in ("accept", "draft", "verify", "cost"):
                getattr(heldout[policy], field)[eva] = getattr(result, field)
            entry[policy] = {
                "thresholds": [x if math.isfinite(x) else "+inf" for x in params],
                "tune": tuning,
                "heldout_routes": {
                    "direct_small": int((result.draft & ~result.verify).sum()),
                    "middle_verify": int(result.verify.sum()),
                    "direct_teacher": int((~result.draft).sum()),
                },
            }
        notes.append(entry)
    return heldout, notes


def ci(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


class ClusterBootstrap:
    def __init__(self, ids):
        self.groups, self.inverse = np.unique(ids, return_inverse=True)
        n = len(self.groups)
        self.weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float)
        self.n_draw = self.sums(np.ones(len(ids)))
        self.repeats = len(ids) - n

    def sums(self, rows):
        return self.weights @ np.bincount(self.inverse, weights=rows)


def summarize(outcomes, disagreement, loss, direct, boot, family_quantile):
    summaries = {}
    contrasts = {}
    direct_draw = boot.sums(direct)
    for policy, result in outcomes.items():
        risk = result.accept & disagreement
        risk_draw = boot.sums(risk) / boot.n_draw
        upper = float(np.quantile(risk_draw, 0.90))
        if not boot.repeats:
            upper = max(upper, float(clopper_pearson_upper(int(risk.sum()), len(risk))))
        summaries[policy] = {
            "cost_pp_direct": float(100 * result.cost.mean() / direct.mean()),
            "cost_pp_direct_ci95": ci(100 * boot.sums(result.cost) / direct_draw),
            "cost_usd": float(result.cost.mean()),
            "cost_usd_ci95": ci(boot.sums(result.cost) / boot.n_draw),
            "verification_rate": float(result.verify.mean()),
            "verification_ci95": ci(boot.sums(result.verify) / boot.n_draw),
            "draft_rate": float(result.draft.mean()),
            "acceptance_rate": float(result.accept.mean()),
            "risk": float(risk.mean()),
            "risk_ci95": ci(risk_draw),
            "risk_upper90": upper,
            "accepted_disagreements": int(risk.sum()),
            "accuracy_loss": float((result.accept * loss).mean()),
        }
    for rival in ("p4", "vte"):
        delta = outcomes[rival].cost - outcomes["selective"].cost
        samples = 100 * boot.sums(delta) / direct_draw
        risk_difference = (outcomes["selective"].accept & disagreement).astype(float) - (
            outcomes[rival].accept & disagreement
        )
        contrasts[rival] = {
            "saving_pp": float(100 * delta.mean() / direct.mean()),
            "ci95": ci(samples),
            "familywise_lower95": float(np.quantile(samples, family_quantile)),
            "selective_minus_baseline_risk": float(risk_difference.mean()),
            "selective_minus_baseline_risk_ci95": ci(boot.sums(risk_difference) / boot.n_draw),
        }
    fidelity = all(
        m["risk_upper90"] <= PRIMARY_EPSILON and m["accuracy_loss"] <= m["risk"] + 1e-9 for m in summaries.values()
    )
    go = fidelity and all(x["familywise_lower95"] > 0 for x in contrasts.values())
    return summaries, contrasts, fidelity, go


def markdown(results):
    lines = [
        "# Exploratory Study 2 DEV results",
        "",
        "Each policy cell shows cost as % of direct teacher, verification rate %, and fidelity risk %. "
        "Paired differences are percentage points of direct-teacher cost with question-bootstrap 95% intervals. "
        "Positive differences favor selective verification.",
        "",
        "| Dataset | Teacher | Selective cost / verify / risk | P4 cost / verify / risk | VtE cost / verify / risk | "
        "Saving vs P4 [95% CI] | Saving vs VtE [95% CI] | Result |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in results["settings"]:
        cells = [row["dataset"], row["model"]]
        for policy in POLICIES:
            m = row["policies"][policy]
            cells.append(f"{m['cost_pp_direct']:.1f} / {100*m['verification_rate']:.1f} / {100*m['risk']:.2f}")
        for policy in ("p4", "vte"):
            t = row["contrasts"][policy]
            lo, hi = t["ci95"]
            cells.append(f"{t['saving_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        cells.append(row["decision"])
        lines.append("| " + " | ".join(cells) + " |")
    passing_folds = [f["selective"]["heldout_routes"] for row in results["settings"] if row["go"] for f in row["folds"]]
    lines += [
        "",
        f"Screen passed in {len(results['go_settings'])} of {len(results['settings'])} settings. "
        + (
            "Consider fresh confirmation for the listed setting(s)."
            if results["go_settings"]
            else "Stop this modification."
        ),
        "",
        f"Zero-width checks passed on every held-out row at each of {len(GRID)} thresholds. "
        "The JSON includes all metric intervals, fidelity bounds, fold choices, and input hashes. "
        "See DESIGN.md for the replay assumptions and inference limits.",
    ]
    if passing_folds:
        all_three = sum(all(routes.values()) for routes in passing_folds)
        lines += [
            "",
            f"All three routes were used in {all_three} of {len(passing_folds)} held-out folds "
            "among the passing settings. "
            "The screen applies to a threshold-selection procedure that can omit routes.",
        ]
    lines += [
        "",
        "Run from the repository root with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=src .venv/bin/python "
        "results/exploratory/p4_selective_verification_dev_20261128/run.py`.",
    ]
    return "\n".join(lines) + "\n"


def run(study, out):
    config_file = study / "config_C.json"
    timing_file = study / "small/timing.json"
    config = json.loads(config_file.read_text())
    timing = json.loads(timing_file.read_text())
    hashes = {str(p): sha(p) for p in (config_file, timing_file)}
    pairs, missing = inventory(study, config)
    if not pairs:
        raise ValueError("No eligible saved DEV teacher–dataset pairs")
    family_quantile = 0.05 / (2 * len(pairs))
    settings = []
    for dataset in DATASETS:
        drafts, ids, hidden, local_cost = load_draft(study, dataset, timing, config, hashes)
        fold = fold_assignments(dataset, ids)
        boot = ClusterBootstrap(ids)
        for ds, model, files in pairs:
            if ds != dataset:
                continue
            v5, disagreement, loss, costs, audit = load_pair(dataset, model, files, drafts, local_cost, config, hashes)
            outcomes, notes = evaluate_folds(fold, hidden, v5, costs, disagreement)
            policies, contrasts, fidelity, go = summarize(
                outcomes, disagreement, loss, costs["G"], boot, family_quantile
            )
            if go:
                decision = "Clears screen"
            elif any(c["ci95"][1] < 0 for c in contrasts.values()):
                decision = "Clear cost loss"
            else:
                decision = "Inconclusive"
            settings.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "n": len(ids),
                    "unique_ids": len(boot.groups),
                    "repeated_rows": boot.repeats,
                    "mean_direct_cost_usd": float(costs["G"].mean()),
                    "audit": audit,
                    "policies": policies,
                    "contrasts": contrasts,
                    "folds": notes,
                    "fidelity_screen": fidelity,
                    "go": go,
                    "decision": decision,
                }
            )
            print(f"{dataset} / {model}: {decision}", flush=True)
    result = {
        "design_sha256": sha(HERE / "DESIGN.md"),
        "input_sha256": hashes,
        "incomplete_settings": missing,
        "settings": settings,
        "family_lower_quantile": family_quantile,
        "go_settings": [[r["dataset"], r["model"]] for r in settings if r["go"]],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out / "REPORT.md").write_text(markdown(result))


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--study2", type=Path, default=Path("runs/study2"))
    arguments.add_argument("--out", type=Path, default=HERE)
    options = arguments.parse_args()
    run(options.study2, options.out)
