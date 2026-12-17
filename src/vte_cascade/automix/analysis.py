"""The AutoMix comparison (Study 3 SPEC Sections 4.2, 4.3, 8.2): V5 vs AutoMix self-verification (P10) on the 15
Study 2 settings. Reads the Study 2 run folder and results only (the TEST-read log goes to our own output folder);
Study 2 numbers used for P2 are read from the Study 2 results file, not recomputed.
"""

from __future__ import annotations

import datetime
import json
import os

import numpy as np

from ..api_cost.setting import load_setting
from ..code_transfer import verdict as rules
from ..code_transfer.report import AUTOMIX_SOURCE, table
from ..core.formatting import ci, code_sha256, f3, spec_sha256
from ..core.ltt import EPSILONS, PRIMARY_EPSILON, accept, ltt_threshold
from ..core.stats import N_BOOTSTRAP, auroc_ci, auroc_diff_ci, bootstrap_indices, ratio_ci
from .self_verify import K_PRIMARY, TEMPERATURE

ROBUST_N_SPLITS, ROBUST_N_CAL, ROBUST_SEED0 = 1000, 500, 7000  # Study 2 results Section 12 (post-hoc)


def read_p10(samples_dir: str, dataset: str, split: str) -> dict[int, float]:
    return {json.loads(x)["qid"]: json.loads(x)["p10"] for x in open(f"{samples_dir}/{dataset}_{split}.jsonl")}


def analyze_setting(
    study2_dir: str, key: str, study2: dict, samples_dir: str, timing: dict, n_boot: int, test_log: str
) -> dict:
    """AutoMix (P10) against V5 and P2 on one Study 2 setting: AUROC, LTT accept / risk / accuracy and cost on TEST."""
    model, dataset = study2["model"], study2["ds"]
    cal = load_setting(study2_dir, model, dataset, "cal", "C5", test_log_path=test_log)
    test = load_setting(study2_dir, model, dataset, "test", "C5", test_log_path=test_log)
    p10 = {s: read_p10(samples_dir, dataset, s) for s in ("cal", "test")}
    n_cal, n_test = min(cal["n"], len(p10["cal"])), min(test["n"], len(p10["test"]))
    p10_cal = np.array([p10["cal"][q] for q in range(n_cal)])
    p10_test = np.array([p10["test"][q] for q in range(n_test)])
    d_cal, d_test = cal["D"][:n_cal], test["D"][:n_test]
    lo_test = test["lo"][:n_test]
    agree = 1 - d_test
    resamples = bootstrap_indices(n_test, 0, n_boot)
    seconds = timing[dataset]["test"]["seconds"] / timing[dataset]["test"]["n"]
    rent = float(json.load(open(f"{study2_dir}/config_C.json"))["RENT_USD_PER_HOUR"]) / 3600.0
    costs = {k: v[:n_test] for k, v in test["C"].items()}
    c_automix = np.full(n_test, seconds * rent)
    out = {
        "model": model,
        "role": study2["role"],
        "ds": dataset,
        "n_cal": n_cal,
        "n_test": n_test,
        "auroc_V5_v81": study2["C-S"]["auroc"]["P2"][0],
        "auroc": {},
        "eps": {},
    }
    out["auroc"]["V5"] = auroc_ci(agree, lo_test, resamples)
    out["auroc"]["P10"] = auroc_ci(agree, p10_test, resamples)
    out["V5-P10"] = auroc_diff_ci(agree, lo_test, [p10_test], resamples)
    for e in EPSILONS:
        t = ltt_threshold(p10_cal, d_cal, e)
        acc_mask = accept(p10_test, t)
        cost = costs["s"] + c_automix + (~acc_mask) * costs["G"]
        out["eps"][str(e)] = {
            "P10": {
                "t_hat": t,
                "accept": float(acc_mask.mean()),
                "risk": float((acc_mask & (d_test == 1)).mean()),
                "acc": float(np.where(acc_mask, test["Zs"][:n_test], test["Zl"][:n_test]).mean()),
                "cost_ratio_vs_P1": ratio_ci(cost, costs["G"], resamples),
            },
            "P2_v81": {
                **{k: study2["C-G"]["at_t_hat"]["P2"][str(e)][k] for k in ("t_hat", "accept", "risk", "acc")},
                "cost_ratio_vs_P1": study2["C-$"]["P2"]["ratio_vs_P1"] if e == PRIMARY_EPSILON else None,
            },
        }
    out["automix_gpu_s_per_q"] = seconds
    if dataset == "gsm8k":
        out["posthoc_gsm8k_split"] = posthoc_split(p10_test, d_test, costs, c_automix, study2)
    full = n_test == study2["C-D"]["test"]["n"]
    out["V5_auroc_matches_v81"] = abs(out["auroc"]["V5"][0] - out["auroc_V5_v81"]) < 1e-9 if full else None
    return out


def posthoc_split(scores: np.ndarray, disagree: np.ndarray, costs: dict, c_automix: np.ndarray, study2: dict) -> dict:
    """Study 2 Section 12 procedure for P10 (CAL 500 drawn from the official GSM8K TEST, rest evaluated); P2 read."""
    n = len(scores)
    n_cal = min(ROBUST_N_CAL, n // 2)
    per = {e: [] for e in EPSILONS}
    for j in range(ROBUST_N_SPLITS):
        perm = np.random.default_rng(ROBUST_SEED0 + j).permutation(n)
        c, ev = perm[:n_cal], perm[n_cal:]
        for e in EPSILONS:
            acc_mask = accept(scores[ev], ltt_threshold(scores[c], disagree[c], e))
            risk = float((acc_mask & (disagree[ev] == 1)).mean())
            cost = costs["s"][ev] + c_automix[ev] + (~acc_mask) * costs["G"][ev]
            per[e].append((risk > e, risk, float(acc_mask.mean()), float(cost.mean() / costs["G"][ev].mean())))
    p2 = [r for r in study2.get("robust_gsm8k_test_resplit", []) if r["method"] == "P2"]
    return {
        "label": "post-hoc split (v8.1 results Section 12), not pre-registered",
        "P10": [
            {
                "eps": e,
                "n_cal": n_cal,
                **dict(zip(("violation", "risk", "accept", "cost_ratio_vs_P1"), np.array(v, float).mean(0).tolist())),
            }
            for e, v in per.items()
        ],
        "P2_v81": p2,
    }


def analyze_automix(
    study2_dir: str,
    study2_results: str,
    samples_dir: str,
    out_dir: str,
    spec_path: str | None = None,
    n_boot: int = N_BOOTSTRAP,
) -> dict:
    """K-A over the 15 Study 2 settings; writes results_automix.json and .md into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    results = json.load(open(study2_results))
    timing = json.load(open(f"{samples_dir}/../timing.json")) if os.path.exists(f"{samples_dir}/../timing.json") else {}
    few_shot = (
        json.load(open(f"{samples_dir}/../few_shot.json")) if os.path.exists(f"{samples_dir}/../few_shot.json") else {}
    )
    res = {
        "date": datetime.date.today().isoformat(),
        "code_sha256": code_sha256(),
        "spec_sha256": spec_sha256(spec_path),
        "v81_results": study2_results,
        "settings": {},
        "timing": timing,
        "few_shot_qids": {d: [x["qid"] for x in v] for d, v in few_shot.items()},
    }
    for key, study2 in results["settings"].items():
        res["settings"][key] = analyze_setting(
            study2_dir, key, study2, samples_dir, timing, n_boot, f"{out_dir}/test_loads.log"
        )
        print(f"analysed {key}", flush=True)
    res["K-A"] = rules.k_a(
        {k: {"auroc_V5": v["auroc_V5_v81"], "auroc_P10": v["auroc"]["P10"][0]} for k, v in res["settings"].items()}
    )
    json.dump(
        res,
        open(f"{out_dir}/results_automix.json", "w"),
        indent=1,
        default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x),
    )
    open(f"{out_dir}/results_automix.md", "w").write(render(res))
    return res


def render(res: dict) -> str:
    """Markdown of the AutoMix results (results_automix.md)."""
    L = [
        "# Results: AutoMix vs V5 on the 15 v8.1 settings (SPEC v8.2 Part AUTOMIX)",
        "",
        f"Date {res['date']} · code SHA-256 `{res['code_sha256']}` · SPEC.md SHA-256 `{res['spec_sha256']}`",
        "",
        "## 1. Setup",
        "",
        f"- Source: {AUTOMIX_SOURCE}",
        "- Prompt adaptation: no context line; 'based on the question'; four v8.1 DEV examples (first two with a "
        "correct and first two with a wrong saved small answer, DEV order) with a fixed neutral evaluation sentence; "
        "the AI generated answer is the full saved small reply (SPEC_DEVIATIONS D2)",
        f"- k = {K_PRIMARY}, temperature {TEMPERATURE} (SPEC_DEVIATIONS D1); score = share of samples saying "
        "'correct' among samples with a decision",
        f"- Few-shot DEV qids: {res['few_shot_qids']}",
        "- GPU seconds per question: "
        + ", ".join(f"{d} {s}: {t['seconds'] / t['n']:.2f}" for d, x in res["timing"].items() for s, t in x.items()),
        "- AutoMix's meta-verifier is not used: P10 goes through the same LTT as every method (same guaranteed risk).",
        "",
        "## 2. Per v8.1 setting (TEST)",
        "",
    ]
    rows = []
    for k, v in res["settings"].items():
        e = v["eps"][str(PRIMARY_EPSILON)]
        p2, p10 = e["P2_v81"], e["P10"]
        rows.append(
            [
                k,
                f3(v["auroc_V5_v81"]),
                ci(v["auroc"]["P10"]),
                ci(v["V5-P10"]),
                f"{f3(p2['accept'])} / {f3(p10['accept'])}",
                f"{f3(p2['risk'])} / {f3(p10['risk'])}",
                f"{f3(p2['acc'])} / {f3(p10['acc'])}",
                f"{f3(p2['cost_ratio_vs_P1'][0]) if p2['cost_ratio_vs_P1'] else 'n/a'} / {ci(p10['cost_ratio_vs_P1'])}",
            ]
        )
    L += table(
        [
            "setting",
            "AUROC V5 (v8.1)",
            "AUROC P10 [CI]",
            "V5 - P10 [CI]",
            "accept P2 / P10",
            "risk P2 / P10",
            "accuracy P2 / P10",
            "cost ratio vs P1 P2 / P10",
        ],
        rows,
    )
    ka = res["K-A"]
    L += [
        "",
        f"**K-A: {'PASS' if ka['pass'] else 'FAIL'}** — AUROC(V5) > AUROC(P10) in {ka['V5_wins']} of {ka['n']} "
        "settings (needs >= 10).",
        "",
        "## 3. GSM8K with the v8.1 post-hoc split (post-hoc, not pre-registered)",
        "",
    ]
    rows = []
    for k, v in res["settings"].items():
        if "posthoc_gsm8k_split" not in v:
            continue
        p2 = {r["eps"]: r for r in v["posthoc_gsm8k_split"]["P2_v81"]}
        for r in v["posthoc_gsm8k_split"]["P10"]:
            q = p2.get(r["eps"], {})
            rows.append(
                [
                    k,
                    r["eps"],
                    f"{f3(q.get('violation'))} / {f3(r['violation'])}",
                    f"{f3(q.get('accept'))} / {f3(r['accept'])}",
                    f"{f3(q.get('cost_ratio_vs_P1'))} / {f3(r['cost_ratio_vs_P1'])}",
                ]
            )
    L += table(["setting", "eps", "violation P2 / P10", "accept P2 / P10", "cost ratio P2 / P10"], rows)
    return "\n".join(L) + "\n"
