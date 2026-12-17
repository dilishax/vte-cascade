"""Study 1 round 1 analysis (round-1 SPEC Sections 10-11, stage S5): Qwen2.5-0.5B -> 7B on GSM8K-train splits.

CPU only; reads only the saved files of the round 1 run. Writes ``results.json`` and ``results.md`` into
``out_dir``. The round 1 gate (frozen): R0 validity, R1 guarantee, R2 beats SD, R3 beats SpecCascade,
R4 T_s/T_l <= 0.30 -> INVALID / RED / YELLOW / GREEN.
"""

from __future__ import annotations

import datetime
import glob
import json
import os

import numpy as np

from ..core.ltt import (
    EPSILONS,
    FIXED_GRID,
    N_CAL_RESPLIT,
    PRIMARY_EPSILON,
    accept,
    ltt_index_fixed_grid,
    ltt_threshold_fixed_grid,
)
from ..core.scorers import apply_logistic_scorer, fit_logistic_scorer
from ..core.stats import N_BOOTSTRAP, auroc, bootstrap_indices, percentile_ci
from ..registration.prediction_files import to_json_value
from .analysis_round2 import FEATURE_SIGN, first_difference, numbers_equal_nan_safe

N_SUBSET_SIMULATIONS = 1000


def f3(x) -> str:
    """Round 1 formatting: three decimals, "n/a" for None and NaN."""
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(values) -> str:
    return f"{f3(values[0])} [{f3(values[1])}, {f3(values[2])}]"


def analyze_round1(
    run_dir: str, out_dir: str | None = None, t4_reference: str | None = None, deviations_path: str | None = None
) -> dict:
    """Every round 1 table (A1-A9), checks C1-C7 and the frozen round 1 gate.

    Parameters
    ----------
    run_dir : str
        round 1 run folder.
    out_dir : str, optional
        Output folder (default: ``run_dir``).
    t4_reference : str, optional
        JSON with the five numbers of the earlier T4 gate (A9, informational).
    deviations_path : str, optional
        round-1 SPEC_DEVIATIONS.md; its bullet lines are copied into results.md.
    """
    out_dir = out_dir or run_dir
    os.makedirs(out_dir, exist_ok=True)

    def load(name, default=None):
        p = f"{run_dir}/{name}"
        return json.load(open(p)) if os.path.exists(p) else default

    raw = {k: dict(np.load(f"{run_dir}/raw_{k}.npz")) for k in ("dev", "cal", "test")}
    timing_test, timing_time, stage0, checks_gpu, env = (
        load("timing_test.json"),
        load("timing_time.json"),
        load("stage0.json"),
        load("checks.json"),
        load("env.json"),
    )
    kstar, scorer_file = load("kstar.json"), load("scorer.json")
    vram = load("vram.json", {})
    smoke = bool(env.get("smoke"))
    dev, cal, test = raw["dev"], raw["cal"], raw["test"]
    res = {"smoke": smoke}

    # ---- scorers and thresholds recomputed from saved files (must equal the GPU run's frozen values) ----
    scorer_v, scorer_s = fit_logistic_scorer(dev["V"], 1 - dev["D"]), fit_logistic_scorer(dev["S"], 1 - dev["D"])
    scorer_same = all(
        np.allclose(scorer_v[k], scorer_file["scorers"]["VtE"][k], atol=1e-8)
        for k in ("mean", "scale", "coef", "intercept")
    )
    s_cal = apply_logistic_scorer(cal["V"], scorer_v)
    s_test = apply_logistic_scorer(test["V"], scorer_v)
    s_test_small = apply_logistic_scorer(test["S"], scorer_s)
    thresholds = {e: ltt_threshold_fixed_grid(s_cal, cal["D"], e) for e in EPSILONS}
    t_hat = thresholds[PRIMARY_EPSILON]
    consistency = {
        "scorer_equal_gpu_run": bool(scorer_same),
        "t_hat_equal_gpu_run": t_hat == scorer_file["t_hat_deploy"],
        "test_scores_equal_gpu_run": bool(np.allclose(s_test, test["scores"], atol=1e-9)),
    }
    res["consistency"] = consistency

    # ---- A1 descriptives ----
    def describe(r):
        zs, zl = r["Zs"], r["Zl"]
        return {
            "n": int(len(zs)),
            "acc_small": float(zs.mean()),
            "acc_large": float(zl.mean()),
            "P(D=0)": float(1 - r["D"].mean()),
            "mix": {f"{a}{b}": float(((zs == a) & (zl == b)).mean()) for a in (0, 1) for b in (0, 1)},
            "trunc_s": float(r["trunc_s"].mean()),
            "trunc_l": float(r["trunc_l"].mean()),
            "parse_fail_s": float(np.isnan(r["a_s"]).mean()),
            "parse_fail_l": float(np.isnan(r["a_l"]).mean()),
            "len_s": float(r["len_s"].mean()),
            "len_l": float(r["len_l"].mean()),
        }

    descriptives = {k: describe(raw[k]) for k in raw}
    res["A1"] = descriptives

    # ---- A2 AUROC on TEST ----
    agree = 1 - test["D"]
    resamples = bootstrap_indices(len(agree), 0, N_BOOTSTRAP)
    scores = {"VtE": s_test, "Small-combined": s_test_small}
    for i in range(6):
        scores[f"V{i + 1}"] = FEATURE_SIGN[f"V{i + 1}"] * test["V"][:, i]
    for i in range(6):
        scores[f"S{i + 1}"] = FEATURE_SIGN[f"S{i + 1}"] * test["S"][:, i]

    def auroc_with_ci(s):
        b = np.array([auroc(agree[i], s[i]) for i in resamples])
        b = b[b == b]
        return [auroc(agree, s)] + percentile_ci(b)

    a2 = {k: auroc_with_ci(s) for k, s in scores.items()}
    d = np.array([auroc(agree[i], s_test[i]) - auroc(agree[i], s_test_small[i]) for i in resamples])
    d = d[d == d]
    a2["diff VtE-Small"] = [a2["VtE"][0] - a2["Small-combined"][0]] + percentile_ci(d)
    res["A2"] = a2

    # ---- A3 LTT on TEST at t_hat + guarantee simulation ----
    z_small, z_large, disagree = test["Zs"], test["Zl"], test["D"]

    def at_threshold(t):
        accepted = accept(s_test, t)
        acc = float(np.where(accepted, z_small, z_large).mean())
        return {
            "t_hat": t,
            "accept": float(accepted.mean()),
            "risk": float((accepted & (disagree == 1)).mean()),
            "acc": acc,
            "drop_pt": float((z_large.mean() - acc) * 100),
        }

    a3 = {"by_eps": {str(e): at_threshold(thresholds[e]) for e in EPSILONS}, "sim": []}
    n_cal = len(s_cal)
    for n_sub in N_CAL_RESPLIT:
        m = min(n_sub, n_cal)
        for e in EPSILONS:
            risks, accepts = [], []
            for j in range(N_SUBSET_SIMULATIONS):
                idx = np.random.default_rng(2000 + j).choice(n_cal, m, replace=False)
                f = ltt_index_fixed_grid(s_cal[idx], cal["D"][idx], e)
                accepted = accept(s_test, float(FIXED_GRID[f]) if f >= 0 else None)
                risks.append(float((accepted & (disagree == 1)).mean()))
                accepts.append(float(accepted.mean()))
            a3["sim"].append(
                {
                    "n_cal": n_sub,
                    "n_cal_used": m,
                    "eps": e,
                    "violation": float((np.array(risks) > e).mean()),
                    "risk": float(np.mean(risks)),
                    "accept": float(np.mean(accepts)),
                }
            )
    res["A3"] = a3

    # ---- A4/A5 latency on TIME ----
    methods = timing_time["methods"]
    n_time = timing_time["n_time"]
    t_small, t_verify, t_large = (np.array(timing_test[k])[:n_time] for k in ("T_s", "T_v", "T_l"))
    gold = test["gold"][:n_time]

    def correct(key):
        return np.array([numbers_equal_nan_safe(r["answer"], g) for r, g in zip(methods[key], gold)], float)

    def ms(key):
        return np.array([r["ms"] for r in methods[key]])

    z_small_t, z_large_t = z_small[:n_time], z_large[:n_time]
    s_time = s_test[:n_time]
    t_sd, t_rb, z_sd, z_rb = ms("M3"), ms("RB"), correct("M3"), correct("RB")

    def ratio(c):
        return float(np.mean(c) / np.mean(t_large))

    def path_cost(method, t):
        accepted = accept(s_time, t)
        reject_cost = {"M4": t_large, "M5": t_sd, "M6": t_rb}[method]
        reject_correct = {"M4": z_large_t, "M5": z_sd, "M6": z_rb}[method]
        return t_small + t_verify + (~accepted) * reject_cost, np.where(accepted, z_small_t, reject_correct), accepted

    points = {}

    def point(name, setting, c, z):
        points[name] = {
            "setting": setting,
            "acc": float(z.mean()),
            "drop_pt": float((z_large_t.mean() - z.mean()) * 100),
            "ratio": ratio(c),
            "mean_ms": float(c.mean()),
            "cost": c,
            "z": z,
        }

    point("M1", "7B greedy", t_large, z_large_t)
    point("M2", "0.5B greedy", t_small, z_small_t)
    point("M3", f"SD K*={timing_time['K_star']}", t_sd, z_sd)
    for method in ("M4", "M5", "M6"):
        c, z, _ = path_cost(method, t_hat)
        point(method, f"t_hat={t_hat}", c, z)
    end_to_end = ms("M6")
    point("M6 e2e", f"true end-to-end, t_hat={t_hat}", end_to_end, correct("M6"))
    for k in methods:
        if k.startswith("M7@") or k.startswith("M8@"):
            point(k, "alpha=" + k.split("@")[1], ms(k), correct(k))

    def paired_diff(c1, c2):
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, n_time, n_time) for _ in range(N_BOOTSTRAP)]
        b = np.array([(np.mean(c1[i]) - np.mean(c2[i])) / np.mean(t_large[i]) for i in idx])
        return [float((np.mean(c1) - np.mean(c2)) / np.mean(t_large))] + percentile_ci(b)

    rng = np.random.default_rng(1)
    time_resamples = [rng.integers(0, n_time, n_time) for _ in range(N_BOOTSTRAP)]
    for k in points:
        points[k]["ratio_ci"] = [points[k]["ratio"]] + percentile_ci(
            np.array([np.mean(points[k]["cost"][i]) / np.mean(t_large[i]) for i in time_resamples])
        )
    diff_sd = paired_diff(points["M6"]["cost"], t_sd)

    def matched(family, reference="M6"):
        """Fastest alpha of a SpecCascade family with accuracy >= the reference; else its most accurate alpha."""
        keys = [k for k in points if k.startswith(family + "@")]
        good = [k for k in keys if points[k]["acc"] >= points[reference]["acc"]]
        if good:
            return min(good, key=lambda k: points[k]["ratio"]), True
        return max(keys, key=lambda k: (points[k]["acc"], -points[k]["ratio"])), False

    m7, q7 = matched("M7")
    m8, q8 = matched("M8")
    best = min([m7, m8], key=lambda k: points[k]["ratio"])
    diff_cascade = paired_diff(points["M6"]["cost"], points[best]["cost"])
    # report only: R2/R3 with the true end-to-end M6 run (same matching rule, same bootstrap resamples)
    m7e, _ = matched("M7", "M6 e2e")
    m8e, _ = matched("M8", "M6 e2e")
    best_e = min([m7e, m8e], key=lambda k: points[k]["ratio"])
    diff_sd_e, diff_cascade_e = paired_diff(end_to_end, t_sd), paired_diff(end_to_end, points[best_e]["cost"])
    curve = []
    for t in FIXED_GRID[::5]:
        row = {"t": float(t), "accept": float(accept(s_time, t).mean())}
        for method in ("M4", "M5", "M6"):
            c, z, _ = path_cost(method, float(t))
            row[method] = {"acc": float(z.mean()), "ratio": ratio(c)}
        curve.append(row)
    accepted_e2e = np.array([r["accept"] for r in methods["M6"]])
    accepted_path = accept(s_time, t_hat)
    a4 = {
        "points": {k: {kk: vv for kk, vv in v.items() if kk not in ("cost", "z")} for k, v in points.items()},
        "diff_M6_minus_M3": diff_sd,
        "matched": {"M7": m7, "M7_qualifies": q7, "M8": m8, "M8_qualifies": q8, "best": best},
        "diff_M6_minus_best_cascade": diff_cascade,
        "curve": curve,
        "path_vs_e2e_pct": float((points["M6"]["mean_ms"] - end_to_end.mean()) / end_to_end.mean() * 100),
        "accept_agreement_path_vs_e2e": float((accepted_e2e == accepted_path).mean()),
    }
    res["A4"] = a4

    # ---- A6 rollback statistics (REJECT questions at t_hat on TIME) ----
    rejected_rows = [r for r, a in zip(methods["RB"], accepted_path) if not a]
    no_mismatch = [r for r in rejected_rows if r["m"] is None]
    share = [r["m"] / max(r["len_ia"], 1) for r in rejected_rows if r["m"] is not None]
    kept = [r["len_ia"] if r["m"] is None else r["m"] for r in rejected_rows]
    texts = [json.loads(line) for line in open(f"{run_dir}/texts_test.jsonl")]
    m1_emitted = [len(t["large_ids"]) + (not tr) for t, tr in zip(texts[:n_time], test["trunc_l"][:n_time])]
    nan = float("nan")
    a6 = {
        "n_reject": len(rejected_rows),
        "share_m_none": float(len(no_mismatch) / len(rejected_rows)) if rejected_rows else nan,
        "m_over_len": {
            "mean": float(np.mean(share)) if share else nan,
            "median": float(np.median(share)) if share else nan,
            "q1": float(np.percentile(share, 25)) if share else nan,
            "q3": float(np.percentile(share, 75)) if share else nan,
        },
        "small_tokens_kept": float(np.mean(kept)) if kept else nan,
        "emit_7B_M6": float(np.mean([r["emit"] for r in rejected_rows])) if rejected_rows else nan,
        "emit_7B_M1": float(np.mean([m1_emitted[r["i"]] for r in rejected_rows])) if rejected_rows else nan,
    }
    res["A6"] = a6

    # ---- A7 hardware-independent costs (mean per question on TIME) ----
    counts = timing_test["cnt"][:n_time]
    params = stage0.get("params", {"small": nan, "large": nan})
    front = np.array([[c["s_fwd"] + 0, c["s_tok"], c["v_fwd"], c["v_tok"]] for c in counts], float)
    m1_counts = np.array([[0, 0, c["l_fwd"], c["l_tok"]] for c in counts], float)
    m2_counts = np.array([[c["s_fwd"], c["s_tok"], 0, 0] for c in counts], float)

    def method_counts(key):
        return np.array([r["cnt"] for r in methods[key]], float)

    def method_emitted(key):
        return np.array([r["emit"] for r in methods[key]], float)

    e1 = np.array(m1_emitted, float)
    rejected = (~accepted_path)[:, None].astype(float)
    rows = {
        "M1": (m1_counts, e1),
        "M2": (m2_counts, 0 * e1),
        "M3": (method_counts("M3"), method_emitted("M3")),
        "M4@t_hat": (front + rejected * m1_counts, rejected[:, 0] * e1),
        "M5@t_hat": (front + rejected * method_counts("M3"), rejected[:, 0] * method_emitted("M3")),
        "M6@t_hat": (front + rejected * method_counts("RB"), rejected[:, 0] * method_emitted("RB")),
        "M6 e2e": (method_counts("M6"), method_emitted("M6")),
    }
    for k in methods:
        if k[:3] in ("M7@", "M8@"):
            rows[k] = (method_counts(k), method_emitted(k))
    res["A7"] = {
        k: {
            "seq_7B_fwd": float(c[:, 2].mean()),
            "tok_7B": float(c[:, 3].mean()),
            "emit_7B": float(e.mean()),
            "fwd_05B": float(c[:, 0].mean()),
            "tok_05B": float(c[:, 1].mean()),
            "TFLOPs": float((2 * params["large"] * c[:, 3].mean() + 2 * params["small"] * c[:, 1].mean()) / 1e12),
        }
        for k, (c, e) in rows.items()
    }
    a7 = res["A7"]

    # ---- A8 ratios ----
    t_small_all, t_verify_all, t_large_all = (np.array(timing_test[k]) for k in ("T_s", "T_v", "T_l"))
    a8 = {
        "T_s/T_l (TEST)": float(t_small_all.mean() / t_large_all.mean()),
        "T_v/T_l (TEST)": float(t_verify_all.mean() / t_large_all.mean()),
        "T_sd/T_l (TIME)": ratio(t_sd),
        "T_s/T_l (TIME)": ratio(t_small),
        "T_s/T_l (S0, 20 DEV, final)": stage0["Ts_Tl_final"],
        "T_s/T_l (S0, eager)": stage0["Ts_Tl_eager"],
        "ms_per_token": {
            m: {"eager": stage0[f"eager_ms_per_token_{m}"], "final": stage0[f"final_ms_per_token_{m}"]}
            for m in ("small", "large")
        },
    }
    res["A8"] = a8

    # ---- A9 earlier T4 gate (informational) ----
    a9 = json.load(open(t4_reference))["values"] if t4_reference and os.path.exists(t4_reference) else {}
    res["A9"] = a9

    # ---- checks ----
    checks = {}
    k_runs = kstar["K"][str(kstar["K_star"])]["runs"]
    dev_idx = kstar["dev_idx"]
    eq1 = [
        numbers_equal_nan_safe(a, b) or (a is None and b is None)
        for a, b in zip(kstar["answers"]["M3"], kstar["answers"]["M1"])
    ]
    checks["C1 lossless SD (DEV[0:50], M3 vs M1 answer eq >= 0.94)"] = {
        "ok": float(np.mean(eq1)) >= 0.94,
        "value": {
            "answer_eq": float(np.mean(eq1)),
            "token_eq": float(np.mean([a["ids"] == b["ids"] for a, b in zip(k_runs, kstar["M1"])])),
            "first_diff": [first_difference(a["ids"], b["ids"]) for a, b in zip(k_runs, kstar["M1"])],
            "n": len(dev_idx),
        },
    }
    large_ids = [t["large_ids"] for t in texts]
    small_ids = [t["small_ids"] for t in texts]
    a_large = test["a_l"]
    eq2 = [
        numbers_equal_nan_safe(r["answer"], a_large[r["i"]]) or (r["answer"] is None and np.isnan(a_large[r["i"]]))
        for r in methods["RB"]
    ]
    checks["C2 rollback (TIME, RB vs M1 answer eq >= 0.94)"] = {
        "ok": float(np.mean(eq2)) >= 0.94,
        "value": {
            "answer_eq": float(np.mean(eq2)),
            "token_eq": float(np.mean([r["ids"] == large_ids[r["i"]] for r in methods["RB"]])),
            "n": n_time,
        },
    }
    c3 = checks_gpu.get("C3 V3 on 7B own greedy answers >= 0.98", {"ok": False, "value": "missing"})
    checks["C3 verifier alignment (V3 self >= 0.98)"] = {"ok": c3["ok"], "value": c3["value"]}
    m_time = test["m"][:n_time]
    diffs = [first_difference(small_ids[i], large_ids[i]) for i in range(n_time)]
    eq4 = [(m_time[i] == -1 and diffs[i] is None) or m_time[i] == diffs[i] for i in range(n_time)]
    checks["C4 mismatch position (TIME, m == first diff >= 0.90)"] = {
        "ok": float(np.mean(eq4)) >= 0.90,
        "value": {
            "equal": float(np.mean(eq4)),
            "unequal": [{"i": i, "m": int(m_time[i]), "first_diff": diffs[i]} for i in range(n_time) if not eq4[i]][
                :20
            ],
        },
    }
    c5 = checks_gpu.get("C5 acceleration correctness", {"ok": False, "value": "missing"})
    checks["C5 acceleration correctness (if used)"] = {"ok": c5["ok"], "value": c5["value"]}
    c6 = checks_gpu.get("C6a data (split, DEV==ref pool, disjoint, gold parse 100%)", {"ok": False, "value": "missing"})
    y01_ok = all(bool((raw[k]["y01"] <= raw[k]["D"]).all()) for k in raw)
    checks["C6 data (test never loaded, DEV==ref, disjoint, gold 100%, y01<=D)"] = {
        "ok": c6["ok"] and y01_ok,
        "value": {"data": c6["value"], "y01<=D": y01_ok},
    }
    n7 = min(20, len(s_test))
    s_tf = apply_logistic_scorer(test["V_tf"][:n7], scorer_v)
    same_decision = float((accept(s_test[:n7], t_hat) == accept(s_tf, t_hat)).mean())
    checks["C7 online V4 (first 20 TEST, same decision >= 0.95)"] = {
        "ok": same_decision >= 0.95,
        "value": {
            "same_decision": same_decision,
            "max_abs_V4_diff": float(np.abs(test["V"][:n7, 3] - test["V_tf"][:n7, 3]).max()),
            "n": n7,
        },
    }
    n_floor = min(20, len(kstar["M1"]))
    checks["noise floor (7B batch-1 vs batched, DEV[0:20], report only)"] = {
        "ok": True,
        "value": {
            "answer_eq": float(
                np.mean(
                    [
                        numbers_equal_nan_safe(a, b) or (a is None and b is None)
                        for a, b in zip(kstar["answers"]["M1"][:n_floor], kstar["answers"]["batched_7B"][:n_floor])
                    ]
                )
            ),
            "token_eq": float(
                np.mean([a["ids"] == b for a, b in zip(kstar["M1"][:n_floor], kstar["batched_7B"][:n_floor])])
            ),
            "n": n_floor,
        },
    }
    checks["determinism S4 vs S3 (report only)"] = {
        "ok": True,
        "value": {
            "ia_equal": float(np.mean([r["ia_eq_s3"] for r in methods["RB"]])),
            "m_equal": float(np.mean([r["m"] == r["m_s3"] for r in methods["RB"]])),
        },
    }
    checks["consistency analysis vs GPU run (scorer, t_hat, scores)"] = {
        "ok": all(consistency.values()),
        "value": consistency,
    }
    res["checks"] = checks

    # ---- gate (round-1 SPEC 11, frozen) ----
    failed = [
        k.split(" ")[0] for k, v in checks.items() if k[:2] in ("C1", "C2", "C3", "C4", "C5", "C6") and not v["ok"]
    ]
    sim_primary = {s["n_cal"]: s["violation"] for s in a3["sim"] if s["eps"] == PRIMARY_EPSILON}
    r0 = not failed
    r1 = all(sim_primary[n] <= 0.12 for n in N_CAL_RESPLIT)
    drop_test = a3["by_eps"][str(PRIMARY_EPSILON)]["drop_pt"]
    r2 = points["M6"]["ratio"] < points["M3"]["ratio"] and diff_sd[2] < 0 and drop_test <= 1.0
    r2e = points["M6 e2e"]["ratio"] < points["M3"]["ratio"] and diff_sd_e[2] < 0 and drop_test <= 1.0
    r3e = points["M6 e2e"]["ratio"] < points[best_e]["ratio"]
    r3 = points["M6"]["ratio"] < points[best]["ratio"]
    ts_tl = a8["T_s/T_l (TEST)"]
    r4 = ts_tl <= 0.30
    gate = "INVALID" if not r0 else ("RED" if not (r1 and r2) else ("GREEN" if r3 and r4 else "YELLOW"))
    why = "" if gate != "YELLOW" else " (fails: " + ", ".join(x for x, ok in (("R3", r3), ("R4", r4)) if not ok) + ")"
    limited = bool(stage0.get("implementation_limited"))
    res["gate"] = {
        "verdict": gate,
        "R0": r0,
        "R1": r1,
        "R2": r2,
        "R3": r3,
        "R4": r4,
        "failed_checks": failed,
        "implementation_limited": limited,
    }
    res["report_only_e2e"] = {
        "R2": r2e,
        "R3": r3e,
        "ratio": points["M6 e2e"]["ratio"],
        "diff_M6e2e_minus_M3": diff_sd_e,
        "matched_best": best_e,
        "diff_M6e2e_minus_best_cascade": diff_cascade_e,
        "same_R2_R3_as_path_cost": r2 == r2e and r3 == r3e,
    }
    json.dump(res, open(f"{out_dir}/results.json", "w"), indent=1, default=to_json_value)

    # ---- results.md ----
    def yn(b):
        return "yes" if b else "NO"

    pts = a4["points"]
    b3 = a3["by_eps"][str(PRIMARY_EPSILON)]
    models_note = (
        f"; models {env.get('small')} / {env.get('large')}"
        if smoke or "Instruct" not in str(env.get("large")) or "7B" not in str(env.get("large"))
        else ""
    )
    lines = [
        f"# Pilot v7 results — VtE-R gate (RTX 3090) — {datetime.date.today().isoformat()}",
        "",
        f"All numbers produced by `vte_cascade.analysis.v7` from files in `{os.path.basename(run_dir.rstrip('/'))}/`."
        f" Smoke or full: {'SMOKE (numbers meaningless)' if smoke else 'full'}, n ="
        f" {descriptives['dev']['n']}/{descriptives['cal']['n']}/{descriptives['test']['n']}, TIME {n_time}"
        + models_note,
        "",
        "## 1. Verdict",
        f"**{gate}**{why}" + (" IMPLEMENTATION-LIMITED" if limited else ""),
        "",
        "| rule | pass? | numbers |",
        "|---|---|---|",
        f"| R0 validity (C1–C6) | {yn(r0)} | failed checks: {', '.join(failed) if failed else 'none'} |",
        (
            f"| R1 guarantee (ε=0.05) | {yn(r1)} | violation n_cal=100: {f3(sim_primary[100])}; n_cal=300:"
            f" {f3(sim_primary[300])} (need <= 0.12) |"
        ),
        (
            f"| R2 beats SD | {yn(r2)} | VtE-R@t_hat: {f3(pts['M6']['ratio'])}; SD(K*): {f3(pts['M3']['ratio'])}; diff"
            f" [95% CI]: {ci(diff_sd)}; acc drop vs 7B on TEST: {drop_test:.2f} pt (need <= 1.0) |"
        ),
        (
            f"| R3 beats SpecCascade | {yn(r3)} | VtE-R: {f3(pts['M6']['ratio'])}; best of M7/M8 at matched α:"
            f" {f3(pts[best]['ratio'])} ({best.replace('@', ', α=')}); diff [95% CI]: {ci(diff_cascade)} |"
        ),
        (
            f"| R2 beats SD — report only (e2e) | {yn(r2e)} | M6 e2e: {f3(pts['M6 e2e']['ratio'])}; SD(K*):"
            f" {f3(pts['M3']['ratio'])}; diff [95% CI]: {ci(diff_sd_e)}; acc drop vs 7B on TEST: {drop_test:.2f} pt |"
        ),
        (
            f"| R3 beats SpecCascade — report only (e2e) | {yn(r3e)} | M6 e2e: {f3(pts['M6 e2e']['ratio'])}; best of"
            f" M7/M8 at matched α: {f3(pts[best_e]['ratio'])} ({best_e.replace('@', ', α=')}); diff [95% CI]:"
            f" {ci(diff_cascade_e)} |"
        ),
        f"| R4 T_s/T_l <= 0.30 | {yn(r4)} | final T_s/T_l: {f3(ts_tl)} (TEST, batch-1, final primitives) |",
        "",
        "## 2. Key numbers (one line each)",
        (
            f"1. AUROC(D=0) on TEST: VtE {ci(a2['VtE'])}, Small-combined {ci(a2['Small-combined'])}, diff"
            f" {ci(a2['diff VtE-Small'])}"
        ),
        (
            f"2. At t_hat={b3['t_hat']} (ε=0.05, n_cal={n_cal}) on TEST: accept rate {f3(b3['accept'])}, risk E[A·D]"
            f" {f3(b3['risk'])}, accuracy {f3(b3['acc'])}, drop vs 7B {b3['drop_pt']:.2f} pt"
        ),
        "3. Latency ratio on TIME (mean ms / mean T_l): M1 1.000, "
        + ", ".join(
            [
                f"M2 {f3(pts['M2']['ratio'])}",
                f"M3 SD(K*={timing_time['K_star']}) {f3(pts['M3']['ratio'])}",
                f"M4 VtE {f3(pts['M4']['ratio'])}",
                f"M5 VtE+SD {f3(pts['M5']['ratio'])}",
                f"M6 VtE-R {f3(pts['M6']['ratio'])}",
                f"M7 best {f3(min(pts[k]['ratio'] for k in pts if k.startswith('M7@')))}",
                f"M8 best {f3(min(pts[k]['ratio'] for k in pts if k.startswith('M8@')))}",
            ]
        ),
        (
            f"4. Rollback: share of rejects with m=None {f3(a6['share_m_none'])}; median m/len(ia)"
            f" {f3(a6['m_over_len']['median'])}; mean 7B tokens emitted per reject {f3(a6['emit_7B_M6'])} vs M1"
            f" {f3(a6['emit_7B_M1'])}"
        ),
        "",
        "## 3. Stage 0 — speed of the primitives",
        "| model | eager ms/token | final ms/token | acceleration used |",
        "|---|---|---|---|",
    ]
    for m in ("small", "large"):
        lines.append(
            f"| {env.get(m)} | {a8['ms_per_token'][m]['eager']:.2f} | {a8['ms_per_token'][m]['final']:.2f} |"
            f" {stage0['acceleration']} |"
        )
    lines += [
        f"Choice reason: {stage0['accel_reason']}. dtype {stage0['dtype']}"
        + (f"; {stage0['nan_note']}" if stage0.get("nan_note") else ""),
        (
            f"Ratios (final): T_s/T_l {f3(a8['T_s/T_l (TEST)'])} (TEST) / {f3(a8['T_s/T_l (S0, 20 DEV, final)'])} (S0"
            f" DEV), T_v/T_l {f3(a8['T_v/T_l (TEST)'])}, T_sd/T_l {f3(a8['T_sd/T_l (TIME)'])}. S0 eager T_s/T_l"
            f" {f3(a8['T_s/T_l (S0, eager)'])}."
        ),
        f"K* = {kstar['K_star']} with DEV means for K = "
        + ", ".join(f"{k}: {v['mean_ms']:.0f} ms" for k, v in kstar["K"].items())
        + f" (n={len(dev_idx)})",
        "",
        "## 4. Descriptives (A1)",
        (
            "| set | n | acc 0.5B | acc 7B | P(D=0) | 00/01/10/11 | trunc 0.5B/7B | parse-fail 0.5B/7B | mean len"
            " 0.5B/7B |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in ("dev", "cal", "test"):
        a = descriptives[k]
        lines.append(
            f"| {k.upper()} | {a['n']} | {f3(a['acc_small'])} | {f3(a['acc_large'])} | {f3(a['P(D=0)'])} | "
            + "/".join(f3(a["mix"][x]) for x in ("00", "01", "10", "11"))
            + f" | {f3(a['trunc_s'])}/{f3(a['trunc_l'])} | {f3(a['parse_fail_s'])}/{f3(a['parse_fail_l'])} |"
            f" {a['len_s']:.1f}/{a['len_l']:.1f} |"
        )
    lines += ["", "## 5. Signal (A2)", "| score | AUROC D=0 [95% CI] |", "|---|---|"] + [
        f"| {k} | {ci(v)} |" for k, v in a2.items()
    ]
    lines += [
        "",
        "## 6. Guarantee (A3)",
        "| ε | t_hat (n=%d) | accept | risk | accuracy | drop (pt) |" % n_cal,
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {e} | {a3['by_eps'][str(e)]['t_hat']} | {f3(a3['by_eps'][str(e)]['accept'])} |"
        f" {f3(a3['by_eps'][str(e)]['risk'])} | {f3(a3['by_eps'][str(e)]['acc'])} |"
        f" {a3['by_eps'][str(e)]['drop_pt']:.2f} |"
        for e in EPSILONS
    ]
    lines += ["", "| n_cal | ε | violation rate | mean risk | mean accept |", "|---|---|---|---|---|"]
    lines += [
        f"| {s['n_cal']}"
        + (f" (capped to {s['n_cal_used']})" if s["n_cal_used"] != s["n_cal"] else "")
        + f" | {s['eps']} | {f3(s['violation'])} | {f3(s['risk'])} | {f3(s['accept'])} |"
        for s in a3["sim"]
    ]
    lines += [
        "",
        "## 7. Latency and accuracy on TIME (A4, A5)",
        "| method | setting | accuracy | drop vs M1 (pt) | latency ratio [95% CI] | mean ms |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {v['setting']} | {f3(v['acc'])} | {v['drop_pt']:.2f} | {ci(v['ratio_ci'])} | {v['mean_ms']:.0f} |"
        for k, v in pts.items()
    ]
    lines += [
        f"- Matched α: M7 = {m7.split('@')[1]}"
        + ("" if q7 else " (no α reaches M6 accuracy: most accurate α used)")
        + f", M8 = {m8.split('@')[1]}"
        + ("" if q8 else " (no α reaches M6 accuracy: most accurate α used)")
        + f"; faster of the two: {best}. Diff M6 − M3 {ci(diff_sd)}; M6 − {best} {ci(diff_cascade)}",
        (
            f"- Path-cost vs end-to-end latency for M6@t_hat: {a4['path_vs_e2e_pct']:+.1f}% (accept decisions agree on"
            f" {f3(a4['accept_agreement_path_vs_e2e'])} of TIME)"
        ),
        (
            f"- R2/R3 outcome, path-cost vs e2e: {'same' if r2 == r2e and r3 == r3e else 'DIFFERENT'} (path-cost R2"
            f" {yn(r2)}, R3 {yn(r3)}; e2e R2 {yn(r2e)}, R3 {yn(r3e)}; report only, the verdict uses path-cost)"
        ),
        "- Curve table for M4/M5/M6 over thresholds (every 0.05):",
        "",
        "| t | accept | M4 acc | M4 ratio | M5 acc | M5 ratio | M6 acc | M6 ratio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['t']:.2f} | {f3(r['accept'])} | "
        + " | ".join(f"{f3(r[m]['acc'])} | {f3(r[m]['ratio'])}" for m in ("M4", "M5", "M6"))
        + " |"
        for r in curve
    ]
    mo = a6["m_over_len"]
    lines += [
        "",
        "## 8. Rollback statistics (A6)",
        (
            f"rejects at t_hat on TIME: {a6['n_reject']}; share m=None {f3(a6['share_m_none'])}; m/len(ia): mean"
            f" {f3(mo['mean'])}, median {f3(mo['median'])}, Q1 {f3(mo['q1'])}, Q3 {f3(mo['q3'])}; 0.5B tokens kept per"
            f" reject {f3(a6['small_tokens_kept'])}; 7B tokens emitted per reject {f3(a6['emit_7B_M6'])} (M6) vs"
            f" {f3(a6['emit_7B_M1'])} (M1)"
        ),
        "",
        "## 9. Hardware-independent costs (A7)",
        (
            "| method | sequential 7B forwards | 7B tokens processed | 7B tokens emitted | 0.5B forwards | 0.5B tokens"
            " | approx TFLOPs |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {v['seq_7B_fwd']:.1f} | {v['tok_7B']:.1f} | {v['emit_7B']:.1f} | {v['fwd_05B']:.1f} |"
        f" {v['tok_05B']:.1f} | {v['TFLOPs']:.2f} |"
        for k, v in a7.items()
    ]
    lines += ["", "## 10. Checks", "| check | pass? | value |", "|---|---|---|"]
    lines += [f"| {k} | {yn(v['ok'])} | {json.dumps(v['value'], default=str)[:400]} |" for k, v in checks.items()]
    lines += [
        "",
        "## 11. Comparison with the T4 gate (A9, informational)",
        "| item | T4 (AWQ, previous gate) | 3090 (this run) |",
        "|---|---|---|",
        f"| AUROC VtE | {f3(a9.get('AUROC VtE'))} | {f3(a2['VtE'][0])} |",
        f"| AUROC Small-combined | {f3(a9.get('AUROC Small'))} | {f3(a2['Small-combined'][0])} |",
        f"| T_s/T_l | {f3(a9.get('T_s/T_l'))} | {f3(a8['T_s/T_l (TEST)'])} |",
        f"| T_v/T_l | {f3(a9.get('T_v/T_l'))} | {f3(a8['T_v/T_l (TEST)'])} |",
        f"| T_sd/T_l | {f3(a9.get('T_sd/T_l'))} | {f3(a8['T_sd/T_l (TIME)'])} |",
        "",
        "## 12. Deviations and bug fixes",
    ]
    if deviations_path and os.path.exists(deviations_path):
        lines += [
            line for line in open(deviations_path).read().splitlines() if line.startswith("- ") or line.startswith("  ")
        ]
    else:
        lines += ["- none recorded"]
    lines += ["", "## 13. Environment"]
    total = sum(float(open(p).read().strip().rstrip("s")) for p in glob.glob(f"{run_dir}/S*.done"))
    lines += [
        (
            f"GPU {env.get('gpu')}, driver {env.get('driver')}, CUDA {env.get('cuda')}, torch {env.get('torch')},"
            f" transformers {env.get('transformers')}, python {env.get('python')}, dtype {stage0['dtype']}, attention"
            f" {env.get('attention')}, acceleration {stage0['acceleration']}."
        ),
        (
            f"Clocks at start: {env.get('clocks_start')}. Peak VRAM GB per stage: {vram}. Total GPU stage time:"
            f" {total / 3600:.2f} h."
        ),
    ]
    open(f"{out_dir}/results.md", "w").write("\n".join(lines) + "\n")
    return res
