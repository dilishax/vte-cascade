"""Round 2 analysis (Study 2 SPEC Section 7, stage A6). CPU only; reads only the saved files of a run.

Writes ``results_A.json``, ``results_A.md``, ``scores_A.npz`` and ``figures/latency_accuracy_A.csv``
into ``out_dir`` (the run folder itself if no other folder is given).
"""

from __future__ import annotations

import csv
import datetime
import glob
import json
import os

import numpy as np

from ..core.formatting import ci, code_sha256, f3, spec_sha256
from ..core.ltt import EPSILONS, N_CAL_RESPLIT, PRIMARY_EPSILON, accept, ltt_threshold, resplit_test
from ..core.regime import oracle_accept_rate
from ..core.scorers import apply_logistic_scorer, fit_logistic_scorer, fit_pca_logistic_scorer, round2_scores
from ..core.stats import N_BOOTSTRAP, auroc_ci, auroc_diff_ci, bootstrap_indices, percentile_ci
from ..registration.prediction_files import prediction_record, sha256_file, to_json_value

N_SUBSET_SIMULATIONS = 1000
CURVE_LEVELS = np.round(np.linspace(1, 0, 21), 2)
FEATURE_SIGN = {
    "V1": 1,
    "V2": 1,
    "V3": 1,
    "V4": 1,
    "V5": 1,
    "V6": 1,
    "S1": 1,
    "S2": 1,
    "S3": -1,
    "S4": 1,
    "S5": -1,
    "S6": 1,
}
SCORES = [
    "VtE",
    "V5",
    "Small-combined",
    "Small self-verify",
    "Small SC-5",
    "Large short answer",
    "Large prefill router",
]
COST_KEY = {
    "VtE": "T_v",
    "V5": "T_v",
    "Small-combined": "T_sf",
    "Small self-verify": "T_self",
    "Small SC-5": "T_sc",
    "Large short answer": "T_short",
    "Large prefill router": "T_router",
}


def numbers_equal_nan_safe(a, b) -> bool:
    """Both parsed (not None, not NaN) and |a - b| < 1e-6."""
    nan = lambda x: isinstance(x, float) and np.isnan(x)  # noqa: E731
    return a is not None and b is not None and not nan(a) and not nan(b) and abs(a - b) < 1e-6


def first_difference(a, b):
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def yes_no(b) -> str:
    return "yes" if b else "NO"


def dig(d, keys):
    """Nested lookup that returns None on any missing key."""
    try:
        for k in keys:
            d = d[k]
        return d
    except (KeyError, IndexError, TypeError):
        return None


def analyze_round2(
    run_dir: str,
    out_dir: str | None = None,
    round1_results: str | None = None,
    spec_path: str | None = None,
    n_boot: int = N_BOOTSTRAP,
) -> dict:
    """Every round 2 table: descriptives, signal (A-S), guarantee (A-G), latency (A4), regime (A-R),
    rollback (A6), hardware-independent costs (A7), ratios (A8), micro-benchmark (A-B), cross-family
    table (A-X), checks C1-C8 and C11, and the round 2 hypothesis rows.

    Parameters
    ----------
    run_dir : str
        round 2 run folder (raw_*.npz, hidden_*.npy, timing_*.json, kstar.json, scorer.json, ...).
    out_dir : str, optional
        Output folder (default: ``run_dir``).
    v7_results : str, optional
        round 1 ``results.json`` for the cross-family table; the given path string is recorded.
    spec_path : str, optional
        Pre-registered SPEC.md (its hash is recorded).
    n_boot : int
        Bootstrap resamples.
    """
    out_dir = out_dir or run_dir
    os.makedirs(out_dir, exist_ok=True)

    def load(name, default=None):
        p = f"{run_dir}/{name}"
        return json.load(open(p)) if os.path.exists(p) else default

    raw = {k: dict(np.load(f"{run_dir}/raw_{k}.npz")) for k in ("dev", "cal", "test")}
    hidden = {k: np.load(f"{run_dir}/hidden_{k}.npy") for k in ("dev", "cal", "test")}
    timing_test, timing_time, stage0, checks_gpu, env = (
        load("timing_test.json"),
        load("timing_time.json"),
        load("stage0.json"),
        load("checks.json"),
        load("env.json"),
    )
    kstar, scorer_file, prediction = load("kstar.json"), load("scorer.json"), load("predictions_A.json")
    micro, vram = load("microbench.json", {}), load("vram.json", {})
    smoke = bool(env.get("smoke"))
    dev, cal, test = raw["dev"], raw["cal"], raw["test"]
    res = {
        "smoke": smoke,
        "date": datetime.date.today().isoformat(),
        "code_sha256": code_sha256(),
        "spec_sha256": spec_sha256(spec_path),
    }

    # ---- scorers and thresholds recomputed from saved files (must equal the GPU run's frozen values) ----
    scorers = {
        "VtE": fit_logistic_scorer(dev["V"], 1 - dev["D"]),
        "Small": fit_logistic_scorer(dev["S"], 1 - dev["D"]),
        "Router": fit_pca_logistic_scorer(hidden["dev"], 1 - dev["D"]),
    }

    def close(a, b, keys):
        return all(np.allclose(np.asarray(a[k], float), np.asarray(b[k], float), atol=1e-6) for k in keys)

    frozen = scorer_file["scorers"]
    lr_keys = ("mean", "scale", "coef", "intercept")
    scorers_same = (
        close(scorers["VtE"], frozen["VtE"], lr_keys)
        and close(scorers["Small"], frozen["Small"], lr_keys)
        and close(scorers["Router"], frozen["Router"], ("coef", "intercept"))
    )
    scores = {k: round2_scores(raw[k], hidden[k], scorers) for k in raw}
    s_cal, s_test = scores["cal"]["VtE"], scores["test"]["VtE"]
    thresholds_all = {name: {e: ltt_threshold(scores["cal"][name], cal["D"], e) for e in EPSILONS} for name in SCORES}
    thresholds = thresholds_all["VtE"]
    t_hat = thresholds[PRIMARY_EPSILON]
    consistency = {
        "scorer_equal_gpu_run": bool(scorers_same),
        "t_hat_equal_gpu_run": t_hat == scorer_file["t_hat_deploy"],
        "test_scores_equal_gpu_run": bool(np.allclose(s_test, test["scores"], atol=1e-9)),
        "router_test_scores_equal_gpu_run": bool(
            np.allclose(scores["test"]["Large prefill router"], test["router_s"], atol=1e-6)
        ),
    }
    res["consistency"] = consistency
    np.savez_compressed(
        f"{out_dir}/scores_A.npz",
        **{f"{k}__{n}": v for k in scores for n, v in scores[k].items()},
        **{f"{k}__D": raw[k]["D"] for k in raw},
        **{f"{k}__Zs": raw[k]["Zs"] for k in raw},
        **{f"{k}__Zl": raw[k]["Zl"] for k in raw},
    )

    # ---- descriptives ----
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
            "V5_neither": float(np.mean(r["lo_case"] == "neither")),
            "self_neither": float(np.mean(r["self_case"] == "neither")),
        }

    descriptives = {k: describe(raw[k]) for k in raw}
    res["A1"] = descriptives

    # ---- A-S signal table ----
    agree = 1 - test["D"]
    resamples = bootstrap_indices(len(agree), 0, n_boot)
    n_time = timing_time["n_time"]
    t_large_time = np.array(timing_test["T_l"])[:n_time]
    t_sc = np.array([r["ms"] for r in timing_time["methods"]["SC5"]])
    cost = {k: t_sc if COST_KEY[k] == "T_sc" else np.array(timing_test[COST_KEY[k]])[:n_time] for k in SCORES}
    a_oracle = oracle_accept_rate(float(agree.mean()), PRIMARY_EPSILON)
    signal = {}
    for k in SCORES:
        accept_rate = float(accept(scores["test"][k], thresholds_all[k][PRIMARY_EPSILON]).mean())
        signal[k] = {
            "auroc": auroc_ci(agree, scores["test"][k], resamples),
            "VtE_minus": auroc_diff_ci(agree, s_test, [scores["test"][k]], resamples) if k != "VtE" else None,
            "t_hat": thresholds_all[k][PRIMARY_EPSILON],
            "accept": accept_rate,
            "ratio_to_oracle": accept_rate / a_oracle if a_oracle else float("nan"),
            "cost_ms": float(cost[k].mean()),
            "cost_over_T_l": float(cost[k].mean() / t_large_time.mean()),
        }
    res["A-S"] = {
        "scores": signal,
        "oracle_accept": a_oracle,
        "features": {
            f"{p}{i + 1}": auroc_ci(agree, FEATURE_SIGN[f"{p}{i + 1}"] * test[p][:, i], resamples)
            for p in ("V", "S")
            for i in range(6)
        },
    }

    # ---- A-G guarantee: fixed TEST at t_hat, re-split (decision), fixed-TEST subset simulation (footnote) ----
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

    guarantee = {
        "by_eps": {str(e): at_threshold(thresholds[e]) for e in EPSILONS},
        "resplit": resplit_test(np.r_[s_cal, s_test], np.r_[cal["D"], disagree]),
        "fixed_test_sim": [],
    }
    n_cal = len(s_cal)
    for n_sub in N_CAL_RESPLIT:
        m = min(n_sub, n_cal)
        for e in EPSILONS:
            risks = []
            for j in range(N_SUBSET_SIMULATIONS):
                idx = np.random.default_rng(2000 + j).choice(n_cal, m, replace=False)
                accepted = accept(s_test, ltt_threshold(s_cal[idx], cal["D"][idx], e))
                risks.append(float((accepted & (disagree == 1)).mean()))
            guarantee["fixed_test_sim"].append(
                {"n_cal": n_sub, "n_cal_used": m, "eps": e, "violation": float((np.array(risks) > e).mean())}
            )
    res["A-G"] = guarantee

    # ---- latency on TIME ----
    methods = timing_time["methods"]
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

    point("M1", "large greedy", t_large, z_large_t)
    point("M2", "small greedy", t_small, z_small_t)
    point("M3", f"SD K*={timing_time['K_star']}", t_sd, z_sd)
    for method in ("M4", "M5", "M6"):
        c, z, _ = path_cost(method, t_hat)
        point(method, f"t_hat={f3(t_hat)}", c, z)
    end_to_end = ms("M6")
    point("M6 e2e", f"true end-to-end, t_hat={f3(t_hat)}", end_to_end, correct("M6"))
    for k in methods:
        if k.startswith("M7@") or k.startswith("M8@"):
            point(k, "alpha=" + k.split("@")[1], ms(k), correct(k))

    def paired_diff(c1, c2):
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, n_time, n_time) for _ in range(n_boot)]
        boot = np.array([(np.mean(c1[i]) - np.mean(c2[i])) / np.mean(t_large[i]) for i in idx])
        return [float((np.mean(c1) - np.mean(c2)) / np.mean(t_large))] + percentile_ci(boot)

    rng = np.random.default_rng(1)
    time_resamples = [rng.integers(0, n_time, n_time) for _ in range(n_boot)]
    for k in points:
        points[k]["ratio_ci"] = [points[k]["ratio"]] + percentile_ci(
            np.array([np.mean(points[k]["cost"][i]) / np.mean(t_large[i]) for i in time_resamples])
        )
    curve = []
    for t in np.quantile(s_cal, CURVE_LEVELS, method="inverted_cdf"):
        row = {"t": float(t), "accept": float(accept(s_time, t).mean())}
        for method in ("M4", "M5", "M6"):
            c, z, _ = path_cost(method, float(t))
            row[method] = {"acc": float(z.mean()), "ratio": ratio(c)}
        curve.append(row)
    accepted_e2e = np.array([r["accept"] for r in methods["M6"]])
    accepted_path = accept(s_time, t_hat)
    res["A4"] = {
        "points": {k: {kk: vv for kk, vv in v.items() if kk not in ("cost", "z")} for k, v in points.items()},
        "diff_M5_minus_M3": paired_diff(points["M5"]["cost"], t_sd),
        "diff_M6_minus_M3": paired_diff(points["M6"]["cost"], t_sd),
        "curve": curve,
        "path_vs_e2e_pct": float((points["M6"]["mean_ms"] - end_to_end.mean()) / end_to_end.mean() * 100),
        "accept_agreement_path_vs_e2e": float((accepted_e2e == accepted_path).mean()),
    }

    # ---- A-R regime on GPU: prediction file vs observed on TIME ----
    observed = {m: points[m]["ratio"] for m in ("M3", "M5", "M6")}
    winner = {
        "M5_vs_M3": "M5" if observed["M5"] < observed["M3"] else "M3",
        "M6_vs_M3": "M6" if observed["M6"] < observed["M3"] else "M3",
    }
    kappa_observed = float(t_sd[accepted_path].mean() / t_sd.mean()) if accepted_path.sum() >= 5 else 1.0
    agree_time = test["D"][:n_time] == 0
    a_oracle_time = oracle_accept_rate(float(1 - cal["D"].mean()), PRIMARY_EPSILON)
    res["A-R"] = {
        "predicted": prediction["predicted_ratio"],
        "observed": observed,
        "abs_diff": {m: abs(prediction["predicted_ratio"][m] - observed[m]) for m in observed},
        "predicted_winner": {
            "M5_vs_M3": prediction["predicted_winner_M5_vs_M3"],
            "M6_vs_M3": prediction["predicted_winner_M6_vs_M3"],
        },
        "observed_winner": winner,
        "kappa_pred": prediction["kappa"],
        "kappa_obs_TIME": kappa_observed,
        "oracle_pred": prediction["oracle"],
        "oracle_obs_TIME": {
            "front_cost_ms": float((t_small + t_verify).mean()),
            "max_saving_ms": a_oracle_time * (float(t_sd[agree_time].mean()) if agree_time.any() else 0.0),
        },
        "a_cal": prediction["accept_rate_CAL_a"],
        "a_TIME": float(accepted_path.mean()),
    }

    # ---- rollback statistics, hardware-independent costs, ratios ----
    rejected_rows = [r for r, a in zip(methods["RB"], accepted_path) if not a]
    no_mismatch = [r for r in rejected_rows if r["m"] is None]
    mismatch_share = [r["m"] / max(r["len_ia"], 1) for r in rejected_rows if r["m"] is not None]
    texts = [json.loads(line) for line in open(f"{run_dir}/texts_test.jsonl")]
    m1_emitted = [len(t["large_ids"]) + (not tr) for t, tr in zip(texts[:n_time], test["trunc_l"][:n_time])]
    res["A6"] = {
        "n_reject": len(rejected_rows),
        "share_m_none": float(len(no_mismatch) / len(rejected_rows)) if rejected_rows else float("nan"),
        "m_over_len_median": float(np.median(mismatch_share)) if mismatch_share else float("nan"),
        "emit_large_M6": float(np.mean([r["emit"] for r in rejected_rows])) if rejected_rows else float("nan"),
        "emit_large_M1": float(np.mean([m1_emitted[r["i"]] for r in rejected_rows])) if rejected_rows else float("nan"),
    }
    counts = timing_test["cnt"][:n_time]
    params = stage0.get("params", {"small": float("nan"), "large": float("nan")})
    front = np.array([[c["s_fwd"], c["s_tok"], c["v_fwd"], c["v_tok"]] for c in counts], float)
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
        "M5@t_hat": (front + rejected * method_counts("M3"), rejected[:, 0] * method_emitted("M3")),
        "M6@t_hat": (front + rejected * method_counts("RB"), rejected[:, 0] * method_emitted("RB")),
        "M6 e2e": (method_counts("M6"), method_emitted("M6")),
    }
    res["A7"] = {
        k: {
            "seq_large_fwd": float(c[:, 2].mean()),
            "tok_large": float(c[:, 3].mean()),
            "emit_large": float(e.mean()),
            "fwd_small": float(c[:, 0].mean()),
            "tok_small": float(c[:, 1].mean()),
            "TFLOPs": float((2 * params["large"] * c[:, 3].mean() + 2 * params["small"] * c[:, 1].mean()) / 1e12),
        }
        for k, (c, e) in rows.items()
    }
    t_small_all, t_verify_all, t_large_all = (np.array(timing_test[k]) for k in ("T_s", "T_v", "T_l"))
    res["A8"] = {
        "T_s/T_l (TEST)": float(t_small_all.mean() / t_large_all.mean()),
        "T_v/T_l (TEST)": float(t_verify_all.mean() / t_large_all.mean()),
        "T_sd/T_l (TIME)": ratio(t_sd),
        "ms_per_token": {
            m: {"eager": stage0[f"eager_ms_per_token_{m}"], "final": stage0[f"final_ms_per_token_{m}"]}
            for m in ("small", "large")
        },
    }

    # ---- A-B micro-benchmark ----
    r_gpu = micro.get("models", {}).get("large", {}).get("r_GPU", {})
    res["A-B"] = micro
    res["gpu_point"] = {
        "r_GPU_1": r_gpu.get("1"),
        "a": prediction["accept_rate_CAL_a"],
        "observed_winner_M5_vs_M3": winner["M5_vs_M3"],
        "note": "r_GPU of the LARGE model (decode step / per-token block cost) at batch 1",
    }

    # ---- A-X cross-family table: Qwen (round 1) vs Llama ----
    q = json.load(open(round1_results)) if round1_results and os.path.exists(round1_results) else None
    res["A-X"] = {
        "qwen_v7_source": round1_results if q else "not found",
        "rows": {
            "AUROC VtE": [dig(q, ("A2", "VtE", 0)), signal["VtE"]["auroc"][0]],
            "AUROC Small-combined": [dig(q, ("A2", "Small-combined", 0)), signal["Small-combined"]["auroc"][0]],
            "AUROC V5": [dig(q, ("A2", "V5", 0)), res["A-S"]["features"]["V5"][0]],
            "T_s/T_l": [dig(q, ("A8", "T_s/T_l (TEST)")), res["A8"]["T_s/T_l (TEST)"]],
            "T_v/T_l": [dig(q, ("A8", "T_v/T_l (TEST)")), res["A8"]["T_v/T_l (TEST)"]],
            "T_sd/T_l": [dig(q, ("A8", "T_sd/T_l (TIME)")), res["A8"]["T_sd/T_l (TIME)"]],
            "M5 ratio": [dig(q, ("A4", "points", "M5", "ratio")), points["M5"]["ratio"]],
            "M6 ratio": [dig(q, ("A4", "points", "M6", "ratio")), points["M6"]["ratio"]],
            "P(D=0) TEST": [dig(q, ("A1", "test", "P(D=0)")), descriptives["test"]["P(D=0)"]],
        },
    }

    # ---- checks C1-C8 (+ C11, noise floor, determinism, consistency) ----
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
    c3 = checks_gpu.get("C3 V3 on large own greedy answers >= 0.98", {"ok": False, "value": "missing"})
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
    checks["C6 data (GSM8K test never loaded, DEV==ref, disjoint, gold 100%, y01<=D)"] = {
        "ok": c6["ok"] and y01_ok,
        "value": {"data": c6["value"], "y01<=D": y01_ok},
    }
    n7 = min(20, len(s_test))
    s_tf = apply_logistic_scorer(test["V_tf"][:n7], scorers["VtE"])
    same_decision = float((accept(s_test[:n7], t_hat) == accept(s_tf, t_hat)).mean())
    checks["C7 online V4 (first 20 TEST, same decision >= 0.95)"] = {
        "ok": same_decision >= 0.95,
        "value": {
            "same_decision": same_decision,
            "max_abs_V4_diff": float(np.abs(test["V"][:n7, 3] - test["V_tf"][:n7, 3]).max()),
            "n": n7,
        },
    }
    c8 = next((v for k, v in checks_gpu.items() if k.startswith("C8")), {"ok": False, "value": "missing"})
    checks["C8 template prefix property (string prefix + judge-suffix ids on DEV; token equality reported)"] = {
        "ok": c8["ok"],
        "value": c8["value"],
    }
    status = open(f"{run_dir}/STATUS.txt").read().splitlines() if os.path.exists(f"{run_dir}/STATUS.txt") else []
    hash_recorded, hashed_at = prediction_record(f"{run_dir}/STATUS.txt", "predictions_A")
    hash_now = sha256_file(f"{run_dir}/predictions_A.json")
    first = next((line for line in status if line.startswith("A3 FIRST_TEST_TIMING")), None)
    first_time = " ".join(first.split()[2:4]) if first else None
    checks["C11 prediction file hashed before the first TEST timing"] = {
        "ok": hash_recorded == hash_now and first_time is not None and hashed_at <= first_time,
        "value": {
            "hash_recorded": hash_recorded,
            "hash_now": hash_now,
            "hashed_at": hashed_at,
            "first_TEST_timing": first_time,
        },
    }
    n_floor = min(20, len(kstar["M1"]))
    checks["noise floor (large batch-1 vs batched, DEV[0:20], report only)"] = {
        "ok": True,
        "value": {
            "answer_eq": float(
                np.mean(
                    [
                        numbers_equal_nan_safe(a, b) or (a is None and b is None)
                        for a, b in zip(kstar["answers"]["M1"][:n_floor], kstar["answers"]["batched_large"][:n_floor])
                    ]
                )
            ),
            "n": n_floor,
        },
    }
    checks["determinism A4 vs A3 (report only)"] = {
        "ok": True,
        "value": {
            "ia_equal": float(np.mean([r["ia_eq_s3"] for r in methods["RB"]])),
            "m_equal": float(np.mean([r["m"] == r["m_s3"] for r in methods["RB"]])),
        },
    }
    checks["consistency analysis vs GPU run (scorers, t_hat, scores)"] = {
        "ok": all(consistency.values()),
        "value": consistency,
    }
    res["checks"] = checks
    failed = [
        k.split(" ")[0]
        for k, v in checks.items()
        if k[:2] in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8") and not v["ok"]
    ]
    res["invalid_A"] = bool(failed)
    res["failed_checks"] = failed

    # ---- hypothesis rows (round 2 side) ----
    diff = signal["Small-combined"]["VtE_minus"]
    res["H1_A"] = {"diff": diff, "pass": diff[0] > 0 and diff[1] > 0}
    res["H2_A_cells"] = [dict(c, setting="A|VtE") for c in guarantee["resplit"]]
    res["H4_GPU"] = {
        "predicted": prediction["predicted_winner_M5_vs_M3"],
        "observed": winner["M5_vs_M3"],
        "pass": prediction["predicted_winner_M5_vs_M3"] == winner["M5_vs_M3"],
    }
    os.makedirs(f"{out_dir}/figures", exist_ok=True)
    with open(f"{out_dir}/figures/latency_accuracy_A.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "setting", "ratio", "acc"])
        for k, v in res["A4"]["points"].items():
            writer.writerow([k, v["setting"], v["ratio"], v["acc"]])
    json.dump(res, open(f"{out_dir}/results_A.json", "w"), indent=1, default=to_json_value)
    write_markdown(run_dir, out_dir, res, env, stage0, kstar, vram, n_cal, descriptives, n_time)
    return res


def write_markdown(run_dir, out_dir, res, env, stage0, kstar, vram, n_cal, descriptives, n_time) -> None:
    """results_A.md: the same numbers as results_A.json, as tables."""
    pts = res["A4"]["points"]
    signal = res["A-S"]["scores"]
    regime = res["A-R"]
    checks = res["checks"]
    cells = res["H2_A_cells"]
    lines = [
        f"# Part A results — {env.get('small')} → {env.get('large')}, GSM8K-train splits — {res['date']}",
        "",
        (
            "All numbers produced by `vte_cascade.analysis.part_a` from files in"
            f" `{os.path.basename(run_dir.rstrip('/'))}/`."
            f" {'SMOKE (numbers meaningless)' if res['smoke'] else 'full run'}; n ="
            f" {descriptives['dev']['n']}/{descriptives['cal']['n']}/{descriptives['test']['n']}, TIME {n_time}. code"
            f" sha256 {res['code_sha256'][:16]}.., SPEC.md sha256 {res['spec_sha256'][:16]}.."
        ),
        "",
        "## 1. Hypothesis rows (Part A side)",
        "| row | result | numbers |",
        "|---|---|---|",
        (
            f"| H1-A signal | {'PASS' if res['H1_A']['pass'] else 'FAIL'} | AUROC(VtE) − AUROC(Small-combined) on TEST:"
            f" {ci(res['H1_A']['diff'])} (need > 0 with CI above 0) |"
        ),
        "| H2-A cells (VtE re-split) | see DECISION.md | "
        + "; ".join(f"n_cal {c['n_cal']} ε {c['eps']}: {f3(c['violation'])}" for c in cells)
        + " |",
        (
            f"| H4-GPU | {'PASS' if res['H4_GPU']['pass'] else 'FAIL'} | predicted winner M5 vs M3:"
            f" {res['H4_GPU']['predicted']}; observed on TIME: {res['H4_GPU']['observed']} |"
        ),
        "",
        "## 2. Validity checks C1–C8, C11 and noise floor",
        "| check | pass? | value |",
        "|---|---|---|",
    ]
    lines += [f"| {k} | {yes_no(v['ok'])} | {json.dumps(v['value'], default=str)[:400]} |" for k, v in checks.items()]
    lines += [
        f"INVALID (any of C1–C8 failed): {res['invalid_A']} {res['failed_checks'] or ''}",
        "",
        "## 3. Stage 0",
        "| model | eager ms/token | final ms/token | acceleration |",
        "|---|---|---|---|",
    ]
    for m in ("small", "large"):
        lines.append(
            f"| {env.get(m)} | {res['A8']['ms_per_token'][m]['eager']:.2f} |"
            f" {res['A8']['ms_per_token'][m]['final']:.2f} | {stage0['acceleration']} |"
        )
    lines += [
        f"Choice reason: {stage0['accel_reason']}. dtype {stage0['dtype']}. T_s/T_l {f3(res['A8']['T_s/T_l (TEST)'])},"
        f" T_v/T_l {f3(res['A8']['T_v/T_l (TEST)'])}, T_sd/T_l {f3(res['A8']['T_sd/T_l (TIME)'])}; K* ="
        f" {kstar['K_star']} (DEV means: "
        + ", ".join(f"K={k}: {v['mean_ms']:.0f} ms" for k, v in kstar["K"].items())
        + ")",
        "",
        "## 4. Descriptives",
        (
            "| set | n | acc small | acc large | P(D=0) | 00/01/10/11 | trunc s/l | parse-fail s/l | mean len s/l | V5"
            " 'neither' | self 'neither' |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in ("dev", "cal", "test"):
        a = descriptives[k]
        lines.append(
            f"| {k.upper()} | {a['n']} | {f3(a['acc_small'])} | {f3(a['acc_large'])} | {f3(a['P(D=0)'])} | "
            + "/".join(f3(a["mix"][x]) for x in ("00", "01", "10", "11"))
            + f" | {f3(a['trunc_s'])}/{f3(a['trunc_l'])} | {f3(a['parse_fail_s'])}/{f3(a['parse_fail_l'])} | "
            f"{a['len_s']:.1f}/{a['len_l']:.1f} | {f3(a['V5_neither'])} | {f3(a['self_neither'])} |"
        )
    lines += [
        "",
        "## 5. Signal table (A-S), TEST",
        "| score | AUROC [CI] | VtE − score [CI] | accept @ε=0.05 | ratio to oracle | batch-1 cost ms (÷T_l) on TIME |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {ci(v['auroc'])} | {ci(v['VtE_minus']) if v['VtE_minus'] else '—'} | {f3(v['accept'])} |"
        f" {f3(v['ratio_to_oracle'])} | {v['cost_ms']:.0f} ({f3(v['cost_over_T_l'])}) |"
        for k, v in signal.items()
    ]
    lines += [
        f"Oracle accept rate min(1, P(D=0)/(1−ε)) on TEST: {f3(res['A-S']['oracle_accept'])}. Single features: "
        + ", ".join(f"{k} {f3(v[0])}" for k, v in res["A-S"]["features"].items()),
        "",
        "## 6. Guarantee (A-G)",
        f"| ε | t_hat (CAL n={n_cal}) | accept | risk | accuracy | drop (pt) |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {e} | {f3(v['t_hat'])} | {f3(v['accept'])} | {f3(v['risk'])} | {f3(v['acc'])} | {v['drop_pt']:.2f} |"
        for e, v in res["A-G"]["by_eps"].items()
    ]
    lines += [
        "",
        "Re-split test (SPEC 2.6; the only guarantee test used in decisions):",
        "| n_cal | ε | violation rate | mean risk | mean accept |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {c['n_cal']}{' (capped ' + str(c['n_cal_used']) + ')' if c['n_cal_used'] != c['n_cal'] else ''} |"
        f" {c['eps']} | {f3(c['violation'])} | {f3(c['risk'])} | {f3(c['accept'])} |"
        for c in res["A-G"]["resplit"]
    ]
    lines += [
        "Footnote (not used in any decision): fixed-TEST subset simulation violation rates: "
        + ", ".join(f"n_cal {c['n_cal']} ε {c['eps']}: {f3(c['violation'])}" for c in res["A-G"]["fixed_test_sim"]),
        "",
        "## 7. Latency and accuracy on TIME",
        "| method | setting | accuracy | drop vs M1 (pt) | latency ratio [95% CI] | mean ms |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {v['setting']} | {f3(v['acc'])} | {v['drop_pt']:.2f} | {ci(v['ratio_ci'])} | {v['mean_ms']:.0f} |"
        for k, v in pts.items()
    ]
    lines += [
        (
            f"M5 − M3 {ci(res['A4']['diff_M5_minus_M3'])}; M6 − M3 {ci(res['A4']['diff_M6_minus_M3'])}; path-cost vs"
            f" end-to-end M6 {res['A4']['path_vs_e2e_pct']:+.1f}%."
        ),
        "| t (CAL quantile) | accept | M4 acc / ratio | M5 acc / ratio | M6 acc / ratio |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {f3(r['t'])} | {f3(r['accept'])} | "
        + " | ".join(f"{f3(r[m]['acc'])} / {f3(r[m]['ratio'])}" for m in ("M4", "M5", "M6"))
        + " |"
        for r in res["A4"]["curve"]
    ]
    lines += [
        "",
        "## 8. Regime on GPU (A-R)",
        "| method | predicted ratio (DEV[0:50]) | observed ratio (TIME) | abs diff |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {m} | {f3(regime['predicted'][m])} | {f3(regime['observed'][m])} | {f3(regime['abs_diff'][m])} |"
        for m in ("M3", "M5", "M6")
    ]
    o = regime["oracle_pred"]
    lines += [
        (
            f"Winner M5 vs M3: predicted {regime['predicted_winner']['M5_vs_M3']}, observed"
            f" {regime['observed_winner']['M5_vs_M3']}; M6 vs M3: predicted {regime['predicted_winner']['M6_vs_M3']},"
            f" observed {regime['observed_winner']['M6_vs_M3']}."
        ),
        (
            f"Oracle bound (prediction): front cost {o['front_cost_ms']:.0f} ms vs max saving {o['max_saving_ms']:.0f}"
            f" ms (a_oracle {f3(o['a_oracle'])}) → cascade cannot beat SD even with a perfect verifier:"
            f" {o['cascade_cannot_beat_SD_even_with_perfect_verifier']}. Observed on TIME: front"
            f" {regime['oracle_obs_TIME']['front_cost_ms']:.0f} ms vs max saving"
            f" {regime['oracle_obs_TIME']['max_saving_ms']:.0f} ms."
        ),
        (
            f"κ predicted {f3(regime['kappa_pred'])}, observed on TIME {f3(regime['kappa_obs_TIME'])}; accept rate CAL"
            f" {f3(regime['a_cal'])}, TIME {f3(regime['a_TIME'])}."
        ),
        "",
        "## 9. Micro-benchmark and r_GPU(B) (report only)",
    ]
    for m, v in res["A-B"].get("models", {}).items():
        block_ms = v["block_ms_ctx256"]
        lines += [
            (
                f"- {m}: decode step ms (ctx 512) by batch {v['decode_ms_ctx512']}; r_GPU(B) "
                f"{json.dumps({k: (round(x, 2) if x else x) for k, x in v['r_GPU'].items()})}; per-token same batch "
                f"{json.dumps({k: round(x, 2) for k, x in v['r_GPU_per_token_same_batch'].items()})}"
            ),
            (
                "  block forward ms (ctx 256, BxL):"
                f" {json.dumps({k: (round(x, 2) if isinstance(x, float) else x) for k, x in block_ms.items()})}"
            ),
        ]
    lines += [
        "",
        "## 10. Cross-family table (A-X): Qwen v7 vs Llama",
        "| item | Qwen 0.5B→7B (v7) | Llama 1B→8B (this run) |",
        "|---|---|---|",
    ]
    lines += [f"| {k} | {f3(v[0])} | {f3(v[1])} |" for k, v in res["A-X"]["rows"].items()]
    done_files = sorted(glob.glob(f"{run_dir}/A*.done"))
    total = sum(float(open(p).read().strip().rstrip("s")) for p in done_files)
    lines += [
        "",
        "## 11. Deviations, bug fixes, environment",
        "Deviations: see preregistration/v8_1/SPEC_DEVIATIONS.md.",
        f"GPU {env.get('gpu')}, driver {env.get('driver')}, CUDA {env.get('cuda')}, torch {env.get('torch')},"
        f" transformers {env.get('transformers')}, dtype {stage0['dtype']}, acceleration {stage0['acceleration']}. Peak"
        f" VRAM GB per stage: {vram}. GPU stage hours: "
        + ", ".join(
            f"{os.path.basename(p)[:-5]} {float(open(p).read().strip().rstrip('s')) / 3600:.2f}" for p in done_files
        )
        + f"; total {total / 3600:.2f} h.",
    ]
    open(f"{out_dir}/results_A.md", "w").write("\n".join(lines) + "\n")
