"""Study 2 analysis (Study 2 SPEC Sections 7 and 9.1, stage C5). CPU only; reads only saved files.

Writes ``results_C.json``, ``results_C.md`` and ``figures/*.csv`` (Pareto per setting, price sweep,
regime map) into ``out_dir`` (default: the run folder). TEST reads of this stage are logged in
``<out_dir>/test_loads.log``.
"""

from __future__ import annotations

import csv
import datetime
import json
import os

import numpy as np

from ..core.formatting import ci, ci6, code_sha256, f3, spec_sha256
from ..core.ltt import EPSILONS, N_CAL_RESPLIT, PRIMARY_EPSILON, accept, ltt_threshold, resplit_test
from ..core.regime import oracle_accept_rate
from ..core.stats import (
    N_BOOTSTRAP,
    auroc_ci,
    auroc_diff_ci,
    bootstrap_indices,
    mean_diff_ci,
    pareto_frontier,
    ratio_ci,
)
from ..providers.api_client import cached_records, model_dirname, response_text, total_spend
from ..registration.prediction_files import prediction_record, sha256_file, to_json_value
from ..tasks.answers import DATASETS, answers_equal, parse_answer
from . import verdict as rules
from .methods import METHODS, api_cost_scores, cost_components, fit_api_cost_scorers, logprob_availability, method_cost
from .setting import load_setting

PRICE_SWEEP_R = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]
# Post-hoc GSM8K robustness re-split of the official TEST (added 2026-11-14, report only, not in DECISION).
ROBUST_N_SPLITS, ROBUST_N_CAL, ROBUST_SEED0 = 1000, 500, 7000
# Report-only rent sensitivity (USD/h, added 2026-11-13); the primary rent is RENT_USD_PER_HOUR of the config.
SENSITIVITY_RENTS = [0.20, 0.40]
ALLOWED_TEST_STAGES = {"C1", "C3-TEST", "C4-L5-TEST", "C5"}
C10_MIN_SHARE = 0.98
MAX_C10_FAILURES = 3


def pass_fail(b) -> str:
    return "PASS" if b else "FAIL"


def analyze_setting(run_dir: str, key: str, s: dict, n_boot: int, test_log_path: str) -> dict:
    """All Study 2 tables of one setting (large model x dataset): C-D, C-S, C-G, C-$, C-L, C-R."""
    model, dataset = s["model"], s["ds"]
    frozen = s["scorers"]
    dev = load_setting(run_dir, model, dataset, "dev", "C5", test_log_path=test_log_path)
    cal = load_setting(run_dir, model, dataset, "cal", "C5", test_log_path=test_log_path)
    test = load_setting(run_dir, model, dataset, "test", "C5", test_log_path=test_log_path)
    refit = fit_api_cost_scorers(dev)
    scorers_same = all(
        np.allclose(np.asarray(refit[k][f], float), np.asarray(frozen[k][f], float), atol=1e-8)
        for k in ("P3", "P8")
        for f in ("mean", "scale", "coef", "intercept")
    ) and np.allclose(refit["P4"]["coef"], frozen["P4"]["coef"], atol=1e-6)
    s_cal, s_test = api_cost_scores(cal, frozen), api_cost_scores(test, frozen)
    thresholds = {m: {str(e): ltt_threshold(s_cal[m], cal["D"], e) for e in EPSILONS} for m in s_cal}
    thresholds_same = all(thresholds[m] == s["methods"][m]["t_hat"] for m in thresholds)
    agree = 1 - test["D"]
    resamples = bootstrap_indices(test["n"], 0, n_boot)
    out = {
        "model": model,
        "role": s["role"],
        "ds": dataset,
        "consistency": {
            "scorers_equal_prediction_file": bool(scorers_same),
            "t_hat_equal_prediction_file": bool(thresholds_same),
        },
    }

    # C-D descriptives
    def describe(d):
        return {
            "n": d["n"],
            "acc_small": float(d["Zs"].mean()),
            "acc_large": float(d["Zl"].mean()),
            "P(D=0)": float(1 - d["D"].mean()),
            "trunc_small": float(d["trunc_s"].mean()),
            "trunc_large": float(d["G_trunc"].mean()),
            "parse_fail_small": float(d["a_s_none"].mean()),
            "parse_fail_large": float(d["a_l_none"].mean()),
            "tokens": {k: float(d[k].mean()) for k in ("G_in", "G_out", "V_in", "V_out", "S_in", "S_out")},
            "local_s_per_q": d["local_s_per_q"],
            "latency_s": {
                c: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))} for c, v in d["lat"].items()
            },
            "provider_model": d["provider_model"],
            "c10_share": logprob_availability(d),
        }

    out["C-D"] = {k: describe(d) for k, d in (("dev", dev), ("cal", cal), ("test", test))}

    # C-S signal
    a_oracle = oracle_accept_rate(float(agree.mean()), PRIMARY_EPSILON)
    out["C-S"] = {
        "auroc": {m: auroc_ci(agree, s_test[m], resamples) for m in s_test},
        "V5-max(P3,P6)": auroc_diff_ci(agree, s_test["P2"], [s_test["P3"], s_test["P6"]], resamples),
        "V5-P5": auroc_diff_ci(agree, s_test["P2"], [s_test["P5"]], resamples),
        "V5-P7": auroc_diff_ci(agree, s_test["P2"], [s_test["P7"]], resamples),
        "P8-P5": auroc_diff_ci(agree, s_test["P8"], [s_test["P5"]], resamples),
        "oracle_accept": a_oracle,
        "accept": {m: float(accept(s_test[m], thresholds[m][str(PRIMARY_EPSILON)]).mean()) for m in s_test},
    }
    out["C-S"]["ratio_to_oracle"] = {
        m: v / a_oracle if a_oracle else float("nan") for m, v in out["C-S"]["accept"].items()
    }

    # C-G guarantee
    acc_large = float(test["Zl"].mean())
    at_threshold = {}
    for m in s_test:
        at_threshold[m] = {}
        for e in EPSILONS:
            accepted = accept(s_test[m], thresholds[m][str(e)])
            acc = float(np.where(accepted, test["Zs"], test["Zl"]).mean())
            at_threshold[m][str(e)] = {
                "t_hat": thresholds[m][str(e)],
                "accept": float(accepted.mean()),
                "risk": float((accepted & (test["D"] == 1)).mean()),
                "acc": acc,
                "drop_pt": (acc_large - acc) * 100,
            }
    out["C-G"] = {
        "at_t_hat": at_threshold,
        "resplit": {m: resplit_test(np.r_[s_cal[m], s_test[m]], np.r_[cal["D"], test["D"]]) for m in s_test},
    }

    # C-$ cost (TEST, primary epsilon)
    costs_parts = test["C"]
    costs, costs_no_local, accuracy, accepted_by = {}, {}, {}, {}
    for m in METHODS:
        accepted = accept(s_test[m], thresholds[m][str(PRIMARY_EPSILON)]) if m != "P1" else np.zeros(test["n"], bool)
        accepted_by[m] = accepted
        costs[m] = method_cost(m, accepted, costs_parts)
        costs_no_local[m] = method_cost(m, accepted, costs_parts, local=False)
        accuracy[m] = float(np.where(accepted, test["Zs"], test["Zl"]).mean())
    frontier = pareto_frontier({m: float(costs[m].mean()) for m in METHODS}, accuracy)
    out["C-$"] = {
        m: {
            "usd_per_q": float(costs[m].mean()),
            "ratio_vs_P1": ratio_ci(costs[m], costs["P1"], resamples),
            "ratio_vs_P1_no_local": float(costs_no_local[m].mean() / costs_no_local["P1"].mean()),
            "diff_vs_P1": mean_diff_ci(costs[m], costs["P1"], resamples),
            "acc": accuracy[m],
            "total_usd": float(costs[m].sum()),
            "pareto": bool(frontier[m]),
        }
        for m in METHODS
    }
    # rent sensitivity (report only): same answers and thresholds, local cost = measured seconds x other rent
    out["C-$_rent_sens"] = {}
    for rent in SENSITIVITY_RENTS:
        parts = cost_components(test, {k: v * rent / 3600.0 for k, v in test["local_s_per_q"].items()})
        rent_costs = {m: method_cost(m, accepted_by[m], parts) for m in METHODS}
        rent_frontier = pareto_frontier({m: float(rent_costs[m].mean()) for m in METHODS}, accuracy)
        out["C-$_rent_sens"][str(rent)] = {
            m: {
                "usd_per_q": float(rent_costs[m].mean()),
                "ratio_vs_P1": ratio_ci(rent_costs[m], rent_costs["P1"], resamples),
                "diff_vs_P1": mean_diff_ci(rent_costs[m], rent_costs["P1"], resamples),
                "acc": accuracy[m],
                "pareto": bool(rent_frontier[m]),
            }
            for m in METHODS
        }

    # C-L latency (report): local parts = measured batched seconds per question
    local_s, latency = test["local_s_per_q"], test["lat"]
    end_to_end = {
        "P1": latency["G"],
        "P2": local_s["greedy"] + latency["V"] + (~accepted_by["P2"]) * latency["G"],
        "P5": local_s["greedy"] + local_s["sc"] + (~accepted_by["P5"]) * latency["G"],
        "P8": local_s["greedy"] + local_s["sc"] + latency["V"] + (~accepted_by["P8"]) * latency["G"],
    }
    out["C-L"] = {
        m: {"median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90))} for m, v in end_to_end.items()
    }

    # C-R regime
    mean_gen_cost = float(costs_parts["G"].mean())
    observed = {m: float(costs[m].mean()) / mean_gen_cost for m in METHODS}
    rows = {}
    for m in METHODS[1:]:
        accepted = accepted_by[m]
        kappa_observed = float(costs_parts["G"][~accepted].mean() / mean_gen_cost) if (~accepted).any() else 1.0
        predicted = s["methods"][m]
        rows[m] = {
            "pred_ratio": predicted["pred_ratio"],
            "pred_ratio_kappa1": predicted["pred_ratio_kappa1"],
            "obs_ratio": observed[m],
            "abs_err": abs(predicted["pred_ratio"] - observed[m]),
            "abs_err_kappa1": abs(predicted["pred_ratio_kappa1"] - observed[m]),
            "kappa_pred": predicted["kappa"],
            "kappa_obs": kappa_observed,
            "a_cal": predicted["a"],
            "a_test": float(accepted.mean()),
        }
    observed_winner = min(METHODS, key=lambda m: observed[m])
    diff = float(costs["P2"].mean() - costs["P1"].mean())
    sweep = []
    for r in PRICE_SWEEP_R:
        parts = cost_components(test, test["lc"], test["p_in"], r * test["p_in"])
        sweep.append(
            {"r": r, "P2_over_P1": float(method_cost("P2", accepted_by["P2"], parts).mean() / parts["G"].mean())}
        )
    break_even = None
    for a, b in zip(sweep, sweep[1:]):
        if (a["P2_over_P1"] - 1) * (b["P2_over_P1"] - 1) <= 0 and a["P2_over_P1"] != b["P2_over_P1"]:
            break_even = a["r"] + (1 - a["P2_over_P1"]) * (b["r"] - a["r"]) / (b["P2_over_P1"] - a["P2_over_P1"])
            break
    out["C-R"] = {
        "r": s["r"],
        "a_cal_P2": s["methods"]["P2"]["a"],
        "a_star_P2": s["a_star_P2"],
        "m": s["m"],
        "scorable": abs(s["m"]) >= 0.05,
        "pred_sign": s["predicted_sign_P2_minus_P1"],
        "obs_sign": "-" if diff < 0 else "+",
        "sign_correct": (diff < 0) == (s["predicted_sign_P2_minus_P1"] == "-"),
        "pred_winner": s["predicted_winner"],
        "obs_winner": observed_winner,
        "methods": rows,
        "price_sweep": sweep,
        "break_even_r": break_even,
    }
    out["c10_share_all"] = float(np.mean([c != "neither" for d in (dev, cal, test) for c in d["lo_case"]]))
    out["c10_ok"] = out["c10_share_all"] >= C10_MIN_SHARE
    _, inverse, counts = np.unique(
        test["lo"], return_inverse=True, return_counts=True
    )  # rounded provider logprobs give ties
    out["V5_ties_test"] = {
        "n": test["n"],
        "tied": int((counts[inverse] > 1).sum()),
        "share": float((counts[inverse] > 1).mean()),
        "distinct_values": int(len(counts)),
    }
    if (
        dataset == "gsm8k"
    ):  # post-hoc robustness (report only): CAL 500 drawn from the official TEST, evaluated on the other 819
        n_cal = min(ROBUST_N_CAL, test["n"] // 2)
        per_cell = {(m, e): [] for m in METHODS[1:] for e in EPSILONS}
        for j in range(ROBUST_N_SPLITS):
            perm = np.random.default_rng(ROBUST_SEED0 + j).permutation(test["n"])
            cal_idx, eval_idx = perm[:n_cal], perm[n_cal:]
            eval_costs = {k: v[eval_idx] for k, v in costs_parts.items()}
            eval_disagree = test["D"][eval_idx]
            eval_gen = float(eval_costs["G"].mean())
            for m in METHODS[1:]:
                for e in EPSILONS:
                    accepted = accept(s_test[m][eval_idx], ltt_threshold(s_test[m][cal_idx], test["D"][cal_idx], e))
                    risk = float((accepted & (eval_disagree == 1)).mean())
                    per_cell[(m, e)].append(
                        (
                            risk > e,
                            risk,
                            float(accepted.mean()),
                            float(method_cost(m, accepted, eval_costs).mean()) / eval_gen,
                        )
                    )
        out["robust_gsm8k_test_resplit"] = [
            {
                "method": m,
                "eps": e,
                "n_cal": int(n_cal),
                "n_eval": int(test["n"] - n_cal),
                "n_split": ROBUST_N_SPLITS,
                **dict(zip(("violation", "risk", "accept", "cost_ratio_vs_P1"), np.array(v, float).mean(0).tolist())),
            }
            for (m, e), v in per_cell.items()
        ]
    out["first_test_ts"] = test["first_ts"]
    out["pareto_rows"] = [
        {"method": m, "usd_per_q": float(costs[m].mean()), "acc": accuracy[m], "frontier": bool(frontier[m])}
        for m in METHODS
    ]
    out["_cal"], out["_te"], out["_s_cal"], out["_s_te"] = cal, test, s_cal, s_test
    return out


def read_test_log_stages(paths: list[str]) -> list[str]:
    """Sorted set of stages that read TEST, from one or more test_loads.log files."""
    lines = []
    for p in dict.fromkeys(paths):
        if os.path.exists(p):
            lines += open(p).read().splitlines()
    return sorted({line.split("stage=")[1].split()[0] for line in lines if "stage=" in line})


def analyze_api_cost(
    run_dir: str,
    out_dir: str | None = None,
    run_dir_a_results: str | None = None,
    spec_path: str | None = None,
    n_boot: int = N_BOOTSTRAP,
) -> dict:
    """Every Study 2 table, checks C6', C9-C12, the Study 2 hypothesis rows, rent sensitivity and figures.

    Parameters
    ----------
    run_dir : str
        Study 2 run folder (``small/``, ``api/``, ``config_C.json``, ``predictions_C*.json``, ``STATUS.txt``).
    out_dir : str, optional
        Output folder (default: ``run_dir``).
    run_dir_a_results : str, optional
        Folder with ``results_A.json`` (adds the round 2 GPU point to the regime map).
    """
    out_dir = out_dir or run_dir
    os.makedirs(out_dir, exist_ok=True)
    test_log = f"{out_dir}/test_loads.log"

    def load(p, default=None):
        return json.load(open(p)) if os.path.exists(p) else default

    config, resolved = load(f"{run_dir}/config_C.json"), load(f"{run_dir}/models_resolved.json")
    pred, pred_l5 = load(f"{run_dir}/predictions_C.json"), load(f"{run_dir}/predictions_C_L5.json")
    status = open(f"{run_dir}/STATUS.txt").read() if os.path.exists(f"{run_dir}/STATUS.txt") else ""
    settings = dict(pred["settings"]) | (dict(pred_l5["settings"]) if pred_l5 else {})
    res = {
        "date": datetime.date.today().isoformat(),
        "code_sha256": code_sha256(),
        "spec_sha256": spec_sha256(spec_path),
        "settings": {},
    }
    for key, s in settings.items():
        try:
            res["settings"][key] = analyze_setting(run_dir, key, s, n_boot, test_log)
            print(f"analysed {key}", flush=True)
        except RuntimeError as e:
            res["settings"][key] = {"missing": str(e), "role": s["role"], "ds": s["ds"], "model": s["model"]}
            print(f"MISSING {key}: {e}", flush=True)
    by_key = res["settings"]
    ok = {k: v for k, v in by_key.items() if "missing" not in v}
    in_sample = [k for k in settings if not k.startswith("L5|")]
    l5 = [k for k in settings if k.startswith("L5|")]

    # C-T transfer (report only): P2 t_hat from dataset X CAL applied to dataset Y TEST
    res["C-T"] = []
    for role in sorted({k.split("|")[0] for k in ok}):
        for x in DATASETS:
            for y in DATASETS:
                kx, ky = f"{role}|{x}", f"{role}|{y}"
                if x == y or kx not in ok or ky not in ok:
                    continue
                for e in EPSILONS:
                    t = ltt_threshold(ok[kx]["_s_cal"]["P2"], ok[kx]["_cal"]["D"], e)
                    accepted = accept(ok[ky]["_s_te"]["P2"], t)
                    risk = float((accepted & (ok[ky]["_te"]["D"] == 1)).mean())
                    res["C-T"].append(
                        {
                            "model": role,
                            "from": x,
                            "to": y,
                            "eps": e,
                            "t_hat": t,
                            "accept": float(accepted.mean()),
                            "risk": risk,
                            "violates": risk > e,
                        }
                    )

    # checks
    checks = {}
    c1 = load(f"{run_dir}/checks_C1.json", {})
    stages = read_test_log_stages([f"{run_dir}/test_loads.log", test_log])
    checks["C6' data"] = {
        "ok": bool(c1) and all(v["ok"] for v in c1.values()) and set(stages) <= ALLOWED_TEST_STAGES and len(c1) == 3,
        "value": {"per_dataset": c1, "TEST read by stages": stages, "allowed": sorted(ALLOWED_TEST_STAGES)},
    }
    c9 = {}
    for key, v in ok.items():
        folder = f"{run_dir}/api/{model_dirname(v['model'])}"
        repeats = cached_records(f"{folder}/{v['ds']}_dev_Grep.jsonl")
        first = cached_records(f"{folder}/{v['ds']}_dev_G.jsonl")
        pairs = [
            (first[k.replace("|Grep|", "|G|")], r) for k, r in repeats.items() if k.replace("|Grep|", "|G|") in first
        ]

        def same_final_answer(a, b, ds=v["ds"]):
            x, y = parse_answer(ds, response_text(a)), parse_answer(ds, response_text(b))
            return answers_equal(ds, x, y) or (x is None and y is None)

        c9[key] = {
            "n": len(pairs),
            "final_answer_agreement": float(np.mean([same_final_answer(a, b) for a, b in pairs])) if pairs else None,
        }
    checks["C9 determinism (report)"] = {"ok": True, "value": c9}
    c10 = {k: v["c10_share_all"] for k, v in ok.items()}
    c10_failing = [k for k, v in ok.items() if not v["c10_ok"]] + [k for k in by_key if "missing" in by_key[k]]
    checks["C10 logprob availability (>= 0.98 per setting)"] = {
        "ok": len(c10_failing) <= MAX_C10_FAILURES,
        "value": {"share": c10, "failing_or_missing": c10_failing},
    }
    c11 = {}
    for name, prediction, keys in (("predictions_C", pred, in_sample), ("predictions_C_L5", pred_l5, l5)):
        if prediction is None:
            c11[name] = {"present": False}
            continue
        recorded, hashed_at = prediction_record(f"{run_dir}/STATUS.txt", name)
        digest = sha256_file(f"{run_dir}/{name}.json")
        first = min([ok[k]["first_test_ts"] for k in keys if k in ok and ok[k]["first_test_ts"]], default=None)
        c11[name] = {
            "present": True,
            "hash_recorded": recorded,
            "hash_now": digest,
            "hash_match": recorded == digest,
            "hashed_at": hashed_at,
            "written_at_unix": prediction["written_at_unix"],
            "first_TEST_call": datetime.datetime.fromtimestamp(first).strftime("%Y-%m-%d %H:%M:%S") if first else None,
            "before_first_TEST_call": first is None or prediction["written_at_unix"] < first,
        }
    l5_choice = [line for line in status.splitlines() if line.startswith("L5_CHOSEN")]
    checks["C11 prediction files hashed before TEST calls"] = {
        "ok": (
            all(v.get("hash_match") and v.get("before_first_TEST_call") for v in c11.values() if v["present"])
            and c11["predictions_C"]["present"]
        ),
        "value": c11 | {"L5_choice": l5_choice},
    }
    spend, listed, reported = (
        total_spend(run_dir),
        total_spend(run_dir, "usd_list"),
        total_spend(run_dir, "usd_reported"),
    )
    max_usd = float(config.get("MAX_USD", 30))
    checks["C12 spend"] = {
        "ok": sum(spend.values()) <= max_usd,
        "value": {
            "per_model_usd": spend,
            "total_usd": sum(spend.values()),
            "MAX_USD": max_usd,
            "per_model_list_usd": listed,
            "per_model_reported_usd": reported,
            "total_list_usd": sum(listed.values()),
            "total_reported_usd": sum(reported.values()),
            "reported_over_list": {m: reported.get(m, 0.0) / listed[m] if listed[m] else None for m in listed},
        },
    }
    ties = {}
    for v in ok.values():
        t = ties.setdefault(v["model"], {"n": 0, "tied": 0})
        t["n"] += v["V5_ties_test"]["n"]
        t["tied"] += v["V5_ties_test"]["tied"]
    res["V5_ties_TEST_per_model"] = {m: dict(t, share=t["tied"] / t["n"] if t["n"] else None) for m, t in ties.items()}
    checks["consistency (scorers, t_hat vs prediction file)"] = {
        "ok": all(all(v["consistency"].values()) for v in ok.values()),
        "value": {k: v["consistency"] for k, v in ok.items()},
    }
    res["checks"] = checks
    res["invalid_C"] = (
        not (checks["C6' data"]["ok"] and checks["C11 prediction files hashed before TEST calls"]["ok"])
        or len(c10_failing) > MAX_C10_FAILURES
    )

    # hypotheses (Study 2 side); the SPEC 9.1 rules live in verdict.py
    res["H1_C"] = rules.h1_api_cost(
        {
            k: (
                {
                    "point": ok[k]["C-S"]["V5-max(P3,P6)"][0],
                    "lo": ok[k]["C-S"]["V5-max(P3,P6)"][1],
                    "c10_ok": ok[k]["c10_ok"],
                }
                if k in ok
                else None
            )
            for k in in_sample
        }
    )
    res["H2_C_cells"] = [dict(c, setting=k) for k in ok if ok[k]["c10_ok"] for c in ok[k]["C-G"]["resplit"]["P2"]]
    res["H2_C_excluded_by_C10"] = [k for k in ok if not ok[k]["c10_ok"]]

    def h3_rows(cost_table):
        """H3a / H3b rows from a cost table getter (C-$, or a rent-sensitivity copy)."""

        def per_dataset(role):
            return {
                ds: (
                    rules.h3a_setting(cost_table(f"{role}|{ds}")["P2"]["diff_vs_P1"], ok[f"{role}|{ds}"]["c10_ok"])
                    if f"{role}|{ds}" in ok
                    else False
                )
                for ds in DATASETS
            }

        h3a = rules.h3a(per_dataset("L1")) | {
            "per_dataset": {
                ds: {
                    "pass": v,
                    "diff": cost_table(f"L1|{ds}")["P2"]["diff_vs_P1"] if f"L1|{ds}" in ok else [float("nan")] * 3,
                }
                for ds, v in per_dataset("L1").items()
            }
        }
        h3b = {}
        for ds in DATASETS:
            k = f"L1|{ds}"
            if k not in ok:
                h3b[ds] = {}
                continue
            table = cost_table(k)
            h3b[ds] = {
                "P2_frontier": table["P2"]["pareto"] and ok[k]["c10_ok"],
                "P8_frontier": table["P8"]["pareto"] and ok[k]["c10_ok"],
                "cheapest_rival": min(
                    (m for m in METHODS if m not in ("P2", "P8")), key=lambda m: table[m]["usd_per_q"]
                ),
            }
        return {
            "H3a": h3a,
            "H3b": rules.h3b(h3b) | {"per_dataset": h3b},
            "H3a_fails_L1_and_L2_all_datasets": (
                not any(per_dataset("L1").values()) and not any(per_dataset("L2").values())
            ),
        }

    res.update(h3_rows(lambda k: ok[k]["C-$"]))
    res["rent_sensitivity"] = {
        "note": "sensitivity, not used in DECISION",
        "primary_rent": config.get("RENT_USD_PER_HOUR"),
        "rents": {str(r): h3_rows(lambda k, r=r: ok[k]["C-$_rent_sens"][str(r)]) for r in SENSITIVITY_RENTS},
    }

    def signs(keys):
        return [{"m": ok[k]["C-R"]["m"], "sign_correct": ok[k]["C-R"]["sign_correct"]} for k in keys if k in ok]

    h4 = rules.h4(signs(in_sample), signs(l5), True)
    all_methods = [v for k in ok for v in ok[k]["C-R"]["methods"].values()]
    res["H4_C"] = {
        **{
            k: h4[k]
            for k in (
                "in_sample_scorable",
                "in_sample_correct",
                "evaluable",
                "in_sample_pass",
                "L5_settings",
                "L5_scorable",
                "L5_sign_errors",
                "L5_pass",
            )
        },
        "calibration": {
            "abs_err_le_0.10": sum(v["abs_err"] <= 0.10 for v in all_methods),
            "n": sum(len(ok[k]["C-R"]["methods"]) for k in ok),
            "mean_abs_err_kappa_aware": float(np.mean([v["abs_err"] for v in all_methods])) if ok else float("nan"),
            "mean_abs_err_kappa1": float(np.mean([v["abs_err_kappa1"] for v in all_methods])) if ok else float("nan"),
        },
    }
    res["L5"] = {"chosen": l5_choice, "candidates_passed": resolved.get("L5_candidates_passed") if resolved else None}

    # figure data
    os.makedirs(f"{out_dir}/figures", exist_ok=True)
    for k, v in ok.items():
        with open(f"{out_dir}/figures/pareto_{k.replace('|', '_')}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, ["method", "usd_per_q", "acc", "frontier"])
            writer.writeheader()
            writer.writerows(v["pareto_rows"])
    with open(f"{out_dir}/figures/price_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "r", "P2_over_P1"])
        for k, v in ok.items():
            for p in v["C-R"]["price_sweep"]:
                writer.writerow([k, p["r"], p["P2_over_P1"]])
    gpu = None
    if run_dir_a_results and os.path.exists(f"{run_dir_a_results}/results_A.json"):
        gpu = json.load(open(f"{run_dir_a_results}/results_A.json")).get("gpu_point")
    with open(f"{out_dir}/figures/regime_map.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "part", "r", "a", "a_star", "observed_winner_P2_vs_P1"])
        for k, v in ok.items():
            writer.writerow(
                [
                    k,
                    "C",
                    v["C-R"]["r"],
                    v["C-R"]["a_cal_P2"],
                    v["C-R"]["a_star_P2"],
                    "P2" if v["C-R"]["obs_sign"] == "-" else "P1",
                ]
            )
        if gpu:
            writer.writerow(
                ["Part A GPU (Llama 1B->8B)", "A", gpu["r_GPU_1"], gpu["a"], "", gpu["observed_winner_M5_vs_M3"]]
            )
    for v in ok.values():
        for x in ("_cal", "_te", "_s_cal", "_s_te"):
            v.pop(x)
    json.dump(res, open(f"{out_dir}/results_C.json", "w"), indent=1, default=to_json_value)
    write_markdown(out_dir, res, config, status)
    return res


def write_markdown(out_dir: str, res: dict, config: dict, status: str) -> None:
    """results_C.md: the same numbers as results_C.json, as tables."""
    settings = {k: v for k, v in res["settings"].items() if "missing" not in v}
    cells_h2 = res["H2_C_cells"]
    lines = [
        "# Part C results — small Qwen2.5-7B local; L1–L5 via API; GSM8K, MATH-500, TriviaQA",
        "",
        (
            f"Date {res['date']}. Produced by `vte_cascade.analysis.part_c` from saved files. code sha256"
            f" {res['code_sha256'][:16]}.., SPEC.md sha256 {res['spec_sha256'][:16]}.."
        ),
        f"Settings analysed: {len(settings)} of {len(res['settings'])}"
        + (
            f"; MISSING: {[k for k in res['settings'] if k not in settings]}"
            if len(settings) < len(res["settings"])
            else ""
        ),
        "",
        "## 1. Hypothesis rows (Part C side)",
        "| hypothesis | result | numbers |",
        "|---|---|---|",
        (
            f"| H1-C signal | {pass_fail(res['H1_C']['pass'])} | V5 − max(P3,P6): point > 0 in"
            f" {res['H1_C']['point_gt0']}/12, CI > 0 in {res['H1_C']['ci_gt0']}/12 (need 9 and 6) |"
        ),
        (
            f"| H2-C cells (P2) | see DECISION.md | {len(res['H2_C_cells'])} cells; share ≤ 0.13:"
            f" {f3(np.mean([c['violation'] <= 0.13 for c in cells_h2]) if cells_h2 else float('nan'))};"
            f" max {f3(max([c['violation'] for c in res['H2_C_cells']], default=float('nan')))}; excluded by C10:"
            f" {res['H2_C_excluded_by_C10']} |"
        ),
        f"| H3a pays (L1) | {pass_fail(res['H3a']['pass'])} | "
        + "; ".join(
            f"{ds}: P2 − P1 USD/q {ci6(v['diff'])} {'pass' if v['pass'] else 'fail'}"
            for ds, v in res["H3a"]["per_dataset"].items()
        )
        + " |",
        f"| H3b competitive (L1) | {pass_fail(res['H3b']['pass'])} | "
        + "; ".join(
            f"{ds}: P2 {v.get('P2_frontier')}, P8 {v.get('P8_frontier')}, cheapest rival {v.get('cheapest_rival')}"
            for ds, v in res["H3b"]["per_dataset"].items()
        )
        + " |",
        (
            f"| H4-C regime | in-sample {pass_fail(res['H4_C']['in_sample_pass'])}, L5"
            f" {pass_fail(res['H4_C']['L5_pass'])} | in-sample"
            f" {res['H4_C']['in_sample_correct']}/{res['H4_C']['in_sample_scorable']} scorable correct (evaluable:"
            f" {res['H4_C']['evaluable']}); L5 sign errors {res['H4_C']['L5_sign_errors']} of"
            f" {res['H4_C']['L5_scorable']} scorable |"
        ),
        "",
        f"L5: {res['L5']['chosen']}; candidates that passed the smoke test: {res['L5']['candidates_passed']}",
        "",
        "## 2. Setup and checks",
        (
            f"Provider {config.get('provider')} (one pinned endpoint per model, no fallbacks); prices verified on"
            f" {config.get('prices_verified_on')}; RENT_USD_PER_HOUR {config.get('RENT_USD_PER_HOUR')}; MAX_USD"
            f" {config.get('MAX_USD')}."
        ),
        "| model | provider endpoint | quantisation | p_in USD/1M | p_out USD/1M | r |",
        "|---|---|---|---|---|---|",
    ]
    for m, p in config["prices"].items():
        if p.get("in"):
            lines.append(
                f"| {m} | {p.get('provider_tag', '-')} | {p.get('quantization', '-')} | {p['in']} | {p['out']} |"
                f" {p['out'] / p['in']:.2f} |"
            )
    lines += ["", "| check | pass? | value |", "|---|---|---|"]
    lines += [
        f"| {k} | {pass_fail(v['ok'])} | {json.dumps(v['value'], default=str)[:600]} |"
        for k, v in res["checks"].items()
    ]
    lines += [
        "",
        "## 3. Descriptives (C-D)",
        (
            "| setting | set | n | acc small | acc large | P(D=0) | trunc s/l | parse-fail s/l | G in/out tok | V in"
            " tok | S out tok | local s/q (greedy, sc, tf, hidden) | API latency median/p90 G, V (s) | C10 share |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in settings.items():
        for split, d in v["C-D"].items():
            local, lat = d["local_s_per_q"], d["latency_s"]
            lines.append(
                f"| {k} | {split} | {d['n']} | {f3(d['acc_small'])} | {f3(d['acc_large'])} | {f3(d['P(D=0)'])} |"
                f" {f3(d['trunc_small'])}/{f3(d['trunc_large'])} |"
                f" {f3(d['parse_fail_small'])}/{f3(d['parse_fail_large'])} |"
                f" {d['tokens']['G_in']:.0f}/{d['tokens']['G_out']:.0f} | {d['tokens']['V_in']:.0f} |"
                f" {d['tokens']['S_out']:.1f} | {local.get('greedy', 0):.2f}, {local.get('sc', 0):.2f},"
                f" {local.get('tf', 0):.3f}, {local.get('hidden', 0):.3f} |"
                f" {lat['G']['median']:.1f}/{lat['G']['p90']:.1f}, {lat['V']['median']:.2f}/{lat['V']['p90']:.2f} |"
                f" {f3(d['c10_share'])} |"
            )
    lines += [
        "",
        "## 4. Signal (C-S), TEST, AUROC for D = 0",
        (
            "| large | dataset | V5 (P2) | P3 | P4 | P5 | P6 | P7 | P8 | V5 − max(P3,P6) [CI] | V5 − P5 [CI] | V5 − P7"
            " [CI] | P8 − P5 [CI] |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in settings.values():
        a = v["C-S"]["auroc"]
        lines.append(
            f"| {v['role']} {v['model']} | {v['ds']} | "
            + " | ".join(f3(a[m][0]) for m in ("P2", "P3", "P4", "P5", "P6", "P7", "P8"))
            + f" | {ci(v['C-S']['V5-max(P3,P6)'])} | {ci(v['C-S']['V5-P5'])} | {ci(v['C-S']['V5-P7'])} |"
            f" {ci(v['C-S']['P8-P5'])} |"
        )
    lines += [
        "",
        "Accept rate at ε = 0.05 on TEST (ratio to oracle):",
        "| setting | " + " | ".join(METHODS[1:]) + " |",
        "|---|" + "---|" * 7,
    ]
    for k, v in settings.items():
        lines.append(
            f"| {k} | "
            + " | ".join(f"{f3(v['C-S']['accept'][m])} ({f3(v['C-S']['ratio_to_oracle'][m])})" for m in METHODS[1:])
            + " |"
        )
    lines += [
        "",
        "## 5. Guarantee (C-G): t_hat from CAL, TEST at ε = 0.05",
        "| setting | method | t_hat | accept | TEST risk | accuracy | drop vs P1 (pt) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in settings.items():
        for m, r in v["C-G"]["at_t_hat"].items():
            x = r[str(PRIMARY_EPSILON)]
            lines.append(
                f"| {k} | {m} | {f3(x['t_hat'])} | {f3(x['accept'])} | {f3(x['risk'])} | {f3(x['acc'])} |"
                f" {x['drop_pt']:.2f} |"
            )
    lines += [
        "",
        "Re-split test (SPEC 2.6), P2: violation rate / mean risk / mean accept",
        "| setting | n_cal | ε=0.03 | ε=0.05 | ε=0.10 |",
        "|---|---|---|---|---|",
    ]
    for k, v in settings.items():
        cells = v["C-G"]["resplit"]["P2"]
        for n_cal in N_CAL_RESPLIT:
            lines.append(
                f"| {k} | {n_cal} | "
                + " | ".join(
                    next(
                        f"{f3(c['violation'])} / {f3(c['risk'])} / {f3(c['accept'])}"
                        for c in cells
                        if c["n_cal"] == n_cal and c["eps"] == e
                    )
                    for e in EPSILONS
                )
                + " |"
            )
    lines += [
        "",
        "## 6. Cost (C-$), TEST, ε = 0.05",
        (
            "| large | dataset | method | USD/question (with local) | ratio vs P1 [CI] | ratio without local | accuracy"
            " | on Pareto frontier? |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in settings.values():
        for m, c in v["C-$"].items():
            lines.append(
                f"| {v['role']} | {v['ds']} | {m} | {c['usd_per_q']:.6f} | {ci(c['ratio_vs_P1'])} |"
                f" {f3(c['ratio_vs_P1_no_local'])} | {f3(c['acc'])} | {'yes' if c['pareto'] else 'no'} |"
            )
    lines += [
        "",
        "## 7. Latency (C-L, report): seconds per question (local parts = batched seconds per question)",
        "| setting | P1 median/p90 | P2 | P5 | P8 |",
        "|---|---|---|---|---|",
    ]
    for k, v in settings.items():
        lines.append(
            f"| {k} | "
            + " | ".join(f"{v['C-L'][m]['median_s']:.1f}/{v['C-L'][m]['p90_s']:.1f}" for m in ("P1", "P2", "P5", "P8"))
            + " |"
        )
    lines += [
        "",
        "## 8. Regime (C-R)",
        (
            "| large | dataset | r | a (CAL) | a*(r) | κ pred / obs (P2) | predicted P2 ratio | observed | m | sign"
            " correct? | pred / obs winner | break-even r |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in settings.values():
        c = v["C-R"]
        p2 = c["methods"]["P2"]
        lines.append(
            f"| {v['role']} | {v['ds']} | {c['r']:.2f} | {f3(c['a_cal_P2'])} | {f3(c['a_star_P2'])} |"
            f" {f3(p2['kappa_pred'])} / {f3(p2['kappa_obs'])} | {f3(p2['pred_ratio'])} | {f3(p2['obs_ratio'])} |"
            f" {c['m']:+.3f}{'' if c['scorable'] else ' (too close)'} | {'yes' if c['sign_correct'] else 'NO'} |"
            f" {c['pred_winner']} / {c['obs_winner']} | {f3(c['break_even_r'])} |"
        )
    calibration = res["H4_C"]["calibration"]
    lines += [
        (
            "Calibration (report): |predicted − observed| ≤ 0.10 in"
            f" {calibration['abs_err_le_0.10']}/{calibration['n']} method-settings; mean |error| κ-aware"
            f" {f3(calibration['mean_abs_err_kappa_aware'])} vs κ = 1 {f3(calibration['mean_abs_err_kappa1'])}."
        ),
        (
            "Predicted vs observed ratio for every method: results_C.json → settings → C-R → methods. Price sweep:"
            " figures/price_sweep.csv. Regime map (incl. Part A GPU point): figures/regime_map.csv."
        ),
        "",
        "## 9. Transfer (C-T, report only): P2 t_hat from one dataset's CAL applied to another dataset's TEST",
        "| model | from → to | ε | t_hat | accept | realised risk | > ε? |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {t['model']} | {t['from']} → {t['to']} | {t['eps']} | {f3(t['t_hat'])} | {f3(t['accept'])} |"
        f" {f3(t['risk'])} | {'yes' if t['violates'] else 'no'} |"
        for t in res["C-T"]
    ]
    spend = res["checks"]["C12 spend"]["value"]
    lines += [
        "",
        "## 10. Deviations, environment, API spend",
        (
            "API spend per model (USD, counted = max of list price and reported cost per call):"
            f" {json.dumps({k: round(v, 4) for k, v in spend['per_model_usd'].items()})}; total"
            f" {spend['total_usd']:.4f} USD (MAX_USD {spend['MAX_USD']})."
        ),
        "| model | list-price USD | reported usage.cost USD | reported / list |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {m} | {v:.4f} | {spend['per_model_reported_usd'].get(m, 0.0):.4f} | "
        f"{f3(spend['reported_over_list'][m]) if spend['reported_over_list'][m] is not None else '-'} |"
        for m, v in spend["per_model_list_usd"].items()
    ]
    lines += [
        "",
        (
            "V5 log-odds ties on TEST (report; some providers round logprobs): share of TEST questions whose V5"
            " log-odds equals that of another question in the same setting"
        ),
        "| model | TEST questions | tied | share |",
        "|---|---|---|---|",
    ]
    lines += [f"| {m} | {t['n']} | {t['tied']} | {f3(t['share'])} |" for m, t in res["V5_ties_TEST_per_model"].items()]
    lines += [
        "",
        "Stage log (STATUS.txt):",
        "```",
        status.strip(),
        "```",
        "Deviations: see preregistration/v8_1/SPEC_DEVIATIONS.md.",
    ]
    sens = res["rent_sensitivity"]

    def h3_line(h):
        return (
            f"{pass_fail(h['H3a']['pass'])} | "
            + "; ".join(f"{ds}: {ci6(v['diff'])}" for ds, v in h["H3a"]["per_dataset"].items())
            + f" | {pass_fail(h['H3b']['pass'])} | "
            + "; ".join(
                f"{ds}: P2 {v.get('P2_frontier')}, P8 {v.get('P8_frontier')}"
                for ds, v in h["H3b"]["per_dataset"].items()
            )
            + " |"
        )

    lines += [
        "",
        "## 11. Rent sensitivity — sensitivity, not used in DECISION",
        (
            "Report only (added 2026-11-13, before any API TEST call). DECISION.md and sections 1–10 use the primary"
            f" rent {sens['primary_rent']} USD/h (the rent actually paid). Here only the local cost (measured batched"
            " seconds × rent) changes; answers, scores and thresholds are the same."
        ),
        "| rent USD/h | H3a (L1) | P2 − P1 USD/q [CI] | H3b (L1) | frontier P2, P8 |",
        "|---|---|---|---|---|",
        f"| {sens['primary_rent']} (primary) | " + h3_line(res),
    ] + [f"| {r} | " + h3_line(h) for r, h in sens["rents"].items()]
    for r in sens["rents"]:
        lines += [
            "",
            f"Cost (C-$) at rent {r} USD/h, TEST, ε = 0.05",
            (
                "| large | dataset | method | USD/question (with local) | ratio vs P1 [CI] | accuracy | on Pareto"
                " frontier? |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for v in settings.values():
            for m, c in v["C-$_rent_sens"][r].items():
                lines.append(
                    f"| {v['role']} | {v['ds']} | {m} | {c['usd_per_q']:.6f} | {ci(c['ratio_vs_P1'])} | {f3(c['acc'])}"
                    f" | {'yes' if c['pareto'] else 'no'} |"
                )
    robust = {k: v for k, v in settings.items() if "robust_gsm8k_test_resplit" in v}
    if robust:
        first = next(iter(robust.values()))
        d = first["C-D"]
        r0 = first["robust_gsm8k_test_resplit"][0]
        lines += [
            "",
            "## 12. GSM8K robustness: CAL drawn from the official TEST — post-hoc, report only, not used in DECISION",
            (
                "Added 2026-11-14 AFTER seeing the results (SPEC_DEVIATIONS.md), because the small model is more"
                f" accurate on the train-based CAL ({f3(d['cal']['acc_small'])}) than on the official TEST"
                f" ({f3(d['test']['acc_small'])}). The train-based CAL is ignored: the official TEST"
                f" ({r0['n_cal'] + r0['n_eval']}) is split {r0['n_split']} times (rng {ROBUST_SEED0}+j) into CAL"
                f" {r0['n_cal']} / evaluation {r0['n_eval']}; t_hat by the same LTT on that CAL. Scorers P3, P4, P8"
                " stay as fitted on the train-based DEV. Values are means over splits: violation = share of splits"
                " with realised risk > ε; cost ratio = method cost / P1 cost on the evaluation part (rent 0.09)."
            ),
            (
                "| large | method | ε=0.03 viol / risk / accept / cost | ε=0.05 viol / risk / accept / cost | ε=0.10"
                " viol / risk / accept / cost |"
            ),
            "|---|---|---|---|---|",
        ]
        for v in robust.values():
            cells = {(x["method"], x["eps"]): x for x in v["robust_gsm8k_test_resplit"]}
            for m in METHODS[1:]:
                lines.append(
                    f"| {v['role']} {v['model']} | {m} | "
                    + " | ".join(
                        f"{f3(cells[(m, e)]['violation'])} / {f3(cells[(m, e)]['risk'])} /"
                        f" {f3(cells[(m, e)]['accept'])} / {f3(cells[(m, e)]['cost_ratio_vs_P1'])}"
                        for e in EPSILONS
                    )
                    + " |"
                )
    open(f"{out_dir}/results_C.md", "w").write("\n".join(lines) + "\n")
