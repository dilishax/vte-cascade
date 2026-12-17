"""Code-task analysis (Study 3 SPEC Sections 7, 8.1 and 9.1, stage K-AN). CPU only; reads saved files, re-executes
programs only in the sandbox (check V3) and in the official EvalPlus evaluator (check V2a).

Writes ``results_code.json``, ``results_code.md`` and ``figures/*.csv`` into ``out_dir``.
"""

from __future__ import annotations

import csv
import datetime
import json
import os

import numpy as np

from ..core.formatting import code_sha256, spec_sha256
from ..core.ltt import EPSILONS, PRIMARY_EPSILON, accept, ltt_threshold, resplit_test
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
from ..registration.freeze import prediction_registration
from ..registration.prediction_files import prediction_record, sha256_file
from ..tasks.code.data import MAX_EXCLUDED_SHARE
from ..tasks.code.labels import disagreement, extract_program, label_programs, official_z
from ..tasks.code.relabel import local_excluded, local_ready
from . import verdict as rules
from .methods import METHODS, SMALL_ONLY, code_scores, cost_components, logprob_availability, method_cost
from .regime import V4_MIN_SHARE
from .setting import CONFIG_NAME, load_code_setting, read_exec, read_small

N_CAL_CODE = [100, 200]  # SPEC 2.8
PRICE_SWEEP_R = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]
SENSITIVITY_RENTS = [0.20, 0.40]
V2_MIN_AGREEMENT, V2_MAX_INFRA = 0.99, 0.01
V3_PAIRS = 100
ALLOWED_TEST_STAGES = {"K1", "K-RELABEL", "K-TEST", "K-AN"}
ALL_SCORES = METHODS[1:] + ["P10_k32"]


def _ratio_rows(test: dict, accepted: dict, parts: dict, accuracy: dict, resamples) -> dict:
    costs = {m: method_cost(m, accepted[m], parts) for m in accepted}
    frontier = pareto_frontier({m: float(costs[m].mean()) for m in METHODS}, {m: accuracy[m] for m in METHODS})
    return {
        m: {
            "usd_per_task": float(costs[m].mean()),
            "ratio_vs_P1": ratio_ci(costs[m], costs["P1"], resamples),
            "diff_vs_P1": mean_diff_ci(costs[m], costs["P1"], resamples),
            "acc": accuracy[m],
            "pareto": bool(frontier.get(m, False)),
            "total_usd": float(costs[m].sum()),
        }
        for m in accepted
    }


def analyze_model(run_dir: str, role: str, s: dict, apriori: dict, n_boot: int, test_log: str) -> dict:
    """K-D, K-S, K-G, K-$, K-R and rent sensitivity for one large model."""
    model = s["model"]
    dev = load_code_setting(run_dir, model, "dev", "K-AN", test_log)
    cal = load_code_setting(run_dir, model, "cal", "K-AN", test_log)
    test = load_code_setting(run_dir, model, "test", "K-AN", test_log)
    scorers = s["scorers"]
    s_cal, s_test = code_scores(cal, scorers), code_scores(test, scorers)
    thresholds = {m: {str(e): ltt_threshold(s_cal[m], cal["D"], e) for e in EPSILONS} for m in s_cal}
    t_same = all(thresholds[m] == s["methods"][m]["t_hat"] for m in s["methods"])
    agree = 1 - test["D"]
    resamples = bootstrap_indices(test["n"], 0, n_boot)
    out = {"model": model, "role": role, "consistency": {"t_hat_equal_prediction_file": bool(t_same)}}

    def describe(d):
        return {
            "n": d["n"],
            "pass1_small": float(d["Zs"].mean()),
            "pass1_large": float(d["Zl"].mean()),
            "P(D=0)": float(1 - d["D"].mean()),
            "trunc_small": float(d["trunc_s"].mean()),
            "trunc_large": float(d["G_trunc"].mean()),
            "none_small": float(d["a_s_none"].mean()),
            "none_large": float(d["a_l_none"].mean()),
            "tokens": {k: float(d[k].mean()) for k in ("G_in", "G_out", "V_in", "V_out")},
            "local_s_per_task": d["local_s_per_task"]
            | {
                "exec_visible_small": float(d["cpu_vis_small"].mean()),
                "exec_visible_sc": float(d["cpu_vis_sc"].mean()),
            },
            "latency_s": {
                c: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))} for c, v in d["lat"].items()
            },
            "v4_share": logprob_availability(d),
            "visible_coverage": float((d["n_visible"] > 0).mean()),
            "cap_hit_small": int(d["cap_hit_small"].sum()),
            "cap_hit_large": int(d["cap_hit_large"].sum()),
            "provider_model": d["provider_model"],
        }

    out["K-D"] = {k: describe(d) for k, d in (("dev", dev), ("cal", cal), ("test", test))}
    a_oracle = oracle_accept_rate(float(agree.mean()), PRIMARY_EPSILON)
    small_only = [s_test[m] for m in SMALL_ONLY]
    accept_test = {m: float(accept(s_test[m], thresholds[m][str(PRIMARY_EPSILON)]).mean()) for m in s_test}
    out["K-S"] = {
        "auroc": {m: auroc_ci(agree, s_test[m], resamples) for m in s_test},
        "V5-best_small_only": auroc_diff_ci(agree, s_test["P2"], small_only, resamples),
        "V5-P9": auroc_diff_ci(agree, s_test["P2"], [s_test["P9"]], resamples),
        "V5-P10": auroc_diff_ci(agree, s_test["P2"], [s_test["P10"]], resamples),
        "P11-P9": auroc_diff_ci(agree, s_test["P11"], [s_test["P9"]], resamples),
        "P8-P5": auroc_diff_ci(agree, s_test["P8"], [s_test["P5"]], resamples),
        "oracle_accept": a_oracle,
        "accept": accept_test,
        "ratio_to_oracle": {m: v / a_oracle if a_oracle else float("nan") for m, v in accept_test.items()},
    }
    acc_large = float(test["Zl"].mean())
    at_t = {}
    for m in s_test:
        at_t[m] = {}
        for e in EPSILONS:
            acc_mask = accept(s_test[m], thresholds[m][str(e)])
            acc = float(np.where(acc_mask, test["Zs"], test["Zl"]).mean())
            at_t[m][str(e)] = {
                "t_hat": thresholds[m][str(e)],
                "accept": float(acc_mask.mean()),
                "risk": float((acc_mask & (test["D"] == 1)).mean()),
                "acc": acc,
                "drop_pt": (acc_large - acc) * 100,
            }
    out["K-G"] = {
        "at_t_hat": at_t,
        "resplit": {
            m: resplit_test(np.r_[s_cal[m], s_test[m]], np.r_[cal["D"], test["D"]], n_cals=N_CAL_CODE) for m in s_test
        },
    }
    parts = test["C"]
    accepted = {
        m: (accept(s_test[m], thresholds[m][str(PRIMARY_EPSILON)]) if m != "P1" else np.zeros(test["n"], bool))
        for m in METHODS + ["P10_k32"]
    }
    accuracy = {m: float(np.where(accepted[m], test["Zs"], test["Zl"]).mean()) for m in accepted}
    out["K-$"] = _ratio_rows(test, accepted, parts, accuracy, resamples)
    for m in accepted:
        no_local = {k: method_cost(k, accepted[k], parts, local=False) for k in (m, "P1")}
        out["K-$"][m]["ratio_vs_P1_no_local"] = float(no_local[m].mean() / no_local["P1"].mean())
    out["K-$_rent_sens"] = {
        str(rent): _ratio_rows(
            test, accepted, cost_components(test, test["local_s_per_task"], rent), accuracy, resamples
        )
        for rent in SENSITIVITY_RENTS
    }
    mean_g = float(parts["G"].mean())
    observed = {m: float(method_cost(m, accepted[m], parts).mean()) / mean_g for m in accepted}
    rows = {}
    for m in METHODS[1:]:
        predicted = s["methods"][m]
        rows[m] = {
            "pred_ratio": predicted["pred_ratio"],
            "pred_ratio_kappa1": predicted["pred_ratio_kappa1"],
            "obs_ratio": observed[m],
            "abs_err": abs(predicted["pred_ratio"] - observed[m]),
            "kappa_pred": predicted["kappa"],
            "kappa_obs": float(parts["G"][~accepted[m]].mean() / mean_g) if (~accepted[m]).any() else 1.0,
            "a_cal": predicted["a"],
            "a_test": float(accepted[m].mean()),
        }
    diff = float(method_cost("P2", accepted["P2"], parts).mean() - parts["G"].mean())
    sweep = []
    for r in PRICE_SWEEP_R:
        p = cost_components(test, test["local_s_per_task"], test["rent"], test["p_in"], r * test["p_in"])
        sweep.append({"r": r, "P2_over_P1": float(method_cost("P2", accepted["P2"], p).mean() / p["G"].mean())})
    break_even = None
    for a, b in zip(sweep, sweep[1:]):
        if (a["P2_over_P1"] - 1) * (b["P2_over_P1"] - 1) <= 0 and a["P2_over_P1"] != b["P2_over_P1"]:
            break_even = a["r"] + (1 - a["P2_over_P1"]) * (b["r"] - a["r"]) / (b["P2_over_P1"] - a["P2_over_P1"])
            break
    obs_sign = "-" if diff < 0 else "+"
    ap = apriori["models"][role]
    out["K-R"] = {
        "r": s["r"],
        "a_cal_P2": s["methods"]["P2"]["a"],
        "a_test_P2": rows["P2"]["a_test"],
        "a_star_P2": s["a_star_P2"],
        "m": s["m"],
        "scorable": abs(s["m"]) >= rules.SCORABLE_MARGIN,
        "pred_sign": s["predicted_sign_P2_minus_P1"],
        "obs_sign": obs_sign,
        "sign_correct": obs_sign == s["predicted_sign_P2_minus_P1"],
        "pred_winner": s["predicted_winner"],
        "obs_winner": min(METHODS, key=lambda m: observed[m]),
        "methods": rows,
        "price_sweep": sweep,
        "break_even_r": break_even,
        "apriori": {
            "pred_ratio_P2": ap["pred_ratio_P2"],
            "m": ap["m"],
            "pred_sign": ap["predicted_sign_P2_minus_P1"],
            "sign_correct": obs_sign == ap["predicted_sign_P2_minus_P1"],
            "abs_err": abs(ap["pred_ratio_P2"] - observed["P2"]),
            "inputs_vs_observed": {
                "a0": apriori["inputs"]["a0"],
                "a_test_P2": rows["P2"]["a_test"],
                "P": apriori["inputs"]["P_prompt_tokens"],
                "P_obs_cal": float(cal["G_in"].mean()),
                "L_l": apriori["inputs"]["L_l_small_reply_tokens"],
                "L_l_obs_cal": float(cal["G_out"].mean()),
                "V_in": apriori["inputs"]["V_in"],
                "V_in_obs_cal": float(cal["V_in"].mean()),
            },
        },
    }
    out["v4_share_all"] = float(np.mean([c != "neither" for d in (dev, cal, test) for c in d["lo_case"]]))
    out["v4_ok"] = out["v4_share_all"] >= V4_MIN_SHARE
    out["first_ts"] = {k: d["first_ts"] for k, d in (("dev", dev), ("cal", cal), ("test", test))}
    out["pareto_rows"] = [
        {
            "method": m,
            "usd_per_task": out["K-$"][m]["usd_per_task"],
            "acc": accuracy[m],
            "frontier": out["K-$"][m]["pareto"],
        }
        for m in METHODS
    ]
    out["_test"] = test
    return out


def check_v2a(run_dir: str, models: dict, test_log: str, workers=None) -> dict:
    """Our Z vs the official EvalPlus evaluator on the TEST programs of the small and of each large model."""
    from .local_stage import load_k0

    _, tasks, _ = load_k0(run_dir)
    rows = read_small(run_dir, "test", "K-AN", test_log)[0]
    programs = {"small": [r["program"] for r in rows]}
    ours = {"small": [r["Zs"] for r in rows]}
    for role, m in models.items():
        cache = cached_records(f"{run_dir}/api/{model_dirname(m['id'])}/code_test_G.jsonl")
        by_q = {rec["qid"]: rec for rec in cache.values()}
        programs[role] = [extract_program(response_text(by_q[r["qid"]]), r["entry_point"]) for r in rows]
        executed = read_exec(run_dir, m["id"], "test")
        ours[role] = [executed[r["task_id"]]["label"]["Z"] for r in rows]
    task_list = [tasks[r["task_id"]] for r in rows]
    official = official_z(task_list, [[programs[k][i] for k in programs] for i in range(len(rows))], workers)
    out = {}
    for j, k in enumerate(programs):
        agree = [bool(ours[k][i]) == bool(official[i][j]) for i in range(len(rows))]
        out[k] = {
            "agreement": float(np.mean(agree)),
            "n": len(rows),
            "disagreeing_tasks": [rows[i]["task_id"] for i, a in enumerate(agree) if not a],
        }
    return {"per_program_set": out, "ok": all(v["agreement"] >= V2_MIN_AGREEMENT for v in out.values())}


def check_v3(run_dir: str, models: dict, test_log: str, workers=None) -> dict:
    """V3 (report): 100 random (program, task) pairs of TEST re-executed; share whose output vectors differ."""
    from .local_stage import load_k0

    _, tasks, gts = load_k0(run_dir)
    rows = read_small(run_dir, "test", "K-AN", test_log)[0]
    pool = [(r["program"], r["task_id"], r["label"]) for r in rows if r["program"]]
    for m in models.values():
        cache = cached_records(f"{run_dir}/api/{model_dirname(m['id'])}/code_test_G.jsonl")
        by_q = {rec["qid"]: rec for rec in cache.values()}
        executed = read_exec(run_dir, m["id"], "test")
        for r in rows:
            program = extract_program(response_text(by_q[r["qid"]]), r["entry_point"])
            if program:
                pool.append((program, r["task_id"], executed[r["task_id"]]["label"]))
    pick = np.random.default_rng(0).choice(len(pool), min(V3_PAIRS, len(pool)), replace=False)
    chosen = [pool[i] for i in pick]
    again = label_programs([p for p, _, _ in chosen], [tasks[t] for _, t, _ in chosen], gts, workers)
    differ = [disagreement(old, new) for (_, _, old), new in zip(chosen, again)]
    return {"n": len(chosen), "share_differ": float(np.mean(differ)) if differ else None, "ok": True}


def analyze_code(
    run_dir: str,
    out_dir: str | None = None,
    spec_path: str | None = None,
    separation_path: str | None = None,
    n_boot: int = N_BOOTSTRAP,
    workers: int | None = None,
) -> dict:
    """Every SPEC 8.1 table, the checks V1-V7 and C9, and the hypothesis rows K-R, K-R0, K-G, K-S."""
    out_dir = out_dir or run_dir
    os.makedirs(f"{out_dir}/figures", exist_ok=True)
    test_log = f"{out_dir}/test_loads.log"
    pred = json.load(open(f"{run_dir}/predictions_code.json"))
    apriori = json.load(open(f"{run_dir}/predictions_code_apriori.json"))
    config = json.load(open(f"{run_dir}/{CONFIG_NAME}"))
    k0 = json.load(open(f"{run_dir}/k0/k0.json"))
    status_path = f"{run_dir}/STATUS.txt"
    res = {
        "date": datetime.date.today().isoformat(),
        "code_sha256": code_sha256(),
        "spec_sha256": spec_sha256(spec_path),
        "models": {},
    }
    for role, s in pred["settings"].items():
        res["models"][role] = analyze_model(run_dir, role, s, apriori, n_boot, test_log)
        print(f"analysed {role}", flush=True)
    by = res["models"]
    checks = {}
    stages = sorted(
        {
            line.split("stage=")[1].split()[0]
            for p in {f"{run_dir}/test_loads.log", test_log}
            if os.path.exists(p)
            for line in open(p)
            if "stage=" in line
        }
    )
    small_rows = [r for s in ("dev", "cal", "test") for r in read_small(run_dir, s, "K-AN", test_log)[0]]
    executions = [r["label"] for r in small_rows if r["program"]]
    for v in by.values():
        executions += [
            x["label"]
            for s in ("dev", "cal", "test")
            for x in read_exec(run_dir, v["model"], s).values()
            if not x["program_none"]
        ]
    infra_share = float(np.mean([x["n_infra"] > 0 for x in executions])) if executions else 0.0
    excluded_here = local_excluded(run_dir)
    n_pool_all = k0.get("n_tasks") or (sum(k0["check_V1_data"]["sizes"].values()) + len(k0["excluded"]))
    excluded_share = (len(k0["excluded"]) + len(excluded_here)) / n_pool_all
    checks["V1 data"] = {
        "ok": bool(k0["check_V1_data"]["ok"])
        and set(stages) <= ALLOWED_TEST_STAGES
        and excluded_share <= MAX_EXCLUDED_SHARE
        and local_ready(run_dir),
        "value": k0["check_V1_data"]
        | {
            "files": k0["files"],
            "excluded_tasks_server_K0": k0["excluded"],
            "excluded_tasks_this_machine": excluded_here,
            "excluded_share_total": excluded_share,
            "TEST read by stages": stages,
        },
    }
    relabel = json.load(open(f"{run_dir}/local/relabel_report.json")) if local_ready(run_dir) else None
    checks["D4 server vs this machine, small programs (report)"] = {
        "ok": True,
        "value": {
            s: {k: v[k] for k in ("n_relabelled", "n_digest_differs", "n_Z_differs", "dropped_canonical_fails_here")}
            for s, v in (relabel or {}).get("sets", {}).items()
        }
        or "missing",
    }
    v2a = check_v2a(run_dir, pred["models"], test_log, workers)
    checks["V2 execution"] = {
        "ok": v2a["ok"] and infra_share <= V2_MAX_INFRA,
        "value": {
            "a_official_agreement": v2a,
            "b_infra_failure_share": infra_share,
            "n_executions": len(executions),
            "network_block": sorted({x.get("network", "") for x in executions if x.get("network")}),
        },
    }
    checks["V3 non-determinism (report)"] = {"ok": True, "value": check_v3(run_dir, pred["models"], test_log, workers)}
    v4 = {role: v["v4_share_all"] for role, v in by.items()}
    v4_fail = [role for role, v in by.items() if not v["v4_ok"]]
    checks["V4 logprob availability"] = {"ok": len(v4_fail) <= 1, "value": {"share": v4, "failing": v4_fail}}
    v5 = {}
    first_devcal, first_test = first_call(run_dir, ("dev", "cal")), first_call(run_dir, ("test",))
    reference, registered_at = prediction_registration(status_path)
    registered_unix = (
        datetime.datetime.strptime(registered_at, "%Y-%m-%d %H:%M:%S").timestamp() if registered_at else None
    )
    for name, payload, deadline in (
        ("predictions_code_apriori", apriori, first_devcal),
        ("predictions_code", pred, first_test),
    ):
        recorded, hashed_at = prediction_record(status_path, name)
        v5[name] = {
            "hash_recorded": recorded,
            "hash_now": sha256_file(f"{run_dir}/{name}.json"),
            "hash_match": recorded == sha256_file(f"{run_dir}/{name}.json"),
            "hashed_at": hashed_at,
            "written_at": payload["written_at"],
            "before_first_call": deadline is not None and payload["written_at_unix"] < deadline,
        }
    v5["registration"] = {
        "reference": reference,
        "recorded_at": registered_at,
        "before_first_TEST_call": registered_unix is not None
        and first_test is not None
        and registered_unix < first_test,
    }
    v5["first_DEVCAL_call"] = _fmt(first_devcal)
    v5["first_TEST_call"] = _fmt(first_test)
    checks["V5 prediction files"] = {
        "ok": all(
            v5[n]["hash_match"] and v5[n]["before_first_call"] for n in ("predictions_code_apriori", "predictions_code")
        )
        and v5["registration"]["before_first_TEST_call"],
        "value": v5,
    }
    spend, listed, reported = (
        total_spend(run_dir),
        total_spend(run_dir, "usd_list"),
        total_spend(run_dir, "usd_reported"),
    )
    max_usd = float(config.get("MAX_USD", 15))
    checks["V6 spend"] = {
        "ok": sum(spend.values()) <= max_usd,
        "value": {
            "per_model_usd": spend,
            "total_usd": sum(spend.values()),
            "MAX_USD": max_usd,
            "per_model_list_usd": listed,
            "per_model_reported_usd": reported,
        },
    }
    separation = json.load(open(separation_path)) if separation_path and os.path.exists(separation_path) else None
    checks["V7 separation"] = {
        "ok": bool(separation and separation.get("manifest_identical") and separation.get("equivalence_test_passed")),
        "value": separation or "missing: run vte study3 separation",
    }
    c9 = {}
    for role, m in pred["models"].items():
        first = read_exec(run_dir, m["id"], "dev", "G")
        again = read_exec(run_dir, m["id"], "dev", "Grep")
        pairs = [(first[t]["label"], again[t]["label"]) for t in again if t in first]
        c9[role] = {
            "n": len(pairs),
            "D_between_runs": float(np.mean([disagreement(a, b) for a, b in pairs])) if pairs else None,
        }
    checks["C9 determinism (report)"] = {"ok": True, "value": c9}
    checks["consistency (t_hat vs prediction file)"] = {
        "ok": all(v["consistency"]["t_hat_equal_prediction_file"] for v in by.values()),
        "value": {k: v["consistency"] for k, v in by.items()},
    }
    res["checks"] = checks
    validity = {
        "V1": checks["V1 data"]["ok"],
        "V2": checks["V2 execution"]["ok"],
        "V5": checks["V5 prediction files"]["ok"],
        "V7": checks["V7 separation"]["ok"],
    }
    res["validity"] = validity
    res["v4_failures"] = v4_fail
    res["invalid"], res["failed_checks"] = rules.invalid(validity, len(v4_fail))
    res["K-R"] = rules.k_r(
        {
            role: {
                "m": v["K-R"]["m"],
                "sign_correct": v["K-R"]["sign_correct"],
                "abs_err": v["K-R"]["methods"]["P2"]["abs_err"],
                "excluded": not v["v4_ok"],
            }
            for role, v in by.items()
        }
    )
    res["K-R0"] = rules.k_r0(
        {
            role: {"m": v["K-R"]["apriori"]["m"], "sign_correct": v["K-R"]["apriori"]["sign_correct"]}
            for role, v in by.items()
        }
    )
    res["K-G"] = rules.k_g(
        [dict(c, model=role) for role, v in by.items() if v["v4_ok"] for c in v["K-G"]["resplit"]["P2"]]
    )
    res["K-S"] = rules.k_s(
        {
            role: (
                {"point": v["K-S"]["V5-best_small_only"][0], "lo": v["K-S"]["V5-best_small_only"][1]}
                if v["v4_ok"]
                else None
            )
            for role, v in by.items()
        }
    )
    res["spend_usd"] = sum(spend.values())
    res["registration"] = {
        "spec": open(f"{run_dir}/SPEC_FROZEN.txt").read() if os.path.exists(f"{run_dir}/SPEC_FROZEN.txt") else None,
        "predictions": v5["registration"],
    }
    res["gpu_hours"] = _gpu_hours(run_dir)
    write_figures(out_dir, res)
    for v in by.values():
        v.pop("_test", None)
    json.dump(res, open(f"{out_dir}/results_code.json", "w"), indent=1, default=_json)
    write_markdown(out_dir, res, config, k0)
    return res


def first_call(run_dir: str, splits: tuple[str, ...]) -> float | None:
    """Unix time of the first saved API call (any model, any call type) of the given sets."""
    times = []
    for root, _, names in os.walk(f"{run_dir}/api"):
        for name in names:
            if any(name.startswith(f"code_{s}_") for s in splits):
                times += [r["ts_unix"] for r in cached_records(os.path.join(root, name)).values()]
    return min(times, default=None)


def _gpu_hours(run_dir: str) -> dict:
    timing = json.load(open(f"{run_dir}/small/timing.json"))
    gpu = {s: sum(v["seconds"] for k, v in t.items() if not k.startswith("exec")) / 3600 for s, t in timing.items()}
    cpu = {s: sum(v["seconds"] for k, v in t.items() if k.startswith("exec")) / 3600 for s, t in timing.items()}
    return {"gpu_hours_per_set": gpu, "sandbox_wall_hours_per_set": cpu, "gpu_hours_total": sum(gpu.values())}


def _fmt(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None


def _json(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    return None if x is None else str(x)


def write_figures(out_dir: str, res: dict) -> None:
    """Figure data of Study 3 as CSV: Pareto points per model, price sweep and regime table."""
    by = res["models"]
    for role, v in by.items():
        with open(f"{out_dir}/figures/pareto_code_{role}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["method", "usd_per_task", "acc", "frontier"])
            w.writeheader()
            w.writerows(v["pareto_rows"])
    with open(f"{out_dir}/figures/price_sweep_code.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "r", "P2_over_P1"])
        for role, v in by.items():
            for x in v["K-R"]["price_sweep"]:
                w.writerow([role, x["r"], x["P2_over_P1"]])
    with open(f"{out_dir}/figures/regime_code.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["model", "r", "a_cal", "a_test", "a_star", "pred_ratio", "obs_ratio", "apriori_ratio", "obs_winner"]
        )
        for role, v in by.items():
            k = v["K-R"]
            w.writerow(
                [
                    role,
                    k["r"],
                    k["a_cal_P2"],
                    k["a_test_P2"],
                    k["a_star_P2"],
                    k["methods"]["P2"]["pred_ratio"],
                    k["methods"]["P2"]["obs_ratio"],
                    k["apriori"]["pred_ratio_P2"],
                    k["obs_winner"],
                ]
            )


def write_markdown(out_dir: str, res: dict, config: dict, k0: dict) -> None:
    """Write results_code.md (layout in :mod:`.report`)."""
    from .report import render_code_markdown

    open(f"{out_dir}/results_code.md", "w").write(render_code_markdown(res, config, k0))
