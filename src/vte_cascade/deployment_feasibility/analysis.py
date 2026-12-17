"""Stages of the advisor revision: audit, economics, regimes, gate, fidelity, predict, evaluate.

Every stage reads only the saved run folders and writes only inside the new working copy.
The TEST sets are read in the evaluation stage only, and only behind the SHA-256 of a
prediction file written from the DEV and CAL sets.
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

from ..core.ltt import PRIMARY_EPSILON, accept, ltt_threshold
from ..registration.prediction_files import require_prediction_file, write_prediction_file
from . import fidelity as fid
from . import gate as gate_mod
from . import prediction as pred
from . import regimes as reg
from .economics import (
    CASCADE,
    LARGE,
    SD,
    SMALL,
    VTE,
    first_positive_volume,
    net_savings,
    pdf_break_even_volume,
    pdf_first_positive_volume,
    pdf_net_savings,
    per_query_saving,
    phase_grid,
    phase_regions,
)
from .settings import (
    STUDY2_DATASETS,
    TASK_PROFILES,
    load_settings,
    study1_round,
    study2_settings,
    study3_settings,
)

STUDY2_DATASETS_ORDER = STUDY2_DATASETS
# Every TEST read of this revision is logged in the new run folder; the copied run folders
# keep the log of the original runs untouched.
NEW_RUN = "runs/advisor-revision"


def _test_log(runs: str) -> str:
    os.makedirs(f"{runs}/advisor-revision", exist_ok=True)
    return f"{runs}/advisor-revision/test_loads.log"
LOCAL_ROUNDS = {"round1": "runs/study1/round1", "round2": "runs/study1/round2"}


# ---------------------------------------------------------------- helpers
def _models_in(run_dir: str) -> list[str]:
    """Model ids of the API cache folders of a run (``org__name`` -> ``org/name``)."""
    api = f"{run_dir}/api"
    if not os.path.isdir(api):
        return []
    return sorted(d.replace("__", "/") for d in os.listdir(api) if os.path.isdir(f"{api}/{d}"))


def _dump(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def _write_csv(path: str, rows: list[dict], columns: list[str] | None = None) -> None:
    import csv

    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        open(path, "w").close()
        return
    columns = columns or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in columns})


def _settings_for(runs: str, unit: str, stage: str, test_log: str | None, datasets=None, splits=None):
    """Every Study 2 setting of the saved run, as flat records."""
    run = f"{runs}/study2"
    out = []
    for model in _models_in(run):
        for ds in datasets or STUDY2_DATASETS_ORDER:
            for split in splits or ["dev", "cal", "test"]:
                out.append(study2_settings(run, model, ds, split, stage, unit=unit, test_log_path=test_log))
    return out


def _cal_settings(runs: str, unit: str, test_log: str | None):
    return _settings_for(runs, unit, "C5", test_log, splits=["cal"])


def _dev_settings(runs: str, unit: str, test_log: str | None):
    return _settings_for(runs, unit, "C5", test_log, splits=["dev"])


def _test_settings(runs: str, unit: str, test_log: str | None):
    return _settings_for(runs, unit, "C5", test_log, splits=["test"])


def _alpha_and_ratios(s: dict, epsilon: float = PRIMARY_EPSILON) -> dict:
    """Accept rate (LTT on this set) and the cost ratios of one setting."""
    t_hat = ltt_threshold(s["score"], s["D"], epsilon)
    accepted = accept(s["score"], t_hat)
    cost = s["cost"]
    c_large = float(np.asarray(cost["large"], float).mean())
    return {
        "t_hat": t_hat,
        "alpha": float(accepted.mean()),
        "r_s": float(np.asarray(cost["small"], float).mean() / c_large),
        "r_v": float(np.asarray(cost["verify"], float).mean() / c_large),
        "mean_cost_large": c_large,
        "accepted": accepted,
    }


# ---------------------------------------------------------------- stage: audit
def stage_audit(runs: str, out: str, settings: dict) -> dict:
    """Inventory of the reused artifacts: paths, ids, splits, hashes, fields, missing inputs."""
    from ..providers.api_client import model_dirname
    from ..registration.prediction_files import sha256_file

    rows = []
    for name, path in [
        ("study2 small outputs", f"{runs}/study2/small"),
        ("study2 api cache", f"{runs}/study2/api"),
        ("study2 config", f"{runs}/study2/config_C.json"),
        ("study1 round 1", f"{runs}/study1/round1"),
        ("study1 round 2", f"{runs}/study1/round2"),
        ("study3 code", f"{runs}/study3"),
        ("automix", f"{runs}/automix"),
        ("market map", f"{runs}/market_map"),
        ("price snapshot", settings["price_snapshot"]),
    ]:
        exists = os.path.exists(path)
        rows.append(
            {
                "artifact": name,
                "path": path,
                "exists": exists,
                "sha256": sha256_file(path) if os.path.isfile(path) else None,
            }
        )
    # per-file hashes of the frozen records that the analyses read
    for path in [
        f"{runs}/study2/config_C.json",
        f"{runs}/study2/models_resolved.json",
        f"{runs}/study2/predictions_C.json",
        f"{runs}/study2/predictions_C_L5.json",
        f"{runs}/study1/round1/scorer.json",
        f"{runs}/study1/round2/scorer.json",
        f"{runs}/study1/round2/kstar.json",
        f"{runs}/study3/config_code.json",
        f"{runs}/study3/predictions_code.json",
    ]:
        if os.path.isfile(path):
            rows.append(
                {
                    "artifact": os.path.basename(path),
                    "path": path,
                    "exists": True,
                    "sha256": sha256_file(path),
                }
            )
    audit = {
        "artifacts": rows,
        "cost_unit": settings["cost_unit"],
        "primary_epsilon": settings["primary_epsilon"],
        "epsilons": settings["epsilons"],
        "n0_pilot": settings["n0_pilot"],
        "traffic_horizons": settings["traffic_horizons"],
        "margin_pp": settings["margin_pp"],
        "eligible_baselines": settings["baselines"],
        "scoring_fields": {
            "study2_primary": "V5 log-odds log P(yes) - log P(no) of the teacher's judge pass; "
            "the training-free score is its sigmoid",
            "study2_small_only": "S1-S6 small-only features; PCA+LR router (P4)",
            "study1_round1": "V[:, 4] = the judge's Yes probability",
            "study1_round2": "lo / lo_case of the local judge pass",
            "code": "V5 log-odds of the code judge pass",
        },
        "cost_fields": {
            "api": "usage.prompt_tokens, usage.completion_tokens, usd_list, usd_reported, latency_s",
            "local_small": "runs/study2/small/timing.json (greedy, sc, tf, hidden) x rent",
            "local_gpu": "runs/study1/round*/timing_test.json (T_s, T_v, T_l) and kstar.json (SD)",
            "code": "runs/study3/small/timing.json and the API cache of runs/study3/api",
        },
        "compatibility_checks": [
            "every API call of a setting is present in the cache (a missing call raises, it is never regenerated)",
            "the splits of every setting come from the same saved run folder and the same permutation",
            "the score of every setting is the training-free one; the fitted logistic verifier is never used to route",
            "the token counts of a judge score come from the same call as the answer it judges",
        ],
        "missing_inputs": [
            "no GPU timing of the cross-tokenizer pair (Qwen 0.5B -> Llama 3.1 8B): blocked, needs an approved GPU run",
            "no live end-to-end latency measurement in the API regime: only the logged per-call latency is available",
            "the teacher's sandbox CPU time is not part of the registered code cost model",
        ],
    }
    _dump(f"{out}/audit.json", audit)
    _write_csv(f"{out}/audit.csv", rows)
    return audit


# ---------------------------------------------------------------- stage: economics
def stage_economics(runs: str, out: str, settings: dict) -> dict:
    """Break-even volume and the phase diagram of the local and the API regime."""
    epsilon = settings["primary_epsilon"]
    result = {"local": [], "api": [], "figures": [], "csv": []}

    # --- local regime (Study 1): measured seconds per question
    for round_name, folder in LOCAL_ROUNDS.items():
        timings = json.load(open(f"{folder}/timing_test.json"))
        for split in ["dev", "cal", "test"]:
            path = f"{folder}/raw_{split}.npz"
            if not os.path.exists(path):
                continue
            record = dict(np.load(path, allow_pickle=True))
            s = study1_round(record, timings, unit="seconds")
            a = _alpha_and_ratios(s, epsilon)
            sd_ratio = None
            kstar_path = f"{folder}/kstar.json"
            if os.path.exists(kstar_path):
                kstar = json.load(open(kstar_path))
                t_large = float(np.mean([r["ms"] for r in kstar["M1"]]))
                k = str(kstar["K_star"])
                t_sd = float(np.mean([r["ms"] for r in kstar["K"][k]["runs"]]))
                sd_ratio = t_sd / t_large
            regions = phase_regions(a["alpha"], a["r_s"], a["r_v"], sd_ratio=sd_ratio)
            n_star = {
                str(c): pdf_break_even_volume(c, a["r_s"], a["r_v"], a["alpha"])
                for c in settings["calibration_sizes"]
            }
            result["local"].append(
                {
                    "regime": "local_gpu",
                    "round": round_name,
                    "split": split,
                    "unit": "seconds",
                    "n": s["n"],
                    "alpha": a["alpha"],
                    "r_s": a["r_s"],
                    "r_v": a["r_v"],
                    "t_hat": a["t_hat"],
                    "vte_pays_per_query": regions["vte_pays_per_query"],
                    "vte_beats_sd": regions["vte_beats_sd"],
                    "sd_cost_ratio": sd_ratio,
                    "pdf_break_even_volume": n_star,
                    "pdf_first_positive_volume": {
                        str(c): pdf_first_positive_volume(c, a["r_s"], a["r_v"], a["alpha"])
                        for c in settings["calibration_sizes"]
                    },
                    "mean_T_s_ms": s["meta"]["T_s_mean"],
                    "mean_T_v_ms": s["meta"]["T_v_mean"],
                    "mean_T_l_ms": s["meta"]["T_l_mean"],
                }
            )

    # --- API regime (Study 2): dollars per question
    api_rows = []
    for s in _cal_settings(runs, settings["cost_unit"], None):
        a = _alpha_and_ratios(s, epsilon)
        regions = phase_regions(a["alpha"], a["r_s"], a["r_v"])
        api_rows.append(
            {
                "regime": "api",
                "model": s["model"],
                "dataset": s["dataset"],
                "profile": s["profile"],
                "unit": settings["cost_unit"],
                "n": s["n"],
                "alpha": a["alpha"],
                "r_s": a["r_s"],
                "r_v": a["r_v"],
                "vte_pays_per_query": regions["vte_pays_per_query"],
                "pdf_break_even_volume": {
                    str(c): pdf_break_even_volume(c, a["r_s"], a["r_v"], a["alpha"])
                    for c in settings["calibration_sizes"]
                },
                "pdf_first_positive_volume": {
                    str(c): pdf_first_positive_volume(c, a["r_s"], a["r_v"], a["alpha"])
                    for c in settings["calibration_sizes"]
                },
                "mean_cost_large": a["mean_cost_large"],
                "saving_per_query": per_query_saving(
                    a["accepted"], s["cost"]["large"], s["cost"]["small"], s["cost"]["verify"]
                ),
                "setup_cost": settings["calibration_sizes"][0]
                * (
                    a["mean_cost_large"]
                    + float(np.mean(s["cost"]["small"]))
                    + float(np.mean(s["cost"]["verify"]))
                ),
            }
        )
    result["api"] = api_rows
    result["pdf_example"] = {
        "n": 100,
        "r_s": 0.149,
        "r_v": 0.054,
        "alpha": 0.465,
        "break_even_volume": pdf_break_even_volume(100, 0.149, 0.054, 0.465),
        "first_positive_volume": pdf_first_positive_volume(100, 0.149, 0.054, 0.465),
        "net_at_459": pdf_net_savings(459, 100, 0.149, 0.054, 0.465),
        "net_at_460": pdf_net_savings(460, 100, 0.149, 0.054, 0.465),
    }
    # traffic-horizon table: the net saving of the cascade against "always large"
    traffic_rows = []
    for row in api_rows:
        for h in settings["traffic_horizons"]:
            net = net_savings(h, row["saving_per_query"], row["setup_cost"])
            traffic_rows.append(
                {
                    "model": row["model"],
                    "dataset": row["dataset"],
                    "traffic": h,
                    "saving_per_query": row["saving_per_query"],
                    "setup_cost": row["setup_cost"],
                    "net_saving": net,
                    "cascade_pays": bool(net > 0),
                }
            )
    result["traffic"] = traffic_rows
    result["phase"] = _phase_outputs(runs, out, settings, result)
    _dump(f"{out}/economics.json", result)
    _write_csv(f"{out}/economics_api.csv", api_rows)
    _write_csv(f"{out}/economics_local.csv", result["local"])
    _write_csv(f"{out}/economics_traffic.csv", traffic_rows)
    return result


# ---------------------------------------------------------------- stage: regimes
def stage_regimes(runs: str, out: str, settings: dict) -> dict:
    """The API-dollar regime (zero-GPU replay) and the cross-tokenizer regime."""
    epsilon = settings["primary_epsilon"]
    prices = reg.snapshot_prices(settings["price_snapshot"])
    run = f"{runs}/study2"
    rows = []
    detail = []
    for model in _models_in(run):
        for ds in STUDY2_DATASETS_ORDER:
            for split in ["cal"]:
                replay = reg.replay_api_cost(run, model, ds, split)
                repriced = reg.repriced_cost(replay, model, prices)
                s = study2_settings(run, model, ds, split, "C5", unit="usd")
                a = _alpha_and_ratios(s, epsilon)
                small_api = reg.small_model_as_api(s, *prices.get(settings["small_api_model"], (np.nan, np.nan)))
                rows.append(
                    {
                        "model": model,
                        "dataset": ds,
                        "split": split,
                        "n": s["n"],
                        "G_usd_list": replay["G"]["usd_list"],
                        "G_usd_billed": replay["G"]["usd_billed"],
                        "G_usd_repriced_snapshot": repriced["G"],
                        "V_usd_list": replay["V"]["usd_list"],
                        "V_usd_billed": replay["V"]["usd_billed"],
                        "V_usd_repriced_snapshot": repriced["V"],
                        "G_latency_s": replay["G"]["latency_s"],
                        "V_latency_s": replay["V"]["latency_s"],
                        "G_prompt_tokens": replay["G"]["prompt_tokens"],
                        "G_completion_tokens": replay["G"]["completion_tokens"],
                        "V_prompt_tokens": replay["V"]["prompt_tokens"],
                        "V_completion_tokens": replay["V"]["completion_tokens"],
                        "alpha": a["alpha"],
                        "r_s_local": a["r_s"],
                        "r_v": a["r_v"],
                        "small_model_as_api_usd_per_q": small_api["per_question_usd_mean"],
                        "sd_eligible": False,
                    }
                )
                detail.append(
                    {
                        "model": model,
                        "dataset": ds,
                        "replay": replay,
                        "repriced": repriced,
                        "small_model_as_api": {
                            k: v for k, v in small_api.items() if k != "per_question_usd"
                        },
                        "sd": reg.speculative_decoding_eligible("api", True, True),
                    }
                )
    hybrid = []
    for model in _models_in(run):
        if "llama" not in model:
            continue
        hybrid.append(reg.cross_tokenizer_hybrid(run, "Qwen2.5-7B (local)", model, "gsm8k"))
    out_data = {
        "api_dollar_regime": rows,
        "api_dollar_detail": detail,
        "cross_tokenizer": hybrid,
        "uad": reg.check_uad(),
        "cross_tokenizer_collector": "scripts/collect_cross_tokenizer.py (not run: needs an approved GPU run)",
        "price_snapshot": settings["price_snapshot"],
        "price_snapshot_date": settings["price_snapshot_date"],
        "sd_eligibility_api": reg.speculative_decoding_eligible("api", True, True),
    }
    _dump(f"{out}/regimes.json", out_data)
    _write_csv(f"{out}/api_regime.csv", rows)
    return out_data


# ---------------------------------------------------------------- stage: gate
def gate_rows(runs: str, unit: str, epsilons: list[float], settings: dict) -> list[dict]:
    """The gate of every (model, dataset, risk level) on the n0-question DEV pilot."""
    n0 = settings["n0_pilot"]
    rows = []
    for s in _dev_settings(runs, unit, None):
        sample = slice(0, min(n0, s["n"]))
        setups = {
            c: c
            * (
                float(np.mean(s["cost"]["large"][sample]))
                + float(np.mean(s["cost"]["small"][sample]))
                + float(np.mean(s["cost"]["verify"][sample]))
            )
            for c in settings["calibration_sizes"]
        }
        for epsilon, n_cal in [(e, c) for e in epsilons for c in settings["calibration_sizes"]]:
            stats = gate_mod.sample_statistics(
                s["score"][sample],
                s["D"][sample],
                s["cost"]["small"][sample],
                s["cost"]["verify"][sample],
                s["cost"]["large"][sample],
                epsilon=epsilon,
            )
            split = gate_mod.split_estimates(
                s["score"][sample],
                s["D"][sample],
                s["cost"]["small"][sample],
                s["cost"]["verify"][sample],
                s["cost"]["large"][sample],
                epsilon=epsilon,
            )
            projection = gate_mod.project_acceptance(
                s["score"][sample],
                s["D"][sample],
                n_cal=n_cal,
                epsilon=epsilon,
                cost_small=s["cost"]["small"][sample],
                cost_verify=s["cost"]["verify"][sample],
                cost_large=s["cost"]["large"][sample],
            )
            interval = gate_mod.projected_saving_interval(
                s["score"][sample],
                s["D"][sample],
                n_cal=n_cal,
                epsilon=epsilon,
                cost_small=s["cost"]["small"][sample],
                cost_verify=s["cost"]["verify"][sample],
                cost_large=s["cost"]["large"][sample],
            )
            decision = gate_mod.decide(
                stats,
                projection,
                interval,
                setup_cost=setups[n_cal],
                traffic_horizon=max(settings["traffic_horizons"]),
                cost_unit=unit,
                margin_pp=settings["margin_pp"],
            )
            rows.append(
                {
                    "model": s["model"],
                    "dataset": s["dataset"],
                    "profile": s["profile"],
                    "epsilon": epsilon,
                    "n_calibration": n_cal,
                    "n_pilot": stats["n"],
                    "accept_rate": stats["accept_rate"],
                    "agreement_rate": stats["agreement_rate"],
                    "auroc": stats["auroc"],
                    "auroc_ci_low": stats["auroc_ci"][0],
                    "auroc_ci_high": stats["auroc_ci"][1],
                    "r_s": stats["r_s"],
                    "r_v": stats["r_v"],
                    "saving_per_query": stats["saving_per_query"],
                    "saving_per_query_ci_low": stats["saving_per_query_ci"][0],
                    "saving_per_query_ci_high": stats["saving_per_query_ci"][1],
                    "split_saving_min": split["saving_per_query_min"],
                    "independent_estimate_available": split["independent_estimate_available"],
                    "projected_accept_rate": projection.get("accept_rate"),
                    "projected_saving": projection.get("saving_per_query"),
                    "projected_saving_ci_low": (interval.get("ci") or [float("nan")])[0],
                    "projected_saving_ci_high": (interval.get("ci") or [float("nan")])[1],
                    "budget_accepted_disagreements": projection.get("budget_accepted_disagreements"),
                    "projection_feasible": projection.get("feasible"),
                    "min_cal_questions_needed": split["min_cal_questions_needed"],
                    "decision": decision["decision"],
                    "predicted_saving": decision["predicted_saving"],
                    "setup_cost": setups[n_cal],
                    "break_even_volume_conservative": decision["break_even_volume_conservative"],
                    "reason": decision["reason"],
                    "n_missing_scores": stats["n_missing_scores"],
                    "one_class_auroc": stats["one_class_auroc"],
                }
            )
    return rows


def stage_gate(runs: str, out: str, settings: dict) -> dict:
    """The pre-deployment feasibility gate on an n0-question pilot (DEV).

    The gate is run at every risk level of the settings, because the pilot size decides
    which risk levels the label-free rule can certify at all.
    """
    unit = settings["cost_unit"]
    rows = gate_rows(runs, unit, settings["epsilons"], settings)
    out_data = {
        "epsilons": settings["epsilons"],
        "n0": settings["n0_pilot"],
        "cost_unit": unit,
        "min_cal_questions_needed": {str(e): gate_mod.min_cal_questions(e) for e in settings["epsilons"]},
        "rows": rows,
    }
    _dump(f"{out}/gate.json", out_data)
    _write_csv(f"{out}/gate.csv", rows)
    return out_data


# ---------------------------------------------------------------- stage: fidelity
def stage_fidelity(runs: str, out: str, settings: dict) -> dict:
    """Teacher fidelity, the training-free verifier and the stress test under shift."""
    epsilon = settings["primary_epsilon"]
    unit = settings["cost_unit"]
    rows = []
    for s in _cal_settings(runs, unit, None):
        a = _alpha_and_ratios(s, epsilon)
        rep = fid.fidelity_report(
            a["accepted"], s["Zl"], s["Zs"], s["D"],
            a_s_none=np.zeros(s["n"]), a_l_none=np.zeros(s["n"]),
        )
        tf = fid.training_free_report(s["score"], s["D"], lo_case=s["lo_case"], epsilon=epsilon)
        corr = fid.error_correlation(a["accepted"], s["Zl"], s["Zs"])
        cancel = fid.signal_cancellation(
            s["score"], s.get("small_only_score", s["score"]), s["D"], s["Zl"], s["Zs"]
        )
        rows.append(
            {
                "model": s["model"],
                "dataset": s["dataset"],
                "profile": s["profile"],
                "delta_accuracy_loss": rep["delta_accuracy_loss"],
                "bound_EAD": rep["bound_EAD"],
                "bound_holds": rep["bound_holds"],
                "absolute_accuracy_small": rep["absolute_accuracy_small"],
                "absolute_accuracy_large": rep["absolute_accuracy_large"],
                "disagreement_given_acceptance": rep["disagreement_given_acceptance"],
                "accepted_disagreements_per_request": rep["accepted_disagreements_per_request"],
                "implication_holds": rep["audit_implication_D0_implies_equal_correctness"]["holds"],
                "implication_violations": rep["audit_implication_D0_implies_equal_correctness"]["violations"],
                "auroc_training_free": tf["auroc_training_free"],
                "error_correlation_phi": corr["phi"],
                "both_models_wrong": corr["both_wrong"],
                "auroc_small_only_teacher_right_small_wrong": cancel[
                    "auroc_small_only_teacher_right_small_wrong"
                ],
                "auroc_teacher_agreement": cancel["auroc_teacher_agreement"],
                "correlation_teacher_small_only": cancel["correlation_teacher_small_only"],
                "n_missing_scores": tf["n_missing_scores"],
                "log_odds_case_counts": json.dumps(tf.get("log_odds_case_counts", {})),
            }
        )
    # --- stress test: a threshold locked on GSM8K CAL, used unchanged elsewhere
    shifts = []
    run = f"{runs}/study2"
    for model in _models_in(run):
        src = study2_settings(run, model, "gsm8k", "cal", "C5", unit=unit)
        t_hat = ltt_threshold(src["score"], src["D"], epsilon)
        for ds, split in [("gsm8k", "test"), ("math", "test"), ("triviaqa", "test")]:
            shifted = study2_settings(run, model, ds, split, "C5", unit=unit, test_log_path=_test_log(runs))
            shifts.append(
                {
                    "model": model,
                    "source": "gsm8k/cal",
                    "target": f"{ds}/{split}",
                    "shift_kind": "in_distribution" if ds == "gsm8k" else "cross_dataset",
                    **fid.shift_report(t_hat, src, shifted, epsilon=epsilon, cost_unit=unit),
                }
            )
    out_data = {"rows": rows, "shifts": shifts}
    _dump(f"{out}/fidelity.json", out_data)
    _write_csv(
        f"{out}/fidelity.csv",
        rows,
        [
            "model", "dataset", "profile", "delta_accuracy_loss", "bound_EAD", "bound_holds",
            "absolute_accuracy_small", "absolute_accuracy_large", "disagreement_given_acceptance",
            "accepted_disagreements_per_request", "implication_holds", "implication_violations",
            "auroc_training_free", "n_missing_scores", "error_correlation_phi", "both_models_wrong",
            "auroc_small_only_teacher_right_small_wrong", "auroc_teacher_agreement",
            "correlation_teacher_small_only",
        ],
    )
    _write_csv(f"{out}/error_correlation.csv", [
        {
            "model": r["model"],
            "dataset": r["dataset"],
            "error_correlation_phi": r["error_correlation_phi"],
            "both_models_wrong": r["both_models_wrong"],
            "auroc_small_only_teacher_right_small_wrong": r["auroc_small_only_teacher_right_small_wrong"],
            "auroc_teacher_agreement": r["auroc_teacher_agreement"],
            "correlation_teacher_small_only": r["correlation_teacher_small_only"],
        }
        for r in rows
    ])
    shift_rows = []
    for s in shifts:
        shift_rows.append(
            {
                "model": s["model"],
                "source": s["source"],
                "target": s["target"],
                "shift_kind": s["shift_kind"],
                "t_hat": s["source_t_hat"],
                "coverage_source": s["source"]["coverage"],
                "coverage_target": s["shifted"]["coverage"],
                "risk_source": s["source"]["risk_accepted_disagreements"],
                "risk_target": s["shifted"]["risk_accepted_disagreements"],
                "risk_exceeds_epsilon": s["shifted"]["risk_exceeds_epsilon"],
                "teacher_relative_accuracy_target": s["shifted"]["teacher_relative_accuracy"],
                "cost_prediction_error": s["cost_prediction_error"],
            }
        )
    _write_csv(f"{out}/shift.csv", shift_rows)
    return out_data


# ---------------------------------------------------------------- stage: predict / evaluate
def _profile_keys():
    """(dataset, model) pairs of the profiles that the prediction covers."""
    run = "runs/study2"
    return [(ds, m) for m in _models_in(run) for ds in STUDY2_DATASETS_ORDER]


def _code_settings(runs: str, split: str, stage: str) -> list[dict]:
    """Every Study 3 (code transfer) setting of the saved run."""
    run = f"{runs}/study3"
    out = []
    for model in _models_in(run):
        out.append(study3_settings(run, model, split, stage))
    return out


def stage_predict(runs: str, out: str, settings: dict, run_dir: str) -> dict:
    """Write the prediction file from DEV and CAL only (no TEST is read)."""
    epsilon = settings["primary_epsilon"]
    unit = settings["cost_unit"]
    run = f"{runs}/study2"
    payload = {"settings": settings, "epsilon": epsilon, "cost_unit": unit, "predictions": {}}
    for model in _models_in(run):
        for ds in STUDY2_DATASETS_ORDER:
            cal = study2_settings(run, model, ds, "cal", "C5", unit=unit)
            p = pred.predict(
                cal,
                epsilon,
                n_calibration=settings["calibration_sizes"][0],
                traffic_horizons=settings["traffic_horizons"],
            )
            payload["predictions"][f"{model}|{ds}"] = p
    for cal in _code_settings(runs, "cal", "K1"):
        p = pred.predict(
            cal,
            epsilon,
            n_calibration=settings["calibration_sizes"][0],
            traffic_horizons=settings["traffic_horizons"],
        )
        payload["predictions"][f"{cal['model']}|code"] = p
    os.makedirs(run_dir, exist_ok=True)
    path = f"{run_dir}/prediction_advisor.json"
    digest = write_prediction_file(path, payload, f"{run_dir}/STATUS.txt", "advisor_prediction")
    payload["written_at"] = "see STATUS.txt"
    _dump(f"{out}/prediction.json", payload)
    return {"path": path, "sha256": digest, "n_predictions": len(payload["predictions"])}


def _gate_check(runs: str, out: str, settings: dict, run: str, epsilon: float, unit: str) -> dict:
    """False-go and false-no cases of the gate, checked against the measurement on TEST."""
    horizon = max(settings["traffic_horizons"])
    gate_rows_all = gate_rows(runs, unit, settings["epsilons"], settings)
    checks = []
    for g in gate_rows_all:
        cal = study2_settings(run, g["model"], g["dataset"], "cal", "C5", unit=unit)
        test = study2_settings(run, g["model"], g["dataset"], "test", "C5", unit=unit, test_log_path=_test_log(runs))
        t_hat = ltt_threshold(cal["score"], cal["D"], g["epsilon"])
        acc_test = accept(test["score"], t_hat)
        observed = float(
            (acc_test.astype(float) * test["cost"]["large"]).mean()
            - test["cost"]["small"].mean()
            - test["cost"]["verify"].mean()
        )
        observed_n_star = (g["setup_cost"] / observed) if observed > 0 else None
        truth_worth = bool(observed > 0 and observed_n_star is not None and observed_n_star <= horizon)
        gate_says_go = g["decision"] == gate_mod.DECISION_PROCEED
        gate_says_no = g["decision"] == gate_mod.DECISION_NO_CASE
        checks.append(
            {
                "model": g["model"],
                "dataset": g["dataset"],
                "epsilon": g["epsilon"],
                "gate_decision": g["decision"],
                "observed_saving_per_query_test": observed,
                "observed_break_even_volume": observed_n_star,
                "worth_it_in_truth": truth_worth,
                "false_go": bool(gate_says_go and not truth_worth),
                "false_no": bool(gate_says_no and truth_worth),
                "insufficient": bool(g["decision"] == gate_mod.DECISION_INSUFFICIENT),
            }
        )
    _write_csv(f"{out}/gate_check.csv", checks)
    return {
        "traffic_horizon": horizon,
        "n_checks": len(checks),
        "n_false_go": sum(1 for c in checks if c["false_go"]),
        "n_false_no": sum(1 for c in checks if c["false_no"]),
        "n_insufficient": sum(1 for c in checks if c["insufficient"]),
        "checks": checks,
    }


def stage_evaluate(runs: str, out: str, settings: dict, run_dir: str) -> dict:
    """Compare the prediction with the measurement on TEST (guarded by the prediction hash)."""
    digest, hashed_at = require_prediction_file(
        f"{run_dir}/prediction_advisor.json", f"{run_dir}/STATUS.txt", "advisor_prediction"
    )
    epsilon = settings["primary_epsilon"]
    unit = settings["cost_unit"]
    run = f"{runs}/study2"
    profiles = []
    for model in _models_in(run):
        for ds in STUDY2_DATASETS_ORDER:
            key = f"{model}|{ds}"
            cal = study2_settings(run, model, ds, "cal", "C5", unit=unit)
            test = study2_settings(run, model, ds, "test", "C5", unit=unit, test_log_path=_test_log(runs))
            p = pred.predict(
                cal,
                epsilon,
                n_calibration=settings["calibration_sizes"][0],
                traffic_horizons=settings["traffic_horizons"],
            )
            o = pred.observe(test, p["t_hat"])
            c = pred.compare(p, o, settings["traffic_horizons"])
            profiles.append(
                {
                    "profile": TASK_PROFILES[ds],
                    "dataset": ds,
                    "model": model,
                    "cost_basis": "logged component replay (token counts x the dated list price of the pinned endpoint)",
                    "prediction": p,
                    "observation": o,
                    "comparison": c,
                }
            )
    for cal in _code_settings(runs, "cal", "K1"):
        test = study3_settings(f"{runs}/study3", cal["model"], "test", "K-TEST", test_log_path=_test_log(runs))
        p = pred.predict(
            cal,
            epsilon,
            n_calibration=settings["calibration_sizes"][0],
            traffic_horizons=settings["traffic_horizons"],
        )
        o = pred.observe(test, p["t_hat"])
        c = pred.compare(p, o, settings["traffic_horizons"])
        profiles.append(
            {
                "profile": TASK_PROFILES["code"],
                "dataset": "code",
                "model": cal["model"],
                "cost_basis": "logged component replay (token counts x the dated list price of the pinned endpoint)",
                "prediction": p,
                "observation": o,
                "comparison": c,
            }
        )
    rows = pred.profile_rows(profiles)
    gate_out = _gate_check(runs, out, settings, run, epsilon, unit)
    out_data = {
        "gate_check": gate_out,
        "prediction_sha256": digest,
        "prediction_hashed_at": hashed_at,
        "profiles": profiles,
        "rows": rows,
        "mae_percentage_points": pred.mae_pp(rows),
        "margin_pp_frozen_in_spec": settings["margin_pp"],
        "note": (
            "the TEST sets of Study 2 were already used by Study 2 itself: this comparison is retrospective. "
            "A new hash does not make seen data untouched."
        ),
    }
    _dump(f"{out}/evaluation.json", out_data)
    _write_csv(f"{out}/prediction_vs_observed.csv", rows)
    return out_data


# ---------------------------------------------------------------- stage: report
def stage_report(runs: str, out: str, settings: dict) -> dict:
    """Collect the stage outputs into one JSON for the written report."""
    parts = {}
    for name in ["audit", "economics", "regimes", "gate", "fidelity", "prediction", "evaluation"]:
        path = f"{out}/{name}.json"
        parts[name] = json.load(open(path)) if os.path.exists(path) else None
    _dump(f"{out}/all.json", parts)
    return parts


# ---------------------------------------------------------------- phase diagrams
def _small_only_alpha_cascade(round_folder: str, split: str, epsilon: float) -> tuple[float | None, float | None]:
    """Accept rate of the ordinary small-only cascade of a Study 1 round.

    The cascade is the frozen small-only logistic scorer of the round with the same
    Learn-then-Test rule; nothing new is fitted.
    """
    from ..core.scorers import apply_logistic_scorer

    scorer_path = f"{round_folder}/scorer.json"
    raw_path = f"{round_folder}/raw_{split}.npz"
    if not (os.path.exists(scorer_path) and os.path.exists(raw_path)):
        return None, None
    scorer = json.load(open(scorer_path))["scorers"].get("Small")
    if scorer is None:
        return None, None
    record = dict(np.load(raw_path, allow_pickle=True))
    score = apply_logistic_scorer(record["S"], scorer)
    t_hat = ltt_threshold(score, record["D"], epsilon)
    if t_hat is None:
        return None, t_hat
    return float(accept(score, t_hat).mean()), t_hat


def _phase_outputs(runs: str, out: str, settings: dict, economics: dict) -> dict:
    """Phase diagrams of the local and the API regime, plus the traffic-horizon table."""
    from .figures import phase_figure, response_length_panel, write_phase_csv

    epsilon = settings["primary_epsilon"]
    alpha_grid = np.round(np.linspace(0.02, 1.0, 50), 4)
    r_v_grid = np.round(np.linspace(0.0, 1.2, 40), 4)
    made = []

    # --- local regime (Study 1 round 2, CAL)
    folder = LOCAL_ROUNDS["round2"]
    timings = json.load(open(f"{folder}/timing_test.json"))
    record = dict(np.load(f"{folder}/raw_cal.npz", allow_pickle=True))
    s = study1_round(record, timings, unit="seconds")
    a = _alpha_and_ratios(s, epsilon)
    alpha_c, _ = _small_only_alpha_cascade(folder, "cal", epsilon)
    kstar = json.load(open(f"{folder}/kstar.json"))
    t_large = float(np.mean([r["ms"] for r in kstar["M1"]]))
    sd_ratio = float(np.mean([r["ms"] for r in kstar["K"][str(kstar["K_star"])]["runs"]])) / t_large
    grid = phase_grid(alpha_grid, r_v_grid, a["r_s"], alpha_cascade=alpha_c, sd_ratio=sd_ratio, n_cal=100)
    grid["alpha_cascade"] = alpha_c
    write_phase_csv(f"{out}/phase_grid_local.csv", grid, {"n_star_n100": grid["pdf_break_even_volume"]})
    made.append(
        phase_figure(
            grid,
            f"{out}/figures",
            "phase_local",
            "Local GPU regime (one RTX 3090, batch 1, seconds per question): measured r_s and r_v",
            "acceptance rate alpha at risk eps = 0.05",
            "verify cost ratio r_v = C_v / C_L",
            points=[
                {
                    "alpha": a["alpha"],
                    "r_v": a["r_v"],
                    "annotate": f"VtE measured (alpha={a['alpha']:.2f}, r_s={a['r_s']:.3f})",
                    "label": "measured VtE point",
                }
            ],
        )
    )

    # --- API regime (Study 2, one representative setting per dataset)
    run = f"{runs}/study2"
    models = _models_in(run)
    teacher = next((m for m in models if "llama-3.3" in m), models[0])
    api_rows = []
    for ds in STUDY2_DATASETS_ORDER:
        cal = study2_settings(run, teacher, ds, "cal", "C5", unit="usd")
        a = _alpha_and_ratios(cal, epsilon)
        cascade = _api_cascade_alpha(run, teacher, ds, epsilon)
        grid = phase_grid(alpha_grid, r_v_grid, a["r_s"], alpha_cascade=cascade, n_cal=100)
        grid["alpha_cascade"] = cascade
        write_phase_csv(f"{out}/phase_grid_api_{ds}.csv", grid, {"n_star_n100": grid["pdf_break_even_volume"]})
        if ds == "gsm8k":
            made.append(
                phase_figure(
                    grid,
                    f"{out}/figures",
                    "phase_api",
                    "API regime (dollars per question, teacher = Llama 3.3 70B, GSM8K CAL): "
                    "speculative decoding is not available to an API customer",
                    "acceptance rate alpha at risk eps = 0.05",
                    "verify cost ratio r_v = C_v / C_L",
                    points=[
                        {
                            "alpha": a["alpha"],
                            "r_v": a["r_v"],
                            "annotate": f"VtE measured (alpha={a['alpha']:.2f}, r_s={a['r_s']:.3f})",
                            "label": "measured VtE point",
                        }
                    ],
                )
            )
        # response-length panel: the verify cost ratio against the length of the answer
        p_in, p_out = cal["p_in"], cal["p_out"]
        lengths = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
        panel = response_length_panel(
            p_in,
            p_out,
            prompt_tokens=float(np.mean(cal["tokens"]["G_in"])),
            verify_in=float(np.mean(cal["tokens"]["V_in"])),
            verify_out=float(np.mean(cal["tokens"]["V_out"])),
            small_cost=float(np.mean(cal["cost"]["small"])),
            lengths=lengths,
            alpha_grid=alpha_grid,
            out_dir=f"{out}/figures",
            name="phase_response_length_api_gsm8k",
            title="API regime: the verify pass against the length of the teacher's answer",
        )
        with open(f"{out}/phase_response_length.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "length_tokens", "r_v", "r_s", "boundary_alpha"])
            for i, L in enumerate(lengths):
                w.writerow([ds, int(L), panel["r_v"][i], panel["r_s"][i], panel["r_s"][i] + panel["r_v"][i]])
        api_rows.append(
            {
                "dataset": ds,
                "model": teacher,
                "alpha": a["alpha"],
                "r_s": a["r_s"],
                "r_v": a["r_v"],
                "alpha_cascade": cascade,
            }
        )
    return {"figures": made, "api_points": api_rows}


def _api_cascade_alpha(run: str, model: str, dataset: str, epsilon: float) -> float | None:
    """Accept rate of the ordinary small-only cascade (the pre-generation router) on CAL."""
    from ..api_cost.methods import api_cost_scores, fit_api_cost_scorers
    from ..api_cost.setting import load_setting

    dev = load_setting(run, model, dataset, "dev", "C5")
    cal = load_setting(run, model, dataset, "cal", "C5")
    scorers = fit_api_cost_scorers(dev)
    scores = api_cost_scores(cal, scorers)
    t_hat = ltt_threshold(scores["P4"], cal["D"], epsilon)
    if t_hat is None:
        return None
    return float(accept(scores["P4"], t_hat).mean())
