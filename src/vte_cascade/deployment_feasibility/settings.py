"""Settings of the advisor revision and the per-setting cost tables built from the saved runs.

Everything is read from the saved run folders of the unified repository; nothing here calls
a model or the network. Two cost units are supported and never mixed: ``usd`` (dollars per
question) and ``seconds`` (serving time per question).
"""

from __future__ import annotations

import json
import os

import numpy as np

from ..api_cost.setting import load_setting, read_small_outputs
from ..core.ltt import EPSILONS, PRIMARY_EPSILON, accept, ltt_threshold

DEFAULT_SETTINGS = {
    "cost_unit": "usd",
    "primary_epsilon": PRIMARY_EPSILON,
    "epsilons": EPSILONS,
    "delta": 0.10,
    "n0_pilot": 50,
    "calibration_sizes": [100],
    "traffic_horizons": [100, 500, 1000, 10000],
    "fidelity_targets": EPSILONS,
    "margin_pp": 2.0,
    "baselines": ["large_alone", "small_only_cascade", "speculative_decoding"],
    "rent_usd_per_hour": 0.09,
    "price_snapshot": "runs/market_map/prices_snapshot_2026-11-16.json",
    "price_snapshot_date": "2026-11-16",
    "pilot_is_subset_of_calibration": True,
    "small_api_model": "mistralai/mistral-small-3.2-24b-instruct",
    "prospective_spec": "preregistration/advisor-revision/SPEC_DRAFT.md",
}

# The task profiles of advisor change 5.
TASK_PROFILES = {
    "gsm8k": "long_reasoning_numeric",
    "math": "long_reasoning",
    "triviaqa": "knowledge_qa_short_answer",
    "code": "code_transfer",
}

STUDY2_DATASETS = ["gsm8k", "math", "triviaqa"]


def load_settings(path: str | None) -> dict:
    """Load ``configs/advisor-revision/settings.json`` over the defaults."""
    settings = dict(DEFAULT_SETTINGS)
    if path and os.path.exists(path):
        settings.update(json.load(open(path)))
    if settings["cost_unit"] not in ("usd", "seconds"):
        raise ValueError(f"cost_unit must be 'usd' or 'seconds', got {settings['cost_unit']!r}")
    return settings


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function; ``-inf`` maps to 0."""
    x = np.asarray(x, float)
    return np.where(np.isneginf(x), 0.0, 1.0 / (1.0 + np.exp(-x)))


def training_free_score(log_odds: np.ndarray, log_odds_case: list[str] | None = None) -> np.ndarray:
    """Training-free verifier score: the probability that the teacher answers "Yes".

    ``log_odds`` are the V5 log-odds ``log P(yes) - log P(no)``; the probability that the
    teacher judges the small answer correct is ``sigmoid(log_odds)`` in every case where a
    finite log-odds exists (the missing side is floored at the smallest returned
    log-probability, which cancels in the difference). ``-inf`` ("neither yes nor no in the
    top tokens") becomes 0, i.e. always reject.
    """
    return sigmoid(np.asarray(log_odds, float))


def study2_cost_table(table: dict, unit: str = "usd") -> dict[str, np.ndarray]:
    """Per-question costs of one Study 2 setting in the requested unit.

    ``small`` is the local small model's greedy answer, ``verify`` the teacher's one-token
    judge pass, ``large`` the teacher's full generation, ``short`` the teacher's short answer
    (the P7 rival). Money comes from the recorded token counts and the dated list prices of
    the setting; serving time comes from the recorded API latencies.
    """
    n = table["n"]
    if unit == "usd":
        p_in, p_out = table["p_in"], table["p_out"]
        return {
            "small": np.full(n, table["lc"]["greedy"]),
            "verify": table["V_in"] * p_in + table["V_out"] * p_out,
            "large": table["G_in"] * p_in + table["G_out"] * p_out,
            "short": table["S_in"] * p_in + table["S_out"] * p_out,
        }
    if unit == "seconds":
        return {
            "small": np.full(n, table["local_s_per_q"]["greedy"]),
            "verify": table["lat"]["V"],
            "large": table["lat"]["G"],
            "short": table["lat"]["S"],
        }
    raise ValueError(unit)


def study2_settings(
    run_dir: str,
    model: str,
    dataset: str,
    split: str,
    stage: str,
    unit: str = "usd",
    test_log_path: str | None = None,
) -> dict:
    """One Study 2 setting as a flat record: labels, training-free score and costs."""
    table = load_setting(run_dir, model, dataset, split, stage, test_log_path=test_log_path)
    rows, _ = read_small_outputs(run_dir, dataset, split, stage, test_log_path)
    return {
        "study": "study2",
        "model": model,
        "dataset": dataset,
        "split": split,
        "profile": TASK_PROFILES[dataset],
        "n": table["n"],
        "ids": [r.get("id") for r in rows],
        "question_len": np.array([len(r.get("question", "") or "") for r in rows], float),
        "D": table["D"],
        "Zs": table["Zs"],
        "Zl": table["Zl"],
        "score": training_free_score(table["lo"], table["lo_case"]),
        "small_only_score": table["self"],
        "lo": table["lo"],
        "lo_case": list(table["lo_case"]),
        "cost": study2_cost_table(table, unit),
        "tokens": {
            "G_in": table["G_in"],
            "G_out": table["G_out"],
            "V_in": table["V_in"],
            "V_out": table["V_out"],
            "S_in": table["S_in"],
            "S_out": table["S_out"],
            "len_s": table["len_s"],
            "len_s_prompt": np.array([r.get("len_prompt", 0) for r in rows], float),
        },
        "p_in": table["p_in"],
        "p_out": table["p_out"],
        "unit": unit,
        "provider": table["provider"],
        "provider_model": table["provider_model"],
        "meta": {
            "local_s_per_q": table["local_s_per_q"],
            "trunc_s_mean": float(table["trunc_s"].mean()),
            "a_s_none": float(table["a_s_none"].mean()),
            "a_l_none": float(table["a_l_none"].mean()),
            "G_out_mean": float(table["G_out"].mean()),
            "V_in_mean": float(table["V_in"].mean()),
            "len_s_mean": float(table["len_s"].mean()),
        },
    }


def study1_round(record: dict, timings: dict, unit: str = "seconds", rent: float = 0.09) -> dict:
    """One Study 1 round (local GPU) as a flat record.

    ``record`` is a ``raw_*.npz`` mapping; ``timings`` is the matching ``timing_test.json``.
    The training-free score of round 1 is ``V[:, 4]`` (the judge's "Yes" probability); of
    round 2 it is ``sigmoid(lo)``.
    """
    ids = record["ids"]
    n = len(ids)
    t_s = np.asarray(timings["T_s"], float)
    t_v = np.asarray(timings["T_v"], float)
    t_l = np.asarray(timings["T_l"], float)
    if unit == "seconds":
        cost = {"small": t_s, "verify": t_v, "large": t_l}
    else:
        factor = rent / 3600.0
        cost = {"small": t_s * factor, "verify": t_v * factor, "large": t_l * factor}
    if "lo" in record:
        score = training_free_score(record["lo"], [str(x) for x in record["lo_case"]])
    else:
        score = np.asarray(record["V"][:, 4], float)
    return {
        "study": "study1",
        "model": "",
        "dataset": "gsm8k_train",
        "split": "",
        "profile": "long_reasoning_numeric",
        "n": n,
        "D": record["D"],
        "Zs": record["Zs"],
        "Zl": record["Zl"],
        "score": score,
        "cost": cost,
        "unit": unit,
        "meta": {
            "T_s_mean": float(t_s.mean()),
            "T_v_mean": float(t_v.mean()),
            "T_l_mean": float(t_l.mean()),
            "trunc_s_mean": float(record["trunc_s"].mean()),
        },
    }


def study3_settings(
    run_dir: str, model: str, split: str, stage: str, unit: str = "usd", test_log_path: str | None = None
) -> dict:
    """One Study 3 (code transfer) setting as a flat record.

    The cascade method of the code task is P11: the small program, its sandbox execution,
    the teacher's verification pass and, on reject, the teacher's own program. The cost of
    the "always large" baseline is the teacher's generation, as in the registered model; the
    sandbox time of the teacher's program is **not** part of that registered model and is
    reported as a limitation.
    """
    from ..code_transfer.setting import load_code_setting

    table = load_code_setting(run_dir, model, split, stage, test_log_path=test_log_path)
    c = table["C"]
    n = table["n"]
    if unit != "usd":
        raise ValueError("the code task is costed in dollars only")
    cost = {
        "small": c["s"] + c["exec_small"],
        "verify": c["V"],
        "large": c["G"],
    }
    return {
        "study": "study3",
        "model": model,
        "dataset": "code",
        "split": split,
        "profile": TASK_PROFILES["code"],
        "n": n,
        "D": table["D"],
        "Zs": table["Zs"],
        "Zl": table["Zl"],
        "score": training_free_score(table["lo"], table["lo_case"]),
        "small_only_score": table["self"],
        "lo": table["lo"],
        "lo_case": list(table["lo_case"]),
        "cost": cost,
        "tokens": {
            "G_in": table["G_in"],
            "G_out": table["G_out"],
            "V_in": table["V_in"],
            "V_out": table["V_out"],
        },
        "p_in": table["p_in"],
        "p_out": table["p_out"],
        "unit": unit,
        "provider": table["provider_model"],
        "meta": {
            "a_s_none": float(table["a_s_none"].mean()),
            "a_l_none": float(table["a_l_none"].mean()),
            "cap_hit_small": float(table["cap_hit_small"].mean()),
            "cap_hit_large": float(table["cap_hit_large"].mean()),
            "G_out_mean": float(table["G_out"].mean()),
        },
    }
