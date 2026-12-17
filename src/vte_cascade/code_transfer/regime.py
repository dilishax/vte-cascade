"""Regime predictions of the code task (Study 3 SPEC Sections 3.7-3.9).

- A-priori (3.9), before ANY large-model call of the code task: from Study 2 results, local small-model DEV data and
  the verified prices only.
- CAL (3.7, 3.8), after K-DEVCAL and before any TEST call: every method's predicted cost ratio vs P1 from CAL.
"""

from __future__ import annotations

import json

import numpy as np

from ..core.ltt import PRIMARY_EPSILON
from ..core.regime import api_regime_prediction, break_even_accept_rate
from ..providers.api_client import price_per_token
from .methods import METHODS, code_scores, fit_code_scorers, logprob_availability, method_cost

V4_MIN_SHARE = 0.98


def study2_accept_quality(study2_results_path: str) -> dict:
    """q = mean over the 15 Study 2 settings of P2's TEST accept rate at eps = 0.05 / oracle accept rate."""
    results = json.load(open(study2_results_path))
    ratios = {k: v["C-S"]["ratio_to_oracle"]["P2"] for k, v in results["settings"].items()}
    assert len(ratios) == 15, f"expected 15 v8.1 settings, found {len(ratios)}"
    return {"q": float(np.mean(list(ratios.values()))), "per_setting": ratios, "source": study2_results_path}


def apriori_prediction(
    dev_rows: list[dict], timing_dev: dict, judge_tokens: int, config: dict, models: dict, q: dict
) -> dict:
    """SPEC 3.9 prediction per model (kappa = 1) from DEV small-model data, Study 2 q and the list prices."""
    p0 = float(np.mean([r["Zs"] for r in dev_rows]))
    prompt = float(np.mean([r["len_prompt"] for r in dev_rows]))
    reply = float(np.mean([r["len"] for r in dev_rows]))
    verify_in = prompt + reply + judge_tokens
    rent = float(config["RENT_USD_PER_HOUR"])
    c_s = timing_dev["greedy"]["seconds"] / timing_dev["greedy"]["n"] * rent / 3600.0
    a0 = q["q"] * min(1.0, p0 / (1 - PRIMARY_EPSILON))
    out = {
        "spec": "SPEC 3.9",
        "inputs": {
            "p0_small_pass_rate_DEV": p0,
            "q_v81": q["q"],
            "q_per_setting": q["per_setting"],
            "q_source": q["source"],
            "a0": a0,
            "kappa": 1.0,
            "P_prompt_tokens": prompt,
            "L_l_small_reply_tokens": reply,
            "judge_tokens": judge_tokens,
            "V_in": verify_in,
            "c_s_usd": c_s,
            "rent_usd_per_hour": rent,
            "n_dev": len(dev_rows),
            "tokenizer": "Qwen/Qwen2.5-7B-Instruct chat template",
        },
        "models": {},
    }
    for role, model in models.items():
        p_in, p_out = price_per_token(config, model["id"])
        c_g = prompt * p_in + reply * p_out
        ratio = (c_s + verify_in * p_in + 1 * p_out + (1 - a0) * c_g) / c_g
        out["models"][role] = {
            "model": model["id"],
            "p_in_per_tok": p_in,
            "p_out_per_tok": p_out,
            "r": p_out / p_in,
            "mean_C_G": c_g,
            "pred_ratio_P2": ratio,
            "m": ratio - 1.0,
            "predicted_sign_P2_minus_P1": "-" if ratio < 1 else "+",
            "a_star_P2": break_even_accept_rate(p_out / p_in, verify_in, prompt, reply, c_s, p_out),
        }
    return out


def cal_prediction(dev: dict, cal: dict) -> dict:
    """SPEC 3.7 / 3.8 prediction of one model from DEV-fitted scorers and CAL thresholds."""
    scorers = fit_code_scorers(dev)
    prediction = api_regime_prediction(dev, cal, scorers, code_scores(cal, scorers), METHODS, method_cost)
    share = min(logprob_availability(dev), logprob_availability(cal))
    return prediction | {"v4_share_devcal": share, "v4_ok_devcal": share >= V4_MIN_SHARE}
