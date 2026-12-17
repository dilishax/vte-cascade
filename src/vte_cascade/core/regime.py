"""Regime model: when does generate-then-verify pay? (Study 2 SPEC Sections 2.8, 4.6, 5.9).

Two predictions are written BEFORE any TEST data of a setting is seen:
- GPU (round 2): latency ratios of SD (M3), VtE+SD (M5) and VtE-R (M6) vs the large model alone.
- API (Study 2): cost ratio vs P1 of every method P2-P8, the break-even accept rate a*(r), the
  predicted winner and the predicted sign of (P2 - P1).
"""

from __future__ import annotations

import numpy as np

from ..api_cost.methods import METHODS, method_cost
from .ltt import EPSILONS, PRIMARY_EPSILON, accept, ltt_threshold
from .scorers import apply_logistic_scorer

KAPPA_MIN_ACCEPTED = 5


def oracle_accept_rate(p_agree: float, epsilon: float) -> float:
    """Best accept rate any score can reach at risk epsilon: min(1, P(D=0) / (1 - epsilon))."""
    return min(1.0, p_agree / (1 - epsilon))


def break_even_accept_rate(
    r: float,
    verify_input_tokens: float,
    prompt_tokens: float,
    large_output_tokens: float,
    small_cost: float,
    price_out: float,
) -> float:
    """Break-even accept rate a*(r) of P2 vs P1 with kappa = 1 (SPEC 5.9).

    a*(r) = [V_in / r + 1 + c_s / p_out] / [P / r + L_l]

    Parameters
    ----------
    r : float
        Output / input price ratio p_out / p_in.
    verify_input_tokens : float
        Mean input tokens of the verify call V (V_in).
    prompt_tokens : float
        Mean input tokens of the generate call G (P).
    large_output_tokens : float
        Mean output tokens of G (L_l).
    small_cost : float
        Local cost per question of the small model, USD (c_s).
    price_out : float
        Output price, USD per token (p_out).
    """
    return (verify_input_tokens / r + 1 + small_cost / price_out) / (prompt_tokens / r + large_output_tokens)


def gpu_regime_prediction(
    dev: dict, cal: dict, scorers: dict, thresholds: dict, kstar: dict, dev_timing: list[dict]
) -> dict:
    """Round 2 regime prediction from DEV timings and CAL labels (SPEC 4.6).

    Parameters
    ----------
    dev, cal : dict of arrays
        Saved DEV / CAL arrays (``V``, ``D``) of the A2 stage.
    scorers : dict
        Frozen scorers; ``scorers["VtE"]`` is the VtE logistic scorer.
    thresholds : dict
        ``thresholds["VtE"][str(eps)]`` = t_hat on CAL.
    kstar : dict
        K* search result: ``K_star``, ``dev_idx``, per-K runs (``ms``) and M1 runs (``ms``).
    dev_timing : list of dict
        Per DEV question (first 50): batch-1 ``T_s``, ``T_v``, ``T_rb`` (ms) and VtE score ``s``.

    Returns
    -------
    dict
        Prediction payload (inputs, predicted latency ratios, winners, kappa, oracle bound).
    """
    k_star = kstar["K_star"]
    dev_idx = kstar["dev_idx"]
    t_hat = thresholds["VtE"][str(PRIMARY_EPSILON)]
    t_small, t_verify, t_rollback, score = (np.array([r[k] for r in dev_timing]) for k in ("T_s", "T_v", "T_rb", "s"))
    t_sd = np.array([r["ms"] for r in kstar["K"][str(k_star)]["runs"]])
    t_large = np.array([r["ms"] for r in kstar["M1"]])
    accept_rate = float(accept(apply_logistic_scorer(cal["V"], scorers["VtE"]), t_hat).mean())
    accepted = accept(score, t_hat)
    rejected = ~accepted
    kappa = float(t_sd[accepted].mean() / t_sd.mean()) if accepted.sum() >= KAPPA_MIN_ACCEPTED else 1.0
    sd_rejected = float(t_sd[rejected].mean()) if rejected.any() else float(t_sd.mean())
    rollback_rejected = float(t_rollback[rejected].mean()) if rejected.any() else float(t_rollback.mean())
    mean_large = float(t_large.mean())
    front_ms = float((t_small + t_verify).mean())
    predicted = {
        "M3": float(t_sd.mean()) / mean_large,
        "M5": (front_ms + (1 - accept_rate) * sd_rejected) / mean_large,
        "M6": (front_ms + (1 - accept_rate) * rollback_rejected) / mean_large,
    }
    dev_agree = dev["D"][dev_idx] == 0
    p_agree_cal = float(1 - cal["D"].mean())
    a_oracle = oracle_accept_rate(p_agree_cal, PRIMARY_EPSILON)
    max_saving = a_oracle * (float(t_sd[dev_agree].mean()) if dev_agree.any() else 0.0)
    return {
        "spec": "SPEC 4.6",
        "n_dev_timing": len(dev_idx),
        "K_star": k_star,
        "t_hat_VtE_eps0.05": t_hat,
        "accept_rate_CAL_a": accept_rate,
        "kappa": kappa,
        "kappa_rule": (
            "mean T_sd over DEV[0:50] with score >= t_hat / mean T_sd over DEV[0:50]; 1 if fewer than 5 accepted"
        ),
        "n_accepted_dev_timing": int(accepted.sum()),
        "mean_ms": {
            "T_s": float(t_small.mean()),
            "T_v": float(t_verify.mean()),
            "T_l": mean_large,
            "T_sd": float(t_sd.mean()),
            "T_rb": float(t_rollback.mean()),
            "T_sd_rejected": sd_rejected,
            "T_rb_rejected": rollback_rejected,
        },
        "predicted_ratio": predicted,
        "predicted_winner_M5_vs_M3": "M5" if predicted["M5"] < predicted["M3"] else "M3",
        "predicted_winner_M6_vs_M3": "M6" if predicted["M6"] < predicted["M3"] else "M3",
        "oracle": {
            "P_CAL(D=0)": p_agree_cal,
            "a_oracle": a_oracle,
            "eps": PRIMARY_EPSILON,
            "front_cost_ms": front_ms,
            "max_saving_ms": max_saving,
            "cascade_cannot_beat_SD_even_with_perfect_verifier": front_ms > max_saving,
        },
        "inputs": {
            "T_s": t_small.tolist(),
            "T_v": t_verify.tolist(),
            "T_rb": t_rollback.tolist(),
            "T_sd": t_sd.tolist(),
            "T_l": t_large.tolist(),
            "score": score.tolist(),
            "D_dev": dev["D"][dev_idx].tolist(),
        },
    }


def api_regime_prediction(
    dev: dict, cal: dict, scorers: dict, scores_cal: dict, methods: list[str] | None = None, cost_fn=None
) -> dict:
    """Study 2 regime prediction of one setting from CAL only (SPEC 5.9).

    Parameters
    ----------
    dev, cal : dict
        Setting tables (see :func:`vte_cascade.part_c_setting.load_setting`).
    scorers : dict
        DEV-fitted scorers of P3, P4, P8.
    scores_cal : dict
        CAL scores of P2-P8.
    methods, cost_fn : optional
        Method list (first = P1) and cost function of another task (default: Study 2 ``METHODS``, ``method_cost``).

    Returns
    -------
    dict
        Per method: t_hat for every epsilon, CAL accept rate a, kappa, predicted cost ratio vs P1
        (kappa-aware and kappa = 1). Plus r, token means, a*(r), predicted winner, sign and margin m.
    """
    methods = methods or METHODS
    cost_fn = cost_fn or method_cost
    costs = cal["C"]
    gen_cost = costs["G"]
    mean_gen_cost = float(gen_cost.mean())
    thresholds = {m: {str(e): ltt_threshold(scores_cal[m], cal["D"], e) for e in EPSILONS} for m in scores_cal}
    r = cal["p_out"] / cal["p_in"]
    rows = {}
    for m in methods[1:]:
        accepted = accept(scores_cal[m], thresholds[m][str(PRIMARY_EPSILON)])
        a = float(accepted.mean())
        kappa = float(gen_cost[~accepted].mean() / mean_gen_cost) if (~accepted).any() else 1.0
        # local + call costs paid on every question (P4: A * C_s)
        always = cost_fn(m, accepted, costs) - (~accepted) * gen_cost
        predicted = (float(always.mean()) + (1 - a) * kappa * mean_gen_cost) / mean_gen_cost
        rows[m] = {
            "t_hat": thresholds[m],
            "a": a,
            "kappa": kappa,
            "pred_ratio": predicted,
            "pred_ratio_kappa1": (float(always.mean()) + (1 - a) * mean_gen_cost) / mean_gen_cost,
        }
    winner = min([("P1", 1.0)] + [(m, rows[m]["pred_ratio"]) for m in rows], key=lambda x: x[1])[0]
    prompt_tokens = float(cal["G_in"].mean())
    large_out = float(cal["G_out"].mean())
    verify_in = float(cal["V_in"].mean())
    small_cost = float(costs["s"].mean())
    return {
        "r": r,
        "p_in_per_tok": cal["p_in"],
        "p_out_per_tok": cal["p_out"],
        "P": prompt_tokens,
        "L_l": large_out,
        "V_in": verify_in,
        "c_s": small_cost,
        "mean_C_G": mean_gen_cost,
        "a_star_P2": break_even_accept_rate(r, verify_in, prompt_tokens, large_out, small_cost, cal["p_out"]),
        "methods": rows,
        "predicted_winner": winner,
        "m": rows["P2"]["pred_ratio"] - 1.0,
        "predicted_sign_P2_minus_P1": "-" if rows["P2"]["pred_ratio"] < 1 else "+",
        "scorers": scorers,
        "n_dev": dev["n"],
        "n_cal": cal["n"],
        "P_CAL(D=0)": float(1 - cal["D"].mean()),
    }
