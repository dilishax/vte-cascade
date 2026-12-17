"""Predicted versus observed saving on several task profiles (advisor change 5).

The analytic model must predict the measured saving before the measured data is opened.
This module therefore has two halves that never meet in one step:

``predict``  uses DEV and CAL only: the threshold comes from the CAL set (Learn-then-Test),
              the costs come from the CAL set, and the prediction is written to a prediction
              file whose SHA-256 is recorded.
``observe``  uses the TEST set with that threshold unchanged and the prediction file's
              recorded hash as a guard.

Both halves report a steady-state (per-query) result and a setup-inclusive result (the net
saving after a given traffic volume, with the calibration cost counted once). The cost basis
is named in every row: a replay of the logged component costs, the actual endpoint billing,
or a live end-to-end latency measurement are different things and are never mixed.
"""

from __future__ import annotations

import numpy as np

from ..core.ltt import accept, ltt_threshold
from .economics import net_savings


def saving_of(setting: dict, accepted: np.ndarray) -> dict:
    """Per-question saving of the cascade against "always large", teacher restarting on reject.

    ``mean(A * C_L) - C_s - C_v``; ``mean(A * C_L)`` is computed from the accepted
    questions, not replaced by ``alpha * mean(C_L)``.
    """
    a = np.asarray(accepted, float)
    cost = setting["cost"]
    large = np.asarray(cost["large"], float)
    per_q = float(
        (a * large).mean()
        - np.asarray(cost["small"], float).mean()
        - np.asarray(cost["verify"], float).mean()
    )
    mean_large = float(large.mean())
    return {
        "saving_per_query": per_q,
        "mean_cost_large": mean_large,
        "saving_percent": float(100.0 * per_q / mean_large) if mean_large else float("nan"),
        "r_s": float(np.asarray(cost["small"], float).mean() / mean_large),
        "r_v": float(np.asarray(cost["verify"], float).mean() / mean_large),
        "alpha": float(a.mean()),
        "cost_basis": setting.get("cost_basis", "logged component replay"),
    }


def predict(
    setting_cal: dict,
    epsilon: float,
    n_calibration: int,
    setup_cost: float | None = None,
    traffic_horizons: list[int] | None = None,
) -> dict:
    """The prediction of one setting, made from the CAL set only."""
    t_hat = ltt_threshold(setting_cal["score"], setting_cal["D"], epsilon)
    accepted = accept(setting_cal["score"], t_hat)
    sav = saving_of(setting_cal, accepted)
    setup = (
        float(n_calibration)
        * (
            sav["mean_cost_large"]
            + np.asarray(setting_cal["cost"]["small"]).mean()
            + np.asarray(setting_cal["cost"]["verify"]).mean()
        )
        if setup_cost is None
        else float(setup_cost)
    )
    horizons = traffic_horizons or []
    return {
        "n": setting_cal["n"],
        "t_hat": t_hat,
        "epsilon": epsilon,
        "accept_rate": sav["alpha"],
        "saving_per_query": sav["saving_per_query"],
        "saving_percent": sav["saving_percent"],
        "r_s": sav["r_s"],
        "r_v": sav["r_v"],
        "mean_cost_large": sav["mean_cost_large"],
        "setup_cost": setup,
        "break_even_volume": None if sav["saving_per_query"] <= 0 else setup / sav["saving_per_query"],
        "net_saving_at_horizons": {
            str(h): net_savings(h, sav["saving_per_query"], setup) for h in horizons
        },
        "cost_basis": sav["cost_basis"],
        "unit": setting_cal.get("unit", "usd"),
    }


def observe(setting_test: dict, t_hat: float | None) -> dict:
    """The measurement of one setting on the TEST set, with the threshold unchanged."""
    accepted = accept(setting_test["score"], t_hat)
    sav = saving_of(setting_test, accepted)
    return {
        "n": setting_test["n"],
        "t_hat": t_hat,
        "accept_rate": sav["alpha"],
        "saving_per_query": sav["saving_per_query"],
        "saving_percent": sav["saving_percent"],
        "r_s": sav["r_s"],
        "r_v": sav["r_v"],
        "mean_cost_large": sav["mean_cost_large"],
        "cost_basis": sav["cost_basis"],
        "unit": setting_test.get("unit", "usd"),
    }


def compare(prediction: dict, observation: dict, traffic_horizons: list[int]) -> dict:
    """Predicted versus observed: error in percentage points, sign and winner agreement."""
    pred_pct = prediction["saving_percent"]
    obs_pct = observation["saving_percent"]
    rows = []
    for h in traffic_horizons:
        p = net_savings(h, prediction["saving_per_query"], prediction["setup_cost"])
        o = net_savings(h, observation["saving_per_query"], prediction["setup_cost"])
        rows.append(
            {
                "traffic": h,
                "predicted_net": p,
                "observed_net": o,
                "error": p - o,
                "predicted_positive": bool(p > 0),
                "observed_positive": bool(o > 0),
                "sign_agreement": bool((p > 0) == (o > 0)),
            }
        )
    return {
        "predicted_saving_percent": pred_pct,
        "observed_saving_percent": obs_pct,
        "error_percentage_points": pred_pct - obs_pct,
        "absolute_error_percentage_points": abs(pred_pct - obs_pct),
        "sign_agreement": bool((pred_pct > 0) == (obs_pct > 0)),
        "winner_agreement": bool(
            (prediction["saving_per_query"] > 0) == (observation["saving_per_query"] > 0)
        ),
        "accept_rate_predicted": prediction["accept_rate"],
        "accept_rate_observed": observation["accept_rate"],
        "setup_inclusive": rows,
    }


def profile_rows(profiles: list[dict]) -> list[dict]:
    """Flatten the per-profile comparisons into table rows."""
    rows = []
    for p in profiles:
        c = p["comparison"]
        rows.append(
            {
                "profile": p["profile"],
                "dataset": p["dataset"],
                "model": p["model"],
                "predicted_saving_percent": c["predicted_saving_percent"],
                "observed_saving_percent": c["observed_saving_percent"],
                "error_pp": c["error_percentage_points"],
                "abs_error_pp": c["absolute_error_percentage_points"],
                "sign_agreement": c["sign_agreement"],
                "winner_agreement": c["winner_agreement"],
                "accept_rate_predicted": c["accept_rate_predicted"],
                "accept_rate_observed": c["accept_rate_observed"],
                "cost_basis": p["cost_basis"],
            }
        )
    return rows


def mae_pp(rows: list[dict]) -> float:
    """Mean absolute error of the predicted saving, in percentage points."""
    vals = [r["abs_error_pp"] for r in rows if r["abs_error_pp"] == r["abs_error_pp"]]
    return float(np.mean(vals)) if vals else float("nan")
