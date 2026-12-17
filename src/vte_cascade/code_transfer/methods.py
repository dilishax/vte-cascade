"""Code-task methods P1-P11 (Study 3 SPEC Section 3.5): scores, DEV-fitted scorers and cost per task.

| id  | method                        | score                                              |
|-----|-------------------------------|----------------------------------------------------|
| P1  | always large                  | -                                                  |
| P2  | VtE-API (primary)             | V5 log-odds of the large model                     |
| P3  | small-only features           | LR on S1-S6 (DEV)                                  |
| P4  | pre-generation router         | PCA32 + LR on the prompt hidden mean (DEV)         |
| P5  | small SC-5                    | visible-example output agreement of the 5 samples  |
| P6  | small self-verify             | small model's own yes/no log-odds                  |
| P8  | VtE + SC                      | LR on [V5, P5 score] (DEV)                         |
| P9  | visible-example check         | share of visible examples a_s passes (none: 0.5)   |
| P10 | AutoMix-style self-verify     | share of 8 AutoMix samples that say "correct"      |
| P11 | VtE + visible examples        | LR on [V5, P9 score] (DEV)                         |

Accepted tasks keep the small program; rejected tasks get the large program (call G).
"""

from __future__ import annotations

import numpy as np

from ..core.scorers import (
    apply_logistic_scorer,
    apply_pca_logistic_scorer,
    fit_logistic_scorer,
    fit_pca_logistic_scorer,
)

METHODS = ["P1", "P2", "P3", "P4", "P5", "P6", "P8", "P9", "P10", "P11"]
SMALL_ONLY = ["P3", "P5", "P6", "P9", "P10"]  # SPEC 9.1 K-S
SENSITIVITY = ["P10_k32"]  # SPEC_DEVIATIONS D1 (report only)


def cost_components(
    table: dict, local: dict, rent_usd_per_hour: float, price_in: float | None = None, price_out: float | None = None
) -> dict[str, np.ndarray]:
    """USD per task of every cost component.

    Parameters
    ----------
    table : dict
        Token counts ``G_in``, ``G_out``, ``V_in``, ``V_out``, sandbox CPU seconds per task ``cpu_vis_small``,
        ``cpu_vis_sc``, ``n`` and list prices ``p_in``, ``p_out`` (USD per token).
    local : dict
        GPU seconds per task of ``greedy``, ``sc``, ``tf``, ``hidden``, ``automix8``, ``automix_extra``.
    rent_usd_per_hour : float
        Rent of the GPU server (local GPU seconds and sandbox CPU seconds are charged at it).
    """
    p_in = table["p_in"] if price_in is None else price_in
    p_out = table["p_out"] if price_out is None else price_out
    rent = rent_usd_per_hour / 3600.0
    n = table["n"]

    def full(key):
        return np.full(n, local[key] * rent)

    return {
        "G": table["G_in"] * p_in + table["G_out"] * p_out,
        "V": table["V_in"] * p_in + table["V_out"] * p_out,
        "s": full("greedy"),
        "sc": full("sc"),
        "self": full("tf"),
        "s16": full("tf"),
        "router": full("hidden"),
        "automix": full("automix8"),
        "automix32": full("automix8") + full("automix_extra"),
        "exec_small": table["cpu_vis_small"] * rent,
        "exec_sc": table["cpu_vis_sc"] * rent,
    }


def method_cost(method: str, accepted: np.ndarray, costs: dict[str, np.ndarray], local: bool = True) -> np.ndarray:
    """Cost per task of one method (SPEC 3.5). ``local=False`` drops every local (rent) component."""

    def lp(*keys):
        return sum(costs[k] for k in keys) if local else 0.0

    rejected = (~np.asarray(accepted, bool)).astype(float)
    escalate = rejected * costs["G"]
    if method == "P1":
        return costs["G"] + 0 * rejected
    if method == "P4":
        return (1.0 - rejected) * lp("s") + lp("router") + escalate
    parts = {
        "P2": (("s",), True),
        "P3": (("s", "s16"), False),
        "P5": (("s", "sc", "exec_small", "exec_sc"), False),
        "P6": (("s", "self"), False),
        "P8": (("s", "sc", "exec_small", "exec_sc"), True),
        "P9": (("s", "exec_small"), False),
        "P10": (("s", "automix"), False),
        "P10_k32": (("s", "automix32"), False),
        "P11": (("s", "exec_small"), True),
    }
    keys, verify = parts[method]
    return lp(*keys) + (costs["V"] if verify else 0.0) + escalate


def _floor(dev_lo: np.ndarray) -> float:
    finite = dev_lo[np.isfinite(dev_lo)]
    return float(finite.min() - 1.0) if len(finite) else -10.0


def fit_code_scorers(dev: dict) -> dict:
    """DEV-fitted scorers (label 1 - D): P3, P4, P8 [V5, P5], P11 [V5, P9]; -inf V5 floored as in Study 2 P8."""
    floor = _floor(dev["lo"])
    lo = np.where(np.isfinite(dev["lo"]), dev["lo"], floor)
    y = 1 - dev["D"]
    return {
        "P3": fit_logistic_scorer(dev["S"], y),
        "P4": fit_pca_logistic_scorer(dev["H"], y),
        "P8": fit_logistic_scorer(np.c_[lo, dev["p5"]], y),
        "P11": fit_logistic_scorer(np.c_[lo, dev["p9"]], y),
        "lo_floor": floor,
    }


def code_scores(table: dict, scorers: dict) -> dict[str, np.ndarray]:
    """Scores of P2-P11 and the P10 k = 32 sensitivity row (higher = more likely D = 0)."""
    lo = np.where(np.isfinite(table["lo"]), table["lo"], scorers["lo_floor"])
    return {
        "P2": table["lo"],
        "P3": apply_logistic_scorer(table["S"], scorers["P3"]),
        "P4": apply_pca_logistic_scorer(table["H"], scorers["P4"]),
        "P5": table["p5"],
        "P6": table["self"],
        "P8": apply_logistic_scorer(np.c_[lo, table["p5"]], scorers["P8"]),
        "P9": table["p9"],
        "P10": table["p10"],
        "P11": apply_logistic_scorer(np.c_[lo, table["p9"]], scorers["P11"]),
        "P10_k32": table["p10_k32"],
    }


def logprob_availability(table: dict) -> float:
    """Check V4: share of V calls whose top tokens contain "yes" or "no"."""
    return float(np.mean([case != "neither" for case in table["lo_case"]])) if table["n"] else float("nan")
