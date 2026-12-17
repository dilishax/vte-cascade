"""Study 2 methods P1-P8: their scores and their cost per question (Study 2 SPEC Section 5.8).

| id | method                         | score                                   |
|----|--------------------------------|-----------------------------------------|
| P1 | always large                   | -                                       |
| P2 | VtE-API (primary)              | V5 log-odds of the large model          |
| P3 | small-only features            | LR on S1-S6 (DEV)                       |
| P4 | pre-generation router          | PCA32 + LR on the prompt hidden mean    |
| P5 | small self-consistency (SC-5)  | vote share                              |
| P6 | small self-verify              | small model's own yes/no log-odds       |
| P7 | large short answer             | 1{short answer = small answer}          |
| P8 | VtE + SC                       | LR on [V5 log-odds, SC vote share]      |

Accepted questions keep the small greedy answer; rejected questions get the large answer (call G).
"""

from __future__ import annotations

import numpy as np

from ..core.scorers import (
    apply_logistic_scorer,
    apply_pca_logistic_scorer,
    fit_logistic_scorer,
    fit_pca_logistic_scorer,
)

METHODS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]


def cost_components(
    setting: dict, local_cost: dict, price_in: float | None = None, price_out: float | None = None
) -> dict[str, np.ndarray]:
    """USD per question of every cost component.

    Parameters
    ----------
    setting : dict
        Setting table with token counts ``G_in``, ``G_out``, ``V_in``, ``V_out``, ``S_in``,
        ``S_out`` (arrays (n,)), ``n`` and list prices ``p_in``, ``p_out`` (USD per token).
    local_cost : dict
        USD per question of the local components ``greedy``, ``sc``, ``tf``, ``hidden``
        (measured batched GPU seconds per question x rent).
    price_in, price_out : float, optional
        Override the list prices (price sweep).

    Returns
    -------
    dict of arrays (n,)
        API: ``G`` generate, ``V`` verify, ``Sapi`` short answer. Local: ``s`` small greedy,
        ``sc`` SC-5, ``self`` self-verify, ``s16`` S1-S6 features, ``router`` prompt hidden mean.
        ``self`` and ``s16`` both come from one teacher-forced forward and are both charged its time.
    """
    p_in = setting["p_in"] if price_in is None else price_in
    p_out = setting["p_out"] if price_out is None else price_out
    n = setting["n"]
    return {
        "G": setting["G_in"] * p_in + setting["G_out"] * p_out,
        "V": setting["V_in"] * p_in + setting["V_out"] * p_out,
        "Sapi": setting["S_in"] * p_in + setting["S_out"] * p_out,
        "s": np.full(n, local_cost["greedy"]),
        "sc": np.full(n, local_cost["sc"]),
        "self": np.full(n, local_cost["tf"]),
        "s16": np.full(n, local_cost["tf"]),
        "router": np.full(n, local_cost["hidden"]),
    }


def method_cost(method: str, accepted: np.ndarray, costs: dict[str, np.ndarray], local: bool = True) -> np.ndarray:
    """Cost per question of one method (SPEC 5.8).

    Parameters
    ----------
    method : one of METHODS
    accepted : bool array (n,)
        A = 1 where the small answer is accepted.
    costs : dict
        Output of :func:`cost_components`.
    local : bool
        False drops every local (GPU rent) component.

    Notes
    -----
    P4 decides before generation: a routed-to-small question costs C_s, a routed-to-large question
    costs only C_G (plus the router).
    """

    def local_part(key: str):
        return costs[key] if local else 0.0

    rejected = (~np.asarray(accepted, bool)).astype(float)
    accept_share = 1.0 - rejected
    return {
        "P1": costs["G"] + 0 * rejected,
        "P2": local_part("s") + costs["V"] + rejected * costs["G"],
        "P3": local_part("s") + local_part("s16") + rejected * costs["G"],
        "P4": accept_share * local_part("s") + local_part("router") + rejected * costs["G"],
        "P5": local_part("s") + local_part("sc") + rejected * costs["G"],
        "P6": local_part("s") + local_part("self") + rejected * costs["G"],
        "P7": local_part("s") + costs["Sapi"] + rejected * costs["G"],
        "P8": local_part("s") + local_part("sc") + costs["V"] + rejected * costs["G"],
    }[method]


def fit_api_cost_scorers(dev: dict) -> dict:
    """C2 scorers frozen on DEV (label 1 - D): P3 LR on S1-S6, P4 PCA32+LR on the prompt hidden
    mean, P8 LR on [V5 log-odds, SC share].

    For P8, -inf log-odds are replaced by (smallest finite DEV log-odds - 1); that floor is frozen
    as ``P8_lo_floor`` (-10 if DEV has no finite value).
    """
    finite = dev["lo"][np.isfinite(dev["lo"])]
    floor = float(finite.min() - 1.0) if len(finite) else -10.0
    p8_features = np.c_[np.where(np.isfinite(dev["lo"]), dev["lo"], floor), dev["sc"]]
    return {
        "P3": fit_logistic_scorer(dev["S"], 1 - dev["D"]),
        "P4": fit_pca_logistic_scorer(dev["H"], 1 - dev["D"]),
        "P8": fit_logistic_scorer(p8_features, 1 - dev["D"]),
        "P8_lo_floor": floor,
    }


def api_cost_scores(setting: dict, scorers: dict) -> dict[str, np.ndarray]:
    """Scores of P2-P8 for one setting table (higher = more likely D = 0)."""
    log_odds_p8 = np.where(np.isfinite(setting["lo"]), setting["lo"], scorers["P8_lo_floor"])
    return {
        "P2": setting["lo"],
        "P3": apply_logistic_scorer(setting["S"], scorers["P3"]),
        "P4": apply_pca_logistic_scorer(setting["H"], scorers["P4"]),
        "P5": setting["sc"],
        "P6": setting["self"],
        "P7": setting["short"],
        "P8": apply_logistic_scorer(np.c_[log_odds_p8, setting["sc"]], scorers["P8"]),
    }


def logprob_availability(setting: dict) -> float:
    """Check C10: share of V calls whose top tokens contain "yes" or "no"."""
    return float(np.mean([case != "neither" for case in setting["lo_case"]]))
