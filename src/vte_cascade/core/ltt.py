"""Learn-then-Test (LTT) calibration of an accept threshold and the re-split guarantee test.

The guarantee assumes that calibration and test questions are exchangeable (drawn from the same
distribution). The loss of one question is ``accepted and D = 1``; LTT controls its expected value
below epsilon with probability at least 1 - delta.
"""

from __future__ import annotations

import functools

import numpy as np
from scipy.stats import beta

DELTA = 0.10
EPSILONS = [0.03, 0.05, 0.10]
PRIMARY_EPSILON = 0.05
QUANTILE_LEVELS = np.round(np.linspace(1, 0, 201), 3)  # SPEC 2.5: 1.000, 0.995, ..., 0.000
N_CAL_RESPLIT = [100, 300]
N_SPLITS = 1000
RESPLIT_SEED0 = 5000


@functools.lru_cache(maxsize=64)
def _clopper_pearson_table(n: int) -> np.ndarray:
    k = np.arange(n + 1)
    return np.where(k >= n, 1.0, beta.ppf(1 - DELTA, k + 1, np.maximum(n - k, 1)))


def clopper_pearson_upper(k: np.ndarray | int, n: int) -> np.ndarray:
    """One-sided Clopper-Pearson upper bound (confidence 1 - delta) of a rate with k events in n."""
    return _clopper_pearson_table(int(n))[np.asarray(k)]


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """CAL score quantiles at the 201 levels, de-duplicated, strictest first.

    numpy ``inverted_cdf`` quantiles are actual CAL values. Non-finite candidates (from -inf
    "always reject" scores) are dropped.
    """
    scores = np.asarray(scores, float)
    if not len(scores):
        return np.array([])
    q = np.unique(np.quantile(scores, QUANTILE_LEVELS, method="inverted_cdf"))[::-1]
    return q[np.isfinite(q)]


def accept(scores: np.ndarray, threshold: float | None) -> np.ndarray:
    """Accept mask ``score >= threshold``; a threshold of None accepts nothing."""
    if threshold is None:
        return np.zeros(len(scores), bool)
    return np.asarray(scores, float) >= threshold


def ltt_threshold(scores: np.ndarray, disagree: np.ndarray, epsilon: float) -> float | None:
    """LTT threshold on the 201-level quantile grid (Study 2 SPEC 2.5).

    Candidates are tested in a fixed sequence from the strictest; a candidate passes while the
    Clopper-Pearson upper bound of the CAL risk (accepted and D = 1) is <= epsilon; testing stops
    at the first failure.

    Parameters
    ----------
    scores : array (n,)
        CAL scores, higher = more likely D = 0.
    disagree : array (n,)
        D labels (1 = small and large answers differ).
    epsilon : float
        Target risk.

    Returns
    -------
    float or None
        The last passing candidate; None = accept nothing.
    """
    scores = np.asarray(scores, float)
    disagree = np.asarray(disagree, float)
    n = len(scores)
    candidates = candidate_thresholds(scores)
    if not len(candidates):
        return None
    order = np.argsort(-scores, kind="stable")
    cum_disagree = np.concatenate([[0], np.cumsum(disagree[order])])
    # number of accepted questions with D = 1, per candidate
    k = cum_disagree[np.searchsorted(-scores[order], -candidates, side="right")].astype(int)
    passes = clopper_pearson_upper(k, n) <= epsilon
    last = (len(passes) if passes.all() else int(np.argmin(passes))) - 1
    return float(candidates[last]) if last >= 0 else None


# round 1 used a fixed grid t = 1.00, 0.99, ..., 0.00 instead of CAL quantiles (round-1 SPEC).
FIXED_GRID = np.round(np.linspace(1, 0, 101), 2)


def ltt_index_fixed_grid(scores: np.ndarray, disagree: np.ndarray, epsilon: float) -> int:
    """Round 1 LTT on the fixed grid ``FIXED_GRID``: index of t_hat, or -1 (accept nothing)."""
    k = ((scores[None, :] >= FIXED_GRID[:, None]) & (disagree[None, :] == 1)).sum(1)
    k = np.asarray(k)
    n = len(scores)
    passes = np.where(k >= n, 1.0, beta.ppf(1 - DELTA, k + 1, np.maximum(n - k, 1))) <= epsilon
    return (len(passes) if passes.all() else int(np.argmin(passes))) - 1


def ltt_threshold_fixed_grid(scores: np.ndarray, disagree: np.ndarray, epsilon: float) -> float | None:
    """Round 1 LTT threshold on the fixed grid; None = accept nothing."""
    i = ltt_index_fixed_grid(np.asarray(scores, float), np.asarray(disagree, float), epsilon)
    return float(FIXED_GRID[i]) if i >= 0 else None


def resplit_test(
    scores: np.ndarray,
    disagree: np.ndarray,
    epsilons: list[float] = EPSILONS,
    n_cals: list[int] = N_CAL_RESPLIT,
    n_splits: int = N_SPLITS,
    seed0: int = RESPLIT_SEED0,
) -> list[dict]:
    """Re-split guarantee test (SPEC 2.6).

    The pool (CAL and TEST together) is permuted with ``default_rng(seed0 + j)`` for split j and
    cut into two halves; LTT is calibrated on the first ``n_cal`` items of the first half and the
    realised risk is measured on the whole second half. The same split serves all epsilons and n_cal.

    Returns
    -------
    list of dict
        One row per (n_cal, epsilon): violation rate (share of splits with risk > epsilon), mean
        risk, mean accept rate, n_cal used (capped at half the pool) and pool size.
    """
    scores = np.asarray(scores, float)
    disagree = np.asarray(disagree, float)
    n = len(scores)
    half = n // 2
    per_cell: dict[tuple[int, float], list[tuple[float, float]]] = {}
    for j in range(n_splits):
        perm = np.random.default_rng(seed0 + j).permutation(n)
        first, second = perm[:half], perm[half:]
        for n_cal in n_cals:
            cal = first[: min(n_cal, half)]
            for eps in epsilons:
                t_hat = ltt_threshold(scores[cal], disagree[cal], eps)
                acc = accept(scores[second], t_hat)
                risk = float((acc & (disagree[second] == 1)).mean())
                per_cell.setdefault((n_cal, eps), []).append((risk, float(acc.mean())))
    rows = []
    for (n_cal, eps), values in sorted(per_cell.items()):
        r = np.array(values)
        rows.append(
            {
                "n_cal": n_cal,
                "n_cal_used": min(n_cal, half),
                "eps": eps,
                "violation": float((r[:, 0] > eps).mean()),
                "risk": float(r[:, 0].mean()),
                "accept": float(r[:, 1].mean()),
                "n_pool": n,
            }
        )
    return rows
