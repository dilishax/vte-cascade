"""AUROC, bootstrap confidence intervals and the cost-accuracy Pareto frontier (SPEC 2.7, 9.1)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

N_BOOTSTRAP = 1000


def finite_scores(scores: np.ndarray) -> np.ndarray:
    """Map -inf below every finite score and +inf above (order kept), for AUROC and regression."""
    scores = np.asarray(scores, float).copy()
    finite = scores[np.isfinite(scores)]
    low = (finite.min() if len(finite) else 0.0) - 1.0
    scores[np.isneginf(scores)] = low
    scores[np.isposinf(scores)] = (finite.max() if len(finite) else 0.0) + 1.0
    return scores


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC of ``scores`` for ``labels == 1``; NaN if only one class is present."""
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    if len(set(labels.tolist())) != 2:
        return float("nan")
    return float(roc_auc_score(labels, finite_scores(scores)))


def bootstrap_indices(n: int, seed: int = 0, n_boot: int = N_BOOTSTRAP) -> list[np.ndarray]:
    """``n_boot`` resamples of ``range(n)`` with replacement from ``default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(n_boot)]


def percentile_ci(values: Sequence[float]) -> list[float]:
    """2.5 and 97.5 percentiles, ignoring NaN; [nan, nan] if nothing is left."""
    values = np.asarray(values, float)
    values = values[values == values]
    return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else [float("nan")] * 2


def auroc_ci(labels: np.ndarray, scores: np.ndarray, resamples: list[np.ndarray]) -> list[float]:
    """[AUROC, CI low, CI high] with the given bootstrap resamples."""
    labels = np.asarray(labels)
    scores = finite_scores(scores)
    return [auroc(labels, scores)] + percentile_ci([auroc(labels[i], scores[i]) for i in resamples])


def auroc_diff_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    rival_scores: list[np.ndarray],
    resamples: list[np.ndarray],
) -> list[float]:
    """AUROC(scores) - max over rivals of AUROC(rival), paired bootstrap.

    The max over rivals is taken inside every resample.
    """
    labels = np.asarray(labels)
    scores = finite_scores(scores)
    rival_scores = [finite_scores(x) for x in rival_scores]

    def diff(i: np.ndarray) -> float:
        return auroc(labels[i], scores[i]) - max(auroc(labels[i], x[i]) for x in rival_scores)

    return [diff(np.arange(len(labels)))] + percentile_ci([diff(i) for i in resamples])


def mean_diff_ci(
    a: np.ndarray, b: np.ndarray, resamples: list[np.ndarray], denominator: np.ndarray | None = None
) -> list[float]:
    """mean(a) - mean(b) (optionally divided by mean(denominator)), paired bootstrap over questions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.ones_like(a) if denominator is None else np.asarray(denominator, float)

    def stat(i: np.ndarray) -> float:
        return (a[i].mean() - b[i].mean()) / den[i].mean()

    return [stat(np.arange(len(a)))] + percentile_ci([stat(i) for i in resamples])


def ratio_ci(a: np.ndarray, b: np.ndarray, resamples: list[np.ndarray]) -> list[float]:
    """mean(a) / mean(b), paired bootstrap over questions."""
    a, b = np.asarray(a, float), np.asarray(b, float)

    def stat(i: np.ndarray) -> float:
        return a[i].mean() / b[i].mean()

    return [stat(np.arange(len(a)))] + percentile_ci([stat(i) for i in resamples])


def pareto_frontier(
    cost: dict[str, float], accuracy: dict[str, float], cheaper: float = 0.05, acc_tol: float = 0.005
) -> dict[str, bool]:
    """Frontier membership (SPEC 9.1 H3b).

    Method x is on the frontier iff no other method is at least ``cheaper`` (5%) cheaper AND not
    lower in accuracy by more than ``acc_tol`` (0.5 points).
    """
    return {
        x: not any(y != x and cost[y] <= (1 - cheaper) * cost[x] and accuracy[y] >= accuracy[x] - acc_tol for y in cost)
        for x in cost
    }
