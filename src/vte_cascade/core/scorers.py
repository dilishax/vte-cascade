"""Scorers trained on DEV and frozen as plain numbers (JSON-serialisable dicts).

Label convention everywhere: y = 1 - D (1 = small answer equals the large answer).
"""

from __future__ import annotations

import numpy as np


def fit_logistic_scorer(features: np.ndarray, labels: np.ndarray) -> dict:
    """StandardScaler + LogisticRegression(C=1.0, max_iter=1000).

    Parameters
    ----------
    features : array (n, d)
    labels : array (n,)
        1 - D.

    Returns
    -------
    dict
        ``mean``, ``scale``, ``coef``, ``intercept``. If only one class is present (tiny smoke
        runs) the scorer is constant at the base rate and has ``constant: True``.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    features = np.asarray(features, float)
    labels = np.asarray(labels, float)
    scaler = StandardScaler().fit(features)
    if len(set(labels)) < 2:
        p = float(np.clip(labels.mean(), 1e-3, 1 - 1e-3))
        return {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": [0.0] * features.shape[1],
            "intercept": float(np.log(p / (1 - p))),
            "constant": True,
        }
    model = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(features), labels)
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }


def apply_logistic_scorer(features: np.ndarray, scorer: dict) -> np.ndarray:
    """Probability of y = 1 for each row of ``features`` (n, d) under a frozen logistic scorer."""
    z = (np.asarray(features, float) - np.asarray(scorer["mean"])) / np.asarray(scorer["scale"])
    return 1 / (1 + np.exp(-(z @ np.asarray(scorer["coef"]) + scorer["intercept"])))


def score_one(features: np.ndarray, scorer: dict) -> float:
    """Same as :func:`apply_logistic_scorer` for one feature vector (d,) (used at batch 1 on GPU)."""
    z = (np.asarray(features) - scorer["mean"]) / scorer["scale"]
    return float(1 / (1 + np.exp(-(z @ np.asarray(scorer["coef"]) + scorer["intercept"]))))


def fit_pca_logistic_scorer(features: np.ndarray, labels: np.ndarray, n_components: int = 32) -> dict:
    """PCA(min(32, n - 1, d), random_state 0) + LogisticRegression(C=1, max_iter=2000), no scaling.

    Used by the large prefill router (round 2) and P4 (Study 2) on prompt hidden-state means.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    features = np.asarray(features, float)
    labels = np.asarray(labels, float)
    k = int(min(n_components, features.shape[0] - 1, features.shape[1]))
    pca = PCA(n_components=k, random_state=0).fit(features)
    projected = pca.transform(features)
    out = {"mean": pca.mean_.tolist(), "components": pca.components_.tolist(), "k": k}
    if len(set(labels)) < 2:
        p = float(np.clip(labels.mean(), 1e-3, 1 - 1e-3))
        return out | {"coef": [0.0] * k, "intercept": float(np.log(p / (1 - p))), "constant": True}
    model = LogisticRegression(C=1.0, max_iter=2000).fit(projected, labels)
    return out | {"coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def apply_pca_logistic_scorer(features: np.ndarray, scorer: dict) -> np.ndarray:
    """Probability of y = 1 for each row under a frozen PCA + logistic scorer."""
    projected = (np.asarray(features, float) - np.asarray(scorer["mean"])) @ np.asarray(scorer["components"]).T
    return 1 / (1 + np.exp(-(projected @ np.asarray(scorer["coef"]) + scorer["intercept"])))


def round2_scores(arrays: dict, hidden: np.ndarray, scorers: dict) -> dict[str, np.ndarray]:
    """Every round 2 score of Study 2 SPEC 4.5 for one split (higher = more likely D = 0).

    Parameters
    ----------
    arrays : dict
        Saved split arrays (``V``, ``S``, ``lo``, ``self_lo``, ``sc_share``, ``short_eq``).
    hidden : array (n, hidden size)
        Large-model prompt hidden-state means.
    scorers : dict
        ``VtE`` and ``Small`` logistic scorers, ``Router`` PCA + logistic scorer.
    """
    return {
        "VtE": apply_logistic_scorer(arrays["V"], scorers["VtE"]),
        "V5": arrays["lo"],
        "Small-combined": apply_logistic_scorer(arrays["S"], scorers["Small"]),
        "Small self-verify": arrays["self_lo"],
        "Small SC-5": arrays["sc_share"],
        "Large short answer": arrays["short_eq"],
        "Large prefill router": apply_pca_logistic_scorer(hidden, scorers["Router"]),
    }
