"""Teacher fidelity, the training-free verifier and the stress test of advisor change 4.

Three boundaries of the methodology are made explicit here.

**Fidelity is not correctness.** ``A`` is the accept indicator and ``D`` the label-free
disagreement (the small answer differs from the teacher's answer). The claim is

    Delta = E[A * (Z_L - Z_s)]  <=  E[A * D]

The right-hand side bounds the loss in accuracy of the cascade against the teacher: it holds
whenever ``D = 0`` implies equal correctness, i.e. whenever two answers that the evaluation
rule calls equal are equally correct. That implication is *audited*, not assumed: missing
parses, the numeric tolerance, the normalisation of the answers and (for code) the digest of
the output are checked before the bound is claimed.

**The verifier is training-free.** The score is the teacher's "Yes" probability, read from
the judge pass: the V5 log-odds of the API runs, ``sigmoid(lo)`` of the local round-2 runs
and ``V[:, 4]`` of round 1. The old fitted logistic verifier is kept only for comparison and
is never used to route in the new primary method.

**The assumptions are stress-tested.** A threshold locked on the source calibration set is
applied unchanged to a shifted distribution; what breaks is reported, not repaired.
"""

from __future__ import annotations

import numpy as np

from ..core.stats import auroc, auroc_ci, bootstrap_indices

TOL = 1e-9


def fidelity_report(
    accepted: np.ndarray,
    z_large: np.ndarray,
    z_small: np.ndarray,
    disagree: np.ndarray,
    a_s_none: np.ndarray | None = None,
    a_l_none: np.ndarray | None = None,
) -> dict:
    """Teacher fidelity of a cascade, with the audit of the implication behind the bound.

    ``Delta`` is the mean accuracy loss against the teacher over the accepted questions
    (``Z`` is 1 for a correct answer, 0 otherwise); ``E[A * D]`` is the accepted
    disagreement rate. The bound holds when ``Delta <= E[A * D] + TOL``.
    """
    a = np.asarray(accepted, float)
    z_l = np.asarray(z_large, float)
    z_s = np.asarray(z_small, float)
    d = np.asarray(disagree, float)
    n = len(a)
    delta = float((a * (z_l - z_s)).mean())
    bound = float((a * d).mean())
    d0 = d == 0
    implication_violations = int(((d0) & (z_l != z_s)).sum())
    out = {
        "n": n,
        "accept_rate": float(a.mean()),
        "delta_accuracy_loss": delta,
        "bound_EAD": bound,
        "bound_holds": bool(delta <= bound + TOL),
        "excess_over_bound": delta - bound,
        "absolute_accuracy_small": float(z_s.mean()),
        "absolute_accuracy_large": float(z_l.mean()),
        "accuracy_gap_small_minus_large": float(z_s.mean() - z_l.mean()),
        "disagreement_rate": float(d.mean()),
        "disagreement_given_acceptance": float(d[a == 1].mean()) if a.any() else float("nan"),
        "accepted_disagreements_per_request": float((a * d).sum() / n),
        "audit_implication_D0_implies_equal_correctness": {
            "n_D0": int(d0.sum()),
            "violations": implication_violations,
            "holds": implication_violations == 0,
        },
    }
    if a_s_none is not None and a_l_none is not None:
        a_s_none = np.asarray(a_s_none, float)
        a_l_none = np.asarray(a_l_none, float)
        out["audit_missing_parses"] = {
            "small_unparsed": int(a_s_none.sum()),
            "large_unparsed": int(a_l_none.sum()),
            "share_rows_with_a_missing_parse": float(((a_s_none > 0) | (a_l_none > 0)).mean()),
            "note": "a missing parse makes D = 1 by definition, so the question is escalated",
        }
    return out


def training_free_report(
    score: np.ndarray,
    disagree: np.ndarray,
    fitted_score: np.ndarray | None = None,
    lo_case: list[str] | None = None,
    epsilon: float = 0.05,
    seed: int = 0,
    n_boot: int = 1000,
) -> dict:
    """Comparison of the training-free score with the fitted logistic verifier.

    The fitted verifier is reported for reference only: the new primary method routes with
    the training-free score. Missing scores (``-inf`` log-odds, "neither yes nor no" in the
    top tokens) are counted and always rejected.
    """
    score = np.asarray(score, float)
    d = np.asarray(disagree, float)
    labels = (d == 0).astype(int)
    resamples = bootstrap_indices(len(score), seed=seed, n_boot=n_boot)
    one_class = len(set(labels.tolist())) != 2
    row = auroc_ci(labels, score, resamples) if not one_class else [float("nan")] * 3
    out = {
        "n": len(score),
        "one_class_auroc": one_class,
        "auroc_training_free": row[0],
        "auroc_training_free_ci": row[1:],
        "n_missing_scores": int((~np.isfinite(score)).sum()),
        "missing_score_policy": "a missing score is rejected (the small answer is not returned)",
    }
    if lo_case is not None:
        counts: dict[str, int] = {}
        for c in lo_case:
            counts[c] = counts.get(c, 0) + 1
        out["log_odds_case_counts"] = counts
        out["top_k_limitation"] = (
            "the score reads only the top tokens of the teacher's first reply; when neither 'yes' nor 'no' "
            "is among them the score is missing and the question is escalated"
        )
    if fitted_score is not None:
        fitted = np.asarray(fitted_score, float)
        frow = auroc_ci(labels, fitted, resamples) if not one_class else [float("nan")] * 3
        out["auroc_fitted_verifier"] = frow[0]
        out["auroc_fitted_verifier_ci"] = frow[1:]
        out["auroc_difference_fitted_minus_training_free"] = (
            None if one_class else float(frow[0] - row[0])
        )
        out["fitted_verifier_used_for_routing"] = False
    return out


def shift_report(
    source_t_hat: float,
    source: dict,
    shifted: dict,
    epsilon: float = 0.05,
    cost_unit: str = "usd",
) -> dict:
    """Apply the source threshold unchanged to a shifted distribution.

    ``source`` and ``shifted`` are settings (see
    :func:`vte_cascade.deployment_feasibility.settings.study2_settings`). Reported: the
    coverage (accept rate), the realised risk (mean of ``A * D``), the teacher-relative
    accuracy, and the error of the cost prediction.
    """
    from ..core.ltt import accept

    t = float(source_t_hat)
    out = {"source_t_hat": t, "epsilon": epsilon, "cost_unit": cost_unit}
    for name, s in (("source", source), ("shifted", shifted)):
        accepted = accept(s["score"], t)
        d = np.asarray(s["D"], float)
        a = accepted.astype(float)
        z_l = np.asarray(s["Zl"], float)
        z_s = np.asarray(s["Zs"], float)
        cost = s["cost"]
        saving = float(
            (a * cost["large"]).mean() - cost["small"].mean() - cost["verify"].mean()
        )
        out[name] = {
            "n": s["n"],
            "dataset": s["dataset"],
            "split": s["split"],
            "coverage": float(a.mean()),
            "risk_accepted_disagreements": float((a * d).mean()),
            "risk_exceeds_epsilon": bool((a * d).mean() > epsilon),
            "teacher_relative_accuracy": float(z_s[a == 1].mean() - z_l[a == 1].mean()) if a.any() else float("nan"),
            "absolute_accuracy_small_accepted": float(z_s[a == 1].mean()) if a.any() else float("nan"),
            "absolute_accuracy_large": float(z_l.mean()),
            "saving_per_query": saving,
            "r_s": float(cost["small"].mean() / cost["large"].mean()),
            "r_v": float(cost["verify"].mean() / cost["large"].mean()),
        }
    out["coverage_change"] = out["shifted"]["coverage"] - out["source"]["coverage"]
    out["risk_change"] = out["shifted"]["risk_accepted_disagreements"] - out["source"]["risk_accepted_disagreements"]
    out["cost_prediction_error"] = out["shifted"]["saving_per_query"] - out["source"]["saving_per_query"]
    out["threshold_changed"] = False
    out["shifted_set_revisited_for_calibration"] = False
    return out


def error_correlation(accepted: np.ndarray, z_large: np.ndarray, z_small: np.ndarray) -> dict:
    """Error correlation of the two models on the accepted questions (advisor change 5).

    Knowledge tasks with strongly correlated errors are the case in which a small-model
    based signal cancels out, while the teacher's verification still works.
    """
    a = np.asarray(accepted, bool)
    z_l = np.asarray(z_large, float)[a]
    z_s = np.asarray(z_small, float)[a]
    if len(z_l) < 2:
        return {"n_accepted": int(len(z_l)), "phi": float("nan"), "note": "too few accepted questions"}
    both_wrong = float(((z_l == 0) & (z_s == 0)).mean())
    small_wrong_large_right = float(((z_l == 1) & (z_s == 0)).mean())
    small_right_large_wrong = float(((z_l == 0) & (z_s == 1)).mean())
    both_right = float(((z_l == 1) & (z_s == 1)).mean())
    table = np.array([[both_right, small_right_large_wrong], [small_wrong_large_right, both_wrong]])
    phi = float("nan")
    if table.shape == (2, 2):
        n = table.sum()
        num = table[0, 0] * table[1, 1] - table[0, 1] * table[1, 0]
        den = np.sqrt(table[0].sum() * table[1].sum() * table[:, 0].sum() * table[:, 1].sum())
        if den > 0:
            phi = float(num / den)
    return {
        "n_accepted": int(len(z_l)),
        "both_right": both_right,
        "small_wrong_large_right": small_wrong_large_right,
        "small_right_large_wrong": small_right_large_wrong,
        "both_wrong": both_wrong,
        "phi": phi,
        "note": "phi is the phi coefficient of the 2x2 table of correctness on the accepted questions",
    }


def signal_cancellation(
    teacher_score: np.ndarray,
    small_only_score: np.ndarray,
    disagree: np.ndarray,
    z_large: np.ndarray,
    z_small: np.ndarray,
) -> dict:
    """Two different events, two different AUROCs, and how much of the small model's own
    signal survives in the teacher's score.

    * the **agreement** AUROC of the teacher's score for the event ``D = 0`` (the two
      answers are the same): this is what the cascade routes on;
    * the AUROC of the small model's own score for the event **the teacher is right and
      the small model is wrong** (``Z_L = 1, Z_s = 0``): this is what a small-model based
      router would have to separate, and on a knowledge task with correlated errors the
      two events are not the same at all.

    The correlation between the two scores says how much of the small model's signal
    cancels out when the teacher's answer is used instead.
    """
    teacher = np.asarray(teacher_score, float)
    small = np.asarray(small_only_score, float)
    d = np.asarray(disagree, float)
    z_l = np.asarray(z_large, float)
    z_s = np.asarray(z_small, float)
    agree_labels = (d == 0).astype(int)
    one_class_agree = len(set(agree_labels.tolist())) != 2
    event = ((z_l == 1) & (z_s == 0)).astype(int)
    one_class_event = len(set(event.tolist())) != 2
    finite = np.isfinite(teacher) & np.isfinite(small)
    corr = float(np.corrcoef(teacher[finite], small[finite])[0, 1]) if finite.sum() > 2 else float("nan")
    return {
        "n": int(len(teacher)),
        "correlation_teacher_small_only": corr,
        "auroc_teacher_agreement": float("nan") if one_class_agree else auroc(agree_labels, teacher),
        "auroc_small_only_teacher_right_small_wrong": (
            float("nan") if one_class_event else auroc(event, small)
        ),
        "share_teacher_right_small_wrong": float(event.mean()),
        "n_small_only_missing": int((~np.isfinite(small)).sum()),
        "note": (
            "the two AUROCs are for different events: the cascade routes on the agreement, "
            "a small-model router would have to separate 'the teacher is right and the small model is wrong'"
        ),
    }
