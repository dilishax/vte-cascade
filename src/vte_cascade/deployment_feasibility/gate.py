"""The pre-deployment feasibility gate of advisor change 3.

A systems engineer runs a small **unlabeled** pilot (default ``n0 = 50`` questions) with the
two models, gets the verifier scores and the costs, and this gate answers before any full
calibration: *proceed to full calibration*, *no economic case - use the eligible baseline*,
or *insufficient evidence*.

"Unlabeled" means no gold labels are needed: the loss label ``D`` (the small answer differs
from the teacher's answer) is computed from the two models' outputs alone.

The AUROC of the verifier score is *not* the acceptance rate and *not* a certificate. The
acceptance rate is projected with the same Learn-then-Test rule used for the deployment, on
the pilot's own questions; the guarantee itself still needs the full calibration set and a
separate risk certificate.

To keep the intervals honest when a threshold is chosen on the same pilot, the pilot is also
split: the threshold is calibrated on one half and the acceptance rate and the savings are
estimated on the other half (independent estimation).
"""

from __future__ import annotations

import functools

import numpy as np

from ..core.ltt import PRIMARY_EPSILON, accept, clopper_pearson_upper, ltt_threshold
from ..core.stats import auroc_ci, bootstrap_indices, percentile_ci

DECISION_PROCEED = "proceed to full calibration"
DECISION_NO_CASE = "no economic case: use the eligible baseline"
DECISION_INSUFFICIENT = "insufficient evidence"


def clopper_pearson_interval(k: int, n: int, confidence: float = 0.95) -> list[float]:
    """Two-sided Clopper-Pearson interval of a rate with ``k`` events in ``n`` trials.

    Uses the beta quantiles; the one-sided upper bound of the loss is available separately
    through :func:`vte_cascade.core.ltt.clopper_pearson_upper`.
    """
    from scipy.stats import beta

    if n == 0:
        return [float("nan"), float("nan")]
    alpha = 1 - confidence
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


@functools.lru_cache(maxsize=64)
def min_cal_questions(epsilon: float, delta: float = 0.10) -> int:
    """Smallest calibration size whose Clopper-Pearson bound certifies *zero* accepted
    disagreements at risk ``epsilon``.

    This is the hard floor on the pilot size: a calibration set smaller than this cannot
    certify *any* threshold, so the pilot must be larger or the risk level looser.
    """
    for n in range(1, 10000):
        if float(clopper_pearson_upper(0, n)) <= epsilon:
            return n
    return -1


def sample_statistics(
    score: np.ndarray,
    disagree: np.ndarray,
    cost_small: np.ndarray,
    cost_verify: np.ndarray,
    cost_large: np.ndarray,
    epsilon: float = PRIMARY_EPSILON,
    seed: int = 0,
    n_boot: int = 1000,
) -> dict:
    """Everything the gate needs from one pilot, with uncertainty.

    Returns the agreement rate, the AUROC of the verifier score for ``D = 0`` (NaN when the
    pilot has only one class), the Learn-then-Test threshold and the acceptance rate it
    implies, the agreement upper bound, and the paired per-question saving against "always
    large" (teacher restarting fully on reject).
    """
    score = np.asarray(score, float)
    d = np.asarray(disagree, float)
    n = len(score)
    resamples = bootstrap_indices(n, seed=seed, n_boot=n_boot)
    labels = (d == 0).astype(int)
    finite = np.isfinite(score)
    if finite.all():
        auroc_row = auroc_ci(labels, score, resamples) if len(set(labels.tolist())) == 2 else [float("nan")] * 3
    else:
        # a question without a score is escalated, not accepted: it carries no AUROC information
        auroc_row = [float("nan")] * 3
    t_hat = ltt_threshold(score, d, epsilon)
    accepted = accept(score, t_hat)
    k_agree = int((d == 0).sum())
    k_acc_dis = int((accepted & (d == 1)).sum())

    def saving(mask: np.ndarray) -> float:
        mask = mask & finite
        return float(
            (mask * np.asarray(cost_large, float)).mean()
            - np.asarray(cost_small, float).mean()
            - np.asarray(cost_verify, float).mean()
        )

    save_point = saving(accepted)
    save_boot = [saving(accepted[i]) for i in resamples]
    return {
        "n": n,
        "epsilon": epsilon,
        "t_hat": t_hat,
        "accept_rate": float(accepted.mean()),
        "accept_rate_ci": percentile_ci([float(accepted[i].mean()) for i in resamples]),
        "agreement_rate": float(1 - d.mean()),
        "agreement_rate_ci": clopper_pearson_interval(k_agree, n),
        "agreement_upper_bound": float(clopper_pearson_upper(k_acc_dis, n)),
        "auroc": auroc_row[0],
        "auroc_ci": auroc_row[1:],
        "one_class_auroc": bool(np.isnan(auroc_row[0])),
        "accepted_disagreements": k_acc_dis,
        "saving_per_query": save_point,
        "saving_per_query_ci": percentile_ci(save_boot),
        "n_missing_scores": int((~np.isfinite(score)).sum()),
        "r_s": float(np.asarray(cost_small, float).mean() / np.asarray(cost_large, float).mean()),
        "r_v": float(np.asarray(cost_verify, float).mean() / np.asarray(cost_large, float).mean()),
    }


def split_estimates(
    score: np.ndarray,
    disagree: np.ndarray,
    cost_small: np.ndarray,
    cost_verify: np.ndarray,
    cost_large: np.ndarray,
    epsilon: float = PRIMARY_EPSILON,
    seed: int = 0,
) -> dict:
    """Independent estimation on a two-fold split of the pilot.

    The threshold is calibrated on one half and the acceptance rate and the saving are
    measured on the other half (and the other way round). This removes the selection bias
    of choosing a threshold and then reporting its performance on the same questions.
    """
    score = np.asarray(score, float)
    d = np.asarray(disagree, float)
    n = len(score)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    halves = [perm[: n // 2], perm[n // 2 :]]
    rows = []
    for i in (0, 1):
        cal, ev = halves[i], halves[1 - i]
        t = ltt_threshold(score[cal], d[cal], epsilon)
        accepted = accept(score[ev], t)
        evaluable = t is not None
        save = (
            float(
                (accepted * np.asarray(cost_large, float)[ev]).mean()
                - np.asarray(cost_small, float)[ev].mean()
                - np.asarray(cost_verify, float)[ev].mean()
            )
            if evaluable
            else None
        )
        rows.append(
            {
                "fold": i,
                "n_cal": len(cal),
                "n_eval": len(ev),
                "t_hat": t,
                "calibration_feasible": evaluable,
                "accept_rate": float(accepted.mean()) if evaluable else None,
                "saving_per_query": save,
                "risk": float((accepted & (d[ev] == 1)).mean()) if evaluable else None,
            }
        )
    usable = [r for r in rows if r["calibration_feasible"]]
    saves = [r["saving_per_query"] for r in usable]
    return {
        "folds": rows,
        "independent_estimate_available": bool(usable),
        "min_cal_questions_needed": min_cal_questions(epsilon),
        "pilot_too_small_for_split": bool(not usable),
        "accept_rate_mean": float(np.mean([r["accept_rate"] for r in usable])) if usable else None,
        "saving_per_query_mean": float(np.mean(saves)) if saves else None,
        "saving_per_query_min": float(np.min(saves)) if saves else None,
    }


def decide(
    stats: dict,
    projection: dict,
    interval: dict,
    setup_cost: float,
    traffic_horizon: int,
    cost_unit: str,
    margin_pp: float = 0.0,
    eligible_baseline: str = "always large",
) -> dict:
    """The five-line feasibility decision rule.

    Order of the lines (fixed before the pilot is read):

    1. missing scores or a one-class AUROC -> ``insufficient evidence``;
    2. the pilot cannot project any usable threshold -> ``insufficient evidence``
       (unless even the optimistic saving is negative, which is a *no economic case*);
    3. the lower bound of the projected per-question saving is not positive ->
       ``no economic case: use the eligible baseline``;
    4. the conservative break-even volume is above the traffic horizon -> ``no economic case``;
    5. otherwise -> ``proceed to full calibration``, with the predicted saving and the
       conservative break-even volume.
    """
    base = {
        "traffic_horizon": traffic_horizon,
        "cost_unit": cost_unit,
        "margin_pp": margin_pp,
        "setup_cost": setup_cost,
        "optimistic_saving": stats["saving_per_query"],
        "projected_saving": projection.get("saving_per_query"),
        "projected_accept_rate": projection.get("accept_rate"),
        "projected_saving_ci": interval.get("ci"),
    }
    if stats["n_missing_scores"] > 0:
        return {
            **base,
            "decision": DECISION_INSUFFICIENT,
            "reason": f"{stats['n_missing_scores']} pilot questions have no verifier score",
            "predicted_saving": None,
            "break_even_volume_conservative": None,
        }
    if stats["one_class_auroc"]:
        return {
            **base,
            "decision": DECISION_INSUFFICIENT,
            "reason": "the pilot has only one class of disagreement: no AUROC can be estimated",
            "predicted_saving": None,
            "break_even_volume_conservative": None,
        }
    if not projection.get("feasible"):
        if stats["saving_per_query"] <= 0:
            return {
                **base,
                "decision": DECISION_NO_CASE,
                "reason": (
                    f"even the optimistic estimate of the per-question saving ({stats['saving_per_query']:.3e} "
                    f"{cost_unit}) is not positive: use the eligible baseline ({eligible_baseline})"
                ),
                "predicted_saving": 0.0,
                "break_even_volume_conservative": None,
            }
        return {
            **base,
            "decision": DECISION_INSUFFICIENT,
            "reason": (
                "the pilot cannot project a threshold that fits the accepted-disagreement budget of the "
                f"planned calibration set ({projection['n_cal']} questions at risk {projection['epsilon']}); "
                "use a larger pilot or a looser risk level"
            ),
            "predicted_saving": stats["saving_per_query"],
            "break_even_volume_conservative": None,
        }
    lo_save = interval["ci"][0] if interval.get("ci") else float("nan")
    saving = projection.get("saving_per_query")
    n_star_cons = setup_cost / lo_save if lo_save and lo_save > 0 else None
    if not (lo_save == lo_save) or lo_save <= 0:
        return {
            **base,
            "decision": DECISION_NO_CASE,
            "reason": (
                f"the lower bound of the projected per-question saving ({lo_save:.3e} {cost_unit}) is not "
                f"positive: use the eligible baseline ({eligible_baseline})"
            ),
            "predicted_saving": 0.0,
            "break_even_volume_conservative": None,
        }
    if n_star_cons is not None and n_star_cons > traffic_horizon:
        return {
            **base,
            "decision": DECISION_NO_CASE,
            "reason": (
                f"the conservative break-even volume ({n_star_cons:.0f} queries) is above the traffic horizon "
                f"({traffic_horizon}): use the eligible baseline ({eligible_baseline})"
            ),
            "predicted_saving": saving,
            "break_even_volume_conservative": float(n_star_cons),
        }
    return {
        **base,
        "decision": DECISION_PROCEED,
        "reason": (
            f"the lower bound of the projected per-question saving ({lo_save:.3e} {cost_unit}) is positive and "
            f"the conservative break-even volume ({n_star_cons:.0f} queries) is within the traffic horizon"
        ),
        "predicted_saving": saving,
        "break_even_volume_conservative": float(n_star_cons) if n_star_cons is not None else 0.0,
    }


@functools.lru_cache(maxsize=256)
def accepted_disagreement_budget(n_cal: int, epsilon: float) -> int:
    """Largest number of accepted disagreements the deployment set may carry at risk ``epsilon``.

    This is the budget of the Clopper-Pearson bound with ``n_cal`` questions: the
    deployment may accept ``k`` questions whose answers disagree with the teacher as long as
    the upper bound of the rate stays at or below ``epsilon``.
    """
    k = 0
    while True:
        if float(clopper_pearson_upper(k + 1, n_cal)) > epsilon:
            return k
        k += 1


def project_acceptance(
    score: np.ndarray,
    disagree: np.ndarray,
    n_cal: int,
    epsilon: float,
    cost_small: np.ndarray | None = None,
    cost_verify: np.ndarray | None = None,
    cost_large: np.ndarray | None = None,
    *,
    whole_score_groups: bool = False,
) -> dict:
    """Project the acceptance rate and the saving of the deployment from the pilot.

    The deployment calibrates its threshold on ``n_cal`` questions; the pilot has only
    ``n0``. The label-free rule is very sensitive to the size of the calibration set: the
    Clopper-Pearson budget of accepted disagreements grows with ``n_cal``, so the threshold
    chosen on ``n0`` questions is much stricter than the one chosen on ``n_cal`` questions,
    and the pilot's own acceptance rate is a *pessimistic* estimate of the deployment's.

    The projection therefore does not use the pilot's threshold. Candidates are the pilot's
    score values in decreasing order; candidate ``j`` accepts the ``j+1`` best-scoring
    questions. For every candidate the share of accepted questions that disagree is
    estimated, multiplied by ``n_cal`` to get the deployment's expected number of accepted
    disagreements, and the loosest candidate whose expected count fits the deployment's
    budget is kept.

    This is an extrapolation, not a certificate: the deployment still needs its own
    calibration and its risk certificate on CAL.
    """
    score = np.asarray(score, float)
    d = np.asarray(disagree, float)
    n = len(score)
    budget = accepted_disagreement_budget(n_cal, epsilon)
    order = np.argsort(-score, kind="stable")
    s_sorted = score[order]
    d_sorted = (d[order] == 1).astype(float)
    n_acc = np.arange(1, n + 1)
    k_acc = np.cumsum(d_sorted)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_hat = k_acc / n_acc
    expected_k = n_cal * p_hat
    feasible = expected_k <= budget
    if whole_score_groups:
        # A score threshold cannot accept only part of a tie or a missing score.
        group_end = np.r_[s_sorted[1:] != s_sorted[:-1], True]
        feasible &= group_end & np.isfinite(s_sorted)
    out = {
        "n_pilot": n,
        "n_cal": n_cal,
        "epsilon": epsilon,
        "budget_accepted_disagreements": budget,
        "min_cal_questions_needed": min_cal_questions(epsilon),
    }
    if not feasible.any():
        out.update({"feasible": False, "t_hat": None, "accept_rate": 0.0, "saving_per_query": None})
        return out
    j = int(np.max(np.nonzero(feasible)[0]))
    t_hat = float(s_sorted[j])
    accepted = score >= t_hat
    out.update(
        {
            "feasible": True,
            "t_hat": t_hat,
            "accept_rate": float(accepted.mean()),
            "p_accepted_disagreement": float(p_hat[j]),
            "expected_accepted_disagreements": float(expected_k[j]),
        }
    )
    if cost_large is not None:
        out["saving_per_query"] = float(
            (accepted.astype(float) * np.asarray(cost_large, float)).mean()
            - np.asarray(cost_small, float).mean()
            - np.asarray(cost_verify, float).mean()
        )
    return out


def projected_saving_interval(
    score: np.ndarray,
    disagree: np.ndarray,
    n_cal: int,
    epsilon: float,
    cost_small: np.ndarray,
    cost_verify: np.ndarray,
    cost_large: np.ndarray,
    seed: int = 0,
    n_boot: int = 1000,
    *,
    whole_score_groups: bool = False,
) -> dict:
    """Bootstrap of the whole projection (the threshold is re-chosen in every resample).

    Resampling the pilot questions and repeating the projection keeps the selection of the
    threshold inside the interval, which is what removes the bias of reporting the
    performance of a threshold chosen on the same questions.
    """
    score = np.asarray(score, float)
    d = np.asarray(disagree, float)
    resamples = bootstrap_indices(len(score), seed=seed, n_boot=n_boot)
    values = []
    for i in resamples:
        p = project_acceptance(
            score[i],
            d[i],
            n_cal,
            epsilon,
            cost_small[i],
            cost_verify[i],
            cost_large[i],
            whole_score_groups=whole_score_groups,
        )
        if p["saving_per_query"] is not None:
            values.append(p["saving_per_query"])
    if not values:
        return {"saving_per_query": None, "ci": [float("nan"), float("nan")], "n_bootstrap_used": 0}
    return {
        "saving_per_query": float(np.mean(values)),
        "ci": percentile_ci(values),
        "n_bootstrap_used": len(values),
    }
