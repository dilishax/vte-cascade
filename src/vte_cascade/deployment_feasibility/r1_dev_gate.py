"""Run the R1 economic gate offline from a verified paired DEV result."""

import numpy as np

from ..core.ltt import EPSILONS, PRIMARY_EPSILON
from ..core.stats import bootstrap_indices, percentile_ci
from ..tasks.answers import disagreement_label, parse_answer
from . import gate
from .r1_plan import CAL_SIZE, DEV_GATE_SIZE


HORIZONS = (100, 500, 1000, 10000)
BASELINE = "direct teacher"


def evaluate(rows):
    if len(rows) != DEV_GATE_SIZE:
        raise ValueError(f"the R1 gate requires {DEV_GATE_SIZE} verified rows")
    draft = [parse_answer("gsm8k", row["draft_answer"]) for row in rows]
    teacher = [parse_answer("gsm8k", row["teacher_answer"]) for row in rows]
    disagreement = np.array([disagreement_label("gsm8k", a, b) for a, b in zip(draft, teacher)])
    score = np.array([float("-inf") if row["judge_score"] is None else row["judge_score"] for row in rows])
    small, verify, large, cascade = (
        np.array([row[key] for row in rows]) for key in ("draft_s", "verify_s", "teacher_s", "cascade_s")
    )
    accepted = np.array([not row["escalated"] for row in rows])
    resamples = np.asarray(bootstrap_indices(DEV_GATE_SIZE))
    cost_per_question = float(np.mean(small + verify + large))
    dev_gate_setup = DEV_GATE_SIZE * cost_per_question
    cal_setup = CAL_SIZE * cost_per_question
    analyses = {}
    for epsilon in EPSILONS:
        stats = gate.sample_statistics(score, disagreement, small, verify, large, epsilon)
        # Pair each sampled decision with the same sampled question's costs.
        accepted_at_gate_threshold = (score >= stats["t_hat"] if stats["t_hat"] is not None
                                      else np.zeros(DEV_GATE_SIZE, dtype=bool))
        paired = accepted_at_gate_threshold * large - small - verify
        stats["saving_per_query_ci"] = percentile_ci(paired[resamples].mean(axis=1))
        split = gate.split_estimates(score, disagreement, small, verify, large, epsilon)
        projection = gate.project_acceptance(score, disagreement, CAL_SIZE, epsilon, small, verify,
                                             large, whole_score_groups=True)
        interval = gate.projected_saving_interval(score, disagreement, CAL_SIZE, epsilon, small,
                                                  verify, large, whole_score_groups=True)
        py_decisions = [gate.decide(stats, projection, interval, dev_gate_setup + cal_setup,
                                    horizon, "s", margin_pp=2.0, eligible_baseline=BASELINE)
                        for horizon in HORIZONS]
        analyses[f"{epsilon:.2f}"] = {"stats": stats, "split": split, "projection": projection,
                                      "projected_saving_interval": interval, "decisions": py_decisions}
    return {
        "primary_decision": analyses[f"{PRIMARY_EPSILON:.2f}"]["decisions"][-1],
        "by_risk": analyses,
        "estimated_setup_s": {"pilot": dev_gate_setup, "cal": cal_setup},
        "r_s_ci": percentile_ci(small[resamples].mean(axis=1) / large[resamples].mean(axis=1)),
        "r_v_ci": percentile_ci(verify[resamples].mean(axis=1) / large[resamples].mean(axis=1)),
        "observed_threshold_0": {
            "accepted": int(accepted.sum()), "escalated": int((~accepted).sum()),
            "accepted_disagreements": int(disagreement[accepted].sum()),
            "draft_teacher_disagreements": int(disagreement.sum()),
            "draft_unparsed": sum(answer is None for answer in draft),
            "teacher_unparsed": sum(answer is None for answer in teacher),
            "escalation_text_mismatches": sum(row["escalated"] and row["cascade_answer"] != row["teacher_answer"]
                                              for row in rows),
            "paired_saving_s_per_question": float((large - cascade).mean()),
            "paired_saving_ci_s_per_question": percentile_ci((large - cascade)[resamples].mean(axis=1)),
            "total_cascade_s": float(cascade.sum()), "total_direct_teacher_s": float(large.sum()),
        },
    }
