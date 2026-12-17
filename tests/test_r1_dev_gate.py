import numpy as np
import pytest

from vte_cascade.deployment_feasibility import gate
from vte_cascade.deployment_feasibility.r1_dev_gate import evaluate


def test_projection_checks_entire_tied_score_group():
    score = np.array([2.0, 1.0, 1.0])
    disagreement = np.array([0, 0, 1])
    projection = gate.project_acceptance(score, disagreement, 100, 0.05, whole_score_groups=True)
    assert projection["t_hat"] == 2.0
    assert projection["accept_rate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(("fault", "expected"), [
    (None, gate.DECISION_PROCEED),
    ("expensive draft", gate.DECISION_NO_CASE),
    ("missing judge", gate.DECISION_INSUFFICIENT),
    ("one class", gate.DECISION_INSUFFICIENT),
])
def test_dev_gate_uses_paired_seconds_and_100_planned_cal_rows(fault, expected):
    rows = []
    for index in range(50):
        agree = index < 40 or fault == "one class"
        missing = fault == "missing judge" and index == 0
        score = None if missing else (1.0 if agree else -1.0)
        escalated = missing or not agree
        draft_s = 8.0 if fault == "expensive draft" else 0.5
        rows.append({"draft_answer": "The answer is 42." if agree else "The answer is 50.",
                     "teacher_answer": "The answer is 42.", "cascade_answer": "The answer is 42.",
                     "judge_score": score, "escalated": escalated, "teacher_s": 8.0,
                     "draft_s": draft_s, "verify_s": 0.1,
                     "cascade_s": draft_s + 0.1 + (8.0 if escalated else 0.0)})
    result = evaluate(rows)
    assert result["primary_decision"]["decision"] == expected
    assert result["primary_decision"]["traffic_horizon"] == 10000
    primary = result["by_risk"]["0.05"]
    assert primary["projection"]["n_cal"] == 100
    assert result["estimated_setup_s"]["cal"] == pytest.approx(2 * result["estimated_setup_s"]["pilot"])
    if fault is None:
        assert primary["projection"]["accept_rate"] == 0.8
        assert primary["projection"]["saving_per_query"] == pytest.approx(5.8)
        assert primary["decisions"][0]["decision"] == gate.DECISION_NO_CASE
        assert result["observed_threshold_0"]["accepted_disagreements"] == 0
