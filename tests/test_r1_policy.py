"""Tests for the standalone, fixed-candidate R1 draft calibration."""

import math

import pytest

from vte_cascade.deployment_feasibility.r1_policy import calibrate, route


def rows(losses):
    return [
        {"id": str(i), "log_odds": 1.0, "case": "yes+no", "D": int(i < losses)}
        for i in range(100)
    ]


def test_fixed_candidate_passes_one_and_fails_two_per_request_losses():
    passing = calibrate(rows(1))
    failing = calibrate(rows(2))
    assert passing.losses == 1
    assert passing.upper_bound == pytest.approx(0.03833949749538697, abs=1e-12)
    assert passing.enabled is True
    assert failing.losses == 2
    assert failing.upper_bound > 0.05
    assert failing.enabled is False
    assert route(passing, 0.0, "yes+no") is True
    assert route(passing, -0.001, "yes+no") is False
    assert route(failing, 2.0, "yes") is False


def test_neither_is_rejected_and_loss_denominator_is_all_requests():
    data = rows(1)
    data[1].update(log_odds=-math.inf, case="neither", D=1)
    data[2].update(log_odds=-1.0, D=1)
    policy = calibrate(data)
    assert policy.losses == 1
    assert policy.enabled
    assert route(policy, -math.inf, "neither") is False


def test_calibration_does_not_use_gold():
    data = rows(1)
    baseline = calibrate(data)
    for row in data:
        row["gold"] = object()
    assert calibrate(data) == baseline


@pytest.mark.parametrize("bad", [[], rows(0)[:-1], rows(0) + rows(0)[:1]])
def test_rejects_wrong_calibration_count(bad):
    with pytest.raises(ValueError):
        calibrate(bad)


@pytest.mark.parametrize("change", [
    {"id": "0"}, {"id": ""}, {"D": 2}, {"D": True}, {"case": "unknown"},
    {"log_odds": None}, {"log_odds": math.nan}, {"log_odds": math.inf},
    {"log_odds": -math.inf}, {"case": "neither", "log_odds": 0.0},
])
def test_rejects_malformed_rows(change):
    data = rows(0)
    data[1].update(change)
    with pytest.raises((TypeError, ValueError)):
        calibrate(data)


def test_rejects_missing_required_fields():
    for field in ("id", "log_odds", "case", "D"):
        data = rows(0)
        del data[0][field]
        with pytest.raises((TypeError, ValueError)):
            calibrate(data)


def test_route_rejects_bad_scores_even_when_policy_disabled():
    policy = calibrate(rows(2))
    for score, case in [(None, "yes"), (math.nan, "yes"), (1.0, "neither")]:
        with pytest.raises((TypeError, ValueError)):
            route(policy, score, case)
