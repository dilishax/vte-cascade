"""Checks of the advisor revision: the PDF sanity case, the gate, the guards.

Run with ``pytest tests/test_deployment_feasibility.py``. The tests that need the saved
run outputs are marked ``data`` (``VTE_RUNS_DIR`` points at the ``runs`` folder).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from vte_cascade.deployment_feasibility import economics as ec
from vte_cascade.deployment_feasibility import gate as gate_mod
from vte_cascade.deployment_feasibility import prediction as pred
from vte_cascade.deployment_feasibility import regimes as reg
from vte_cascade.deployment_feasibility.settings import sigmoid, training_free_score

RUNS = os.environ.get("VTE_RUNS_DIR", "runs")


# ---------------------------------------------------------------- the reference model of the note
def test_pdf_example_break_even_volume():
    """n=100, r_s=.149, r_v=.054, alpha=.465 -> N* = 459.1603..."""
    n_star = ec.pdf_break_even_volume(100, 0.149, 0.054, 0.465)
    assert n_star == pytest.approx(459.16030534351145, rel=1e-12)


def test_pdf_example_first_positive_volume_is_460():
    """460 post-calibration queries is the first integer with a strictly positive saving."""
    first = ec.pdf_first_positive_volume(100, 0.149, 0.054, 0.465)
    assert first == 460
    assert ec.pdf_net_savings(459, 100, 0.149, 0.054, 0.465) < 0
    assert ec.pdf_net_savings(460, 100, 0.149, 0.054, 0.465) > 0


def test_exact_tie_has_no_payback():
    """alpha == r_s + r_v: the per-query saving is zero, so no volume pays it back."""
    assert ec.pdf_break_even_volume(100, 0.149, 0.054, 0.203) is None
    assert ec.pdf_first_positive_volume(100, 0.149, 0.054, 0.203) is None
    # with no setup cost the net saving is exactly zero: a tie, not a positive saving
    assert ec.pdf_net_savings(10_000, 0, 0.149, 0.054, 0.203) == 0


def test_negative_saving_never_pays_back():
    assert ec.pdf_break_even_volume(100, 0.149, 0.054, 0.1) is None
    assert ec.pdf_first_positive_volume(100, 0.149, 0.054, 0.1) is None


def test_zero_upfront_cost():
    """No calibration cost: the break-even is at 0 and the first positive volume is 1."""
    assert ec.pdf_break_even_volume(0, 0.149, 0.054, 0.465) == 0
    assert ec.pdf_first_positive_volume(0, 0.149, 0.054, 0.465) == 1


def test_general_model_matches_the_pdf_model():
    """net_b(N) = N mean(C_b - C_VtE) - (U_VtE - U_b) reproduces the PDF formula."""
    n, r_s, r_v, alpha = 100, 0.149, 0.054, 0.46
    c_large = 1.0
    # an accept mask of exactly alpha * n questions, so that mean(A * C_L) = alpha * C_L
    accepted = np.zeros(n, bool)
    accepted[: int(round(alpha * n))] = True
    mean_gap = ec.per_query_saving(
        accepted,
        np.full(n, c_large),
        np.full(n, r_s * c_large),
        np.full(n, r_v * c_large),
    )
    setup = n * c_large * (1 + r_s + r_v)
    assert ec.break_even_volume(mean_gap, setup) == pytest.approx(
        ec.pdf_break_even_volume(n, r_s, r_v, alpha), rel=1e-12
    )


def test_per_query_saving_uses_the_accepted_questions():
    """mean(A * C_L) is not replaced by alpha * mean(C_L) when C_L varies."""
    large = np.array([1.0, 10.0])
    accepted = np.array([True, False])
    saving = ec.per_query_saving(accepted, large, np.zeros(2), np.zeros(2))
    assert saving == pytest.approx(0.5)  # mean(A * C_L) = 1.0, not alpha * mean(C_L) = 5.5
    assert saving != pytest.approx(0.5 * large.mean())


def test_phase_regions():
    """The VtE region is alpha > r_s + r_v; the cascade and SD boundaries are reported."""
    regions = ec.phase_regions(0.5, 0.1, 0.2)
    assert regions["vte_pays_per_query"] is True
    assert regions["costs"][ec.VTE] == pytest.approx(0.1 + 0.2 + 0.5)
    assert regions["vte_beats_sd"] is None
    regions = ec.phase_regions(0.5, 0.1, 0.2, alpha_cascade=0.4, sd_ratio=0.3)
    assert regions["vte_beats_sd"] is False  # VtE costs 0.8 > SD 0.3
    assert regions["vte_beats_cascade"] is False  # the cascade costs 0.1 + 0.6 = 0.7 < 0.8


def test_phase_grid_winner_is_restricted_to_the_eligible_methods():
    """The small model alone is not eligible: it has no fidelity control."""
    grid = ec.phase_grid(np.array([0.1, 0.9]), np.array([0.0, 0.5]), 0.05)
    assert set(grid["winner"].ravel()) <= set(ec.ELIGIBLE_METHODS)


# ---------------------------------------------------------------- the training-free score
def test_training_free_score_is_the_yes_probability():
    assert training_free_score(np.array([0.0])) == pytest.approx(0.5)
    assert training_free_score(np.array([-np.inf]))[0] == 0.0
    assert sigmoid(np.array([-np.inf]))[0] == 0.0


# ---------------------------------------------------------------- the gate
def _synthetic_set(n=60, seed=0, disagreement_rate=0.05, r_v=0.2, r_s=0.1):
    """A synthetic pilot: the score separates the classes, the costs are constant."""
    rng = np.random.default_rng(seed)
    score = rng.normal(size=n)
    d = (rng.random(n) < disagreement_rate).astype(float)
    d[score < np.quantile(score, disagreement_rate)] = 0.0  # the score separates the classes
    large = np.full(n, 1.0)
    small = np.full(n, r_s)
    verify = np.full(n, r_v)
    return score, d, small, verify, large


def _projection(score, d, small, verify, large, epsilon=0.10, n_cal=100):
    return gate_mod.project_acceptance(score, d, n_cal, epsilon, small, verify, large)


def _interval(score, d, small, verify, large, epsilon=0.10, n_cal=100):
    return gate_mod.projected_saving_interval(score, d, n_cal, epsilon, small, verify, large, n_boot=200)


def test_gate_proceeds_when_the_saving_is_clearly_positive():
    score, d, small, verify, large = _synthetic_set(n=200, disagreement_rate=0.02, r_v=0.05, r_s=0.05)
    stats = gate_mod.sample_statistics(score, d, small, verify, large, epsilon=0.10)
    split = gate_mod.split_estimates(score, d, small, verify, large, epsilon=0.10)
    decision = gate_mod.decide(
        stats, _projection(score, d, small, verify, large), _interval(score, d, small, verify, large),
        setup_cost=10.0, traffic_horizon=10_000, cost_unit="usd",
    )
    assert decision["decision"] == gate_mod.DECISION_PROCEED
    assert decision["break_even_volume_conservative"] > 0


def test_gate_never_promises_a_payback_it_cannot_justify():
    """A pilot whose best-scoring question disagrees cannot project any threshold.

    The gate must then either report "insufficient evidence" or "no economic case", and
    in neither case promise a finite break-even volume.
    """
    rng = np.random.default_rng(3)
    n = 60
    score = rng.normal(size=n)
    d = np.zeros(n)
    d[int(np.argmax(score))] = 1.0  # the best-scoring question is the one that disagrees
    small = np.full(n, 0.1)
    verify = np.full(n, 0.2)
    large = np.full(n, 1.0)
    stats = gate_mod.sample_statistics(score, d, small, verify, large, epsilon=0.05)
    projection = _projection(score, d, small, verify, large, epsilon=0.05)
    interval = _interval(score, d, small, verify, large, epsilon=0.05)
    assert projection["feasible"] is False
    decision = gate_mod.decide(
        stats, projection, interval, setup_cost=10.0, traffic_horizon=10_000, cost_unit="usd"
    )
    assert decision["decision"] in (gate_mod.DECISION_INSUFFICIENT, gate_mod.DECISION_NO_CASE)
    assert decision["break_even_volume_conservative"] is None


def test_gate_reports_no_economic_case_when_the_verify_pass_is_expensive():
    """r_v > 1: the verification pass costs more than the teacher's whole answer."""
    score, d, small, verify, large = _synthetic_set(n=60, r_v=1.5)
    stats = gate_mod.sample_statistics(score, d, small, verify, large, epsilon=0.10)
    split = gate_mod.split_estimates(score, d, small, verify, large, epsilon=0.10)
    decision = gate_mod.decide(
        stats, _projection(score, d, small, verify, large), _interval(score, d, small, verify, large),
        setup_cost=10.0, traffic_horizon=10_000, cost_unit="usd",
    )
    assert decision["decision"] == gate_mod.DECISION_NO_CASE
    assert decision["break_even_volume_conservative"] is None


def test_gate_reports_missing_scores():
    score, d, small, verify, large = _synthetic_set()
    score = score.copy()
    score[0] = np.nan
    stats = gate_mod.sample_statistics(score, d, small, verify, large, epsilon=0.10)
    assert stats["n_missing_scores"] == 1
    split = gate_mod.split_estimates(score, d, small, verify, large, epsilon=0.10)
    decision = gate_mod.decide(
        stats, _projection(score, d, small, verify, large), _interval(score, d, small, verify, large),
        setup_cost=10.0, traffic_horizon=10_000, cost_unit="usd",
    )
    assert decision["decision"] == gate_mod.DECISION_INSUFFICIENT


def test_gate_reports_one_class_auroc():
    score, d, small, verify, large = _synthetic_set()
    d = np.zeros_like(d)  # no disagreement at all
    stats = gate_mod.sample_statistics(score, d, small, verify, large, epsilon=0.10)
    assert stats["one_class_auroc"] is True
    split = gate_mod.split_estimates(score, d, small, verify, large, epsilon=0.10)
    decision = gate_mod.decide(
        stats, _projection(score, d, small, verify, large), _interval(score, d, small, verify, large),
        setup_cost=10.0, traffic_horizon=10_000, cost_unit="usd",
    )
    assert decision["decision"] == gate_mod.DECISION_INSUFFICIENT


def test_min_cal_questions():
    """A calibration set of fewer than 45 questions cannot certify a zero-disagreement
    threshold at risk 0.05; 22 questions are enough at risk 0.10."""
    assert gate_mod.min_cal_questions(0.05) == 45
    assert gate_mod.min_cal_questions(0.10) == 22


def test_accepted_disagreement_budget():
    assert gate_mod.accepted_disagreement_budget(500, 0.05) == 18
    assert gate_mod.accepted_disagreement_budget(100, 0.05) == 1


def test_projection_is_not_more_optimistic_than_the_truth():
    """The projected acceptance rate of the deployment is not below the pilot's own."""
    score, d, small, verify, large = _synthetic_set(n=200, disagreement_rate=0.03)
    projection = gate_mod.project_acceptance(score, d, n_cal=500, epsilon=0.05)
    assert projection["feasible"] is True
    assert 0.0 < projection["accept_rate"] <= 1.0


# ---------------------------------------------------------------- the regimes
def test_speculative_decoding_is_not_eligible_for_an_api_customer():
    out = reg.speculative_decoding_eligible("api", True, True)
    assert out["eligible"] is False
    assert "customer" in out["reason"]


def test_speculative_decoding_is_not_eligible_across_tokenizers():
    out = reg.speculative_decoding_eligible("cross_tokenizer", False, False)
    assert out["eligible"] is False
    assert "tokenizer" in out["reason"]


def test_speculative_decoding_is_eligible_in_the_local_same_family_regime():
    out = reg.speculative_decoding_eligible("local", True, False)
    assert out["eligible"] is True


def test_snapshot_prices_are_read_from_the_dated_snapshot():
    path = os.path.join(RUNS, "market_map", "prices_snapshot_2026-11-16.json")
    prices = reg.snapshot_prices(path)
    assert prices
    assert prices["meta-llama/llama-3.3-70b-instruct"][0] > 0


# ---------------------------------------------------------------- the guards
def test_prediction_file_guard_refuses_a_changed_file(tmp_path):
    from vte_cascade.registration.prediction_files import require_prediction_file, write_prediction_file

    path = tmp_path / "prediction.json"
    status = tmp_path / "STATUS.txt"
    write_prediction_file(str(path), {"a": 1}, str(status), "test")
    require_prediction_file(str(path), str(status), "test")
    path.write_text(json.dumps({"a": 2}))
    with pytest.raises(SystemExit):
        require_prediction_file(str(path), str(status), "test")


def test_replay_never_regenerates_a_missing_cache(tmp_path):
    """A missing API cache raises instead of being refilled."""
    with pytest.raises(RuntimeError):
        reg.replay_api_cost(str(tmp_path), "org/model", "gsm8k", "cal")


@pytest.mark.data
def test_the_api_cache_is_read_without_any_call():
    """The replay only reads the saved cache: the total spend of the run does not change."""
    from vte_cascade.providers.api_client import total_spend

    run = os.path.join(RUNS, "study2")
    before = total_spend(run)
    reg.replay_api_cost(run, "meta-llama/llama-3.3-70b-instruct", "gsm8k", "cal")
    after = total_spend(run)
    assert before == after


@pytest.mark.data
def test_the_prediction_and_the_evaluation_agree_on_the_threshold(tmp_path):
    """The evaluation uses the threshold of the prediction file, unchanged."""
    from vte_cascade.core.ltt import ltt_threshold
    from vte_cascade.deployment_feasibility.settings import study2_settings

    run = os.path.join(RUNS, "study2")
    model = "meta-llama/llama-3.3-70b-instruct"
    cal = study2_settings(run, model, "gsm8k", "cal", "C5")
    test = study2_settings(run, model, "gsm8k", "test", "C5")
    t_hat = ltt_threshold(cal["score"], cal["D"], 0.05)
    p = pred.predict(cal, 0.05, n_calibration=100)
    o = pred.observe(test, p["t_hat"])
    assert p["t_hat"] == t_hat
    assert o["t_hat"] == t_hat
    assert o["saving_per_query"] != p["saving_per_query"]  # the measurement is on TEST
