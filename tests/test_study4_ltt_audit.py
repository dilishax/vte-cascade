"""Stage 0d LTT audit: CAL calibration and TEST acceptance use the same ``score >= t`` rule; ties."""

import numpy as np

from vte_cascade.core.ltt import accept, candidate_thresholds, clopper_pearson_upper, ltt_threshold
from vte_cascade.study4.stage0 import jitter_check


def test_ltt_counts_equal_the_accept_rule():
    """The k that LTT bounds for each candidate is exactly sum(accept(scores, t) & D)."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(20, 400))
        s = np.round(rng.normal(size=n), int(rng.integers(0, 3)))  # many ties
        d = (rng.random(n) < 0.2).astype(float)
        t = ltt_threshold(s, d, 0.05)
        passed = [
            c for c in candidate_thresholds(s) if clopper_pearson_upper(int((accept(s, c) & (d == 1)).sum()), n) <= 0.05
        ]
        cands = candidate_thresholds(s)
        # fixed sequence: t is the last candidate before the first failure
        first_fail = next(
            (i for i, c in enumerate(cands) if clopper_pearson_upper(int((accept(s, c) & (d == 1)).sum()), n) > 0.05),
            len(cands),
        )
        assert t == (cands[first_fail - 1] if first_fail > 0 else None)
        assert t is None or t in passed
        # a tie group is never split: every question with the threshold score is accepted
        if t is not None:
            assert accept(s, t)[s == t].all()


def test_binary_score_has_two_candidates():
    s = np.array([1.0] * 80 + [0.0] * 20)
    assert list(candidate_thresholds(s)) == [1.0, 0.0]
    assert ltt_threshold(s, np.r_[np.zeros(80), np.ones(20)], 0.05) == 1.0  # accept agreeing, never the rest
    assert ltt_threshold(s, np.r_[np.ones(10), np.zeros(70), np.ones(20)], 0.05) is None


def test_jitter_check():
    rng = np.random.default_rng(1)
    s, d = rng.normal(size=500), (rng.random(500) < 0.1).astype(float)
    assert jitter_check(s, d)["status"] == "unchanged"
    b = (rng.random(500) < 0.8).astype(float)
    db = ((rng.random(500) < 0.04) | (b == 0) & (rng.random(500) < 0.3)).astype(float)
    assert jitter_check(b, db)["status"] in ("unchanged", "discrete tie split")


def test_ltt_with_another_delta_matches_core_at_0_10():
    """Phase A Bonferroni check: ``phase_a.ltt_delta`` = ``core.ltt.ltt_threshold`` at delta 0.10, stricter at 0.02."""
    from vte_cascade.study4.phase_a import ltt_delta

    rng = np.random.default_rng(3)
    for _ in range(100):
        n = int(rng.integers(50, 600))
        s, d = rng.normal(size=n), (rng.random(n) < rng.uniform(0.02, 0.3)).astype(float)
        assert ltt_delta(s, d, 0.05, 0.10) == ltt_threshold(s, d, 0.05)
        t02, t10 = ltt_delta(s, d, 0.05, 0.02), ltt_threshold(s, d, 0.05)
        assert t02 is None or (t10 is not None and t02 >= t10)


def test_population_bootstrap_true_and_test_risk():
    """Owner request 2026-12-14: true risk = risk of t_hat on the whole pool; draws shared by all settings."""
    from vte_cascade.study4.phase_a import population_bootstrap, risk

    rng = np.random.default_rng(3)
    s = rng.normal(size=1000)
    d = (rng.random(1000) < 0.3 * (s < 0)).astype(float)  # errors only on low scores
    pools = {"a": (s, d), "b": (s, d), "clean": (s, np.zeros(1000))}
    keys, true_v, test_v, true_r = population_bootstrap(pools, n_cal=300, n_test=200, n_reps=20)
    assert keys == ["a", "b", "clean"] and true_v.shape == test_v.shape == (20, 3)
    assert (true_v[:, 0] == true_v[:, 1]).all() and (test_v[:, 0] == test_v[:, 1]).all()  # shared draws
    assert not true_v[:, 2].any() and not test_v[:, 2].any() and (true_r[:, 2] == 0).all()
    again = population_bootstrap(pools, n_cal=300, n_test=200, n_reps=20)
    assert (again[3] == true_r).all()  # fixed seeds
    rng0 = np.random.default_rng((20261215, 300, 0))
    cal = rng0.integers(0, 1000, 300)
    assert true_r[0, 0] == risk(s, d, ltt_threshold(s[cal], d[cal], 0.05))[0]
