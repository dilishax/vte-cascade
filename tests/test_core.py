"""Unit tests of the CPU-only pieces: answers, V5 log-odds, LTT, re-split, statistics, regime model,
prediction files and the TEST guards."""

import json
import math
import os

import numpy as np
import pytest
from scipy.stats import beta

from vte_cascade.api_cost import methods as baselines
from vte_cascade.api_cost.setting import read_small_outputs
from vte_cascade.core import ltt, regime, stats
from vte_cascade.registration import prediction_files
from vte_cascade.tasks import answers, gsm8k, loaders as data, math as math_task, triviaqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_gsm8k_parsing():
    ex = gsm8k.extract_number
    assert ex("so \\boxed{1,234}.") == 1234 and ex("\\boxed{\\frac{a}{b}} 7") is None and ex("x \\boxed{\\$18} y") == 18
    assert (
        ex("no box 3 then 4.") == 4
        and ex("\\boxed{-2.5}") == -2.5
        and ex("nothing") is None
        and ex("\\boxed{\\text{18}} and 5") == 18
    )
    assert gsm8k.gsm8k_gold("blah\n#### 1,000") == 1000 and answers.parse_answer("gsm8k", "\\boxed{7}") == 7.0
    label = answers.disagreement_label
    assert label("gsm8k", 7.0, 7.0) == 0 and label("gsm8k", 7.0, 8.0) == 1 and label("gsm8k", None, None) == 1


def test_math_equality():
    a = lambda t: answers.parse_answer("math", t)  # noqa: E731
    assert a("so \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}" and a("none") is None and a("\\boxed{}") is None
    eq = answers.answers_equal
    assert eq("math", "\\frac{1}{2}", "0.5") and eq("math", "\\frac12", "\\frac{1}{2}")
    assert eq("math", "\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})")
    assert not eq("math", "\\frac{1}{2}", "\\frac{1}{3}") and not eq("math", None, "1") and not eq("math", "1", None)
    assert (
        answers.is_correct("math", "2\\sqrt{2}", "\\sqrt{8}") and answers.disagreement_label("math", "x+1", "1+x") == 0
    )
    math_task.math_parse("\\frac{")  # malformed input must not raise


def test_triviaqa():
    n = triviaqa.triviaqa_normalize
    assert (
        n("The Beatles!") == "beatles"
        and n("  An  apple ") == "apple"
        and n("\\text{Paris}") == "paris"
        and n("U.S.A.") == "u s"
    )
    assert answers.parse_answer("triviaqa", "I think \\boxed{The Eiffel Tower}.") == "eiffel tower"
    assert (
        answers.parse_answer("triviaqa", "Paris\nmore text") == "paris" and answers.parse_answer("triviaqa", "") is None
    )
    assert answers.parse_answer("triviaqa", "\\boxed{the}") is None
    assert answers.is_correct("triviaqa", "paris", ["paris", "paris france"]) and not answers.is_correct(
        "triviaqa", "lyon", ["paris"]
    )
    assert (
        answers.disagreement_label("triviaqa", "paris", "paris") == 0
        and answers.disagreement_label("triviaqa", "paris", "lyon") == 1
    )


def test_log_odds():
    lo = answers.yes_no_log_odds
    v, c = lo([("Yes", math.log(0.6)), (" yes", math.log(0.1)), ("No", math.log(0.2)), ("Maybe", math.log(0.05))])
    assert c == "yes+no" and abs(v - math.log(0.7 / 0.2)) < 1e-12
    v, c = lo([(" YES ", -0.1), ("A", -3.0), ("B", -5.0)])
    assert c == "yes" and abs(v - (-0.1 - (-5.0))) < 1e-12  # missing "no" -> smallest returned logprob
    v, c = lo([("no", -0.2), ("A", -4.0)])
    assert c == "no" and abs(v - (-4.0 - (-0.2))) < 1e-12
    assert lo([("A", -0.1), ("B", -2.0)]) == (-math.inf, "neither") and lo([]) == (-math.inf, "neither")
    assert lo([("Yes.", -0.1), ("No", -1.0)])[1] == "no", "only exact stripped 'yes' counts"


def ltt_by_definition(s, d, eps):
    """SPEC 2.5 written out literally."""
    n = len(s)
    levels = np.round(np.linspace(1, 0, 201), 3)
    t_hat = None
    for t in sorted(set(np.quantile(s, levels, method="inverted_cdf")), reverse=True):
        if not np.isfinite(t):
            continue
        k = int(((s >= t) & (d == 1)).sum())
        upper = 1.0 if k >= n else float(beta.ppf(0.9, k + 1, n - k))
        if upper > eps:
            break
        t_hat = float(t)
    return t_hat


def test_ltt_quantile_grid():
    rng = np.random.default_rng(5)
    for n in (8, 50, 300, 500):
        for _ in range(15):
            s = rng.random(n)
            d = (rng.random(n) < 0.5 * (1 - s)).astype(float)
            if rng.random() < 0.3:
                s = np.round(s, 1)  # ties -> de-duplication
            if rng.random() < 0.3:
                s[rng.random(n) < 0.1] = -np.inf  # "neither" scores
            for e in (0.03, 0.05, 0.10):
                assert ltt.ltt_threshold(s, d, e) == ltt_by_definition(s, d, e), (n, e)
    assert ltt.ltt_threshold(np.array([0.0, 1.0, 0.0, 1.0]), np.zeros(4), 0.5) is not None
    assert len(ltt.candidate_thresholds(np.array([0.0, 1.0, 1.0]))) == 2  # binary score: two candidates
    assert ltt.ltt_threshold(np.ones(10), np.ones(10), 0.05) is None  # first candidate fails -> accept nothing
    s = np.array([-np.inf] * 5 + [1.0] * 5)
    assert not ltt.accept(s, ltt.ltt_threshold(s, np.r_[np.ones(5), np.zeros(5)], 0.5))[
        :5
    ].any(), "-inf is never accepted"
    assert abs(float(ltt.clopper_pearson_upper(0, 500)) - (1 - 0.1 ** (1 / 500))) < 1e-9


def test_ltt_fixed_grid_round1():
    """Round 1 rule: grid t = 1.00, 0.99, ..., 0.00 tested from the top; keep while the CP bound <= epsilon."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = rng.random(200)
        d = (rng.random(200) < 0.6 * (1 - s)).astype(float)
        for e in (0.03, 0.05, 0.10):
            expected = None
            for t in np.round(np.linspace(1, 0, 101), 2):
                k = int(((s >= t) & (d == 1)).sum())
                if (1.0 if k >= 200 else float(beta.ppf(0.9, k + 1, 200 - k))) > e:
                    break
                expected = float(t)
            assert ltt.ltt_threshold_fixed_grid(s, d, e) == expected


def test_resplit():
    rng = np.random.default_rng(1)
    n = 1000
    s = rng.random(n)
    d = (rng.random(n) < 0.6 * (1 - s) ** 2).astype(float)
    rows = ltt.resplit_test(s, d, n_splits=300)
    assert len(rows) == 6 and all(r["n_pool"] == n for r in rows)
    assert all(
        r["violation"] <= 0.13 for r in rows
    ), rows  # valid LTT on exchangeable data: violation <= delta (+MC noise)
    assert rows == ltt.resplit_test(s, d, n_splits=300), "re-split must be deterministic (rng 5000 + j)"
    bad = ltt.resplit_test(s, np.where(s > 0.5, 1.0, 0.0) * (rng.random(n) < 0.9), n_splits=50)
    assert all(r["violation"] <= 0.2 for r in bad)


def test_statistics():
    y = np.r_[np.ones(50), np.zeros(50)]
    s = np.r_[np.ones(50), np.zeros(50)] + 0.0
    resamples = stats.bootstrap_indices(100, 0, 200)
    a = stats.auroc_ci(y, s, resamples)
    assert a[0] == 1.0 and a[1] == 1.0
    assert abs(stats.auroc(y, np.r_[np.full(50, -np.inf), np.zeros(50)]) - 0.0) < 1e-12, "-inf ranks lowest"
    assert stats.auroc_diff_ci(y, s, [np.zeros(100) + np.arange(100) % 2], resamples)[0] == 0.5
    assert stats.mean_diff_ci(np.ones(100) * 2, np.ones(100), resamples) == [1.0, 1.0, 1.0]
    assert stats.ratio_ci(np.ones(100) * 0.5, np.ones(100), resamples)[0] == 0.5
    assert regime.oracle_accept_rate(0.6, 0.05) == 0.6 / 0.95 and regime.oracle_accept_rate(0.99, 0.05) == 1.0


def test_pareto_frontier():
    f = stats.pareto_frontier
    assert not f({"P1": 1.0, "P2": 0.5, "P5": 0.47}, {"P1": 0.90, "P2": 0.88, "P5": 0.876})[
        "P2"
    ], "rival 6% cheaper, 0.4 pt lower"
    assert f({"P1": 1.0, "P2": 0.5, "P5": 0.48}, {"P1": 0.90, "P2": 0.88, "P5": 0.90})["P2"], "rival only 4% cheaper"
    assert f({"P1": 1.0, "P2": 0.5, "P5": 0.40}, {"P1": 0.90, "P2": 0.88, "P5": 0.874})[
        "P2"
    ], "rival 20% cheaper but 0.6 pt lower"


def test_regime_model_identities():
    rng = np.random.default_rng(0)
    for _ in range(50):  # at a = a*(r) the expected costs of P2 and P1 are equal (kappa = 1)
        p_in = rng.uniform(0.05, 1) / 1e6
        r = rng.uniform(0.5, 16)
        p_out = r * p_in
        prompt, large_out, verify_in, small = (
            rng.uniform(50, 500),
            rng.uniform(10, 2000),
            rng.uniform(100, 3000),
            rng.uniform(0, 1e-4),
        )
        a = regime.break_even_accept_rate(r, verify_in, prompt, large_out, small, p_out)
        c1 = prompt * p_in + large_out * p_out
        c2 = small + verify_in * p_in + 1 * p_out + (1 - a) * c1
        assert abs(c1 - c2) < 1e-12 * max(1, c1 / 1e-6)
    n = 200
    costs = {
        "G": rng.uniform(1e-4, 1e-3, n),
        "V": rng.uniform(1e-5, 1e-4, n),
        "Sapi": rng.uniform(1e-6, 1e-5, n),
        "s": np.full(n, 1e-5),
        "sc": np.full(n, 4e-5),
        "self": np.full(n, 2e-6),
        "s16": np.full(n, 2e-6),
        "router": np.full(n, 1e-6),
    }
    accepted = rng.random(n) < 0.4
    for m in baselines.METHODS[1:]:  # the kappa-aware prediction equals the observed cost ratio on the same data
        always = baselines.method_cost(m, accepted, costs) - (~accepted) * costs["G"]
        kappa = costs["G"][~accepted].mean() / costs["G"].mean()
        predicted = (always.mean() + (1 - accepted.mean()) * kappa * costs["G"].mean()) / costs["G"].mean()
        assert abs(predicted - baselines.method_cost(m, accepted, costs).mean() / costs["G"].mean()) < 1e-12, m
    p4 = np.where(accepted, costs["s"], 0) + costs["router"] + (~accepted) * costs["G"]
    assert np.allclose(baselines.method_cost("P4", accepted, costs), p4), "P4: routed-to-large pays only C_G (+router)"
    assert np.allclose(baselines.method_cost("P2", accepted, costs, local=False), costs["V"] + (~accepted) * costs["G"])


def test_prediction_file_and_guard(tmp_path):
    status, path = f"{tmp_path}/STATUS.txt", f"{tmp_path}/predictions_X.json"
    with pytest.raises(SystemExit, match="REFUSED"):
        prediction_files.require_prediction_file(path, status, "predictions_X")
    digest = prediction_files.write_prediction_file(path, {"a": 1, "arr": np.arange(3)}, status, "predictions_X")
    assert (
        prediction_files.require_prediction_file(path, status, "predictions_X")[0]
        == digest
        == prediction_files.sha256_file(path)
    )
    assert prediction_files.prediction_record(status, "predictions_X")[0] == digest
    assert json.load(open(path))["arr"] == [0, 1, 2] and "written_at" in json.load(open(path))
    open(path, "a").write(" ")  # tamper after hashing
    with pytest.raises(SystemExit, match="not recorded"):
        prediction_files.require_prediction_file(path, status, "predictions_X")


def test_test_set_guards(tmp_path):
    with pytest.raises(AssertionError, match="only by stage C1"):
        data.load_api_cost_dataset("gsm8k", "C3-DEVCAL", sets=("dev", "test"))
    with pytest.raises(AssertionError):
        data.load_gsm8k_split("test")
    splits = data.gsm8k_train_splits()
    reference = json.load(open(f"{ROOT}/src/vte_cascade/tasks/gsm8k_dev_pool_ids.json"))
    assert splits["dev"] == reference and len(splits["cal"]) == 500 and len(splits["test"]) == 500
    os.makedirs(f"{tmp_path}/small")
    with pytest.raises(AssertionError):
        read_small_outputs(str(tmp_path), "gsm8k", "test", "C3-DEVCAL")


@pytest.mark.datasets
def test_api_cost_data_real():
    """Needs the HF dataset cache: MATH pool = 4500, disjoint sets, gold parse failures <= 1%."""
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    sizes = {
        "gsm8k": {"dev": 300, "cal": 500, "test": 1319},
        "math": {"dev": 300, "cal": 500, "test": 500},
        "triviaqa": {"dev": 300, "cal": 500, "test": 1000},
    }
    for ds in answers.DATASETS:
        check = data.check_api_cost_data(ds, data.load_api_cost_dataset(ds, "C1"))
        assert check["ok"] and check["sizes"] == sizes[ds], (ds, check)
