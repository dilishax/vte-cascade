"""The SPEC 9.1 thresholds and the SPEC 9.3 verdict table, case by case (synthetic inputs)."""

import itertools

import pytest

from vte_cascade.api_cost.verdict import h1, h1_api_cost, h2, h3a, h3a_setting, h3b, h4, verdict

BASE = dict(invalid=False, H1=True, H2=True, H3a=True, H4=True, fail_L1_L2=False)


@pytest.mark.parametrize(
    "flags, expected",
    [
        ({}, "CONTINUE"),
        ({"H3a": False}, "CONTINUE-REFRAMED"),
        ({"H4": False}, "CONTINUE-REFRAMED"),
        ({"H2": False}, "CONTINUE-REFRAMED"),  # only H2 fails: Claim 2 removed
        ({"H1": False}, "CHANGE-METHOD"),
        ({"H1": False, "H2": False, "H3a": False, "H4": False}, "CHANGE-METHOD"),
        ({"H3a": False, "H4": False}, "CHANGE-METHOD"),
        ({"H3a": False, "fail_L1_L2": True}, "CHANGE-METHOD"),
        ({"invalid": True}, "INVALID"),
        ({"invalid": True, "H1": False}, "INVALID"),
        ({"H2": False, "H3a": False}, "CHANGE-METHOD"),
        ({"H2": False, "H4": False}, "CONTINUE-REFRAMED"),  # Claims 2 and 3 rewritten (row added 2026-11-12)
    ],
)
def test_verdict_table(flags, expected):
    assert verdict(BASE | flags)[0] == expected


def test_verdict_reason_and_coverage():
    assert "Claims 2 and 3 rewritten" in verdict(BASE | dict(H2=False, H4=False))[1]
    for values in itertools.product([False, True], repeat=6):
        got = verdict(dict(zip(("invalid", "H1", "H2", "H3a", "H4", "fail_L1_L2"), values)))[0]
        assert got in ("INVALID", "CONTINUE", "CONTINUE-REFRAMED", "CHANGE-METHOD")


def settings(n_point, n_ci, n_excluded=0):
    return {
        f"s{i}": {
            "point": 0.01 if i < n_point else -0.01,
            "lo": 0.001 if i < n_ci else -0.001,
            "c10_ok": i >= n_excluded,
        }
        for i in range(12)
    }


def test_h1():
    assert (
        h1_api_cost(settings(9, 6))["pass"]
        and not h1_api_cost(settings(8, 8))["pass"]
        and not h1_api_cost(settings(12, 5))["pass"]
    )
    assert not h1_api_cost(settings(10, 7, n_excluded=2))["pass"], "C10-excluded settings count as not passing"
    assert h1(True, h1_api_cost(settings(9, 6))) and not h1(False, h1_api_cost(settings(12, 12)))


def test_h2():
    cell = lambda v: {"violation": v}  # noqa: E731
    assert h2([cell(0.10)] * 9 + [cell(0.19)])["pass"] and not h2([cell(0.10)] * 8 + [cell(0.15)] * 2)["pass"]
    assert not h2([cell(0.10)] * 19 + [cell(0.21)])["pass"] and h2([cell(0.13)] * 10)["pass"] and not h2([])["pass"]


def test_h3():
    assert h3a_setting([-0.1, -0.2, -0.001], True) and not h3a_setting([-0.1, -0.2, 0.001], True)
    assert not h3a_setting([-0.1, -0.2, -0.01], False)
    assert (
        h3a({"gsm8k": True, "math": True, "triviaqa": False})["pass"]
        and not h3a({"gsm8k": True, "math": False, "triviaqa": False})["pass"]
    )
    assert h3b(
        {
            "gsm8k": {"P2_frontier": False, "P8_frontier": True},
            "math": {"P2_frontier": True, "P8_frontier": False},
            "triviaqa": {},
        }
    )["pass"]
    assert not h3b({"gsm8k": {"P2_frontier": True}, "math": {}, "triviaqa": {}})["pass"]


def test_h4():
    s = lambda m, c: {"m": m, "sign_correct": c}  # noqa: E731
    ok3 = [s(0.1, True)] * 3
    assert h4([s(0.1, True)] * 4, ok3, True)["pass"]
    assert h4([s(0.1, True)] * 4 + [s(0.1, False)], ok3, True)["pass"], "4/5 = 80%"
    assert not h4([s(0.1, True)] * 3 + [s(0.1, False)], ok3, True)["pass"], "3/4 = 75%"
    few = h4([s(0.1, True)] * 3 + [s(0.01, False)] * 9, ok3, True)
    assert not few["evaluable"] and not few["pass"], "fewer than 4 scorable -> not evaluable = FAIL"
    assert h4([s(0.1, True)] * 4, [s(0.1, False), s(0.1, True), s(0.1, True)], True)[
        "pass"
    ], "one L5 sign error allowed"
    assert not h4([s(0.1, True)] * 4, [s(0.1, False), s(0.1, False), s(0.1, True)], True)["pass"]
    assert h4([s(0.1, True)] * 4, [s(0.1, False), s(0.01, False), s(0.02, False)], True)[
        "pass"
    ], "|m| < 0.05 not scored"
    assert not h4([s(0.1, True)] * 4, [s(0.1, True)] * 2, True)["pass"], "L5 setting missing"
    assert not h4([s(0.1, True)] * 4, ok3, False)["pass"], "GPU winner wrong"
    assert h4([s(-0.05, True)] * 4, [], True, 0)["in_sample_scorable"] == 4, "|m| = 0.05 is scorable"
