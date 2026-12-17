"""Study 3 SPEC Section 9: every combination of validity and hypothesis outcomes against the table of 9.3, and the
hypothesis rules on edge cases."""

import itertools

from vte_cascade.code_transfer import verdict as v

CHECKS = ("V1", "V2", "V5", "V7")


def expected(validity, v4_failures, kr, kg):
    """SPEC 9.3 written out independently of the implementation."""
    if not all(validity.values()) or v4_failures > 1:
        return "INVALID"
    return "ADOPT-8.2" if kr and kg else "KEEP-8.1"


def test_every_combination():
    n = 0
    for flags in itertools.product([True, False], repeat=len(CHECKS)):
        validity = dict(zip(CHECKS, flags))
        for v4_failures in (0, 1, 2, 3):
            for kr, kg in itertools.product([True, False], repeat=2):
                got, row = v.verdict(validity, v4_failures, kr, kg)
                assert got == expected(validity, v4_failures, kr, kg), (validity, v4_failures, kr, kg)
                assert row == v.ROWS[got]
                n += 1
    assert n == 16 * 4 * 4


def test_ks_and_ka_never_change_the_verdict():
    ok = dict.fromkeys(CHECKS, True)
    for kr, kg in itertools.product([True, False], repeat=2):
        assert v.verdict(ok, 0, kr, kg)[0] == ("ADOPT-8.2" if kr and kg else "KEEP-8.1")


def m(mm, sign=True, err=0.05, excluded=False):
    return {"m": mm, "sign_correct": sign, "abs_err": err, "excluded": excluded}


def test_k_r_rules():
    assert v.k_r({"L1": m(-0.3), "L2": m(0.2), "L5": m(0.01, sign=False, err=0.5)})["pass"]
    assert not v.k_r({"L1": m(-0.3), "L2": m(0.2, sign=False), "L5": m(0.3)})["pass"]
    r = v.k_r({"L1": m(-0.3), "L2": m(0.04), "L5": m(0.01)})
    assert r["status"] == "NOT EVALUABLE" and not r["pass"]
    assert not v.k_r({"L1": m(-0.3, err=0.2), "L2": m(0.2, err=0.11), "L5": m(0.3)})["pass"]
    assert v.k_r({"L1": m(-0.3, err=0.2), "L2": m(0.2, err=0.10), "L5": m(0.3)})["pass"]
    assert not v.k_r({"L1": m(-0.3), "L2": m(0.2, excluded=True), "L5": m(0.01)})["pass"]
    assert v.k_r0({"L1": m(-0.3), "L2": m(0.2, sign=False), "L5": m(0.04)}) == {
        "L1": "correct",
        "L2": "wrong",
        "L5": "too close",
    }


def cells(values):
    return [{"violation": x} for x in values]


def test_k_g_rules():
    assert v.k_g(cells([0.05] * 18))["pass"]
    assert v.k_g(cells([0.05] * 17 + [0.15]))["pass"]
    assert not v.k_g(cells([0.05] * 16 + [0.15, 0.15]))["pass"]
    assert not v.k_g(cells([0.05] * 17 + [0.21]))["pass"]
    assert not v.k_g(cells([0.05] * 12))["pass"]  # a model excluded: its 6 cells count as failing


def test_k_s_and_k_a_rules():
    d = lambda p, lo: {"point": p, "lo": lo}  # noqa: E731
    assert v.k_s({"L1": d(0.1, 0.01), "L2": d(0.05, -0.1), "L5": d(-0.1, -0.2)})["pass"]
    assert not v.k_s({"L1": d(0.1, -0.01), "L2": d(0.05, -0.1), "L5": d(-0.1, -0.2)})["pass"]
    assert not v.k_s({"L1": d(0.1, 0.01), "L2": None, "L5": d(-0.1, -0.2)})["pass"]
    s = {str(i): {"auroc_V5": 0.8, "auroc_P10": 0.7 if i < 10 else 0.9} for i in range(15)}
    assert v.k_a(s)["pass"] and v.k_a(s)["V5_wins"] == 10
    s["0"]["auroc_P10"] = 0.8  # a tie is not a win
    assert not v.k_a(s)["pass"]


def test_meanings():
    lines = v.meanings(False, False, False, False)
    assert len(lines) == 5 and lines[0].startswith("K-R FAIL")
    assert len(v.meanings(True, True, True, True)) == 2
