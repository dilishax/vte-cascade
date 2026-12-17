"""Study 4 gate: batch projection = deployment_feasibility.gate.project_acceptance, GO rule, selection."""

import numpy as np
import pytest

from vte_cascade.deployment_feasibility.gate import project_acceptance
from vte_cascade.study4 import gate


def synthetic_cell(n=200, seed=0, signal=2.0):
    rng = np.random.default_rng(seed)
    d = (rng.random(n) < 0.3).astype(float)
    score = lambda s: s * (1 - d) + rng.normal(size=n)  # noqa: E731
    g = rng.uniform(1e-4, 3e-4, n)
    costs = {"G": g, "V": 0.05 * g, "Sapi": 0.02 * g} | {k: np.full(n, 1e-6) for k in ("s", "s16", "self", "router")}
    scores = {m: score(signal if m == "P2" else 0.5) for m in gate.METHODS}
    scores["P7"] = (rng.random(n) < 0.7 * (1 - d) + 0.1).astype(float)
    scores["ACC-ALL"] = np.zeros(n)
    return {"D": d, "D9": d, "scores": scores, "costs": costs}


def test_batch_projection_equals_scalar():
    rng = np.random.default_rng(1)
    for trial in range(500):
        n = int(rng.integers(5, 250))
        s = [rng.normal(size=n), rng.integers(0, 3, n).astype(float), np.round(rng.normal(size=n), 1)][trial % 3]
        s[rng.random(n) < 0.05] = -np.inf
        d = (rng.random(n) < rng.uniform(0, 0.4)).astype(float)
        p = project_acceptance(s, d, 300, 0.05, whole_score_groups=True)
        expected = (s >= p["t_hat"]) if p["feasible"] else np.zeros(n, bool)
        assert np.array_equal(expected, gate.project_accept_batch(s[None], d[None])[0])


def test_joint_rule_accepts_at_least_as_much():
    c = synthetic_cell()
    more = 0
    for m in gate.METHODS:
        spec = gate.project_accept_batch(c["scores"][m], c["D"])
        joint = gate.project_accept_batch(c["scores"][m], c["D"], joint=True)
        assert joint.sum() >= spec.sum()
        more += joint.sum() > spec.sum()
    assert more > 0  # the two rules must really differ


def test_gate_cell_statistics():
    c = synthetic_cell()
    st = gate.gate_cell(c, n_boot=200)
    assert st["M"] == pytest.approx(min(st["M_R"].values()))
    assert st["S_inf"] == pytest.approx(100 * (1 - st["ratio"]["P2"]))
    g = c["costs"]["G"].mean()
    setup = 300 * (g + c["costs"]["V"].mean() + c["costs"]["s"].mean())
    assert st["net2000"] == pytest.approx(100 * (1 - (2000 * st["ratio"]["P2"] * g + setup) / (2000 * g)))
    assert st["LB80"] <= st["M"] + 20  # a percentile of the bootstrap, not a fixed offset
    assert st["M_R"]["P3"] > 0  # the strong P2 signal beats a weak rival


def test_go_rule_needs_every_line():
    st = {"M": 8.0, "LB80": 4.0, "S_inf": 35.0, "net2000": 16.0}
    assert gate.go_rule(st, True, 0.99, 0.01)["go"]
    assert not gate.go_rule(st, True, 0.97, 0.01)["go"]
    assert not gate.go_rule(st | {"LB80": 2.9}, True, 0.99, 0.01)["go"]
    assert not gate.go_rule(st, False, 0.99, 0.01)["go"]


def cell(task, teacher, go, lb):
    return {"task": task, "teacher": teacher, "go": go, "LB80": lb}


def test_selection_rules():
    both = [
        cell("math", "T1", True, 5),
        cell("math", "T2", True, 9),
        cell("mmlu_pro", "T2", True, 8),
        cell("mmlu_pro", "T3", True, 4),
    ]
    chosen = gate.select_cells(both)
    assert {(c["task"], c["teacher"]) for c in chosen} == {
        ("math", "T1"),
        ("mmlu_pro", "T2"),
    }  # min(5, 8) beats min(9, 4)
    assert {c["block"] for c in chosen} == {"b1"}
    one = [cell("math", "T1", True, 5), cell("math", "T2", True, 9), cell("mmlu_pro", "T3", False, 20)]
    chosen = gate.select_cells(one)
    assert [(c["teacher"], c["block"]) for c in chosen] == [("T2", "b1"), ("T1", "b2")]
    assert gate.select_cells([cell("math", "T1", False, 9)]) == []
    same_teacher = [cell("math", "T1", True, 5), cell("mmlu_pro", "T1", True, 7)]
    assert [(c["task"], c["block"]) for c in gate.select_cells(same_teacher)] == [("mmlu_pro", "b1")]


def test_api_latency_is_descriptive_per_method():
    """Owner request 2026-12-14: per-question API seconds on the cell's projected accept decisions."""
    c = synthetic_cell()
    assert all(v is None for v in gate.api_latency(c).values())  # no logged latency -> not measured
    n = len(c["D"])
    c["latency_s"] = {"G": np.full(n, 10.0), "V": np.full(n, 1.0), "Sapi": np.full(n, 0.5)}
    lat = gate.api_latency(c)
    assert set(lat) == {"P1", *gate.METHODS}
    assert lat["P1"] == {"median": 10.0, "p90": 10.0, "n": n}
    acc = gate.project_accept_batch(c["scores"]["P2"], gate.loss(c, "P2"))[0]
    per_q = 1.0 + 10.0 * (~acc)  # V always, G on reject; local GPU time not counted
    assert lat["P2"]["median"] == np.median(per_q) and lat["P2"]["p90"] == np.percentile(per_q, 90)
    acc6 = gate.project_accept_batch(c["scores"]["P6"], gate.loss(c, "P6"))[0]
    assert lat["P6"]["median"] == np.median(10.0 * (~acc6))  # no API call on accept
