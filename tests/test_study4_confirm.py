"""Study 4 confirmation: CAL thresholds only, risk labels, C2b, prediction lock and the TEST guard."""

import numpy as np
import pytest
from test_study4_gate import synthetic_cell

from vte_cascade.core.ltt import ltt_threshold
from vte_cascade.study4 import confirm, gate


def test_thresholds_are_ltt_on_cal():
    cal = synthetic_cell(300, seed=2)
    t = confirm.thresholds(cal)
    for m in gate.METHODS:
        assert t[m] == ltt_threshold(cal["scores"][m], cal["D"], 0.05)


def test_evaluate_labels_and_criteria():
    cal, test = synthetic_cell(300, seed=3, signal=4.0), synthetic_cell(2000, seed=4, signal=4.0)
    t = confirm.thresholds(cal)
    t["P3"] = -np.inf  # accept everything: risk = P(D = 1) ~ 0.3 -> clearly infeasible
    ev = confirm.evaluate(cal, test, t, n_boot=200, resplit=False)
    assert ev["methods"]["P3"]["label"] == "clearly infeasible"
    assert "P3" in ev["C2b"]["infeasible"]
    assert ev["C1"]["status"] == ("met" if ev["methods"]["P2"]["risk"] <= 0.05 else "not met")
    if ev["C2b"]["status"] != "not comparable":
        best = ev["C2b"]["best_valid_rival"]
        assert ev["C2b"]["margin"] == pytest.approx(100 * (ev["methods"][best]["ratio"] - ev["methods"]["P2"]["ratio"]))
    assert ev["C3"]["status"] == "not measured"
    assert ev["decisive_win"] == all(ev[k]["status"] == "met" for k in ("C1", "C2a", "C2b"))


def test_vte_violation_blocks_c2b():
    cal, test = synthetic_cell(300, seed=5), synthetic_cell(2000, seed=6)
    t = confirm.thresholds(cal) | {"P2": -np.inf}
    ev = confirm.evaluate(cal, test, t, n_boot=50, resplit=False)
    assert ev["C1"]["status"] == "not met" and ev["C2b"]["status"] == "not met"


def test_oracle_diagnostic_respects_risk():
    test = synthetic_cell(500, seed=7)
    for d in confirm.oracle_diagnostic(test).values():
        assert d["oracle"]["risk"] <= 0.05
        feasible = [c["ratio"] for c in d["curve"] if c["risk"] <= 0.05]
        assert d["oracle"]["ratio"] == (min(feasible) if feasible else d["oracle"]["ratio"])
        assert feasible or d["oracle"]["t"] is None  # e.g. ACC-ALL: accept-all breaks the risk -> accept nothing


def test_prediction_lock_and_test_guard(tmp_path):
    cal = synthetic_cell(300, seed=8)
    pred = confirm.predict(cal, {k: 1e-6 for k in confirm.LOCAL_KEYS}, n_boot=50)
    q = pred["quantities"]["saving_P2"]
    assert q["pi95"][0] <= q["point"] <= q["pi95"][1]
    with pytest.raises(PermissionError):
        confirm.load_test(tmp_path, lambda: "TEST")
    confirm.lock_predictions(tmp_path, {"cell": "x"} | {"quantities": {}})
    assert confirm.load_test(tmp_path, lambda: "TEST") == "TEST"
    assert "stage=S4-CONFIRM-TEST" in (tmp_path / "test_loads.log").read_text()
    with pytest.raises(ValueError):
        confirm.lock_predictions(tmp_path, {"cell": "y"})
    (tmp_path / "predictions.json").write_text('{"cell": "changed"}\n')
    with pytest.raises(PermissionError):
        confirm.require_lock(tmp_path)


def test_c3_uses_locked_predictions():
    cal, test = synthetic_cell(300, seed=9), synthetic_cell(2000, seed=10)
    local = {k: 1e-6 for k in confirm.LOCAL_KEYS}
    pred = confirm.predict(cal, local, n_boot=50)
    ev = confirm.evaluate(cal, confirm.with_local(test, local), pred["thresholds"], pred, n_boot=50, resplit=False)
    assert ev["C3"]["status"] in ("met", "not met")
    assert set(ev["C3"]["rows"]) == set(pred["quantities"])
