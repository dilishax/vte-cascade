"""Study 4 regime test: block guard, cross-fitting, labels, spend guard, locks, the GATE evaluator."""

import json
import math

import numpy as np
import pytest
from test_study4_gate import synthetic_cell

from vte_cascade.deployment_feasibility.r3_sample import digest, write_json
from vte_cascade.study4 import gate, regime


def test_regime_labels_use_the_fixed_tie_zone():
    assert regime.regime_label(10, 2.0) == "VTE-PAYS"
    assert regime.regime_label(10, 1.99) == "TIE" and regime.regime_label(10, -1.99) == "TIE"
    assert regime.regime_label(10, -2.0) == "RIVAL-PAYS"
    assert regime.regime_label(0, 50) == "NO-SAVING" and regime.regime_label(-5, -50) == "NO-SAVING"
    assert regime.TIE_PP == 2.0


def test_six_cells_three_teachers():
    assert regime.TEACHERS == ["T1", "T2", "T4"] and len(regime.CELLS) == 6
    assert "ACC-ALL" in gate.RIVALS and "P9" in gate.RIVALS


def manifest_run(tmp_path):
    (tmp_path / "inputs").mkdir()
    sha = {}
    for block in regime.DEV_BLOCKS + regime.RESERVED_BLOCKS:
        p = tmp_path / "inputs" / f"math_{block}.json"
        write_json(p, [{"id": block}])
        sha[p.name] = digest(p)
    write_json(tmp_path / "manifest.json", {"input_sha256": sha})
    write_json(tmp_path / "manifest-lock.json", {"sha256": digest(tmp_path / "manifest.json")})
    return tmp_path


def test_b1_b2_are_never_loaded(tmp_path, monkeypatch):
    run = manifest_run(tmp_path)
    assert regime.load_block(run, "math", "gate") == [{"id": "gate"}]
    opened = []
    real = regime.read_json
    monkeypatch.setattr(regime, "read_json", lambda p: opened.append(str(p)) or real(p))
    for block in regime.RESERVED_BLOCKS:
        with pytest.raises(PermissionError):
            regime.load_block(run, "math", block)
    assert opened == []  # refused before any file is opened
    (run / "inputs" / "math_gate.json").write_text("[]\n")
    with pytest.raises(PermissionError):
        regime.load_block(run, "math", "gate")  # changed input file


def test_crossfit_scores_never_use_the_scored_question():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6))
    d = (x[:, 0] + rng.normal(size=200) > 1).astype(float)
    scores, final = regime.crossfit_scores("P3", x, d)
    assert scores.shape == (200,) and np.isfinite(scores).all()
    in_sample = regime.apply_router("P3", x, final)
    assert not np.allclose(scores, in_sample)  # out-of-fold, not the final model's in-sample scores
    # the same question scored with a model that saw it differs from its cross-fitted score
    folds = np.array_split(np.random.default_rng(regime.CROSSFIT_SEED).permutation(200), 5)
    train = np.setdiff1d(np.arange(200), folds[0])
    m = regime.fit_router("P3", x[train], d[train])
    assert np.allclose(scores[folds[0]], regime.apply_router("P3", x[folds[0]], m))
    h = rng.normal(size=(200, 40))
    s4, _ = regime.crossfit_scores("P4", h, d)
    assert s4.shape == (200,)


def test_spend_guard():
    assert regime.requote_check(1.0, 7.5)["ok"] and not regime.requote_check(1.0, 7.51)["ok"]
    q = regime.remaining_quote(
        {"G_in": 100, "G_out": 4000, "V_in": 900, "V_out": 1, "S_in": 100, "S_out": 10}, {"in": 0.1, "out": 1.0}, 400
    )
    assert q == pytest.approx((100 * 0.1 + 4000 + 900 * 0.1 + 1 + 100 * 0.1 + 10) * 400 / 1e6)
    c = regime.guarded_client({"api_base": "http://x", "prices": {}}, "k", 1.0)
    assert c.max_usd == 9.5 and c.spent == 1.0
    with pytest.raises(RuntimeError):
        regime.guarded_client({"api_base": "http://x", "prices": {}}, "k", 9.5)


def test_l0_cell_break_even_gaps():
    tok = {"G_in": 100, "G_out": 4000, "V_in": 900, "V_out": 1, "S_in": 100, "S_out": 10}
    local = {"s": 1e-5, "s16": 1e-6, "self": 1e-6, "router": 5e-7}
    c = regime.l0_cell(tok, {"in": 0.036, "out": 0.5}, local)
    cg = (100 * 0.036 + 4000 * 0.5) / 1e6
    assert c["r_v"] == pytest.approx((900 * 0.036 + 0.5) / 1e6 / cg)
    assert c["delta_alpha_star"]["P7"] == pytest.approx(c["r_v"] - (100 * 0.036 + 10 * 0.5) / 1e6 / cg)
    assert c["delta_alpha_star"]["ACC-ALL"] == c["r_v"]
    assert c["r"] == pytest.approx(0.5 / 0.036)


def gate_ready(cell):
    return cell | {"logprob_share": 1.0, "trunc_share": 0.0}


def locked_run(tmp_path, n_boot=100):
    keys = [regime.cell_key(*c) for c in regime.CELLS]
    l0 = regime.l0_record({k: {"r_v": 0.01 * (i + 1)} for i, k in enumerate(keys)})
    sha0 = regime.write_lock(tmp_path, regime.L0_FILE, l0)
    cells = {k: regime.predict_cell(synthetic_cell(200, seed=i), n_boot=n_boot) for i, k in enumerate(keys)}
    regime.write_lock(tmp_path, regime.L1_FILE, regime.l1_record(sha0, cells, {}))
    return keys


def test_l1_prediction_has_intervals_and_noise_floor():
    p = regime.predict_cell(synthetic_cell(200, seed=1), n_boot=200)
    assert set(p["quantities"]) == set(regime.quantity_names())
    for q in p["quantities"].values():
        assert q["pi95"][0] <= q["pi95"][1] and q["noise_floor_abs"] >= 0
    assert p["label"] == regime.regime_label(p["quantities"]["S_inf"]["point"], p["quantities"]["M"]["point"])
    assert p["quantities"]["M"]["point"] == pytest.approx(
        min(v["point"] for k, v in p["quantities"].items() if k.startswith("M_"))
    )
    json.dumps(p, allow_nan=False)  # the lock file must be valid JSON


def test_gate_evaluator_refuses_without_l1(tmp_path):
    cells = {regime.cell_key("math", "T1"): gate_ready(synthetic_cell(200, seed=50))}
    meta = {k: {"probe_passed": True} for k in cells}
    with pytest.raises(PermissionError):
        regime.evaluate_gate(tmp_path, cells, meta)
    regime.write_lock(tmp_path, regime.L0_FILE, regime.l0_record({}))
    with pytest.raises(PermissionError):
        regime.evaluate_gate(tmp_path, cells, meta)  # L0 alone is not enough


def test_gate_evaluator_checks_the_l1_hash(tmp_path):
    keys = locked_run(tmp_path)
    cells = {k: gate_ready(synthetic_cell(200, seed=100 + i)) for i, k in enumerate(keys)}
    meta = {k: {"probe_passed": True} for k in keys}
    out = regime.evaluate_gate(tmp_path, cells, meta, n_boot=100)
    assert out["l1_sha256"] == digest(tmp_path / regime.L1_FILE)
    h = out["hypotheses"]
    assert h["H-R1"]["n"] == 6 * len(regime.quantity_names()[:-1])  # S_inf and every M_R
    assert h["H-R2"]["needed"] == 5
    assert out["verdict"] in ("REGIME-SUPPORTED", "REGIME-PARTIAL", "REGIME-NOT-SUPPORTED")
    for k in ("H-R1", "H-R2", "H-R3", "H-R4", "H-R5"):
        assert h[k]["status"] in ("met", "not met", "not comparable", "not measured")
    l1 = json.loads((tmp_path / regime.L1_FILE).read_text())
    l1["noise_floor_pp"] += 1
    (tmp_path / regime.L1_FILE).write_text(json.dumps(l1))
    with pytest.raises(PermissionError):
        regime.evaluate_gate(tmp_path, cells, meta)
    with pytest.raises(ValueError):
        regime.write_lock(tmp_path, regime.L1_FILE, {})  # a lock is written once


def test_hypotheses_on_known_values():
    keys = [regime.cell_key(*c) for c in regime.CELLS]
    l1 = {
        "noise_floor_pp": 1.0,
        "cells": {k: {"quantities": {"S_inf": {"point": 30.0}, "M": {"point": 5.0}}} for k in keys},
    }
    l0 = {"cells": {k: {"r_v": [0.1, 0.2, 0.3][i % 3]} for i, k in enumerate(keys)}}
    obs_m = {k: [9.0, 5.0, 1.0][i % 3] for i, k in enumerate(keys)}  # inverse to r_v within each task
    cells = {
        k: {
            "observed": {"S_inf": 30.0, "M": obs_m[k]},
            "label": "VTE-PAYS" if not k.endswith("T4") else "TIE",
            "predicted_label": "VTE-PAYS",
            "M_80": [obs_m[k] - 1, obs_m[k] + 1],
            "S_inf_draws": np.zeros(10),
        }
        for k in keys
    }
    rows = [{"inside": True}] * 4 + [{"inside": False}]
    h = regime.hypotheses(l0, l1, cells, rows)
    assert h["H-R1"]["status"] == "met"  # 4/5 = 0.80
    assert h["H-R2"]["agree"] == 4 and h["H-R2"]["status"] == "not met"  # 4 < 5
    assert h["H-R3"]["mae_pp"] == pytest.approx(16 / 12)  # M errors -4, 0, 4 per task; S_inf errors 0
    assert h["H-R4"]["mean_signed_error_pp"] == 0 and h["H-R4"]["status"] == "met"
    assert h["H-R5"]["spearman_rv_M"]["math"] == pytest.approx(-1.0)
    assert h["H-R5"]["claim_ii_T4_not_VTE_PAYS"] == "met"
    assert math.isfinite(h["H-R5"]["spearman_rv_M"]["all"])


def test_h_r4_ci_uses_gate_noise_only():
    """E7: the locked L1 point is fixed; the CI is the signed error minus the centred GATE draws."""
    keys = [regime.cell_key(*c) for c in regime.CELLS]
    l1 = {
        "noise_floor_pp": 1.0,
        "cells": {k: {"quantities": {"S_inf": {"point": 32.0}, "M": {"point": 5.0}}} for k in keys},
    }
    l0 = {"cells": {k: {"r_v": 0.1 * (i % 3 + 1)} for i, k in enumerate(keys)}}
    gate_draws = np.linspace(26.0, 34.0, 1001)  # mean 30, same draws in every cell
    cells = {
        k: {
            "observed": {"S_inf": 30.0, "M": 5.0},
            "label": "TIE",
            "predicted_label": "TIE",
            "M_80": [4, 6],
            "S_inf_draws": gate_draws,
        }
        for k in keys
    }
    h4 = regime.hypotheses(l0, l1, cells, [{"inside": True}])["H-R4"]
    assert h4["mean_signed_error_pp"] == pytest.approx(2.0)
    assert h4["ci95"] == pytest.approx([2.0 - 3.8, 2.0 + 3.8])  # 2.5/97.5 pct of the GATE spread +-4
    assert h4["status"] == "met"
    for c in cells.values():
        c["S_inf_draws"] = np.full(1001, 30.0)  # no GATE noise -> zero-width CI -> bias of 2 pp is "not met"
    assert regime.hypotheses(l0, l1, cells, [{"inside": True}])["H-R4"]["status"] == "not met"
