"""Study 4 B3 draft files: receipt and order checks, local cost keys, reserved blocks refused (CPU, no model)."""

import numpy as np
import pytest
from test_study4_regime import manifest_run

from vte_cascade.deployment_feasibility.r3_sample import digest, write_json
from vte_cascade.study4 import local, regime


def fake_drafts(run, block="gate"):
    dest = local.block_dir(run, "math", block)
    dest.mkdir(parents=True)
    (run / "drafts" / "env_C1.json").write_text("{}\n")
    p = dest / "0000.npz"
    np.savez(
        p,
        ids=np.array([block]),
        text=np.array(["so \\boxed{4}"]),
        trunc=np.array([False]),
        n_tokens=np.array([5]),
        S=np.zeros((1, 6)),
        self_lo=np.array([1.5]),
        H=np.zeros((1, 8), np.float32),
        seconds=np.array([3.6, 0.36, 0.036]),
    )
    write_json(
        dest / "receipt.json", {"manifest_sha256": digest(run / "manifest.json"), "n": 1, "files": {p.name: digest(p)}}
    )
    return p


def test_load_drafts_checks_receipt_and_parses(tmp_path):
    run = manifest_run(tmp_path)
    p = fake_drafts(run)
    d = local.load_drafts(run, "math", "gate")
    assert d["answer"] == ["4"] and d["seconds_per_q"] == {"greedy": 3.6, "tf": 0.36, "hidden": 0.036}
    usd = local.local_usd(d["seconds_per_q"])
    assert usd["s"] == pytest.approx(3.6 * 0.09 / 3600) and usd["s16"] == usd["self"]
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(ValueError):
        local.load_drafts(run, "math", "gate")


def test_reserved_blocks_cannot_be_drafted(tmp_path):
    run = manifest_run(tmp_path)
    assert set(local.BLOCKS) == set(regime.DEV_BLOCKS)
    for block in regime.RESERVED_BLOCKS:
        with pytest.raises(PermissionError):
            local.run_block(None, run, "math", block)


def test_selftest_run_is_readable_and_has_no_reserved_blocks(tmp_path):
    run = tmp_path / "selftest"
    local.make_selftest_run(run)
    for task in regime.TASKS:
        for block in local.BLOCKS:
            rows = regime.load_block(run, task, block)
            assert len(rows) == 4 and all(r["id"].startswith("selftest-") for r in rows)
            assert all("gold" not in r and "answer" not in r for r in rows)
    assert not any(b in p.name for p in (run / "inputs").iterdir() for b in regime.RESERVED_BLOCKS)
    before = (run / "manifest.json").read_bytes()
    local.make_selftest_run(run)  # idempotent: a second call keeps the manifest
    assert (run / "manifest.json").read_bytes() == before
