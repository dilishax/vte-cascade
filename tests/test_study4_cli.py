"""Unit tests for the ``vte study4`` CLI subcommands and structured stderr logging."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from vte_cascade.cli import build_parser, main
from vte_cascade.logging_utils import configure_logging, stage_timer
from vte_cascade.study4.cli_ops import FROZEN_GATE_DIR, FROZEN_PHASE_A_DIR, verify_locks


def _write_locked(path: Path, payload: dict, *, ots: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2).encode("utf-8")
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    lock = path.with_name(path.name.replace(".json", "-lock.json"))
    lock.write_text(json.dumps({"sha256": sha}) + "\n")
    if ots:
        Path(f"{path}.ots").write_bytes(b"ots-fixture")
    return sha


def _make_locked_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    spec = tmp_path / "SPEC.md"
    spec.write_text("# Frozen SPEC fixture\n")
    Path(f"{spec}.ots").write_bytes(b"ots")
    spec_sha = hashlib.sha256(spec.read_bytes()).hexdigest()

    teachers = tmp_path / "teachers.json"
    teachers.write_text('{"teachers": {}}\n')
    Path(f"{teachers}.ots").write_bytes(b"ots")

    run = tmp_path / "run"
    _write_locked(run / "manifest.json", {"spec_sha256": spec_sha})
    l0_sha = _write_locked(run / "predictions_L0.json", {"cells": {}})
    l1_sha = _write_locked(run / "predictions_L1.json", {"predictions_L0_sha256": l0_sha, "cells": {}})

    results = tmp_path / "results"
    results.mkdir()
    ev = results / "evaluation.json"
    ev.write_text(json.dumps({"l1_sha256": l1_sha, "verdict": "REGIME-SUPPORTED"}) + "\n")
    Path(f"{ev}.ots").write_bytes(b"ots")
    (results / "api_latency.csv").write_text("cell,method,median_s,p90_s,n\n")
    return run, results, spec, teachers


def test_study4_help_exposes_expected_subcommands(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["study4", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for sub in ("verify-locks", "closeout", "phase-a", "evaluate"):
        assert sub in out


def test_verify_locks_passes_on_valid_chain_and_fails_on_tamper(tmp_path, capsys):
    run, results, spec, teachers = _make_locked_fixture(tmp_path)
    ok, rows = verify_locks(run, results, spec, teachers)
    assert ok and all(r["status"] == "PASS" for r in rows)

    # CLI run with -v logs START/DONE to stderr while keeping stdout table clean.
    main(
        [
            "-v",
            "study4",
            "verify-locks",
            "--run",
            str(run),
            "--results",
            str(results),
            "--spec",
            str(spec),
            "--teachers",
            str(teachers),
        ]
    )
    cap = capsys.readouterr()
    assert "Summary:" in cap.out and "PASSED" in cap.out
    assert "vte.study4.verify-locks" in cap.err and "START" in cap.err and "DONE" in cap.err

    # Quiet flag suppresses INFO banners on stderr.
    main(
        [
            "-q",
            "study4",
            "verify-locks",
            "--run",
            str(run),
            "--results",
            str(results),
            "--spec",
            str(spec),
            "--teachers",
            str(teachers),
        ]
    )
    cap_q = capsys.readouterr()
    assert "Summary:" in cap_q.out
    assert cap_q.err == ""

    # Tampering with predictions_L0.json breaks both lock check and L1 -> L0 chain.
    (run / "predictions_L0.json").write_text('{"cells": {"tampered": true}}\n')
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "-q",
                "study4",
                "verify-locks",
                "--run",
                str(run),
                "--results",
                str(results),
                "--spec",
                str(spec),
                "--teachers",
                str(teachers),
            ]
        )
    assert exc.value.code == 1
    assert "FAIL" in capsys.readouterr().out


def test_non_destructive_guards_refuse_frozen_directories():
    with pytest.raises(SystemExit, match="Refusing to write into frozen"):
        main(["-q", "study4", "closeout", "--out", str(FROZEN_GATE_DIR)])
    with pytest.raises(SystemExit, match="Refusing to write into frozen"):
        main(["-q", "study4", "evaluate", "--out", str(FROZEN_GATE_DIR)])
    with pytest.raises(SystemExit, match="Refusing to write into frozen"):
        main(["-q", "study4", "phase-a", "--out", str(FROZEN_PHASE_A_DIR)])


def test_verify_locks_accepts_withheld_spec_and_rejects_tampered_or_missing(tmp_path):
    # Layout matching anonymous export root: docs/study4/SPEC.md (removed) + preregistration/WITHHELD.md
    spec_dir = tmp_path / "docs" / "study4"
    spec_dir.mkdir(parents=True)
    spec = spec_dir / "SPEC.md"
    spec.write_text("# Frozen SPEC fixture\n")
    Path(f"{spec}.ots").write_bytes(b"ots")
    spec_sha = hashlib.sha256(spec.read_bytes()).hexdigest()

    teachers = tmp_path / "configs" / "study4" / "teachers.json"
    teachers.parent.mkdir(parents=True)
    teachers.write_text('{"teachers": {}}\n')
    Path(f"{teachers}.ots").write_bytes(b"ots")

    run = tmp_path / "runs" / "study4" / "gate"
    _write_locked(run / "manifest.json", {"spec_sha256": spec_sha})
    l0_sha = _write_locked(run / "predictions_L0.json", {"cells": {}})
    l1_sha = _write_locked(run / "predictions_L1.json", {"predictions_L0_sha256": l0_sha, "cells": {}})

    results = tmp_path / "results" / "study4" / "gate"
    results.mkdir(parents=True)
    ev = results / "evaluation.json"
    ev.write_text(json.dumps({"l1_sha256": l1_sha, "verdict": "REGIME-SUPPORTED"}) + "\n")
    Path(f"{ev}.ots").write_bytes(b"ots")
    (results / "api_latency.csv").write_text("cell,method,median_s,p90_s,n\n")
    (results / "closeout_summary.json").write_text(json.dumps({"integrity": {"spec_sha256": spec_sha}}) + "\n")

    # Remove SPEC.md and write valid preregistration/WITHHELD.md -> PASS with WITHHELD status.
    spec.unlink()
    withheld = tmp_path / "preregistration" / "WITHHELD.md"
    withheld.parent.mkdir(parents=True)
    withheld.write_text(
        "# Withheld\n\n| File | SHA-256 | Reason |\n|---|---|---|\n"
        f"| `docs/study4/SPEC.md` | `{spec_sha}` | double-blind |\n"
    )
    ok, rows = verify_locks(run, results, spec, teachers)
    assert ok
    spec_row = next(r for r in rows if r["artifact"] == "docs/study4/SPEC.md")
    assert spec_row["status"] == "WITHHELD"
    assert spec_row["note"] == "SHA-256 recorded in preregistration/WITHHELD.md"

    # Tampered hash in WITHHELD.md -> FAIL.
    withheld.write_text(f"| `docs/study4/SPEC.md` | `{'0' * 64}` | tampered |\n")
    ok_bad, rows_bad = verify_locks(run, results, spec, teachers)
    assert not ok_bad
    assert next(r for r in rows_bad if r["artifact"] == "docs/study4/SPEC.md")["status"] == "FAIL"

    # Missing WITHHELD.md -> FAIL.
    withheld.unlink()
    ok_missing, rows_missing = verify_locks(run, results, spec, teachers)
    assert not ok_missing
    assert next(r for r in rows_missing if r["artifact"] == "docs/study4/SPEC.md")["status"] == "FAIL"


def test_stage_timer_system_exit_logging(capsys):
    configure_logging(verbose=False, quiet=False)

    with pytest.raises(SystemExit) as exc0:
        with stage_timer("frozen.verify", "checking archives"):
            raise SystemExit(0)
    assert exc0.value.code == 0
    err0 = capsys.readouterr().err
    assert "DONE frozen.verify in" in err0
    assert "[ERROR]" not in err0
    assert "FAILED" not in err0

    with pytest.raises(SystemExit) as exc1:
        with stage_timer("frozen.verify", "checking archives"):
            raise SystemExit(1)
    assert exc1.value.code == 1
    err1 = capsys.readouterr().err
    assert "[ERROR]" in err1
    assert "FAILED frozen.verify after" in err1
    assert "(exit=1)" in err1


