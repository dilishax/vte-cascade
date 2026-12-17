"""Unit tests for Study 4 closeout helpers (synthetic only; no network, no live data)."""

import hashlib

import pytest

from vte_cascade.study4.closeout import parse_loose_mmlu, resolve_spec_sha256, traffic_horizons


def test_resolve_spec_sha256_reads_file_or_withheld_fallback(tmp_path):
    spec = tmp_path / "docs" / "study4" / "SPEC.md"
    spec.parent.mkdir(parents=True)
    spec.write_text("# fixture\n", encoding="utf-8")
    expected = hashlib.sha256(spec.read_bytes()).hexdigest()
    assert resolve_spec_sha256(spec) == expected

    spec.unlink()
    withheld = tmp_path / "preregistration" / "WITHHELD.md"
    withheld.parent.mkdir(parents=True)
    withheld.write_text(f"| `docs/study4/SPEC.md` | `{expected}` | omitted |\n", encoding="utf-8")
    assert resolve_spec_sha256(spec) == expected


def test_parse_loose_mmlu_handles_markdown_bold_and_boxed():
    assert parse_loose_mmlu("The answer is **(H)**.", 10) == "H"
    assert parse_loose_mmlu("Final answer: answer is *(D)*", 10) == "D"
    assert parse_loose_mmlu(r"$$\boxed{C}$$", 10) == "C"
    assert parse_loose_mmlu("The answer is (I).", 4) is None  # out of range for 4 options
    assert parse_loose_mmlu("No answer here.", 10) is None


def test_traffic_horizons_exact_formulas():
    # S_inf = 25%, setup_ratio = 350 -> net(2000) = 25 - 100*350/2000 = 7.5%
    # N_BE = 100*350 / 25 = 1400; N_15pct = 100*350 / (25 - 15) = 3500
    h = traffic_horizons(25.0, 350.0)
    assert h["net2000_pct"] == pytest.approx(7.5)
    assert h["N_BE"] == pytest.approx(1400.0)
    assert h["N_15pct"] == pytest.approx(3500.0)

    # S_inf <= 15% -> N_15pct is unreachable (None), N_BE still finite if S_inf > 0
    h_mid = traffic_horizons(10.0, 300.0)
    assert h_mid["N_BE"] == pytest.approx(3000.0)
    assert h_mid["N_15pct"] is None

    # S_inf <= 0 -> both N_BE and N_15pct unreachable
    h_neg = traffic_horizons(-5.0, 300.0)
    assert h_neg["N_BE"] is None and h_neg["N_15pct"] is None
