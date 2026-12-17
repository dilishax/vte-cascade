"""Offline verification and non-destructive reproduction helpers for ``vte study4``."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from ..deployment_feasibility.r3_sample import digest, read_json, write_json
from . import api, closeout, phase_a, phase_a_matrix, regime, run_gate

FROZEN_GATE_DIR = Path("results/study4/gate")
FROZEN_PHASE_A_DIR = Path("results/study4/phaseA")
DEFAULT_RUN_DIR = Path("runs/study4/gate")
DEFAULT_SPEC = Path("docs/study4/SPEC.md")
DEFAULT_TEACHERS = Path("configs/study4/teachers.json")
DEFAULT_WITHHELD = Path("preregistration/WITHHELD.md")
_WITHHELD_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")


def _parse_withheld_sha256(withheld_path: Path, target_rel: str) -> str | None:
    """Return the recorded 64-hex SHA-256 for ``target_rel`` from ``WITHHELD.md``, or ``None``."""
    if not withheld_path.is_file():
        return None
    for line in withheld_path.read_text(encoding="utf-8").splitlines():
        m = _WITHHELD_ROW_RE.match(line.strip())
        if m and m.group(1) == target_rel:
            return m.group(2).lower()
    return None


def _find_withheld_file(spec: Path) -> Path | None:
    """Locate ``preregistration/WITHHELD.md`` relative to ``spec``'s repo root or CWD."""
    candidates: list[Path] = []
    if len(spec.parts) >= 3 and spec.parent.name == "study4" and spec.parent.parent.name == "docs":
        candidates.append(spec.parent.parent.parent / DEFAULT_WITHHELD)
    candidates.append(DEFAULT_WITHHELD)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _compare_values(new, old, path: str = "", tol: float = 1e-12) -> list[tuple[str, str]]:
    """Recursive numeric/structural diff with NaN == NaN and float tolerance."""
    if isinstance(new, dict) and isinstance(old, dict):
        diffs = []
        for k in sorted(set(new) | set(old), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in new or k not in old:
                diffs.append((p, "missing in " + ("new" if k not in new else "old")))
            else:
                diffs.extend(_compare_values(new[k], old[k], p, tol=tol))
        return diffs
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [(path, f"length {len(new)} vs {len(old)}")]
        diffs = []
        for i, (a, b) in enumerate(zip(new, old)):
            diffs.extend(_compare_values(a, b, f"{path}[{i}]", tol=tol))
        return diffs
    if isinstance(new, bool) or isinstance(old, bool):
        return [] if (type(new) is type(old) and new == old) else [(path, f"{new!r} vs {old!r}")]
    if isinstance(new, (int, float)) and isinstance(old, (int, float)):
        a, b = float(new), float(old)
        if math.isnan(a) and math.isnan(b):
            return []
        if math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            return []
        return [(path, f"{new!r} vs {old!r}")]
    return [] if new == old else [(path, f"{new!r} vs {old!r}")]


def _compare_csv(new_path: Path, frozen_path: Path, tol: float = 1e-9) -> list[str]:
    """Compare two CSV files cell-by-cell (exact text or numeric within tolerance)."""
    with new_path.open(newline="") as fn, frozen_path.open(newline="") as fo:
        new_rows = list(csv.reader(fn))
        old_rows = list(csv.reader(fo))
    if len(new_rows) != len(old_rows):
        return [f"row count {len(new_rows)} vs {len(old_rows)}"]
    diffs = []
    for r_idx, (nr, orow) in enumerate(zip(new_rows, old_rows)):
        if len(nr) != len(orow):
            diffs.append(f"row {r_idx}: cols {len(nr)} vs {len(orow)}")
            continue
        for c_idx, (nv, ov) in enumerate(zip(nr, orow)):
            if nv == ov:
                continue
            try:
                nf, of = float(nv), float(ov)
                if (math.isnan(nf) and math.isnan(of)) or math.isclose(nf, of, rel_tol=tol, abs_tol=tol):
                    continue
            except ValueError:
                pass
            diffs.append(f"row {r_idx} col {c_idx}: {nv!r} vs {ov!r}")
            if len(diffs) >= 10:
                return diffs
    return diffs


def verify_locks(
    run: Path = DEFAULT_RUN_DIR,
    results_dir: Path = FROZEN_GATE_DIR,
    spec: Path = DEFAULT_SPEC,
    teachers: Path = DEFAULT_TEACHERS,
) -> tuple[bool, list[dict]]:
    """Verify Study 4 SHA-256 lock files, cross-file hash chains, .ots proofs, and untouched B1/B2 blocks."""
    rows: list[dict] = []
    summary_path = results_dir / "closeout_summary.json"
    summary_integrity = read_json(summary_path).get("integrity", {}) if summary_path.is_file() else {}

    def record(artifact: str, path: Path, expected: str | None, ots_required: bool, note: str = "") -> str | None:
        if not path.is_file():
            rows.append(
                {
                    "artifact": artifact,
                    "status": "FAIL",
                    "sha256": "MISSING",
                    "ots": "MISSING" if ots_required else "n/a",
                    "note": f"missing file: {path}",
                }
            )
            return None
        actual = digest(path)
        hash_ok = expected is None or actual == expected
        ots_path = Path(f"{path}.ots")
        ots_ok = (not ots_required) or ots_path.is_file()
        ok = hash_ok and ots_ok
        detail = note
        if not hash_ok:
            detail = f"hash mismatch (expected {expected[:12]}..., got {actual[:12]}...)"
        elif not ots_ok:
            detail = f"missing .ots proof: {ots_path}"
        rows.append(
            {
                "artifact": artifact,
                "status": "PASS" if ok else "FAIL",
                "sha256": actual[:16],
                "ots": "present" if ots_path.is_file() else ("MISSING" if ots_required else "n/a"),
                "note": detail,
            }
        )
        return actual

    # 1. Protocol SPEC & teachers config
    manifest_spec_sha = (
        read_json(run / "manifest.json").get("spec_sha256") if (run / "manifest.json").is_file() else None
    )
    expected_spec_sha = summary_integrity.get("spec_sha256") or manifest_spec_sha
    if spec.is_file():
        spec_sha = record(
            "docs/study4/SPEC.md",
            spec,
            expected_spec_sha,
            ots_required=True,
            note="frozen protocol",
        )
    else:
        withheld_path = _find_withheld_file(spec)
        withheld_sha = _parse_withheld_sha256(withheld_path, "docs/study4/SPEC.md") if withheld_path else None
        ots_path = Path(f"{spec}.ots")
        ots_present = ots_path.is_file()
        if (
            withheld_sha is not None
            and (expected_spec_sha is None or withheld_sha == expected_spec_sha)
            and ots_present
        ):
            rows.append(
                {
                    "artifact": "docs/study4/SPEC.md",
                    "status": "WITHHELD",
                    "sha256": withheld_sha[:16],
                    "ots": "present",
                    "note": "double-blind withheld; SHA-256 recorded in preregistration/WITHHELD.md",
                }
            )
            spec_sha = withheld_sha
        else:
            if withheld_sha is None:
                detail = f"missing file: {spec} (and not recorded in preregistration/WITHHELD.md)"
            elif expected_spec_sha is not None and withheld_sha != expected_spec_sha:
                detail = (
                    f"WITHHELD.md hash mismatch (expected {expected_spec_sha[:12]}..., got {withheld_sha[:12]}...)"
                )
            else:
                detail = f"missing .ots proof: {ots_path}"
            rows.append(
                {
                    "artifact": "docs/study4/SPEC.md",
                    "status": "FAIL",
                    "sha256": withheld_sha[:16] if withheld_sha else "MISSING",
                    "ots": "present" if ots_present else "MISSING",
                    "note": detail,
                }
            )
            spec_sha = None
    record(
        "configs/study4/teachers.json",
        teachers,
        summary_integrity.get("teachers_sha256"),
        ots_required=True,
        note="pinned endpoints",
    )

    # 2. Run-level locks (manifest, L0, L1)
    def lock_expected(name: str, fallback_key: str) -> str | None:
        lock_file = run / name.replace(".json", "-lock.json")
        if lock_file.is_file():
            return read_json(lock_file)["sha256"]
        return summary_integrity.get(fallback_key)

    manifest_sha = record(
        "runs/study4/gate/manifest.json",
        run / "manifest.json",
        lock_expected("manifest.json", "manifest_sha256"),
        ots_required=True,
        note="matches manifest-lock.json" if (run / "manifest-lock.json").is_file() else "no local lock file",
    )
    l0_sha = record(
        "runs/study4/gate/predictions_L0.json",
        run / regime.L0_FILE,
        lock_expected(regime.L0_FILE, "l0_sha256"),
        ots_required=True,
        note="matches predictions_L0-lock.json"
        if (run / regime.L0_FILE.replace(".json", "-lock.json")).is_file()
        else "no local lock file",
    )
    l1_sha = record(
        "runs/study4/gate/predictions_L1.json",
        run / regime.L1_FILE,
        lock_expected(regime.L1_FILE, "l1_sha256"),
        ots_required=True,
        note="matches predictions_L1-lock.json"
        if (run / regime.L1_FILE.replace(".json", "-lock.json")).is_file()
        else "no local lock file",
    )

    # Cross-check L1 -> L0 hash link
    if (run / regime.L1_FILE).is_file() and l0_sha is not None:
        l1_data = read_json(run / regime.L1_FILE)
        link_ok = l1_data.get("predictions_L0_sha256") == l0_sha
        rows.append(
            {
                "artifact": "chain: L1 -> L0",
                "status": "PASS" if link_ok else "FAIL",
                "sha256": str(l1_data.get("predictions_L0_sha256", ""))[:16],
                "ots": "n/a",
                "note": "L1 links L0 SHA-256" if link_ok else "L1 predictions_L0_sha256 mismatch",
            }
        )

    # 3. Frozen evaluation & latency outputs
    eval_path = results_dir / "evaluation.json"
    eval_sha = record(
        "results/study4/gate/evaluation.json",
        eval_path,
        None,
        ots_required=True,
        note="frozen gate evaluation",
    )
    if eval_sha is not None and l1_sha is not None:
        ev_data = read_json(eval_path)
        ev_link_ok = ev_data.get("l1_sha256") == l1_sha
        rows.append(
            {
                "artifact": "chain: evaluation -> L1",
                "status": "PASS" if ev_link_ok else "FAIL",
                "sha256": str(ev_data.get("l1_sha256", ""))[:16],
                "ots": "n/a",
                "note": "evaluation links L1 SHA-256" if ev_link_ok else "evaluation l1_sha256 mismatch",
            }
        )

    record(
        "results/study4/gate/api_latency.csv",
        results_dir / "api_latency.csv",
        None,
        ots_required=False,
        note="frozen descriptive latency table",
    )

    # 4. Reserved confirmation blocks B1/B2 untouched check (existence-only, never read)
    b12_drafts = any((run / "drafts" / t / b).exists() for t in regime.TASKS for b in regime.RESERVED_BLOCKS)
    api_dir = run / "api"
    b12_api = [p.name for p in api_dir.rglob("*") if any(b in p.name for b in ("b1", "b2"))] if api_dir.is_dir() else []
    b12_ok = (not b12_drafts) and (len(b12_api) == 0)
    rows.append(
        {
            "artifact": "reserved blocks B1/B2",
            "status": "PASS" if b12_ok else "FAIL",
            "sha256": "untouched" if b12_ok else "PRESENT",
            "ots": "n/a",
            "note": "no B1/B2 drafts or API caches" if b12_ok else f"unexpected B1/B2 files: {b12_api}",
        }
    )

    # Cross-check manifest against SPEC if present in manifest
    if manifest_sha is not None and spec_sha is not None:
        man_data = read_json(run / "manifest.json")
        if "spec_sha256" in man_data:
            spec_link_ok = man_data["spec_sha256"] == spec_sha
            rows.append(
                {
                    "artifact": "chain: manifest -> SPEC",
                    "status": "PASS" if spec_link_ok else "FAIL",
                    "sha256": str(man_data["spec_sha256"])[:16],
                    "ots": "n/a",
                    "note": "manifest links SPEC SHA-256" if spec_link_ok else "manifest spec_sha256 mismatch",
                }
            )

    all_ok = all(r["status"] in ("PASS", "WITHHELD") for r in rows)
    return all_ok, rows


def format_lock_table(rows: list[dict]) -> str:
    """Format lock verification rows as a clean plain-text table."""
    headers = ("Artifact", "Status", "SHA-256 (prefix)", "OTS", "Detail")
    widths = [
        max(len(headers[0]), *(len(r["artifact"]) for r in rows)),
        max(len(headers[1]), *(len(r["status"]) for r in rows)),
        max(len(headers[2]), *(len(r["sha256"]) for r in rows)),
        max(len(headers[3]), *(len(r["ots"]) for r in rows)),
    ]
    fmt = f"{{:<{widths[0]}}}  {{:<{widths[1]}}}  {{:<{widths[2]}}}  {{:<{widths[3]}}}  {{}}"
    lines = [
        fmt.format(*headers),
        fmt.format(*("-" * w for w in widths), "-" * 24),
    ]
    for r in rows:
        lines.append(fmt.format(r["artifact"], r["status"], r["sha256"], r["ots"], r["note"]))
    passed = sum(1 for r in rows if r["status"] in ("PASS", "WITHHELD"))
    lines.append(f"Summary: {passed}/{len(rows)} checks PASSED")
    return "\n".join(lines)


def _guard_not_frozen(out: Path, frozen_dir: Path, label: str) -> None:
    if out.resolve() == frozen_dir.resolve():
        raise SystemExit(
            f"Refusing to write into frozen {label} directory ({frozen_dir}); pass a separate --out directory."
        )


def run_closeout(
    run: Path = DEFAULT_RUN_DIR,
    out: Path = Path("results_reproduced/study4/gate"),
    frozen_eval: Path = FROZEN_GATE_DIR / "evaluation.json",
    compare_frozen: Path | None = None,
) -> dict:
    """Run Study 4 offline CPU closeout into ``out`` without altering frozen artifacts."""
    _guard_not_frozen(out, FROZEN_GATE_DIR, "Study 4 gate")
    if not frozen_eval.is_file():
        raise SystemExit(f"Missing frozen evaluation file: {frozen_eval}")

    out.mkdir(parents=True, exist_ok=True)
    cfg = api.load_config()
    l1 = regime.require_lock(run, regime.L1_FILE)
    ev = read_json(frozen_eval)

    integrity = closeout.verify_integrity(run, frozen_eval.parent)
    if not (integrity["l1_matches_evaluation"] and integrity["l1_links_l0"]):
        raise SystemExit("Study 4 lock hash mismatch")
    if not integrity["b1_b2_untouched"]:
        raise SystemExit("Reserved confirmation blocks B1/B2 must remain untouched")
    if integrity["total_bad_provider"] != 0:
        raise SystemExit("Unexpected provider fallback found in API cache")

    old_test_log = closeout.TEST_LOG
    closeout.TEST_LOG = out / "test_loads.log"
    try:
        gate_cells, rt_cells, raw = closeout._load_gate_and_rt_cells(run, cfg, l1)
        cohort = closeout.compute_cohort(gate_cells, raw)
        closeout.write_csv(out / "cohort.csv", cohort)

        joint_oos_rows, joint_summary = closeout.compute_diagnostics_joint_oos(gate_cells, rt_cells, l1, ev)
        closeout.write_csv(out / "diagnostics_joint_oos.csv", joint_oos_rows)

        regex_rows = closeout.compute_regex_t4_diagnostic(gate_cells, raw)
        closeout.write_csv(out / "diagnostics_regex_t4.csv", regex_rows)

        s_trunc_rows = closeout.compute_s_truncation_diagnostic(raw)
        closeout.write_csv(out / "diagnostics_s_truncation.csv", s_trunc_rows)

        rs_rows = closeout.compute_rs_sensitivity(gate_cells)
        closeout.write_csv(out / "diagnostics_sensitivity_rs.csv", rs_rows)

        horizons = closeout.compute_traffic_horizons(gate_cells, ev)
        closeout.write_csv(out / "traffic_horizons.csv", horizons)

        gsm8k_rows = closeout.compute_gsm8k_contamination()
        closeout.write_csv(out / "gsm8k_contamination_check.csv", gsm8k_rows)

        full_matrix, s4_matrix = closeout.build_full_rival_matrix(gate_cells, l1, ev)
        closeout.write_csv(out / "rival_matrix_full.csv", full_matrix)

        combined_map = closeout.build_combined_regime_map(gate_cells, l1, ev, out / "regime_map_all.png")
    finally:
        closeout.TEST_LOG = old_test_log

    summary = {
        "integrity": integrity,
        "verdict": ev["verdict"],
        "hypotheses": ev["hypotheses"],
        "selection": ev["selection"],
        "cohort": cohort,
        "joint_oos_summary": joint_summary,
        "joint_oos": joint_oos_rows,
        "regex_t4": regex_rows,
        "s_truncation": s_trunc_rows,
        "rs_sensitivity": rs_rows,
        "traffic_horizons": horizons,
        "gsm8k_contamination": gsm8k_rows,
        "n_rival_matrix_rows": len(full_matrix),
        "n_study4_matrix_rows": len(s4_matrix),
        "n_regime_map_rows": len(combined_map),
    }
    (out / "closeout_summary.json").write_text(json.dumps(closeout.jsonable(summary), indent=2, sort_keys=True) + "\n")

    comparison = None
    if compare_frozen is not None:
        comparison = compare_closeout_against_frozen(out, compare_frozen)
        if not comparison["ok"]:
            raise SystemExit(f"Frozen closeout comparison failed: {comparison['mismatches']}")

    return {
        "out": str(out),
        "verdict": ev["verdict"],
        "joint_summary": joint_summary,
        "matrix_rows": len(full_matrix),
        "regime_map_rows": len(combined_map),
        "compare_frozen": comparison,
    }


def compare_closeout_against_frozen(new_dir: Path, frozen_dir: Path) -> dict:
    """Assert numeric equivalence between reproduced closeout outputs and frozen ``results/study4/gate``."""
    csv_files = [
        "cohort.csv",
        "diagnostics_joint_oos.csv",
        "diagnostics_regex_t4.csv",
        "diagnostics_s_truncation.csv",
        "diagnostics_sensitivity_rs.csv",
        "traffic_horizons.csv",
        "gsm8k_contamination_check.csv",
        "rival_matrix_full.csv",
        "regime_map_all.csv",
    ]
    mismatches: dict[str, list] = {}
    for name in csv_files:
        diffs = _compare_csv(new_dir / name, frozen_dir / name)
        if diffs:
            mismatches[name] = diffs
    new_sum = read_json(new_dir / "closeout_summary.json")
    old_sum = read_json(frozen_dir / "closeout_summary.json")
    # Block timestamps come from file mtimes only when JSONL records lack explicit ts; compare all scientific fields.
    new_cmp = {k: v for k, v in new_sum.items() if k != "integrity"}
    old_cmp = {k: v for k, v in old_sum.items() if k != "integrity"}
    json_diffs = _compare_values(new_cmp, old_cmp)
    for key in (
        "spec_sha256",
        "teachers_sha256",
        "manifest_sha256",
        "l0_sha256",
        "l1_sha256",
        "l1_matches_evaluation",
        "l1_links_l0",
        "n_cells",
        "b1_b2_untouched",
        "total_api_records",
        "total_bad_provider",
    ):
        if new_sum["integrity"].get(key) != old_sum["integrity"].get(key):
            got, exp = new_sum["integrity"].get(key), old_sum["integrity"].get(key)
            json_diffs.append((f"integrity.{key}", f"{got!r} vs {exp!r}"))
    if json_diffs:
        mismatches["closeout_summary.json"] = json_diffs[:10]
    return {"ok": len(mismatches) == 0, "checked_csv": len(csv_files), "mismatches": mismatches}


def run_phase_a(out: Path = Path("results_reproduced/study4/phaseA"), a1_only: bool = False) -> dict:
    """Run Study 4 offline Phase A diagnostics into ``out`` without altering frozen Phase A outputs."""
    _guard_not_frozen(out, FROZEN_PHASE_A_DIR, "Study 4 Phase A")
    out.mkdir(parents=True, exist_ok=True)
    old_a_out, old_a_log, old_m_out = phase_a.OUT, phase_a.TEST_LOG, phase_a_matrix.OUT
    phase_a.OUT = out
    phase_a.TEST_LOG = out / "test_loads.log"
    phase_a_matrix.OUT = out
    try:
        if a1_only and not (out / "a1_a2.json").exists() and (FROZEN_PHASE_A_DIR / "a1_a2.json").is_file():
            (out / "a1_a2.json").write_bytes((FROZEN_PHASE_A_DIR / "a1_a2.json").read_bytes())
        phase_a.main(a1_only=a1_only)
        if not a1_only:
            phase_a_matrix.main()
    finally:
        phase_a.OUT, phase_a.TEST_LOG, phase_a_matrix.OUT = old_a_out, old_a_log, old_m_out
    return {"out": str(out), "a1_only": a1_only}


def run_evaluate(
    run: Path = DEFAULT_RUN_DIR,
    out: Path = Path("results_reproduced/study4/gate_eval"),
    compare_frozen: Path | None = None,
) -> dict:
    """Run read-only offline evaluation of ``runs/study4/gate`` into ``out`` (never touches frozen results)."""
    _guard_not_frozen(out, FROZEN_GATE_DIR, "Study 4 gate")
    config = api.load_config()
    regime.require_lock(run, "manifest.json")
    regime.require_lock(run, regime.L0_FILE)
    l1 = regime.require_lock(run, regime.L1_FILE)
    probe = read_json(run / "probe.json")
    gate_cells, meta = {}, {}
    for key in l1["cells"]:
        task, teacher = key.split("|")
        routers = {k: run_gate.frozen_router(run, task, teacher, k, l1["router_models_sha256"]) for k in ("P3", "P4")}
        gate_cells[key] = run_gate.cell_of(run, config, teacher, task, "gate", routers)
        meta[key] = {"probe_passed": probe["endpoints"][teacher] != "dropped"}
    res = regime.evaluate_gate(run, gate_cells, meta)
    out.mkdir(parents=True, exist_ok=True)
    eval_obj = json.loads(json.dumps(res, default=float))
    write_json(out / "evaluation.json", eval_obj)
    with open(out / "api_latency.csv", "w") as f:
        f.write("cell,method,median_s,p90_s,n\n")
        for key, c in res["cells"].items():
            for m, v in c["api_latency_s"].items():
                v = v or {"median": "", "p90": "", "n": ""}
                f.write(f"{key},{m},{v['median']},{v['p90']},{v['n']}\n")

    comparison = None
    if compare_frozen is not None:
        frozen_eval_path = compare_frozen / "evaluation.json" if compare_frozen.is_dir() else compare_frozen
        old_ev = read_json(frozen_eval_path)
        diffs = _compare_values(eval_obj, old_ev)
        comparison = {"ok": len(diffs) == 0, "mismatches": diffs[:10]}
        if not comparison["ok"]:
            raise SystemExit(f"Frozen evaluation comparison failed: {diffs[:10]}")

    return {
        "out": str(out),
        "verdict": eval_obj["verdict"],
        "hypotheses": {k: v["status"] for k, v in eval_obj["hypotheses"].items()},
        "compare_frozen": comparison,
    }
