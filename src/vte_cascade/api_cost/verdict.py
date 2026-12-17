"""Pre-registered hypotheses H1-H4 and the automatic verdict (Study 2 SPEC Section 9, frozen).

Every rule of SPEC 9.1 / 9.3 is a pure function here; the Study 2 analysis uses the same functions.
"""

from __future__ import annotations

import datetime
import glob
import json
import os

import numpy as np

from ..core.formatting import ci, f3

DATASETS = ("gsm8k", "math", "triviaqa")


# ---------------------------------------------------------------- SPEC 9.1
def h1_api_cost(per_setting: dict) -> dict:
    """H1 Study 2: V5 - max(P3, P6) AUROC point > 0 in >= 9 of 12 settings and CI above 0 in >= 6.

    ``per_setting``: {setting: {"point", "lo", "c10_ok"} or None (missing)}. Settings excluded by
    C10 or missing do not pass.
    """
    good = [v for v in per_setting.values() if v and v["c10_ok"]]
    n_point = sum(v["point"] > 0 for v in good)
    n_ci = sum(v["lo"] > 0 for v in good)
    return {"point_gt0": n_point, "ci_gt0": n_ci, "n_settings": len(per_setting), "pass": n_point >= 9 and n_ci >= 6}


def h1(h1_a_pass: bool, h1_c: dict) -> bool:
    """H1 = round 2 and Study 2 both pass."""
    return bool(h1_a_pass and h1_c["pass"])


def h2(cells: list[dict]) -> dict:
    """H2: re-split violation <= 0.13 in >= 90% of all (setting x epsilon x n_cal) cells and no cell > 0.20."""
    v = [c["violation"] for c in cells]
    if not v:
        return {"n_cells": 0, "share_le_0.13": float("nan"), "max": float("nan"), "pass": False}
    share = float(np.mean([x <= 0.13 for x in v]))
    return {"n_cells": len(v), "share_le_0.13": share, "max": float(max(v)), "pass": share >= 0.90 and max(v) <= 0.20}


def h3a_setting(diff_ci, c10_ok: bool) -> bool:
    """P2 - P1 mean cost (with local cost) on TEST has its paired 95% CI entirely below 0.
    A C10-excluded setting does not pass."""
    return bool(c10_ok and diff_ci is not None and np.isfinite(diff_ci[2]) and diff_ci[2] < 0)


def h3a(per_dataset: dict) -> dict:
    """H3a: passes for L1 on >= 2 of the 3 datasets."""
    n = sum(bool(v) for v in per_dataset.values())
    return {"n_pass": n, "pass": n >= 2}


def h3b(per_dataset: dict) -> dict:
    """H3b: P2 or P8 on the cost-accuracy Pareto frontier for L1 on >= 2 of 3 datasets.

    ``per_dataset``: {dataset: {"P2_frontier", "P8_frontier"}}.
    """
    ok = {ds: bool(v.get("P2_frontier") or v.get("P8_frontier")) for ds, v in per_dataset.items()}
    return {"per_ds": ok, "pass": sum(ok.values()) >= 2}


def h4(in_sample: list[dict], l5: list[dict], gpu_pass: bool, l5_expected: int = 3) -> dict:
    """H4 regime model.

    ``in_sample`` / ``l5``: lists of {"m", "sign_correct"} (missing settings omitted). A setting is
    scored only if |m| >= 0.05. In-sample: >= 80% of scored signs correct and >= 4 scored settings
    (else NOT EVALUABLE = FAIL). L5: all expected settings present and at most one scored sign error.
    GPU: the predicted winner of M5 vs M3 is correct.
    """
    scored = [x for x in in_sample if abs(x["m"]) >= 0.05]
    correct = sum(x["sign_correct"] for x in scored)
    scored_l5 = [x for x in l5 if abs(x["m"]) >= 0.05]
    errors_l5 = sum(not x["sign_correct"] for x in scored_l5)
    evaluable = len(scored) >= 4
    in_sample_pass = evaluable and correct / len(scored) >= 0.80
    l5_pass = len(l5) == l5_expected and errors_l5 <= 1
    return {
        "in_sample_scorable": len(scored),
        "in_sample_correct": correct,
        "evaluable": evaluable,
        "in_sample_pass": in_sample_pass,
        "L5_settings": len(l5),
        "L5_scorable": len(scored_l5),
        "L5_sign_errors": errors_l5,
        "L5_pass": l5_pass,
        "GPU_pass": bool(gpu_pass),
        "pass": bool(in_sample_pass and l5_pass and gpu_pass),
    }


# ---------------------------------------------------------------- SPEC 9.3
def verdict(flags: dict) -> tuple[str, str]:
    """Verdict from the flags ``invalid``, ``H1``, ``H2``, ``H3a``, ``H4`` and ``fail_L1_L2``
    (H3a fails for L1 AND L2 on all datasets).

    Precedence INVALID > CHANGE-METHOD > CONTINUE > CONTINUE-REFRAMED. Row added 2026-11-12 (before
    any non-smoke run): H1 passes, H2 fails and exactly one of H3a/H4 fails -> CHANGE-METHOD if H3a
    fails, else CONTINUE-REFRAMED with Claims 2 and 3 rewritten.
    """
    if flags["invalid"]:
        return "INVALID", "a validity check that defines INVALID failed (SPEC 6)"
    if not flags["H1"]:
        return "CHANGE-METHOD", "H1 failed (SPEC 9.3)"
    if not flags["H3a"] and not flags["H4"]:
        return "CHANGE-METHOD", "both H3a and H4 failed (SPEC 9.3)"
    if flags["fail_L1_L2"]:
        return "CHANGE-METHOD", "H3a fails for L1 AND L2 on all datasets (SPEC 9.3)"
    if flags["H2"] and flags["H3a"] and flags["H4"]:
        return "CONTINUE", "H1, H2, H3a and H4 passed (SPEC 9.3)"
    if flags["H2"]:
        failed = "H3a" if not flags["H3a"] else "H4"
        return "CONTINUE-REFRAMED", f"H1 and H2 passed and exactly one of H3a/H4 failed ({failed}) (SPEC 9.3)"
    if flags["H3a"] and flags["H4"]:
        return "CONTINUE-REFRAMED", "only H2 failed: CONTINUE-REFRAMED with Claim 2 removed (SPEC 9.3)"
    if flags["H3a"]:
        return (
            "CONTINUE-REFRAMED",
            "H1 passed, H2 and H4 failed: CONTINUE-REFRAMED with Claims 2 and 3 rewritten (SPEC 9.3)",
        )
    return "CHANGE-METHOD", "H1 passed, H2 and H3a failed (SPEC 9.3)"


MEANING = {
    "H1": "H1 FAIL → Claim 1 is not supported (the signal is not general). Claims 2–3 cannot rescue the method.",
    "H2": "H2 FAIL → first look for a bug; if none, Claim 2 is dropped (the label-free guarantee is not reliable).",
    "H3a": "H3a FAIL → the method does not pay even in its best regime; Claim 3 can only be a negative finding.",
    "H3b": (
        "H3b FAIL → a cheaper rival (most likely SC-5) does as well; the paper must present VtE as one option on the"
        " map, not the best method."
    ),
    "H4": (
        'H4 FAIL → the regime model does not predict; Claim 3 is dropped. Not passing H4 is NOT "Claim 3 holds as a'
        ' pure finding".'
    ),
}
NEXT = {
    "INVALID": "fix, re-run affected stages, re-evaluate",
    "CONTINUE": "phase 2 (MMLU-Pro + second GPU pair), paper with Claims 1–3",
    "CONTINUE-REFRAMED": (
        "phase 2 only after the reviewer rewrites Claim 3 (map-only or win-only); paper aims at Findings with Claims"
        " 1–2 + a weaker Claim 3"
    ),
    "CHANGE-METHOD": "stop VtE as the main method; reviewer + owner redesign before spending more",
}


def hypotheses(results_a: dict, results_c: dict):
    """Combine the round 2 and Study 2 analysis outputs into H1-H4, the INVALID flag and the verdict.

    Returns
    -------
    (H details, flags, verdict, reason)
    """
    settings = dict(results_c["settings"])
    in_sample = [k for k in settings if not k.startswith("L5|")]
    l5_keys = [k for k in settings if k.startswith("L5|")]

    def present(k):
        return "missing" not in settings[k]

    h1c = h1_api_cost(
        {
            k: (
                {
                    "point": settings[k]["C-S"]["V5-max(P3,P6)"][0],
                    "lo": settings[k]["C-S"]["V5-max(P3,P6)"][1],
                    "c10_ok": settings[k]["c10_ok"],
                }
                if present(k)
                else None
            )
            for k in in_sample
        }
    )
    cells = results_a["H2_A_cells"] + results_c["H2_C_cells"]

    def h3a_for(role):
        return {
            ds: (
                h3a_setting(settings[f"{role}|{ds}"]["C-$"]["P2"]["diff_vs_P1"], settings[f"{role}|{ds}"]["c10_ok"])
                if f"{role}|{ds}" in settings and present(f"{role}|{ds}")
                else False
            )
            for ds in DATASETS
        }

    h3a_l1, h3a_l2 = h3a_for("L1"), h3a_for("L2")
    h3b_l1 = {
        ds: (
            {
                "P2_frontier": settings[f"L1|{ds}"]["C-$"]["P2"]["pareto"] and settings[f"L1|{ds}"]["c10_ok"],
                "P8_frontier": settings[f"L1|{ds}"]["C-$"]["P8"]["pareto"] and settings[f"L1|{ds}"]["c10_ok"],
            }
            if f"L1|{ds}" in settings and present(f"L1|{ds}")
            else {}
        )
        for ds in DATASETS
    }

    def signs(keys):
        return [
            {"m": settings[k]["C-R"]["m"], "sign_correct": settings[k]["C-R"]["sign_correct"]}
            for k in keys
            if present(k)
        ]

    details = {
        "H1_A": results_a["H1_A"],
        "H1_C": h1c,
        "H2": h2(cells),
        "H3a": h3a(h3a_l1) | {"per_ds": h3a_l1, "L2_per_ds": h3a_l2},
        "H3b": h3b(h3b_l1),
        "H4": h4(signs(in_sample), signs(l5_keys), results_a["H4_GPU"]["pass"]),
    }
    flags = {
        "invalid": bool(results_a["invalid_A"] or results_c["invalid_C"]),
        "H1": h1(results_a["H1_A"]["pass"], h1c),
        "H2": details["H2"]["pass"],
        "H3a": details["H3a"]["pass"],
        "H3b": details["H3b"]["pass"],
        "H4": details["H4"]["pass"],
        "fail_L1_L2": not any(h3a_l1.values()) and not any(h3a_l2.values()),
    }
    v, why = verdict(flags)
    return details, flags, v, why


def write_decision(path: str, results_a: dict, results_c: dict, run_dir_a: str, run_dir_c: str) -> str:
    """Write DECISION.md (verdict, hypothesis table, validity, spend, GPU hours). Returns the verdict."""
    details, flags, v, why = hypotheses(results_a, results_c)

    def pass_fail(b):
        return "PASS" if b else "FAIL"

    settings = results_c["settings"]
    l1_present = [ds for ds in DATASETS if f"L1|{ds}" in settings and "missing" not in settings[f"L1|{ds}"]]
    l1_ratios = "; ".join(f"{ds}: {ci(settings[f'L1|{ds}']['C-$']['P2']['ratio_vs_P1'])}" for ds in l1_present)

    def cheapest_rival(ds):
        costs = settings[f"L1|{ds}"]["C-$"]
        return min((m for m in costs if m not in ("P2", "P8")), key=lambda m: costs[m]["usd_per_q"])

    frontier = "; ".join(
        f"{ds}: P2 {settings[f'L1|{ds}']['C-$']['P2']['pareto']}, P8 {settings[f'L1|{ds}']['C-$']['P8']['pareto']}, "
        f"cheapest rival {cheapest_rival(ds)}"
        for ds in l1_present
    )
    failed_checks = [f"A: {k}" for k, x in results_a["checks"].items() if not x["ok"]] + [
        f"C: {k}" for k, x in results_c["checks"].items() if not x["ok"]
    ]
    c11_a = results_a["checks"].get("C11 prediction file hashed before the first TEST timing", {}).get("value", {})
    c11_c = results_c["checks"]["C11 prediction files hashed before TEST calls"]["value"]
    spend = results_c["checks"]["C12 spend"]["value"]

    def hours(run_dir, pattern):
        return ", ".join(
            f"{os.path.basename(p)[:-5]} {float(open(p).read().split()[0].rstrip('s')) / 3600:.2f} h"
            for p in sorted(glob.glob(f"{run_dir}/{pattern}"))
        )

    h = details
    lines = [
        f"# DECISION — pilot v8.1 — {datetime.date.today().isoformat()}",
        "",
        (
            f"{'SMOKE (numbers meaningless)' if results_a.get('smoke') else 'Full run'}. Part A sizes"
            f" {results_a['A1']['dev']['n']}/{results_a['A1']['cal']['n']}/{results_a['A1']['test']['n']}; Part C"
            f" settings {len(settings)}. code sha256 {results_c['code_sha256'][:16]}.. (A:"
            f" {results_a['code_sha256'][:16]}..), SPEC.md sha256 {results_c['spec_sha256'][:16]}.. Produced by"
            " `vte_cascade.analysis.verdict` from results_A.json and results_C.json."
        ),
        "",
        f"## Verdict: {v}",
        f"{why}. Next (SPEC 9.3): {NEXT[v]}.",
        "",
        "| hypothesis | PASS/FAIL | key numbers |",
        "|---|---|---|",
        (
            f"| H1 signal | {pass_fail(flags['H1'])} | Part A: VtE − Small-combined {ci(h['H1_A']['diff'])}; Part C:"
            f" point > 0 in {h['H1_C']['point_gt0']}/12, CI > 0 in {h['H1_C']['ci_gt0']}/12 |"
        ),
        (
            f"| H2 guarantee | {pass_fail(flags['H2'])} | share of {h['H2']['n_cells']} cells ≤ 0.13:"
            f" {f3(h['H2']['share_le_0.13'])} (need ≥ 0.90); max cell {f3(h['H2']['max'])} (need ≤ 0.20); C10-excluded:"
            f" {results_c.get('H2_C_excluded_by_C10')} |"
        ),
        (
            f"| H3a pays (L1) | {pass_fail(flags['H3a'])} | P2/P1 cost ratio [CI] per dataset: {l1_ratios}; datasets"
            f" passing: {h['H3a']['n_pass']}/3 |"
        ),
        f"| H3b competitive (L1) | {pass_fail(flags['H3b'])} | frontier membership: {frontier} |",
        (
            f"| H4 regime | {pass_fail(flags['H4'])} | in-sample"
            f" {h['H4']['in_sample_correct']}/{h['H4']['in_sample_scorable']} scorable correct (evaluable"
            f" {h['H4']['evaluable']}); L5 sign errors {h['H4']['L5_sign_errors']} of {h['H4']['L5_scorable']} scorable"
            f" ({h['H4']['L5_settings']}/3 settings present); GPU winner correct: {h['H4']['GPU_pass']} |"
        ),
        "",
        (
            f"H3a fails for L1 AND L2 on all datasets: {flags['fail_L1_L2']}. H3b:"
            f" {'strong' if flags['H3b'] else 'note (fail)'}."
        ),
        "",
        "## Validity",
        (
            f"INVALID flags: Part A (C1–C8) {results_a['invalid_A']} {results_a.get('failed_checks') or ''}; Part C"
            f" (C6', C11, > 3 settings failing C10) {results_c['invalid_C']}."
        ),
        "Failed checks: " + ("; ".join(failed_checks) if failed_checks else "none") + ".",
        f"Prediction hashes: predictions_A {str(c11_a.get('hash_recorded'))[:16]}.. hashed {c11_a.get('hashed_at')} vs"
        f" first TEST timing {c11_a.get('first_TEST_timing')}; "
        + "; ".join(
            f"{k} {str(x.get('hash_recorded'))[:16]}.. hashed {x.get('hashed_at')} vs first TEST call"
            f" {x.get('first_TEST_call')}"
            for k, x in c11_c.items()
            if isinstance(x, dict) and x.get("present")
        )
        + ".",
        f"L5: {c11_c.get('L5_choice')}.",
        "",
        "## Spend and GPU time",
        (
            f"API USD per model: {json.dumps({k: round(x, 4) for k, x in spend['per_model_usd'].items()})}; total"
            f" {spend['total_usd']:.4f} (MAX_USD {spend['MAX_USD']})."
        ),
        f"GPU hours per stage: Part A {hours(run_dir_a, 'A*.done')}; Part C {hours(run_dir_c, 'C1_*.done')}.",
        "",
        "## What this verdict means for the paper (SPEC 9.2 lines that apply)",
    ]
    lines += [f"- {MEANING[k]}" for k in ("H1", "H2", "H3a", "H3b", "H4") if not flags[k]] or [
        "- All hypotheses passed; no SPEC 9.2 failure line applies."
    ]
    open(path, "w").write("\n".join(lines) + "\n")
    return v
