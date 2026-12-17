"""``DECISION.md`` of Study 3 (Study 3 SPEC Sections 8.4 and 9.3), written from ``results_code.json`` and
``results_automix.json``."""

from __future__ import annotations

import datetime
import json
import os

from ..core.formatting import f3
from . import verdict as rules
from .report import table


def write_decision(path: str, results_code: str, results_automix: str | None) -> str:
    """Write DECISION.md of Study 3 from results_code.json (and results_automix.json); returns the verdict."""
    code = json.load(open(results_code))
    automix = json.load(open(results_automix)) if results_automix and os.path.exists(results_automix) else None
    ka = automix["K-A"] if automix else None
    verdict, row = rules.verdict(code["validity"], len(code["v4_failures"]), code["K-R"]["pass"], code["K-G"]["pass"])
    kr, kg, ks = code["K-R"], code["K-G"], code["K-S"]
    L = [
        f"# DECISION v8.2 — {datetime.date.today().isoformat()}",
        "",
        f"Code SHA-256 `{code['code_sha256']}` · SPEC.md SHA-256 `{code['spec_sha256']}`",
        "",
        f"## Verdict: **{verdict}**",
        "",
        f"SPEC 9.3 row: {verdict} | {row}",
        "",
        "## Hypotheses",
        "",
    ]
    L += table(
        ["hypothesis", "role", "result", "key numbers"],
        [
            [
                "K-R regime on code",
                "verdict",
                kr["status"],
                f"scorable {kr['scorable']}; sign correct {kr['signs_correct']};"
                f" |pred - obs| <= 0.10 in {kr['n_close']} of 3",
            ],
            [
                "K-G guarantee on code",
                "verdict",
                "PASS" if kg["pass"] else "FAIL",
                f"{kg['n_ok']} of {kg['n_expected']} cells <= 0.13; max {f3(kg['max'])}",
            ],
            ["K-R0 a-priori regime", "reported", "-", ", ".join(f"{k}: {v}" for k, v in code["K-R0"].items())],
            [
                "K-S signal on code",
                "reported",
                "PASS" if ks["pass"] else "FAIL",
                f"point > 0 in {ks['point_gt0']} of 3; CI > 0 in {ks['ci_gt0']} of 3",
            ],
            [
                "K-A V5 vs AutoMix (v8.1 settings)",
                "reported",
                ("PASS" if ka["pass"] else "FAIL") if ka else "missing",
                f"V5 > P10 in {ka['V5_wins']} of {ka['n']}" if ka else "results_automix.json missing",
            ],
        ],
    )
    L += ["", "## What the results mean (SPEC 9.2, verbatim)", ""]
    L += [f"- {line}" for line in rules.meanings(kr["pass"], kg["pass"], ks["pass"], ka["pass"] if ka else None)]
    L += ["", "## Validity", ""]
    L += table(["check", "ok"], [[k, "yes" if c["ok"] else "**FAIL**"] for k, c in code["checks"].items()])
    L += [
        "",
        f"INVALID: {code['invalid']}; failed: {code['failed_checks'] or 'none'}",
        "",
        "## Prediction files and registration",
        "",
    ]
    v5 = code["checks"]["V5 prediction files"]["value"]
    L += table(
        ["item", "SHA-256", "hashed / recorded", "before first call"],
        [
            [
                "predictions_code_apriori.json",
                v5["predictions_code_apriori"]["hash_now"],
                v5["predictions_code_apriori"]["hashed_at"],
                v5["predictions_code_apriori"]["before_first_call"],
            ],
            [
                "predictions_code.json",
                v5["predictions_code"]["hash_now"],
                v5["predictions_code"]["hashed_at"],
                v5["predictions_code"]["before_first_call"],
            ],
            [
                "registration of the prediction files",
                v5["registration"]["reference"],
                v5["registration"]["recorded_at"],
                v5["registration"]["before_first_TEST_call"],
            ],
        ],
    )
    spec_reg = (code.get("registration") or {}).get("spec") or "missing"
    L += [
        "",
        f"- SPEC registration (SPEC_FROZEN.txt): {spec_reg.strip().replace(chr(10), '; ')}",
        f"- First K-DEVCAL call: {v5['first_DEVCAL_call']}; first K-TEST call: {v5['first_TEST_call']}",
        "",
        "## Spend and GPU hours",
        "",
    ]
    spend = code["checks"]["V6 spend"]["value"]
    L += [
        f"- API: total {spend['total_usd']:.4f} USD (MAX_USD {spend['MAX_USD']}); per model "
        + ", ".join(f"{m} {x:.4f}" for m, x in spend["per_model_usd"].items())
    ]
    L += [f"- GPU K1 (code): {code['gpu_hours']['gpu_hours_total']:.2f} h"]
    if automix:
        hours = sum(t["seconds"] for d in automix["timing"].values() for t in d.values()) / 3600
        L += [f"- GPU AM1 (AutoMix on v8.1 answers): {hours:.2f} h"]
    L += [""]
    open(path, "w").write("\n".join(L))
    return verdict
