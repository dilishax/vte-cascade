"""Pass/fail check of a finished GPU smoke run (round 2 or round 1), used before a full run is started."""

from __future__ import annotations

import json
import os


def smoke_check(run_dir: str, results_file: str, stages: list[str], hard_checks: tuple[str, ...]) -> bool:
    """Print the checks and one final line ``SMOKE PASS`` / ``SMOKE FAIL: <reason>``; write SMOKE_PASS on pass.

    Fails if a stage is not DONE, if a hard check (by prefix, plus consistency and C11) failed, or if
    C1/C2/C4 agreement is below 0.5 (gross bug; small smoke samples make higher bars meaningless).
    """
    status = open(f"{run_dir}/STATUS.txt").read() if os.path.exists(f"{run_dir}/STATUS.txt") else ""
    missing = [s for s in stages if f"{s} DONE" not in status]
    if missing:
        failed = [line for line in status.splitlines() if "FAILED" in line]
        print(f"SMOKE FAIL: stage {missing[0]} not done ({failed[-1] if failed else 'no status line; see logs'})")
        return False
    if not os.path.exists(results_file):
        print(f"SMOKE FAIL: {results_file} missing (run the analysis first)")
        return False
    checks = json.load(open(results_file))["checks"]
    for k, v in checks.items():
        print(f"  {'ok  ' if v['ok'] else 'FAIL'} {k}: {json.dumps(v['value'], default=str)[:160]}")
    hard = [
        k
        for k in checks
        if (k[:2] in hard_checks or k.startswith("consistency") or k.startswith("C11")) and not checks[k]["ok"]
    ]
    gross = [
        k
        for k in checks
        if k[:2] in ("C1", "C2", "C4") and checks[k]["value"].get("answer_eq", checks[k]["value"].get("equal", 1)) < 0.5
    ]
    if hard or gross:
        print(f"SMOKE FAIL: check(s) failed: {'; '.join(hard + gross)}")
        return False
    open(f"{run_dir}/SMOKE_PASS", "w").write("smoke passed\n")
    print("SMOKE PASS")
    return True
