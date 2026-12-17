"""Study 3 SPEC Section 9 as code: the hypothesis rules and the automatic verdict (ADOPT-8.2 / KEEP-8.1 / INVALID)."""

from __future__ import annotations

SCORABLE_MARGIN = 0.05
RATIO_TOLERANCE = 0.10
RESPLIT_CELL_LIMIT, RESPLIT_CELL_MAX, RESPLIT_SHARE = 0.13, 0.20, 0.90
N_RESPLIT_CELLS = 18  # 3 models x 3 eps x 2 n_cal
KA_MIN_SETTINGS = 10
INVALID_CHECKS = ("V1", "V2", "V5", "V7")

MEANING = {  # SPEC 9.2, verbatim
    "K-R PASS": "K-R PASS → Claim 3 extends to a new task type; the regime model is the paper's main contribution.",
    "K-R FAIL": "K-R FAIL → the regime model did not predict the new task; report as a limitation of Claim 3.",
    "K-R0": "K-R0 → reported as evidence of how far the model predicts with no large-model data; never used to "
    "rescue K-R.",
    "K-G FAIL": "K-G FAIL → first look for a bug; if none, Claim 2 does not extend to behaviour-defined D.",
    "K-S FAIL": "K-S FAIL → Claim 1 is limited to maths and QA; on code the large model's single read is not a better "
    "signal than small-only scores of the same cost (most likely P9, running the visible examples).",
    "K-A FAIL": "K-A FAIL → the AutoMix signal is at least as good as V5 on v8.1 tasks; the paper must say so and "
    "compare cost at equal guaranteed risk (Section 4.2). This applies to the v8.1 paper too.",
}
ROWS = {  # SPEC 9.3
    "INVALID": "any check that defines INVALID (Section 7) fails | fix, re-run affected stages, re-evaluate",
    "ADOPT-8.2": "K-R PASS and K-G PASS | the paper is written on v8.1 + v8.2; K-S and K-A results are reported "
    "whatever they are",
    "KEEP-8.1": "otherwise | the paper stays on v8.1; v8.2 is reported as a registered extension with its results",
}


def k_r(models: dict[str, dict]) -> dict:
    """K-R. ``models[role]`` = {m, sign_correct, abs_err, excluded} (excluded: V4 failed, P2 not reported).

    PASS iff at least 2 scorable models (|m| >= 0.05), the predicted sign is right for every scorable model, and
    |predicted - observed P2 ratio| <= 0.10 for at least 2 of the 3 models. Fewer than 2 scorable: NOT EVALUABLE
    (counts as FAIL).
    """
    usable = {k: v for k, v in models.items() if not v.get("excluded")}
    scorable = [k for k, v in usable.items() if abs(v["m"]) >= SCORABLE_MARGIN]
    signs_ok = all(usable[k]["sign_correct"] for k in scorable)
    close = sum(v["abs_err"] <= RATIO_TOLERANCE for v in usable.values())
    evaluable = len(scorable) >= 2
    return {
        "scorable": scorable,
        "signs_correct": [k for k in scorable if usable[k]["sign_correct"]],
        "n_close": close,
        "evaluable": evaluable,
        "status": "PASS" if evaluable and signs_ok and close >= 2 else ("FAIL" if evaluable else "NOT EVALUABLE"),
        "pass": evaluable and signs_ok and close >= 2,
    }


def k_r0(models: dict[str, dict]) -> dict:
    """K-R0 (report): per model "too close" (|m| < 0.05), "correct" or "wrong" sign of the a-priori prediction."""
    return {
        k: "too close" if abs(v["m"]) < SCORABLE_MARGIN else ("correct" if v["sign_correct"] else "wrong")
        for k, v in models.items()
    }


def k_g(cells: list[dict], n_expected: int = N_RESPLIT_CELLS) -> dict:
    """K-G: P2 re-split violation <= 0.13 in >= 90% of the 18 cells and no cell > 0.20 (missing cells fail)."""
    ok = sum(c["violation"] <= RESPLIT_CELL_LIMIT for c in cells)
    worst = max((c["violation"] for c in cells), default=float("nan"))
    passed = (
        len(cells) <= n_expected
        and ok >= RESPLIT_SHARE * n_expected
        and all(c["violation"] <= RESPLIT_CELL_MAX for c in cells)
    )
    return {"n_cells": len(cells), "n_expected": n_expected, "n_ok": ok, "max": worst, "pass": bool(passed)}


def k_s(models: dict[str, dict | None]) -> dict:
    """K-S: AUROC(V5) - max small-only on TEST: point > 0 for >= 2 of 3 models and CI low > 0 for >= 1 of 3.
    ``models[role]`` = {point, lo} or None (excluded by V4: not passing)."""
    points = sum(bool(v) and v["point"] > 0 for v in models.values())
    cis = sum(bool(v) and v["lo"] > 0 for v in models.values())
    return {"point_gt0": points, "ci_gt0": cis, "pass": points >= 2 and cis >= 1}


def k_a(settings: dict[str, dict]) -> dict:
    """K-A: AUROC(V5) > AUROC(P10) (point estimate) in >= 10 of the 15 Study 2 settings."""
    wins = [k for k, v in settings.items() if v["auroc_V5"] > v["auroc_P10"]]
    return {"V5_wins": len(wins), "n": len(settings), "pass": len(wins) >= KA_MIN_SETTINGS}


def invalid(validity: dict[str, bool], v4_failures: int) -> tuple[bool, list[str]]:
    """INVALID = V1, V2, V5 or V7 fails, or V4 fails for more than one model (SPEC 7)."""
    failed = [c for c in INVALID_CHECKS if not validity.get(c, False)]
    if v4_failures > 1:
        failed.append(f"V4 ({v4_failures} models)")
    return bool(failed), failed


def verdict(validity: dict[str, bool], v4_failures: int, k_r_pass: bool, k_g_pass: bool) -> tuple[str, str]:
    """SPEC 9.3: (verdict, table row)."""
    if invalid(validity, v4_failures)[0]:
        return "INVALID", ROWS["INVALID"]
    if k_r_pass and k_g_pass:
        return "ADOPT-8.2", ROWS["ADOPT-8.2"]
    return "KEEP-8.1", ROWS["KEEP-8.1"]


def meanings(k_r_pass: bool, k_g_pass: bool, k_s_pass: bool, k_a_pass: bool | None) -> list[str]:
    """The SPEC 9.2 lines that apply."""
    out = [MEANING["K-R PASS" if k_r_pass else "K-R FAIL"], MEANING["K-R0"]]
    out += [] if k_g_pass else [MEANING["K-G FAIL"]]
    out += [] if k_s_pass else [MEANING["K-S FAIL"]]
    out += [] if k_a_pass in (True, None) else [MEANING["K-A FAIL"]]
    return out
