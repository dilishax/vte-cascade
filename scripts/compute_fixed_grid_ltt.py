#!/usr/bin/env python3
"""Offline CAL-independent fixed-grid LTT audit on Study 2 and R3.

Compares the baseline CAL-quantile grid against pre-specified, CAL-independent grids
(Paper Table 7 and Table C.16):
  - Fixed uniform V5 log-odds grid: np.linspace(10.0, -10.0, 201) (step 0.1)
  - DEV-quantile grid (Study 2 only, extracted strictly from disjoint DEV split)
  - Fixed uniform probability grid on sigmoid(V5): np.linspace(1.0, 0.0, 201)

Reads cached outputs strictly read-only from runs/; writes all outputs and TEST
load logs exclusively into --out (default: results_reproduced/paper_audits/).

Usage:
    .venv/bin/python scripts/compute_fixed_grid_ltt.py \
        --runs runs --out results_reproduced/paper_audits
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vte_cascade.api_cost.methods import method_cost as s2_method_cost  # noqa: E402
from vte_cascade.api_cost.setting import load_setting  # noqa: E402
from vte_cascade.core.ltt import (  # noqa: E402
    N_SPLITS,
    PRIMARY_EPSILON,
    RESPLIT_SEED0,
    accept,
    candidate_thresholds,
    clopper_pearson_upper,
    ltt_threshold,
)
from vte_cascade.deployment_feasibility import r3  # noqa: E402
from vte_cascade.providers.api_client import model_dirname, top_logprobs  # noqa: E402
from vte_cascade.tasks.answers import yes_no_log_odds  # noqa: E402

GRID_V5_201 = np.round(np.linspace(10.0, -10.0, 201), 4)
GRID_PROB_201 = np.round(np.linspace(1.0, 0.0, 201), 4)


def ltt_threshold_on_grid(
    scores: np.ndarray,
    disagree: np.ndarray,
    grid: np.ndarray,
    epsilon: float = PRIMARY_EPSILON,
) -> float | None:
    """Sequential LTT (delta=0.10) on a pre-specified, CAL-independent descending grid."""
    scores = np.asarray(scores, float)
    disagree = np.asarray(disagree, float)
    grid = np.asarray(grid, float)
    n = len(scores)
    if n == 0 or len(grid) == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    cum_disagree = np.concatenate([[0], np.cumsum(disagree[order])])
    k = cum_disagree[np.searchsorted(-scores[order], -grid, side="right")].astype(int)
    passes = clopper_pearson_upper(k, n) <= epsilon
    last = (len(passes) if passes.all() else int(np.argmin(passes))) - 1
    return float(grid[last]) if last >= 0 else None


def eval_threshold(scores: np.ndarray, d: np.ndarray, t: float | None) -> tuple[float, float, int]:
    acc = accept(scores, t)
    k = int((acc & (d == 1)).sum())
    return float(k / len(d)), float(acc.mean()), k


def resplit_compare(
    cal_scores: np.ndarray,
    cal_d: np.ndarray,
    test_scores: np.ndarray,
    test_d: np.ndarray,
    grids: dict[str, np.ndarray | None],
    n_cal: int,
    epsilon: float = PRIMARY_EPSILON,
    n_splits: int = N_SPLITS,
    seed0: int = RESPLIT_SEED0,
) -> dict[str, dict]:
    """Compare violation rate, mean risk, and mean accept rate across identical re-splits."""
    scores = np.concatenate([cal_scores, test_scores])
    d = np.concatenate([cal_d, test_d])
    n = len(scores)
    half = n // 2
    acc_map: dict[str, list[tuple[float, float]]] = {name: [] for name in grids}
    for j in range(n_splits):
        perm = np.random.default_rng(seed0 + j).permutation(n)
        cal_idx = perm[: min(n_cal, half)]
        test_idx = perm[half:]
        sc_c, d_c = scores[cal_idx], d[cal_idx]
        sc_t, d_t = scores[test_idx], d[test_idx]
        for name, grid in grids.items():
            if grid is None:
                t_hat = ltt_threshold(sc_c, d_c, epsilon)
            else:
                t_hat = ltt_threshold_on_grid(sc_c, d_c, grid, epsilon)
            r, a, _ = eval_threshold(sc_t, d_t, t_hat)
            acc_map[name].append((r, a))
    out = {}
    for name, vals in acc_map.items():
        arr = np.asarray(vals, float)
        out[name] = {
            "violation_rate": float((arr[:, 0] > epsilon).mean()),
            "mean_risk": float(arr[:, 0].mean()),
            "mean_accept": float(arr[:, 1].mean()),
            "n_cal": int(min(n_cal, half)),
            "n_test_resplit": int(n - half),
        }
    return out


def extract_r3_raw_log_odds(r3_run: Path, model_id: str, split: str, row_ids: list[str]) -> np.ndarray:
    path = r3_run / "api" / model_dirname(model_id) / f"gsm8k_{split}_V.jsonl"
    with path.open() as fh:
        by_id = {json.loads(line)["id"]: json.loads(line) for line in fh}
    vals = []
    for rid in row_ids:
        lo, kind = yes_no_log_odds(top_logprobs(by_id[rid]))
        vals.append(-np.inf if kind == "neither" else float(lo))
    return np.asarray(vals, float)


def _guard_not_frozen_results(out_dir: Path) -> None:
    frozen_results = (REPO_ROOT / "results").resolve()
    resolved_out = out_dir.resolve()
    if resolved_out == frozen_results or frozen_results in resolved_out.parents:
        raise SystemExit(f"Refusing to write into frozen results directory: {resolved_out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=REPO_ROOT / "runs",
        help="Path to unpacked runs/ cache directory (default: <repo>/runs).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results_reproduced" / "paper_audits",
        help="Output directory for reproduced audit files (default: <repo>/results_reproduced/paper_audits).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs_dir = args.runs.resolve()
    out_dir = args.out
    _guard_not_frozen_results(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    test_log = out_dir / "audit_test_loads.log"
    rows: list[dict] = []

    # --- 1. Study 2 (15 settings): VtE (raw V5) and SelfVerify (raw self log-odds) ---
    s2_dir = str(runs_dir / "study2")
    s2_pred = (
        json.loads((runs_dir / "study2/predictions_C.json").read_text())["settings"]
        | json.loads((runs_dir / "study2/predictions_C_L5.json").read_text())["settings"]
    )
    for key in sorted(s2_pred.keys()):
        meta = s2_pred[key]
        dev = load_setting(s2_dir, meta["model"], meta["ds"], "dev", "C5", test_log_path=str(test_log))
        cal = load_setting(s2_dir, meta["model"], meta["ds"], "cal", "C5", test_log_path=str(test_log))
        test = load_setting(s2_dir, meta["model"], meta["ds"], "test", "C5", test_log_path=str(test_log))
        cg_mean = float(test["C"]["G"].mean())

        for policy, field in (("VtE", "lo"), ("SelfVerify", "self")):
            dev_grid = candidate_thresholds(dev[field])
            grids_v5 = {
                "cal_quantile": None,
                "fixed_v5_201": GRID_V5_201,
                "dev_quantile": dev_grid,
            }
            rs = resplit_compare(
                cal[field], cal["D"], test[field], test["D"], grids_v5, n_cal=300
            )
            base_t = ltt_threshold(cal[field], cal["D"], PRIMARY_EPSILON)
            base_r, base_a, _ = eval_threshold(test[field], test["D"], base_t)
            base_acc_mask = accept(test[field], base_t)
            pol_key = "P2" if policy == "VtE" else "P6"
            base_cost = float(s2_method_cost(pol_key, base_acc_mask, test["C"], local=True).mean() / cg_mean)

            for gname, grid in grids_v5.items():
                t_hat = (
                    base_t
                    if grid is None
                    else ltt_threshold_on_grid(cal[field], cal["D"], grid, PRIMARY_EPSILON)
                )
                tr, ta, tk = eval_threshold(test[field], test["D"], t_hat)
                acc_mask = accept(test[field], t_hat)
                cost = float(s2_method_cost(pol_key, acc_mask, test["C"], local=True).mean() / cg_mean)
                rows.append(
                    {
                        "study": "Study 2",
                        "setting": key,
                        "policy": policy,
                        "score_scale": "log_odds",
                        "grid": gname,
                        "n_cal": int(len(cal["D"])),
                        "n_test": int(len(test["D"])),
                        "t_hat": t_hat,
                        "test_accept": ta,
                        "test_risk": tr,
                        "test_k": tk,
                        "test_cost_ratio": cost,
                        "delta_accept_vs_base": ta - base_a,
                        "delta_risk_vs_base": tr - base_r,
                        "delta_cost_ratio_vs_base": cost - base_cost,
                        "sign_same_vs_base": bool(np.sign(cost - 1.0) == np.sign(base_cost - 1.0)),
                        "resplit_violation_rate": rs[gname]["violation_rate"],
                        "resplit_mean_risk": rs[gname]["mean_risk"],
                        "resplit_mean_accept": rs[gname]["mean_accept"],
                        "resplit_n_cal": rs[gname]["n_cal"],
                    }
                )

    # --- 2. R3 (5 teachers, GSM8K-train): raw V5 log-odds and sigmoid(V5) probability ---
    r3_run = runs_dir / "advisor-revision/r3_20261127"
    manifest = r3.manifest_of(r3_run)
    cal_inputs = json.loads((r3_run / "inputs/cal.json").read_text())
    test_inputs = json.loads((r3_run / "inputs/test.json").read_text())
    cal_ids = [x["id"] for x in cal_inputs]
    test_ids = [x["id"] for x in test_inputs]
    r3_cal, _ = r3.settings_for(r3_run, manifest, "cal")
    r3_test, _ = r3.settings_for(r3_run, manifest, "test")

    for teacher in sorted(r3_cal.keys()):
        sc = r3_cal[teacher]
        st = r3_test[teacher]
        model_id = sc["model"]
        cal_lo = extract_r3_raw_log_odds(r3_run, model_id, "cal", cal_ids)
        test_lo = extract_r3_raw_log_odds(r3_run, model_id, "test", test_ids)

        # Verify raw log-odds sigmoid reproduces r3.settings_for scores exactly
        sig_check = np.where(np.isneginf(cal_lo), 0.0, 1.0 / (1.0 + np.exp(-cal_lo)))
        assert np.allclose(sig_check, sc["score"], atol=1e-12), f"R3 score mismatch for {teacher}"

        cg = st["cost"]["large"]
        cv = st["cost"]["verify"]
        cs = st["cost"]["small"]
        cg_mean = float(cg.mean())

        base_t = ltt_threshold(sc["score"], sc["D"], PRIMARY_EPSILON)
        base_r, base_a, _ = eval_threshold(st["score"], st["D"], base_t)
        base_mask = accept(st["score"], base_t)
        base_cost = float((cs + cv + (~base_mask).astype(float) * cg).mean() / cg_mean)

        # (a) Probability-scale fixed grid [0, 1] vs CAL-quantile (baseline R3 scale)
        rs_prob = resplit_compare(
            sc["score"],
            sc["D"],
            st["score"],
            st["D"],
            {"cal_quantile": None, "fixed_prob_201": GRID_PROB_201},
            n_cal=200,
        )
        for gname, grid in (("cal_quantile", None), ("fixed_prob_201", GRID_PROB_201)):
            t_hat = (
                base_t
                if grid is None
                else ltt_threshold_on_grid(sc["score"], sc["D"], grid, PRIMARY_EPSILON)
            )
            tr, ta, tk = eval_threshold(st["score"], st["D"], t_hat)
            mask = accept(st["score"], t_hat)
            cost = float((cs + cv + (~mask).astype(float) * cg).mean() / cg_mean)
            rows.append(
                {
                    "study": "R3",
                    "setting": f"{teacher}|gsm8k_train",
                    "policy": "VtE",
                    "score_scale": "prob_sigmoid",
                    "grid": gname,
                    "n_cal": int(len(sc["D"])),
                    "n_test": int(len(st["D"])),
                    "t_hat": t_hat,
                    "test_accept": ta,
                    "test_risk": tr,
                    "test_k": tk,
                    "test_cost_ratio": cost,
                    "delta_accept_vs_base": ta - base_a,
                    "delta_risk_vs_base": tr - base_r,
                    "delta_cost_ratio_vs_base": cost - base_cost,
                    "sign_same_vs_base": bool(np.sign(cost - 1.0) == np.sign(base_cost - 1.0)),
                    "resplit_violation_rate": rs_prob[gname]["violation_rate"],
                    "resplit_mean_risk": rs_prob[gname]["mean_risk"],
                    "resplit_mean_accept": rs_prob[gname]["mean_accept"],
                    "resplit_n_cal": rs_prob[gname]["n_cal"],
                }
            )

        # (b) Raw V5 log-odds fixed grid [-10, +10]
        rs_lo = resplit_compare(
            cal_lo,
            sc["D"],
            test_lo,
            st["D"],
            {"fixed_v5_201": GRID_V5_201},
            n_cal=200,
        )
        t_hat = ltt_threshold_on_grid(cal_lo, sc["D"], GRID_V5_201, PRIMARY_EPSILON)
        tr, ta, tk = eval_threshold(test_lo, st["D"], t_hat)
        mask = accept(test_lo, t_hat)
        cost = float((cs + cv + (~mask).astype(float) * cg).mean() / cg_mean)
        rows.append(
            {
                "study": "R3",
                "setting": f"{teacher}|gsm8k_train",
                "policy": "VtE",
                "score_scale": "log_odds",
                "grid": "fixed_v5_201",
                "n_cal": int(len(sc["D"])),
                "n_test": int(len(st["D"])),
                "t_hat": t_hat,
                "test_accept": ta,
                "test_risk": tr,
                "test_k": tk,
                "test_cost_ratio": cost,
                "delta_accept_vs_base": ta - base_a,
                "delta_risk_vs_base": tr - base_r,
                "delta_cost_ratio_vs_base": cost - base_cost,
                "sign_same_vs_base": bool(np.sign(cost - 1.0) == np.sign(base_cost - 1.0)),
                "resplit_violation_rate": rs_lo["fixed_v5_201"]["violation_rate"],
                "resplit_mean_risk": rs_lo["fixed_v5_201"]["mean_risk"],
                "resplit_mean_accept": rs_lo["fixed_v5_201"]["mean_accept"],
                "resplit_n_cal": rs_lo["fixed_v5_201"]["n_cal"],
            }
        )

    csv_path = out_dir / "ltt_fixed_grid_audit.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summarize
    summary = {}
    groups = [
        (
            "Study 2 | VtE | cal_quantile",
            [r for r in rows if r["study"] == "Study 2" and r["policy"] == "VtE" and r["grid"] == "cal_quantile"],
        ),
        (
            "Study 2 | VtE | fixed_v5_201",
            [r for r in rows if r["study"] == "Study 2" and r["policy"] == "VtE" and r["grid"] == "fixed_v5_201"],
        ),
        (
            "Study 2 | VtE | dev_quantile",
            [r for r in rows if r["study"] == "Study 2" and r["policy"] == "VtE" and r["grid"] == "dev_quantile"],
        ),
        (
            "Study 2 | SelfVerify | cal_quantile",
            [
                r
                for r in rows
                if r["study"] == "Study 2" and r["policy"] == "SelfVerify" and r["grid"] == "cal_quantile"
            ],
        ),
        (
            "Study 2 | SelfVerify | fixed_v5_201",
            [
                r
                for r in rows
                if r["study"] == "Study 2" and r["policy"] == "SelfVerify" and r["grid"] == "fixed_v5_201"
            ],
        ),
        (
            "Study 2 | SelfVerify | dev_quantile",
            [
                r
                for r in rows
                if r["study"] == "Study 2" and r["policy"] == "SelfVerify" and r["grid"] == "dev_quantile"
            ],
        ),
        (
            "R3 | VtE | cal_quantile",
            [r for r in rows if r["study"] == "R3" and r["grid"] == "cal_quantile"],
        ),
        (
            "R3 | VtE | fixed_v5_201",
            [r for r in rows if r["study"] == "R3" and r["grid"] == "fixed_v5_201"],
        ),
        (
            "R3 | VtE | fixed_prob_201",
            [r for r in rows if r["study"] == "R3" and r["grid"] == "fixed_prob_201"],
        ),
    ]
    for gname, g in groups:
        summary[gname] = {
            "n_settings": len(g),
            "max_resplit_viol": max(r["resplit_violation_rate"] for r in g),
            "mean_resplit_viol": float(np.mean([r["resplit_violation_rate"] for r in g])),
            "n_viol_le_013": sum(1 for r in g if r["resplit_violation_rate"] <= 0.13),
            "max_abs_delta_risk": max(abs(r["delta_risk_vs_base"]) for r in g),
            "max_abs_delta_accept": max(abs(r["delta_accept_vs_base"]) for r in g),
            "max_abs_delta_cost_ratio": max(abs(r["delta_cost_ratio_vs_base"]) for r in g),
            "mean_abs_delta_cost_ratio": float(np.mean([abs(r["delta_cost_ratio_vs_base"]) for r in g])),
            "n_sign_same": sum(1 for r in g if r["sign_same_vs_base"]),
            "max_test_risk": max(r["test_risk"] for r in g),
        }

    json_path = out_dir / "ltt_fixed_grid_audit.json"
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))

    print(f"Wrote {len(rows)} rows to {csv_path}")
    header = (
        f"\n{'Group':<38} {'MaxViol':>8} {'MeanViol':>9} {'<=0.13':>7} "
        f"{'Max|dR|':>8} {'Max|dC|':>8} {'SignSame':>9} {'MaxTestR':>9}"
    )
    print(header)
    print("-" * 105)
    for gname, s in summary.items():
        print(
            f"{gname:<38} {s['max_resplit_viol']:8.3f} {s['mean_resplit_viol']:9.3f} "
            f"{s['n_viol_le_013']:>3}/{s['n_settings']:<3} {s['max_abs_delta_risk']:8.4f} "
            f"{s['max_abs_delta_cost_ratio']:8.4f} {s['n_sign_same']:>4}/{s['n_settings']:<4} "
            f"{s['max_test_risk']:9.4f}"
        )


if __name__ == "__main__":
    main()
