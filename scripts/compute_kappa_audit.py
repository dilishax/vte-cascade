#!/usr/bin/env python3
"""Offline cross-study cost-concentration audit (kappa_0, kappa_1, kappa_A).

Computes the 29-setting cost-concentration audit (Paper Table 4 and Table C.15)
strictly read-only from cached runs/ and frozen results/study4/gate/cohort.csv
(no API calls, no GPU, and never overwrites frozen results/).

Usage:
    .venv/bin/python scripts/compute_kappa_audit.py \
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
from vte_cascade.code_transfer.methods import method_cost as s3_method_cost  # noqa: E402
from vte_cascade.code_transfer.setting import load_code_setting  # noqa: E402
from vte_cascade.core.ltt import PRIMARY_EPSILON, accept, ltt_threshold  # noqa: E402
from vte_cascade.core.stats import auroc  # noqa: E402
from vte_cascade.deployment_feasibility import r3  # noqa: E402


def kappa_metrics(
    cg: np.ndarray,
    d: np.ndarray,
    acc: np.ndarray,
    g_out: np.ndarray | None = None,
) -> dict:
    cg = np.asarray(cg, float)
    d = np.asarray(d, float)
    acc = np.asarray(acc, bool)
    cg_mean = float(cg.mean())
    cg_sum = float(cg.sum())
    d0 = d == 0
    d1 = d == 1
    out = {
        "n": int(len(d)),
        "raw_D": float(d.mean()),
        "share_q_D0": float(d0.mean()),
        "share_spend_D0": float(cg[d0].sum() / cg_sum) if cg_sum > 0 else None,
        "kappa_0": float(cg[d0].mean() / cg_mean) if d0.any() and cg_mean > 0 else None,
        "kappa_1": float(cg[d1].mean() / cg_mean) if d1.any() and cg_mean > 0 else None,
        "kappa_A": float(cg[acc].mean() / cg_mean) if acc.any() and cg_mean > 0 else None,
        "alpha": float(acc.mean()),
        "eta_VtE": float(cg[acc].sum() / cg_sum) if cg_sum > 0 else None,
        "C_G_mean_usd": cg_mean,
    }
    if g_out is not None:
        g_out = np.asarray(g_out, float)
        out["G_out_mean"] = float(g_out.mean())
        out["G_out_D0_mean"] = float(g_out[d0].mean()) if d0.any() else None
        out["G_out_D1_mean"] = float(g_out[d1].mean()) if d1.any() else None
        out["G_out_ratio_D1_to_D0"] = (
            float(g_out[d1].mean() / g_out[d0].mean())
            if d0.any() and d1.any() and g_out[d0].mean() > 0
            else None
        )
    else:
        out["G_out_mean"] = None
        out["G_out_D0_mean"] = None
        out["G_out_D1_mean"] = None
        out["G_out_ratio_D1_to_D0"] = None
    return out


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
        "--configs",
        type=Path,
        default=REPO_ROOT / "configs",
        help="Path to configs/ directory (default: <repo>/configs).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "results",
        help="Path to frozen results/ directory (default: <repo>/results).",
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
    configs_dir = args.configs.resolve()
    results_dir = args.results.resolve()
    out_dir = args.out
    _guard_not_frozen_results(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    test_log = out_dir / "audit_test_loads.log"
    rows: list[dict] = []

    # --- 1. Study 2 (15 non-thinking API settings, TEST split) ---
    s2_dir = str(runs_dir / "study2")
    s2_pred = (
        json.loads((runs_dir / "study2/predictions_C.json").read_text())["settings"]
        | json.loads((runs_dir / "study2/predictions_C_L5.json").read_text())["settings"]
    )
    for key in sorted(s2_pred.keys()):
        meta = s2_pred[key]
        teacher, task = key.split("|")
        cal = load_setting(s2_dir, meta["model"], meta["ds"], "cal", "C5", test_log_path=str(test_log))
        test = load_setting(s2_dir, meta["model"], meta["ds"], "test", "C5", test_log_path=str(test_log))
        t_hat = ltt_threshold(cal["lo"], cal["D"], PRIMARY_EPSILON)
        acc = accept(test["lo"], t_hat)
        cg = test["C"]["G"]
        c_p2 = s2_method_cost("P2", acc, test["C"], local=True)
        cost_ratio = float(c_p2.mean() / cg.mean())
        r_s = float(test["C"]["s"].mean() / cg.mean())
        r_v = float(test["C"]["V"].mean() / cg.mean())
        km = kappa_metrics(cg, test["D"], acc, g_out=test["G_out"])
        # Oracle bound from Proposition 1: Pr(D=0) * kappa_0 - (r_s + r_v)
        oracle_slack = (
            float(km["share_q_D0"] * km["kappa_0"] - (r_s + r_v))
            if km["kappa_0"] is not None
            else None
        )
        rows.append(
            {
                "study": "Study 2",
                "regime_type": "Non-thinking",
                "setting": f"{teacher}|{task}",
                "teacher": teacher,
                "task": task,
                "model": meta["model"],
                "r_s": r_s,
                "r_v": r_v,
                "vte_cost_ratio": cost_ratio,
                "auroc_v5": float(auroc(test["lo"], 1 - test["D"])),
                "oracle_slack": oracle_slack,
                "oracle_doomed": bool(oracle_slack <= 0) if oracle_slack is not None else None,
                **km,
            }
        )

    # --- 2. Study 3 (3 code transfer settings, TEST split) ---
    s3_dir = str(runs_dir / "study3")
    s3_pred = json.loads((runs_dir / "study3/predictions_code.json").read_text())["settings"]
    for teacher in sorted(s3_pred.keys()):
        meta = s3_pred[teacher]
        cal = load_code_setting(s3_dir, meta["model"], "cal", "K-AN", test_log_path=str(test_log))
        test = load_code_setting(s3_dir, meta["model"], "test", "K-AN", test_log_path=str(test_log))
        t_hat = ltt_threshold(cal["lo"], cal["D"], PRIMARY_EPSILON)
        acc = accept(test["lo"], t_hat)
        cg = test["C"]["G"]
        c_p2 = s3_method_cost("P2", acc, test["C"], local=True)
        cost_ratio = float(c_p2.mean() / cg.mean())
        r_s = float(test["C"]["s"].mean() / cg.mean())
        r_v = float(test["C"]["V"].mean() / cg.mean())
        km = kappa_metrics(cg, test["D"], acc, g_out=test["G_out"])
        oracle_slack = (
            float(km["share_q_D0"] * km["kappa_0"] - (r_s + r_v))
            if km["kappa_0"] is not None
            else None
        )
        rows.append(
            {
                "study": "Study 3",
                "regime_type": "Non-thinking",
                "setting": f"{teacher}|code",
                "teacher": teacher,
                "task": "code",
                "model": meta["model"],
                "r_s": r_s,
                "r_v": r_v,
                "vte_cost_ratio": cost_ratio,
                "auroc_v5": float(auroc(test["lo"], 1 - test["D"])),
                "oracle_slack": oracle_slack,
                "oracle_doomed": bool(oracle_slack <= 0) if oracle_slack is not None else None,
                **km,
            }
        )

    # --- 3. R3 (5 prospective GSM8K-train settings, TEST split, n=2000) ---
    r3_run = runs_dir / "advisor-revision/r3_20261127"
    manifest = r3.manifest_of(r3_run)
    r3_locked = r3.prediction_lock(r3_run)
    r3_test_settings, _ = r3.settings_for(r3_run, manifest, "test")
    r3_config = json.loads((configs_dir / "advisor-revision/r3.json").read_text())
    for teacher in sorted(r3_test_settings.keys()):
        st = r3_test_settings[teacher]
        t_hat = r3_locked["teachers"][teacher]["t_hat"]
        acc = accept(st["score"], t_hat)
        cg = st["cost"]["large"]
        cv = st["cost"]["verify"]
        cs = st["cost"]["small"]
        c_p2 = cs + cv + (~acc).astype(float) * cg
        cost_ratio = float(c_p2.mean() / cg.mean())
        r_s = float(cs.mean() / cg.mean())
        r_v = float(cv.mean() / cg.mean())
        model_id = r3_config["models"][teacher]["id"]
        g_path = r3_run / "api" / model_id.replace("/", "__") / "gsm8k_test_G.jsonl"
        with g_path.open() as fh:
            by_id = {json.loads(line)["id"]: json.loads(line) for line in fh}
        test_rows = json.loads((r3_run / "inputs/test.json").read_text())
        g_out = np.array([by_id[r["id"]]["usage"]["completion_tokens"] for r in test_rows], float)
        km = kappa_metrics(cg, st["D"], acc, g_out=g_out)
        oracle_slack = (
            float(km["share_q_D0"] * km["kappa_0"] - (r_s + r_v))
            if km["kappa_0"] is not None
            else None
        )
        rows.append(
            {
                "study": "R3",
                "regime_type": "Non-thinking",
                "setting": f"{teacher}|gsm8k_train",
                "teacher": teacher,
                "task": "gsm8k_train",
                "model": model_id,
                "r_s": r_s,
                "r_v": r_v,
                "vte_cost_ratio": cost_ratio,
                "auroc_v5": float(auroc(st["score"], 1 - st["D"])),
                "oracle_slack": oracle_slack,
                "oracle_doomed": bool(oracle_slack <= 0) if oracle_slack is not None else None,
                **km,
            }
        )

    # --- 4. Study 4 (6 frozen thinking-LLM GATE cells from cohort.csv) ---
    cohort_path = results_dir / "study4/gate/cohort.csv"
    with cohort_path.open(newline="") as f:
        for cr in csv.DictReader(f):
            raw_d = float(cr["raw_D"])
            r_s = float(cr["r_s"])
            r_v = float(cr["r_v"])
            k0 = float(cr["kappa_D0"])
            k1 = float(cr["kappa_D1"])
            k_a = float(cr["kappa_P2_joint"])
            alpha = float(cr["P2_joint_accept"])
            share_q_d0 = 1.0 - raw_d
            share_spend_d0 = float(cr["D0_cost_share"])
            eta = alpha * k_a
            cost_ratio = r_s + r_v + 1.0 - eta
            oracle_slack = share_q_d0 * k0 - (r_s + r_v)
            rows.append(
                {
                    "study": "Study 4",
                    "regime_type": "Thinking",
                    "setting": cr["cell"],
                    "teacher": cr["teacher"],
                    "task": cr["task"],
                    "model": cr["teacher"],
                    "r_s": r_s,
                    "r_v": r_v,
                    "vte_cost_ratio": cost_ratio,
                    "auroc_v5": float(cr["auroc_P2"]),
                    "oracle_slack": oracle_slack,
                    "oracle_doomed": bool(oracle_slack <= 0),
                    "n": int(cr["n"]),
                    "raw_D": raw_d,
                    "share_q_D0": share_q_d0,
                    "share_spend_D0": share_spend_d0,
                    "kappa_0": k0,
                    "kappa_1": k1,
                    "kappa_A": k_a,
                    "alpha": alpha,
                    "eta_VtE": eta,
                    "C_G_mean_usd": float(cr["C_G_usd"]),
                    "G_out_mean": float(cr["G_out_mean"]),
                    "G_out_D0_mean": None,
                    "G_out_D1_mean": None,
                    "G_out_ratio_D1_to_D0": None,
                }
            )

    # Save CSV
    csv_path = out_dir / "kappa_cross_study.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Group summaries
    summary: dict[str, dict] = {}
    groups = [
        ("Study 2 | GSM8K", [r for r in rows if r["study"] == "Study 2" and r["task"] == "gsm8k"]),
        ("Study 2 | MATH-500", [r for r in rows if r["study"] == "Study 2" and r["task"] == "math"]),
        ("Study 2 | TriviaQA", [r for r in rows if r["study"] == "Study 2" and r["task"] == "triviaqa"]),
        ("Study 3 | Code", [r for r in rows if r["study"] == "Study 3"]),
        ("R3 | GSM8K-train", [r for r in rows if r["study"] == "R3"]),
        ("Study 4 | MATH-H", [r for r in rows if r["study"] == "Study 4" and r["task"] == "math"]),
        ("Study 4 | MMLU-Pro", [r for r in rows if r["study"] == "Study 4" and r["task"] == "mmlu_pro"]),
    ]
    for gname, g in groups:
        k0s = [r["kappa_0"] for r in g if r["kappa_0"] is not None]
        k1s = [r["kappa_1"] for r in g if r["kappa_1"] is not None]
        k_as = [r["kappa_A"] for r in g if r["kappa_A"] is not None]
        sq = [r["share_q_D0"] for r in g]
        ss = [r["share_spend_D0"] for r in g]
        summary[gname] = {
            "n_settings": len(g),
            "regime_type": g[0]["regime_type"],
            "kappa_0": {"min": min(k0s), "median": float(np.median(k0s)), "max": max(k0s)},
            "kappa_1": {"min": min(k1s), "median": float(np.median(k1s)), "max": max(k1s)},
            "kappa_A": {"min": min(k_as), "median": float(np.median(k_as)), "max": max(k_as)},
            "share_q_D0": {"min": min(sq), "max": max(sq)},
            "share_spend_D0": {"min": min(ss), "max": max(ss)},
            "n_oracle_doomed": sum(1 for r in g if r["oracle_doomed"]),
            "r_v_range": [min(r["r_v"] for r in g), max(r["r_v"] for r in g)],
            "r_s_range": [min(r["r_s"] for r in g), max(r["r_s"] for r in g)],
        }

    json_path = out_dir / "kappa_cross_study.json"
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))

    # Print crisp verification table
    print(f"Wrote {len(rows)} rows to {csv_path}")
    header = (
        f"\n{'Group':<20} {'Type':<13} {'k0 [min, med, max]':<26} "
        f"{'k1 [min, med, max]':<26} {'kA [min, max]':<18} {'Oracle doomed'}"
    )
    print(header)
    print("-" * 115)
    for gname, s in summary.items():
        k0, k1, k_a = s["kappa_0"], s["kappa_1"], s["kappa_A"]
        print(
            f"{gname:<20} {s['regime_type']:<13} "
            f"[{k0['min']:.3f}, {k0['median']:.3f}, {k0['max']:.3f}]  "
            f"[{k1['min']:.3f}, {k1['median']:.3f}, {k1['max']:.3f}]  "
            f"[{k_a['min']:.3f}, {k_a['max']:.3f}]    "
            f"{s['n_oracle_doomed']}/{s['n_settings']}"
        )

    print("\nSanity check against frozen headline cost ratios:")
    checks = {
        ("Study 2", "L1|gsm8k"): 0.347,
        ("Study 2", "L1|math"): 0.804,
        ("Study 2", "L1|triviaqa"): 1.658,
        ("Study 2", "L5|gsm8k"): 0.165,
        ("Study 2", "L5|math"): 0.684,
        ("Study 2", "L5|triviaqa"): 1.405,
        ("Study 3", "L1|code"): 0.895,
        ("Study 3", "L2|code"): 1.370,
        ("Study 3", "L5|code"): 0.961,
        ("R3", "L1|gsm8k_train"): 1.0 - 0.6202,
        ("R3", "L5|gsm8k_train"): 1.0 - 0.7522,
    }
    for (st, sett), expected in checks.items():
        r = next(x for x in rows if x["study"] == st and x["setting"] == sett)
        diff = abs(r["vte_cost_ratio"] - expected)
        status = "OK" if diff < 0.002 else "MISMATCH!"
        print(
            f"  {st:<8} {sett:<15} computed={r['vte_cost_ratio']:.4f} "
            f"expected={expected:.4f} diff={diff:.4f} [{status}]"
        )


if __name__ == "__main__":
    main()
