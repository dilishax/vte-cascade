"""Study 4 Phase B9 closeout: cohort table, rival matrix completion, combined regime map,
exploratory/diagnostic analyses, traffic horizons, and GSM8K contamination check.

CPU only, USD 0, read-only with respect to all locked Study 4 artifacts (SPEC, manifest, L0, L1,
evaluation.json, raw drafts/API caches) and reserved confirmation blocks B1/B2 (never read).
Run: ``.venv/bin/python -m vte_cascade.study4.closeout``.
"""

from __future__ import annotations

import csv
import datetime
import json
import re
from pathlib import Path

import numpy as np

from ..api_cost.setting import load_setting
from ..core.ltt import PRIMARY_EPSILON, accept, ltt_threshold
from ..core.stats import auroc
from ..deployment_feasibility.gate import clopper_pearson_interval
from ..deployment_feasibility.r3_sample import digest, read_json
from ..providers.api_client import response_text
from . import api, gate, local, regime, run_gate, tasks
from .phase_a import R3_RUN, S2_RUN, TEACHERS5, jsonable, r3, write_csv
from .phase_a_matrix import ROWS as MATRIX_ROWS

RUN = Path("runs/study4/gate")
PHASE_A_OUT = Path("results/study4/phaseA")
OUT = Path("results/study4/gate")
TEST_LOG = OUT / "test_loads.log"
RS_SCALES = (0.0, 0.25, 0.5, 1.0)
LOOSE_MMLU_RE = re.compile(
    r"(?:answer is:?\s*(?:\*\*|\*)?\s*\(?\s*([A-J])\s*\)?(?:\*\*|\*)?|\\boxed\{\s*\(?([A-J])\)?\s*\})(?![A-Za-z])",
    re.IGNORECASE,
)
# Local commit timestamps of L0 and L1 locks (UTC+03:30), recorded in git log.
L0_COMMIT_ISO = "2026-12-15T22:07:59+03:30"
L1_COMMIT_ISO = "2026-12-16T04:04:11+03:30"
DEFAULT_WITHHELD = Path("preregistration/WITHHELD.md")
_WITHHELD_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")


def parse_withheld_sha256(withheld_path: Path, target_rel: str) -> str | None:
    """Return the recorded 64-hex SHA-256 for ``target_rel`` from ``WITHHELD.md``, or ``None``."""
    if not withheld_path.is_file():
        return None
    for line in withheld_path.read_text(encoding="utf-8").splitlines():
        m = _WITHHELD_ROW_RE.match(line.strip())
        if m and m.group(1) == target_rel:
            return m.group(2).lower()
    return None


def find_withheld_file(spec: Path) -> Path | None:
    """Locate ``preregistration/WITHHELD.md`` relative to ``spec``'s repo root or CWD."""
    candidates: list[Path] = []
    if len(spec.parts) >= 3 and spec.parent.name == "study4" and spec.parent.parent.name == "docs":
        candidates.append(spec.parent.parent.parent / DEFAULT_WITHHELD)
    candidates.append(DEFAULT_WITHHELD)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_spec_sha256(spec: Path = Path("docs/study4/SPEC.md")) -> str:
    """Return SHA-256 of ``spec``, falling back to ``preregistration/WITHHELD.md`` when omitted."""
    if spec.is_file():
        return digest(spec)
    withheld_path = find_withheld_file(spec)
    recorded = parse_withheld_sha256(withheld_path, "docs/study4/SPEC.md") if withheld_path else None
    if recorded is not None:
        return recorded
    raise FileNotFoundError(f"Missing {spec} and no recorded SHA-256 in {DEFAULT_WITHHELD}")


def parse_loose_mmlu(text: str | None, n_options: int = 10) -> str | None:
    """Diagnostic-only MMLU-Pro parser that also accepts markdown bold ``**(X)**`` and ``\\boxed{X}``."""
    found = LOOSE_MMLU_RE.findall(text or "")
    letter = (found[-1][0] or found[-1][1]).upper() if found else None
    return letter if letter is not None and tasks.LETTERS.index(letter) < n_options else None


def traffic_horizons(s_inf_pct: float, setup_ratio: float, target_pct: float = 15.0) -> dict:
    """Analytical traffic horizons from asymptotic saving ``S_inf`` (%) and ``setup_ratio = C_setup / mean(C_G)``.

    Net saving over horizon N is ``net(N) = S_inf - 100 * setup_ratio / N`` (percent of P1 cost).
    Returns ``net2000``, break-even volume ``N_BE`` (``None`` if ``S_inf <= 0``), and volume to reach
    ``target_pct`` net saving ``N_target`` (``None`` if ``S_inf <= target_pct``).
    """
    net2000 = float(s_inf_pct - 100.0 * setup_ratio / 2000.0)
    n_be = float(100.0 * setup_ratio / s_inf_pct) if s_inf_pct > 0 else None
    n_target = float(100.0 * setup_ratio / (s_inf_pct - target_pct)) if s_inf_pct > target_pct else None
    return {
        "S_inf_pct": float(s_inf_pct),
        "setup_ratio_vs_G": float(setup_ratio),
        "net2000_pct": net2000,
        "N_BE": n_be,
        "N_15pct": n_target,
    }


def _parse_ts(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    return datetime.datetime.fromisoformat(str(val).replace("Z", "+00:00")).timestamp()


def verify_integrity(run: Path = RUN, out: Path = OUT) -> dict:
    """Read-only check of hashes, timestamps, pinned providers, and untouched B1/B2 blocks."""
    cfg = api.load_config()
    ev = read_json(out / "evaluation.json")
    l0 = regime.require_lock(run, regime.L0_FILE)
    l1 = regime.require_lock(run, regime.L1_FILE)
    l0_ts = _parse_ts(L0_COMMIT_ISO)
    l1_ts = _parse_ts(L1_COMMIT_ISO)
    b12_drafts = any((run / "drafts" / t / b).exists() for t in regime.TASKS for b in regime.RESERVED_BLOCKS)
    b12_api = [str(p) for p in (run / "api").rglob("*") if any(b in p.name for b in ("b1", "b2"))]

    blocks = {}
    for block in ("probe", "router_train", "gate"):
        ts_list, bad_prov, n_rec = [], 0, 0
        for teacher in regime.TEACHERS:
            exp_prov = cfg["teachers"][teacher]["pinned"]["provider_name"]
            for task in regime.TASKS:
                for call in ("G", "V", "S"):
                    path = run / "api" / teacher / f"{task}_{block}_{call}.jsonl"
                    for line in path.read_text().splitlines():
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        n_rec += 1
                        if rec.get("provider") != exp_prov:
                            bad_prov += 1
                        raw_t = rec.get("ts") or rec.get("timestamp")
                        ts_list.append(_parse_ts(raw_t) if raw_t is not None else path.stat().st_mtime)
        blocks[block] = {
            "n_records": n_rec,
            "bad_provider": bad_prov,
            "min_ts": min(ts_list),
            "max_ts": max(ts_list),
        }
    return {
        "spec_sha256": resolve_spec_sha256(Path("docs/study4/SPEC.md")),
        "teachers_sha256": digest(api.CONFIG),
        "manifest_sha256": digest(run / "manifest.json"),
        "l0_sha256": digest(run / regime.L0_FILE),
        "l1_sha256": digest(run / regime.L1_FILE),
        "l1_matches_evaluation": ev["l1_sha256"] == digest(run / regime.L1_FILE),
        "l1_links_l0": l1["predictions_L0_sha256"] == digest(run / regime.L0_FILE),
        "n_cells": len(l0["cells"]),
        "b1_b2_untouched": (not b12_drafts) and (len(b12_api) == 0),
        "all_rt_after_l0": blocks["router_train"]["min_ts"] >= l0_ts,
        "all_rt_before_l1": blocks["router_train"]["max_ts"] <= l1_ts,
        "all_gate_after_l1": blocks["gate"]["min_ts"] >= l1_ts,
        "total_api_records": sum(b["n_records"] for b in blocks.values()),
        "total_bad_provider": sum(b["bad_provider"] for b in blocks.values()),
        "blocks": blocks,
    }


def _load_gate_and_rt_cells(run: Path, cfg: dict, l1: dict) -> tuple[dict, dict, dict]:
    """Load GATE cells (frozen routers), ROUTER-TRAIN cells (5-fold cross-fitted P3/P4), and raw records."""
    gate_cells, rt_cells, raw = {}, {}, {}
    for task in regime.TASKS:
        for teacher in regime.TEACHERS:
            key = regime.cell_key(task, teacher)
            routers = {
                k: run_gate.frozen_router(run, task, teacher, k, l1["router_models_sha256"]) for k in ("P3", "P4")
            }
            cell_gt = run_gate.cell_of(run, cfg, teacher, task, "gate", routers)
            # Recompute cross-fitted ROUTER-TRAIN cell exactly as lock-l1 did.
            d_rt = local.load_drafts(run, task, "router_train")
            cell_rt = run_gate.cell_of(
                run,
                cfg,
                teacher,
                task,
                "router_train",
                {"P3": lambda x: np.zeros(len(x)), "P4": lambda x: np.zeros(len(x))},
            )
            for kind, feat in (("P3", d_rt["S"]), ("P4", d_rt["H"])):
                cf_scores, _ = regime.crossfit_scores(kind, feat, cell_rt["D"])
                cell_rt["scores"][kind] = cf_scores
            gate_cells[key] = cell_gt
            rt_cells[key] = cell_rt
            raw[key] = {
                "gate_rows": run_gate.rows_with_drafts(run, task, "gate"),
                "gate_drafts": local.load_drafts(run, task, "gate"),
                "gate_rec": run_gate.records(run, cfg, teacher, task, "gate", 200, False),
                "rt_rows": run_gate.rows_with_drafts(run, task, "router_train"),
                "rt_drafts": d_rt,
                "rt_rec": run_gate.records(run, cfg, teacher, task, "router_train", 200, False),
            }
    return gate_cells, rt_cells, raw


def _safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    s_clean = np.where(np.isfinite(s), s, -1e9)
    return float(auroc(y, s_clean)) if len(set(y.tolist())) == 2 else float("nan")


def compute_cohort(gate_cells: dict, raw: dict) -> list[dict]:
    """SPEC A.3 cohort table on GATE: accuracies, raw D with CP95 + near-trivial flag, costs, kappa, AUROCs."""
    rows = []
    for key, cell in gate_cells.items():
        task, teacher = key.split("|")
        rinfo = raw[key]
        g_rows, g_rec = rinfo["gate_rows"], rinfo["gate_rec"]
        n = len(g_rows)
        n_opts = [len(r.get("options") or "ABCDEFGHIJ") for r in g_rows]
        gold = [r["gold"] for r in rinfo["gate_drafts"]["rows"]]
        big_ans = [
            None if api.finish_reason(x) == "length" else tasks.parse(task, response_text(x), k)
            for x, k in zip(g_rec["G"], n_opts)
        ]
        short_ans = [tasks.parse(task, response_text(x), k) for x, k in zip(g_rec["S"], n_opts)]
        small_acc = float(np.mean([tasks.equal(task, g, r["answer"]) for g, r in zip(gold, g_rows)]))
        teacher_acc = float(np.mean([tasks.equal(task, g, b) for g, b in zip(gold, big_ans)]))
        short_acc = float(np.mean([tasks.equal(task, g, s) for g, s in zip(gold, short_ans)]))
        k_d = int(cell["D"].sum())
        cp_lo, cp_hi = clopper_pearson_interval(k_d, n)
        cg = cell["costs"]["G"]
        cg_mean = float(cg.mean())
        d = cell["D"]
        acc_p2_joint = gate.project_accept_batch(cell["scores"]["P2"], d, joint=True)[0]
        g_out = [float((x.get("usage") or {}).get("completion_tokens", 0)) for x in g_rec["G"]]
        g_reas = [
            float(((x.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            for x in g_rec["G"]
        ]
        v_in = [float((x.get("usage") or {}).get("prompt_tokens", 0)) for x in g_rec["V"]]
        rows.append(
            {
                "cell": key,
                "task": task,
                "teacher": teacher,
                "n": n,
                "small_acc": small_acc,
                "teacher_acc": teacher_acc,
                "short_acc": short_acc,
                "raw_D": k_d / n,
                "raw_D_cp95_lo": cp_lo,
                "raw_D_cp95_hi": cp_hi,
                "near_trivial": cp_lo <= PRIMARY_EPSILON,
                "raw_D9": float(cell["D9"].mean()),
                "g_parsed": sum(b is not None for b in big_ans),
                "g_trunc": sum(api.finish_reason(x) == "length" for x in g_rec["G"]),
                "s_parsed": sum(s is not None for s in short_ans),
                "s_trunc": sum(api.finish_reason(x) == "length" for x in g_rec["S"]),
                "logprob_share": cell["logprob_share"],
                "C_G_usd": cg_mean,
                "r_s": float(cell["costs"]["s"].mean() / cg_mean),
                "r_v": float(cell["costs"]["V"].mean() / cg_mean),
                "r_Sapi": float(cell["costs"]["Sapi"].mean() / cg_mean),
                "G_out_mean": float(np.mean(g_out)),
                "G_reas_mean": float(np.mean(g_reas)),
                "V_in_mean": float(np.mean(v_in)),
                "D0_cost_share": float(cg[d == 0].sum() / cg.sum()),
                "kappa_D0": float(cg[d == 0].mean() / cg_mean),
                "kappa_D1": float(cg[d == 1].mean() / cg_mean),
                "kappa_P2_joint": float(cg[acc_p2_joint].mean() / cg_mean) if acc_p2_joint.any() else None,
                "P2_joint_accept": float(acc_p2_joint.mean()),
                "auroc_P2": _safe_auroc((d == 0).astype(int), cell["scores"]["P2"]),
                "auroc_P3": _safe_auroc((d == 0).astype(int), cell["scores"]["P3"]),
                "auroc_P4": _safe_auroc((d == 0).astype(int), cell["scores"]["P4"]),
                "auroc_P6": _safe_auroc((d == 0).astype(int), cell["scores"]["P6"]),
                "auroc_P9": _safe_auroc((cell["D9"] == 0).astype(int), cell["scores"]["P9"]),
            }
        )
    return rows


def compute_diagnostics_joint_oos(gate_cells: dict, rt_cells: dict, l1: dict, ev: dict) -> tuple[list[dict], dict]:
    """Exploratory/diagnostic comparison: registered SPEC (k/n_acc) vs joint (k/n) vs real OOS LTT (RT200->GATE200)."""
    rows = []
    for key, cell_gt in gate_cells.items():
        cell_rt = rt_cells[key]
        st_rt_j = gate.gate_cell(cell_rt, n_boot=200, joint=True)
        st_gt_j = gate.gate_cell(cell_gt, n_boot=200, joint=True)
        g_mean = float(cell_gt["costs"]["G"].mean())
        oos = {}
        for m in gate.METHODS:
            th = ltt_threshold(cell_rt["scores"][m], gate.loss(cell_rt, m), PRIMARY_EPSILON)
            acc = accept(cell_gt["scores"][m], th)
            risk = float((acc & (gate.loss(cell_gt, m) == 1)).mean())
            ratio = float(gate.cost_of(m, acc, cell_gt["costs"]).mean() / g_mean)
            oos[m] = {"accept": float(acc.mean()), "risk": risk, "ratio": ratio}
        best_r_oos = min(gate.RIVALS, key=lambda r: oos[r]["ratio"])
        s_inf_oos = 100.0 * (1.0 - oos["P2"]["ratio"])
        m_oos = 100.0 * (oos[best_r_oos]["ratio"] - oos["P2"]["ratio"])

        p1_s = l1["cells"][key]["quantities"]["S_inf"]["point"]
        p1_m = l1["cells"][key]["quantities"]["M"]["point"]
        obs_s = ev["cells"][key]["observed"]["S_inf"]
        obs_m = ev["cells"][key]["observed"]["M"]
        rows.append(
            {
                "cell": key,
                "spec_pred_S_inf": p1_s,
                "spec_obs_S_inf": obs_s,
                "spec_err_S_inf": p1_s - obs_s,
                "spec_pred_M": p1_m,
                "spec_obs_M": obs_m,
                "spec_pred_label": l1["cells"][key]["label"],
                "spec_obs_label": ev["cells"][key]["label"],
                "spec_P2_acc_RT": l1["cells"][key]["projection"]["P2"],
                "spec_P2_acc_GATE": ev["cells"][key]["projection"]["P2"]["accept_rate"],
                "joint_RT_S_inf": st_rt_j["S_inf"],
                "joint_GATE_S_inf": st_gt_j["S_inf"],
                "joint_err_S_inf": st_rt_j["S_inf"] - st_gt_j["S_inf"],
                "joint_RT_M": st_rt_j["M"],
                "joint_GATE_M": st_gt_j["M"],
                "joint_RT_label": regime.regime_label(st_rt_j["S_inf"], st_rt_j["M"]),
                "joint_GATE_label": regime.regime_label(st_gt_j["S_inf"], st_gt_j["M"]),
                "joint_P2_acc_GATE": st_gt_j["projection"]["P2"]["accept_rate"],
                "joint_P9_acc_GATE": st_gt_j["projection"]["P9"]["accept_rate"],
                "joint_P9_ratio_GATE": st_gt_j["ratio"]["P9"],
                "joint_binding_rival": st_gt_j["binding_rival"],
                "oos_P2_acc": oos["P2"]["accept"],
                "oos_P2_risk": oos["P2"]["risk"],
                "oos_P2_S_inf": s_inf_oos,
                "oos_M": m_oos,
                "oos_best_rival": best_r_oos,
                "oos_P9_acc": oos["P9"]["accept"],
                "oos_P9_risk": oos["P9"]["risk"],
                "oos_P9_ratio": oos["P9"]["ratio"],
            }
        )
    s_err_j = [r["joint_err_S_inf"] for r in rows]
    m_err_j = [r["joint_RT_M"] - r["joint_GATE_M"] for r in rows]
    summary = {
        "spec_mean_signed_S_inf_err_pp": float(np.mean([r["spec_err_S_inf"] for r in rows])),
        "spec_mae_S_inf_M_pp": float(ev["hypotheses"]["H-R3"]["mae_pp"]),
        "spec_label_agree": int(ev["hypotheses"]["H-R2"]["agree"]),
        "joint_mean_signed_S_inf_err_pp": float(np.mean(s_err_j)),
        "joint_mae_S_inf_M_pp": float(np.mean(np.abs(s_err_j + m_err_j))),
        "joint_label_agree": sum(r["joint_RT_label"] == r["joint_GATE_label"] for r in rows),
    }
    return rows, summary


def compute_regex_t4_diagnostic(gate_cells: dict, raw: dict) -> list[dict]:
    """Diagnostic: strict frozen MMLU-Pro regex vs loose regex (markdown bold/boxed) on RT and GATE."""
    rows = []
    for block in ("router_train", "gate"):
        rkey_rows = "rt_rows" if block == "router_train" else "gate_rows"
        rkey_rec = "rt_rec" if block == "router_train" else "gate_rec"
        rkey_drafts = "rt_drafts" if block == "router_train" else "gate_drafts"
        sample_rows = raw["mmlu_pro|T1"][rkey_rows]
        n_opts = [len(r["options"]) for r in sample_rows]
        rows.append(
            {
                "block": block,
                "source": "small_draft",
                "n": len(sample_rows),
                "trunc": int(raw["mmlu_pro|T1"][rkey_drafts]["trunc"].sum()),
                "strict_parsed": sum(
                    tasks.parse("mmlu_pro", r["text"], k) is not None for r, k in zip(sample_rows, n_opts)
                ),
                "loose_parsed": sum(parse_loose_mmlu(r["text"], k) is not None for r, k in zip(sample_rows, n_opts)),
                "missed_by_strict": sum(
                    tasks.parse("mmlu_pro", r["text"], k) is None and parse_loose_mmlu(r["text"], k) is not None
                    for r, k in zip(sample_rows, n_opts)
                ),
                "strict_acc": None,
                "loose_acc": None,
                "strict_raw_D": None,
                "loose_raw_D": None,
                "loose_cond_S_inf": None,
                "loose_cond_M": None,
                "loose_cond_label": None,
                "loose_joint_S_inf": None,
                "loose_joint_M": None,
                "loose_joint_label": None,
            }
        )
        for teacher in regime.TEACHERS:
            key = f"mmlu_pro|{teacher}"
            g_rows = raw[key][rkey_rows]
            g_rec = raw[key][rkey_rec]["G"]
            s_rec = raw[key][rkey_rec]["S"]
            gold = [r["gold"] for r in raw[key][rkey_drafts]["rows"]]
            trunc = sum(api.finish_reason(x) == "length" for x in g_rec)
            strict_ans = [
                None if api.finish_reason(x) == "length" else tasks.parse("mmlu_pro", response_text(x), k)
                for x, k in zip(g_rec, n_opts)
            ]
            loose_ans = [
                None if api.finish_reason(x) == "length" else parse_loose_mmlu(response_text(x), k)
                for x, k in zip(g_rec, n_opts)
            ]
            small_ans = [r["answer"] for r in g_rows]
            short_ans = [tasks.parse("mmlu_pro", response_text(x), k) for x, k in zip(s_rec, n_opts)]
            d_strict = np.array([0.0 if (b is not None and b == s) else 1.0 for b, s in zip(strict_ans, small_ans)])
            d_loose = np.array([0.0 if (b is not None and b == s) else 1.0 for b, s in zip(loose_ans, small_ans)])
            d9_loose = np.array([0.0 if (b is not None and b == s) else 1.0 for b, s in zip(loose_ans, short_ans)])
            extra = {
                "loose_cond_S_inf": None,
                "loose_cond_M": None,
                "loose_cond_label": None,
                "loose_joint_S_inf": None,
                "loose_joint_M": None,
                "loose_joint_label": None,
            }
            if block == "gate" and teacher == "T4":
                cell_mod = dict(gate_cells[key], D=d_loose, D9=d9_loose)
                st_c = gate.gate_cell(cell_mod, n_boot=200, joint=False)
                st_j = gate.gate_cell(cell_mod, n_boot=200, joint=True)
                extra = {
                    "loose_cond_S_inf": st_c["S_inf"],
                    "loose_cond_M": st_c["M"],
                    "loose_cond_label": regime.regime_label(st_c["S_inf"], st_c["M"]),
                    "loose_joint_S_inf": st_j["S_inf"],
                    "loose_joint_M": st_j["M"],
                    "loose_joint_label": regime.regime_label(st_j["S_inf"], st_j["M"]),
                }
            rows.append(
                {
                    "block": block,
                    "source": key,
                    "n": len(g_rows),
                    "trunc": trunc,
                    "strict_parsed": sum(a is not None for a in strict_ans),
                    "loose_parsed": sum(a is not None for a in loose_ans),
                    "missed_by_strict": sum(a is None and b is not None for a, b in zip(strict_ans, loose_ans)),
                    "strict_acc": float(np.mean([a == g for a, g in zip(strict_ans, gold)])),
                    "loose_acc": float(np.mean([a == g for a, g in zip(loose_ans, gold)])),
                    "strict_raw_D": float(d_strict.mean()),
                    "loose_raw_D": float(d_loose.mean()),
                }
                | extra
            )
    return rows


def compute_s_truncation_diagnostic(raw: dict) -> list[dict]:
    """Diagnostic: S-call truncation at S_MAX_TOKENS=32 across all 6 cells (RT and GATE)."""
    rows = []
    for block in ("router_train", "gate"):
        rkey_rows = "rt_rows" if block == "router_train" else "gate_rows"
        rkey_rec = "rt_rec" if block == "router_train" else "gate_rec"
        rkey_drafts = "rt_drafts" if block == "router_train" else "gate_drafts"
        for task in regime.TASKS:
            for teacher in regime.TEACHERS:
                key = regime.cell_key(task, teacher)
                g_rows = raw[key][rkey_rows]
                s_rec = raw[key][rkey_rec]["S"]
                g_rec = raw[key][rkey_rec]["G"]
                n_opts = [len(r.get("options") or "ABCDEFGHIJ") for r in g_rows]
                gold = [r["gold"] for r in raw[key][rkey_drafts]["rows"]]
                short_ans = [tasks.parse(task, response_text(x), k) for x, k in zip(s_rec, n_opts)]
                big_ans = [
                    None if api.finish_reason(x) == "length" else tasks.parse(task, response_text(x), k)
                    for x, k in zip(g_rec, n_opts)
                ]
                s_out = [float((x.get("usage") or {}).get("completion_tokens", 0)) for x in s_rec]
                rows.append(
                    {
                        "block": block,
                        "cell": key,
                        "n": len(g_rows),
                        "s_parsed": sum(s is not None for s in short_ans),
                        "s_trunc": sum(api.finish_reason(x) == "length" for x in s_rec),
                        "s_out_mean": float(np.mean(s_out)),
                        "short_acc": float(np.mean([tasks.equal(task, g, s) for g, s in zip(gold, short_ans)])),
                        "raw_D9": float(
                            np.mean([0.0 if tasks.equal(task, b, s) else 1.0 for b, s in zip(big_ans, short_ans)])
                        ),
                    }
                )
    return rows


def compute_rs_sensitivity(gate_cells: dict) -> list[dict]:
    """Diagnostic: sensitivity of Study 4 GATE outcomes to local GPU cost scaling (0.0 to 1.0)."""
    rows = []
    for mode, joint in (("SPEC_cond", False), ("joint_LTT", True)):
        for key, cell in gate_cells.items():
            for scale in RS_SCALES:
                scaled_costs = dict(cell["costs"])
                for k in ("s", "s16", "self", "router"):
                    scaled_costs[k] = cell["costs"][k] * scale
                mod_cell = dict(cell, costs=scaled_costs)
                st = gate.gate_cell(mod_cell, n_boot=100, joint=joint)
                rows.append(
                    {
                        "projection_mode": mode,
                        "cell": key,
                        "local_cost_scale": scale,
                        "r_s_eff": float(scaled_costs["s"].mean() / scaled_costs["G"].mean()),
                        "r_v": st["r_v"],
                        "S_inf": st["S_inf"],
                        "M": st["M"],
                        "binding_rival": st["binding_rival"],
                        "label": regime.regime_label(st["S_inf"], st["M"]),
                    }
                )
    return rows


def compute_traffic_horizons(gate_cells: dict, ev: dict) -> list[dict]:
    """Analytical traffic horizons (S_inf, N_BE, N_15pct, net2000) for Study 4 (SPEC + joint) and R3."""
    rows = []
    # Study 4 GATE: registered SPEC and exploratory joint
    for mode, joint in (("Study 4 gate (SPEC registered)", False), ("Study 4 gate (joint exploratory)", True)):
        for key, cell in gate_cells.items():
            st = ev["cells"][key]["observed"] if not joint else gate.gate_cell(cell, n_boot=100, joint=True)
            cg = float(cell["costs"]["G"].mean())
            setup_ratio = gate.setup_usd(cell, gate.N_CAL) / cg
            h = traffic_horizons(st["S_inf"], setup_ratio)
            if not joint:
                assert abs(h["net2000_pct"] - ev["cells"][key]["net2000"]) < 1e-9
            rows.append({"study": mode, "setting": key, "n_cal": gate.N_CAL} | h)
    # R3 (prospective GSM8K check, n_cal = 200)
    r3_rep = read_json(R3_RUN / "report.json")
    for t in TEACHERS5:
        obs = r3_rep["teachers"][t]["observation"]
        n_cal = 200
        # R3 setup convention: n_cal * (C_G + C_V + C_s) = n_cal * (1 + r_v + r_s) * C_G
        setup_ratio = n_cal * (1.0 + float(obs["r_v"]) + float(obs["r_s"]))
        h = traffic_horizons(float(obs["saving_percent"]), setup_ratio)
        rows.append({"study": "R3 (GSM8K prospective)", "setting": f"{t}|gsm8k", "n_cal": n_cal} | h)
    return rows


def compute_gsm8k_contamination() -> list[dict]:
    """Advisor's 2-row GSM8K comparison: Study 2 official test (n=1,319) vs R3 prospective train (n=2,000)."""
    settings = (
        read_json(Path(S2_RUN) / "predictions_C.json")["settings"]
        | read_json(Path(S2_RUN) / "predictions_C_L5.json")["settings"]
    )
    r3_data = r3()
    s2_rows, r3_rows = [], []
    for t in TEACHERS5:
        s = settings[f"{t}|gsm8k"]
        test = load_setting(S2_RUN, s["model"], "gsm8k", "test", "C5", test_log_path=str(TEST_LOG))
        s2_rows.append(
            {
                "split": "Study 2 GSM8K official test (retrospective)",
                "teacher": t,
                "model": s["model"],
                "n": int(test["n"]),
                "small_acc": float(test["Zs"].mean()),
                "teacher_acc": float(test["Zl"].mean()),
                "raw_D": float(test["D"].mean()),
            }
        )
        t3 = r3_data["test"]["settings"][t]
        r3_rows.append(
            {
                "split": "R3 GSM8K train pool (prospective)",
                "teacher": t,
                "model": t3["model"],
                "n": int(t3["n"]),
                "small_acc": float(t3["Zs"].mean()),
                "teacher_acc": float(t3["Zl"].mean()),
                "raw_D": float(t3["D"].mean()),
            }
        )

    def _mean_row(label: str, items: list[dict]) -> dict:
        return {
            "split": label,
            "teacher": "MEAN (L1-L5)",
            "model": "5 teachers",
            "n": items[0]["n"],
            "small_acc": float(np.mean([x["small_acc"] for x in items])),
            "teacher_acc": float(np.mean([x["teacher_acc"] for x in items])),
            "raw_D": float(np.mean([x["raw_D"] for x in items])),
        }

    return s2_rows + [_mean_row("Study 2 GSM8K official test (retrospective)", s2_rows)] + r3_rows + [
        _mean_row("R3 GSM8K train pool (prospective)", r3_rows)
    ]


def build_full_rival_matrix(gate_cells: dict, l1: dict, ev: dict) -> tuple[list[dict], list[dict]]:
    """Combine Phase A rival_matrix.csv (25 settings) with Study 4 gate (6 settings x 11 methods)."""
    with open(PHASE_A_OUT / "rival_matrix.csv", newline="") as f:
        prev = list(csv.DictReader(f))
    s4_rows = []
    for key, cell in gate_cells.items():
        st = gate.gate_cell(cell, n_boot=100, joint=False)
        pred_s = l1["cells"][key]["quantities"]["S_inf"]["point"]
        pred_ratio_p2 = 1.0 - pred_s / 100.0
        for m in MATRIX_ROWS:
            if m == "P1":
                s4_rows.append(
                    {
                        "study": "Study 4 (gate)",
                        "setting": key,
                        "method": "P1",
                        "cost_ratio": 1.0,
                        "test_risk": 0.0,
                        "n_test": 200,
                        "accept_test": "",
                        "status": "measured",
                        "registered_pred_ratio": 1.0,
                        "note": "cost reference",
                    }
                )
            elif m in gate.METHODS:
                pred_r = (
                    pred_ratio_p2
                    if m == "P2"
                    else pred_ratio_p2 + l1["cells"][key]["quantities"][f"M_{m}"]["point"] / 100.0
                )
                s4_rows.append(
                    {
                        "study": "Study 4 (gate)",
                        "setting": key,
                        "method": m,
                        "cost_ratio": st["ratio"][m],
                        "test_risk": "",
                        "n_test": 200,
                        "accept_test": st["projection"][m]["accept_rate"],
                        "status": "projected (gate, n_cal=300)",
                        "registered_pred_ratio": pred_r,
                        "note": "SPEC gate projection on n=200 (no separate CAL/TEST split)",
                    }
                )
            elif m in ("P5", "P8"):
                s4_rows.append(
                    {
                        "study": "Study 4 (gate)",
                        "setting": key,
                        "method": m,
                        "cost_ratio": "",
                        "test_risk": "",
                        "n_test": 200,
                        "accept_test": "",
                        "status": "not measured: excluded by SPEC 4",
                        "registered_pred_ratio": "",
                        "note": "",
                    }
                )
            else:  # SD
                s4_rows.append(
                    {
                        "study": "Study 4 (gate)",
                        "setting": key,
                        "method": "SD",
                        "cost_ratio": "",
                        "test_risk": "",
                        "n_test": 200,
                        "accept_test": "",
                        "status": "not applicable: API teacher, no local large model",
                        "registered_pred_ratio": "",
                        "note": "",
                    }
                )
    return prev + s4_rows, s4_rows


def build_combined_regime_map(gate_cells: dict, l1: dict, ev: dict, out_path: Path) -> list[dict]:
    """Append the 6 prospective Study 4 gate points to Phase A's 25-point regime map and plot."""
    with open(PHASE_A_OUT / "regime_map.csv", newline="") as f:
        prev = list(csv.DictReader(f))
    # Parse numeric fields of Phase A rows cleanly for plotting.
    def _flt(v):
        return None if v in ("", None) else float(v)

    combined = []
    for r in prev:
        combined.append(
            {
                "study": r["study"],
                "setting": r["setting"],
                "task": r["task"],
                "r_v": _flt(r["r_v"]),
                "raw_D": _flt(r["raw_D"]),
                "S_inf": _flt(r["S_inf"]),
                "M": _flt(r["M"]),
                "M_all_rivals": _flt(r["M_all_rivals"]),
                "alpha_P2": _flt(r["alpha_P2"]),
                "alpha_best": _flt(r["alpha_best"]),
                "best_valid_rival": r["best_valid_rival"],
                "label": r["label"],
                "pred_S_inf": _flt(r["pred_S_inf"]),
                "pred_M": _flt(r["pred_M"]),
                "pred_label": r["pred_label"],
                "pred_group": r["pred_group"],
                "label_correct": r["label_correct"] == "True" if r["label_correct"] in ("True", "False") else None,
            }
        )
    for key, cell in gate_cells.items():
        task, _ = key.split("|")
        c_ev = ev["cells"][key]
        best_r = c_ev["binding_rival"]
        alpha_p2 = c_ev["projection"]["P2"]["accept_rate"]
        alpha_best = c_ev["projection"][best_r]["accept_rate"]
        combined.append(
            {
                "study": "Study 4 (gate)",
                "setting": key,
                "task": f"{task} (thinking)",
                "r_v": float(cell["costs"]["V"].mean() / cell["costs"]["G"].mean()),
                "raw_D": float(cell["D"].mean()),
                "S_inf": float(c_ev["observed"]["S_inf"]),
                "M": float(c_ev["observed"]["M"]),
                "M_all_rivals": float(c_ev["observed"]["M"]),
                "alpha_P2": float(alpha_p2),
                "alpha_best": float(alpha_best),
                "best_valid_rival": best_r,
                "label": c_ev["label"],
                "pred_S_inf": float(l1["cells"][key]["quantities"]["S_inf"]["point"]),
                "pred_M": float(l1["cells"][key]["quantities"]["M"]["point"]),
                "pred_label": c_ev["predicted_label"],
                "pred_group": "prospective (L1 locked before GATE)",
                "label_correct": c_ev["label"] == c_ev["predicted_label"],
            }
        )
    write_csv(out_path.with_suffix(".csv"), combined)
    _plot_combined_regime_map(combined, out_path)
    return combined


def _plot_combined_regime_map(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"VTE-PAYS": "#1b7837", "TIE": "#999999", "RIVAL-PAYS": "#b2182b", "NO-SAVING": "#2166ac"}
    markers = {"Study 2": "o", "Study 3": "s", "R3": "^", "Study 1": "D", "Study 4 (gate)": "*"}
    sizes = {"Study 4 (gate)": 135}
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.6))
    for r in rows:
        gap = (r["alpha_P2"] - r["alpha_best"]) if (r["alpha_P2"] is not None and r["alpha_best"] is not None) else None
        lc = r.get("label_correct")
        style = dict(
            c=colors.get(r["label"], "#ffffff"),
            marker=markers[r["study"]],
            s=sizes.get(r["study"], 55),
            edgecolors="k" if lc is True else ("#d95f02" if lc is False else "none"),
            linewidths=1.0 if r["study"] == "Study 4 (gate)" else 0.8,
            zorder=5 if r["study"] == "Study 4 (gate)" else 3,
        )
        if r["r_v"] is not None and gap is not None:
            ax[0].scatter(r["r_v"], gap, **style)
        ax[1].scatter(r["raw_D"], r["M"] if r["M"] is not None else r["M_all_rivals"], **style)
    x = np.linspace(0, 1.3, 50)
    ax[0].plot(x, x, "k--", lw=0.8, label="break-even gap = r_v (kappa = 1)")
    ax[0].set(
        xlabel="r_v = mean C_V / mean C_G",
        ylabel="acceptance gap alpha_P2 - alpha_best rival",
        title="(a) verification cost vs acceptance gap",
    )
    ax[1].axhspan(-regime.TIE_PP, regime.TIE_PP, color="#dddddd", zorder=0)
    ax[1].axvline(PRIMARY_EPSILON, color="k", ls=":", lw=0.8)
    ax[1].set(
        xscale="log",
        xlabel="raw P(D = 1) (log)",
        ylabel="M = margin vs best valid rival (pp of P1)",
        title="(b) raw disagreement vs margin",
    )
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=k) for k, c in colors.items()]
    handles += [
        plt.Line2D([], [], ls="", marker="o", mfc="white", color="k", label="not comparable (M vs all rivals)"),
        plt.Line2D([], [], ls="", marker="o", mfc="white", color="#d95f02", label="predicted label missed"),
    ]
    handles += [
        plt.Line2D([], [], ls="", marker=m, color="k", mfc="none", ms=9 if s == "Study 4 (gate)" else 6, label=s)
        for s, m in markers.items()
    ]
    ticks = [0.04, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6]
    ax[1].set_xticks(ticks, [str(t) for t in ticks])
    ax[1].minorticks_off()
    ax[1].legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax[0].legend(fontsize=7)
    fig.suptitle(
        "Regime map across all 31 settings (Studies 1-3 & R3 retrospective; Study 4 gate prospective); "
        "black edge = label correct",
        fontsize=8.8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = api.load_config()
    l1 = regime.require_lock(RUN, regime.L1_FILE)
    ev = read_json(OUT / "evaluation.json")

    integrity = verify_integrity(RUN, OUT)
    assert integrity["l1_matches_evaluation"] and integrity["l1_links_l0"], "lock hash mismatch"
    assert integrity["b1_b2_untouched"], "B1/B2 must remain untouched"
    assert integrity["total_bad_provider"] == 0, "unexpected provider fallback"

    gate_cells, rt_cells, raw = _load_gate_and_rt_cells(RUN, cfg, l1)
    cohort = compute_cohort(gate_cells, raw)
    write_csv(OUT / "cohort.csv", cohort)

    joint_oos_rows, joint_summary = compute_diagnostics_joint_oos(gate_cells, rt_cells, l1, ev)
    write_csv(OUT / "diagnostics_joint_oos.csv", joint_oos_rows)

    regex_rows = compute_regex_t4_diagnostic(gate_cells, raw)
    write_csv(OUT / "diagnostics_regex_t4.csv", regex_rows)

    s_trunc_rows = compute_s_truncation_diagnostic(raw)
    write_csv(OUT / "diagnostics_s_truncation.csv", s_trunc_rows)

    rs_rows = compute_rs_sensitivity(gate_cells)
    write_csv(OUT / "diagnostics_sensitivity_rs.csv", rs_rows)

    horizons = compute_traffic_horizons(gate_cells, ev)
    write_csv(OUT / "traffic_horizons.csv", horizons)

    gsm8k_rows = compute_gsm8k_contamination()
    write_csv(OUT / "gsm8k_contamination_check.csv", gsm8k_rows)

    full_matrix, s4_matrix = build_full_rival_matrix(gate_cells, l1, ev)
    write_csv(OUT / "rival_matrix_full.csv", full_matrix)

    combined_map = build_combined_regime_map(gate_cells, l1, ev, OUT / "regime_map_all.png")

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
    (OUT / "closeout_summary.json").write_text(json.dumps(jsonable(summary), indent=2, sort_keys=True) + "\n")
    ok_keys = (
        "l1_matches_evaluation",
        "l1_links_l0",
        "b1_b2_untouched",
        "all_rt_after_l0",
        "all_rt_before_l1",
        "all_gate_after_l1",
    )
    print(
        json.dumps(
            {
                "integrity_ok": all(integrity[k] for k in ok_keys),
                "verdict": ev["verdict"],
                "joint_summary": joint_summary,
                "matrix_rows": len(full_matrix),
                "regime_map_rows": len(combined_map),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
