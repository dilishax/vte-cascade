"""Study 4 regime test (SPEC 2, 5, 6, 7, 10, 11): block guard, cross-fitting, locks L0/L1, the GATE
evaluator, regime labels, the registered hypotheses H-R1..H-R5 and the gate verdict.

Integrity order (SPEC 11): SPEC freeze -> manifest -> probe -> lock L0 -> ROUTER-TRAIN calls -> lock L1
-> GATE calls -> evaluation. ``freeze`` = write, SHA-256, ``ots stamp``, git commit. The GATE evaluator
(``evaluate_gate``) refuses to run unless ``predictions_L1.json`` exists and matches its recorded hash.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..core.scorers import (
    apply_logistic_scorer,
    apply_pca_logistic_scorer,
    fit_logistic_scorer,
    fit_pca_logistic_scorer,
)
from ..core.stats import bootstrap_indices, percentile_ci
from ..deployment_feasibility.r3_sample import digest, read_json, write_json
from . import gate

TEACHERS = ["T1", "T2", "T4"]  # T3 dropped (advisor D6)
TASKS = ["math", "mmlu_pro"]
CELLS = [(task, teacher) for task in TASKS for teacher in TEACHERS]
DEV_BLOCKS = ("probe", "router_train", "gate", "unlabeled")
RESERVED_BLOCKS = ("b1_cal", "b1_test", "b2_cal", "b2_test")  # assigned in the manifest, never read here
TIE_PP = 2.0  # SPEC 2: fixed tie zone, never changed
N_FOLDS = 5
CROSSFIT_SEED = 20261205
N_GATE = 200
PI_SEED = 20261214
SPEND_STOP_USD = 9.50  # SPEC 10: the client stops before any call that could cross this
REQUOTE_STOP_USD = 8.50  # SPEC 10: re-quote after the probe; above this the run stops and asks
OTS = os.environ.get("OTS_BIN", str(Path(sys.executable).with_name("ots")))  # the venv's opentimestamps-client
L0_FILE, L1_FILE = "predictions_L0.json", "predictions_L1.json"
H_R1_SHARE, H_R3_MAE = 0.80, 3.0


# ---------------------------------------------------------------- blocks
def load_block(run: Path, task: str, block: str) -> list[dict]:
    """Rows of one development block, after the manifest hash check. B1/B2 are refused."""
    if block in RESERVED_BLOCKS or block not in DEV_BLOCKS:
        raise PermissionError(f"block {block!r} is not readable in the gate stage (B1/B2 are reserved)")
    manifest = read_json(run / "manifest.json")
    if digest(run / "manifest.json") != read_json(run / "manifest-lock.json")["sha256"]:
        raise PermissionError("manifest.json differs from its lock")
    path = run / "inputs" / f"{task}_{block}.json"
    if digest(path) != manifest["input_sha256"][path.name]:
        raise PermissionError(f"{path.name} differs from the manifest")
    return read_json(path)


# ---------------------------------------------------------------- P3 / P4 routers
def fit_router(kind: str, x: np.ndarray, d: np.ndarray) -> dict:
    """P3: LR on S1-S6; P4: PCA32 + LR on the prompt hidden mean. Label 1 - D (as Study 2)."""
    fit = fit_logistic_scorer if kind == "P3" else fit_pca_logistic_scorer
    return fit(np.asarray(x, float), 1 - np.asarray(d, float))


def apply_router(kind: str, x: np.ndarray, model: dict) -> np.ndarray:
    apply = apply_logistic_scorer if kind == "P3" else apply_pca_logistic_scorer
    return apply(np.asarray(x, float), model)


def crossfit_scores(kind: str, x: np.ndarray, d: np.ndarray, k: int = N_FOLDS, seed: int = CROSSFIT_SEED):
    """SPEC 6: ROUTER-TRAIN scores of P3/P4 from k-fold cross-fitting (each question scored by a model
    that never saw it) and the final model fitted on all questions (frozen for GATE)."""
    x, d = np.asarray(x, float), np.asarray(d, float)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(d)), k)
    scores = np.empty(len(d))
    for fold in folds:
        train = np.setdiff1d(np.arange(len(d)), fold)
        scores[fold] = apply_router(kind, x[fold], fit_router(kind, x[train], d[train]))
    return scores, fit_router(kind, x, d)


# ---------------------------------------------------------------- labels
def regime_label(s_inf: float, m: float, tie: float = TIE_PP) -> str:
    """SPEC 2 regime label from point values (percent / pp of P1 cost)."""
    if s_inf <= 0:
        return "NO-SAVING"
    if m >= tie:
        return "VTE-PAYS"
    if m <= -tie:
        return "RIVAL-PAYS"
    return "TIE"


# ---------------------------------------------------------------- spend guard
def requote_check(spent_usd: float, remaining_quote_usd: float, stop_at: float = REQUOTE_STOP_USD) -> dict:
    """SPEC 10: after the probe, spent + re-quoted remaining gate cost must be <= USD 8.50."""
    total = float(spent_usd) + float(remaining_quote_usd)
    return {"spent": spent_usd, "remaining": remaining_quote_usd, "total": total, "ok": total <= stop_at}


def remaining_quote(tokens: dict, price: dict, n_questions: int) -> float:
    """USD of G + V + S on ``n_questions`` questions from mean probe token counts and USD/1M prices."""
    per_q = sum(tokens[f"{c}_in"] * price["in"] + tokens[f"{c}_out"] * price["out"] for c in ("G", "V", "S"))
    return per_q * n_questions / 1e6


def guarded_client(config: dict, key: str, spent_usd: float, concurrency: int = 8):
    """``api_client.Client`` with the hard stop at USD 9.50 cumulative (Study 4 key cap is USD 10.00)."""
    from ..providers.api_client import Client

    if spent_usd >= SPEND_STOP_USD:
        raise RuntimeError(f"spend {spent_usd:.2f} USD has reached the stop at {SPEND_STOP_USD} USD")
    return Client(config["api_base"], key, config, SPEND_STOP_USD, spent_usd, concurrency)


# ---------------------------------------------------------------- freeze / locks
def freeze(paths: list[Path], message: str, repo: Path = Path(".")) -> dict:
    """Write is done by the caller; here: SHA-256 of every file, ``ots stamp`` and one git commit."""
    hashes = {str(p): digest(p) for p in paths}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([OTS, "stamp", *map(str, paths)], check=True, env=env)
    files = [str(p) for p in paths] + [f"{p}.ots" for p in paths]
    subprocess.run(["git", "-C", str(repo), "add", "-f", "--", *files], check=True)  # runs/ is git-ignored
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", message], check=True)
    return hashes


def write_lock(run: Path, name: str, record: dict) -> str:
    """Write a prediction file once and its ``<stem>-lock.json`` (SHA-256). Refuses to overwrite."""
    path = run / name
    if path.exists():
        raise ValueError(f"{name} exists: a lock is written once")
    write_json(path, record)
    sha = digest(path)
    write_json(run / name.replace(".json", "-lock.json"), {"sha256": sha})
    return sha


def require_lock(run: Path, name: str) -> dict:
    path, lock = run / name, run / name.replace(".json", "-lock.json")
    if not path.exists() or not lock.exists():
        raise PermissionError(f"refused: {name} or its lock is missing")
    if digest(path) != read_json(lock)["sha256"]:
        raise PermissionError(f"refused: {name} differs from its lock")
    return read_json(path)


# ---------------------------------------------------------------- lock L0 (label-free)
def l0_cell(tokens: dict, price: dict, local_usd: dict) -> dict:
    """SPEC 6 L0 numbers of one cell from probe token means, USD/1M prices and local USD per question.

    ``r_R`` is the rival's per-question overhead relative to P2's shared draft, as a share of C_G:
    P3 s16, P6 self, P7 S - nothing else, P9 S minus the draft it does not pay, P4 router minus the
    draft (first order: P4 is charged the draft on accepted questions only), ACC-ALL 0. Then
    Delta-alpha*_R = r_v - r_R is the acceptance gap VtE needs to break even with kappa = 1.
    """
    usd = lambda c: (tokens[f"{c}_in"] * price["in"] + tokens[f"{c}_out"] * price["out"]) / 1e6  # noqa: E731
    c_g = usd("G")
    r_v, r_s_api = usd("V") / c_g, usd("S") / c_g
    loc = {k: float(v) / c_g for k, v in local_usd.items()}
    r_rival = {
        "P3": loc["s16"],
        "P4": loc["router"] - loc["s"],
        "P6": loc["self"],
        "P7": r_s_api,
        "P9": r_s_api - loc["s"],
        "ACC-ALL": 0.0,
    }
    return {
        "price_usd_per_1m": dict(price),
        "r": price["out"] / price["in"],
        "probe_tokens": dict(tokens),
        "C_G_usd": c_g,
        "r_v": r_v,
        "r_s": loc["s"],
        "r_R": r_rival,
        "delta_alpha_star": {m: r_v - r for m, r in r_rival.items()},
    }


L0_CLAIMS = [
    "(i) within each task, the measured gate margin M is ordered inversely to r_v across T1, T2, T4",
    "(ii) T4 (low r) is predicted not VTE-PAYS in both tasks",
]


def l0_record(cells: dict[str, dict]) -> dict:
    return {"lock": "L0", "cells": cells, "claims": L0_CLAIMS, "tie_pp": TIE_PP}


# ---------------------------------------------------------------- lock L1 (ROUTER-TRAIN)
def quantity_names(methods: list[str] = gate.METHODS) -> list[str]:
    return ["S_inf"] + [f"M_{r}" for r in methods if r != "P2"] + ["M"]


def _vector(st: dict, methods: list[str]) -> np.ndarray:
    """(B, Q) array of S_inf, every M_R and M from ``gate._stats`` output."""
    return np.column_stack([st["S_inf"]] + [st["M_R"][r] for r in methods if r != "P2"] + [st["M"]])


def projected_draws(cell: dict, methods: list[str] = gate.METHODS, n_boot: int = gate.N_BOOT, seed: int = PI_SEED):
    """Point values and bootstrap draws (thresholds re-chosen in each resample) of every quantity."""
    n = len(cell["D"])
    idx = np.arange(n)[None]
    point_acc = {m: gate.project_accept_batch(cell["scores"][m], gate.loss(cell, m)) for m in methods}
    point = _vector(gate._stats(cell, idx, point_acc), methods)[0]
    b_idx = np.array(bootstrap_indices(n, seed=seed, n_boot=n_boot))
    b_acc = {
        m: gate.project_accept_batch(np.asarray(cell["scores"][m], float)[b_idx], gate.loss(cell, m)[b_idx])
        for m in methods
    }
    return point, _vector(gate._stats(cell, b_idx, b_acc), methods)


def predict_cell(cell: dict, methods: list[str] = gate.METHODS, n_boot: int = gate.N_BOOT, seed: int = PI_SEED):
    """SPEC 6 L1 prediction of one cell from ROUTER-TRAIN (local costs already set from UNLABELED).

    95% PI: a bootstrap draw of the ROUTER-TRAIN estimate plus an independent, centred draw of the
    GATE sampling noise at n = 200 (the same projection on another resample; ROUTER-TRAIN and GATE
    both have 200 questions). Noise floor of a quantity = mean |difference of two independent
    n = 200 estimates| = mean |draw_b - draw_pi(b)| (sampling noise alone, no model error).
    """
    point, draws = projected_draws(cell, methods, n_boot, seed)
    rng = np.random.default_rng(seed + 1)
    other = draws[rng.permutation(len(draws))]
    pi_draws = draws + (other - other.mean(0))
    names = quantity_names(methods)
    out = {}
    for j, q in enumerate(names):
        out[q] = {
            "point": float(point[j]),
            "pi95": percentile_ci(pi_draws[:, j]),
            "noise_floor_abs": float(np.mean(np.abs(draws[:, j] - other[:, j]))),
        }
    return {
        "quantities": out,
        "label": regime_label(out["S_inf"]["point"], out["M"]["point"]),
        "binding_rival": min((q for q in names if q.startswith("M_")), key=lambda q: out[q]["point"])[2:],
        "projection": {
            m: float(gate.project_accept_batch(cell["scores"][m], gate.loss(cell, m)).mean()) for m in methods
        },
        "n": len(cell["D"]),
        "r_v": float(cell["costs"]["V"].mean() / cell["costs"]["G"].mean()),
    }


def noise_floor(l1_cells: dict) -> float:
    """SPEC 6 noise floor of H-R3: mean over cells of the noise floors of S_inf and M."""
    return float(np.mean([c["quantities"][q]["noise_floor_abs"] for c in l1_cells.values() for q in ("S_inf", "M")]))


def l1_record(l0_sha256: str, cells: dict[str, dict], router_sha256: dict) -> dict:
    return {
        "lock": "L1",
        "predictions_L0_sha256": l0_sha256,
        "router_models_sha256": router_sha256,
        "cells": cells,
        "noise_floor_pp": noise_floor(cells),
        "tie_pp": TIE_PP,
        "projection": "deployment_feasibility.gate.project_acceptance(n_cal=300, eps=0.05, whole_score_groups=True)",
    }


# ---------------------------------------------------------------- GATE evaluation (SPEC 7)
def cell_key(task: str, teacher: str) -> str:
    return f"{task}|{teacher}"


def evaluate_gate(run: Path, gate_cells: dict[str, dict], meta: dict[str, dict], n_boot: int = gate.N_BOOT) -> dict:
    """Evaluate the GATE block once. ``gate_cells``: {cell key: gate cell (P3/P4 scored by the frozen
    ROUTER-TRAIN models)}; ``meta``: {cell key: probe_passed}. Refuses without the L1 lock and its hash."""
    l1 = require_lock(run, L1_FILE)
    l0 = require_lock(run, L0_FILE)
    if l1["predictions_L0_sha256"] != digest(run / L0_FILE):
        raise PermissionError("refused: predictions_L1.json names another L0 file")
    cells, rows = {}, []
    for key, cell in gate_cells.items():
        st = gate.gate_cell(cell, n_boot=n_boot)
        _, draws = projected_draws(cell, n_boot=n_boot, seed=gate.GO_SEED)
        names = quantity_names()
        m80 = np.percentile(draws[:, names.index("M")], [10, 90]).tolist()
        observed = {"S_inf": st["S_inf"], "M": st["M"]} | {f"M_{r}": v for r, v in st["M_R"].items()}
        pred = l1["cells"][key]
        go = gate.go_rule(st, meta[key]["probe_passed"], cell["logprob_share"], cell["trunc_share"])
        cells[key] = {
            "observed": observed,
            "label": regime_label(st["S_inf"], st["M"]),
            "predicted_label": pred["label"],
            "M_80": m80,
            "LB80": st["LB80"],
            "net2000": st["net2000"],
            "binding_rival": st["binding_rival"],
            "projection": st["projection"],
            "go": go,
            "api_latency_s": gate.api_latency(cell),  # descriptive only, not a criterion
            "S_inf_draws": draws[:, 0],
        }
        for q, o in observed.items():
            if q == "M":  # H-R1 covers S_inf and each M_R (M is their minimum)
                continue
            p = pred["quantities"][q]
            rows.append(
                {"cell": key, "q": q, "pred": p["point"], "obs": o, "inside": p["pi95"][0] <= o <= p["pi95"][1]}
            )
    hyp = hypotheses(l0, l1, cells, rows)
    for c in cells.values():
        del c["S_inf_draws"]
    verdict = {2: "REGIME-SUPPORTED", 1: "REGIME-PARTIAL", 0: "REGIME-NOT-SUPPORTED"}[
        sum(hyp[h]["status"] == "met" for h in ("H-R1", "H-R2"))
    ]
    go_cells = [
        {"task": k.split("|")[0], "teacher": k.split("|")[1], "go": c["go"]["go"], "LB80": c["LB80"]}
        for k, c in cells.items()
    ]
    return {
        "l1_sha256": digest(run / L1_FILE),
        "cells": cells,
        "rows": rows,
        "hypotheses": hyp,
        "verdict": verdict,
        "selection": gate.select_cells(go_cells),
    }


def hypotheses(l0: dict, l1: dict, cells: dict, rows: list[dict]) -> dict:
    k = len(cells)
    inside = sum(r["inside"] for r in rows)
    h1 = {"inside": inside, "n": len(rows), "share": inside / len(rows) if rows else float("nan")}
    h1["status"] = "met" if rows and h1["share"] >= H_R1_SHARE else "not met"
    h1["note"] = "quantities of one cell share the same GATE questions"

    agree = [key for key, c in cells.items() if c["label"] == c["predicted_label"]]
    need = math.ceil(5 / 6 * k)
    clear = [key for key, c in cells.items() if c["M_80"][0] >= TIE_PP or c["M_80"][1] <= -TIE_PP]
    h2 = {
        "agree": len(agree),
        "k": k,
        "needed": need,
        "status": "met" if len(agree) >= need else "not met",
        "clear_cells": len(clear),
        "agree_on_clear_cells": sum(key in agree for key in clear),
    }

    err = {
        key: {q: l1["cells"][key]["quantities"][q]["point"] - c["observed"][q] for q in ("S_inf", "M")}
        for key, c in cells.items()
    }
    mae = float(np.mean([abs(v) for e in err.values() for v in e.values()]))
    h3 = {"mae_pp": mae, "noise_floor_pp": l1["noise_floor_pp"], "status": "met" if mae <= H_R3_MAE else "not met"}

    # owner decision E7 (2026-12-14): the L1 prediction is locked and fixed, so the 95% CI carries the
    # GATE sampling noise only: signed error minus the mean over cells of the centred GATE bootstrap draws.
    signed = float(np.mean([e["S_inf"] for e in err.values()]))
    gate_noise = np.mean([c["S_inf_draws"] - c["S_inf_draws"].mean() for c in cells.values()], axis=0)
    ci = percentile_ci(signed - gate_noise)
    h4 = {"mean_signed_error_pp": signed, "ci95": ci, "status": "met" if ci[0] <= 0 <= ci[1] else "not met"}

    rv = {key: l0["cells"][key]["r_v"] for key in cells}
    m = {key: c["observed"]["M"] for key, c in cells.items()}
    rho = {}
    for task in TASKS:
        keys = [key for key in cells if key.startswith(task + "|")]
        rho[task] = float(spearmanr([rv[x] for x in keys], [m[x] for x in keys])[0]) if len(keys) >= 3 else None
    rho["all"] = float(spearmanr(list(rv.values()), list(m.values()))[0]) if k >= 3 else None
    t4 = [key for key in cells if key.endswith("|T4")]
    claim2 = (
        "not comparable"
        if len(t4) < 2
        else "met" if all(cells[key]["label"] != "VTE-PAYS" for key in t4) else "not met"
    )
    h5 = {"spearman_rv_M": rho, "claim_ii_T4_not_VTE_PAYS": claim2, "status": claim2}
    return {"H-R1": h1, "H-R2": h2, "H-R3": h3, "H-R4": h4, "H-R5": h5}
