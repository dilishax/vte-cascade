"""Study 4 Stage 0 (SPEC 9): offline checks on the saved Study 2 data. CPU only, no new data.

0a  decomposition of the Study 2 margins and the TEST-oracle diagnostic on MATH;
0b  simulation of the GO rule (gate 200 -> CAL 300 / TEST 2000) re-priced at each candidate teacher;
0d  LTT audit (tie groups, jitter robustness, P6 re-split).
Study 2 TEST is read retrospectively (Study 2 is closed); every read is logged in ``test_loads.log``.
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import zlib
from pathlib import Path

import numpy as np

from ..api_cost.methods import api_cost_scores
from ..api_cost.setting import load_setting
from ..core.ltt import PRIMARY_EPSILON, accept, ltt_threshold, resplit_test
from . import confirm, gate

RUN = "runs/study2"
OUT = Path("results/study4/stage0")
S2_METHODS = ["P2", "P3", "P4", "P6", "P7"]  # P9 needs a teacher short answer with logprobs: not in Study 2
ALL_S2 = ["P2", "P3", "P4", "P5", "P6", "P7", "P8"]
# SPEC 3 draft prices (USD / 1M, in, out) and SPEC 8 assumed thinking lengths (MATH output tokens)
CANDIDATES = {"T1": (0.036, 0.50), "T2": (0.06, 0.36), "T3": (0.10, 0.75), "T4": (0.14, 0.40)}
THINK_LEN = {"T1": 4000, "T2": 5000, "T3": 2500, "T4": 4500}
SIM_SEED = 20261206
N_GATE = 200


def study2_settings(run: str = RUN) -> dict:
    """{key: (prediction setting, CAL table, TEST table, CAL scores, TEST scores)} for the 15 settings."""
    settings = (
        json.load(open(f"{run}/predictions_C.json"))["settings"]
        | json.load(open(f"{run}/predictions_C_L5.json"))["settings"]
    )
    log = str(OUT / "test_loads.log")
    out = {}
    for key, s in settings.items():
        cal = load_setting(run, s["model"], s["ds"], "cal", "C5", test_log_path=log)
        test = load_setting(run, s["model"], s["ds"], "test", "C5", test_log_path=log)
        out[key] = (s, cal, test, api_cost_scores(cal, s["scorers"]), api_cost_scores(test, s["scorers"]))
    return out


def cell_of(table: dict, scores: dict, prices: tuple[float, float] | None = None, g_out_scale: float = 1.0) -> dict:
    """A ``study4.gate`` cell from a Study 2 table, optionally re-priced (USD per 1M) and with G output scaled."""
    costs = dict(table["C"])
    if prices is not None:
        p_in, p_out = prices[0] / 1e6, prices[1] / 1e6
        costs["G"] = table["G_in"] * p_in + table["G_out"] * g_out_scale * p_out
        costs["V"] = table["V_in"] * p_in + table["V_out"] * p_out
        costs["Sapi"] = table["S_in"] * p_in + table["S_out"] * p_out
    return {"D": table["D"], "scores": {m: np.asarray(v, float) for m, v in scores.items()}, "costs": costs}


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 0a
def decompose(cell: dict, t: dict, rival: str) -> dict:
    """Exact split of M_R = 100 [(acceptance term) - r_v + r_R] and the first-order kappa = 1 version."""
    c, g = cell["costs"], cell["costs"]["G"]
    a2, ar = accept(cell["scores"]["P2"], t["P2"]), accept(cell["scores"][rival], t[rival])
    gm = g.mean()
    acc_term = ((a2 * g).mean() - (ar * g).mean()) / gm
    alpha2, alphar = a2.mean(), ar.mean()
    r_v = c["V"].mean() / gm
    over = {"P3": c["s16"], "P6": c["self"], "P7": c["Sapi"], "P4": c["router"] - (~ar) * c["s"]}[rival]
    r_r = over.mean() / gm
    return {
        "alpha_P2": alpha2,
        "alpha_R": alphar,
        "kappa": acc_term / (alpha2 - alphar) if alpha2 != alphar else float("nan"),
        "r_v": r_v,
        "r_R": r_r,
        "M_exact": 100 * (acc_term - r_v + r_r),
        "M_kappa1": 100 * ((alpha2 - alphar) - r_v + r_r),
    }


def part_0a(data: dict) -> dict:
    rows, oracle_rows, curve_rows = [], [], []
    for key, (s, cal, test, sc, st) in data.items():
        cc, tc = cell_of(cal, sc), cell_of(test, st)
        t = confirm.thresholds(cc, ALL_S2)
        r_test = confirm.ratios(tc, t)
        for rival in ("P3", "P4", "P6", "P7"):
            on_cal, on_test = decompose(cc, t, rival), decompose(tc, t, rival)
            rows.append(
                {"setting": key, "model": s["model"], "rival": rival}
                | {f"cal_{k}": v for k, v in on_cal.items()}
                | {f"test_{k}": v for k, v in on_test.items()}
                | {
                    "M_obs_test": 100 * (r_test[rival] - r_test["P2"]),
                    "err_cal_pred": on_cal["M_exact"] - on_test["M_exact"],
                    "err_kappa1_test": on_test["M_kappa1"] - on_test["M_exact"],
                }
            )
        if s["ds"] == "math":
            diag = confirm.oracle_diagnostic(tc, ALL_S2)
            for m, d in diag.items():
                a = accept(tc["scores"][m], t[m])
                oracle_rows.append(
                    {
                        "setting": key,
                        "model": s["model"],
                        "method": m,
                        "cal_t": t[m],
                        "cal_t_test_risk": float((a & (tc["D"] == 1)).mean()),
                        "cal_t_test_ratio": r_test[m],
                        "oracle_t": d["oracle"]["t"],
                        "oracle_accept": d["oracle"]["accept"],
                        "oracle_risk": d["oracle"]["risk"],
                        "oracle_ratio": d["oracle"]["ratio"],
                    }
                )
                curve_rows += [{"setting": key, "method": m} | p for p in d["curve"]]
    write_csv(OUT / "0a_decomposition.csv", rows)
    write_csv(OUT / "0a_oracle_math.csv", oracle_rows)
    write_csv(OUT / "0a_oracle_curves_math.csv", curve_rows)
    return {"decomposition": rows, "oracle": oracle_rows}


def part_0a_criteria(data: dict) -> list[dict]:
    """The Study 4 criteria C1, C2a, C2b applied retrospectively to the 5 Study 2 MATH settings
    (CAL 500 thresholds, TEST 500, rivals P3, P4, P6, P7; P9 not available)."""
    rows = []
    for key, (s, cal, test, sc, st) in data.items():
        if s["ds"] != "math":
            continue
        cc, tc = cell_of(cal, sc), cell_of(test, st)
        ev = confirm.evaluate(cc, tc, confirm.thresholds(cc, S2_METHODS))
        m = ev["methods"]
        rows.append(
            {
                "setting": key,
                "model": s["model"],
                "P2_risk": m["P2"]["risk"],
                "C1": ev["C1"]["status"],
                "C1_resplit_violation": ev["C1"]["resplit"]["violation"],
                "C2a_net2000": ev["C2a"]["net2000"],
                "C2a": ev["C2a"]["status"],
                "labels": " ".join(f"{k}:{v['label']}({v['risk']:.3f})" for k, v in m.items() if k != "P2"),
                "best_valid_rival": ev["C2b"].get("best_valid_rival"),
                "C2b_margin": ev["C2b"].get("margin"),
                "C2b_ci95": ev["C2b"].get("ci95"),
                "C2b": ev["C2b"]["status"],
                "margin_vs_best_rival_ignoring_labels": 100
                * (min(m[r]["ratio"] for r in gate.RIVALS if r in m) - m["P2"]["ratio"]),
            }
        )
    write_csv(OUT / "0a_criteria_math_retrospective.csv", rows)
    return rows


# ---------------------------------------------------------------- 0d
def jitter_check(scores: np.ndarray, d: np.ndarray, seed: int = 0, tol: float = 1e-8) -> dict:
    """t_hat with and without a 1e-9 x N(0,1) jitter (fixed seed).

    Tie groups use a 1e-8 tolerance: rounded provider log-probs give values that differ by ~1e-11.
    Status ``unchanged``: the jittered threshold is in the tie group of t_hat (or both accept nothing).
    ``discrete tie split``: it is inside one other tie group and every changed decision is in that
    group (jitter splits a tie that plain LTT never splits). ``FAIL`` otherwise.
    """
    scores = np.asarray(scores, float)
    t = ltt_threshold(scores, d, PRIMARY_EPSILON)
    jittered = scores + 1e-9 * np.random.default_rng(seed).standard_normal(len(scores))
    tj = ltt_threshold(jittered, d, PRIMARY_EPSILON)
    orig_of_tj = None if tj is None else float(scores[np.flatnonzero(jittered == tj)[0]])
    changed = accept(scores, t) != accept(jittered, tj)
    near = lambda v: np.zeros(len(scores), bool) if v is None else np.abs(scores - v) <= tol  # noqa: E731
    if (t is None and tj is None) or (t is not None and orig_of_tj is not None and abs(orig_of_tj - t) <= tol):
        status = "unchanged"
    elif not (changed & ~near(orig_of_tj) & ~near(t)).any():
        status = "discrete tie split"
    else:
        status = "FAIL"
    return {
        "t_hat": t,
        "tie_group": int(near(t).sum()),
        "t_hat_jitter_orig_value": orig_of_tj,
        "tie_group_of_jitter_t": int(near(orig_of_tj).sum()),
        "accept_changed": int(changed.sum()),
        "status": status,
    }


def part_0d(data: dict) -> dict:
    rows, p6 = [], []
    for key, (s, cal, test, sc, st) in data.items():
        for m in ALL_S2:
            j = jitter_check(sc[m], cal["D"])
            rows.append(
                {"setting": key, "method": m, "n_cal": cal["n"], "distinct_cal_scores": int(len(np.unique(sc[m])))} | j
            )
        if s["ds"] == "math":
            t = ltt_threshold(sc["P6"], cal["D"], PRIMARY_EPSILON)
            rs = resplit_test(np.r_[sc["P6"], st["P6"]], np.r_[cal["D"], test["D"]], [PRIMARY_EPSILON], [300])[0]
            p6.append(
                {
                    "setting": key,
                    "model": s["model"],
                    "t_hat": t,
                    "cal_risk": float((accept(sc["P6"], t) & (cal["D"] == 1)).mean()),
                    "test_risk": float((accept(st["P6"], t) & (test["D"] == 1)).mean()),
                    "test_accept": float(accept(st["P6"], t).mean()),
                    "resplit_violation": rs["violation"],
                    "resplit_mean_risk": rs["risk"],
                    "resplit_mean_accept": rs["accept"],
                }
            )
    write_csv(OUT / "0d_ltt_ties_jitter.csv", rows)
    write_csv(OUT / "0d_p6_resplit.csv", p6)
    return {"ties": rows, "p6": p6}


# ---------------------------------------------------------------- 0b
_POP: dict = {}


def _replicate(args: tuple) -> dict:
    cfg, rep = args
    pop = _POP[cfg]
    n = len(pop["D"])
    rng = np.random.default_rng([SIM_SEED, zlib.crc32(cfg.encode()), rep])
    blocks = [rng.integers(0, n, k) for k in (N_GATE, gate.N_CAL, gate.N_DEPLOY)]
    g_cell, c_cell, t_cell = (
        dict(confirm.sub(pop, i), costs={k: v[i] for k, v in pop["costs"].items()}) for i in blocks
    )
    st = gate.gate_cell(g_cell, S2_METHODS, seed=rep)
    sj = gate.gate_cell(g_cell, S2_METHODS, seed=rep, joint=True)
    t = confirm.thresholds(c_cell, S2_METHODS)
    ev = confirm.evaluate(c_cell, t_cell, t, resplit=False, n_boot=gate.N_BOOT, seed=rep)
    r = ev["methods"]
    valid = [m for m in gate.RIVALS if m in r and r[m]["label"] == "valid"]
    return {
        "config": cfg,
        "rep": rep,
        "M": st["M"],
        "LB80": st["LB80"],
        "S_inf": st["S_inf"],
        "net2000": st["net2000"],
        "j_M": sj["M"],
        "j_LB80": sj["LB80"],
        "j_S_inf": sj["S_inf"],
        "j_net2000": sj["net2000"],
        "C1": ev["C1"]["status"] == "met",
        "C2a": ev["C2a"]["status"] == "met",
        "C2b": ev["C2b"]["status"] == "met",
        "M_test": 100 * (min(r[m]["ratio"] for m in valid) - r["P2"]["ratio"]) if valid else float("nan"),
    }


def go_mask(rows: list[dict], m_th: float, lb_th: float, rule: str = "") -> np.ndarray:
    """GO lines that the simulation can evaluate (probe, logprob and truncation lines assumed to pass).
    ``rule`` "" = SPEC projection, "j_" = joint-rate comparison."""
    th = gate.GO_THRESHOLDS
    return np.array(
        [
            x[rule + "M"] >= m_th
            and x[rule + "LB80"] >= lb_th
            and x[rule + "S_inf"] >= th["S_inf"]
            and x[rule + "net2000"] >= th["net2000"]
            for x in rows
        ],
        bool,
    )


def part_0b(data: dict, n_rep: int = 2000, workers: int | None = None) -> dict:
    """Simulated gate -> confirmation per (candidate price, Study 2 MATH teacher, length variant).

    Population: the 1000 pooled Study 2 MATH CAL+TEST questions of one teacher; every replicate draws
    GATE 200, CAL 300, TEST 2000 with replacement. ``as_is`` keeps the Study 2 token counts; ``thinking``
    scales G output tokens so their mean is the SPEC 8 assumed thinking length of the candidate.
    """
    for key, (s, cal, test, sc, st) in data.items():
        if s["ds"] != "math":
            continue
        for cand, prices in CANDIDATES.items():
            for variant in ("as_is", "thinking"):
                both = {k: np.r_[cal[k], test[k]] for k in ("D", "G_in", "G_out", "V_in", "V_out", "S_in", "S_out")}
                table = both | {"C": {k: np.r_[cal["C"][k], test["C"][k]] for k in cal["C"]}}
                scale = THINK_LEN[cand] / both["G_out"].mean() if variant == "thinking" else 1.0
                scores = {m: np.r_[sc[m], st[m]] for m in S2_METHODS}
                _POP[f"{cand}|{key}|{variant}"] = cell_of(table, scores, prices, scale)
    jobs = [(cfg, rep) for cfg in _POP for rep in range(n_rep)]
    with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
        rows = pool.map(_replicate, jobs, chunksize=20)
    write_csv(OUT / "0b_replicates.csv", rows)
    return summarize_0b(rows)


def summarize_0b(rows: list[dict]) -> dict:
    """P(GO), P(confirm | GO), P(GO | true M >= 5) per config and pooled, for the SPEC projection and
    the joint-rate comparison. True M of a config = mean TEST margin over its replicates (CAL
    thresholds, best valid rival). Confirm = C1 and C2a and C2b (decisive win)."""
    th = gate.GO_THRESHOLDS
    by_cfg: dict[str, list[dict]] = {}
    for x in rows:
        by_cfg.setdefault(x["config"], []).append(x)
    true_m = {c: float(np.nanmean([x["M_test"] for x in v])) for c, v in by_cfg.items()}
    big = [x for x in rows if true_m[x["config"]] >= 5]

    def rates(sel: list[dict], m_th: float, lb_th: float, rule: str) -> dict:
        go = go_mask(sel, m_th, lb_th, rule)
        win = np.array([x["C1"] and x["C2a"] and x["C2b"] for x in sel])
        out = {
            "n": len(sel),
            "n_go": int(go.sum()),
            "P_go": float(go.mean()),
            "P_confirm_given_go": float(win[go].mean()) if go.any() else None,
            "P_confirm": float(win.mean()),
        }
        if sel is rows:
            out["P_go_given_true_M_ge_5"] = float(go_mask(big, m_th, lb_th, rule).mean()) if big else None
        return out

    res = {"true_M": true_m, "n_configs_true_M_ge_5": sum(v >= 5 for v in true_m.values())}
    per_cfg = []
    for rule, name in (("", "spec"), ("j_", "joint")):
        per_cfg += [
            {"rule": name, "config": c, "true_M": true_m[c]} | rates(v, th["M"], th["LB80"], rule)
            for c, v in by_cfg.items()
        ]
        grid = [
            {"rule": name, "M_th": float(a), "LB80_th": float(b)} | rates(rows, a, b, rule)
            for a in np.arange(th["M"], 20.01, 0.5)
            for b in np.arange(th["LB80"], 20.01, 0.5)
        ]
        write_csv(OUT / f"0b_threshold_grid_{name}.csv", grid)
        reach = [
            g
            for g in grid
            if g["P_confirm_given_go"] is not None and g["P_confirm_given_go"] >= 0.80 and g["n_go"] >= 20
        ]
        res[name] = {
            "pooled": rates(rows, th["M"], th["LB80"], rule),
            "proposal": (
                min(reach, key=lambda g: (g["M_th"] - th["M"] + g["LB80_th"] - th["LB80"], g["LB80_th"]))
                if reach
                else None
            ),
        }
    write_csv(OUT / "0b_per_config.csv", per_cfg)
    return res


def main(n_rep: int = 2000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = study2_settings()
    res = {"0a": part_0a(data) | {"criteria": part_0a_criteria(data)}, "0d": part_0d(data)}
    res["0b"] = part_0b(data, n_rep)
    json.dump(res, open(OUT / "stage0.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
