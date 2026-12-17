"""Study 4 Phase A3 (rival matrix) and A4 (retrospective regime map). CPU only, saved data only.

Every number here is **retrospective**. Sources: Study 2 saved runs (recomputed with the registered
CAL thresholds and checked against ``results/study2/tables/cost.csv``), Study 3 and Study 1 result
files (``results/study3``, ``results/study1``; their runs are not in this repository), R3 saved run.
Rows: P1-P9, ACC-ALL, SD. Status: measured / infeasible / clearly infeasible (SPEC 8, advisor D4) /
not measured: <reason> / not applicable. Run: ``python -m vte_cascade.study4.phase_a_matrix``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..core.ltt import PRIMARY_EPSILON, accept, clopper_pearson_upper
from ..deployment_feasibility.gate import clopper_pearson_interval
from . import gate
from .phase_a import OUT, R3_RUN, TEACHERS5, jsonable, r3, study2, write_csv
from .regime import TIE_PP, regime_label

ROWS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "ACC-ALL", "SD"]
RIVALS = ["P3", "P4", "P6", "P7", "P9", "ACC-ALL"]  # SPEC 4 best-valid-rival set (+ SD in Study 1)


def risk_status(k: int, n: int) -> str:
    """SPEC 8 / advisor D4: TEST risk > eps -> infeasible; 95% CP lower bound > eps -> clearly infeasible."""
    if k / n > PRIMARY_EPSILON:
        return "clearly infeasible" if clopper_pearson_interval(k, n)[0] > PRIMARY_EPSILON else "infeasible"
    return "measured"


def cell(study, setting, method, ratio=None, k=None, n=None, status=None, note="", pred_ratio=None, accept_rate=None):
    risk = None if k is None else k / n
    if status is None:
        status = risk_status(k, n) if k is not None else "measured"
    return {
        "study": study,
        "setting": setting,
        "method": method,
        "cost_ratio": ratio,
        "test_risk": risk,
        "n_test": n,
        "accept_test": accept_rate,
        "status": status,
        "registered_pred_ratio": pred_ratio,
        "note": note,
    }


# ---------------------------------------------------------------- Study 2 (15 settings)
def study2_cells() -> tuple[list[dict], list[str]]:
    data, checks = study2(), []
    ref = {
        (r["setting"], r["method"]): float(r["ratio_vs_P1"])
        for r in csv.DictReader(open("results/study2/tables/cost.csv"))
    }
    out = []
    for key, (s, cal, test, _sc, st) in data.items():
        costs = test["C"]
        g = costs["G"].mean()
        n = test["n"]
        out.append(cell("Study 2", key, "P1", 1.0, 0, n, note="cost reference"))
        for m in ["P2", "P3", "P4", "P5", "P6", "P7", "P8"]:
            t = s["methods"][m]["t_hat"]["0.05"]
            a = accept(st[m], t)
            ratio = float(gate.cost_of(m, a, costs).mean() / g)
            k = int((a & (test["D"] == 1)).sum())
            if abs(ratio - ref[(key, m)]) > 1e-9:
                checks.append(f"{key} {m}: recomputed {ratio} != cost.csv {ref[(key, m)]}")
            out.append(
                cell(
                    "Study 2",
                    key,
                    m,
                    ratio,
                    k,
                    n,
                    pred_ratio=s["methods"][m]["pred_ratio"],
                    accept_rate=float(a.mean()),
                )
            )
        # ACC-ALL: LTT on a constant score certifies "accept all" iff the CAL CP upper bound of raw D <= eps
        k_cal = int(cal["D"].sum())
        certified = float(clopper_pearson_upper(k_cal, cal["n"])) <= PRIMARY_EPSILON
        a = np.full(n, certified)
        k = int((a & (test["D"] == 1)).sum())
        out.append(
            cell(
                "Study 2",
                key,
                "ACC-ALL",
                float(gate.cost_of("ACC-ALL", a, costs).mean() / g),
                k,
                n,
                note=f"raw D CAL {k_cal / cal['n']:.3f} -> {'certified: accept all' if certified else 'not certified: accept nothing'}; raw D TEST {test['D'].mean():.3f}",  # noqa: E501
                accept_rate=float(a.mean()),
            )
        )
        out.append(
            cell("Study 2", key, "P9", status="not measured: Study 2 short answers were requested without logprobs")
        )
        out.append(cell("Study 2", key, "SD", status="not applicable: API teacher, no local large model"))
    return out, checks


# ---------------------------------------------------------------- Study 3 (code, 3 teachers)
def md_table(path: str, header_start: str) -> list[list[str]]:
    lines = open(path).read().splitlines()
    i = next(j for j, x in enumerate(lines) if x.startswith(header_start))
    rows = []
    for x in lines[i + 2 :]:
        if not x.startswith("|"):
            break
        rows.append([c.strip() for c in x.strip("|").split("|")])
    return rows


def study3_cells() -> list[dict]:
    md = "results/study3/results_code.md"
    ratio = {
        (r["model"], r["method"]): float(r["ratio_vs_P1"])
        for r in csv.DictReader(open("results/study3/tables/cost.csv"))
    }
    risk = {(r[0], r[1]): (r[5], r[4]) for r in md_table(md, "| model | method | eps |") if r[2] == "0.05"}
    pred = {(r[0], r[1]): float(r[2]) for r in md_table(md, "| model | method | pred ratio |")}
    desc = {(r[0], r[1]): r for r in md_table(md, "| model | set | n |")}
    out = []
    for t in ("L1", "L2", "L5"):
        key, n = f"{t}|code", 240
        out.append(cell("Study 3", key, "P1", 1.0, 0, n, note="cost reference"))
        for m in ("P2", "P3", "P4", "P5", "P6", "P8"):
            r, a = risk[(t, m)]
            k = round(float(r) * n)
            out.append(cell("Study 3", key, m, ratio[(t, m)], k, n, pred_ratio=pred.get((t, m)), accept_rate=float(a)))
        raw_cal = 1 - float(desc[(t, "cal")][5])
        raw_test = 1 - float(desc[(t, "test")][5])
        k_cal = round(raw_cal * 200)
        certified = float(clopper_pearson_upper(k_cal, 200)) <= PRIMARY_EPSILON
        out.append(
            cell(
                "Study 3",
                key,
                "ACC-ALL",
                None,
                0,
                n,
                status="measured" if not certified else "not measured: certified case not computed",
                note=f"raw D CAL {raw_cal:.3f} -> not certified: accepts nothing (cost = P1 + draft); raw D TEST {raw_test:.3f}",  # noqa: E501
                accept_rate=0.0,
            )
        )
        out.append(cell("Study 3", key, "P7", status="not measured: not run in Study 3"))
        out.append(
            cell(
                "Study 3",
                key,
                "P9",
                status="not measured: no teacher short answer with logprobs (Study 3 'P9' is a different method: visible-example check)",  # noqa: E501
            )
        )
        out.append(cell("Study 3", key, "SD", status="not applicable: API teacher, no local large model"))
    return out


# ---------------------------------------------------------------- Study 1 (local latency, GSM8K)
STUDY1 = {
    # round: (file, M1, M6 VtE-R ratio, VtE TEST risk, n TEST, SD ratio, raw D TEST, registered pred ratios)
    "round 1 (Qwen2.5 0.5B->7B)": ("results/study1/round1/results.md", 0.446, 0.040, 500, 0.396, 1 - 0.564, None),
    "round 2 (Llama 1B->8B)": (
        "results/study1/round2/results_A.md",
        0.561,
        0.034,
        500,
        0.475,
        1 - 0.576,
        {"P2": 0.529, "SD": 0.471},
    ),
}


def study1_cells() -> list[dict]:
    out = []
    for rnd, (_, m6, r6, n, sd, raw, pred) in STUDY1.items():
        key = f"{rnd}|gsm8k"
        note = "cost = latency ratio on TIME (200 q); risk on TEST 500"
        out.append(cell("Study 1", key, "P1", 1.0, 0, n, note="M1 large greedy"))
        out.append(
            cell(
                "Study 1",
                key,
                "P2",
                m6,
                round(r6 * n),
                n,
                note="M6 VtE-R (local verify + rollback); " + note,
                pred_ratio=(pred or {}).get("P2"),
            )
        )
        out.append(
            cell(
                "Study 1",
                key,
                "SD",
                sd,
                0,
                n,
                note="M3 SD K*=8, lossless (risk 0 by construction)",
                pred_ratio=(pred or {}).get("SD"),
            )
        )
        out.append(
            cell(
                "Study 1",
                key,
                "ACC-ALL",
                None,
                0,
                n,
                note=f"raw D TEST {raw:.3f} >> 0.05: LTT certifies nothing (M2 accept-all would have risk {raw:.3f})",
                accept_rate=0.0,
            )
        )
        for m, why in {
            "P3": "small-combined score: accept reported, latency not timed",
            "P4": "not run as a latency method",
            "P5": "SC-5 score: accept reported, latency not timed",
            "P6": "small self-verify score: accept reported, latency not timed",
            "P7": "not run (no teacher short answer)",
            "P8": "not run",
            "P9": "not run (no teacher short answer)",
        }.items():
            out.append(cell("Study 1", key, m, status=f"not measured: {why}"))
    return out


# ---------------------------------------------------------------- R3 (prospective GSM8K, 5 teachers)
def r3_cells() -> tuple[list[dict], dict]:
    from ..deployment_feasibility import r3 as r3mod, r3_p4

    d = r3()
    rep, pred = d["report"]["teachers"], d["predictions"]
    manifest = r3mod.manifest_of(R3_RUN)
    hidden, seconds = r3_p4.read_features(R3_RUN, manifest, "cal", r3mod.BATCH)
    artifact = r3mod.p4_scorers(R3_RUN, manifest)
    out, cal_pred = [], {}
    for t in TEACHERS5:
        key, n = f"{t}|gsm8k", 2000
        cal, test = d["cal"]["settings"][t], d["test"]["settings"][t]
        obs = rep[t]["observation"]
        c2 = 1 - obs["saving_percent"] / 100
        p4 = rep[t]["p4"]
        out.append(cell("R3", key, "P1", 1.0, 0, n, note="direct teacher"))
        out.append(
            cell(
                "R3",
                key,
                "P2",
                c2,
                rep[t]["accepted_disagreements"],
                n,
                pred_ratio=1 - pred["teachers"][t]["saving_percent"] / 100,
                accept_rate=obs["accept_rate"],
            )
        )
        out.append(
            cell(
                "R3",
                key,
                "P4",
                c2 + p4["p4_minus_vte_pp_of_direct_cost"] / 100,
                p4["p4_accepted_disagreements"],
                n,
                accept_rate=p4["p4_accept_rate"],
                note="R3 secondary comparison (frozen Study 2 GSM8K DEV scorer)",
            )
        )
        k_cal = int(cal["D"].sum())
        certified = float(clopper_pearson_upper(k_cal, cal["n"])) <= PRIMARY_EPSILON
        r_s = test["cost"]["small"].mean() / test["cost"]["large"].mean()
        out.append(
            cell(
                "R3",
                key,
                "ACC-ALL",
                (r_s if certified else 1 + r_s),
                int(test["D"].sum()) if certified else 0,
                n,
                note=f"raw D CAL {k_cal / cal['n']:.3f} (CP90 upper {float(clopper_pearson_upper(k_cal, cal['n'])):.3f}) -> not certified: accepts nothing; accept-all would have TEST risk {test['D'].mean():.4f} and cost ratio {r_s:.3f}",  # noqa: E501
                accept_rate=float(certified),
            )
        )
        for m, why in {
            "P3": "needs S1-S6 from a small-model forward pass on the saved drafts (optional GPU step B-R3)",
            "P5": "not run in R3 (no SC samples)",
            "P6": "needs the small self-verify log-odds from a forward pass (optional GPU step B-R3)",
            "P7": "R3 made no teacher short-answer call",
            "P8": "not run in R3",
            "P9": "R3 made no teacher short-answer call",
        }.items():
            out.append(cell("R3", key, m, status=f"not measured: {why}"))
        out.append(cell("R3", key, "SD", status="not applicable: API teacher, no local large model"))
        # post-hoc CAL prediction of the P4 margin (the CAL P4 threshold was locked before TEST)
        s4 = r3_p4.scores(hidden, artifact, t)
        a4 = accept(s4, pred["p4"]["thresholds"][t])
        router = seconds * 0.09 / 3600 / len(hidden)
        cc = cal["cost"]
        c4 = (a4 * cc["small"] + router + (~a4) * cc["large"]).mean() / cc["large"].mean()
        cal_pred[key] = {"pred_ratio_P4": float(c4), "pred_ratio_P2": 1 - pred["teachers"][t]["saving_percent"] / 100}
    return out, cal_pred


# ---------------------------------------------------------------- A4 regime map
def setting_summary(cells: list[dict], study: str, setting: str, rivals: list[str]) -> dict:
    by = {c["method"]: c for c in cells if c["study"] == study and c["setting"] == setting}
    p2 = by["P2"]
    measured = [
        r
        for r in rivals
        if r in by and by[r]["cost_ratio"] is not None and not by[r]["status"].startswith(("not ", "clearly"))
    ]
    allr = [r for r in rivals if r in by and by[r]["cost_ratio"] is not None and not by[r]["status"].startswith("not ")]
    s_inf = 100 * (1 - p2["cost_ratio"])
    m_all = 100 * (min(by[r]["cost_ratio"] for r in allr) - p2["cost_ratio"])
    best = min(measured, key=lambda r: by[r]["cost_ratio"]) if measured else None
    m = 100 * (by[best]["cost_ratio"] - p2["cost_ratio"]) if best else None
    out = {
        "study": study,
        "setting": setting,
        "S_inf": s_inf,
        "best_valid_rival": best,
        "M": m,
        "M_all_rivals": m_all,
        "label": (
            regime_label(s_inf, m) if best else ("NO-SAVING" if s_inf <= 0 else "not comparable (no rival passes D4)")
        ),
        "label_all_rivals": regime_label(s_inf, m_all),
        "alpha_P2": p2["accept_test"],
        "alpha_best": by[best]["accept_test"] if best else None,
        "P2_status": p2["status"],
    }
    # predicted M over the same rival set as the observed label (all rivals when none passes D4)
    same_set = measured or allr
    pr = {r: by[r]["registered_pred_ratio"] for r in same_set if by[r]["registered_pred_ratio"] is not None}
    if p2["registered_pred_ratio"] is not None and pr:
        out["pred_S_inf"] = 100 * (1 - p2["registered_pred_ratio"])
        out["pred_M"] = 100 * (min(pr.values()) - p2["registered_pred_ratio"])
        out["pred_label"] = regime_label(out["pred_S_inf"], out["pred_M"])
        out["pred_rivals_missing"] = [r for r in same_set if r not in pr]
        out["pred_group"] = "registered numbers (label rule applied now)"
    if not measured:
        out["compare_with"] = "label_all_rivals"
    return out


def regime_map(cells: list[dict], r3_cal: dict) -> list[dict]:
    rows = []
    data = study2()
    for key, (s, _cal, test, *_rest) in data.items():
        row = setting_summary(cells, "Study 2", key, ["P3", "P4", "P6", "P7", "ACC-ALL"])
        row |= {
            "r_v": float(test["C"]["V"].mean() / test["C"]["G"].mean()),
            "raw_D": float(test["D"].mean()),
            "task": s["ds"],
        }
        rows.append(row)
    md = "results/study3/results_code.md"
    prices = {r[0]: (float(r[4]), float(r[5])) for r in md_table(md, "| model | id | endpoint |")}
    desc = {(r[0], r[1]): r for r in md_table(md, "| model | set | n |")}
    for t in ("L1", "L2", "L5"):
        row = setting_summary(cells, "Study 3", f"{t}|code", ["P3", "P4", "P6"])
        g_in, g_out, v_in = map(float, desc[(t, "test")][8].split("/"))
        p_in, p_out = prices[t]
        row |= {
            "r_v": (v_in * p_in + p_out) / (g_in * p_in + g_out * p_out),
            "raw_D": 1 - float(desc[(t, "test")][5]),
            "task": "code",
        }
        rows.append(row)
    for rnd, (_, _m6, _, _, _sd, raw, pred) in STUDY1.items():
        key = f"{rnd}|gsm8k"
        row = setting_summary(cells, "Study 1", key, ["SD"])
        row |= {"r_v": None, "raw_D": raw, "task": "gsm8k (latency)"}
        if pred:
            row |= {
                "pred_S_inf": 100 * (1 - pred["P2"]),
                "pred_M": 100 * (pred["SD"] - pred["P2"]),
                "pred_group": "registered numbers (label rule applied now)",
            }
            row["pred_label"] = regime_label(row["pred_S_inf"], row["pred_M"])
        rows.append(row)
    d = r3()
    for t in TEACHERS5:
        key = f"{t}|gsm8k"
        row = setting_summary(cells, "R3", key, ["P4", "ACC-ALL"])
        test = d["test"]["settings"][t]
        row |= {
            "r_v": float(test["cost"]["verify"].mean() / test["cost"]["large"].mean()),
            "raw_D": float(test["D"].mean()),
            "task": "gsm8k (R3)",
        }
        p = r3_cal[key]
        row |= {
            "pred_S_inf": 100 * (1 - p["pred_ratio_P2"]),
            "pred_M": 100 * (p["pred_ratio_P4"] - p["pred_ratio_P2"]),
            "pred_group": "S_inf sign registered; M vs P4 computed now from CAL (post-hoc)",
        }
        row["pred_label"] = regime_label(row["pred_S_inf"], row["pred_M"])
        rows.append(row)
    for row in rows:
        target = row[row.get("compare_with", "label")]
        row["label_correct"] = row.get("pred_label") == target if "pred_label" in row else None
        row["S_inf_sign_correct"] = (row["pred_S_inf"] > 0) == (row["S_inf"] > 0) if "pred_S_inf" in row else None
    return rows


def figure(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"VTE-PAYS": "#1b7837", "TIE": "#999999", "RIVAL-PAYS": "#b2182b", "NO-SAVING": "#2166ac"}
    marker = {"Study 2": "o", "Study 3": "s", "R3": "^", "Study 1": "D"}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for r in rows:
        gap = (r["alpha_P2"] or 0) - (r["alpha_best"] or 0) if r["alpha_best"] is not None else None
        style = dict(
            c=colors.get(r["label"], "#ffffff"),
            marker=marker[r["study"]],
            s=55,
            edgecolors="k" if r.get("label_correct") else "none",
        )
        if r["r_v"] is not None and gap is not None:
            ax[0].scatter(r["r_v"], gap, **style)
        ax[1].scatter(r["raw_D"], r["M"] if r["M"] is not None else r["M_all_rivals"], **style)
    x = np.linspace(0, 1.3, 50)
    ax[0].plot(x, x, "k--", lw=0.8, label="break-even gap = r_v (kappa = 1)")
    ax[0].set(
        xlabel="r_v = mean C_V / mean C_G (TEST)",
        ylabel="acceptance gap alpha_P2 - alpha_best rival",
        title="(a) verification cost vs acceptance gap",
    )
    ax[1].axhspan(-TIE_PP, TIE_PP, color="#dddddd", zorder=0)
    ax[1].axvline(PRIMARY_EPSILON, color="k", ls=":", lw=0.8)
    ax[1].set(
        xscale="log",
        xlabel="raw P(D = 1) on TEST (log)",
        ylabel="M = margin vs best valid rival (pp of P1)",
        title="(b) raw disagreement vs margin",
    )
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=k) for k, c in colors.items()]
    handles += [
        plt.Line2D([], [], ls="", marker="o", mfc="white", color="k", label="not comparable (M vs all rivals shown)")
    ]
    handles += [plt.Line2D([], [], ls="", marker=m, color="k", mfc="none", label=s) for s, m in marker.items()]
    ticks = [0.04, 0.05, 0.1, 0.2, 0.3, 0.5]
    ax[1].set_xticks(ticks, [str(t) for t in ticks])
    ax[1].minorticks_off()
    ax[1].legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax[0].legend(fontsize=7)
    fig.suptitle("Retrospective regime map (Studies 1-3, R3); black edge = predicted label correct", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))


def main() -> None:
    s2, checks = study2_cells()
    rows3, r3_cal = r3_cells()
    cells = s2 + study3_cells() + study1_cells() + rows3
    write_csv(OUT / "rival_matrix.csv", cells)
    rmap = regime_map(cells, r3_cal)
    write_csv(OUT / "regime_map.csv", [{k: r.get(k) for k in sorted({k for x in rmap for k in x})} for r in rmap])
    figure(rmap, OUT / "regime_map.png")
    (OUT / "a3_a4.json").write_text(
        json.dumps(jsonable({"checks_vs_study2_cost_csv": checks, "regime_map": rmap}), indent=1) + "\n"
    )
    print("Study 2 recompute mismatches:", len(checks))


if __name__ == "__main__":
    main()
