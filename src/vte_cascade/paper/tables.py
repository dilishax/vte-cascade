"""Paper tables as CSV and LaTeX, copied from the saved results JSON files (no recomputation).

Study 1: signal and latency (round 2). Study 2 and Study 3: signal, guarantee (re-split, P2), cost / Pareto and
regime. AutoMix: P10 against V5 on the 15 Study 2 settings. Market map: task profiles and share of listed models
where the cascade pays. Each table is written as ``<results>/<study>/tables/<name>.csv`` (full precision) and
``<name>.tex`` (booktabs tabular, three decimals).
"""

from __future__ import annotations

import csv
import json
import os

from ..code_transfer.methods import METHODS as CODE_METHODS, SENSITIVITY
from ..core.ltt import PRIMARY_EPSILON

Table = tuple[list[str], list[list]]
API_COST_METHODS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
REGIME_HEADER = ["a_cal_P2", "a_star_P2", "pred_ratio_P2", "obs_ratio_P2"]


def study1_tables(results_a: dict) -> dict[str, Table]:
    """Signal and latency tables of Study 1 round 2."""
    return {
        "signal": (
            ["score", "auroc", "ci_low", "ci_high", "accept_eps_0.05", "ratio_to_oracle", "cost_over_T_l"],
            [
                [k, *s["auroc"], s["accept"], s["ratio_to_oracle"], s["cost_over_T_l"]]
                for k, s in results_a["A-S"]["scores"].items()
            ],
        ),
        "latency": (
            ["method", "setting", "accuracy", "latency_ratio", "ci_low", "ci_high", "mean_ms"],
            [[k, p["setting"], p["acc"], *p["ratio_ci"], p["mean_ms"]] for k, p in results_a["A4"]["points"].items()],
        ),
    }


def study2_tables(results_c: dict) -> dict[str, Table]:
    """Signal, cost, regime and guarantee tables of Study 2 (15 settings)."""
    settings = {k: v for k, v in results_c["settings"].items() if "missing" not in v}
    scores = API_COST_METHODS[1:]
    return {
        "signal": (
            ["setting", "model", "dataset"]
            + [f"auroc_{m}" for m in scores]
            + ["v5_minus_max_p3_p6", "ci_low", "ci_high"],
            [
                [k, v["model"], v["ds"]] + [v["C-S"]["auroc"][m][0] for m in scores] + v["C-S"]["V5-max(P3,P6)"]
                for k, v in settings.items()
            ],
        ),
        "cost": (
            ["setting", "method", "usd_per_question", "ratio_vs_P1", "ci_low", "ci_high", "ratio_vs_P1_no_local"]
            + ["accuracy", "pareto"],
            [
                [k, m, c["usd_per_q"], *c["ratio_vs_P1"], c["ratio_vs_P1_no_local"], c["acc"], c["pareto"]]
                for k, v in settings.items()
                for m, c in v["C-$"].items()
            ],
        ),
        "regime": (
            ["setting", "r", *REGIME_HEADER, "m", "sign_correct", "break_even_r"],
            [
                [
                    k,
                    v["C-R"]["r"],
                    v["C-R"]["a_cal_P2"],
                    v["C-R"]["a_star_P2"],
                    v["C-R"]["methods"]["P2"]["pred_ratio"],
                    v["C-R"]["methods"]["P2"]["obs_ratio"],
                    v["C-R"]["m"],
                    v["C-R"]["sign_correct"],
                    v["C-R"]["break_even_r"],
                ]
                for k, v in settings.items()
            ],
        ),
        "guarantee_resplit_P2": (
            ["setting", "n_cal", "eps", "violation", "mean_risk", "mean_accept"],
            [
                [k, c["n_cal"], c["eps"], c["violation"], c["risk"], c["accept"]]
                for k, v in settings.items()
                for c in v["C-G"]["resplit"]["P2"]
            ],
        ),
    }


def study3_tables(res: dict) -> dict[str, Table]:
    """Signal, guarantee, cost and regime tables of Study 3 (three large models)."""
    scores = CODE_METHODS[1:] + SENSITIVITY
    models = res["models"]
    return {
        "signal": (
            ["model"] + [f"auroc_{m}" for m in scores] + ["v5_minus_best_small_only", "ci_low", "ci_high"],
            [
                [k] + [v["K-S"]["auroc"][m][0] for m in scores] + v["K-S"]["V5-best_small_only"]
                for k, v in models.items()
            ],
        ),
        "guarantee_resplit_P2": (
            ["model", "n_cal", "eps", "violation", "mean_risk", "mean_accept"],
            [
                [k, c["n_cal"], c["eps"], c["violation"], c["risk"], c["accept"]]
                for k, v in models.items()
                for c in v["K-G"]["resplit"]["P2"]
            ],
        ),
        "cost": (
            ["model", "method", "usd_per_task", "ratio_vs_P1", "ci_low", "ci_high", "ratio_vs_P1_no_local"]
            + ["accuracy", "pareto"],
            [
                [k, m, c["usd_per_task"], *c["ratio_vs_P1"], c["ratio_vs_P1_no_local"], c["acc"], c["pareto"]]
                for k, v in models.items()
                for m, c in v["K-$"].items()
            ],
        ),
        "regime": (
            ["model", "r", "apriori_pred_ratio_P2", *REGIME_HEADER, "abs_err", "m", "sign_correct", "pred_winner"]
            + ["obs_winner", "break_even_r"],
            [
                [
                    k,
                    v["K-R"]["r"],
                    v["K-R"]["apriori"]["pred_ratio_P2"],
                    v["K-R"]["a_cal_P2"],
                    v["K-R"]["a_star_P2"],
                    v["K-R"]["methods"]["P2"]["pred_ratio"],
                    v["K-R"]["methods"]["P2"]["obs_ratio"],
                    v["K-R"]["methods"]["P2"]["abs_err"],
                    v["K-R"]["m"],
                    v["K-R"]["sign_correct"],
                    v["K-R"]["pred_winner"],
                    v["K-R"]["obs_winner"],
                    v["K-R"]["break_even_r"],
                ]
                for k, v in models.items()
            ],
        ),
    }


def automix_tables(res: dict) -> dict[str, Table]:
    """AutoMix (P10) against V5 per Study 2 setting."""
    header = ["setting", "auroc_V5", "auroc_P10", "ci_low", "ci_high", "v5_minus_p10", "diff_ci_low", "diff_ci_high"]
    header += ["accept_P2", "accept_P10", "risk_P2", "risk_P10", "accuracy_P2", "accuracy_P10"]
    header += ["cost_ratio_P2", "cost_ratio_P10", "cost_ci_low", "cost_ci_high"]
    rows = []
    for k, v in res["settings"].items():
        # "P2_v81" and "auroc_V5_v81" are keys of the saved results file (the Study 2 values)
        p2, p10 = (v["eps"][str(PRIMARY_EPSILON)][m] for m in ("P2_v81", "P10"))
        pairs = [x for name in ("accept", "risk", "acc") for x in (p2[name], p10[name])]
        rows.append(
            [k, v["auroc_V5_v81"], *v["auroc"]["P10"], *v["V5-P10"], *pairs]
            + [p2["cost_ratio_vs_P1"][0], *p10["cost_ratio_vs_P1"]]
        )
    return {"automix_vs_v5": (header, rows)}


def market_map_tables(res: dict) -> dict[str, Table]:
    """Task profiles and share of listed models where the cascade pays."""
    header = ["task", "P", "L_l", "V_in", "c_s_usd", "a", "kappa", "share_pays_L1", "share_pays_min"]
    header += ["share_pays_max", "share_pays_logprob_L1", "share_pays_logprob_min", "share_pays_logprob_max"]
    rows = [
        [task, *(t["profile_L1"][k] for k in ("P", "L_l", "V_in", "c_s", "a", "kappa"))]
        + [t["share_pays_L1"], *t["share_pays_range"], t["share_pays_logprob_L1"], *t["share_pays_logprob_range"]]
        for task, t in res["tasks"].items()
    ]
    return {"market_map": (header, rows)}


def latex_cell(text: str) -> str:
    """Numbers with three decimals (scientific below 0.001); other text with LaTeX special characters escaped."""
    try:
        value = float(text)
    except ValueError:
        for char in "\\&%#_":
            text = text.replace(char, "\\" + char if char != "\\" else "\\textbackslash{}")
        return text.replace("|", " / ")
    if text.lstrip("-").isdigit():
        return text
    return f"{value:.3f}" if value == 0 or abs(value) >= 0.001 else f"{value:.2e}"


def write_table(path: str, table: Table) -> None:
    """``<path>.csv`` (full precision) and ``<path>.tex`` (from the CSV text, three decimals)."""
    with open(f"{path}.csv", "w", newline="") as f:
        csv.writer(f).writerows([table[0], *table[1]])
    header, *rows = list(csv.reader(open(f"{path}.csv")))
    lines = ["\\begin{tabular}{" + "l" * len(header) + "}", "\\toprule"]
    lines += [" & ".join(latex_cell(c) for c in header) + " \\\\", "\\midrule"]
    lines += [" & ".join(latex_cell(c) for c in row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(f"{path}.tex", "w").write("\n".join(lines) + "\n")


def export_tables(results: str, out: str) -> list[str]:
    """Every paper table from ``results/<study>/`` into ``out/<study>/tables/``; returns the written base paths."""

    def load(path: str) -> dict:
        return json.load(open(f"{results}/{path}"))

    tables = {
        "study1": study1_tables(load("study1/round2/results_A.json")),
        "study2": study2_tables(load("study2/results_C.json")),
        "study3": study3_tables(load("study3/results_code.json")),
        "automix": automix_tables(load("automix/results_automix.json")),
        "market_map": market_map_tables(load("market_map/results_map.json")),
    }
    written = []
    for study, named in tables.items():
        os.makedirs(f"{out}/{study}/tables", exist_ok=True)
        for name, table in named.items():
            write_table(f"{out}/{study}/tables/{name}", table)
            written.append(f"{study}/tables/{name}")
    return written
