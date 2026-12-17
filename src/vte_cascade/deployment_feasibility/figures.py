"""Phase diagrams of the advisor revision (change 1): the regions and the operating points.

The diagrams are drawn from the same cost numbers as the tables, in one unit at a time
(seconds for the local regime, dollars for the API regime). The regions are the cheapest
per-query method; the break-even volume is the traffic the calibration has to be paid off
from.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from ..paper.figures import INK, INK_2, NEUTRAL, SERIES, _style
from .economics import CASCADE, LARGE, SD, SMALL, VTE

REGION_COLOR = {
    VTE: SERIES[0],
    LARGE: NEUTRAL,
    SMALL: SERIES[2],
    CASCADE: SERIES[1],
    SD: "#7b6bd6",
}


def _save(fig, out_dir: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/{name}.{ext}", dpi=200, bbox_inches="tight")


def write_phase_csv(path: str, grid: dict, extra: dict) -> None:
    """One row per cell of the phase grid: the cost of every method and the winner."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    alpha = grid["alpha"]
    r_v = grid["r_v"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["alpha", "r_v", "r_s", "cost_large", "cost_vte", "cost_small", "cost_cascade", "winner", "vte_pays"]
            + list(extra)
        )
        for i, a in enumerate(alpha):
            for j, v in enumerate(r_v):
                row = [
                    float(a),
                    float(v),
                    grid["r_s"],
                    float(grid["costs"][LARGE][i, j]),
                    float(grid["costs"][VTE][i, j]),
                    float(grid["costs"][SMALL][i, j]),
                    float(grid["costs"][CASCADE][i, j]) if CASCADE in grid["costs"] else "",
                    grid["winner"][i, j],
                    bool(grid["vte_pays"][i, j]),
                ]
                row += [extra[k][i, j] for k in extra]
                w.writerow(row)


def phase_figure(
    grid: dict,
    out_dir: str,
    name: str,
    title: str,
    x_label: str,
    y_label: str,
    points: list[dict] | None = None,
    n_cal: int = 100,
) -> str:
    """Draw one phase diagram: the regions, the boundaries and the measured operating points."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    _style(plt)
    alpha = grid["alpha"]
    r_v = grid["r_v"]
    labels = sorted({str(x) for x in grid["winner"].ravel()})
    codes = {lab: k for k, lab in enumerate(labels)}
    idx = np.vectorize(lambda x: codes[str(x)])(grid["winner"])
    cmap = ListedColormap([REGION_COLOR.get(lab, NEUTRAL) for lab in labels])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    a_mesh, v_mesh = np.meshgrid(alpha, r_v, indexing="ij")
    ax.pcolormesh(a_mesh, v_mesh, idx, cmap=cmap, alpha=0.20, shading="nearest")
    for lab in labels:
        mask = np.vectorize(lambda x: str(x) == lab)(grid["winner"])
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        ax.text(
            alpha[ys].mean(),
            r_v[xs].mean(),
            lab.replace("_", " "),
            color=REGION_COLOR.get(lab, NEUTRAL),
            fontsize=9,
            ha="center",
            va="center",
        )
    # boundaries
    r_s = grid["r_s"]
    ax.plot(alpha, alpha - r_s, color=INK, lw=1.2, ls="-", label="VtE vs always large")
    if SMALL in grid["costs"]:
        ax.axhline(
            grid["r_s"],
            color=REGION_COLOR[SMALL],
            lw=1.0,
            ls=":",
            label="small model alone (no fidelity control: not eligible)",
        )
    alpha_c = grid.get("alpha_cascade")
    if alpha_c is not None:
        ax.plot(alpha, alpha_c - alpha, color=INK_2, lw=1.0, ls="--", label="VtE vs the small-only cascade")
    if SD in grid["costs"]:
        sd = float(grid["costs"][SD][0, 0])
        ax.plot(
            alpha,
            alpha + (sd - r_s - 1.0),
            color=REGION_COLOR[SD],
            lw=1.0,
            ls="-",
            label="VtE vs speculative decoding",
        )
    for p in points or []:
        ax.scatter([p["alpha"]], [p["r_v"]], s=46, marker="o", color=INK, zorder=5, label=p.get("label", ""))
        if p.get("annotate"):
            ax.annotate(
                p["annotate"],
                (p["alpha"], p["r_v"]),
                textcoords="offset points",
                xytext=(7, 7),
                fontsize=8,
                color=INK,
            )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.set_xlim(alpha.min(), alpha.max())
    ax.set_ylim(r_v.min(), r_v.max())
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8, loc="upper right")
    _save(fig, out_dir, name)
    plt.close(fig)
    return f"{out_dir}/{name}.png"


def response_length_panel(
    p_in: float,
    p_out: float,
    prompt_tokens: float,
    verify_in: float,
    verify_out: float,
    small_cost: float,
    lengths: np.ndarray,
    alpha_grid: np.ndarray,
    out_dir: str,
    name: str,
    title: str,
) -> dict:
    """The advisor's second axis pair: acceptance rate against the length of the answer.

    The verify cost ratio falls with the length of the teacher's answer (the denominator of
    the ratio grows with the output tokens), so a long answer makes the cascade cheap and a
    one-token answer makes it expensive. The boundary ``alpha = r_s + r_v(L)`` is drawn.
    """
    import matplotlib.pyplot as plt

    _style(plt)
    lengths_col = np.asarray(lengths, float)[:, None]
    a = np.asarray(alpha_grid, float)[None, :]
    c_large = prompt_tokens * p_in + lengths_col * p_out
    c_verify = verify_in * p_in + verify_out * p_out
    r_v = c_verify / c_large
    r_s = small_cost / c_large
    pays = a > (r_s + r_v)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.contourf(
        lengths,
        alpha_grid,
        pays.astype(float).T,
        levels=[0.5, 1.5],
        colors=[REGION_COLOR[LARGE], REGION_COLOR[VTE]],
        alpha=0.20,
    )
    boundary = np.repeat(r_s + r_v, len(alpha_grid), axis=1)
    ax.contour(lengths, alpha_grid, boundary.T, colors=[INK], linewidths=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("length of the teacher's answer (output tokens, log scale)")
    ax.set_ylabel("acceptance rate at the risk level")
    ax.set_title(title)
    _save(fig, out_dir, name)
    plt.close(fig)
    return {"lengths": lengths.tolist(), "r_v": r_v[:, 0].tolist(), "r_s": r_s[:, 0].tolist()}
