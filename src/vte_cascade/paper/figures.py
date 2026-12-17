"""Paper figures (PNG + PDF) of Studies 1 and 2, made only from results_A.json and results_C.json.

Figures
-------
pareto_L1.{png,pdf}         cost-accuracy plane of P1-P8 for L1, one panel per dataset (frontier ringed)
price_sweep_L1.{png,pdf}    P2/P1 cost ratio vs the output/input price ratio r, L1 (break-even at 1)
regime_map.{png,pdf}        CAL accept rate a vs r for every API setting (marker = observed winner) + the GPU point
latency_accuracy_A.{png,pdf} Study 1 round 2: latency ratio vs accuracy on TIME
"""

from __future__ import annotations

import os

DATASETS = ("gsm8k", "math", "triviaqa")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3 (light surface)
NEUTRAL = "#8c8b86"
# label offsets (points) where two points sit close together
PARETO_LABEL = {"P7": (5, -11)}
LATENCY_LABEL = {"M5": (5, -11), "M6": (-30, 6)}
LATENCY_TEXT = {"M6": "M6 (path) / M6 e2e"}  # the two points coincide
INK, INK_2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"


def _style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def _log_x(ax, ticks: list[float]) -> None:
    """Log x axis with plain-number tick labels at the given values only."""
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save(fig, out_dir: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/{name}.{ext}", dpi=200, bbox_inches="tight")


def make_figures(results_a: dict, results_c: dict, out_dir: str, out_dir_round2: str | None = None) -> list[str]:
    """Write the three Study 2 figures into ``out_dir`` and the latency figure of Study 1 round 2 into
    ``out_dir_round2`` (default ``out_dir``); returns their base names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    out_dir_round2 = out_dir_round2 or out_dir
    for folder in (out_dir, out_dir_round2):
        os.makedirs(folder, exist_ok=True)
    settings = {k: v for k, v in results_c["settings"].items() if "missing" not in v}

    # 1. Pareto, L1
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    fig.subplots_adjust(wspace=0.32)
    for ax, ds in zip(axes, DATASETS):
        costs = settings[f"L1|{ds}"]["C-$"]
        for m, c in costs.items():
            usd, acc = c["usd_per_q"] * 1000, c["acc"] * 100
            color = SERIES[0] if m == "P2" else SERIES[1] if m == "P8" else NEUTRAL
            ax.scatter(usd, acc, s=36, color=color, zorder=3, edgecolor=SURFACE, linewidth=1.5)
            if c["pareto"]:
                ax.scatter(usd, acc, s=110, facecolor="none", edgecolor=INK_2, linewidth=0.8, zorder=2)
            ax.annotate(
                m, (usd, acc), textcoords="offset points", xytext=PARETO_LABEL.get(m, (5, 3)), fontsize=8, color=INK
            )
        ax.set_title(ds, fontsize=9)
        ax.set_xlabel("USD per 1000 questions")
    axes[0].set_ylabel("accuracy (%)")
    fig.suptitle("Cost vs accuracy of P1–P8 with L1 (ring = on the Pareto frontier; P2 blue, P8 orange)", fontsize=9)
    _save(fig, out_dir, "pareto_L1")
    plt.close(fig)

    # 2. price sweep, L1
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for color, ds in zip(SERIES, DATASETS):
        sweep = settings[f"L1|{ds}"]["C-R"]["price_sweep"]
        r = [p["r"] for p in sweep]
        y = [p["P2_over_P1"] for p in sweep]
        ax.plot(r, y, color=color, linewidth=2, marker="o", markersize=4, label=ds)
        ax.annotate(ds, (r[-1], y[-1]), textcoords="offset points", xytext=(4, 0), fontsize=8, color=INK, va="center")
    ax.axhline(1.0, color=INK_2, linewidth=1, linestyle="--")
    _log_x(ax, [0.5, 1, 2, 4, 8, 16])
    ax.set_xlabel("output / input price ratio r (log)")
    ax.set_ylabel("cost of P2 / cost of P1")
    ax.set_title("Price sweep, L1 (below 1: VtE pays)", fontsize=9)
    ax.legend(loc="upper right")
    _save(fig, out_dir, "price_sweep_L1")
    plt.close(fig)

    # 3. regime map
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for color, ds in zip(SERIES, DATASETS):
        for _k, v in settings.items():
            if v["ds"] != ds:
                continue
            reg = v["C-R"]
            wins = reg["obs_sign"] == "-"
            ax.scatter(
                reg["r"],
                reg["a_cal_P2"],
                s=40,
                color=color if wins else SURFACE,
                edgecolor=color,
                linewidth=1.5,
                zorder=3,
            )
        ax.scatter([], [], s=40, color=color, label=ds)
    gpu = results_a.get("gpu_point") or {}
    if gpu.get("r_GPU_1"):
        ax.scatter(gpu["r_GPU_1"], gpu["a"], s=60, marker="s", color=SURFACE, edgecolor=INK, linewidth=1.5, zorder=3)
        ax.annotate(
            "GPU, Study 1\n(SD wins)",
            (gpu["r_GPU_1"], gpu["a"]),
            textcoords="offset points",
            xytext=(-8, 8),
            fontsize=8,
            ha="right",
        )
    _log_x(ax, [2, 5, 10, 20, 50, 100])
    ax.set_xlabel("write/read cost ratio r (log)")
    ax.set_ylabel("accept rate a on CAL")
    ax.set_title("Regime map (filled = VtE cheaper than the large model)", fontsize=9)
    ax.legend(loc="upper right")
    _save(fig, out_dir, "regime_map")
    plt.close(fig)

    # 4. Study 1 round 2: latency vs accuracy
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for name, p in results_a["A4"]["points"].items():
        color = SERIES[0] if name in ("M5", "M6", "M6 e2e") else SERIES[1] if name == "M3" else NEUTRAL
        ax.scatter(p["ratio"], p["acc"] * 100, s=36, color=color, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        if not name.startswith(("M7@", "M8@")) and name != "M6 e2e":
            ax.annotate(
                LATENCY_TEXT.get(name, name),
                (p["ratio"], p["acc"] * 100),
                textcoords="offset points",
                xytext=LATENCY_LABEL.get(name, (5, 3)),
                fontsize=8,
            )
    ax.set_xlabel("latency / latency of the large model (batch 1)")
    ax.set_ylabel("accuracy on TIME (%)")
    ax.set_title("Study 1 round 2, RTX 3090: VtE (blue) vs SD (orange); grey = M1, M2, M4, SpecCascade", fontsize=8)
    _save(fig, out_dir_round2, "latency_accuracy_A")
    plt.close(fig)
    return ["pareto_L1", "price_sweep_L1", "regime_map", "latency_accuracy_A"]
