#!/usr/bin/env python3
"""Re-render manuscript PDF figures from frozen results/; no inference or writes to results/."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

NAVY = '#164d71'
BLUE = '#0072b2'
TEAL = '#0f766e'
AMBER = '#c2590a'
GOLD = '#d97706'
VIOLET = '#7c3aed'
GREEN = '#1e6b45'
INK = '#1a242f'
SLATE = '#475569'
GREY = '#eaf0f4'

STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'],
    'font.size': 9.2,
    'axes.labelsize': 9.2,
    'axes.titlesize': 10.0,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 8.3,
    'ytick.labelsize': 8.3,
    'legend.fontsize': 8.2,
    'pdf.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#475569',
    'axes.linewidth': 0.8,
    'axes.axisbelow': True,
    'mathtext.fontset': 'dejavusans',
}
plt.rcParams.update(STYLE)
W, COL = 6.30, 3.03


def csv_rows(path):
    with path.open(newline='') as h:
        return list(csv.DictReader(h))


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#e2e8f0', linewidth=0.65)


def overview(out):
    """Spacious 2-band full-width conceptual schematic: (a) VtE cascade and (b) cost-regime forecast."""
    f = plt.figure(figsize=(W, 2.95))
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 630), ylim=(0, 295))
    a.axis('off')

    def rbox(x, y, w, h, fc='white', ec=INK, lw=0.95, ls='-', rad=5.0, zorder=2):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0,rounding_size={rad}',
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder,
        )
        a.add_patch(patch)

    def arrow(x0, y0, x1, y1, color=INK, lw=1.05):
        a.annotate(
            '', (x1, y1), (x0, y0),
            arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                            shrinkA=0, shrinkB=0, mutation_scale=9.2),
            zorder=4,
        )

    # =========================================================================
    # TOP BAND (a): Runtime Verify-then-Escalate (VtE) Cascade   [y: 144..290]
    # =========================================================================
    a.text(6, 284, '(a) Runtime Verify-then-Escalate (VtE) Cascade',
           fontsize=9.2, weight='bold', color=INK, va='center')

    ym = 211
    rbox(6, ym - 22, 52, 44, fc='#ffffff', ec='#475569', lw=0.95, rad=5.0)
    a.text(32, ym + 6.5, 'Query', ha='center', va='center', fontsize=8.0, weight='bold', color=INK, zorder=3)
    a.text(32, ym - 8.5, '$x$', ha='center', va='center', fontsize=8.6, color=SLATE, zorder=3)
    arrow(58, ym, 82, ym)

    # Dashed always-paid stage container with generous internal margins
    rbox(82, 148, 282, 124, fc='#f8fafc', ec='#7da2bc', lw=0.95, ls='--', rad=6.5, zorder=1)
    a.text(223, 261, 'Fixed overhead paid on every query ($C_s + C_V$)',
           ha='center', va='center', fontsize=7.8, style='italic', color='#245274', zorder=3)

    # Stage 1: Local Draft
    rbox(96, 174, 112, 74, fc='#e8f1f8', ec=NAVY, lw=1.0, rad=5.0, zorder=2)
    a.text(152, 236, '1. Local Draft', ha='center', va='center', fontsize=8.0, weight='bold', color=INK, zorder=3)
    a.text(152, 220, 'Small model $s$', ha='center', va='center', fontsize=7.4, color=SLATE, zorder=3)
    a.text(152, 205, 'draft answer $y_s$', ha='center', va='center', fontsize=7.4, color=INK, zorder=3)
    a.text(152, 187, 'Local cost $C_s$', ha='center', va='center', fontsize=7.6, weight='bold', color=NAVY, zorder=3)

    arrow(208, ym, 232, ym)

    # Stage 2: Teacher Yes/No Check (clearly explaining V5)
    rbox(232, 174, 118, 74, fc='#fef7ed', ec=AMBER, lw=1.0, rad=5.0, zorder=2)
    a.text(291, 236, '2. Teacher Check', ha='center', va='center', fontsize=8.0, weight='bold', color=INK, zorder=3)
    a.text(291, 221, 'Short verification:', ha='center', va='center', fontsize=7.2, color=SLATE, zorder=3)
    a.text(291, 209, '"Correct? Yes / No"', ha='center', va='center', fontsize=7.2, style='italic', color=INK, zorder=3)
    a.text(291, 197, 'log-odds score $V_{\\mathrm{YN}}$', ha='center', va='center', fontsize=7.2, color=SLATE, zorder=3)
    a.text(291, 184, 'API cost $C_V$', ha='center', va='center', fontsize=7.6, weight='bold', color=AMBER, zorder=3)

    a.text(223, 160, 'Incurred on every query, even before escalation',
           ha='center', va='center', fontsize=7.2, color=SLATE, zorder=3)

    arrow(364, ym, 390, ym)

    # Spacious decision diamond
    cx, cy, rx, ry = 420, ym, 30, 27
    diamond = Polygon(
        [(cx - rx, cy), (cx, cy + ry), (cx + rx, cy), (cx, cy - ry)],
        closed=True, fc='#ffffff', ec=NAVY, lw=1.2, zorder=3,
    )
    a.add_patch(diamond)
    a.text(cx, cy + 6.0, 'Pass', ha='center', va='center', fontsize=7.5, weight='bold', color=INK, zorder=4)
    a.text(
        cx, cy - 6.0, '$V_{\\mathrm{YN}} \\geq \\hat{t}$?',
        ha='center', va='center', fontsize=7.0, color=NAVY, zorder=4,
    )

    # Top branch: Accept -> Return Local Draft
    a.plot([cx, cx], [cy + ry, 250], color=GREEN, lw=1.15, zorder=3)
    arrow(cx, 250, 488, 250, color=GREEN, lw=1.15)
    a.text(454, 256, 'Accept', ha='center', va='bottom', fontsize=7.6, weight='bold', color=GREEN, zorder=4)
    rbox(488, 222, 136, 52, fc='#e8f5ee', ec=GREEN, lw=1.0, rad=5.0, zorder=2)
    a.text(
        556, 261, 'Return Local Draft',
        ha='center', va='center', fontsize=8.0, weight='bold', color='#14532d', zorder=3,
    )
    a.text(556, 246, 'output $y_s$', ha='center', va='center', fontsize=7.3, color=SLATE, zorder=3)
    a.text(
        556, 232, 'Avoids full generation $C_G$',
        ha='center', va='center', fontsize=7.2, weight='bold', color=GREEN, zorder=3,
    )

    # Bottom branch: Escalate -> Full Teacher Generation
    a.plot([cx, cx], [cy - ry, 172], color=AMBER, lw=1.15, zorder=3)
    arrow(cx, 172, 488, 172, color=AMBER, lw=1.15)
    a.text(454, 166, 'Escalate', ha='center', va='top', fontsize=7.6, weight='bold', color=AMBER, zorder=4)
    rbox(488, 148, 136, 52, fc='#fdf2e6', ec=AMBER, lw=1.0, rad=5.0, zorder=2)
    a.text(
        556, 187, 'Full Teacher Answer',
        ha='center', va='center', fontsize=8.0, weight='bold', color='#7c2d12', zorder=3,
    )
    a.text(556, 172, 'generate $y_L$', ha='center', va='center', fontsize=7.3, color=SLATE, zorder=3)
    a.text(
        556, 158, 'Pays full generation $C_G$',
        ha='center', va='center', fontsize=7.2, weight='bold', color=AMBER, zorder=3,
    )

    # =========================================================================
    # CLEAN HORIZONTAL DIVIDER WITH BREATHING SPACE
    # =========================================================================
    a.plot([6, 624], [134, 134], color='#cbd5e1', lw=0.95)

    # =========================================================================
    # BOTTOM BAND (b): Pre-Deployment Cost-Regime Forecast     [y: 6..126]
    # =========================================================================
    a.text(6, 121, '(b) Pre-Deployment Cost-Regime Forecast',
           fontsize=9.2, weight='bold', color=INK, va='center')

    by, bh = 6, 102

    # Card 1: Unlabeled Paired Calibration
    c1x, c1w = 6, 186
    rbox(c1x, by, c1w, bh, fc='#f8fafc', ec='#64748b', lw=0.95, rad=5.0, zorder=2)
    a.add_patch(Circle((c1x + 16, by + bh - 16), 8.2, fc=NAVY, ec='none', zorder=3))
    a.text(c1x + 16, by + bh - 16, '1', ha='center', va='center', fontsize=7.8, weight='bold', color='white', zorder=4)
    a.text(c1x + 30, by + bh - 16, 'Unlabeled Calibration', ha='left', va='center',
           fontsize=8.0, weight='bold', color=INK, zorder=3)
    a.text(c1x + 11, by + 58, 'Collect paired local drafts, checks,', ha='left', va='center',
           fontsize=7.2, color=SLATE, zorder=3)
    a.text(c1x + 11, by + 44, 'and full teacher calls on CAL.', ha='left', va='center',
           fontsize=7.2, color=SLATE, zorder=3)
    a.text(c1x + 11, by + 25, 'Measure costs ($C_s, C_V, C_G$) &', ha='left', va='center',
           fontsize=7.2, color=INK, zorder=3)
    a.text(c1x + 11, by + 11, 'disagreement $D$; calibrate $\\hat{t}$ via LTT.', ha='left', va='center',
           fontsize=7.2, color=INK, zorder=3)

    arrow(c1x + c1w, by + bh / 2, c1x + c1w + 20, by + bh / 2, color=NAVY, lw=1.05)

    # Card 2: Forecast Avoided Spend vs. Overhead
    c2x, c2w = 212, 194
    rbox(c2x, by, c2w, bh, fc='#f0f6fb', ec=NAVY, lw=1.0, rad=5.0, zorder=2)
    a.add_patch(Circle((c2x + 16, by + bh - 16), 8.2, fc=NAVY, ec='none', zorder=3))
    a.text(c2x + 16, by + bh - 16, '2', ha='center', va='center', fontsize=7.8, weight='bold', color='white', zorder=4)
    a.text(c2x + 30, by + bh - 16, 'Avoided Spend vs. Overhead', ha='left', va='center',
           fontsize=8.0, weight='bold', color=NAVY, zorder=3)
    a.text(c2x + 11, by + 59, 'Asymptotic saving vs. direct teacher:', ha='left', va='center',
           fontsize=7.1, color=SLATE, zorder=3)
    a.text(c2x + c2w / 2, by + 42, '$S_{\\infty} = 100(\\eta_{\\mathrm{VtE}} - r_s - r_v)$',
           ha='center', va='center', fontsize=8.6, weight='bold', color=INK, zorder=3)
    a.text(
        c2x + 11, by + 25, 'where $\\eta_{\\mathrm{VtE}} = \\alpha\\,\\kappa$ is avoided spend.',
        ha='left', va='center', fontsize=7.6, color=INK, zorder=3,
    )
    a.text(c2x + 11, by + 11, 'Cheap accepted queries ($\\kappa < 1$) shrink $S_{\\infty}$.', ha='left', va='center',
           fontsize=6.9, style='italic', color=SLATE, zorder=3)

    arrow(c2x + c2w, by + bh / 2, c2x + c2w + 20, by + bh / 2, color=NAVY, lw=1.05)

    # Card 3: Compare Rivals & Assign Regime (2x2 clean grid of pills)
    c3x, c3w = 426, 198
    rbox(c3x, by, c3w, bh, fc='#ffffff', ec=NAVY, lw=1.05, rad=5.0, zorder=2)
    a.add_patch(Circle((c3x + 16, by + bh - 16), 8.2, fc=NAVY, ec='none', zorder=3))
    a.text(c3x + 16, by + bh - 13, '3', ha='center', va='center', fontsize=7.8, weight='bold', color='white', zorder=4)
    a.text(c3x + 30, by + bh - 13, 'Compare Costs', ha='left', va='center',
           fontsize=8.0, weight='bold', color=NAVY, zorder=3)

    a.text(c3x + 30, by + bh - 25, r'Use $M$ only if $S_\infty>0$.',
           ha='left', va='center', fontsize=7.1, color=SLATE, zorder=3)
    pills = [
        (c3x + 10,  by + 42, 86, 30, '#fef2f2', '#b91c1c', 'NO-SAVING',  '$S_{\\infty} \\leq 0$'),
        (c3x + 102, by + 42, 86, 30, '#fff7ed', AMBER,     'RIVAL-PAYS', '$M \\leq -2$ pp'),
        (c3x + 10,  by + 7,  86, 30, '#f1f5f9', '#475569', 'TIE',        '$|M| < 2$ pp'),
        (c3x + 102, by + 7,  86, 30, '#e8f5ee', GREEN,     'VTE-PAYS',   '$M \\geq +2$ pp'),
    ]
    for px, py, pw, ph, pfc, pec, plab, pcond in pills:
        rbox(px, py, pw, ph, fc=pfc, ec=pec, lw=0.9, rad=4.0, zorder=3)
        a.text(px + pw / 2, py + 20.0, plab, ha='center', va='center',
               fontsize=6.8, weight='bold', color=pec, zorder=4)
        a.text(px + pw / 2, py + 8.5, pcond, ha='center', va='center',
               fontsize=7.4, color=INK, zorder=4)

    save(f, out, 'vte_overview')


def policy_architectures(out):
    """Airy, generously spaced swimlane comparing the five main routing and cascade architectures."""
    f = plt.figure(figsize=(W, 4.10))
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 630), ylim=(0, 410))
    a.axis('off')

    def rbox(x, y, w, h, fc='white', ec=INK, lw=0.9, ls='-', rad=4.5, zorder=2):
        a.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0,rounding_size={rad}',
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder,
        ))

    def arrow(x0, y0, x1, y1, color=INK, lw=1.0):
        a.annotate(
            '', (x1, y1), (x0, y0),
            arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                            shrinkA=0, shrinkB=0, mutation_scale=8.8),
            zorder=4,
        )

    # Top bar: Title left, color legend cleanly right
    a.text(6, 396, 'Main cascade & routing architectures',
           fontsize=9.3, weight='bold', color=INK, va='center')
    legend_items = [
        (338, '#e8f1f8', NAVY,  'Local GPU'),
        (418, '#fef7ed', AMBER, 'Short API call'),
        (512, '#e2e8f0', INK,   'Full teacher API ($C_G$)'),
    ]
    for lx, lfc, lec, ltxt in legend_items:
        rbox(lx, 390, 11, 11, fc=lfc, ec=lec, lw=0.9, rad=2.0)
        a.text(lx + 15, 395.5, ltxt, fontsize=7.5, color=INK, va='center')

    # Column headers with subtle vertical column dividers
    a.plot([6, 624], [378, 378], color='#cbd5e1', lw=0.95)
    a.text(12, 366, 'Policy family', fontsize=8.0, weight='bold', color=SLATE, va='center')
    a.text(132, 366, 'Per-query execution path (fixed overhead vs. conditional escalation)',
           fontsize=8.0, weight='bold', color=SLATE, va='center')
    a.text(522, 366, 'Key cost trade-off', fontsize=8.0, weight='bold', color=SLATE, va='center')

    # Five generously spaced rounded swimlane cards (each 58pt tall, 12pt whitespace gap between lanes)
    rows = [
        ('Direct',        'Reference (cost 1.0)',    294),
        ('PromptRouter',  'Pre-draft routing',       224),
        ('SmallRouter /\nSelfVerify', 'Small-only cascade', 154),
        ('VtE (Ours)',    'Teacher Yes/No check',     84),
        ('SelfCascade',   'Teacher short -> long',    14),
    ]

    for idx, (title, sub, y0) in enumerate(rows):
        h = 58
        ym = y0 + h / 2
        # Soft card container separating each policy architecture cleanly
        card_fc = '#f5f9fd' if idx == 3 else '#fafbfc'
        card_ec = '#93c5fd' if idx == 3 else '#e2e8f0'
        rbox(4, y0, 622, h, fc=card_fc, ec=card_ec, lw=0.95 if idx == 3 else 0.75, rad=5.5, zorder=1)
        # Subtle internal vertical dividers separating left label | path | trade-off
        a.plot([122, 122], [y0 + 7, y0 + h - 7], color='#e2e8f0', lw=0.75, zorder=2)
        a.plot([512, 512], [y0 + 7, y0 + h - 7], color='#e2e8f0', lw=0.75, zorder=2)

        # Left label
        if idx == 2:
            a.text(12, ym + 11, title, fontsize=8.0, weight='bold',
                   color=INK, va='center', linespacing=1.08, zorder=3)
            a.text(12, ym - 14, sub, fontsize=7.2, color=SLATE, va='center', zorder=3)
        else:
            a.text(12, ym + 8, title, fontsize=8.2, weight='bold',
                   color=BLUE if idx == 3 else INK, va='center', zorder=3)
            a.text(12, ym - 8, sub, fontsize=7.2, color=SLATE, va='center', zorder=3)

        if idx == 0:
            # P1: Direct Teacher
            rbox(134, ym - 15, 44, 30, fc='#ffffff', ec='#64748b', lw=0.85)
            a.text(156, ym, 'Query', ha='center', va='center', fontsize=7.4, color=INK, zorder=3)
            arrow(178, ym, 200, ym)
            rbox(200, ym - 15, 168, 30, fc='#e2e8f0', ec=INK, lw=0.95)
            a.text(284, ym, 'Full Teacher Generation ($C_G$)', ha='center', va='center',
                   fontsize=7.5, weight='bold', color=INK, zorder=3)
            arrow(368, ym, 392, ym)
            a.text(398, ym, 'Return $y_L$', ha='left', va='center', fontsize=7.5, color=SLATE, zorder=3)
            a.text(520, ym, 'Zero overhead;\nmaximum API cost', ha='left', va='center',
                   fontsize=7.3, color=SLATE, linespacing=1.3, zorder=3)

        elif idx == 1:
            # P4: Pre-draft prompt router
            rbox(134, ym - 16, 78, 32, fc='#e8f1f8', ec=NAVY, lw=0.9)
            a.text(173, ym, 'Prompt Router\n(PCA + LR)', ha='center', va='center',
                   fontsize=7.0, color=INK, linespacing=1.18, zorder=3)
            arrow(212, ym, 230, ym)
            rbox(230, ym - 13, 38, 26, fc='#ffffff', ec=NAVY, lw=1.0)
            a.text(249, ym, 'Easy?', ha='center', va='center', fontsize=7.1, weight='bold', color=NAVY, zorder=3)
            arrow(268, ym + 7, 302, ym + 14, color=GREEN, lw=1.0)
            a.text(282, ym + 17, 'Yes', fontsize=6.8, weight='bold', color=GREEN, ha='center', zorder=4)
            rbox(302, ym + 4, 108, 20, fc='#e8f1f8', ec=GREEN, lw=0.9)
            a.text(
                356, ym + 14, 'Local Draft ($C_s$)',
                ha='center', va='center', fontsize=7.1, color='#14532d', zorder=3,
            )
            arrow(268, ym - 7, 302, ym - 14, color=INK, lw=1.0)
            a.text(282, ym - 19, 'No', fontsize=6.8, weight='bold', color=INK, ha='center', zorder=4)
            rbox(302, ym - 24, 152, 20, fc='#e2e8f0', ec=INK, lw=0.9)
            a.text(
                378, ym - 14, 'Full Teacher ($C_G$, skips draft)',
                ha='center', va='center', fontsize=7.0, color=INK, zorder=3,
            )
            a.text(520, ym, 'Skips $C_s$ on hard;\nweaker ranking', ha='left', va='center',
                   fontsize=7.3, color=SLATE, linespacing=1.3, zorder=3)

        elif idx == 2:
            # P3/P6: Local Check
            rbox(134, ym - 16, 66, 32, fc='#e8f1f8', ec=NAVY, lw=0.9)
            a.text(
                167, ym, 'Local Draft\n($C_s$)',
                ha='center', va='center', fontsize=7.0, color=INK, linespacing=1.18, zorder=3,
            )
            arrow(200, ym, 216, ym)
            rbox(216, ym - 16, 88, 32, fc='#e8f1f8', ec=NAVY, lw=0.9)
            a.text(260, ym, 'Local Check\n(features / Yes-No)', ha='center', va='center',
                   fontsize=6.9, color=INK, linespacing=1.18, zorder=3)
            arrow(304, ym, 318, ym)
            rbox(318, ym - 13, 36, 26, fc='#ffffff', ec=NAVY, lw=1.0)
            a.text(336, ym, 'Pass?', ha='center', va='center', fontsize=7.0, weight='bold', color=NAVY, zorder=3)
            arrow(354, ym + 7, 384, ym + 14, color=GREEN, lw=1.0)
            a.text(367, ym + 17, 'Yes', fontsize=6.8, weight='bold', color=GREEN, ha='center', zorder=4)
            rbox(384, ym + 4, 88, 20, fc='#e8f5ee', ec=GREEN, lw=0.9)
            a.text(428, ym + 14, 'Return $y_s$', ha='center', va='center', fontsize=7.1, color='#14532d', zorder=3)
            arrow(354, ym - 7, 384, ym - 14, color=INK, lw=1.0)
            a.text(367, ym - 19, 'No', fontsize=6.8, weight='bold', color=INK, ha='center', zorder=4)
            rbox(384, ym - 24, 118, 20, fc='#e2e8f0', ec=INK, lw=0.9)
            a.text(443, ym - 14, 'Full Teacher ($C_G$)', ha='center', va='center', fontsize=7.0, color=INK, zorder=3)
            a.text(520, ym, 'Zero API check;\noften cheapest', ha='left', va='center',
                   fontsize=7.3, color=SLATE, linespacing=1.3, zorder=3)

        elif idx == 3:
            # P2: VtE
            rbox(134, ym - 16, 66, 32, fc='#e8f1f8', ec=NAVY, lw=0.9)
            a.text(
                167, ym, 'Local Draft\n($C_s$)',
                ha='center', va='center', fontsize=7.0, color=INK, linespacing=1.18, zorder=3,
            )
            arrow(200, ym, 216, ym)
            rbox(216, ym - 16, 88, 32, fc='#fef7ed', ec=AMBER, lw=1.0)
            a.text(260, ym, 'Teacher Check\n(Yes/No $V_{\\mathrm{YN}}, C_V$)', ha='center', va='center',
                   fontsize=6.8, weight='bold', color='#7c2d12', linespacing=1.18, zorder=3)
            arrow(304, ym, 318, ym)
            rbox(318, ym - 13, 36, 26, fc='#ffffff', ec=BLUE, lw=1.15)
            a.text(336, ym, 'Pass?', ha='center', va='center', fontsize=7.0, weight='bold', color=BLUE, zorder=3)
            arrow(354, ym + 7, 384, ym + 14, color=GREEN, lw=1.0)
            a.text(367, ym + 17, 'Yes', fontsize=6.8, weight='bold', color=GREEN, ha='center', zorder=4)
            rbox(384, ym + 4, 88, 20, fc='#e8f5ee', ec=GREEN, lw=0.9)
            a.text(428, ym + 14, 'Return $y_s$', ha='center', va='center', fontsize=7.1, color='#14532d', zorder=3)
            arrow(354, ym - 7, 384, ym - 14, color=INK, lw=1.0)
            a.text(367, ym - 19, 'No', fontsize=6.8, weight='bold', color=INK, ha='center', zorder=4)
            rbox(384, ym - 24, 118, 20, fc='#e2e8f0', ec=INK, lw=0.9)
            a.text(443, ym - 14, 'Full Teacher ($C_G$)', ha='center', va='center', fontsize=7.0, color=INK, zorder=3)
            a.text(520, ym, 'Best AUROC, but\npays $C_V$ always', ha='left', va='center',
                   fontsize=7.3, weight='bold', color=BLUE, linespacing=1.3, zorder=3)

        elif idx == 4:
            # P9: Teacher Self-Cascade
            rbox(134, ym - 16, 122, 32, fc='#fef7ed', ec=AMBER, lw=0.95)
            a.text(195, ym, 'Teacher Short Answer\n($S$, no local model, $C_S$)', ha='center', va='center',
                   fontsize=6.9, color='#7c2d12', linespacing=1.18, zorder=3)
            arrow(256, ym, 272, ym)
            rbox(272, ym - 13, 52, 26, fc='#ffffff', ec=NAVY, lw=1.0)
            a.text(298, ym, 'Logprob?', ha='center', va='center', fontsize=6.9, weight='bold', color=NAVY, zorder=3)
            arrow(324, ym + 7, 354, ym + 14, color=GREEN, lw=1.0)
            a.text(337, ym + 17, 'Yes', fontsize=6.8, weight='bold', color=GREEN, ha='center', zorder=4)
            rbox(354, ym + 4, 98, 20, fc='#e8f5ee', ec=GREEN, lw=0.9)
            a.text(403, ym + 14, 'Return short $S$', ha='center', va='center', fontsize=7.1, color='#14532d', zorder=3)
            arrow(324, ym - 7, 354, ym - 14, color=INK, lw=1.0)
            a.text(337, ym - 19, 'No', fontsize=6.8, weight='bold', color=INK, ha='center', zorder=4)
            rbox(354, ym - 24, 148, 20, fc='#e2e8f0', ec=INK, lw=0.9)
            a.text(
                428, ym - 14, 'New Reasoning Call ($C_G$)',
                ha='center', va='center', fontsize=7.0, color=INK, zorder=3,
            )
            a.text(520, ym, 'No GPU needed;\ncheapest MMLU-Pro', ha='left', va='center',
                   fontsize=7.3, color=SLATE, linespacing=1.3, zorder=3)

    save(f, out, 'policy_arch')


def regime(results, out):
    """Spacious 2x1 full-width regime map with clear panel separation, inset in (a), and symlog y-axis in (b)."""
    rows = csv_rows(results / 'study4/gate/regime_map_all.csv')
    assert len(rows) == len({(r['study'], r['setting']) for r in rows}) == 31
    style_map = {
        'Study 1':        ('D', TEAL,      36),
        'Study 2':        ('o', '#334155', 32),
        'Study 3':        ('s', GOLD,      36),
        'R3':             ('^', VIOLET,    42),
        'Study 4 (gate)': ('*', BLUE,      98),
    }
    legend = [
        Line2D([], [], marker=mk, linestyle='', color=col,
               markersize=8.2 if mk == '*' else 5.4,
               markeredgecolor='white', markeredgewidth=0.4,
               label=k.replace(' (gate)', ''))
        for k, (mk, col, _) in style_map.items()
    ]

    f, (a, b) = plt.subplots(2, 1, figsize=(W, 6.45), gridspec_kw={'height_ratios': [1.05, 1.10]})
    f.subplots_adjust(left=.115, right=.98, bottom=.12, top=.95, hspace=.44)
    for ax in (a, b):
        grid(ax, 'both')
        ax.axhline(0, color='#64748b', lw=0.85, zorder=2)

    # ---- Panel (a) ----
    a.set(
        title='(a) Verification overhead vs. acceptance-rate gap (26 settings with eligible rival)',
        xlabel='Verification cost ratio $r_v = \\mathbb{E}[C_V]/\\mathbb{E}[C_G]$',
        ylabel='Acceptance gap $\\alpha_{\\mathrm{VtE}} - \\alpha_R$',
    )
    a.plot([0, 0.62], [0, 0.62], '--', color='#64748b', lw=1.0, zorder=2)
    a.set(
        xlim=(-0.03, 1.29), ylim=(-0.30, 0.68),
        xticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        yticks=[-0.2, 0.0, 0.2, 0.4, 0.6],
    )
    a.text(0.30, 0.47, 'Simplified parity\n($\\alpha_{\\mathrm{VtE}}-\\alpha_R = r_v$)',
           fontsize=7.6, color='#475569', ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='none', alpha=0.98), zorder=10)

    axins = inset_axes(a, width='100%', height='100%', loc='lower left',
                       bbox_to_anchor=(0.51, 0.49, 0.475, 0.46), bbox_transform=a.transAxes,
                       borderpad=0)
    axins.set_facecolor('#fbfdff')
    axins.grid(True, color='#e2e8f0', linewidth=0.55)
    axins.axhline(0, color='#64748b', lw=0.75, zorder=2)
    axins.plot([0, 0.16], [0, 0.16], '--', color='#64748b', lw=0.85, zorder=2)
    axins.set(
        xlim=(0.028, 0.142), ylim=(-0.275, 0.295),
        xticks=[0.04, 0.08, 0.12], yticks=[-0.2, 0.0, 0.2],
    )
    axins.tick_params(labelsize=7.3, length=2.5, pad=2)
    axins.set_title('Zoom: low-$r_v$ cluster ($r_v \\leq 0.14$)', fontsize=7.6, weight='bold',
                    color=SLATE, pad=3.0)
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor('#94a3b8')
        sp.set_linewidth(0.75)

    # ---- Panel (b) ----
    b.set(
        title='(b) Competitive margin vs. raw disagreement probability (all 31 settings)',
        xlabel='Raw draft-teacher disagreement probability $\\Pr(D=1)$ (log scale)',
        ylabel='Margin $M$ (pp, symlog scale)',
        xscale='log',
    )
    b.set_yscale('symlog', linthresh=30.0, linscale=1.35)
    b.axhspan(-2, 2, color='#cbd5e1', alpha=0.75, zorder=1)
    b.axvline(0.05, color='#475569', lw=0.95, ls=':', zorder=2)
    b.text(0.0525, 34, '$\\varepsilon = 0.05$', fontsize=7.9, color='#475569', ha='left', va='center')
    b.text(0.64, 3.2, '$\\pm 2$ pp tie band', fontsize=7.5, color='#475569', ha='right', va='bottom')
    b.set(
        xlim=(0.032, 0.68), ylim=(-155, 62),
        xticks=[0.04, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60],
        xticklabels=['.04', '.05', '.08', '.10', '.15', '.20', '.30', '.40', '.50', '.60'],
    )
    b.yaxis.set_major_locator(FixedLocator([-100, -50, -25, -10, 0, 10, 25, 50]))
    b.set_yticklabels(['-100', '-50', '-25', '-10', '0', '+10', '+25', '+50'])
    b.xaxis.set_minor_locator(NullLocator())
    b.yaxis.set_minor_locator(NullLocator())

    counts = Counter()
    for r in rows:
        marker, col, sz = style_map[r['study']]
        z = 5 if marker == '*' else 4
        if r['r_v'] and r['alpha_P2'] and r['alpha_best']:
            xv = float(r['r_v'])
            yv = float(r['alpha_P2']) - float(r['alpha_best'])
            a.scatter(
                xv, yv, s=sz, marker=marker, color=col,
                edgecolors='white', linewidths=0.55, alpha=0.92, zorder=z,
            )
            if 0.028 <= xv <= 0.142 and -0.275 <= yv <= 0.295:
                axins.scatter(
                    xv, yv, s=sz * 0.92, marker=marker, color=col,
                    edgecolors='white', linewidths=0.55, alpha=0.95, zorder=z,
                )
            counts['a'] += 1
        y = float(r['M'] or r['M_all_rivals'])
        if r['M']:
            b.scatter(float(r['raw_D']), y, s=sz, marker=marker, color=col,
                      edgecolors='white', linewidths=0.55, alpha=0.92, zorder=z)
        else:
            b.scatter(float(r['raw_D']), y, s=sz, marker=marker, facecolors='white',
                      edgecolors=col, linewidths=1.25, zorder=z)
            counts['fallback'] += 1
        counts['b'] += 1

    mark_inset(a, axins, loc1=2, loc2=3, fc='none', ec='#94a3b8', lw=0.65, ls=':')

    f.legend(
        handles=legend + [Line2D([], [], marker='o', mfc='white', mec='#334155', mew=1.2,
                                 linestyle='', markersize=5.4, label='No eligible rival')],
        loc='lower center', ncol=6, columnspacing=0.9, handletextpad=0.35,
        frameon=False, bbox_to_anchor=(.52, .018),
    )
    print('regime plot:', dict(counts))
    save(f, out, 'regime_map_all')


def spend_concentration(results, out, kappa_csv=None):
    """Full-width 2-panel figure: (a) Study 4 question vs. spend shares; (b) cross-study kappa_0 / kappa_1."""
    rows = csv_rows(results / 'study4/gate/cohort.csv')
    assert [(r['task'], r['teacher']) for r in rows] == [
        (task, teacher) for task in ('math', 'mmlu_pro') for teacher in ('T1', 'T2', 'T4')
    ]
    query_share = np.array([1 - float(r['raw_D']) for r in rows])
    spend_share = np.array([float(r['D0_cost_share']) for r in rows])
    np.testing.assert_allclose(spend_share, query_share * [float(r['kappa_D0']) for r in rows])

    if kappa_csv is None:
        kappa_csv = results / 'paper_audits/kappa_cross_study.csv'
    krows = csv_rows(kappa_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 3.15), gridspec_kw={'width_ratios': [0.95, 1.25]})
    fig.subplots_adjust(left=.145, right=.98, bottom=.195, top=.80, wspace=.42)

    # Panel (a): Study 4 question share vs. spend share
    ys = np.array([5.7, 4.6, 3.5, 2.0, 0.9, -0.2])
    ax1.hlines(ys, 100 * spend_share, 100 * query_share, color='#94a3b8', lw=1.8, zorder=2)
    ax1.scatter(100 * query_share, ys, color=NAVY, marker='o', s=40,
                edgecolors='white', linewidths=0.5, label='Question share', zorder=4)
    ax1.scatter(100 * spend_share, ys, marker='s', s=38, facecolors='#fff7ed',
                edgecolors=AMBER, linewidths=1.35, label='Spend share', zorder=4)
    for y, qs, ss in zip(ys, 100 * query_share, 100 * spend_share):
        ax1.text(qs + 2.5, y, f'{qs:.0f}%', va='center', ha='left', fontsize=7.2, color=NAVY, weight='bold')
        ax1.text(ss - 2.5, y, f'{ss:.0f}%', va='center', ha='right', fontsize=7.2, color=AMBER)
    ax1.set(
        xlim=(0, 84), ylim=(-0.85, 6.45), xticks=[0, 20, 40, 60, 80],
        yticks=ys,
        yticklabels=[f"{'MATH-H' if r['task'] == 'math' else 'MMLU-Pro'}/{r['teacher']}" for r in rows],
        xlabel='Share for $D=0$ queries (%)',
        title='(a) Thinking-LLM spend gap',
    )
    grid(ax1, 'x')
    ax1.tick_params(axis='y', length=0, labelsize=7.6)
    ax1.axhline(2.75, color='#cbd5e1', lw=0.8, ls='--')
    ax1.legend(
        loc='lower center', bbox_to_anchor=(.48, 1.12), ncol=2, frameon=False,
        fontsize=7.3, handletextpad=0.3, columnspacing=0.8, borderaxespad=0,
    )

    # Panel (b): Cross-study kappa_0 (D=0) and kappa_1 (D=1) across non-thinking vs. thinking tasks
    groups = [
        ('TriviaQA (S2)',    lambda r: r['study'] == 'Study 2' and r['task'] == 'triviaqa', False),
        ('GSM8K-tr (R3)',    lambda r: r['study'] == 'R3',                                  False),
        ('GSM8K (S2)',       lambda r: r['study'] == 'Study 2' and r['task'] == 'gsm8k',    False),
        ('Code (S3)',        lambda r: r['study'] == 'Study 3',                             False),
        ('MATH-500 (S2)',    lambda r: r['study'] == 'Study 2' and r['task'] == 'math',     False),
        ('MATH-H (S4)',      lambda r: r['study'] == 'Study 4' and r['task'] == 'math',     True),
        ('MMLU-Pro (S4)',    lambda r: r['study'] == 'Study 4' and r['task'] == 'mmlu_pro', True),
    ]
    yg = np.arange(len(groups))[::-1].astype(float)
    # Separator between non-thinking (top 5) and thinking (bottom 2)
    ax2.axhspan(-0.55, 1.5, color='#eff6ff', alpha=0.85, zorder=0)
    ax2.axhline(1.5, color='#94a3b8', lw=0.85, ls='--', zorder=1)
    ax2.axvline(1.0, color='#334155', lw=1.0, ls=':', zorder=2)

    for y, (_glabel, pred, _is_think) in zip(yg, groups):
        sub = [r for r in krows if pred(r)]
        k0s = np.array([float(r['kappa_0']) for r in sub])
        k1s = np.array([float(r['kappa_1']) for r in sub])
        # Horizontal range bars + individual points
        ax2.plot([k0s.min(), k0s.max()], [y, y], color=NAVY, lw=1.6, alpha=0.65, zorder=2)
        ax2.scatter(k0s, np.full_like(k0s, y), color=NAVY, marker='o', s=26,
                    edgecolors='white', linewidths=0.4, zorder=4)
        ax2.plot([k1s.min(), k1s.max()], [y, y], color=AMBER, lw=1.6, alpha=0.65, zorder=2)
        ax2.scatter(k1s, np.full_like(k1s, y), color=AMBER, marker='s', s=24,
                    edgecolors='white', linewidths=0.4, zorder=4)

    ax2.text(2.96, 1.66, 'Non-thinking', fontsize=6.9, color=SLATE, ha='right', va='bottom', style='italic')
    ax2.text(2.96, 1.34, 'Thinking', fontsize=6.9, color=NAVY, ha='right', va='top', style='italic', weight='bold')
    ax2.set(
        xlim=(0.20, 3.02), ylim=(-0.55, 6.55), xticks=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        yticks=yg, yticklabels=[g[0] for g in groups],
        xlabel='Cost concentration $\\kappa = \\mathbb{E}[C_G\\mid\\cdot]/\\mathbb{E}[C_G]$',
        title='(b) Cross-study $\\kappa_0$ vs. $\\kappa_1$',
    )
    grid(ax2, 'x')
    ax2.tick_params(axis='y', length=0, labelsize=7.6)
    ax2.legend(
        handles=[
            Line2D([], [], marker='o', color=NAVY, lw=1.4, ms=4.8, label='$\\kappa_0$ ($D{=}0$)'),
            Line2D([], [], marker='s', color=AMBER, lw=1.4, ms=4.6, label='$\\kappa_1$ ($D{=}1$)'),
            Line2D([], [], color='#334155', ls=':', lw=1.0, label='Parity ($\\kappa{=}1$)'),
        ],
        loc='lower center', bbox_to_anchor=(.48, 1.12), ncol=3, frameon=False,
        fontsize=7.3, handletextpad=0.3, columnspacing=0.75, borderaxespad=0,
    )
    save(fig, out, 'spend_concentration')


def phases(results, out):
    root = results / 'advisor-revision'
    for suffix, key, file, _rival in [
        ('api', 'gsm8k', 'phase_grid_api_gsm8k.csv', 'Small-only cascade'),
        ('local', 'round2', 'phase_grid_local.csv', 'Speculative decoding'),
    ]:
        rows = csv_rows(root / file)
        assert len(rows) == 2000
        rs = float(rows[0]['r_s'])
        assert all(float(z['r_s']) == rs for z in rows)
        if suffix == 'api':
            profile = next(z for z in csv_rows(root / 'economics_api.csv') if z['dataset'] == key)
            cr = float(rows[0]['cost_cascade'])
        else:
            profile = next(
                z for z in csv_rows(root / 'economics_local.csv') if z['round'] == key and z['split'] == 'cal'
            )
            cr = float(profile['sd_cost_ratio'])
        rival_id = 'small_only_cascade' if suffix == 'api' else 'speculative_decoding'
        assert all(z['winner'] == ('vte' if float(z['cost_vte']) <= min(1, cr) else rival_id) for z in rows)

        fig, ax = plt.subplots(figsize=(COL, 2.72))
        fig.subplots_adjust(left=.20, right=.96, bottom=.21, top=.93)
        x = np.linspace(0, 1, 101)
        y = x + cr - rs - 1

        if suffix == 'local':
            ax.fill_between(x, 0, np.maximum(y, 0), facecolor='#dbeafe', hatch='///',
                            edgecolor='#60a5fa', linewidth=0, zorder=2)
            ax.plot(x, np.ma.masked_less(y, 0), color=NAVY, lw=1.35, label='Equal to indicated rival', zorder=3)
            ax.text(.46, .74, 'SD cheaper', fontsize=8.5, weight='bold', color=SLATE)
            ax.annotate(
                'VtE beats SD', xy=(.90, .09), xytext=(.48, .19),
                fontsize=8.1, weight='bold', color=NAVY,
                arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=0.85, shrinkA=1, shrinkB=2),
            )
        else:
            ax.text(
                .05, 1.09, 'No region beats the rival\nunder this cost profile',
                fontsize=8.2, va='top', color=INK,
                bbox=dict(boxstyle='round,pad=0.38', fc='#f8fafc', ec='#cbd5e1', lw=0.8),
            )

        ax.plot(x, np.ma.masked_less(x - rs, 0), '--', color='#475569', lw=1.15,
                label='Equal to direct generation', zorder=3)
        ax.scatter(
            float(profile['alpha']), float(profile['r_v']),
            color=BLUE, marker='D', s=42, edgecolors='white', linewidths=0.6,
            clip_on=False, zorder=5, label='CAL operating point',
        )
        ax.legend(
            loc='upper left', bbox_to_anchor=(.02, .74 if suffix == 'api' else .98),
            frameon=False, fontsize=8.1, handlelength=1.8,
        )
        ax.set(
            xlim=(0, 1.07), ylim=(0, 1.2),
            xticks=[0, .25, .5, .75, 1], yticks=[0, .3, .6, .9, 1.2],
            xlabel='Acceptance rate $\\alpha$',
            ylabel=f'Verification {"cost" if suffix == "api" else "time"} ratio $r_v$',
        )
        grid(ax, 'both')
        print('phase', suffix, 'r_s', rs, 'rival ratio', cr, 'CAL', profile['alpha'], profile['r_v'])
        save(fig, out, 'phase_' + suffix)


def latency(results, out):
    """Study 1 Round 2 latency-accuracy scatter with broken y-axis to eliminate clustering."""
    data = csv_rows(results / 'study1/tables/latency.csv')
    fig = plt.figure(figsize=(COL, 3.35))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[4.3, 1.0], hspace=0.10)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
    fig.subplots_adjust(left=.21, right=.97, bottom=.175, top=.95)

    grouped = {
        'M1': ('Direct',         'o', INK),
        'M2': ('SmallOnly',      'v', INK),
        'M3': ('SD',             's', BLUE),
        'M4': ('VtE',            'D', AMBER),
        'M5': ('VtE+SD',         'P', AMBER),
        'M6': ('VtE-Rollback',   '^', AMBER),
        'M7': ('SpecCascade-50', 'x', TEAL),
        'M8': ('SpecCascade-05', '+', VIOLET),
    }
    label_pos = {
        'M1': (0.88, 96.3, 'center'),
        'M2': (0.37, 55.5, 'left'),
        'M3': (0.60, 95.8, 'left'),
        'M4': (0.94, 81.8, 'center'),
        'M5': (0.64, 84.0, 'left'),
        'M6': (0.65, 92.2, 'left'),
    }

    for pref, col in (('M7', TEAL), ('M8', VIOLET)):
        pts = sorted(
            [(float(r['latency_ratio']), 100 * float(r['accuracy']))
             for r in data if r['method'].startswith(pref + '@')],
            key=lambda z: z[0],
        )
        ax_top.plot([p[0] for p in pts], [p[1] for p in pts],
                    color=col, lw=0.85, ls=':', alpha=0.65, zorder=3)

    for r in data:
        code = r['method']
        m = code.split('@')[0]
        if m == 'M6 e2e':
            continue
        x, y = float(r['latency_ratio']), 100 * float(r['accuracy'])
        low, high = float(r['ci_low']), float(r['ci_high'])
        label, marker, color = grouped[m]
        target_ax = ax_bot if y < 65 else ax_top
        target_ax.errorbar(
            x, y, xerr=[[x - low], [high - x]],
            fmt=marker, color=color,
            markersize=4.8 if m in ('M3', 'M4', 'M5', 'M6') else 4.5,
            capsize=1.5, elinewidth=0.75, zorder=4,
        )
        if m in label_pos:
            tx, ty, ha = label_pos[m]
            target_ax.annotate(
                label, (x, y), xytext=(tx, ty), ha=ha, va='center',
                fontsize=7.9, weight='bold' if m in ('M3', 'M6') else 'normal', color=color,
                arrowprops=dict(arrowstyle='-', color='#94a3b8', lw=0.75, shrinkA=2, shrinkB=3),
                zorder=5,
            )

    ax_top.set_ylim(67.0, 98.4)
    ax_top.set_yticks([70, 75, 80, 85, 90, 95])
    ax_bot.set_ylim(51.5, 59.5)
    ax_bot.set_yticks([55])
    ax_top.spines['bottom'].set_visible(False)
    ax_bot.spines['top'].set_visible(False)
    ax_top.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

    d = 0.016
    kwargs = dict(color='#475569', clip_on=False, lw=0.9)
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_bot.plot((-d, +d), (1 - d * 4.3, 1 + d * 4.3), transform=ax_bot.transAxes, **kwargs)

    ax_top.legend(
        handles=[
            Line2D([], [], marker=grouped[m][1], linestyle=':', color=grouped[m][2],
                   markersize=5.2, lw=0.9, label=grouped[m][0])
            for m in ('M7', 'M8')
        ],
        frameon=True, facecolor='#ffffff', edgecolor='#e2e8f0', framealpha=0.95,
        loc='lower right', fontsize=7.6, handletextpad=0.35,
    )
    ax_bot.set(
        xlabel='Latency / direct greedy latency',
        xlim=(0.15, 1.07), xticks=[0.2, 0.4, 0.6, 0.8, 1.0],
    )
    fig.text(0.032, 0.56, 'Accuracy on TIME (%)', rotation='vertical',
             va='center', ha='center', fontsize=9.2, color=INK)
    grid(ax_top, 'both')
    grid(ax_bot, 'both')
    save(fig, out, 'latency_accuracy_A')


def pareto_and_sweep(results, out):
    dsets = {'gsm8k': 'GSM8K', 'math': 'MATH-500', 'triviaqa': 'TriviaQA'}
    allrows = csv_rows(results / 'study2/tables/cost.csv')

    fig, axs = plt.subplots(1, 3, figsize=(W, 3.60))
    fig.subplots_adjust(left=.09, right=.99, bottom=.24, top=.88, wspace=.34)

    display_name = {
        'P1': 'Direct',
        'P2': 'VtE',
        'P3': 'SmallRouter',
        'P4': 'PromptRouter',
        'P5': 'SmallSC5',
        'P6': 'SelfVerify',
        'P7': 'ShortAgree',
        'P8': 'VtE+SC5',
    }
    panel_limits = {
        'gsm8k':    ((-0.06, 1.25), (91.50, 95.40)),
        'math':     ((0.66, 1.28),  (84.30, 88.45)),
        'triviaqa': ((0.64, 2.26),  (74.80, 78.48)),
    }
    label_cfg = {
        'gsm8k': {
            'P4': (0.21, 91.92, 'left',   True),
            'P3': (0.26, 92.62, 'left',   True),
            'P6': (0.29, 93.26, 'left',   True),
            'P5': (0.58, 93.56, 'left',   True),
            'P2': (0.24, 94.80, 'center', True),
            'P8': (0.67, 93.96, 'center', True),
            'P7': (0.72, 95.22, 'center', True),
            'P1': (1.03, 93.70, 'center', True),
        },
        'math': {
            'P6': (0.81, 84.72, 'left',   True),
            'P4': (0.94, 85.15, 'left',   True),
            'P3': (0.94, 85.98, 'left',   True),
            'P2': (0.73, 87.72, 'center', True),
            'P7': (0.92, 87.84, 'center', True),
            'P1': (0.90, 86.82, 'center', True),
            'P5': (1.12, 87.12, 'center', True),
            'P8': (1.14, 88.20, 'center', True),
        },
        'triviaqa': {
            'P6': (1.08, 75.12, 'left',   True),
            'P4': (1.14, 75.72, 'left',   True),
            'P3': (0.68, 77.26, 'left',   True),
            'P1': (1.10, 77.72, 'center', True),
            'P5': (1.31, 76.28, 'center', True),
            'P7': (1.72, 76.76, 'left',   True),
            'P2': (1.56, 78.08, 'center', True),
            'P8': (1.94, 78.26, 'center', True),
        },
    }

    for (ds, label), ax in zip(dsets.items(), axs):
        rows = [
            r for r in allrows
            if r['setting'] == f'L1|{ds}' and r['method'] in {f'P{i}' for i in range(1, 9)}
        ]
        assert len(rows) == 8
        p1 = next(r for r in rows if r['method'] == 'P1')
        assert float(p1['ratio_vs_P1']) == 1
        xl, yl = panel_limits[ds]
        ax.set(xlim=xl, ylim=yl, title=label)
        ax.axvline(1, color='#64748b', linestyle='--', lw=0.85, zorder=1)

        front_pts = sorted(
            [(float(r['ratio_vs_P1']), 100 * float(r['accuracy'])) for r in rows if r['pareto'] == 'True'],
            key=lambda z: z[0],
        )
        if len(front_pts) >= 2:
            ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts],
                    color='#94a3b8', lw=0.9, ls=':', zorder=2)

        for r in rows:
            m = r['method']
            x, y = float(r['ratio_vs_P1']), 100 * float(r['accuracy'])
            front = r['pareto'] == 'True'
            c = BLUE if m == 'P2' else '#334155'
            ax.scatter(
                x, y,
                marker='D' if m == 'P2' else 'o',
                s=34 if m == 'P2' else 26,
                facecolors='white' if front else c,
                edgecolors=c,
                linewidths=1.25 if front else 0.6,
                zorder=5 if m == 'P2' else 4,
            )
            tx, ty, ha, use_arrow = label_cfg[ds][m]
            ap = dict(arrowstyle='-', color='#94a3b8', lw=0.65, shrinkA=1.5, shrinkB=3.0) if use_arrow else None
            ax.annotate(
                display_name[m], (x, y), xytext=(tx, ty), ha=ha, va='center',
                fontsize=6.5, weight='bold' if m == 'P2' else 'normal', color=c,
                bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.88),
                arrowprops=ap, zorder=6,
            )
        grid(ax, 'both')

    axs[0].set_ylabel('Accuracy (%)')
    fig.supxlabel('Cost / direct generation cost', y=.125, fontsize=9.2)
    fig.legend(
        handles=[
            Line2D([], [], marker='o', mfc='white', mec='#334155', mew=1.25, linestyle=':', color='#94a3b8',
                   lw=0.9, ms=5.2, label='Pareto frontier'),
            Line2D([], [], marker='o', mfc='#334155', mec='#334155', linestyle='', ms=5.2, label='Dominated'),
            Line2D([], [], marker='D', mfc='white', mec=BLUE, mew=1.25, linestyle='', ms=5.2, label='VtE'),
            Line2D([], [], color='#64748b', ls='--', lw=0.95, label='Direct cost'),
        ],
        loc='lower center', ncol=4, columnspacing=1.1, handletextpad=0.35,
        frameon=False, bbox_to_anchor=(.52, .015),
    )
    save(fig, out, 'pareto_L1')

    raw = json.loads((results / 'study2/results_C.json').read_text())['settings']
    fig, ax = plt.subplots(figsize=(COL, 3.35))
    fig.subplots_adjust(left=.21, right=.96, bottom=.175, top=.95)
    curve_styles = [
        ('gsm8k',    'GSM8K',    'o', '-',  NAVY),
        ('math',     'MATH-500', 's', '--', AMBER),
        ('triviaqa', 'TriviaQA', '^', '-.', TEAL),
    ]
    for ds, label, mk, ls, col in curve_styles:
        pts = raw[f'L1|{ds}']['C-R']['price_sweep']
        assert len(pts) == 9
        ax.plot(
            [a['r'] for a in pts], [a['P2_over_P1'] for a in pts],
            ls, marker=mk, color=col, label=label, ms=4.2, lw=1.4,
        )
    ax.axhline(1, color='#64748b', ls=':', lw=1.05)
    ax.text(16.0, 1.04, 'Direct parity (1.0)', fontsize=7.8, color='#475569', va='bottom', ha='right')
    ax.set(
        xscale='log',
        xticks=[.5, 1, 2, 4, 8, 16],
        xticklabels=['0.5', '1', '2', '4', '8', '16'],
        xlabel='Output / input token price ratio',
        ylabel='VtE / direct generation cost',
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(frameon=False, loc='upper right')
    grid(ax, 'both')
    save(fig, out, 'price_sweep_L1')


def _guard_not_frozen_results(out_dir: Path) -> None:
    frozen_results = (REPO_ROOT / 'results').resolve()
    resolved_out = out_dir.resolve()
    if resolved_out == frozen_results or frozen_results in resolved_out.parents:
        raise SystemExit(f'Refusing to write into frozen results directory: {resolved_out}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        'results',
        nargs='?',
        type=Path,
        default=REPO_ROOT / 'results',
        help='Path to the frozen results/ folder (default: <repo>/results).',
    )
    cli.add_argument(
        '--kappa-csv',
        type=Path,
        default=None,
        help='Optional path to kappa_cross_study.csv (default: <results>/paper_audits/kappa_cross_study.csv).',
    )
    cli.add_argument(
        '--out',
        type=Path,
        default=REPO_ROOT / 'results_reproduced/paper_figures',
        help='Output directory for rendered PDF figures (default: <repo>/results_reproduced/paper_figures).',
    )
    opt = cli.parse_args()
    _guard_not_frozen_results(opt.out)
    opt.out.mkdir(parents=True, exist_ok=True)
    overview(opt.out)
    policy_architectures(opt.out)
    regime(opt.results, opt.out)
    spend_concentration(opt.results, opt.out, kappa_csv=opt.kappa_csv)
    phases(opt.results, opt.out)
    latency(opt.results, opt.out)
    pareto_and_sweep(opt.results, opt.out)


if __name__ == '__main__':
    main()
