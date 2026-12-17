"""Break-even volume, net savings and the phase diagram of the advisor's analytic model.

Advisor note (``ShrfI-1.pdf``, change 1). With ``r_s = C_s / C_L`` (small / large cost),
``r_v = C_v / C_L`` (verify / large cost) and the acceptance rate ``alpha`` at risk level
``epsilon``, the economic condition per query is

    alpha > r_s + r_v

and, counting the one-off cost of the ``n`` calibration questions, the break-even volume is

    N* = n * (1 + r_s + r_v) / (alpha - r_s - r_v).

The general form used everywhere else in this package is

    net_b(N) = N * mean(C_b - C_VtE) - (U_VtE - U_b)

with ``C`` the per-question cost of a method and ``U`` its one-off setup cost. The PDF
formula is the special case ``b`` = "always large" (``U_b = 0``),
``mean(C_b - C_VtE) = mean(A * C_L) - C_s - C_v`` (teacher restarts fully on reject) and
``U_VtE = n * (C_L + C_s + C_v) = n * C_L * (1 + r_s + r_v)``.

Money (USD) and serving time (seconds) are never mixed: every function takes the costs of
one unit and returns a result in that unit.
"""

from __future__ import annotations

import numpy as np

# A per-query saving below this is a tie: the decimal numbers of the note are not
# exactly representable in binary floating point, and a saving of 1e-13 has no payback
# in any realistic traffic volume.
TIE_TOL = 1e-12

# Method labels of the phase diagram.
LARGE = "large_alone"
SMALL = "small_alone"
CASCADE = "small_only_cascade"
VTE = "vte"
SD = "speculative_decoding"


def pdf_break_even_volume(n_cal: float, r_s: float, r_v: float, alpha: float) -> float | None:
    """Break-even volume of the PDF model: ``n (1 + r_s + r_v) / (alpha - r_s - r_v)``.

    Returns ``None`` when the model has no finite break-even volume, i.e. when the
    per-query saving ``alpha - r_s - r_v`` is not strictly positive (no saving at all, or
    a loss on every query). ``n_cal = 0`` (no calibration cost) gives ``N* = 0``.
    """
    gap = float(alpha) - float(r_s) - float(r_v)
    if gap <= TIE_TOL:
        # a tie (or a loss) on every query: no finite break-even volume
        return None
    return float(n_cal) * (1.0 + float(r_s) + float(r_v)) / gap


def pdf_net_savings(n_queries: float, n_cal: float, r_s: float, r_v: float, alpha: float) -> float:
    """Net saving of the PDF model after ``n_queries`` post-calibration queries.

    ``net(N) = N (alpha - r_s - r_v) - n (1 + r_s + r_v)``, in units of ``C_L``.
    """
    gap = float(alpha) - float(r_s) - float(r_v)
    if gap <= TIE_TOL:
        gap = 0.0
    return float(n_queries) * gap - float(n_cal) * (1.0 + float(r_s) + float(r_v))


def pdf_first_positive_volume(n_cal: float, r_s: float, r_v: float, alpha: float) -> int | None:
    """Smallest integer number of post-calibration queries with strictly positive net saving.

    ``net(N) > 0`` holds exactly for ``N > N*``, so the answer is ``floor(N*) + 1``.
    ``None`` when no finite volume gives a strictly positive saving.
    """
    n_star = pdf_break_even_volume(n_cal, r_s, r_v, alpha)
    if n_star is None:
        return None
    return int(np.floor(n_star)) + 1


def net_savings(n_queries: float, mean_cost_gap: float, setup_gap: float) -> float:
    """``net_b(N) = N * mean(C_b - C_VtE) - (U_VtE - U_b)``.

    ``mean_cost_gap`` is the per-query saving of VtE over baseline ``b`` (positive means
    VtE is cheaper per query), ``setup_gap`` is the extra one-off cost of VtE (positive
    means VtE costs more to set up).
    """
    return float(n_queries) * float(mean_cost_gap) - float(setup_gap)


def break_even_volume(mean_cost_gap: float, setup_gap: float) -> float | None:
    """General break-even volume: ``(U_VtE - U_b) / mean(C_b - C_VtE)``.

    ``None`` when there is no finite break-even: no per-query saving (``mean_cost_gap <= 0``)
    or no setup difference to recover. A negative setup gap (VtE is cheaper to set up) gives
    ``N* = 0``: VtE is ahead from the first query.
    """
    if float(mean_cost_gap) <= 0:
        return None
    return float(setup_gap) / float(mean_cost_gap)


def first_positive_volume(mean_cost_gap: float, setup_gap: float) -> int | None:
    """Smallest integer ``N >= 1`` with a strictly positive net saving, or ``None``."""
    n_star = break_even_volume(mean_cost_gap, setup_gap)
    if n_star is None:
        return None
    return int(np.floor(n_star)) + 1


def per_query_saving(
    accept_mask: np.ndarray, large_cost: np.ndarray, small_cost: np.ndarray, verify_cost: np.ndarray
) -> float:
    """Mean per-query saving of VtE over "always large", teacher restarting fully on reject.

    ``mean(A * C_L - C_s - C_v)``. ``mean(A * C_L)`` is *not* replaced by
    ``alpha * mean(C_L)``: the two differ whenever ``C_L`` varies over the questions.
    """
    a = np.asarray(accept_mask, float)
    c_l = np.asarray(large_cost, float)
    return float((a * c_l).mean() - np.asarray(small_cost, float).mean() - np.asarray(verify_cost, float).mean())


def phase_regions(
    alpha: float,
    r_s: float,
    r_v: float,
    alpha_cascade: float | None = None,
    sd_ratio: float | None = None,
) -> dict:
    """Winner regions of the phase diagram at one point.

    Parameters
    ----------
    alpha : float
        Acceptance rate of the teacher verifier at the target risk.
    r_s, r_v : float
        Small / large and verify / large cost ratios.
    alpha_cascade : float, optional
        Acceptance rate of the ordinary small-only cascade (its own router). If given, the
        cascade region is drawn; otherwise the cascade is not a rival at this point.
    sd_ratio : float, optional
        Measured cost ratio of speculative decoding against the large model (local regime
        only). Speculative decoding does not depend on ``alpha``, so it is a constant.

    Returns
    -------
    dict
        Per-query costs of the four rivals in units of ``C_L``, the region each method wins,
        and the VtE break-even volume.
    """
    c_large = 1.0
    c_vte = float(r_s) + float(r_v) + (1.0 - float(alpha))
    c_small = float(r_s)
    c_cascade = None if alpha_cascade is None else float(r_s) + (1.0 - float(alpha_cascade))
    costs = {LARGE: c_large, VTE: c_vte, SMALL: c_small}
    if c_cascade is not None:
        costs[CASCADE] = c_cascade
    if sd_ratio is not None:
        costs[SD] = float(sd_ratio)
    # "wins" = cheapest per query (setup costs are reported separately)
    winner = min(costs, key=lambda k: costs[k])
    return {
        "costs": costs,
        "winner": winner,
        "vte_pays_per_query": bool(c_vte < c_large),
        "vte_beats_cascade": None if c_cascade is None else bool(c_vte < c_cascade),
        "vte_beats_sd": None if sd_ratio is None else bool(c_vte < float(sd_ratio)),
    }


ELIGIBLE_METHODS = (LARGE, VTE, CASCADE, SD)


def phase_grid(
    alpha_grid: np.ndarray,
    r_v_grid: np.ndarray,
    r_s: float,
    alpha_cascade: float | None = None,
    sd_ratio: float | None = None,
    n_cal: float = 0.0,
    eligible: tuple[str, ...] = ELIGIBLE_METHODS,
) -> dict:
    """Phase diagram over ``(alpha, r_v)`` with ``r_s`` fixed.

    The winner of a cell is the cheapest method **among the eligible ones**. The small
    model alone is not eligible: it does not control the disagreement with the teacher, so
    it is not a rival at comparable fidelity. Its cost is still returned, as a reference.

    Returns a dict of arrays with the per-query cost of every method, the winning region
    of every cell, and the break-even volume of every cell.
    """
    alpha_grid = np.asarray(alpha_grid, float)
    r_v_grid = np.asarray(r_v_grid, float)
    a, v = np.meshgrid(alpha_grid, r_v_grid, indexing="ij")
    c_vte = r_s + v + (1.0 - a)
    costs = {LARGE: np.ones_like(a), VTE: c_vte, SMALL: np.full_like(a, r_s)}
    if alpha_cascade is not None:
        costs[CASCADE] = np.full_like(a, r_s + (1.0 - alpha_cascade))
    if sd_ratio is not None:
        costs[SD] = np.full_like(a, float(sd_ratio))
    usable = [k for k in eligible if k in costs]
    labels = np.empty(a.shape, dtype=object)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            labels[i, j] = min(usable, key=lambda k: costs[k][i, j])
    gap = a - r_s - v
    with np.errstate(divide="ignore", invalid="ignore"):
        n_star = np.where(gap > 0, n_cal * (1.0 + r_s + v) / gap, np.nan)
    return {
        "alpha": alpha_grid,
        "r_v": r_v_grid,
        "r_s": float(r_s),
        "costs": costs,
        "winner": labels,
        "vte_pays": gap > 0,
        "pdf_break_even_volume": n_star,
        "gap": gap,
    }
