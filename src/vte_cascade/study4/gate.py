"""Study 4 Stage 1: the gate statistics of one cell, the GO rule and the cell selection (SPEC 6).

A *cell* is a dict of per-question arrays of one task x teacher on one block:

* ``D`` loss label of P2-P7 (small answer != teacher thinking answer), ``D9`` loss label of P9
  (teacher short answer != teacher thinking answer);
* ``scores`` {method: array}, higher = accept (``ACC-ALL``: a constant, so it accepts all or nothing);
* ``costs`` USD per question: ``G``, ``V``, ``Sapi`` (teacher calls) and ``s``, ``s16``, ``self``,
  ``router`` (local GPU seconds x rent), the keys of ``api_cost.methods.cost_components``.

Acceptance is projected with ``deployment_feasibility.gate.project_acceptance`` (n_cal = 300,
epsilon = 0.05, whole score groups), so every method faces the same accepted-disagreement budget.
"""

from __future__ import annotations

import numpy as np

from ..api_cost.methods import method_cost
from ..core.ltt import PRIMARY_EPSILON
from ..core.stats import bootstrap_indices
from ..deployment_feasibility.gate import accepted_disagreement_budget, project_acceptance

RIVALS = ["P3", "P4", "P6", "P7", "P9", "ACC-ALL"]  # SPEC 4: the best-valid-rival set
METHODS = ["P2"] + RIVALS
N_CAL = 300
N_DEPLOY = 2000
N_BOOT = 2000
GO_SEED = 20261205
GO_THRESHOLDS = {"M": 7.0, "LB80": 3.0, "S_inf": 30.0, "net2000": 15.0, "logprob": 0.98, "trunc": 0.05}


def loss(cell: dict, method: str) -> np.ndarray:
    return cell["D9"] if method == "P9" else cell["D"]


def cost_of(method: str, accepted: np.ndarray, costs: dict) -> np.ndarray:
    """USD per question. P1-P7 as Study 2; P9 pays the short call and, on reject, the thinking call;
    ACC-ALL pays the draft and, when it accepts nothing, the thinking call (constant score)."""
    if method == "P9":
        return costs["Sapi"] + (~np.asarray(accepted, bool)) * costs["G"]
    if method == "ACC-ALL":
        return costs["s"] + (~np.asarray(accepted, bool)) * costs["G"]
    return method_cost(method, accepted, {"sc": 0.0} | costs)  # method_cost builds every method; P5 (SC-5) is not run


def api_latency(cell: dict, methods: tuple = ("P1", *METHODS)) -> dict:
    """Descriptive, not a criterion (owner request 2026-12-14): per-question API seconds of each method on
    the cell's own projected accept decisions (calls in sequence: e.g. P2 = V, plus G on reject; local GPU
    time excluded), as median and 90th percentile. ``None`` when the cell has no logged latency."""
    lat = cell.get("latency_s")
    if lat is None:
        return {m: None for m in methods}
    zero = {k: np.zeros(len(cell["D"])) for k in cell["costs"]}
    out = {}
    for m in methods:
        acc = np.zeros(len(cell["D"]), bool) if m == "P1" else project_accept_batch(cell["scores"][m], loss(cell, m))[0]
        sec = cost_of(m, acc, zero | lat)
        sec = sec[np.isfinite(sec)]
        out[m] = {"median": float(np.median(sec)), "p90": float(np.percentile(sec, 90)), "n": int(len(sec))}
    return out


def setup_usd(cell: dict, n_cal: int = N_CAL) -> float:
    """Advisor's setup convention: CAL teacher generation, verification and drafts on n_cal questions."""
    c = cell["costs"]
    return n_cal * float(c["G"].mean() + c["V"].mean() + c["s"].mean())


def project_accept_batch(
    scores: np.ndarray, d: np.ndarray, n_cal: int = N_CAL, epsilon: float = PRIMARY_EPSILON, joint: bool = False
):
    """Row-wise ``project_acceptance(..., whole_score_groups=True)`` accept masks for (B, n) arrays.

    Same rule as the scalar function (tested for equality); used only to make the bootstrap fast.
    ``joint=True`` is the Stage 0 comparison, not the SPEC rule: the expected count of accepted
    disagreements is ``n_cal * k / n`` (the rate LTT bounds) instead of ``n_cal * k / n_accepted``.
    """
    scores, d = np.atleast_2d(np.asarray(scores, float)), np.atleast_2d(np.asarray(d, float))
    n = scores.shape[1]
    order = np.argsort(-scores, axis=1, kind="stable")
    s_sorted = np.take_along_axis(scores, order, 1)
    k = np.cumsum(np.take_along_axis(d, order, 1) == 1, axis=1)
    n_rate = n if joint else np.arange(1, n + 1)  # joint: rate over all questions; SPEC: over accepted ones
    feasible = n_cal * (k / n_rate) <= accepted_disagreement_budget(n_cal, epsilon)
    group_end = np.c_[s_sorted[:, 1:] != s_sorted[:, :-1], np.ones(len(scores), bool)]
    feasible &= group_end & np.isfinite(s_sorted)
    any_ok = feasible.any(1)
    j = n - 1 - np.argmax(feasible[:, ::-1], axis=1)
    t = np.where(any_ok, s_sorted[np.arange(len(scores)), j], np.inf)
    return (scores >= t[:, None]) & any_ok[:, None]


def _stats(cell: dict, idx: np.ndarray, accepted: dict[str, np.ndarray]) -> dict:
    """Gate statistics on the questions ``idx`` (B, n) with accept masks (B, n) per method."""
    c = {k: v[idx] for k, v in cell["costs"].items()}
    g_mean = c["G"].mean(1)
    ratio = {m: cost_of(m, accepted[m], c).mean(1) / g_mean for m in accepted}
    margins = {r: 100 * (ratio[r] - ratio["P2"]) for r in accepted if r != "P2"}
    setup = N_CAL * (g_mean + c["V"].mean(1) + c["s"].mean(1))
    return {
        "ratio": ratio,
        "M_R": margins,
        "M": np.min(np.array(list(margins.values())), axis=0),
        "S_inf": 100 * (1 - ratio["P2"]),
        "net2000": 100 * (1 - (N_DEPLOY * ratio["P2"] * g_mean + setup) / (N_DEPLOY * g_mean)),
    }


def gate_cell(
    cell: dict, methods: list[str] = METHODS, n_boot: int = N_BOOT, seed: int = GO_SEED, joint: bool = False
) -> dict:
    """Point statistics and the joint bootstrap (thresholds re-chosen in every resample) of one cell.

    Returns ``ratio`` (cost / P1 cost), ``M_R``, ``M`` = min over rivals, ``S_inf``, ``net2000``
    (percent / pp), the projected thresholds and acceptance, and ``LB80`` = 20th percentile of M.
    """
    n = len(cell["D"])
    point_idx = np.arange(n)[None]
    projection, point_acc = {}, {}
    for m in methods:
        p = project_acceptance(cell["scores"][m], loss(cell, m), N_CAL, PRIMARY_EPSILON, whole_score_groups=True)
        projection[m] = {k: p[k] for k in ("feasible", "t_hat", "accept_rate")}
        point_acc[m] = (
            (np.asarray(cell["scores"][m], float) >= p["t_hat"])[None] if p["feasible"] else np.zeros((1, n), bool)
        )
        if joint:
            point_acc[m] = project_accept_batch(cell["scores"][m], loss(cell, m), joint=True)
            projection[m] = {"accept_rate": float(point_acc[m].mean()), "rule": "joint (Stage 0 comparison)"}
    point = _stats(cell, point_idx, point_acc)
    boot_idx = np.array(bootstrap_indices(n, seed=seed, n_boot=n_boot))
    boot_acc = {
        m: project_accept_batch(np.asarray(cell["scores"][m], float)[boot_idx], loss(cell, m)[boot_idx], joint=joint)
        for m in methods
    }
    boot = _stats(cell, boot_idx, boot_acc)
    scalar = lambda x: float(x[0])  # noqa: E731
    return {
        "n": n,
        "projection": projection,
        "ratio": {m: scalar(v) for m, v in point["ratio"].items()},
        "M_R": {m: scalar(v) for m, v in point["M_R"].items()},
        "M": scalar(point["M"]),
        "S_inf": scalar(point["S_inf"]),
        "net2000": scalar(point["net2000"]),
        "LB80": float(np.percentile(boot["M"], 20)),
        "binding_rival": min(point["M_R"], key=lambda r: point["M_R"][r][0]),
        "r_v": float(cell["costs"]["V"].mean() / cell["costs"]["G"].mean()),
    }


def go_rule(
    stats: dict, probe_passed: bool, logprob_share: float, trunc_share: float, th: dict = GO_THRESHOLDS
) -> dict:
    """SPEC 6 GO rule: every line must hold. Returns each line and ``go``."""
    lines = {
        "probe passed": bool(probe_passed),
        f"logprob availability >= {th['logprob']}": logprob_share >= th["logprob"],
        f"G truncation <= {th['trunc']}": trunc_share <= th["trunc"],
        f"M >= {th['M']} pp": stats["M"] >= th["M"],
        f"LB80(M) >= {th['LB80']} pp": stats["LB80"] >= th["LB80"],
        f"S_inf >= {th['S_inf']}%": stats["S_inf"] >= th["S_inf"],
        f"net(2000) >= {th['net2000']}%": stats["net2000"] >= th["net2000"],
    }
    return {"lines": lines, "go": all(lines.values())}


def select_cells(cells: list[dict]) -> list[dict]:
    """SPEC 6 selection, at most 2 cells. ``cells``: dicts with ``task``, ``teacher``, ``go``, ``LB80``.

    1. GO cells in both tasks: the (task A, task B) pair with different teachers that maximizes the
       smaller LB80; each uses its task's B1.
    2. GO cells in one task: the best (highest LB80) on B1 and, if a GO cell with another teacher
       exists, the best of those on B2.
    Ties are broken by the order of ``cells``. Returns the chosen cells with a ``block`` key.
    """
    go = [c for c in cells if c["go"]]
    tasks = sorted({c["task"] for c in go})
    if len(tasks) == 2:
        pairs = [
            (a, b)
            for a in go
            if a["task"] == tasks[0]
            for b in go
            if b["task"] == tasks[1] and a["teacher"] != b["teacher"]
        ]
        if pairs:
            a, b = max(pairs, key=lambda p: min(p[0]["LB80"], p[1]["LB80"]))
            return [dict(a, block="b1"), dict(b, block="b1")]
        # every cross-task pair shares a teacher: fall through to the best single task
    if not go:
        return []
    best = max(go, key=lambda c: c["LB80"])
    others = [c for c in go if c["task"] == best["task"] and c["teacher"] != best["teacher"]]
    chosen = [dict(best, block="b1")]
    if others:
        chosen.append(dict(max(others, key=lambda c: c["LB80"]), block="b2"))
    return chosen
