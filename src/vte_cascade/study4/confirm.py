"""Study 4 Stage 2: CAL thresholds, the prediction lock and the one TEST evaluation (SPEC 7).

Cells are the dicts of ``study4.gate``. Every method is judged only with the threshold it got from
CAL; nothing here looks at TEST to choose anything except the separate TEST-oracle diagnostic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.ltt import PRIMARY_EPSILON, accept, ltt_threshold, resplit_test
from ..core.stats import bootstrap_indices, percentile_ci
from ..deployment_feasibility.economics import break_even_volume
from ..deployment_feasibility.gate import clopper_pearson_interval
from ..deployment_feasibility.r3_sample import digest, read_json, write_json
from ..providers.api_client import now
from .gate import METHODS, N_BOOT, N_CAL, N_DEPLOY, RIVALS, cost_of, loss, setup_usd

C2A_NET = 15.0  # percent of P1 cost at N = 2000
C2B_MARGIN = 5.0  # pp of P1 cost
C3_MAE = 3.0  # pp
LOCAL_KEYS = ("s", "s16", "self", "router")


def thresholds(cal: dict, methods: list[str] = METHODS, epsilon: float = PRIMARY_EPSILON) -> dict:
    """LTT threshold (201-level grid) of every method on CAL; None = accept nothing."""
    return {m: ltt_threshold(cal["scores"][m], loss(cal, m), epsilon) for m in methods}


def ratios(cell: dict, t: dict, idx: np.ndarray | None = None) -> dict:
    """Cost / P1 cost of every method in ``t`` on the questions ``idx``; P1 = 1."""
    idx = np.arange(len(cell["D"])) if idx is None else idx
    c = {k: v[idx] for k, v in cell["costs"].items()}
    g = c["G"].mean()
    return {"P1": 1.0} | {m: float(cost_of(m, accept(cell["scores"][m][idx], t[m]), c).mean() / g) for m in t}


# ---------------------------------------------------------------- prediction lock
def with_local(cell: dict, local_usd: dict) -> dict:
    """The cell with its local cost components replaced by per-question constants (UNLABELED means)."""
    n = len(cell["D"])
    return dict(cell, costs=cell["costs"] | {k: np.full(n, float(local_usd[k])) for k in LOCAL_KEYS})


def predict(cal: dict, local_usd: dict, n_boot: int = N_BOOT, seed: int = 0, n_test: int = N_DEPLOY) -> dict:
    """Locked predictions: saving vs P1 (percent) of every run method and the margins M_R of P2.

    Acceptance and teacher cost come from CAL with CAL thresholds; local cost (r_s, local seconds)
    from the UNLABELED drafts. 95% prediction interval: bootstrap over CAL with thresholds re-chosen,
    plus normal TEST sampling noise of a mean over ``n_test`` questions (delta method on CAL).
    """
    cell = with_local(cal, local_usd)
    t = thresholds(cell)

    def quantities(r: dict) -> dict:
        return {f"saving_{m}": 100 * (1 - r[m]) for m in METHODS} | {f"M_{m}": 100 * (r[m] - r["P2"]) for m in RIVALS}

    point = quantities(ratios(cell, t))
    g = cell["costs"]["G"]
    # per-question linearized ratio contributions -> TEST sampling sd of each quantity
    per_q = {m: cost_of(m, accept(cell["scores"][m], t[m]), cell["costs"]) for m in METHODS}
    lin = {m: (per_q[m] - (per_q[m].mean() / g.mean()) * g) / g.mean() for m in METHODS}
    sd = {f"saving_{m}": 100 * lin[m].std(ddof=1) / np.sqrt(n_test) for m in METHODS} | {
        f"M_{m}": 100 * (lin[m] - lin["P2"]).std(ddof=1) / np.sqrt(n_test) for m in RIVALS
    }
    rng = np.random.default_rng(seed)
    boot = [
        quantities(ratios(cell, thresholds({**cell, **sub(cell, i)}), i))
        for i in bootstrap_indices(len(g), seed, n_boot)
    ]
    out = {"thresholds": t, "local_usd_per_q": dict(local_usd), "n_cal": len(g), "quantities": {}}
    for k, v in point.items():
        draws = np.array([b[k] for b in boot]) + rng.normal(0, sd[k], len(boot))
        out["quantities"][k] = {"point": v, "pi95": percentile_ci(draws), "test_sd": sd[k]}
    return out


def sub(cell: dict, i: np.ndarray) -> dict:
    """Arrays of a cell on the questions ``i`` (for re-choosing thresholds inside a resample)."""
    return {k: cell[k][i] for k in ("D", "D9") if k in cell} | {"scores": {m: v[i] for m, v in cell["scores"].items()}}


def lock_predictions(run: Path, record: dict) -> str:
    """Write ``predictions.json`` and ``prediction-lock.json`` (its SHA-256); refuses to overwrite."""
    path = run / "predictions.json"
    if path.exists():
        raise ValueError("predictions.json exists: a prediction is locked once")
    write_json(path, record)
    write_json(run / "prediction-lock.json", {"sha256": digest(path)})
    return digest(path)


def require_lock(run: Path) -> dict:
    """The TEST loader's guard: the locked prediction, or an error if it is missing or changed."""
    path, lock = run / "predictions.json", run / "prediction-lock.json"
    if not path.exists() or not lock.exists():
        raise PermissionError("TEST refused: no locked prediction (predictions.json + prediction-lock.json)")
    if digest(path) != read_json(lock)["sha256"]:
        raise PermissionError("TEST refused: predictions.json differs from its lock")
    return read_json(path)


def load_test(run: Path, loader):
    """Call ``loader()`` (the only way TEST arrays are read) after the lock check; logs the read."""
    require_lock(run)
    with open(run / "test_loads.log", "a") as f:
        f.write(f"{now()} stage=S4-CONFIRM-TEST\n")
    return loader()


# ---------------------------------------------------------------- TEST evaluation
def oracle_diagnostic(test: dict, methods: list[str] = METHODS, epsilon: float = PRIMARY_EPSILON) -> dict:
    """TEST-oracle diagnostic (not a criterion): each method's cost at its loosest TEST threshold with
    TEST risk <= epsilon, and its risk-cost curve over all TEST score values."""
    out = {}
    for m in methods:
        s = np.asarray(test["scores"][m], float)
        curve = []
        for t in np.unique(s[np.isfinite(s)])[::-1]:
            a = s >= t
            curve.append(
                {
                    "t": float(t),
                    "accept": float(a.mean()),
                    "risk": float((a & (loss(test, m) == 1)).mean()),
                    "ratio": ratios(test, {m: t})[m],
                }
            )
        ok = [c for c in curve if c["risk"] <= epsilon]
        best = (
            min(ok, key=lambda c: c["ratio"])
            if ok
            else {"t": None, "accept": 0.0, "risk": 0.0, "ratio": ratios(test, {m: None})[m]}
        )
        out[m] = {"oracle": best, "curve": curve}
    return out


def evaluate(
    cal: dict,
    test: dict,
    t: dict,
    prediction: dict | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
    resplit: bool = True,
) -> dict:
    """C1, C2a, C2b, C3 of one cell with the CAL thresholds ``t``.

    Each status is met / not met / not comparable / not measured.
    """
    n = len(test["D"])
    r = ratios(test, t)
    methods = {}
    for m in t:
        a = accept(test["scores"][m], t[m])
        k = int((a & (loss(test, m) == 1)).sum())
        lo = clopper_pearson_interval(k, n)[0]
        methods[m] = {
            "t_hat": t[m],
            "accept": float(a.mean()),
            "risk": k / n,
            "risk_ci95": clopper_pearson_interval(k, n),
            "label": (
                "clearly infeasible" if lo > PRIMARY_EPSILON else "infeasible" if k / n > PRIMARY_EPSILON else "valid"
            ),
            "ratio": r[m],
        }
    p2 = methods["P2"]
    out = {"n_test": n, "methods": methods}

    # C1 risk
    c1 = {"risk": p2["risk"], "met": p2["risk"] <= PRIMARY_EPSILON}
    if resplit:
        pool_s = np.r_[cal["scores"]["P2"], test["scores"]["P2"]]
        c1["resplit"] = resplit_test(pool_s, np.r_[cal["D"], test["D"]], [PRIMARY_EPSILON], [N_CAL])[0]
        c1["met"] = c1["met"] and c1["resplit"]["violation"] <= 0.10
    out["C1"] = dict(c1, status="met" if c1["met"] else "not met")

    # C2a net saving at N = 2000 with CAL setup
    g_mean = float(test["costs"]["G"].mean())
    gap = g_mean * (1 - r["P2"])  # USD per question saved vs P1
    setup = setup_usd(cal)
    net = 100 * (N_DEPLOY * gap - setup) / (N_DEPLOY * g_mean)
    n15_gap = gap - (C2A_NET / 100) * g_mean
    out["C2a"] = {
        "net2000": net,
        "S_inf": 100 * (1 - r["P2"]),
        "N_BE": break_even_volume(gap, setup),
        "N_15": setup / n15_gap if n15_gap > 0 else None,
        "status": "met" if net >= C2A_NET else "not met",
    }

    # C2b against the best valid rival, CAL thresholds only
    valid = [m for m in RIVALS if m in methods and methods[m]["label"] == "valid"]
    c2b = {"valid_rivals": valid, "infeasible": [m for m in RIVALS if m in methods and m not in valid]}
    if p2["label"] != "valid":
        c2b.update(status="not met", reason="VtE violates the risk constraint (C1)")
    elif not valid:
        c2b.update(status="not comparable", reason="no rival meets the risk constraint")
    else:
        best = min(valid, key=lambda m: r[m])
        idx = np.array(bootstrap_indices(n, seed, n_boot))
        c = test["costs"]
        cost_best = cost_of(best, accept(test["scores"][best], t[best]), c)
        cost_p2 = cost_of("P2", accept(test["scores"]["P2"], t["P2"]), c)
        diffs = 100 * (cost_best[idx].mean(1) - cost_p2[idx].mean(1)) / c["G"][idx].mean(1)
        margin = 100 * (r[best] - r["P2"])
        ci = percentile_ci(diffs)
        c2b.update(
            best_valid_rival=best,
            margin=margin,
            ci95=ci,
            status="met" if margin >= C2B_MARGIN and ci[0] > 0 else "not met",
        )
    out["C2b"] = c2b

    # C3 prediction
    if prediction is None:
        out["C3"] = {"status": "not measured"}
    else:
        observed = {f"saving_{m}": 100 * (1 - r[m]) for m in t} | {
            f"M_{m}": 100 * (r[m] - r["P2"]) for m in RIVALS if m in t
        }
        rows = {
            k: {"pred": q["point"], "obs": observed[k], "inside_pi": q["pi95"][0] <= observed[k] <= q["pi95"][1]}
            for k, q in prediction["quantities"].items()
            if k in observed
        }
        mae = float(np.mean([abs(v["pred"] - v["obs"]) for k, v in rows.items() if k.startswith("saving_")]))
        inside = sum(v["inside_pi"] for v in rows.values())
        out["C3"] = {
            "rows": rows,
            "mae_savings_pp": mae,
            "inside_pi": f"{inside}/{len(rows)}",
            "note": "the predictions of one cell share the same questions",
            "status": "met" if mae <= C3_MAE and inside == len(rows) else "not met",
        }
    out["decisive_win"] = all(out[k]["status"] == "met" for k in ("C1", "C2a", "C2b"))
    return out
