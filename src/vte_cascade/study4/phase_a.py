"""Study 4 Phase A (SPEC 9): offline analyses on saved data. CPU only, no API call, no new labels.

A1  LTT error correlation (Study 2 P6 5/5, VtE L2, R3 errors), Bonferroni cost;
A2  R3 weak spots (optimistic errors, near-trivial guarantee, small-only rivals, shift);
A3  rival matrix (Studies 1-3, R3) and A4 retrospective regime map: ``phase_a_matrix.py``.

Everything here is **retrospective** (outcomes already seen). Study 2 TEST reads are logged in
``results/study4/phaseA/test_loads.log``. Run: ``python -m vte_cascade.study4.phase_a``.
"""

from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import beta, ks_2samp

from ..api_cost.methods import api_cost_scores
from ..api_cost.setting import load_setting
from ..core.ltt import PRIMARY_EPSILON, accept, candidate_thresholds, clopper_pearson_upper, ltt_threshold
from ..core.stats import auroc, percentile_ci
from ..deployment_feasibility.gate import clopper_pearson_interval
from ..deployment_feasibility.prediction import observe, predict

S2_RUN = "runs/study2"
R3_RUN = Path("runs/advisor-revision/r3_20261127")
OUT = Path("results/study4/phaseA")
TEST_LOG = OUT / "test_loads.log"
TEACHERS5 = ["L1", "L2", "L3", "L4", "L5"]
N_SPLITS, SEED0 = 1000, 5000  # Study 2 re-split convention (core.ltt.resplit_test)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def ltt_delta(scores: np.ndarray, d: np.ndarray, eps: float, delta: float) -> float | None:
    """``core.ltt.ltt_threshold`` with another delta (same grid, same fixed sequence, same ``score >= t``)."""
    scores, d = np.asarray(scores, float), np.asarray(d, float)
    n, cands = len(scores), candidate_thresholds(scores)
    if not len(cands):
        return None
    order = np.argsort(-scores, kind="stable")
    cum = np.concatenate([[0], np.cumsum(d[order])])
    k = cum[np.searchsorted(-scores[order], -cands, side="right")].astype(int)
    upper = np.where(k >= n, 1.0, beta.ppf(1 - delta, k + 1, np.maximum(n - k, 1)))
    passes = upper <= eps
    last = (len(passes) if passes.all() else int(np.argmin(passes))) - 1
    return float(cands[last]) if last >= 0 else None


def risk(scores, d, t) -> tuple[float, int, float]:
    a = accept(scores, t)
    k = int((a & (np.asarray(d) == 1)).sum())
    return k / len(d), k, float(a.mean())


# ---------------------------------------------------------------- Study 2 data
@lru_cache(maxsize=1)
def study2() -> dict:
    """{setting key: (prediction setting, CAL table, TEST table, CAL scores, TEST scores)} (15 settings)."""
    settings = (
        json.load(open(f"{S2_RUN}/predictions_C.json"))["settings"]
        | json.load(open(f"{S2_RUN}/predictions_C_L5.json"))["settings"]
    )
    out = {}
    for key, s in settings.items():
        cal = load_setting(S2_RUN, s["model"], s["ds"], "cal", "C5", test_log_path=str(TEST_LOG))
        test = load_setting(S2_RUN, s["model"], s["ds"], "test", "C5", test_log_path=str(TEST_LOG))
        out[key] = (s, cal, test, api_cost_scores(cal, s["scorers"]), api_cost_scores(test, s["scorers"]))
    return out


# ---------------------------------------------------------------- A1
def resplit_matrix(pools: dict[str, tuple[np.ndarray, np.ndarray]], deltas=(0.10,), n_cal=300, n_splits=N_SPLITS):
    """Shared re-splits of several settings on the same questions: {delta: (n_splits, k) violation matrix},
    and the risk matrix at delta 0.10. Split j uses ``default_rng(5000 + j)``; CAL = first n_cal of the
    first half, TEST = second half (as ``core.ltt.resplit_test``). Also (exploratory) the violation matrix of
    the risk of t on the whole pool (the pool taken as the population: no TEST sampling noise)."""
    n = len(next(iter(pools.values()))[0])
    half = n // 2
    keys = list(pools)
    viol = {dl: np.zeros((n_splits, len(keys)), bool) for dl in deltas}
    pool_viol = {dl: np.zeros((n_splits, len(keys)), bool) for dl in deltas}
    risks = np.zeros((n_splits, len(keys)))
    for j in range(n_splits):
        perm = np.random.default_rng(SEED0 + j).permutation(n)
        cal, test = perm[: min(n_cal, half)], perm[half:]
        for i, key in enumerate(keys):
            s, d = pools[key]
            for dl in deltas:
                t = (
                    ltt_threshold(s[cal], d[cal], PRIMARY_EPSILON)
                    if dl == 0.10
                    else ltt_delta(s[cal], d[cal], PRIMARY_EPSILON, dl)
                )
                r = risk(s[test], d[test], t)[0]
                viol[dl][j, i] = r > PRIMARY_EPSILON
                pool_viol[dl][j, i] = risk(s, d, t)[0] > PRIMARY_EPSILON
                if dl == 0.10:
                    risks[j, i] = r
    return keys, viol, risks, pool_viol


POP_SEED, N_POP_REPS = 20261215, 2000


def population_bootstrap(
    pools: dict[str, tuple[np.ndarray, np.ndarray]],
    n_cal: int,
    n_test: int = 500,
    n_reps: int = N_POP_REPS,
    seed: int = POP_SEED,
):
    """The pooled questions as the population (owner request 2026-12-14). Replicate r draws CAL (n_cal) and an
    independent TEST (n_test) WITH replacement, with ``default_rng((seed, n_cal, r))``, shared by all settings
    (as in the real study). t_hat = ``ltt_threshold`` on CAL (eps 0.05, delta 0.10, same grid). Returns
    (n_reps, k) violation matrices of the TRUE risk (risk of t_hat on the whole pool) and of the TEST risk."""
    keys = list(pools)
    n = len(pools[keys[0]][0])
    true_v = np.zeros((n_reps, len(keys)), bool)
    test_v = np.zeros((n_reps, len(keys)), bool)
    true_r = np.zeros((n_reps, len(keys)))
    for r in range(n_reps):
        rng = np.random.default_rng((seed, n_cal, r))
        cal, test = rng.integers(0, n, n_cal), rng.integers(0, n, n_test)
        for i, key in enumerate(keys):
            s, d = pools[key]
            t = ltt_threshold(s[cal], d[cal], PRIMARY_EPSILON)
            true_r[r, i] = risk(s, d, t)[0]
            true_v[r, i] = true_r[r, i] > PRIMARY_EPSILON
            test_v[r, i] = risk(s[test], d[test], t)[0] > PRIMARY_EPSILON
    return keys, true_v, test_v, true_r


def popboot_summary(keys: list[str], true_v: np.ndarray, test_v: np.ndarray, true_r: np.ndarray) -> dict:
    n = len(true_v)
    cp = {k: list(clopper_pearson_interval(int(c), n)) for k, c in zip(keys, true_v.sum(0))}
    cp_test = {k: list(clopper_pearson_interval(int(c), n)) for k, c in zip(keys, test_v.sum(0))}
    return {
        "true_risk": correlation_summary(keys, true_v)
        | {"violation_cp95": cp, "mean_true_risk": dict(zip(keys, true_r.mean(0)))},
        "test_risk": correlation_summary(keys, test_v) | {"violation_cp95": cp_test},
        "test_noise_extra": dict(zip(keys, test_v.mean(0) - true_v.mean(0))),
    }


def correlation_summary(keys: list[str], v: np.ndarray) -> dict:
    p = v.mean(0)
    phi = np.corrcoef(v.T.astype(float)) if v.std(0).min() > 0 else np.full((len(keys), len(keys)), np.nan)
    return {
        "violation_rate": dict(zip(keys, p)),
        "phi": [[float(x) for x in row] for row in phi],
        "mean_offdiag_phi": float(phi[~np.eye(len(keys), dtype=bool)].mean()),
        "P_all_violate": float(v.all(1).mean()),
        "n_all_violate": int(v.all(1).sum()),
        "n_splits": len(v),
        "P_all_violate_cp95": list(clopper_pearson_interval(int(v.all(1).sum()), len(v))),
        "product_of_marginals": float(np.prod(p)),
        "P_any_violate": float(v.any(1).mean()),
        "independent_any": float(1 - np.prod(1 - p)),
    }


def a1(data: dict | None = None) -> dict:
    data = data or study2()
    keys = [f"{t}|math" for t in TEACHERS5]
    out = {"settings": {}, "note": "retrospective: Study 2 MATH CAL 500 / TEST 500 (closed study)"}
    # (a) shared draws and nested accept sets
    self_cal = [data[k][3]["P6"] for k in keys]
    self_test = [data[k][4]["P6"] for k in keys]
    out["shared"] = {
        "P6_cal_scores_identical": all(np.array_equal(self_cal[0], x) for x in self_cal),
        "P6_test_scores_identical": all(np.array_equal(self_test[0], x) for x in self_test),
        "n_cal": len(self_cal[0]),
        "n_test": len(self_test[0]),
        "D_test_pairwise_phi": float(
            np.mean(
                [np.corrcoef(data[a][2]["D"], data[b][2]["D"])[0, 1] for i, a in enumerate(keys) for b in keys[i + 1 :]]
            )
        ),
    }
    rows, t6 = [], {}
    for k in keys:
        s, cal, test, sc, st = data[k]
        t = ltt_threshold(sc["P6"], cal["D"], PRIMARY_EPSILON)
        t02 = ltt_delta(sc["P6"], cal["D"], PRIMARY_EPSILON, 0.02)
        t2 = ltt_threshold(sc["P2"], cal["D"], PRIMARY_EPSILON)
        t2_02 = ltt_delta(sc["P2"], cal["D"], PRIMARY_EPSILON, 0.02)
        t6[k] = t
        cr, _, ca = risk(sc["P6"], cal["D"], t)
        tr, tk, ta = risk(st["P6"], test["D"], t)
        lo, hi = clopper_pearson_interval(tk, len(test["D"]))
        tr02, _, ta02 = risk(st["P6"], test["D"], t02)
        p2r, p2k, p2a = risk(st["P2"], test["D"], t2)
        p2r02, _, p2a02 = risk(st["P2"], test["D"], t2_02)
        rows.append(
            {
                "setting": k,
                "teacher": s["model"],
                "P6_t_hat": t,
                "P6_cal_risk": cr,
                "P6_cal_accept": ca,
                "P6_test_risk": tr,
                "P6_test_k": tk,
                "P6_test_cp95_lo": lo,
                "P6_test_cp95_hi": hi,
                "P6_test_accept": ta,
                "raw_D_test": float(test["D"].mean()),
                "P6_t_hat_delta02": t02,
                "P6_test_accept_delta02": ta02,
                "P6_test_risk_delta02": tr02,
                "P2_t_hat": t2,
                "P2_test_risk": p2r,
                "P2_test_k": p2k,
                "P2_test_cp95_lo": clopper_pearson_interval(p2k, len(test["D"]))[0],
                "P2_test_cp95_hi": clopper_pearson_interval(p2k, len(test["D"]))[1],
                "P2_test_accept": p2a,
                "P2_t_hat_delta02": t2_02,
                "P2_test_accept_delta02": p2a02,
                "P2_test_risk_delta02": p2r02,
            }
        )
    # nested accept sets on TEST (same score, different thresholds)
    sets = sorted(((t6[k], accept(self_test[0], t6[k])) for k in keys), key=lambda x: -x[0])
    out["shared"]["accept_sets_nested"] = all(not (a & ~b).any() for (_, a), (_, b) in zip(sets, sets[1:]))
    # (b) shared re-splits
    pools6 = {k: (np.r_[data[k][3]["P6"], data[k][4]["P6"]], np.r_[data[k][1]["D"], data[k][2]["D"]]) for k in keys}
    pools2 = {k: (np.r_[data[k][3]["P2"], data[k][4]["P2"]], np.r_[data[k][1]["D"], data[k][2]["D"]]) for k in keys}
    # n_cal 300 / TEST 500 = core.ltt.resplit_test convention; n_cal 500 / TEST 500 = the real Study 2 sizes
    # (owner request 2026-12-14). Same seeds, so both sizes use the same permutations.
    for n_cal, tag in ((300, ""), (500, "_cal500")):
        _, v6, r6, pv6 = resplit_matrix(pools6, deltas=(0.10, 0.02), n_cal=n_cal)
        _, v2, r2, pv2 = resplit_matrix(pools2, deltas=(0.10, 0.02), n_cal=n_cal)
        out[f"pool_risk_P6{tag}"] = correlation_summary(keys, pv6[0.10])  # exploratory
        out[f"pool_risk_P2{tag}"] = correlation_summary(keys, pv2[0.10])  # exploratory
        out[f"resplit_P6{tag}"] = correlation_summary(keys, v6[0.10]) | {
            "mean_risk": dict(zip(keys, r6.mean(0))),
            "n_cal": n_cal,
            "n_test": len(pools6[keys[0]][0]) // 2,
        }
        out[f"resplit_P6{tag}_delta02"] = correlation_summary(keys, v6[0.02])
        out[f"resplit_P2{tag}"] = correlation_summary(keys, v2[0.10]) | {"mean_risk": dict(zip(keys, r2.mean(0)))}
        out[f"resplit_P2{tag}_delta02"] = correlation_summary(keys, v2[0.02])
        for r in rows:
            r[f"P6_resplit{tag}_violation"] = out[f"resplit_P6{tag}"]["violation_rate"][r["setting"]]
            r[f"P6_resplit{tag}_mean_risk"] = out[f"resplit_P6{tag}"]["mean_risk"][r["setting"]]
            r[f"P2_resplit{tag}_violation"] = out[f"resplit_P2{tag}"]["violation_rate"][r["setting"]]
        out[f"phi_P6{tag}"] = out[f"resplit_P6{tag}"]["phi"]
    # (b3) population bootstrap: the 1,000 pooled questions as the population, draws with replacement
    for n_cal in (500, 300):
        for name, pools in (("P6", pools6), ("P2", pools2)):
            out[f"popboot_{name}_cal{n_cal}"] = popboot_summary(*population_bootstrap(pools, n_cal)) | {
                "n_cal": n_cal,
                "n_test": 500,
                "n_reps": N_POP_REPS,
                "seed": POP_SEED,
            }
    out["settings"] = rows
    return out


# ---------------------------------------------------------------- R3 data
@lru_cache(maxsize=1)
def r3() -> dict:
    """R3 CAL and TEST settings (per-question costs; draft cost per question from its own batch)."""
    from ..deployment_feasibility import r3 as r3mod

    manifest = r3mod.manifest_of(R3_RUN)
    out = {}
    rent = json.load(open("configs/advisor-revision/r3.json"))["RENT_USD_PER_HOUR"] / 3600
    for split in ("cal", "test"):
        settings, _ = r3mod.settings_for(R3_RUN, manifest, split)
        rows, _ = r3mod.draft_rows(R3_RUN, manifest, split)
        receipt = json.load(open(R3_RUN / "drafts" / split / "receipt.json"))
        per_q = []
        for name in sorted(receipt["files"]):
            b = json.load(open(R3_RUN / "drafts" / split / name))
            per_q += [b["seconds"] / len(b["rows"]) * rent] * len(b["rows"])
        out[split] = {"settings": settings, "rows": rows, "small_per_q": np.array(per_q)}
    out["predictions"] = json.load(open(R3_RUN / "predictions.json"))
    out["report"] = json.load(open(R3_RUN / "report.json"))
    return out


def saving_terms(cal: dict, test: dict, t: float | None) -> dict:
    """Exact split of the R3 error (predicted - observed saving, pp) into acceptance, draft-cost,
    verify-cost and teacher-cost (normalisation) terms. Saving = 100 [mean(A C_L)/L - s/L - v/L]."""

    def parts(st):
        a = accept(st["score"], t)
        L = st["cost"]["large"].mean()
        return (a * st["cost"]["large"]).mean() / L, st["cost"]["small"].mean(), st["cost"]["verify"].mean(), L

    ac, sc, vc, lc = parts(cal)
    at, s_t, vt, lt = parts(test)
    terms = {
        "acceptance": 100 * (ac - at),
        "draft_cost": -100 * (sc - s_t) / lt,
        "verify_cost": -100 * (vc - vt) / lt,
        "teacher_cost": -100 * (sc + vc) * (1 / lc - 1 / lt),
    }
    terms["total"] = sum(terms.values())
    return terms


# ---------------------------------------------------------------- A2
def a2_errors(n_splits: int = N_SPLITS) -> dict:
    """A2.1: decomposition of the five R3 errors and the re-split distribution of the errors."""
    d = r3()
    pred = d["predictions"]["teachers"]
    rep = d["report"]["teachers"]
    rows = []
    for label in TEACHERS5:
        cal, test = d["cal"]["settings"][label], d["test"]["settings"][label]
        terms = saving_terms(cal, test, pred[label]["t_hat"])
        err = pred[label]["saving_percent"] - rep[label]["observation"]["saving_percent"]
        # exploratory: the prediction with the label-free TEST draft cost (stands in for UNLABELED drafts)
        cal_u = dict(cal, cost=dict(cal["cost"], small=np.full(cal["n"], test["cost"]["small"].mean())))
        err_u = (
            predict(cal_u, PRIMARY_EPSILON, cal["n"])["saving_percent"] - rep[label]["observation"]["saving_percent"]
        )
        rows.append(
            {
                "teacher": label,
                "model": cal["model"],
                "predicted": pred[label]["saving_percent"],
                "observed": rep[label]["observation"]["saving_percent"],
                "error": err,
                **{f"term_{k}": v for k, v in terms.items()},
                "accept_cal": float(accept(cal["score"], pred[label]["t_hat"]).mean()),
                "accept_test": float(accept(test["score"], pred[label]["t_hat"]).mean()),
                "error_with_test_draft_cost": err_u,
            }
        )
    # re-splits of the pooled 2,200 questions, per-question draft cost from its own batch
    pooled = {}
    for label in TEACHERS5:
        c, t = d["cal"]["settings"][label], d["test"]["settings"][label]
        pooled[label] = {
            "score": np.r_[c["score"], t["score"]],
            "D": np.r_[c["D"], t["D"]],
            "cost": {
                "large": np.r_[c["cost"]["large"], t["cost"]["large"]],
                "verify": np.r_[c["cost"]["verify"], t["cost"]["verify"]],
                "small": np.r_[d["cal"]["small_per_q"], d["test"]["small_per_q"]],
            },
        }
    n = len(pooled["L1"]["D"])
    errs = np.zeros((n_splits, 5))
    for j in range(n_splits):
        perm = np.random.default_rng(SEED0 + j).permutation(n)
        ci, ti = perm[:200], perm[200:]
        for i, label in enumerate(TEACHERS5):
            p = pooled[label]
            sub = lambda idx: {
                "n": len(idx),
                "score": p["score"][idx],
                "D": p["D"][idx],
                "cost": {k: v[idx] for k, v in p["cost"].items()},
            }  # noqa: E731
            pr = predict(sub(ci), PRIMARY_EPSILON, 200)
            errs[j, i] = pr["saving_percent"] - observe(sub(ti), pr["t_hat"])["saving_percent"]
    same = (np.sign(errs) == np.sign(errs[:, :1])).all(1)
    p_pos = (errs > 0).mean(0)
    obs = np.array([r["error"] for r in rows])
    return {
        "rows": rows,
        "resplit": {
            "mean_error_mean": float(errs.mean(1).mean()),
            "mean_error_pi95": percentile_ci(errs.mean(1)),
            "P_observed_mean_or_larger": float((errs.mean(1) >= obs.mean()).mean()),
            "P_all_same_sign": float(same.mean()),
            "P_all_positive": float((errs > 0).all(1).mean()),
            "independent_all_same_sign": float(np.prod(p_pos) + np.prod(1 - p_pos)),
            "per_teacher_P_positive": dict(zip(TEACHERS5, p_pos)),
            "error_corr_mean_offdiag": float(np.corrcoef(errs.T)[~np.eye(5, dtype=bool)].mean()),
            "mae_mean": float(np.abs(errs).mean()),
            "P_mae_ge_2": float((np.abs(errs).mean(1) >= 2).mean()),
        },
        "observed_mean_error": float(obs.mean()),
        "observed_mae": float(np.abs(obs).mean()),
    }


def a2_cal_vs_test() -> list[dict]:
    d = r3()
    out = []
    for split in ("cal", "test"):
        rows = d[split]["rows"]
        st = d[split]["settings"]
        out.append(
            {
                "split": split,
                "n": len(rows),
                "question_chars": float(np.mean([len(r["question"]) for r in rows])),
                "draft_chars": float(np.mean([len(r["text"]) for r in rows])),
                "draft_words": float(np.mean([len(r["text"].split()) for r in rows])),
                "draft_truncated": float(np.mean([r["trunc"] for r in rows])),
                "small_accuracy": float(st["L1"]["Zs"].mean()),
                "draft_usd_per_q": float(d[split]["small_per_q"].mean()),
                **{f"raw_D_{t}": float(st[t]["D"].mean()) for t in TEACHERS5},
                **{f"teacher_usd_{t}": float(st[t]["cost"]["large"].mean()) for t in TEACHERS5},
            }
        )
    return out


def n_cal_to_certify(p: float, eps: float = PRIMARY_EPSILON, n_max: int = 200000) -> int | None:
    """Smallest n with CP upper bound (delta 0.10) of round(p n) events <= eps; None if p >= eps."""
    if p >= eps:
        return None
    lo, hi = 1, n_max
    ok = lambda n: beta.ppf(0.9, round(p * n) + 1, max(n - round(p * n), 1)) <= eps  # noqa: E731
    if not ok(hi):
        return None
    while lo < hi:  # ok() is monotone up to rounding; the bisection gives a close upper value
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if not ok(mid) else (lo, mid)
    return lo


def a2_acc_all() -> list[dict]:
    d = r3()
    rep = d["report"]["teachers"]
    out = []
    for label in TEACHERS5:
        cal, test = d["cal"]["settings"][label], d["test"]["settings"][label]
        k_cal, n_cal = int(cal["D"].sum()), cal["n"]
        upper = float(clopper_pearson_upper(k_cal, n_cal))
        certified = upper <= PRIMARY_EPSILON
        r_s = test["cost"]["small"].mean() / test["cost"]["large"].mean()
        p_pool = float((cal["D"].sum() + test["D"].sum()) / (cal["n"] + test["n"]))
        vte = rep[label]["observation"]["saving_percent"]
        out.append(
            {
                "teacher": label,
                "raw_D_cal": k_cal / n_cal,
                "raw_D_cal_cp90_upper": upper,
                "raw_D_test": float(test["D"].mean()),
                "raw_D_test_cp95": clopper_pearson_interval(int(test["D"].sum()), test["n"]),
                "ACC_ALL_certified_on_CAL200": certified,
                "ACC_ALL_test_risk_if_accept_all": float(test["D"].mean()),
                "ACC_ALL_saving_if_accept_all": 100 * (1 - r_s),
                "ACC_ALL_saving_certifiable": 100 * (1 - r_s) if certified else 0.0,
                "n_cal_needed_pooled_rate": n_cal_to_certify(p_pool),
                "pooled_raw_D": p_pool,
                "VtE_saving_test": vte,
                "VtE_test_risk": rep[label]["accepted_disagreements"] / test["n"],
                "value_added_by_verification": vte - (100 * (1 - r_s) if certified else 0.0),
                "value_added_vs_uncertified_accept_all": vte - 100 * (1 - r_s),
            }
        )
    return out


def a2_shift() -> list[dict]:
    """A2.4: measured breaks of the GSM8K CAL certificate (P2) with label-free shift statistics."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = study2()
    out = []
    for t in TEACHERS5:
        s_cal, cal, _, sc, _ = data[f"{t}|gsm8k"]
        thr = ltt_threshold(sc["P2"], cal["D"], PRIMARY_EPSILON)
        for ds in ("gsm8k", "math", "triviaqa"):
            _, _, test, _, st = data[f"{t}|{ds}"]

            def feats(table, scores):
                lo = np.asarray(scores["P2"], float)
                lo = np.where(np.isfinite(lo), lo, -30.0)
                return np.c_[table["S"], table["self"], lo]

            x = np.r_[feats(cal, sc), feats(test, st)]
            y = np.r_[np.zeros(cal["n"]), np.ones(test["n"])]
            p = cross_val_predict(
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                x,
                y,
                cv=StratifiedKFold(5, shuffle=True, random_state=0),
                method="predict_proba",
            )[:, 1]
            lo_c = np.where(np.isfinite(sc["P2"]), sc["P2"], -30.0)
            lo_t = np.where(np.isfinite(st["P2"]), st["P2"], -30.0)
            ks2, ks6 = ks_2samp(lo_c, lo_t), ks_2samp(sc["P6"], st["P6"])
            r, k, a = risk(st["P2"], test["D"], thr)
            out.append(
                {
                    "teacher": t,
                    "model": s_cal["model"],
                    "target": f"{ds}/test",
                    "shift_kind": "in_distribution (train->test split)" if ds == "gsm8k" else "cross_dataset",
                    "n_target": test["n"],
                    "risk_source_cal": risk(sc["P2"], cal["D"], thr)[0],
                    "risk_target": r,
                    "accept_target": a,
                    "raw_D_source": float(cal["D"].mean()),
                    "raw_D_target": float(test["D"].mean()),
                    "small_acc_source": float(cal["Zs"].mean()),
                    "small_acc_target": float(test["Zs"].mean()),
                    "KS_V5": float(ks2.statistic),
                    "KS_V5_p": float(ks2.pvalue),
                    "KS_P6": float(ks6.statistic),
                    "KS_P6_p": float(ks6.pvalue),
                    "domain_AUC": float(auroc(y, p)),
                }
            )
    return out


def main(a1_only: bool = False) -> None:
    """All of A1 and A2; ``--a1-only`` re-runs A1 and keeps the saved A2 results of ``a1_a2.json``."""
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"A1": a1()}
    write_csv(OUT / "a1_settings.csv", res["A1"]["settings"])
    keys = [f"{t}|math" for t in TEACHERS5]
    for tag in ("", "_cal500"):
        phi = res["A1"][f"phi_P6{tag}"]
        write_csv(OUT / f"a1_phi_P6{tag}.csv", [{"setting": k} | dict(zip(keys, row)) for k, row in zip(keys, phi)])
    if a1_only:
        old = json.loads((OUT / "a1_a2.json").read_text())
        (OUT / "a1_a2.json").write_text(json.dumps(jsonable(old | res), indent=1) + "\n")
        return
    res["A2_errors"] = a2_errors()
    write_csv(OUT / "a2_r3_error_terms.csv", res["A2_errors"]["rows"])
    res["A2_cal_vs_test"] = a2_cal_vs_test()
    write_csv(OUT / "a2_r3_cal_vs_test.csv", res["A2_cal_vs_test"])
    res["A2_acc_all"] = a2_acc_all()
    write_csv(OUT / "a2_r3_acc_all.csv", res["A2_acc_all"])
    res["A2_shift"] = a2_shift()
    write_csv(OUT / "a2_shift.csv", res["A2_shift"])
    (OUT / "a1_a2.json").write_text(json.dumps(jsonable(res), indent=1) + "\n")


if __name__ == "__main__":
    import sys

    main(a1_only="--a1-only" in sys.argv)
