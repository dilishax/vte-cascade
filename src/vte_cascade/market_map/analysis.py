"""The market map: a descriptive map of where VtE pays in the API market (Study 3 SPEC Section 5).

Descriptive analysis, not pre-registered as a hypothesis. Inputs: one dated snapshot of OpenRouter's public model
list (``GET /api/v1/models``, no key), the CAL task profiles of the Study 2 settings (``predictions_C*.json``) and of
the code task (``predictions_code.json``), and the observed Study 2 TEST cost ratios (profile transfer check).
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import urllib.request

import numpy as np

from ..code_transfer.report import table
from ..core.formatting import f3

MODELS_URL = "https://openrouter.ai/api/v1/models"
NOTE = "descriptive analysis, not pre-registered as a hypothesis"
LOGPROB_PARAMS = {"logprobs", "top_logprobs"}


def _get(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "vte-cascade"}), timeout=60) as r:
        return json.loads(r.read().decode())


def take_snapshot(out_dir: str, fetch=_get) -> str:
    """One request to the public model list; models without ``supported_parameters`` get their endpoint list
    (``/api/v1/models/<id>/endpoints``). Raw JSON saved as ``prices_snapshot_<date>.json``; returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    date = datetime.date.today().isoformat()
    raw = fetch(MODELS_URL)
    endpoints = {}
    for m in raw.get("data", []):
        if m.get("supported_parameters") is None:
            endpoints[m["id"]] = fetch(f"{MODELS_URL}/{m['id']}/endpoints")
    path = f"{out_dir}/prices_snapshot_{date}.json"
    json.dump({"date": date, "url": MODELS_URL, "models": raw, "endpoints": endpoints}, open(path, "w"), indent=1)
    return path


def _price(x) -> float | None:
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    return value


def kept_models(snapshot: dict) -> tuple[list[dict], dict]:
    """Text-to-text models with input and output prices > 0 (SPEC 5.1). Returns (models, drop counts)."""
    kept, dropped = [], {"not text-to-text": 0, "price missing or <= 0": 0}
    for m in snapshot["models"].get("data", []):
        arch = m.get("architecture") or {}
        text = arch.get("modality") == "text->text" or (
            arch.get("input_modalities") == ["text"] and arch.get("output_modalities") == ["text"]
        )
        if not text:
            dropped["not text-to-text"] += 1
            continue
        pricing = m.get("pricing") or {}
        p_in, p_out = _price(pricing.get("prompt")), _price(pricing.get("completion"))
        if not p_in or not p_out or p_in <= 0 or p_out <= 0:
            dropped["price missing or <= 0"] += 1
            continue
        params = m.get("supported_parameters")
        how = "model supported_parameters"
        if params is None:
            eps = (snapshot.get("endpoints", {}).get(m["id"]) or {}).get("data", {}).get("endpoints", [])
            params = sorted({p for e in eps for p in (e.get("supported_parameters") or [])})
            how = "endpoint list"
        cache = _price(pricing.get("input_cache_read"))
        kept.append(
            {
                "id": m["id"],
                "p_in": p_in,
                "p_out": p_out,
                "r": p_out / p_in,
                "cache_read": cache if cache and cache > 0 else None,
                "logprobs": LOGPROB_PARAMS <= set(params),
                "logprobs_source": how,
            }
        )
    return kept, dropped


def predicted_ratio(profile: dict, p_in: float, p_out: float, cache_read: float | None = None) -> float:
    """SPEC 3.7 kappa-aware P2 / P1 cost ratio of a task profile at given prices (USD per token).

    ``cache_read``: the task-prompt tokens of the escalation call G are charged at the cache-read price (5.5).
    """
    gen = profile["P"] * p_in + profile["L_l"] * p_out
    gen_rejected = profile["P"] * (cache_read if cache_read is not None else p_in) + profile["L_l"] * p_out
    verify = profile["V_in"] * p_in + profile.get("V_out", 1.0) * p_out
    return (profile["c_s"] + verify + (1 - profile["a"]) * profile["kappa"] * gen_rejected) / gen


def profile_of(setting: dict) -> dict:
    """(P, L_l, V_in, c_s, a, kappa) of one prediction-file setting (CAL values, P2)."""
    p2 = setting["methods"]["P2"]
    return {k: setting[k] for k in ("P", "L_l", "V_in", "c_s")} | {"a": p2["a"], "kappa": p2["kappa"]}


def task_profiles(study2_predictions: list[str], code_predictions: str | None) -> dict[str, dict[str, dict]]:
    """{task: {role: profile}} for GSM8K, MATH, TriviaQA (Study 2) and code (Study 3)."""
    tasks: dict[str, dict[str, dict]] = {}
    for path in study2_predictions:
        for key, s in json.load(open(path))["settings"].items():
            role, ds = key.split("|")
            tasks.setdefault(ds, {})[role] = profile_of(s) | {"model": s["model"]}
    if code_predictions and os.path.exists(code_predictions):
        for role, s in json.load(open(code_predictions))["settings"].items():
            tasks.setdefault("code", {})[role] = profile_of(s) | {"model": s["model"]}
    return tasks


def build_map(snapshot_path: str, profiles: dict, study2_results: str, study2_config: str, out_dir: str) -> dict:
    """Map of the listed models: predicted cost ratio per task profile and the share where the cascade pays.

    Writes results_map.json, results_map.md, map.csv and figures/map_ratio_vs_r.csv into ``out_dir``.
    """
    snapshot = json.load(open(snapshot_path))
    models, dropped = kept_models(snapshot)
    os.makedirs(f"{out_dir}/figures", exist_ok=True)
    res = {
        "note": NOTE,
        "snapshot_date": snapshot["date"],
        "snapshot": os.path.basename(snapshot_path),
        "n_listed": len(snapshot["models"].get("data", [])),
        "n_kept": len(models),
        "dropped": dropped,
        "logprob_share": float(np.mean([m["logprobs"] for m in models])) if models else None,
        "logprob_sources": sorted({m["logprobs_source"] for m in models}),
        "tasks": {},
    }
    rows = []
    for task, by_role in profiles.items():
        primary = by_role.get("L1")
        shares, shares_lp = {}, {}
        for role, prof in by_role.items():
            pays = [predicted_ratio(prof, m["p_in"], m["p_out"]) < 1 for m in models]
            shares[role] = float(np.mean(pays)) if models else None
            lp = [p for p, m in zip(pays, models) if m["logprobs"]]
            shares_lp[role] = float(np.mean(lp)) if lp else None
        cache_models = [m for m in models if m["cache_read"]]
        res["tasks"][task] = {
            "profile_L1": primary,
            "profile_range": {
                k: [min(p[k] for p in by_role.values()), max(p[k] for p in by_role.values())]
                for k in ("P", "L_l", "V_in", "c_s", "a", "kappa")
            },
            "share_pays_L1": shares.get("L1"),
            "share_pays_range": (
                [min(v for v in shares.values() if v is not None), max(v for v in shares.values() if v is not None)]
                if models
                else None
            ),
            "share_pays_logprob_L1": shares_lp.get("L1"),
            "share_pays_logprob_range": (
                [
                    min(v for v in shares_lp.values() if v is not None),
                    max(v for v in shares_lp.values() if v is not None),
                ]
                if any(v is not None for v in shares_lp.values())
                else None
            ),
            "caching": {
                "n_models_with_cache_price": len(cache_models),
                "share_pays_without": (
                    float(np.mean([predicted_ratio(primary, m["p_in"], m["p_out"]) < 1 for m in cache_models]))
                    if cache_models and primary
                    else None
                ),
                "share_pays_with": (
                    float(
                        np.mean(
                            [predicted_ratio(primary, m["p_in"], m["p_out"], m["cache_read"]) < 1 for m in cache_models]
                        )
                    )
                    if cache_models and primary
                    else None
                ),
            },
        }
        if primary:
            for m in models:
                ratio = predicted_ratio(primary, m["p_in"], m["p_out"])
                rows.append(
                    {
                        "task": task,
                        "model": m["id"],
                        "r": m["r"],
                        "p_in": m["p_in"],
                        "p_out": m["p_out"],
                        "pred_ratio_P2_P1": ratio,
                        "pays": ratio < 1,
                        "logprobs": m["logprobs"],
                        "cache_read": m["cache_read"],
                        "measured": m["id"] in {p["model"] for p in by_role.values()},
                    }
                )
    with open(f"{out_dir}/map.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, ["task", "model", "r", "p_in", "p_out", "pred_ratio_P2_P1", "pays", "logprobs", "cache_read", "measured"]
        )
        w.writeheader()
        w.writerows(rows)
    with open(f"{out_dir}/figures/map_ratio_vs_r.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "model", "r", "pred_ratio_P2_P1", "measured"])
        for r in rows:
            w.writerow([r["task"], r["model"], r["r"], r["pred_ratio_P2_P1"], r["measured"]])
    res["transfer_check"] = transfer_check(profiles, study2_results, study2_config)
    json.dump(res, open(f"{out_dir}/results_map.json", "w"), indent=1)
    open(f"{out_dir}/results_map.md", "w").write(render(res))
    return res


def transfer_check(profiles: dict, study2_results: str, study2_config: str) -> list[dict]:
    """SPEC 5.4: L1 profile with each measured Study 2 model's own prices vs its observed Study 2 TEST ratio."""
    results = json.load(open(study2_results))["settings"]
    prices = json.load(open(study2_config))["prices"]
    out = []
    for key, s in results.items():
        role, ds = key.split("|")
        primary = profiles.get(ds, {}).get("L1")
        if not primary:
            continue
        p = prices[s["model"]]
        predicted = predicted_ratio(primary, p["in"] / 1e6, p["out"] / 1e6)
        observed = s["C-$"]["P2"]["ratio_vs_P1"][0]
        out.append(
            {
                "setting": key,
                "model": s["model"],
                "predicted": predicted,
                "observed": observed,
                "abs_err": abs(predicted - observed),
            }
        )
    return out


def render(res: dict) -> str:
    """Markdown of the market map (results_map.md)."""
    L = [
        f"# Results: market regime map (SPEC v8.2 Part MAP) — {NOTE}",
        "",
        f"Snapshot {res['snapshot']} ({res['snapshot_date']}); {res['n_listed']} models listed, {res['n_kept']} kept "
        f"(text-to-text, input and output price > 0); dropped {res['dropped']}. Logprob support (logprobs and "
        f"top_logprobs listed; source: {', '.join(res['logprob_sources'])}):"
        f" {f3(res['logprob_share'])} of kept models.",
        "",
        f"## Task profiles and share of models where VtE pays ({NOTE})",
        "",
    ]
    rows = []
    for task, t in res["tasks"].items():
        p = t["profile_L1"] or {}
        rng = t["share_pays_range"] or [None, None]
        rlp = t["share_pays_logprob_range"] or [None, None]
        rows.append(
            [
                task,
                f3(p.get("P")),
                f3(p.get("L_l")),
                f3(p.get("V_in")),
                f"{p.get('c_s', 0):.2e}",
                f3(p.get("a")),
                f3(p.get("kappa")),
                f"{f3(t['share_pays_L1'])} [{f3(rng[0])}, {f3(rng[1])}]",
                f"{f3(t['share_pays_logprob_L1'])} [{f3(rlp[0])}, {f3(rlp[1])}]",
            ]
        )
    L += table(
        ["task", "P", "L_l", "V_in", "c_s (USD)", "a", "kappa", "share pays (L1) [min, max]", "same, logprob models"],
        rows,
    )
    L += ["", f"## Profile transfer check (5.4, {NOTE})", ""]
    L += table(
        ["setting", "model", "predicted (L1 profile, own prices)", "observed v8.1 TEST", "abs error"],
        [
            [x["setting"], x["model"], f3(x["predicted"]), f3(x["observed"]), f3(x["abs_err"])]
            for x in res["transfer_check"]
        ],
    )
    L += ["", f"## Caching sensitivity (5.5, report only, {NOTE})", ""]
    L += table(
        ["task", "models with cache-read price", "share pays without caching", "with caching"],
        [
            [
                task,
                t["caching"]["n_models_with_cache_price"],
                f3(t["caching"]["share_pays_without"]),
                f3(t["caching"]["share_pays_with"]),
            ]
            for task, t in res["tasks"].items()
        ],
    )
    L += [
        "",
        "Figure data: `figures/map_ratio_vs_r.csv` (predicted ratio vs r per task, measured models marked); "
        "full table `map.csv`.",
        "",
    ]
    return "\n".join(L)
