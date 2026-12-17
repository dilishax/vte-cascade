"""Read the saved outputs of one Study 2 setting (large model x dataset x set) into arrays."""

from __future__ import annotations

import json

import numpy as np

from ..providers.api_client import (
    CALLS,
    cached_records,
    call_key,
    model_dirname,
    now,
    price_per_token,
    response_text,
    top_logprobs,
)
from ..tasks.answers import answers_equal, disagreement_label, is_correct, parse_answer, yes_no_log_odds
from .methods import cost_components

TEST_READING_STAGES = ("C3-TEST", "C4-L5-TEST", "C5", "SMOKE-TEST")


def read_small_outputs(
    run_dir: str, dataset: str, split: str, stage: str, test_log_path: str | None = None
) -> tuple[list[dict], dict]:
    """Saved small-model rows (jsonl) and arrays (npz) of one dataset and set.

    TEST outputs may be read only by TEST stages and the analysis (assert); each TEST read is
    appended to ``test_log_path`` (default ``<run_dir>/test_loads.log``).
    """
    if split == "test":
        assert stage in TEST_READING_STAGES, f"TEST small outputs may be read only by TEST stages (asked by {stage})"
        with open(test_log_path or f"{run_dir}/test_loads.log", "a") as f:
            f.write(f"{now()} stage={stage} read TEST small outputs {dataset}\n")
    rows = [json.loads(line) for line in open(f"{run_dir}/small/{dataset}_{split}.jsonl")]
    arrays = dict(np.load(f"{run_dir}/small/{dataset}_{split}.npz"))
    return rows, arrays


def load_setting(
    run_dir: str,
    model: str,
    dataset: str,
    split: str,
    stage: str,
    n_max: int | None = None,
    test_log_path: str | None = None,
) -> dict:
    """Per-question arrays of one setting: labels, scores, token counts, latencies and costs.

    Parameters
    ----------
    run_dir : str
        Study 2 run folder (``small/``, ``api/``, ``config_C.json``).
    model : str
        Large model id.
    dataset, split : str
    stage : str
        Calling stage (TEST guard).
    n_max : int, optional
        Use only the first n_max questions (smoke runs).

    Returns
    -------
    dict
        ``n``; ``D``, ``Zs``, ``Zl``; ``lo`` (V5 log-odds) and ``lo_case``; small-model arrays ``S``,
        ``H``, ``sc``, ``self``; ``short`` (P7 score); token counts ``G_in``... ``S_out``; ``lat``
        (seconds per call type); list prices ``p_in``, ``p_out`` (USD per token); ``lc`` (local USD
        per question per component); ``C`` (cost components, USD per question) and descriptives.

    Raises
    ------
    RuntimeError
        If any G, V or S call of the setting is missing in the cache.
    """
    config = json.load(open(f"{run_dir}/config_C.json"))
    rows, arrays = read_small_outputs(run_dir, dataset, split, stage, test_log_path)
    if n_max:
        rows = rows[:n_max]
        arrays = {k: v[:n_max] for k, v in arrays.items()}
    n = len(rows)
    cache = {c: cached_records(f"{run_dir}/api/{model_dirname(model)}/{dataset}_{split}_{c}.jsonl") for c in CALLS}

    def record(call: str, row: dict):
        return cache[call].get(call_key(model, dataset, split, call, row["qid"]))

    missing = [f"{c}:{r['qid']}" for c in CALLS for r in rows if record(c, r) is None]
    if missing:
        raise RuntimeError(
            f"{model} {dataset}/{split}: {len(missing)} API calls missing (e.g. {missing[:3]}); run the API stage again"
        )
    p_in, p_out = price_per_token(config, model)
    rent_per_second = float(config["RENT_USD_PER_HOUR"]) / 3600.0
    timing = json.load(open(f"{run_dir}/small/timing.json"))[dataset][split]
    local_cost = {k: v["seconds"] / v["n"] * rent_per_second for k, v in timing.items()}
    small_answers = [r["answer"] for r in rows]
    gen = [record("G", r) for r in rows]
    ver = [record("V", r) for r in rows]
    short = [record("S", r) for r in rows]
    large_answers = [parse_answer(dataset, response_text(g)) for g in gen]
    short_answers = [parse_answer(dataset, response_text(s)) for s in short]
    log_odds = [yes_no_log_odds(top_logprobs(v)) for v in ver]

    def tokens(records: list[dict], key: str) -> np.ndarray:
        return np.array([(r.get("usage") or {}).get(key, 0) for r in records], float)

    table = {
        "n": n,
        "model": model,
        "ds": dataset,
        "set": split,
        "p_in": p_in,
        "p_out": p_out,
        "D": np.array([disagreement_label(dataset, x, y) for x, y in zip(small_answers, large_answers)], float),
        "Zs": np.array([r["Zs"] for r in rows], float),
        "Zl": np.array([is_correct(dataset, x, r["gold"]) for x, r in zip(large_answers, rows)], float),
        "lo": np.array([x[0] for x in log_odds], float),
        "lo_case": [x[1] for x in log_odds],
        "S": arrays["S"],
        "H": arrays["H"],
        "sc": arrays["sc_share"],
        "self": arrays["self_lo"],
        "short": np.array([answers_equal(dataset, y, x) for x, y in zip(small_answers, short_answers)], float),
        "G_in": tokens(gen, "prompt_tokens"),
        "G_out": tokens(gen, "completion_tokens"),
        "V_in": tokens(ver, "prompt_tokens"),
        "V_out": tokens(ver, "completion_tokens"),
        "S_in": tokens(short, "prompt_tokens"),
        "S_out": tokens(short, "completion_tokens"),
        "G_trunc": np.array([(g["response"]["choices"][0].get("finish_reason") == "length") for g in gen], float),
        "a_l_none": np.array([x is None for x in large_answers], float),
        "a_s_none": np.array([x is None for x in small_answers], float),
        "lat": {c: np.array([x["latency_s"] for x in recs]) for c, recs in (("G", gen), ("V", ver), ("S", short))},
        "provider_model": sorted({str(g.get("provider_model")) for g in gen}),
        "provider": sorted({str(x.get("provider")) for x in gen + ver + short}),
        "local_s_per_q": {k: v["seconds"] / v["n"] for k, v in timing.items()},
        "first_ts": min([x["ts_unix"] for recs in (gen, ver, short) for x in recs], default=None),
        "trunc_s": arrays["trunc"].astype(float),
        "len_s": arrays["len"].astype(float),
    }
    table["lc"] = local_cost
    table["C"] = cost_components(table, local_cost)
    return table
