"""Read the saved outputs of one code-task setting (large model x set) into arrays, and execute large programs.

Run folder layout (``out``): ``small/<set>.jsonl|.npz``, ``small/timing.json`` (K1), ``config_code.json`` (frozen API
config), ``api/<model>/code_<set>_<G|V|Grep>.jsonl`` (API cache), ``exec/<model>/<set>_<G|Grep>.jsonl`` (sandbox
labels of the large programs).
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np

from ..providers.api_client import (
    cached_records,
    call_key,
    model_dirname,
    now,
    price_per_token,
    response_text,
    top_logprobs,
)
from ..tasks.answers import yes_no_log_odds
from ..tasks.code.labels import disagreement, extract_program, label_programs
from ..tasks.code.relabel import local_labels
from .methods import cost_components

CONFIG_NAME = "config_code.json"
DATASET = "code"
TEST_READING_STAGES = ("K1", "K-RELABEL", "K-TEST", "K-AN", "SMOKE-TEST")


def read_small(
    out: str, split: str, stage: str, test_log_path: str | None = None, local: bool = True
) -> tuple[list[dict], dict]:
    """Saved K1 rows and arrays of one set; TEST reads only by TEST stages and the analysis (logged).

    With ``local`` and once ``code_relabel`` has run, the small-program labels (``label``, ``Zs``) are the ones of
    this machine (server values kept as ``label_server``, ``Zs_server``) and tasks whose canonical solution fails
    here are dropped (SPEC_DEVIATIONS D4).
    """
    if split == "test":
        assert stage in TEST_READING_STAGES, f"TEST small outputs may be read only by TEST stages (asked by {stage})"
        with open(test_log_path or f"{out}/test_loads.log", "a") as f:
            f.write(f"{now()} stage={stage} read TEST small outputs code\n")
    rows = [json.loads(line) for line in open(f"{out}/small/{split}.jsonl")]
    arrays = dict(np.load(f"{out}/small/{split}.npz"))
    here = local_labels(out, split) if local else None
    if here is None:
        return rows, arrays
    keep = np.array([r["task_id"] in here for r in rows], bool)
    rows = [r for r, k in zip(rows, keep) if k]
    arrays = {name: value[keep] for name, value in arrays.items()}
    for r in rows:
        r["label_server"], r["Zs_server"] = r["label"], r["Zs"]
        r["label"], r["Zs"] = here[r["task_id"]]["label"], here[r["task_id"]]["Zs"]
    arrays["Zs"] = np.array([r["Zs"] for r in rows], float)
    return rows, arrays


def exec_path(out: str, model: str, split: str, call: str) -> str:
    return f"{out}/exec/{model_dirname(model)}/{split}_{call}.jsonl"


def execute_large_programs(out: str, model: str, split: str, rows: list[dict], call: str = "G", workers=None) -> int:
    """Extract and run (sandbox) the large program of every cached ``call`` reply not yet executed. Resumable."""
    from .local_stage import load_k0

    path = exec_path(out, model, split, call)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = {json.loads(line)["task_id"] for line in open(path)} if os.path.exists(path) else set()
    cache = cached_records(f"{out}/api/{model_dirname(model)}/{DATASET}_{split}_{call}.jsonl")
    todo = []
    for r in rows:
        record = cache.get(call_key(model, DATASET, split, call, r["qid"]))
        if record is not None and r["task_id"] not in done:
            todo.append((r, extract_program(response_text(record), r["entry_point"])))
    if not todo:
        return 0
    _, tasks, gts = load_k0(out)
    labels = label_programs([p for _, p in todo], [tasks[r["task_id"]] for r, _ in todo], gts, workers)
    with open(path, "a") as f:
        for (r, program), label in zip(todo, labels):
            f.write(json.dumps({"task_id": r["task_id"], "program_none": program is None, "label": label}) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return len(todo)


def read_exec(out: str, model: str, split: str, call: str = "G") -> dict[str, dict]:
    path = exec_path(out, model, split, call)
    return {json.loads(x)["task_id"]: json.loads(x) for x in open(path)} if os.path.exists(path) else {}


def local_seconds_per_task(out: str, split: str) -> dict[str, float]:
    """Measured batched GPU seconds per task of every local component of one set (K1 timing)."""
    timing = json.load(open(f"{out}/small/timing.json"))[split]
    keys = ("greedy", "sc", "tf", "hidden", "automix8", "automix_extra")
    return {k: timing[k]["seconds"] / timing[k]["n"] for k in keys}


def load_code_setting(
    out: str,
    model: str,
    split: str,
    stage: str,
    test_log_path: str | None = None,
    rent: float | None = None,
    n_max: int | None = None,
) -> dict:
    """Per-task arrays of one setting: labels, scores, tokens, latencies and costs (see ``part_c_setting``).

    Raises
    ------
    RuntimeError
        If a G or V call or a large-program execution of the setting is missing.
    """
    config = json.load(open(f"{out}/{CONFIG_NAME}"))
    rows, arrays = read_small(out, split, stage, test_log_path)
    if n_max:  # smoke runs
        rows, arrays = rows[:n_max], {k: v[:n_max] for k, v in arrays.items()}
    n = len(rows)
    cache = {c: cached_records(f"{out}/api/{model_dirname(model)}/{DATASET}_{split}_{c}.jsonl") for c in ("G", "V")}
    executed = read_exec(out, model, split)
    missing = [
        f"{c}:{r['qid']}" for c in cache for r in rows if call_key(model, DATASET, split, c, r["qid"]) not in cache[c]
    ]
    missing += [f"exec:{r['task_id']}" for r in rows if r["task_id"] not in executed]
    if missing:
        raise RuntimeError(f"{model} code/{split}: {len(missing)} calls or executions missing (e.g. {missing[:3]})")
    gen = [cache["G"][call_key(model, DATASET, split, "G", r["qid"])] for r in rows]
    ver = [cache["V"][call_key(model, DATASET, split, "V", r["qid"])] for r in rows]
    large = [executed[r["task_id"]] for r in rows]
    log_odds = [yes_no_log_odds(top_logprobs(v)) for v in ver]
    p_in, p_out = price_per_token(config, model)
    rent = float(config["RENT_USD_PER_HOUR"]) if rent is None else rent

    def tokens(records, key):
        return np.array([(x.get("usage") or {}).get(key, 0) for x in records], float)

    table = {
        "n": n,
        "model": model,
        "set": split,
        "task_id": [r["task_id"] for r in rows],
        "source": [r["source"] for r in rows],
        "p_in": p_in,
        "p_out": p_out,
        "D": np.array([disagreement(r["label"], x["label"]) for r, x in zip(rows, large)], float),
        "Zs": np.array([r["Zs"] for r in rows], float),
        "Zl": np.array([x["label"]["Z"] for x in large], float),
        "lo": np.array([x[0] for x in log_odds], float),
        "lo_case": [x[1] for x in log_odds],
        "S": arrays["S"],
        "H": arrays["H"],
        "self": arrays["self_lo"],
        "p5": arrays["p5"],
        "p9": arrays["p9"],
        "p10": arrays["p10"],
        "p10_k32": arrays["p10_k32"],
        "G_in": tokens(gen, "prompt_tokens"),
        "G_out": tokens(gen, "completion_tokens"),
        "V_in": tokens(ver, "prompt_tokens"),
        "V_out": tokens(ver, "completion_tokens"),
        "G_trunc": np.array([g["response"]["choices"][0].get("finish_reason") == "length" for g in gen], float),
        "a_l_none": np.array([x["program_none"] for x in large], float),
        "a_s_none": np.array([r["answer_none"] for r in rows], float),
        "trunc_s": arrays["trunc"].astype(float),
        "lat": {"G": np.array([g["latency_s"] for g in gen]), "V": np.array([v["latency_s"] for v in ver])},
        "provider_model": sorted({str(g.get("provider_model")) for g in gen}),
        "first_ts": min([x["ts_unix"] for x in gen + ver], default=None),
        "cpu_vis_small": np.array([(r["visible_small"] or {}).get("cpu_s", 0.0) for r in rows], float),
        "cpu_vis_sc": np.array([r.get("cpu_vis_sc", 0.0) for r in rows], float),
        "cap_hit_small": np.array([r["label"]["cap_hit"] for r in rows], float),
        "cap_hit_large": np.array([x["label"]["cap_hit"] for x in large], float),
        "infra_small": np.array([r["label"]["n_infra"] for r in rows], float),
        "infra_large": np.array([x["label"]["n_infra"] for x in large], float),
        "n_visible": np.array([r["n_visible"] for r in rows], float),
        "local_s_per_task": local_seconds_per_task(out, split),
        "rent": rent,
    }
    table["C"] = cost_components(table, table["local_s_per_task"], rent)
    return table


def load_groundtruth(out: str) -> dict:
    return pickle.load(open(f"{out}/k0/groundtruth.pkl", "rb"))
