"""R2, the paired live API latency check on the first 50 saved GSM8K CAL rows."""

import json
import math
import time
from itertools import islice
from pathlib import Path

import numpy as np

from ..core.stats import bootstrap_indices, mean_diff_ci
from ..providers.api_client import CALLS, Client, api_key, call_key, model_dirname, request_body, top_logprobs
from ..tasks.loaders import API_COST_CAL, GSM8K_TRAIN_ROWS, SPLIT_SEED

MODEL = "meta-llama/llama-3.3-70b-instruct"
PROVIDER = "AkashML"
BASE = "https://openrouter.ai/api/v1"
N_ROWS = 50
MAX_USD = 0.10


def _check_record(record, job):
    if any(record[key] != job[key] for key in ("key", "qid", "id", "call")):
        raise ValueError(f"API record does not match {job['key']}")
    if (
        record["request"] != job["body"]
        or record["provider"] != PROVIDER
        or record["provider_model"] != MODEL
        or record["model"] != MODEL
    ):
        raise ValueError(f"API request or endpoint mismatch for {job['key']}")
    for key in ("latency_s", "usd_list", "usd_reported"):
        value = record.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key} for {job['key']}")


def prepare(study2):
    """Validate the intended requests and join all historical timings by stable ID."""
    study2 = Path(study2)
    config = json.loads((study2 / "config_C.json").read_text())
    price = config["prices"][MODEL]
    if (
        config["api_base"] != BASE
        or config["prices_verified_on"] != "2026-11-12"
        or (price["provider"], price["provider_tag"], price["in"], price["out"])
        != (PROVIDER, "akashml/fp8", 0.20, 0.52)
    ):
        raise ValueError("saved R2 endpoint or dated tariff does not match the runbook")
    pin = Client(BASE, "", config, MAX_USD).pin_provider
    with (study2 / "small/gsm8k_cal.jsonl").open() as source:
        rows = list(map(json.loads, islice(source, N_ROWS)))
    first = API_COST_CAL[0]
    intended = np.random.default_rng(SPLIT_SEED).permutation(GSM8K_TRAIN_ROWS)[first : first + N_ROWS]
    if [(r["qid"], r["id"]) for r in rows] != [(i, f"train:{row}") for i, row in enumerate(intended)]:
        raise ValueError("saved small rows do not match the first 50 registered GSM8K CAL rows")
    history = {}
    needed = {r["id"] for r in rows}
    for call in CALLS:
        with (study2 / _call_path(call)).open() as source:
            for record in map(json.loads, source):
                if record["id"] not in needed:
                    continue
                pair = (record["id"], call)
                if pair in history:
                    raise ValueError(f"duplicate saved API record for {pair}")
                history[pair] = record
    jobs = []
    for row in rows:
        for call in CALLS:
            job = {
                "id": row["id"],
                "qid": row["qid"],
                "call": call,
                "key": call_key(MODEL, "gsm8k", "cal", call, row["qid"]),
                "body": pin(request_body(MODEL, call, "gsm8k", row)),
            }
            record = history.get((row["id"], call))
            if record is None:
                raise ValueError(f"missing saved record for {job['key']}")
            _check_record(record, job)
            jobs.append(job)
    return config, rows, jobs, history


def _call_path(call):
    return Path("api") / model_dirname(MODEL) / f"gsm8k_cal_{call}.jsonl"


def _timing_comparison(pairs):
    resamples = bootstrap_indices(len(pairs))
    summary = {}
    for call in [*CALLS, "G+V+S"]:
        live = np.array([row["live_s"][call] for row in pairs])
        saved = np.array([row["saved_s"][call] for row in pairs])
        diff, low, high = mean_diff_ci(live, saved, resamples)
        summary[call] = {
            "live_mean_s": float(live.mean()),
            "saved_mean_s": float(saved.mean()),
            "paired_difference_s": diff,
            "paired_difference_ci95_s": [low, high],
        }
    return summary


def run(study2, out=None):
    """With no output folder, validate and report the plan without using an API key."""
    config, rows, jobs, history = prepare(study2)
    plan = {
        "rows": len(rows),
        "call_cap": len(jobs),
        "max_usd": MAX_USD,
        "model": MODEL,
        "provider_tag": config["prices"][MODEL]["provider_tag"],
        "saved_list_usd": sum(record["usd_list"] for record in history.values()),
        "saved_call_mean_s": {
            call: sum(history[r["id"], call]["latency_s"] for r in rows) / len(rows) for call in CALLS
        },
    }
    if out is None:
        return plan | {"mode": "dry run", "requests_sent": 0}

    key = api_key()
    out = Path(out).resolve()
    if out.is_relative_to(Path(study2).resolve()):
        raise ValueError("use a new output folder outside the saved Study 2 run")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / _call_path("G")).parent.mkdir(parents=True)
    (out / "plan.json").write_text(json.dumps(plan | {"ids": [r["id"] for r in rows]}, indent=2) + "\n")

    client = Client(BASE, key, config, MAX_USD, concurrency=1)
    client.max_tries = 1
    pairs = []
    with (out / "paired.jsonl").open("x") as paired_file:
        for i, row in enumerate(rows):
            saved, live = {}, {}
            start = time.perf_counter()
            for job in jobs[i * len(CALLS) : (i + 1) * len(CALLS)]:
                call = job["call"]
                path = out / _call_path(call)
                offset = path.stat().st_size if path.exists() else 0
                n_ok = client.n_ok
                client.run([job | {"path": str(path)}])
                if client.n_ok != n_ok + 1:
                    reason = client.abort or (client.failed[-1][1] if client.failed else "spend cap")
                    raise RuntimeError(f"R2 stopped at {job['key']}: {reason}")
                with path.open("rb") as source:
                    source.seek(offset)
                    record = json.loads(source.readline())
                _check_record(record, job)
                if call == "V" and not top_logprobs(record):
                    raise ValueError(f"R2 stopped: verifier log probabilities missing for {job['key']}")
                if client.spent > MAX_USD:
                    raise RuntimeError(f"R2 stopped: reported or list spend exceeded ${MAX_USD:.2f}")
                live[call] = record["latency_s"]
                saved[call] = history[row["id"], call]["latency_s"]
            row_wall = time.perf_counter() - start
            for times in (live, saved):
                times["G+V+S"] = sum(times.values())
            pair = {
                "id": row["id"],
                "qid": row["qid"],
                "saved_s": saved,
                "live_s": live,
                "live_serial_row_wall_s": row_wall,
            }
            pairs.append(pair)
            paired_file.write(json.dumps(pair) + "\n")
            paired_file.flush()
    result = plan | {
        "mode": "live",
        "requests_sent": client.n_ok,
        "spend_usd": client.spent,
        "latency": _timing_comparison(pairs),
        "live_serial_row_wall_mean_s": sum(r["live_serial_row_wall_s"] for r in pairs) / len(pairs),
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
