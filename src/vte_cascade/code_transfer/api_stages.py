"""Code-task API stages (Study 3 SPEC Sections 3.2, 3.4, 3.8-3.10, 6.2).

Order enforced by the code:
K1 outputs -> ``predictions_code_apriori.json`` (written before ANY large-model call of the code task, hashed)
-> K-DEVCAL (refused without it): G and V on DEV and CAL, determinism repeat, large programs executed, scorers,
t_hat, ``predictions_code.json`` (hashed) -> PAUSE for public registration -> K-TEST (refused unless both files
match their recorded hashes and a registration reference is recorded) -> TEST calls and executions.
Spend order L1, L5, L2.
"""

from __future__ import annotations

import json
import os
import shutil
import sys

from ..api_cost.api_stages import probe_model
from ..providers.api_client import (
    Client,
    api_key,
    append_status,
    check_config,
    dump_json,
    execute,
    frozen_config,
    load_json,
    make_jobs,
    now,
    stop,
    total_spend,
)
from ..registration.freeze import prediction_registration, record_prediction_registration
from ..registration.prediction_files import prediction_record, require_prediction_file, write_prediction_file
from ..tasks.code.relabel import relabel_local, require_local
from .regime import apriori_prediction, cal_prediction, study2_accept_quality
from .setting import CONFIG_NAME, DATASET, execute_large_programs, load_code_setting, read_small

ROLES = ("L1", "L5", "L2")  # spend order (SPEC 3.10)
REPEAT_N = 50  # check C9: G repeated on DEV[0:50]
SMOKE_TASKS = 6
SMOKE_MAX_CALLS = 60
APRIORI, CAL = "predictions_code_apriori", "predictions_code"
PAUSE_EXIT_CODE = 3
PAUSE_MESSAGE = (
    "DEV/CAL is done and the run stops here on purpose (SPEC 6.2).\n"
    "Register predictions_code_apriori.json and predictions_code.json publicly now (the files, or at least their "
    "SHA-256 values written in STATUS.txt), for example as OpenTimestamps proofs.\n"
    "After the registration, continue with its reference:\n"
    "  vte study3 api-test --out {out} --registration <registration-reference-or-link>"
)


def _models(run_dir: str) -> dict:
    resolved = load_json(f"{run_dir}/models_resolved.json")
    if resolved is None:
        stop("API STOPPED: models_resolved.json missing in the output folder: run the API smoke stage first.")
    return {role: resolved["models"][role] for role in ROLES}


def _any_api_call(run_dir: str) -> bool:
    folder = f"{run_dir}/api"
    return os.path.isdir(folder) and any(
        name.endswith(".jsonl") and os.path.getsize(os.path.join(root, name)) > 0
        for root, _, names in os.walk(folder)
        for name in names
    )


# ---------------------------------------------------------------- smoke (SPEC 3.10)
def smoke(
    run_dir: str, smoke_dir: str | None, config_path: str, study2_results: str, models_only: bool = False
) -> None:
    """Probe L1, L2, L5 (availability, >= 5 top logprobs, usage and usage.cost, no reasoning) and write
    ``models_resolved.json``; then, if the K1 smoke outputs exist, a tiny pipeline (L1, 6 tasks per set) through
    a-priori file, DEV/CAL, CAL file, registration guard and TEST. At most 60 calls."""
    os.makedirs(run_dir, exist_ok=True)
    if prediction_record(f"{run_dir}/STATUS.txt", APRIORI)[0]:
        stop("API SMOKE FAIL: predictions_code_apriori.json already exists: models are frozen.")
    config = json.load(open(config_path))
    check_config(config, [config["models"][r]["id"] for r in ROLES])
    client = Client(os.environ.get("API_BASE", config["api_base"]), api_key(), config, 1e9, 0.0, 1)
    results, n_calls = {}, 0
    for role in ROLES:
        results[role] = probe_model(client, config["models"][role]["id"], False)
        n_calls += 2
        print(f"  {role} {results[role]}", flush=True)
        if client.abort:
            stop(f"API SMOKE FAIL: {client.abort}")
    bad = [r for r in ROLES if not results[r]["ok"]]
    if bad:
        print(
            f"API SMOKE FAIL: {bad} failed the availability / logprob / reasoning check: "
            f"{[results[r]['reason'] for r in bad]}. Choose the cheapest endpoint that returns top_logprobs "
            "(v8.1 rule), write it into the config, and run the smoke again (before the freeze)."
        )
        sys.exit(1)
    resolved = {
        "time": now(),
        "models": {
            r: {k: results[r].get(k) for k in ("provider_model", "provider", "provider_tag")}
            | {"id": results[r]["model"], "no_think": False}
            for r in ROLES
        },
        "probe": results,
        "spend_usd": client.spent,
    }
    dump_json(resolved, f"{run_dir}/models_resolved.json")
    if models_only or not (smoke_dir and os.path.exists(f"{smoke_dir}/small/dev.jsonl")):
        if not models_only:
            print(f"  pipeline smoke skipped: {smoke_dir}/small/dev.jsonl not found (run the GPU smoke K1 first)")
        print(f"API smoke calls: {n_calls}; spend {client.spent:.4f} USD")
        print("API SMOKE PASS")
        return
    shutil.copy(f"{run_dir}/models_resolved.json", f"{smoke_dir}/models_resolved.json")
    frozen_config(smoke_dir, config_path, CONFIG_NAME)
    only_l1 = {"L1": resolved["models"]["L1"]}
    relabel_local(smoke_dir)  # same machine for every execution (SPEC_DEVIATIONS D4)
    if not prediction_record(f"{smoke_dir}/STATUS.txt", APRIORI)[0]:
        write_apriori(smoke_dir, study2_results, only_l1)
    n_calls += devcal(smoke_dir, None, repeat_n=2, models=only_l1, n_tasks=SMOKE_TASKS, pause=False)
    record_prediction_registration(f"{smoke_dir}/STATUS.txt", "SMOKE-NOT-A-REGISTRATION")
    n_calls += test(smoke_dir, None, models=only_l1, n_tasks=SMOKE_TASKS, stage="SMOKE-TEST")
    total = client.spent + sum(total_spend(smoke_dir).values())
    print(f"API smoke calls: {n_calls} (limit {SMOKE_MAX_CALLS}); spend {total:.4f} USD")
    if n_calls > SMOKE_MAX_CALLS:
        stop("API SMOKE FAIL: more calls than allowed")
    print("API SMOKE PASS")


# ---------------------------------------------------------------- a-priori prediction (SPEC 3.9)
def write_apriori(run_dir: str, study2_results: str, models: dict | None = None, config_path: str | None = None) -> str:
    """Write and hash ``predictions_code_apriori.json``; refused once any large-model call of the code task exists."""
    if prediction_record(f"{run_dir}/STATUS.txt", APRIORI)[0]:
        print("predictions_code_apriori.json already written and hashed")
        return prediction_record(f"{run_dir}/STATUS.txt", APRIORI)[0]
    if _any_api_call(run_dir):
        stop("REFUSED: large-model calls of the code task already exist; the a-priori prediction must come first.")
    require_local(run_dir)
    models = models or _models(run_dir)
    config = frozen_config(run_dir, config_path, CONFIG_NAME)
    check_config(config, [m["id"] for m in models.values()])
    rows, _ = read_small(run_dir, "dev", "K2")
    timing = json.load(open(f"{run_dir}/small/timing.json"))["dev"]
    judge_tokens = json.load(open(f"{run_dir}/env_K1.json"))["judge_suffix_tokens"]
    payload = apriori_prediction(rows, timing, judge_tokens, config, models, study2_accept_quality(study2_results))
    digest = write_prediction_file(f"{run_dir}/{APRIORI}.json", payload, f"{run_dir}/STATUS.txt", APRIORI)
    print(f"{APRIORI}.json written and hashed: sha256 {digest}", flush=True)
    return digest


# ---------------------------------------------------------------- DEV / CAL (SPEC 3.10)
def devcal(
    run_dir: str,
    config_path: str | None,
    repeat_n: int = REPEAT_N,
    models: dict | None = None,
    n_tasks: int | None = None,
    pause: bool = True,
) -> int:
    """K-DEVCAL: refused without the hashed a-priori file. Returns the number of calls sent."""
    require_local(run_dir)
    digest, when = require_prediction_file(f"{run_dir}/{APRIORI}.json", f"{run_dir}/STATUS.txt", APRIORI)
    print(f"a-priori prediction file OK: sha256 {digest[:16]}.. hashed {when}")
    models = models or _models(run_dir)
    config = frozen_config(run_dir, config_path, CONFIG_NAME)
    check_config(config, [m["id"] for m in models.values()])
    n_sent = 0
    if not prediction_record(f"{run_dir}/STATUS.txt", CAL)[0]:
        api_key()
        rows = {s: read_small(run_dir, s, "K-DEVCAL")[0][:n_tasks] for s in ("dev", "cal")}
        jobs = []
        for role in models:  # spend order L1, L5, L2
            for split in ("dev", "cal"):
                calls = ["G", "V"] + (["Grep"] if split == "dev" else [])
                jobs += make_jobs(run_dir, models[role]["id"], DATASET, split, rows[split], calls, False, repeat_n)
        append_status(run_dir, "K-DEVCAL START")
        execute(run_dir, config, jobs, "DEV/CAL code")
        n_sent = len(jobs)
        for role in models:
            for split in ("dev", "cal"):
                done = execute_large_programs(run_dir, models[role]["id"], split, rows[split])
                print(f"  executed {done} large programs ({role} {split})", flush=True)
            execute_large_programs(run_dir, models[role]["id"], "dev", rows["dev"][:repeat_n], call="Grep")
        payload = {"spec": "SPEC 3.7-3.8", "eps": 0.05, "models": models, "settings": {}}
        for role, model in models.items():
            dev = load_code_setting(run_dir, model["id"], "dev", "K-DEVCAL", n_max=n_tasks)
            cal = load_code_setting(run_dir, model["id"], "cal", "K-DEVCAL", n_max=n_tasks)
            payload["settings"][role] = {"model": model["id"], "role": role} | cal_prediction(dev, cal)
        digest = write_prediction_file(f"{run_dir}/{CAL}.json", payload, f"{run_dir}/STATUS.txt", CAL)
        print(f"{CAL}.json written and hashed: sha256 {digest}", flush=True)
        append_status(run_dir, "K-DEVCAL DONE")
    print("API DEVCAL DONE")
    if pause and not prediction_registration(f"{run_dir}/STATUS.txt")[0]:
        print(PAUSE_MESSAGE.format(out=run_dir), flush=True)
        sys.exit(PAUSE_EXIT_CODE)
    return n_sent


# ---------------------------------------------------------------- TEST (SPEC 3.10, 6.2)
def require_test_ready(run_dir: str) -> dict:
    """Refuse (SystemExit) unless both prediction files match their hashes and a registration is recorded."""
    status = f"{run_dir}/STATUS.txt"
    a_digest, a_when = require_prediction_file(f"{run_dir}/{APRIORI}.json", status, APRIORI)
    c_digest, c_when = require_prediction_file(f"{run_dir}/{CAL}.json", status, CAL)
    reference, r_when = prediction_registration(status)
    if not reference:
        raise SystemExit(
            "REFUSED: no registration reference recorded. Register both prediction files publicly, then run "
            "vte study3 api-test with --registration <reference>."
        )
    return {"apriori": (a_digest, a_when), "cal": (c_digest, c_when), "registration": (reference, r_when)}


def test(
    run_dir: str,
    registration: str | None,
    models: dict | None = None,
    n_tasks: int | None = None,
    stage: str = "K-TEST",
) -> int:
    """K-TEST: G and V on TEST for every model, then the large programs are executed. Returns calls sent."""
    if registration:
        require_prediction_file(f"{run_dir}/{APRIORI}.json", f"{run_dir}/STATUS.txt", APRIORI)
        require_prediction_file(f"{run_dir}/{CAL}.json", f"{run_dir}/STATUS.txt", CAL)
        record_prediction_registration(f"{run_dir}/STATUS.txt", registration)
    require_local(run_dir)
    ready = require_test_ready(run_dir)
    print(f"prediction files OK; registration {ready['registration'][0]} recorded {ready['registration'][1]}")
    models = models or _models(run_dir)
    config = frozen_config(run_dir, None, CONFIG_NAME)
    rows = read_small(run_dir, "test", stage)[0][:n_tasks]
    jobs = sum((make_jobs(run_dir, models[r]["id"], DATASET, "test", rows, ["G", "V"], False) for r in models), [])
    append_status(run_dir, "K-TEST START")
    execute(run_dir, config, jobs, "TEST code")
    for role in models:
        done = execute_large_programs(run_dir, models[role]["id"], "test", rows)
        print(f"  executed {done} large programs ({role} test)", flush=True)
    append_status(run_dir, "K-TEST DONE")
    print("API TEST DONE")
    return len(jobs)
