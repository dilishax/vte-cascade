"""Study 4 Phase B driver (go word "FREEZE AND GATE"): one guarded command per step, in the SPEC 11 order.

    python -m vte_cascade.study4.run_gate check                 # B0: approval hash, keys present, GPU, disk
    python -m vte_cascade.study4.run_gate freeze-spec           # B1: SPEC + teacher config: SHA-256, ots, commit
    python -m vte_cascade.study4.run_gate manifest              # B2: pools, blocks, overlap audit; frozen
    bash scripts/study4_gpu.sh <cuda python> runs/study4/gate   # B3: drafts and small-model scores (GPU)
    python -m vte_cascade.study4.run_gate probe                 # B4: PROBE G/V/S, pass rule, fallback, re-quote
    python -m vte_cascade.study4.run_gate lock-l0               # B5
    python -m vte_cascade.study4.run_gate calls --block router_train   # B6a (refused without L0)
    python -m vte_cascade.study4.run_gate lock-l1               # B6b: cross-fit P3/P4, L1 predictions; frozen
    python -m vte_cascade.study4.run_gate calls --block gate    # B7a (refused without L1)
    python -m vte_cascade.study4.run_gate evaluate              # B7b: GATE evaluator (checks the L1 hash), once

The API key is read from ``OPENROUTER_API_KEY`` only and is never written. Every call is pinned to its
endpoint with fallbacks off; the client stops before cumulative spend could pass USD 9.50.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..deployment_feasibility.r3_sample import digest, read_json, write_json
from ..providers.api_client import cached_records, total_spend
from . import api, local, regime, sampler

RUN = Path("runs/study4/gate")
SPEC = Path("docs/study4/SPEC.md")
APPROVAL = Path("docs/study4/APPROVAL.txt")
CALLS = ("G", "V", "S")
OUT = Path("results/study4/gate")


def model_dir(config: dict, teacher: str, fallback: bool) -> str:
    return teacher + ("_fallback" if fallback else "")


def endpoints(run: Path) -> dict:
    """{teacher: "pinned" | "fallback" | "dropped"} from the probe (all pinned before it)."""
    path = run / "endpoints.json"
    return read_json(path) if path.exists() else {t: "pinned" for t in regime.TEACHERS}


def rows_with_drafts(run: Path, task: str, block: str) -> list[dict]:
    d = local.load_drafts(run, task, block)
    return [dict(r, qid=i, text=str(d["text"][i]), answer=d["answer"][i]) for i, r in enumerate(d["rows"])]


def jobs(run: Path, config: dict, teacher: str, task: str, block: str, rows: list[dict], fallback: bool = False):
    """Jobs for every G/V/S call of one cell and block that is not yet in the cache."""
    model = config["teachers"][teacher]["id"]
    folder = run / "api" / model_dir(config, teacher, fallback)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for call in CALLS:
        path = folder / f"{task}_{block}_{call}.jsonl"
        done = cached_records(str(path))
        for r in rows:
            key = f"{model}|{task}|{block}|{call}|{r['qid']}"
            if key not in done:
                body = api.request_body(config, teacher, call, task, r)
                out.append({"key": key, "path": str(path), "qid": r["qid"], "id": r["id"], "call": call, "body": body})
    return out


def records(run: Path, config: dict, teacher: str, task: str, block: str, n: int, fallback: bool = False) -> dict:
    model = config["teachers"][teacher]["id"]
    folder = run / "api" / model_dir(config, teacher, fallback)
    out = {}
    for call in CALLS:
        cache = cached_records(str(folder / f"{task}_{block}_{call}.jsonl"))
        out[call] = [cache.get(f"{model}|{task}|{block}|{call}|{q}") for q in range(n)]
        if any(x is None for x in out[call]):
            raise RuntimeError(f"{teacher} {task}/{block} {call}: calls missing; run the calls step again")
    return out


def spent(run: Path) -> float:
    return float(sum(total_spend(str(run)).values()))


def send(run: Path, config: dict, job_list: list[dict], fallback: dict | None = None) -> None:
    if not job_list:
        return
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set")
    client_cfg = api.client_config(config, fallback) | {"api_base": config["api_base"]}
    client = regime.guarded_client(client_cfg, key, spent(run)).run(job_list)
    print(f"{client.n_ok} calls, cumulative spend {client.spent:.4f} USD", flush=True)
    if client.abort or client.capped or client.failed:
        raise SystemExit(f"API STOPPED: abort={client.abort} capped={client.capped} failed={len(client.failed)}")


# ---------------------------------------------------------------- steps
def step_check() -> None:
    problems = []
    if not APPROVAL.exists():
        problems.append(f"{APPROVAL} is missing: copy APPROVAL_TEMPLATE.txt to APPROVAL.txt and sign it")
    elif digest(SPEC) not in APPROVAL.read_text():
        problems.append(f"{APPROVAL} does not contain sha256(SPEC.md) = {digest(SPEC)}")
    for var in ("OPENROUTER_API_KEY", "HF_TOKEN"):
        if not os.environ.get(var):
            problems.append(f"environment variable {var} is not set")
    # B3 (GPU) runs on the rented RTX 3090: its GPU, driver, disk and packages are checked there by
    # scripts/study4_server_setup.sh. The laptop needs only room for the dataset cache and the outputs.
    free_gb = shutil.disk_usage(".").free / 2**30
    if free_gb < 5:
        problems.append(f"only {free_gb:.0f} GB free disk on the laptop (need about 5 GB)")
    if shutil.which(regime.OTS) is None and not Path(regime.OTS).exists():
        problems.append("OpenTimestamps client not found: set OTS_BIN")
    print("\n".join(problems) or "CHECK PASSED")
    if problems:
        raise SystemExit(1)


def step_freeze_spec() -> None:
    regime.freeze([SPEC, api.CONFIG], "Freeze Study 4 SPEC (gate)")


def step_manifest(run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    sampler.write_manifest(run)
    regime.freeze([run / "manifest.json", run / "manifest-lock.json"], "Freeze Study 4 manifest (gate)")


def step_probe(run: Path, config: dict) -> None:
    result, ends = {}, {}
    for teacher in regime.TEACHERS:
        for fallback in (False, True):
            if fallback and not config["teachers"][teacher].get("fallback"):
                break
            rows = {task: rows_with_drafts(run, task, "probe") for task in regime.TASKS}
            send(
                run,
                config,
                [j for task in regime.TASKS for j in jobs(run, config, teacher, task, "probe", rows[task], fallback)],
                {teacher: fallback},
            )
            checks = {}
            for task in regime.TASKS:
                rec = records(run, config, teacher, task, "probe", len(rows[task]), fallback)
                checks[task] = api.probe_check(
                    config, teacher, task, rows[task], rec["G"], rec["V"], rec["S"], fallback
                )
            result[f"{teacher}{'_fallback' if fallback else ''}"] = checks
            if all(c["passed"] for c in checks.values()):
                ends[teacher] = "fallback" if fallback else "pinned"
                break
        ends.setdefault(teacher, "dropped")
    write_json(run / "endpoints.json", ends)
    quote = 0.0
    for teacher, where in ends.items():
        if where == "dropped":
            continue
        e = config["teachers"][teacher]["fallback" if where == "fallback" else "pinned"]
        for task in regime.TASKS:
            tok = result[f"{teacher}{'_fallback' if where == 'fallback' else ''}"][task]["tokens"]
            quote += regime.remaining_quote(tok, e, 2 * 200)
    check = regime.requote_check(spent(run), quote)
    write_json(run / "probe.json", {"checks": result, "endpoints": ends, "requote": check})
    print(json.dumps({"endpoints": ends, "requote": check}, indent=1))
    if not check["ok"]:
        raise SystemExit(
            f"STOP: re-quoted gate cost {check['total']:.2f} USD > {regime.REQUOTE_STOP_USD}; ask the owner"
        )


def unlabeled_local(run: Path, task: str) -> dict:
    return local.local_usd(local.load_drafts(run, task, "unlabeled")["seconds_per_q"])


def step_lock_l0(run: Path, config: dict) -> None:
    probe, cells = read_json(run / "probe.json"), {}
    for teacher, where in probe["endpoints"].items():
        if where == "dropped":
            continue
        e = config["teachers"][teacher]["fallback" if where == "fallback" else "pinned"]
        for task in regime.TASKS:
            tok = probe["checks"][f"{teacher}{'_fallback' if where == 'fallback' else ''}"][task]["tokens"]
            cells[regime.cell_key(task, teacher)] = regime.l0_cell(tok, e, unlabeled_local(run, task)) | {
                "endpoint": where
            }
    regime.write_lock(run, regime.L0_FILE, regime.l0_record(cells))
    regime.freeze([run / regime.L0_FILE, run / regime.L0_FILE.replace(".json", "-lock.json")], "Lock L0 (Study 4)")


def committed(path: Path) -> bool:
    """True if ``path`` is tracked by git and has no uncommitted change (a lock counts only once committed)."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)]).returncode == 0
    return tracked and clean


def step_calls(run: Path, config: dict, block: str) -> None:
    lock = regime.L0_FILE if block == "router_train" else regime.L1_FILE
    regime.require_lock(run, lock)
    if not committed(run / lock):
        raise PermissionError(f"refused: {lock} is not committed yet")
    ends = endpoints(run)
    for teacher, where in ends.items():
        if where == "dropped":
            continue
        fb = where == "fallback"
        send(
            run,
            config,
            [
                j
                for task in regime.TASKS
                for j in jobs(run, config, teacher, task, block, rows_with_drafts(run, task, block), fb)
            ],
            {teacher: fb},
        )


def cell_of(run: Path, config: dict, teacher: str, task: str, block: str, routers: dict) -> dict:
    where = endpoints(run)[teacher]
    d = local.load_drafts(run, task, block)
    rows = rows_with_drafts(run, task, block)
    rec = records(run, config, teacher, task, block, len(rows), where == "fallback")
    e = config["teachers"][teacher]["fallback" if where == "fallback" else "pinned"]
    small = {"P6": d["self_lo"], "P3": routers["P3"](d["S"]), "P4": routers["P4"](d["H"])}
    return api.build_cell(task, rows, rec, e, unlabeled_local(run, task), small)


def step_lock_l1(run: Path, config: dict) -> None:
    l0 = regime.require_lock(run, regime.L0_FILE)
    models_dir = run / "routers"
    models_dir.mkdir(exist_ok=True)
    cells, router_sha = {}, {}
    for key in l0["cells"]:
        task, teacher = key.split("|")
        d = local.load_drafts(run, task, "router_train")
        base = cell_of(
            run,
            config,
            teacher,
            task,
            "router_train",
            {"P3": lambda x: np.zeros(len(x)), "P4": lambda x: np.zeros(len(x))},
        )
        for kind, x in (("P3", d["S"]), ("P4", d["H"])):
            scores, final = regime.crossfit_scores(kind, x, base["D"])
            base["scores"][kind] = scores
            path = models_dir / f"{task}_{teacher}_{kind}.json"
            write_json(path, final)
            router_sha[path.name] = digest(path)
        cells[key] = regime.predict_cell(base)
        print(
            f"L1 {key}: label {cells[key]['label']}, S_inf {cells[key]['quantities']['S_inf']['point']:.1f}, M {cells[key]['quantities']['M']['point']:.1f}",  # noqa: E501
            flush=True,
        )
    regime.write_lock(run, regime.L1_FILE, regime.l1_record(digest(run / regime.L0_FILE), cells, router_sha))
    files = [run / regime.L1_FILE, run / regime.L1_FILE.replace(".json", "-lock.json")] + sorted(
        models_dir.glob("*.json")
    )
    regime.freeze(files, "Lock L1 (Study 4)")


def frozen_router(run: Path, task: str, teacher: str, kind: str, sha: dict):
    path = run / "routers" / f"{task}_{teacher}_{kind}.json"
    if digest(path) != sha[path.name]:
        raise PermissionError(f"router {path.name} differs from L1")
    model = read_json(path)
    return lambda x: regime.apply_router(kind, x, model)


def step_evaluate(run: Path, config: dict) -> None:
    l1 = regime.require_lock(run, regime.L1_FILE)
    if not committed(run / regime.L1_FILE):
        raise PermissionError("refused: predictions_L1.json is not committed")
    probe = read_json(run / "probe.json")
    gate_cells, meta = {}, {}
    for key in l1["cells"]:
        task, teacher = key.split("|")
        routers = {k: frozen_router(run, task, teacher, k, l1["router_models_sha256"]) for k in ("P3", "P4")}
        gate_cells[key] = cell_of(run, config, teacher, task, "gate", routers)
        meta[key] = {"probe_passed": probe["endpoints"][teacher] != "dropped"}
    if (OUT / "evaluation.json").exists():
        raise SystemExit("evaluation.json exists: the GATE is evaluated once")
    res = regime.evaluate_gate(run, gate_cells, meta)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "evaluation.json", json.loads(json.dumps(res, default=float)))
    with open(OUT / "api_latency.csv", "w") as f:  # descriptive table for the gate report, not a criterion
        f.write("cell,method,median_s,p90_s,n\n")
        for key, c in res["cells"].items():
            for m, v in c["api_latency_s"].items():
                v = v or {"median": "", "p90": "", "n": ""}
                f.write(f"{key},{m},{v['median']},{v['p90']},{v['n']}\n")
    print(
        json.dumps(
            {"verdict": res["verdict"], "hypotheses": {k: v["status"] for k, v in res["hypotheses"].items()}}, indent=1
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "step", choices=["check", "freeze-spec", "manifest", "probe", "lock-l0", "calls", "lock-l1", "evaluate"]
    )
    ap.add_argument("--block", choices=["router_train", "gate"])
    ap.add_argument("--run", type=Path, default=RUN)
    a = ap.parse_args()
    config = api.load_config()
    if a.step == "check":
        step_check()
    elif a.step == "freeze-spec":
        step_freeze_spec()
    elif a.step == "manifest":
        step_manifest(a.run)
    elif a.step == "probe":
        step_probe(a.run, config)
    elif a.step == "lock-l0":
        step_lock_l0(a.run, config)
    elif a.step == "calls":
        step_calls(a.run, config, a.block)
    elif a.step == "lock-l1":
        step_lock_l1(a.run, config)
    else:
        step_evaluate(a.run, config)


if __name__ == "__main__":
    main()
