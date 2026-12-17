"""Study 4 step B3 (SPEC 3, 6): local drafts and small-model scores on the RTX 3090.

Per question of PROBE, ROUTER-TRAIN, GATE and UNLABELED (both tasks): the greedy draft of
Qwen2.5-7B-Instruct (pinned revision, FP16), S1-S6 and the self-verify log-odds (one teacher-forced pass,
P3/P6), and the prompt hidden mean (P4). GPU seconds are measured per batch and component. Blocks are
read through ``regime.load_block`` (manifest hash check; B1/B2 refused). Nothing here compares a draft with
gold or a teacher answer. Resumable: every batch is written before the next starts.

    bash scripts/study4_gpu.sh /path/to/cuda/python <run dir> [--smoke]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..deployment_feasibility.r3_sample import digest, read_json, write_json
from . import tasks
from .regime import TASKS, load_block

REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
BLOCKS = ["probe", "router_train", "gate", "unlabeled"]
BATCH = 24
TF_BATCH, HIDDEN_BATCH = 16, 32
COMPONENTS = ("greedy", "tf", "hidden")  # P2 draft; S1-S6 + self-verify (P3, P6); prompt hidden mean (P4)


def block_dir(run: Path, task: str, block: str) -> Path:
    return run / "drafts" / task / block


def run_block(pipe, run: Path, task: str, block: str, limit: int | None = None) -> None:
    rows = load_block(run, task, block)[:limit]  # B1/B2 refused before anything else
    from ..core.verifier import hidden_mean_batch, teacher_forced_batch
    from ..providers.local.generation import generate_batched
    from ..providers.local.models import DecodeConfig

    dest = block_dir(run, task, block)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "receipt.json").exists():
        return
    decode = DecodeConfig(pipe.stop_ids, tasks.MAX_NEW_TOKENS[task])
    files = []
    for start in range(0, len(rows), BATCH):
        path = dest / f"{start:04d}.npz"
        files.append(path)
        batch = rows[start : start + BATCH]
        ids = [r["id"] for r in batch]
        if path.exists():
            if list(np.load(path)["ids"]) != ids:
                raise ValueError(f"checkpoint {path} belongs to other questions")
            continue
        prompts = [pipe.prompt_ids(tasks.prompt(task, r)) for r in batch]
        (gen, _), s_greedy = pipe.timed_seconds(
            lambda: generate_batched(pipe.tok, pipe.mod, prompts, BATCH, decode, pipe.run.log)  # noqa: B023
        )
        answers = [g[0] for g in gen]
        (tf, _), s_tf = pipe.timed_seconds(
            lambda: teacher_forced_batch(  # noqa: B023
                pipe.mod, pipe.tok, list(zip(prompts, answers)), pipe.judge, TF_BATCH, pipe.run.log  # noqa: B023
            )
        )
        (hid, _), s_hidden = pipe.timed_seconds(
            lambda: hidden_mean_batch(pipe.mod, prompts, HIDDEN_BATCH, pipe.run.log)  # noqa: B023
        )
        tmp = dest / f"{start:04d}.tmp.npz"
        np.savez(
            tmp,
            ids=np.array(ids),
            text=np.array([pipe.tok.decode(a, skip_special_tokens=True) for a in answers]),
            trunc=np.array([bool(g[2]) for g in gen]),
            n_tokens=np.array([len(a) for a in answers]),
            S=np.array([x[0] for x in tf], float),
            self_lo=np.array([x[3] for x in tf], float),
            H=np.array(hid, np.float32),
            seconds=np.array([s_greedy, s_tf, s_hidden]),
        )
        tmp.rename(path)
        pipe.run.log(f"{task}/{block} {start + len(batch)}/{len(rows)}: {s_greedy:.1f}+{s_tf:.1f}+{s_hidden:.1f} s")
    write_json(
        dest / "receipt.json",
        {
            "manifest_sha256": digest(run / "manifest.json"),
            "n": len(rows),
            "smoke": limit is not None,
            "files": {p.name: digest(p) for p in files},
            "environment_sha256": digest(run / "drafts" / "env_C1.json"),
        },
    )


def load_drafts(run: Path, task: str, block: str) -> dict:
    """Saved drafts of one block after the receipt check: per-question arrays, parsed draft answers and the
    GPU seconds per question of each component (CPU; no gold, no teacher)."""
    dest = block_dir(run, task, block)
    receipt = read_json(dest / "receipt.json")
    if receipt["manifest_sha256"] != digest(run / "manifest.json"):
        raise ValueError("drafts belong to another manifest")
    parts = []
    for name, sha in sorted(receipt["files"].items()):
        if digest(dest / name) != sha:
            raise ValueError(f"changed draft checkpoint {name}")
        parts.append(dict(np.load(dest / name)))
    rows = load_block(run, task, block)[: receipt["n"]]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("ids", "text", "trunc", "n_tokens", "S", "self_lo", "H")}
    if list(out["ids"]) != [r["id"] for r in rows]:
        raise ValueError("draft order differs from the block")
    seconds = np.sum([p["seconds"] for p in parts], axis=0)
    out["seconds_per_q"] = dict(zip(COMPONENTS, (seconds / len(rows)).tolist()))
    out["answer"] = [
        tasks.parse(task, str(t), len(r.get("options") or "ABCDEFGHIJ")) for t, r in zip(out["text"], rows)
    ]
    out["rows"] = rows
    return out


def local_usd(seconds_per_q: dict, rent_usd_per_hour: float = 0.09) -> dict:
    """``gate`` cost keys from GPU seconds per question (Study 2 charges the one teacher-forced pass to both
    P3 (``s16``) and P6 (``self``))."""
    r = rent_usd_per_hour / 3600
    return {
        "s": seconds_per_q["greedy"] * r,
        "s16": seconds_per_q["tf"] * r,
        "self": seconds_per_q["tf"] * r,
        "router": seconds_per_q["hidden"] * r,
    }


SELFTEST_ROWS = {  # made up for the server check; from no benchmark, never scored, never used in the study
    "math": [
        {"question": "Compute $17 + 25$."},
        {"question": "Solve for $x$: $2x + 3 = 11$."},
        {"question": "What is the remainder when $100$ is divided by $7$?"},
        {"question": "What is $6 \\times 7$?"},
    ],
    "mmlu_pro": [
        {"question": "Which of these numbers is prime?", "options": ["4", "6", "7", "9"]},
        {"question": "Which planet is closest to the Sun?", "options": ["Venus", "Mercury", "Earth", "Mars"]},
        {
            "question": "What is the boiling point of water at sea level in Celsius?",
            "options": ["50", "90", "100", "120"],
        },
        {"question": "Which shape has three sides?", "options": ["square", "circle", "triangle", "hexagon"]},
    ],
}


def make_selftest_run(run: Path) -> None:
    """A throwaway run folder (manifest + lock + 4 made-up questions per task and development block) so the
    real B3 code can be smoke-tested on a fresh server before the study manifest exists."""
    if (run / "manifest.json").exists():
        return
    (run / "inputs").mkdir(parents=True)
    sha = {}
    for task, rows in SELFTEST_ROWS.items():
        for block in BLOCKS:
            path = run / "inputs" / f"{task}_{block}.json"
            write_json(path, [{"id": f"selftest-{task}-{block}-{i}"} | r for i, r in enumerate(rows)])
            sha[path.name] = digest(path)
    write_json(run / "manifest.json", {"selftest": True, "input_sha256": sha})
    write_json(run / "manifest-lock.json", {"sha256": digest(run / "manifest.json")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--smoke", action="store_true", help="4 questions per block, separate run folder")
    ap.add_argument("--selftest", action="store_true", help="server check: made-up questions in a throwaway folder")
    a = ap.parse_args()
    if a.selftest:
        make_selftest_run(a.run)
        a.smoke = True
    import torch

    from ..api_cost.local_stage import ApiCostLocalConfig, ApiCostLocalPipeline

    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3:
        raise SystemExit("B3 needs the RTX 3090 (CUDA, >= 20 GB)")
    max_new = {t: tasks.MAX_NEW_TOKENS[t] for t in TASKS}
    pipe = ApiCostLocalPipeline(
        ApiCostLocalConfig(
            out_dir=str(a.run / "drafts"), datasets=list(TASKS), revision=REVISION, max_new_tokens=max_new
        )
    )
    pipe.load_model()
    t0 = time.time()
    for task in TASKS:
        for block in BLOCKS:
            run_block(pipe, a.run, task, block, limit=4 if a.smoke else None)
    pipe.run.log(f"B3 drafts done in {time.time() - t0:.0f} s")
    print(json.dumps({"done": True, "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
