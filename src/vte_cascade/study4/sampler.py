"""Study 4 pools, exposure audit and block manifest (SPEC Section 5).

Pools are deduplicated by the normalized-text hash of R3 (NFKC, casefold, collapsed whitespace).
Every problem the project has already exposed (Study 2 MATH DEV/CAL/TEST, MATH-500) is removed by
stable ID and by text hash. Blocks are consecutive slices of
``numpy.random.default_rng(SEED).permutation`` of each pool.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..deployment_feasibility.r3_sample import question_hash
from ..tasks.loaders import MATH_SUBJECTS
from ..tasks.math import boxed_content

SEED = 20261205
LEVELS = {"Level 3", "Level 4", "Level 5"}
DEV_BLOCKS = [("probe", 10), ("router_train", 200), ("gate", 200)]
CONFIRM = {"cal": 300, "test": 2000}
N_UNLABELED = 1000
B1_MIN_TEST = 1500
STUDY2_MATH = [f"runs/study2/small/math_{s}.jsonl" for s in ("dev", "cal", "test")]


def math_rows(split: str) -> list[dict]:
    """MATH (EleutherAI/hendrycks_math) rows of one split, all subjects, with stable IDs.

    The ID is ``<subject>:<row index>`` for test (the Study 2 convention) and
    ``train/<subject>:<row index>`` for train.
    """
    from datasets import load_dataset

    prefix = "" if split == "test" else "train/"
    rows = []
    for subject in sorted(MATH_SUBJECTS):
        for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", subject, split=split)):
            rows.append(
                {
                    "id": f"{prefix}{subject}:{i}",
                    "question": r["problem"],
                    "level": r["level"],
                    "gold": boxed_content(r["solution"]),
                }
            )
    return rows


def math500_rows() -> list[dict]:
    from datasets import load_dataset

    return [
        {"id": r["unique_id"], "question": r["problem"]} for r in load_dataset("HuggingFaceH4/MATH-500", split="test")
    ]


def mmlu_pro_rows() -> list[dict]:
    """MMLU-Pro test rows. Only the stem is hashed: rows with the same stem and other options count
    as duplicates (357 stems repeat), so they can never fall into two blocks."""
    from datasets import load_dataset

    return [
        {
            "id": f"mmlu_pro:{r['question_id']}",
            "question": r["question"],
            "options": list(r["options"]),
            "gold": r["answer"],
            "category": r["category"],
            "src": r["src"],
        }
        for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    ]


def mmlu_exposure(reserved_path: Path = Path("../coding/out_p1/reserved_ids.json")) -> list[dict]:
    """The 10,500 MMLU test questions used by the early P1/P3 pilots (all but the reserved indices of
    ``default_rng(0).permutation(14042)``). MMLU-Pro rows built from them are exposed."""
    from datasets import load_dataset

    reserved = set(json.loads(reserved_path.read_text())["mmlu_test_indices"])
    mmlu = load_dataset("cais/mmlu", "all", split="test")
    return [{"id": f"mmlu:{i}", "question": q} for i, q in enumerate(mmlu["question"]) if i not in reserved]


def study2_math_exposure(root: Path = Path(".")) -> list[dict]:
    """Every MATH problem the project has used: Study 2 DEV/CAL (MATH test) and TEST (MATH-500)."""
    return [
        {"id": r["id"], "question": r["question"]}
        for path in STUDY2_MATH
        for r in map(json.loads, (root / path).open())
    ]


def eligible(rows: list[dict], exposed: list[dict], levels: set[str] | None = None) -> tuple[list[dict], dict]:
    """Rows that are not exposed (by ID or text hash) and not duplicates, in source order.

    Returns the pool and the counts of every exclusion step.
    """
    exposed_ids = {r["id"] for r in exposed}
    exposed_hashes = {question_hash(r["question"]) for r in exposed}
    counts = {"source": len(rows)}
    if levels is not None:
        rows = [r for r in rows if r["level"] in levels]
        counts["in_levels"] = len(rows)
    by_id = [r for r in rows if r["id"] not in exposed_ids]
    counts["excluded_by_id"] = len(rows) - len(by_id)
    by_text = [r for r in by_id if question_hash(r["question"]) not in exposed_hashes]
    counts["excluded_by_text"] = len(by_id) - len(by_text)
    pool, seen = [], set()
    for r in by_text:
        h = question_hash(r["question"])
        if h not in seen:
            seen.add(h)
            pool.append(dict(r, sha256=h))
    counts["duplicates_dropped"] = len(by_text) - len(pool)
    counts["eligible"] = len(pool)
    return pool, counts


def cut(pool: list[dict], sizes: list[tuple[str, int]], seed: int = SEED) -> dict[str, list[dict]]:
    """Consecutive blocks of the seeded permutation; raises if the pool is too small."""
    order = np.random.default_rng(seed).permutation(len(pool))
    need = sum(n for _, n in sizes)
    if need > len(pool):
        raise ValueError(f"pool has {len(pool)} questions, blocks need {need}")
    out, start = {}, 0
    for name, n in sizes:
        out[name] = [{"id": pool[i]["id"], "sha256": pool[i]["sha256"]} for i in order[start : start + n]]
        start += n
    return out


def b1_sizes(n_pool: int) -> list[tuple[str, int]]:
    """SPEC 5: CAL 300 + TEST 2000; a smaller MATH test pool gives TEST what remains (minimum 1500)."""
    n_test = min(CONFIRM["test"], n_pool - CONFIRM["cal"])
    if n_test < B1_MIN_TEST:
        raise ValueError(f"B1 pool {n_pool} leaves TEST {n_test} < {B1_MIN_TEST}")
    return [("b1_cal", CONFIRM["cal"]), ("b1_test", n_test)]


def confirm_blocks(prefix: str) -> list[tuple[str, int]]:
    return [(f"{prefix}_cal", CONFIRM["cal"]), (f"{prefix}_test", CONFIRM["test"])]


def math_blocks(train_pool: list[dict], test_pool: list[dict]) -> dict[str, list[dict]]:
    """MATH-H: development blocks, B2 and UNLABELED from train; B1 from test (SPEC 5)."""
    train = cut(train_pool, DEV_BLOCKS + confirm_blocks("b2") + [("unlabeled", N_UNLABELED)])
    return train | cut(test_pool, b1_sizes(len(test_pool)))


def mmlu_pro_blocks(pool: list[dict]) -> dict[str, list[dict]]:
    return cut(pool, DEV_BLOCKS + confirm_blocks("b1") + confirm_blocks("b2") + [("unlabeled", N_UNLABELED)])


def overlap_audit(blocks_by_task: dict[str, dict[str, list[dict]]], exposed: list[dict]) -> dict:
    """Zero-overlap check within and across blocks (and tasks) by ID and text hash, and against exposure.

    Returns the counts; ``ok`` is True only when every count is 0.
    """
    ids, hashes = [], []
    for blocks in blocks_by_task.values():
        for rows in blocks.values():
            ids += [r["id"] for r in rows]
            hashes += [r["sha256"] for r in rows]
    exposed_ids = {r["id"] for r in exposed}
    exposed_hashes = {question_hash(r["question"]) for r in exposed}
    counts = {
        "repeated_id": len(ids) - len(set(ids)),
        "repeated_text": len(hashes) - len(set(hashes)),
        "exposed_id": sum(i in exposed_ids for i in ids),
        "exposed_text": sum(h in exposed_hashes for h in hashes),
    }
    return counts | {"ok": not any(counts.values()), "n_questions": len(ids)}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def exposure() -> list[dict]:
    """Everything the project has exposed: Study 2 MATH, MATH-500 and the MMLU questions of the early
    pilots (MMLU contains some MATH problems verbatim, so every pool is checked against all of it)."""
    return study2_math_exposure() + math500_rows() + mmlu_exposure()


def pools() -> tuple[dict[str, list[dict]], dict]:
    """Eligible pools ``math_train``, ``math_test_b1``, ``mmlu_pro`` and their exclusion counts.

    Train drops any text in the MATH test split, and MMLU-Pro any text in MATH (either split), so no
    problem can be in two blocks of different sources or tasks.
    """
    exposed = exposure()
    test, train = math_rows("test"), math_rows("train")
    out, counts = {}, {}
    out["math_test_b1"], counts["math_test_b1"] = eligible(test, exposed, LEVELS)
    out["math_train"], counts["math_train"] = eligible(train, exposed + test, LEVELS)
    out["mmlu_pro"], counts["mmlu_pro"] = eligible(mmlu_pro_rows(), exposed + test + train)
    return out, counts


def all_blocks(pool: dict[str, list[dict]]) -> dict[str, dict[str, list[dict]]]:
    return {
        "math": math_blocks(pool["math_train"], pool["math_test_b1"]),
        "mmlu_pro": mmlu_pro_blocks(pool["mmlu_pro"]),
    }


def write_manifest(run: Path) -> dict:
    """Phase 1: pools, blocks and the overlap audit -> ``inputs/<task>_<block>.json``, ``manifest.json``
    and ``manifest-lock.json``. Written once; refuses when the audit finds any overlap."""
    from ..deployment_feasibility.r3_sample import digest, write_json

    if (run / "manifest.json").exists():
        raise ValueError("manifest.json exists: the manifest is frozen once")
    pool, counts = pools()
    blocks = all_blocks(pool)
    audit = overlap_audit(blocks, exposure())
    if not audit["ok"]:
        raise ValueError(f"overlap audit failed: {audit}")
    (run / "inputs").mkdir(parents=True)
    sources = {"math": pool["math_train"] + pool["math_test_b1"], "mmlu_pro": pool["mmlu_pro"]}
    input_sha = {}
    for task, task_blocks in blocks.items():
        by_id = {r["id"]: r for r in sources[task]}
        for name, entries in task_blocks.items():
            path = run / "inputs" / f"{task}_{name}.json"
            write_json(path, [by_id[e["id"]] for e in entries])
            input_sha[path.name] = digest(path)
    manifest = {"seed": SEED, "counts": counts, "blocks": blocks, "audit": audit, "input_sha256": input_sha}
    write_json(run / "manifest.json", manifest)
    write_json(run / "manifest-lock.json", {"sha256": digest(run / "manifest.json")})
    return manifest
