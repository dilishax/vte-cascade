"""Build the amended R3 sample from saved exposure records and cached GSM8K."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import unicodedata
from pathlib import Path

import numpy as np

from ..tasks.gsm8k import gsm8k_gold
from ..tasks.loaders import GSM8K_TRAIN_ROWS
from .prospective import FROZEN_SEED, N_CAL, N_TEST, preflight
from .r3_runtime import MODEL_SPEC, model_spec

AMENDMENT = Path("docs/advisor-revision/R3_AMENDMENT_2026-11-27.md")
FROZEN = Path("docs/advisor-revision/PROSPECTIVE.md")


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def question_hash(question):
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def sample(train, official_test, prior_train, prior_text, n_cal=N_CAL, n_test=N_TEST):
    seen = {question_hash(train[i]["question"]) for i in prior_train}
    seen.update(question_hash(row["question"]) for row in official_test)
    seen.update(map(question_hash, prior_text))
    distinct = {}
    excluded_by_text = 0
    duplicates = 0
    for i, row in enumerate(train):
        if i in prior_train:
            continue
        qhash = question_hash(row["question"])
        if qhash in seen:
            excluded_by_text += 1
        elif qhash in distinct:
            duplicates += 1
        else:
            distinct[qhash] = i
    hashes = list(distinct)
    order = np.random.default_rng(FROZEN_SEED).permutation(len(hashes))[: n_cal + n_test]
    if len(order) != n_cal + n_test:
        raise ValueError("Too few eligible GSM8K questions")
    entries = [{"id": f"train:{distinct[hashes[i]]}", "question_sha256": hashes[i]} for i in order]
    if len({r["question_sha256"] for r in entries}) != len(entries) or any(
        r["question_sha256"] in seen or int(r["id"].split(":")[1]) in prior_train for r in entries
    ):
        raise ValueError("Overlap in amended sample")
    return {"cal": entries[:n_cal], "test": entries[n_cal:]}, {
        "excluded_by_id": len(prior_train),
        "additional_excluded_by_text": excluded_by_text,
        "duplicate_rows_in_remaining_pool": duplicates,
        "eligible": len(hashes),
    }


def prior_exposure():
    """Recover exposure from project records without opening prospective inputs."""
    runs = Path("runs")
    preflight(runs)
    source_ids = {}
    for round_no in (1, 2):
        for split in ("dev", "cal", "test"):
            path = runs / f"study1/round{round_no}/raw_{split}.npz"
            with np.load(path, allow_pickle=False) as saved:
                source_ids[path] = set(map(int, saved["ids"]))
    for split in ("dev", "cal"):
        path = runs / f"study2/small/gsm8k_{split}.jsonl"
        source_ids[path] = {int(json.loads(line)["id"].removeprefix("train:")) for line in path.open()}
    for path in (
        Path("src/vte_cascade/tasks/gsm8k_dev_pool_ids.json"),
        Path("../coding/out_p6/pool_ids.json"),
        Path("../coding/out_p6_smoke/pool_ids.json"),
        *sorted(Path("../pilot_v7").glob("**/pool_ids.json")),
        *sorted(Path("../pilot_v8_1").glob("**/pool_ids.json")),
    ):
        if path.exists():
            source_ids[path] = set(map(int, read_json(path)))
    for path in (
        Path("r1_dev_diagnostic_20261126/gsm8k_dev.jsonl"),
        runs / "automix/samples/gsm8k_cal.jsonl",
        runs / "automix/samples/gsm8k_test.jsonl",
        runs / "advisor-revision/live_api_r2/paired.jsonl",
    ):
        if path.exists():
            ids = [json.loads(line)["id"] for line in path.open()]
            source_ids[path] = {int(i.removeprefix("train:")) for i in ids if i.startswith("train:")}
    prior_p2 = Path("../coding/p2/p2.py")
    shots = []
    if prior_p2.exists():
        ast_data = ast.parse(prior_p2.read_text())
        shots = next(
            ast.literal_eval(st.value)
            for st in ast_data.body
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SHOTS" for t in st.targets)
        )
    # Conservatively reserve all 2,500 candidates of the recorded early P2 design.
    source_ids[prior_p2] = set(map(int, np.random.default_rng(0).choice(GSM8K_TRAIN_ROWS, 2500, replace=False)))
    prior_ids = set().union(*source_ids.values())
    if not all(0 <= i < GSM8K_TRAIN_ROWS for i in prior_ids):
        raise ValueError("Prior GSM8K train ID out of range")
    return source_ids, prior_ids, [q for q, _ in shots]


def prepare(run, train_path, test_path, approval, p4_scorers=None):
    if not approval.is_file() or digest(AMENDMENT) not in approval.read_text():
        raise ValueError("Provide the recorded owner and advisor approval of this amendment SHA-256")
    config = Path("configs/advisor-revision/r3.json")
    if p4_scorers is not None:
        from .r3_p4 import PROPOSAL, SCORERS, validate_scorers

        if digest(PROPOSAL) not in approval.read_text():
            raise ValueError("Provide the recorded owner and advisor approval of the P4 proposal SHA-256")
        validate_scorers(p4_scorers, config)
    from datasets import Dataset

    source_ids, prior_ids, prior_text = prior_exposure()
    runs = Path("runs")
    train, official = Dataset.from_file(str(train_path)), Dataset.from_file(str(test_path))
    if len(train) != GSM8K_TRAIN_ROWS or len(official) != 1319:
        raise ValueError("Unexpected GSM8K main split lengths")
    for split, dataset in (("cal", train), ("test", official), ("dev", train)):
        path = runs / f"study2/small/gsm8k_{split}.jsonl"
        for line in path.open():
            row = json.loads(line)
            i = int(row["id"].split(":")[1])
            if question_hash(row["question"]) != question_hash(dataset[i]["question"]):
                raise ValueError(f"Cached GSM8K disagrees with saved Study 2 ID {row['id']}")
    entries, counts = sample(train, official, prior_ids, prior_text)
    run.mkdir(parents=True)
    sources = [
        *source_ids,
        runs / "study2/small/gsm8k_test.jsonl",
        train_path,
        test_path,
        AMENDMENT,
        FROZEN,
        config,
        MODEL_SPEC,
    ]
    manifest = {
        "seed": FROZEN_SEED,
        "splits": entries,
        "counts": counts,
        "prior_source_id_counts": {str(p): len(ids) for p, ids in source_ids.items()},
        "prior_train_ids": sorted(prior_ids),
        "source_sha256": {str(p): digest(p) for p in sources},
        "config_sha256": digest(config),
        "approval_sha256": digest(approval),
        "draft_revision": model_spec()["revision"],
        "draft_snapshot_sha256": digest(MODEL_SPEC),
        "audit_overlap_counts": {"prior_ids": 0, "prior_question_text": 0, "within_or_across_splits": 0},
    }
    if p4_scorers is not None:
        shutil.copyfile(p4_scorers, run / SCORERS)
        manifest["p4"] = {"proposal_sha256": digest(PROPOSAL), "scorers_sha256": digest(run / SCORERS)}
    (run / "inputs").mkdir()
    for split, records in entries.items():
        inputs = []
        for record in records:
            i = int(record["id"].split(":")[1])
            row = train[i]
            gold = gsm8k_gold(row["answer"])
            if gold is None:
                raise ValueError(f"Unparseable gold for {record['id']}")
            inputs.append({"id": record["id"], "question": row["question"], "gold": gold})
        path = run / "inputs" / f"{split}.json"
        write_json(path, inputs)
        manifest.setdefault("input_sha256", {})[split] = digest(path)
    path = run / "manifest.json"
    write_json(path, manifest)
    write_json(run / "manifest-lock.json", {"sha256": digest(path)})
    return counts
