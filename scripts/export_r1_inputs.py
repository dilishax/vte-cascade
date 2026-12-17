"""Export retrospective R1 GSM8K inputs, with TEST behind a frozen-policy hash guard.

Example: python scripts/export_r1_inputs.py devcal --study1 runs/study1/round2
    --study2 runs/study2/small --out /tmp/r1-inputs
Then: python scripts/export_r1_inputs.py test --study1 runs/study1/round2
    --study2 runs/study2/small --out /tmp/r1-inputs --policy /path/policy.json
    --policy-hash-file /path/policy.sha256
The hash file contains the 64-character SHA-256 of the exact policy bytes. It must
be frozen externally before TEST; a hash alone does not prove when it was frozen.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from vte_cascade.deployment_feasibility.r1_plan import CAL_SIZE, DEV_GATE_SLICE, TEST_SIZE  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_id(value):
    if isinstance(value, str):
        if not re.fullmatch(r"train:(0|[1-9][0-9]*)", value):
            raise ValueError(f"invalid GSM8K train id: {value!r}")
        return int(value[6:])
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0:
        return int(value)
    raise ValueError(f"invalid GSM8K train id: {value!r}")


def read_raw(path, n):
    with np.load(path, allow_pickle=False) as raw:
        ids = [canonical_id(x) for x in raw["ids"]]
        gold = raw["gold"]
        if gold.ndim != 1 or len(ids) != len(gold) or len(ids) < n:
            raise ValueError(f"invalid or short raw split: {path}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids in {path}")
        gold = [float(x) for x in gold[:n]]
    if not all(math.isfinite(x) for x in gold):
        raise ValueError(f"non-finite gold in {path}")
    return ids, gold


def source_rows(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        idx = canonical_id(row["id"])
        if idx in result:
            raise ValueError(f"duplicate source id {idx} in {path}")
        result[idx] = row
    return result


def select(ids, gold, rows):
    questions, answers = [], []
    for idx, expected in zip(ids, gold):
        if idx not in rows:
            raise ValueError(f"missing source id {idx}")
        row = rows[idx]
        q = row["question"]
        if not isinstance(q, str) or not q.strip():
            raise ValueError(f"invalid question for {idx}")
        if isinstance(row["gold"], bool) or not isinstance(row["gold"], (int, float)) or row["gold"] != expected:
            raise ValueError(f"gold mismatch for {idx}")
        questions.append({"id": f"train:{idx}", "question": q, "question_sha256": sha(q.encode("utf-8"))})
        answers.append({"id": f"train:{idx}", "gold": expected})
    return questions, answers


def check_unique(sets):
    for key in ("id", "question_sha256"):
        values = [row[key] for rows in sets for row in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"duplicate {key} across selected splits")


def encode_rows(rows):
    return b"".join(
        (json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode() for r in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("devcal", "test"))
    parser.add_argument("--study1", type=Path, required=True)
    parser.add_argument("--study2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-hash-file", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    forbidden = (REPO / "runs", args.study1.resolve(), args.study2.resolve())
    if any(out == p or out.is_relative_to(p) for p in forbidden):
        raise ValueError("output cannot be inside runs or source folders")
    target = out / args.stage
    if target.exists():
        raise ValueError(f"stage already exists; refusing to overwrite: {target}")

    policy_hash = None
    if args.stage == "test":
        if args.policy is None or args.policy_hash_file is None:
            raise ValueError("test requires --policy and --policy-hash-file")
        test_sources = (args.study1 / "raw_test.npz", args.study1 / "texts_test.jsonl")

        def reject_test_alias(path):
            path = Path(path)
            for test_source in test_sources:
                if path.resolve() == test_source.resolve() or (
                    path.exists() and test_source.exists() and os.path.samefile(path, test_source)
                ):
                    raise ValueError("policy or dependency cannot alias a TEST source")

        reject_test_alias(args.policy)
        reject_test_alias(args.policy_hash_file)
        expected = args.policy_hash_file.read_text(encoding="ascii").strip()
        policy_bytes = args.policy.read_bytes()
        policy_hash = sha(policy_bytes)
        if not re.fullmatch(r"[0-9a-f]{64}", expected) or policy_hash != expected:
            raise ValueError("policy hash mismatch or invalid policy hash file")
        payload = json.loads(policy_bytes)
        if (
            not isinstance(payload, dict)
            or set(payload) != {"policy", "dependencies"}
            or not isinstance(payload["dependencies"], dict)
        ):
            raise ValueError("invalid frozen policy")
        for path, digest in payload["dependencies"].items():
            reject_test_alias(path)
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or sha(Path(path).read_bytes()) != digest:
                raise ValueError("policy dependency hash mismatch")

    data, source_hashes, full_ids = {}, {}, {}
    for split, n in (("dev", 100), ("cal", CAL_SIZE)) if args.stage == "devcal" else (("test", TEST_SIZE),):
        raw = args.study1 / f"raw_{split}.npz"
        source = (args.study1 / "texts_test.jsonl") if split == "test" else (args.study2 / f"gsm8k_{split}.jsonl")
        ids, gold = read_raw(raw, n)
        full_ids[split] = ids
        data[split] = select(ids[:n], gold, source_rows(source))
        source_hashes[str(raw.resolve())] = sha(raw.read_bytes())
        source_hashes[str(source.resolve())] = sha(source.read_bytes())
    if args.stage == "devcal":
        if set(full_ids["dev"]) & set(full_ids["cal"]):
            raise ValueError("overlap between raw DEV and CAL ids")
        check_unique([data["dev"][0], data["cal"][0]])
        data["smoke"] = (data["dev"][0][:20], data["dev"][1][:20])
        data["pilot"] = (data["dev"][0][DEV_GATE_SLICE], None)
    else:
        prior = out / "devcal"
        manifest = json.loads((prior / "manifest.json").read_text())
        previous = []
        for split in ("dev", "cal"):
            name = f"{split}.jsonl"
            content = (prior / name).read_bytes()
            if sha(content) != manifest["files"][name]:
                raise ValueError("DEV/CAL manifest hash mismatch")
            previous.append([json.loads(line) for line in content.splitlines()])
        check_unique(previous + [data["test"][0]])
        data["timing"] = (data["test"][0][:40], data["test"][1][:40])

    files = {}
    for split, (questions, gold) in data.items():
        files[f"{split}.jsonl"] = encode_rows(questions)
        if gold is not None:
            files[f"{split}.gold.jsonl"] = encode_rows(gold)
    manifest = {
        "retrospective": True,
        "selection": "registered Study 1 raw split order; R1 pilot DEV positions 31–80; CAL first 100; TEST first 240",
        "counts": {name: len(value[0]) for name, value in data.items()},
        "source_sha256": source_hashes,
        "policy_sha256": policy_hash,
        "files": {name: sha(content) for name, content in sorted(files.items())},
    }
    target.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (target / name).write_bytes(content)
    (target / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
