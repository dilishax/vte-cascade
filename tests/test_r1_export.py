import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_r1_inputs.py"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def sources(tmp_path):
    study1 = tmp_path / "study1"
    study2 = tmp_path / "study2"
    study1.mkdir()
    study2.mkdir()
    for split, start, size in (("dev", 0, 100), ("cal", 100, 200), ("test", 300, 240)):
        ids = np.arange(start, start + size)
        np.savez(study1 / f"raw_{split}.npz", ids=ids, gold=ids.astype(float))
        rows = [{"id": int(i), "question": f"question {i}", "gold": float(i)} for i in ids]
        if split == "test":
            path = study1 / "texts_test.jsonl"
        else:
            path = study2 / f"gsm8k_{split}.jsonl"
            for row in rows:
                row["id"] = f"train:{row['id']}"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return study1, study2


def run(sources, out, stage, *extra):
    return subprocess.run([str(Path(__import__('sys').executable)), str(SCRIPT), stage,
                           "--study1", str(sources[0]), "--study2", str(sources[1]),
                           "--out", str(out), *map(str, extra)], capture_output=True, text=True)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_devcal_subsets_and_separate_gold_without_opening_test(sources, tmp_path):
    (sources[0] / "raw_test.npz").unlink()
    (sources[0] / "texts_test.jsonl").unlink()
    out = tmp_path / "out"
    result = run(sources, out, "devcal")
    assert result.returncode == 0, result.stderr
    for name, n in (("dev", 100), ("cal", 100), ("smoke", 20)):
        q = rows(out / "devcal" / f"{name}.jsonl")
        g = rows(out / "devcal" / f"{name}.gold.jsonl")
        assert len(q) == len(g) == n
        assert all(set(x) == {"id", "question", "question_sha256"} for x in q)
        assert all(set(x) == {"id", "gold"} for x in g)
        assert [x["id"] for x in q] == [x["id"] for x in g]
        assert all(x["question_sha256"] == digest(x["question"].encode()) for x in q)
    assert rows(out / "devcal" / "smoke.jsonl") == rows(out / "devcal" / "dev.jsonl")[:20]
    assert rows(out / "devcal" / "pilot.jsonl") == rows(out / "devcal" / "dev.jsonl")[30:80]
    assert not (out / "devcal" / "pilot.gold.jsonl").exists()
    second = tmp_path / "out2"
    assert run(sources, second, "devcal").returncode == 0
    assert {p.name: p.read_bytes() for p in (out / "devcal").iterdir()} == {
        p.name: p.read_bytes() for p in (second / "devcal").iterdir()
    }
    manifest = json.loads((out / "devcal" / "manifest.json").read_text())
    assert manifest["retrospective"] is True
    for name, sha in manifest["files"].items():
        assert digest((out / "devcal" / name).read_bytes()) == sha


def test_test_stage_requires_valid_policy_hash_before_test_open(sources, tmp_path):
    out = tmp_path / "out"
    policy = tmp_path / "policy.json"
    policy.write_text('{"threshold":0.5}\n')
    policy_hash = tmp_path / "policy.sha256"
    policy_hash.write_text("0" * 64 + "\n")
    # The missing test source must not be accessed on a failed guard.
    (sources[0] / "raw_test.npz").unlink()
    denied = run(sources, out, "test", "--policy", policy, "--policy-hash-file", policy_hash)
    assert denied.returncode != 0
    assert "policy" in denied.stderr.lower()
    assert not (out / "test").exists()


def test_test_and_timing_require_matching_policy(sources, tmp_path):
    out = tmp_path / "out"
    policy = tmp_path / "policy.json"
    dependency = tmp_path / "calibration.json"
    dependency.write_text('calibration')
    policy.write_text(
        json.dumps({"policy": {"threshold": 0.5}, "dependencies": {str(dependency): digest(dependency.read_bytes())}})
    )
    h = tmp_path / "policy.sha256"
    h.write_text(digest(policy.read_bytes()) + "\n")
    assert run(sources, out, "devcal").returncode == 0
    result = run(sources, out, "test", "--policy", policy, "--policy-hash-file", h)
    assert result.returncode == 0, result.stderr
    test = rows(out / "test" / "test.jsonl")
    assert len(test) == 240
    assert rows(out / "test" / "timing.jsonl") == test[:40]
    manifest = json.loads((out / "test" / "manifest.json").read_text())
    assert manifest["policy_sha256"] == digest(policy.read_bytes())


@pytest.mark.parametrize("fault", ["duplicate_id", "duplicate_question", "missing_id", "gold_mismatch"])
def test_reject_bad_inputs(sources, tmp_path, fault):
    path = sources[1] / "gsm8k_dev.jsonl"
    data = rows(path)
    if fault == "duplicate_id":
        data[1]["id"] = data[0]["id"]
    elif fault == "duplicate_question":
        data[1]["question"] = data[0]["question"]
    elif fault == "missing_id":
        data[0]["id"] = "train:9999"
    else:
        data[0]["gold"] = -1
    path.write_text("".join(json.dumps(row) + "\n" for row in data))
    result = run(sources, tmp_path / "out", "devcal")
    assert result.returncode != 0


@pytest.mark.parametrize(
    "fault",
    ["arbitrary", "dependency_mismatch", "dependency_test_alias", "policy_test_alias", "hash_test_alias"],
)
def test_policy_rejects_invalid_or_test_alias_before_read(sources, tmp_path, fault):
    out = tmp_path / "out"
    assert run(sources, out, "devcal").returncode == 0
    test_file = sources[0] / "raw_test.npz"
    # A forbidden source that would raise an unmistakable error if opened.
    test_file.write_bytes(b"TEST_SENTINEL")
    dependency = tmp_path / "dependency"
    dependency.write_text("valid")
    policy = tmp_path / "policy"
    hash_file = tmp_path / "policy.sha256"
    deps = {str(dependency): digest(dependency.read_bytes())}
    if fault == "dependency_mismatch":
        deps[str(dependency)] = "0" * 64
    elif fault == "dependency_test_alias":
        alias = tmp_path / "test-alias"
        alias.hardlink_to(test_file)
        deps = {str(alias): digest(b"TEST_SENTINEL")}
    payload = {"policy": {"threshold": 0.5}, "dependencies": deps}
    policy.write_text(json.dumps(payload) if fault != "arbitrary" else '{"threshold": 0.5}')
    hash_file.write_text(digest(policy.read_bytes()))
    if fault == "policy_test_alias":
        policy.unlink()
        policy.hardlink_to(test_file)
    if fault == "hash_test_alias":
        hash_file.unlink()
        hash_file.hardlink_to(test_file)
    result = run(sources, out, "test", "--policy", policy, "--policy-hash-file", hash_file)
    assert result.returncode != 0
    assert "policy" in result.stderr.lower() or "dependency" in result.stderr.lower()
    assert "pickle" not in result.stderr.lower()
    assert not (out / "test").exists()
