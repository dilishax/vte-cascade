import json

import pytest

from vte_cascade.deployment_feasibility import r3
from vte_cascade.deployment_feasibility.r3_sample import question_hash, read_json, sample, write_json
from vte_cascade.providers.api_client import Client, model_dirname


def test_sample_excludes_seen_ids_and_text_and_keeps_one_copy():
    data = [{"question": q} for q in ("Seen", " sEEN ", "Official", "A", "Ａ", "B", "C", "Early example")]
    first, counts = sample(data, [{"question": " official "}], {0}, ["EARLY  EXAMPLE"], 1, 2)
    again, _ = sample(data, [{"question": " official "}], {0}, ["EARLY  EXAMPLE"], 1, 2)
    assert first == again
    assert {r["id"] for rows in first.values() for r in rows} == {"train:3", "train:5", "train:6"}
    assert counts == {
        "excluded_by_id": 1,
        "additional_excluded_by_text": 3,
        "duplicate_rows_in_remaining_pool": 1,
        "eligible": 3,
    }


def build_manifest(run):
    inputs = run / "inputs"
    inputs.mkdir()
    manifest = {"config_sha256": r3.digest(r3.CONFIG), "splits": {}, "input_sha256": {}}
    for split, n, offset in (("cal", 200, 0), ("test", 2000, 200)):
        rows = [
            {"id": f"train:{i}", "question": f"What is 1 plus 1? Exercise {i}", "gold": 2}
            for i in range(offset, offset + n)
        ]
        path = inputs / f"{split}.json"
        write_json(path, rows)
        manifest["input_sha256"][split] = r3.digest(path)
        manifest["splits"][split] = [{"id": r["id"], "question_sha256": question_hash(r["question"])} for r in rows]
    write_json(run / "manifest.json", manifest)
    write_json(run / "manifest-lock.json", {"sha256": r3.digest(run / "manifest.json")})
    return r3.manifest_of(run)


def fake_draft(run, manifest, split):
    outputs = run / "drafts" / split
    outputs.mkdir(parents=True)
    rows = r3.inputs_of(run, manifest, split)
    environment = outputs / "env_C1.json"
    write_json(environment, {"gpu": "test fixture"})
    checkpoint = outputs / "0000.json"
    write_json(
        checkpoint,
        {
            "seconds": len(rows) * 0.5,
            "rows": [{"id": r["id"], "text": "2", "trunc": False} for r in rows],
        },
    )
    write_json(
        outputs / "receipt.json",
        {
            "files": {checkpoint.name: r3.digest(checkpoint)},
            "manifest_sha256": r3.digest(run / "manifest.json"),
            "input_sha256": manifest["input_sha256"][split],
            "environment_sha256": r3.digest(environment),
        },
    )


def test_checkpoint_budget_draft_reuse_and_one_test_evaluation(tmp_path, monkeypatch):
    m = build_manifest(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    calls = []

    def post(client, body, timeout):
        model = body["model"]
        calls.append(body)
        is_verify = body.get("logprobs", False)
        tokens = [{"token": "Yes", "logprob": -0.1}, {"token": "No", "logprob": -2.0}]
        return {
            "model": model,
            "provider": client.config["prices"][model]["provider"],
            "usage": {"prompt_tokens": 20, "completion_tokens": 1 if is_verify else 220, "cost": 0.0},
            "choices": [
                {
                    "message": {"content": "Yes" if is_verify else "2"},
                    "logprobs": {"content": [{"top_logprobs": tokens}]} if is_verify else None,
                }
            ],
        }

    monkeypatch.setattr(Client, "post", post)
    monkeypatch.setattr(r3, "key_budget", lambda *_: (0.10, 0.09))
    with pytest.raises(ValueError, match="CAL prediction"):
        r3.inputs_of(tmp_path, m, "test")
    fake_draft(tmp_path, m, "cal")
    run_cap = 3.5
    with pytest.raises(ValueError, match="same R3 spending limit"):
        r3.collect(tmp_path, m, "cal", run_cap)
    assert not calls

    monkeypatch.setattr(r3, "key_budget", lambda *_: (run_cap, run_cap))
    original_run = Client.run
    monkeypatch.setattr(Client, "run", lambda client, jobs: original_run(client, jobs[:1]))
    r3.collect(tmp_path, m, "cal", run_cap)
    first_teacher = read_json(r3.CONFIG)["models"]["L1"]["id"]
    path = tmp_path / "api" / model_dirname(first_teacher) / "gsm8k_cal_G.jsonl"
    with path.open("ab") as f:
        f.write(b'{"interrupted"')
    monkeypatch.setattr(Client, "run", original_run)
    r3.collect(tmp_path, m, "cal", run_cap)
    r3.collect(tmp_path, m, "cal", run_cap)
    assert len(calls) == 2000
    assert path.with_suffix(".interrupted").exists()
    assert all(b["messages"][1]["content"] == "2" for b in calls if b.get("logprobs"))
    assert all(b["provider"]["allow_fallbacks"] is False for b in calls)
    assert not (tmp_path / "predictions.json").exists()
    r3.calibrate(tmp_path, m)
    locked = r3.digest(tmp_path / "predictions.json")
    fake_draft(tmp_path, m, "test")

    # Write the TEST fixture via the same client and request builders, without
    # fsync for each synthetic response.
    monkeypatch.setattr("vte_cascade.providers.api_client.os.fsync", lambda _: None)
    r3.collect(tmp_path, m, "test", run_cap)
    assert len(calls) == 22000
    # Force one teacher to lose on TEST at the locked CAL threshold.
    path = tmp_path / "api" / model_dirname(first_teacher) / "gsm8k_test_G.jsonl"
    records = [json.loads(line) for line in path.open()]
    for record in records:
        record["usage"]["completion_tokens"] = 1
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = r3.evaluate(tmp_path, m)
    assert not report["registered_sign_and_margin_pass"]
    assert report["fidelity_pass"]
    assert not report["all_frozen_criteria_met"]
    assert not report["teachers"]["L1"]["margin_pass"]
    assert not report["teachers"]["L1"]["comparison"]["sign_agreement"]
    assert all(report["teachers"][k]["margin_pass"] for k in ("L2", "L3", "L4", "L5"))
    assert r3.digest(tmp_path / "predictions.json") == locked
    monkeypatch.setattr(r3, "settings_for", lambda *args: pytest.fail("Test evaluation repeated"))
    assert r3.evaluate(tmp_path, m) == report
    with path.open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Changed run artifact"):
        r3.verify(tmp_path, m)


def test_collection_rejects_a_run_cap_below_reserved_cost(tmp_path, monkeypatch):
    m = build_manifest(tmp_path)
    fake_draft(tmp_path, m, "cal")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(r3, "key_budget", lambda *_: (0.001, 0.001))
    monkeypatch.setattr(Client, "post", lambda *_: pytest.fail("Budget cap allowed a request"))
    with pytest.raises(RuntimeError, match="cap reached=True"):
        r3.collect(tmp_path, m, "cal", 0.001)


def test_prepare_checks_amendment_approval_before_opening_dataset(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="owner and advisor approval"):
        r3.prepare(tmp_path / "run", missing, missing, missing)
    assert not (tmp_path / "run").exists()
