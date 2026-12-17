import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r1_live", Path(__file__).parents[1] / "scripts" / "r1_live.py")
r1_live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1_live)


def test_paired_live_routing_times_complete_calls_and_resets_fallback():
    events = []
    times = iter([1.0, 2.0, 2.5, 3.0, 4.25, 4.5, 5.0, 7.0])

    def sync():
        events.append("sync")

    def draft(question):
        events.append(("draft", question))
        return "draft", False

    def judge(question, text, truncated):
        events.append(("judge", question, text, truncated))
        return 0.1, "both"

    def reset():
        events.append("reset")

    def teacher(question):
        events.append(("teacher", question))
        return "teacher", False

    result = r1_live.measure_pair("question", 0.5, draft, judge, reset, teacher, sync,
                                  clock=lambda: next(times))
    assert result["cascade_answer"] == "teacher"
    assert result["escalated"] is True
    assert result["draft_s"] == 1.0
    assert result["verify_s"] == 0.5
    assert result["escalation_s"] == 1.25
    assert result["cascade_s"] == 3.5
    assert result["teacher_s"] == 2.0
    assert events == ["sync", ("draft", "question"), "sync", ("judge", "question", "draft", False), "sync",
                      "reset", ("teacher", "question"), "sync", "sync", "reset",
                      ("teacher", "question"), "sync"]


def test_accept_and_missing_score_fail_closed():
    events = []
    def reset():
        events.append("reset")
    def teacher(q):
        events.append("teacher")
        return "teacher", False
    common = dict(question="q", threshold=0.5, draft=lambda q: ("draft", False),
                  reset_teacher=reset, teacher=teacher, synchronize=lambda: None)
    accepted = r1_live.measure_pair(judge=lambda q, a, t: (0.8, "both"), **common)
    assert accepted["cascade_answer"] == "draft" and not accepted["escalated"]
    assert accepted["escalation_s"] is None
    assert events == ["reset", "teacher"]  # baseline only
    events.clear()
    missing = r1_live.measure_pair(judge=lambda q, a, t: (float("-inf"), "neither"), **common)
    assert missing["escalated"] and missing["cascade_answer"] == "teacher"
    assert missing["judge_score"] is None
    with pytest.raises(ValueError):
        r1_live.measure_pair(judge=lambda q, a, t: (float("nan"), "bad"), **common)


def test_smoke_cli_runs_registered_dev_rows_with_warmup_and_resume(tmp_path, monkeypatch, capsys):
    import hashlib
    import json

    import numpy as np

    dev = tmp_path / "raw_dev.npz"
    np.savez(dev, ids=np.arange(1, 11))
    source = tmp_path / "dev.jsonl"
    source.write_text("".join(json.dumps({"id": f"train:{i}", "question": f"q{i}"}) + "\n" for i in range(1, 11)))
    rows = tmp_path / "smoke.jsonl"
    rows.write_text(source.read_text())
    monkeypatch.setattr(r1_live, "DEV_IDS", dev, raising=False)
    monkeypatch.setattr(r1_live, "DEV_SOURCE", source, raising=False)
    test_ids = tmp_path / "raw_test.npz"
    np.savez(test_ids, ids=np.array([3]))
    for name in ("models--Qwen--Qwen2.5-0.5B-Instruct", "models--meta-llama--Llama-3.1-8B-Instruct"):
        snapshot = tmp_path / name / "snapshots" / ("a" * 40)
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text('{}')
    manifest = {name: {"revision": "a" * 40, "files": {"config.json": hashlib.sha256(b"{}").hexdigest()}}
                for name in ("models--Qwen--Qwen2.5-0.5B-Instruct", "models--meta-llama--Llama-3.1-8B-Instruct")}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 456)
    seen = []
    def backend(args):
        return (lambda q: (seen.append(("draft", q)) or "draft", False),
                lambda q, a, t: (1.0, "yes"), lambda: None,
                lambda q: ("teacher", False), lambda: None)
    monkeypatch.setattr(r1_live, "_check_pins", lambda: None)
    monkeypatch.setattr(r1_live, "load_backend", backend, raising=False)
    out = tmp_path / "out.jsonl"
    args = ["--rows", str(rows),
            "--draft-snapshot", str(tmp_path / "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" / ("a" * 40)),
            "--teacher-snapshot", str(tmp_path / "models--meta-llama--Llama-3.1-8B-Instruct/snapshots" / ("a" * 40)),
            "--out", str(out), "--threshold", "0.5", "--warmup", "1",
            "--manifest",
            str(manifest_path),
            "--manifest-sha256",
            hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        ]
    r1_live.main(args)
    summary = json.loads(capsys.readouterr().out)
    assert summary["peak_allocated_bytes"] == 123 and summary["peak_reserved_bytes"] == 456
    assert "q1" not in json.dumps(summary) and "draft_answer" not in summary
    result = [json.loads(line) for line in out.read_text().splitlines()]
    assert [x["id"] for x in result] == [f"train:{i}" for i in range(1, 11)]
    assert all(x["data"]["cascade_answer"] == "draft" for x in result)
    components = {"draft_s", "verify_s", "escalation_s"}
    legacy = [{k: v for k, v in row["data"].items() if k not in components} for row in result]
    legacy_summary = r1_live._summary(result[0]["fingerprint"], legacy)
    assert all(legacy_summary[key] == summary[key] for key in legacy_summary)
    assert set(summary) - set(legacy_summary) == {"draft_elapsed_s", "verify_elapsed_s", "escalation_elapsed_s"}
    assert seen == [("draft", "q1")] + [("draft", f"q{i}") for i in range(1, 11)]
    r1_live.main(args)
    assert json.loads(capsys.readouterr().out) == summary
    assert len(out.read_text().splitlines()) == 10
    assert result[0]["data"]["rows_sha256"] == hashlib.sha256(rows.read_bytes()).hexdigest()
    config = tmp_path / "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" / ("a" * 40) / "config.json"
    config.write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        r1_live.main(args)
    config.write_text("{}")

    missing_out = tmp_path / "missing.jsonl"
    missing_args = args.copy()
    missing_args[missing_args.index("--out") + 1] = str(missing_out)
    monkeypatch.setattr(r1_live, "load_backend", lambda args: (
        lambda q: ("draft", False), lambda q, a, t: (float("-inf"), "neither"),
        lambda: None, lambda q: ("teacher", False), lambda: None))
    r1_live.main(missing_args)
    record = json.loads(missing_out.read_text().splitlines()[0])["data"]
    assert record["judge_score"] is None and record["judge_case"] == "neither"
    assert record["escalated"] and record["cascade_answer"] == "teacher"


def test_smoke_rejects_unregistered_rows_and_unpinned_snapshots(tmp_path, monkeypatch):
    import numpy as np
    np.savez(tmp_path / "dev.npz", ids=np.array([1]))
    (tmp_path / "source.jsonl").write_text('{"id":"train:1","question":"one"}\n')
    (tmp_path / "rows.jsonl").write_text('{"id":"train:2","question":"test"}\n')
    monkeypatch.setattr(r1_live, "DEV_IDS", tmp_path / "dev.npz")
    monkeypatch.setattr(r1_live, "DEV_SOURCE", tmp_path / "source.jsonl")
    args = [
        "--rows", str(tmp_path / "rows.jsonl"), "--draft-snapshot", str(tmp_path),
        "--teacher-snapshot", str(tmp_path), "--out", str(tmp_path / "out"),
        "--threshold", "0", "--manifest", str(tmp_path / "manifest"), "--manifest-sha256", "a" * 64,
    ]
    with pytest.raises(ValueError):
        r1_live.main(args)
    assert not (tmp_path / "out").exists()


def test_refuses_output_that_is_an_input(tmp_path, monkeypatch):
    import numpy as np
    dev = tmp_path / "dev.npz"
    np.savez(dev, ids=np.array([1]))
    source = tmp_path / "dev.jsonl"
    source.write_text('{"id":"train:1","question":"one"}\n')
    rows = tmp_path / "rows.jsonl"
    rows.write_text(source.read_text())
    monkeypatch.setattr(r1_live, "DEV_IDS", dev)
    monkeypatch.setattr(r1_live, "DEV_SOURCE", source)
    args = [
        "--rows", str(rows), "--draft-snapshot", str(tmp_path),
        "--teacher-snapshot", str(tmp_path), "--out", str(source),
        "--threshold", "0", "--manifest", str(tmp_path / "manifest"), "--manifest-sha256", "a" * 64,
    ]
    before = source.read_bytes()
    with pytest.raises(ValueError, match="output"):
        r1_live.main(args)
    assert source.read_bytes() == before


def test_manifest_rejects_revision_or_file_changes(tmp_path):
    import hashlib
    snapshot = tmp_path / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    entry = {"revision": "a" * 40, "files": {"config.json": hashlib.sha256(b"{}").hexdigest()}}
    assert r1_live._snapshot(snapshot, "models--Qwen--Qwen2.5-0.5B-Instruct", entry) == entry
    (snapshot / "extra").write_text("x")
    with pytest.raises(ValueError, match="manifest"):
        r1_live._snapshot(snapshot, "models--Qwen--Qwen2.5-0.5B-Instruct", entry)


def test_external_timeout_kills_child():
    import sys
    import time
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        r1_live._run_with_timeout([sys.executable, "-c", "import time; time.sleep(30)"], 0.2)
    assert time.monotonic() - start < 5


def test_fingerprint_detects_code_environment_and_settings(monkeypatch):
    first = r1_live._fingerprint({"threshold": 0.1})
    assert first != r1_live._fingerprint({"threshold": 0.2})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "changed")
    assert first != r1_live._fingerprint({"threshold": 0.1})


def test_smoke_requires_ten_rows(tmp_path, monkeypatch):
    import numpy as np
    np.savez(tmp_path / "dev.npz", ids=np.array([1]))
    (tmp_path / "source.jsonl").write_text('{"id":"train:1","question":"one"}\n')
    (tmp_path / "rows.jsonl").write_text((tmp_path / "source.jsonl").read_text())
    monkeypatch.setattr(r1_live, "DEV_IDS", tmp_path / "dev.npz")
    monkeypatch.setattr(r1_live, "DEV_SOURCE", tmp_path / "source.jsonl")
    with pytest.raises(ValueError, match="10 to 20"):
        r1_live.main(["--rows", str(tmp_path / "rows.jsonl"), "--draft-snapshot", str(tmp_path / "draft"),
                      "--teacher-snapshot", str(tmp_path / "teacher"), "--out", str(tmp_path / "out"),
                      "--threshold", "0", "--manifest", str(tmp_path / "manifest"), "--manifest-sha256", "a" * 64])


def test_snapshot_alias_output_is_rejected(tmp_path):
    target = tmp_path / "blob"
    target.write_text("weights")
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "weights").symlink_to(target)
    with pytest.raises(ValueError, match="output"):
        r1_live._check_output_alias(target, [snap])
    alias = tmp_path / "alias"
    alias.hardlink_to(target)
    with pytest.raises(ValueError, match="output"):
        r1_live._check_output_alias(alias, [snap])


def test_parent_termination_kills_worker(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time
    marker = tmp_path / "child"
    runner = Path(__file__).parents[1] / "scripts" / "r1_live.py"
    child_code = f"import os,time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    code = ("import importlib.util; "
            f"s=importlib.util.spec_from_file_location('r', {str(runner)!r}); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            f"m._run_with_timeout([{sys.executable!r}, '-c', {child_code!r}], 30)")
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        for _ in range(100):
            if marker.exists():
                break
            time.sleep(0.02)
        assert marker.exists()
        child = int(marker.read_text())
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5)
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_package_origin_must_be_bundled(tmp_path):
    with pytest.raises(ValueError, match="bundled"):
        r1_live._check_package_origin(tmp_path / "installed" / "__init__.py")


def test_summary_aggregates_sanitized_counts_and_finite_timings():
    rows = [dict(escalated=True, judge_score=None, draft_truncated=True, cascade_truncated=False,
                 teacher_truncated=False, cascade_s=2., teacher_s=1., peak_allocated_bytes=10, peak_reserved_bytes=20),
            dict(escalated=False, judge_score=0.5, draft_truncated=False, cascade_truncated=True,
                 teacher_truncated=True, cascade_s=3., teacher_s=4., peak_allocated_bytes=11, peak_reserved_bytes=19)]
    summary = r1_live._summary("fingerprint", rows)
    assert summary["escalated"] == 1 and summary["accepted"] == 1
    assert summary["missing_judge_score"] == 1
    assert summary["draft_truncated"] == summary["cascade_truncated"] == summary["teacher_truncated"] == 1
    assert summary["cascade_elapsed_s"] == 5 and summary["teacher_elapsed_s"] == 5
    rows[0]["cascade_s"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        r1_live._summary("fingerprint", rows)


def test_cuda_initialized_before_reset_and_model_loading(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: calls.append("init"))
    def reset(device):
        assert calls == ["init"]
        calls.append("reset")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    def stop(*args, **kwargs):
        raise RuntimeError("stop before model loading")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", stop)
    with pytest.raises(RuntimeError, match="stop before model loading"):
        r1_live.load_backend(type("Args", (), {"draft_snapshot": "unused"})())
    assert calls == ["init", "reset"]


def test_pinned_packages_reject_mismatch_before_model_load(monkeypatch):
    monkeypatch.setattr(r1_live.importlib.metadata, "version", lambda name: "wrong")
    with pytest.raises(ValueError, match="version"):
        r1_live._check_pins()
