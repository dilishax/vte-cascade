from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vte_cascade.deployment_feasibility import r3, r3_p4, r3_sample
from vte_cascade.deployment_feasibility.r3_sample import read_json, write_json


def p4_manifest(run):
    labels = r3.read_json(r3.CONFIG)["models"]
    artifact = {
        "config_sha256": r3.digest(r3.CONFIG),
        "projection": {"k": 32, "mean": [0.0] * r3_p4.WIDTH, "components": np.eye(32, r3_p4.WIDTH).tolist()},
        "teachers": {
            label: {"model": model["id"], "scorer": {"coef": [1.0] + [0.0] * 31, "intercept": 0.0}}
            for label, model in labels.items()
        },
    }
    write_json(run / r3_p4.SCORERS, artifact)
    manifest = {
        "splits": {},
        "input_sha256": {},
        "p4": {"scorers_sha256": r3.digest(run / r3_p4.SCORERS), "proposal_sha256": "fixture"},
    }
    (run / "inputs").mkdir()
    for split, offset in (("cal", 0), ("test", 100)):
        rows = [{"id": f"train:{i}", "question": f"synthetic {i}", "gold": 2} for i in range(offset, offset + 50)]
        path = run / "inputs" / f"{split}.json"
        write_json(path, rows)
        manifest["input_sha256"][split] = r3.digest(path)
        manifest["splits"][split] = [{"id": r["id"], "question_sha256": r3.question_hash(r["question"])} for r in rows]
    write_json(run / "manifest.json", manifest)
    return manifest


def fake_pipeline(monkeypatch, fail_on=None):
    torch = pytest.importorskip("torch")

    from vte_cascade.api_cost import local_stage
    from vte_cascade.core import verifier

    greedy, hidden = [], []

    class FixturePipeline:
        def __init__(self, cfg):
            self.cfg = cfg
            self.mod = None
            self.tok = SimpleNamespace(decode=lambda *_args, **_kwargs: "2")
            self.stop_ids = {1}
            self.run = SimpleNamespace(log=lambda _: None)
            self.prompt_ids = lambda prompt: [int(prompt.split("synthetic ", 1)[1].split()[0])]

        def load_model(self):
            write_json(Path(self.cfg.out_dir) / "env_C1.json", {"gpu": "fixture"})

        def timed_seconds(self, fn):
            value = fn()
            return value, 2.0 if isinstance(value[0], np.ndarray) else 7.0

    def generate(_tok, _mod, prompts, size, *_):
        greedy.append(prompts[0][0])
        return [([2], [], False) for _ in prompts], size

    def features(_mod, prompts, size, _log):
        p = prompts[0][0]
        hidden.append(p)
        if fail_on == p:
            raise RuntimeError("interrupted P4")
        vectors = np.zeros((len(prompts), r3_p4.WIDTH), dtype=np.float32)
        vectors[:, 0] = [x[0] for x in prompts]
        return vectors, size

    monkeypatch.setattr(local_stage, "ApiCostLocalPipeline", FixturePipeline)
    monkeypatch.setattr(local_stage, "generate_batched", generate)
    monkeypatch.setattr(verifier, "hidden_mean_batch", features)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=24 * 1024**3))
    monkeypatch.setattr(r3, "task_prompt", lambda _ds, q: q)
    monkeypatch.setattr(r3, "BATCH", 25)
    return greedy, hidden


def test_p4_draft_resume_and_integrity(tmp_path, monkeypatch):
    m = p4_manifest(tmp_path)
    greedy, hidden = fake_pipeline(monkeypatch, fail_on=25)
    with pytest.raises(RuntimeError, match="interrupted P4"):
        r3.draft(tmp_path, m, "cal")
    assert greedy == hidden == [0, 25]
    dest = tmp_path / "drafts/cal"
    assert not (dest / "receipt.json").exists()
    assert (dest / "0025.json").exists()
    first = r3.digest(dest / "p4_0000.npz")
    greedy, hidden = fake_pipeline(monkeypatch)
    r3.draft(tmp_path, m, "cal")
    r3.draft(tmp_path, m, "cal")
    assert greedy == [] and hidden == [25]
    assert r3.digest(dest / "p4_0000.npz") == first
    vectors, seconds = r3_p4.read_features(tmp_path, m, "cal", r3.BATCH)
    assert vectors[:, 0].tolist() == list(range(50))
    assert seconds == 4
    assert r3.draft_rows(tmp_path, m, "cal")[1] == 14
    with pytest.raises(ValueError, match="IDs or feature shape"):
        r3_p4.read_batch(dest / "p4_0000.json", ["wrong-id"], m["input_sha256"]["cal"])
    with (dest / "p4_0000.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="P4 checkpoint hash mismatch"):
        r3.draft(tmp_path, m, "cal")


def test_secondary_approval_required_before_sampling(tmp_path, monkeypatch):
    amendment = tmp_path / "amendment.md"
    proposal = tmp_path / "proposal.md"
    amendment.write_text("# fixture amendment\n")
    proposal.write_text("# fixture proposal\n")
    monkeypatch.setattr(r3_sample, "AMENDMENT", amendment)
    monkeypatch.setattr(r3_p4, "PROPOSAL", proposal)
    approval = tmp_path / "approval.txt"
    approval.write_text(r3.digest(amendment))
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="approval of the P4 proposal"):
        r3.prepare(tmp_path / "run", missing, missing, approval, missing)


def test_p4_cal_lock_and_one_paired_test_evaluation(tmp_path, monkeypatch):
    m = p4_manifest(tmp_path)
    fake_pipeline(monkeypatch)
    access = []

    def settings(run, manifest, split):
        access.append(split)
        rows, _ = r3.draft_rows(run, manifest, split)
        n = len(rows)
        setting = {
            "n": n,
            "D": np.zeros(n),
            "Zs": np.ones(n, bool),
            "Zl": np.ones(n, bool),
            "score": np.ones(n),
            "cost": {"small": np.full(n, 1.0), "large": np.full(n, 4.0), "verify": np.full(n, 2.0)},
            **{k: np.zeros(n) for k in ("small_unparsed", "large_unparsed")},
            **{k: 0 for k in ("missing_v5", "small_truncated", "large_truncated")},
        }
        receipt = f"drafts/{split}/receipt.json"
        return (
            {label: setting | {"model": model["id"]} for label, model in read_json(r3.CONFIG)["models"].items()},
            {receipt: r3.digest(run / receipt)},
        )

    monkeypatch.setattr(r3, "settings_for", settings)
    with pytest.raises(ValueError, match="CAL prediction"):
        r3.draft(tmp_path, m, "test")
    r3.draft(tmp_path, m, "cal")
    r3.calibrate(tmp_path, m)
    assert access == ["cal"]
    locked = r3.prediction_lock(tmp_path)
    assert set(locked["p4"]["thresholds"]) == set(locked["teachers"])
    assert all(score == 0.5 for score in locked["p4"]["thresholds"].values())
    path = tmp_path / "predictions.json"
    lock = tmp_path / "prediction-lock.json"
    broken = locked | {"p4": locked["p4"] | {"thresholds": {}}}
    write_json(path, broken)
    write_json(lock, {"sha256": r3.digest(path)})
    with pytest.raises(ValueError, match="locked P4 CAL thresholds"):
        r3.draft(tmp_path, m, "test")
    write_json(path, locked)
    write_json(lock, {"sha256": r3.digest(path)})
    r3.draft(tmp_path, m, "test")
    report = r3.evaluate(tmp_path, m)
    assert report["all_frozen_criteria_met"]
    assert report["p4_test_router_gpu_seconds"] == 4
    for value in report["teachers"].values():
        p4 = value["p4"]
        assert p4["both_meet_fidelity_target"]
        assert p4["p4_minus_vte_usd_per_query"] == pytest.approx(-2 + 4 * 0.09 / 3600 / 50)
        assert p4["p4_minus_vte_usd_per_query_ci95"][1] < 0
    summary = r3.report_text(report)
    assert sum(line.startswith("|") for line in summary.splitlines()) == 7
    assert "no rival-win margin" in summary
    assert r3.evaluate(tmp_path, m) == report
    assert access == ["cal", "test"]
    scorer_file = tmp_path / r3_p4.SCORERS
    scorer_file.write_text(scorer_file.read_text() + "\n")
    with pytest.raises(ValueError, match="Changed run artifact"):
        r3.verify(tmp_path, m)
