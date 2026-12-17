import json

import pytest

from vte_cascade.deployment_feasibility.r1_stages import StageWriter, freeze_policy, open_test


def test_resume_and_recover_only_incomplete_final_line(tmp_path):
    path = tmp_path / "stage.jsonl"
    writer = StageWriter(path, "fingerprint", "cal", ["a", "b"])
    writer.append("a", {"answer": 1})
    with path.open("ab") as f:
        f.write(b'{"fingerprint":"finger')
    resumed = StageWriter(path, "fingerprint", "cal", ["a", "b"])
    assert resumed.completed == {"a"}
    resumed.append("b", {"answer": 2})
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == ["a", "b"]


def test_mismatches_and_duplicate_ids_never_recover(tmp_path):
    path = tmp_path / "stage.jsonl"
    with pytest.raises(ValueError):
        StageWriter(path, "fp", "cal", ["a", "a"])
    writer = StageWriter(path, "fp", "cal", ["a"])
    writer.append("a", {"x": 1})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        writer.append("a", {"x": 1})
    with pytest.raises(ValueError):
        StageWriter(path, "other", "cal", ["a"])
    with pytest.raises(ValueError):
        StageWriter(path, "fp", "test", ["a"])
    with pytest.raises(ValueError):
        StageWriter(path, "fp", "cal", ["b"])
    assert path.read_bytes() == original
    path.write_bytes(original + original)
    with pytest.raises(ValueError):
        StageWriter(path, "fp", "cal", ["a"])


def test_corrupt_complete_line_and_valid_conflicting_final_line_are_not_removed(tmp_path):
    path = tmp_path / "stage.jsonl"
    for content in (b'not json\n', b'{"fingerprint":"other","stage":"cal","id":"a","data":{}}'):
        path.write_bytes(content)
        with pytest.raises(ValueError):
            StageWriter(path, "fp", "cal", ["a"])
        assert path.read_bytes() == content


def test_complete_unterminated_row_is_resumed_not_discarded(tmp_path):
    path = tmp_path / "stage.jsonl"
    record = {"fingerprint": "fp", "stage": "cal", "id": "a", "data": {"x": 1}}
    path.write_text(json.dumps(record))
    writer = StageWriter(path, "fp", "cal", ["a", "b"])
    assert writer.completed == {"a"}
    writer.append("b", {})
    assert len(path.read_text().splitlines()) == 2


def test_policy_guard_checks_hash_and_dependencies_before_opening_test(tmp_path):
    test = tmp_path / "test.jsonl"
    dependency = tmp_path / "cal.jsonl"
    policy = tmp_path / "policy.json"
    dependency.write_text("calibration")
    test.write_text("test data")
    with pytest.raises(ValueError):
        open_test(test, policy, None)
    digest = freeze_policy(policy, {"threshold": 0.1}, [dependency], protected_inputs=[test])
    with open_test(test, policy, digest) as f:
        assert f.read() == "test data"
    with pytest.raises(ValueError):
        freeze_policy(policy, {"threshold": 0.2}, [dependency], protected_inputs=[test])
    dependency.write_text("changed")
    with pytest.raises(ValueError):
        open_test(test, policy, digest)
    dependency.write_text("calibration")
    policy.write_text("tampered")
    with pytest.raises(ValueError):
        open_test(test, policy, digest)


def test_policy_is_deterministic_and_wrong_hash_never_opens_test(tmp_path, monkeypatch):
    dep = tmp_path / "dep"
    dep.write_text("same")
    p1, p2 = tmp_path / "one", tmp_path / "two"
    assert freeze_policy(p1, {"b": 2, "a": 1}, [dep], protected_inputs=[]) == freeze_policy(
        p2, {"a": 1, "b": 2}, [dep], protected_inputs=[]
    )
    test = tmp_path / "test"
    original_open = type(test).open
    def checked_open(path, *args, **kwargs):
        assert path != test, "TEST input was opened"
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(type(test), "open", checked_open)
    with pytest.raises(ValueError):
        open_test(test, p1, "0" * 64)
    with pytest.raises(ValueError):
        open_test(test, p1, None)
    with pytest.raises(ValueError):
        open_test(test, test, "0" * 64)


def test_freeze_rejects_protected_inputs_before_hashing(tmp_path, monkeypatch):
    protected = tmp_path / "test"
    protected.write_text("secret")
    alias = tmp_path / "alias"
    alias.hardlink_to(protected)
    safe = tmp_path / "safe"
    safe.write_text("safe")
    policy = tmp_path / "policy"
    original_open = type(protected).open

    def checked_open(path, *args, **kwargs):
        assert path not in (protected, alias, safe, policy), "input was opened before validation"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(type(protected), "open", checked_open)
    for destination, dependencies in ((policy, [safe, protected]), (policy, [safe, alias]), (alias, [safe])):
        with pytest.raises(ValueError):
            freeze_policy(destination, {}, dependencies, protected_inputs=[protected])


def test_test_input_cannot_be_a_policy_dependency(tmp_path, monkeypatch):
    test = tmp_path / "test"
    test.write_text("secret")
    policy = tmp_path / "policy"
    digest = freeze_policy(policy, {}, [test], protected_inputs=[])
    original_open = type(test).open

    def checked_open(path, *args, **kwargs):
        assert path != test, "TEST input was opened"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(type(test), "open", checked_open)
    with pytest.raises(ValueError):
        open_test(test, policy, digest)
