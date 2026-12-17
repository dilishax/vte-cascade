import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/r1_snapshot_manifest.py"
spec = importlib.util.spec_from_file_location("r1_snapshot_manifest", PATH)
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeApi:
    def __init__(self, revision, items):
        self.revision, self.items = revision, items
        self.calls = []

    def model_info(self, **kwargs):
        self.calls.append(("info", kwargs))
        return SimpleNamespace(sha=self.revision)

    def list_repo_tree(self, **kwargs):
        self.calls.append(("tree", kwargs))
        return iter(self.items)


@pytest.fixture
def setup_snapshot(tmp_path):
    repo, name, revision = manifest.MODELS[0]
    snapshot = tmp_path / name / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_bytes(b"{}")
    (snapshot / "weights").write_bytes(b"weights")
    items = [SimpleNamespace(path="config.json", size=2, blob_id=git_blob(b"{}"), lfs=None),
             SimpleNamespace(path="weights", size=7, blob_id="a" * 40,
                             lfs={"size": 7, "sha256": hashlib.sha256(b"weights").hexdigest()})]
    api = FakeApi(revision, items)
    return snapshot, api, repo, name, revision


def run(setup_snapshot):
    snapshot, api, repo, name, revision = setup_snapshot
    return manifest.verify_snapshot(api, snapshot, repo, name, revision)


def test_success_and_exact_revision(setup_snapshot):
    snapshot, api, repo, _, revision = setup_snapshot
    result = run(setup_snapshot)
    assert result == {"revision": revision, "files": {"config.json": hashlib.sha256(b"{}").hexdigest(),
                                                       "weights": hashlib.sha256(b"weights").hexdigest()}}
    assert api.calls == [("info", {"repo_id": repo, "revision": revision}),
                         ("tree", {"repo_id": repo, "revision": revision, "recursive": True})]


@pytest.mark.parametrize(
    "change", ["lfs", "git", "size", "revision", "traversal", "missing", "extra", "empty", "metadata"]
)
def test_fail_closed(setup_snapshot, change):
    snapshot, api, _, _, _ = setup_snapshot
    if change == "lfs":
        api.items[1].lfs["sha256"] = "0" * 64
    elif change == "git":
        api.items[0].blob_id = "0" * 40
    elif change == "size":
        api.items[0].size = 3
    elif change == "revision":
        api.revision = "0" * 40
    elif change == "traversal":
        api.items[0].path = "../config.json"
    elif change == "missing":
        (snapshot / "weights").unlink()
    elif change == "extra":
        (snapshot / "extra").write_bytes(b"")
    elif change == "empty":
        api.items.clear()
    else:
        api.items[1].lfs = {}
    with pytest.raises(ValueError):
        run(setup_snapshot)


def test_snapshot_symlink_boundaries(setup_snapshot, tmp_path):
    snapshot, _, _, _, _ = setup_snapshot
    config = snapshot / "config.json"
    config.unlink()
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir()
    blob = blobs / "blob"
    blob.write_bytes(b"{}")
    config.symlink_to(blob)
    run(setup_snapshot)
    config.unlink()
    outside = tmp_path / "outside"
    outside.write_bytes(b"{}")
    config.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        run(setup_snapshot)
    config.unlink()
    config.write_bytes(b"{}")
    (snapshot / "dirlink").symlink_to(blobs, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        run(setup_snapshot)
    (snapshot / "dirlink").unlink()
    moved = tmp_path / "moved"
    snapshot.rename(moved)
    snapshot.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="snapshot path"):
        run(setup_snapshot)


def test_cli_emits_r1_schema_and_protects_outputs(tmp_path, monkeypatch, capsys):
    snapshots = []
    items = {}
    for repo, name, revision in manifest.MODELS:
        snapshot = tmp_path / name / "snapshots" / revision
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_bytes(b"{}")
        snapshots.append(snapshot)
        items[repo] = revision
    class Api:
        def model_info(self, repo_id, revision):
            assert revision == items[repo_id]
            return SimpleNamespace(sha=revision)
        def list_repo_tree(self, repo_id, revision, recursive):
            assert revision == items[repo_id] and recursive
            return [SimpleNamespace(path="config.json", size=2, blob_id=git_blob(b"{}"), lfs=None)]
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Api))
    out = tmp_path / "manifest.json"
    args = ["--draft-snapshot", str(snapshots[0]), "--teacher-snapshot", str(snapshots[1]), "--out", str(out)]
    manifest.main(args)
    data = out.read_bytes()
    assert hashlib.sha256(data).hexdigest() in capsys.readouterr().out
    assert set(json.loads(data)) == {item[1] for item in manifest.MODELS}
    with pytest.raises(FileExistsError):
        manifest.main(args)
    assert out.read_bytes() == data
    with pytest.raises(ValueError, match="outside"):
        manifest.main(args[:-1] + [str(snapshots[0] / "manifest.json")])
