"""Verify complete local HF snapshots against publisher metadata and write an R1 manifest.

This command makes metadata network calls only. It never downloads model files.
Snapshots must contain every repository file, not an allow_patterns subset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

MODELS = (
    ("Qwen/Qwen2.5-0.5B-Instruct", "models--Qwen--Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    (
        "meta-llama/Llama-3.1-8B-Instruct",
        "models--meta-llama--Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
    ),
)


def _path(value):
    if (not isinstance(value, str) or not value or "\\" in value or "\x00" in value
            or any(part in ("", ".", "..") for part in value.split("/"))
            or PurePosixPath(value).is_absolute()):
        raise ValueError(f"invalid repository path: {value!r}")
    return value


def _digest(path, size):
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {size}\0".encode())
    actual_size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual_size += len(block)
            sha.update(block)
            git.update(block)
    if actual_size != size:
        raise ValueError(f"size mismatch: {path}")
    return sha.hexdigest(), git.hexdigest()


def verify_snapshot(api, snapshot, repo_id, cache_name, revision):
    snapshot = Path(snapshot).absolute()
    if (
        snapshot.is_symlink()
        or not snapshot.is_dir()
        or snapshot.name != revision
        or snapshot.parent.name != "snapshots"
        or snapshot.parent.parent.name != cache_name
    ):
        raise ValueError(f"invalid snapshot path: {snapshot}")
    info = api.model_info(repo_id=repo_id, revision=revision)
    if getattr(info, "sha", None) != revision:
        raise ValueError(f"publisher revision mismatch: {repo_id}")
    remote = {}
    for item in api.list_repo_tree(repo_id=repo_id, revision=revision, recursive=True):
        name = _path(getattr(item, "path", None))
        # RepoFolder has tree_id; RepoFile has blob_id, size and lfs.
        if hasattr(item, "tree_id") and not hasattr(item, "blob_id"):
            continue
        size = getattr(item, "size", None)
        blob = getattr(item, "blob_id", None)
        if (
            name in remote
            or type(size) is not int
            or size < 0
            or not isinstance(blob, str)
            or not re.fullmatch(r"[0-9a-f]{40}", blob)
            or not hasattr(item, "lfs")
        ):
            raise ValueError(f"invalid or duplicate publisher metadata: {name}")
        lfs = item.lfs
        if lfs is not None:
            if (not isinstance(lfs, dict) or type(lfs.get("size")) is not int or lfs["size"] != size
                    or not isinstance(lfs.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", lfs["sha256"])):
                raise ValueError(f"invalid LFS metadata: {name}")
        remote[name] = (size, blob, lfs)
    if not remote:
        raise ValueError("publisher file list is empty")
    local = set()
    blobs_path = snapshot.parent.parent / "blobs"
    if blobs_path.is_symlink():
        raise ValueError("blobs directory must not be a symlink")
    blobs = blobs_path.resolve()
    for path in snapshot.rglob("*"):
        if path.is_symlink():
            target = path.resolve()
            if not path.is_file() or blobs not in target.parents:
                raise ValueError(f"invalid snapshot symlink: {path}")
            local.add(str(path.relative_to(snapshot)))
        elif path.is_file():
            local.add(str(path.relative_to(snapshot)))
        elif not path.is_dir():
            raise ValueError(f"unsupported snapshot entry: {path}")
    if local != set(remote):
        missing, extra = sorted(set(remote) - local), sorted(local - set(remote))
        raise ValueError(f"snapshot file list mismatch: missing={missing}, unexpected={extra}")
    files = {}
    for name, (size, blob, lfs) in sorted(remote.items()):
        sha, git = _digest(snapshot / name, size)
        if (lfs is not None and sha != lfs["sha256"]) or (lfs is None and git != blob):
            raise ValueError(f"publisher digest mismatch: {name}")
        files[name] = sha
    return {"revision": revision, "files": files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-snapshot", type=Path, required=True)
    parser.add_argument("--teacher-snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output file outside both model cache directories")
    args = parser.parse_args(argv)
    snapshots = (args.draft_snapshot, args.teacher_snapshot)
    out = args.out.resolve()
    for snapshot in snapshots:
        cache = snapshot.absolute().parent.parent.resolve()
        if out == cache or cache in out.parents:
            raise ValueError("output must be outside both model cache directories")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    from huggingface_hub import HfApi
    api = HfApi()
    result = {name: verify_snapshot(api, snapshot, repo, name, revision)
              for snapshot, (repo, name, revision) in zip(snapshots, MODELS)}
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    # Exclusive creation avoids overwriting or following an existing symlink.
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    except BaseException:
        args.out.unlink(missing_ok=True)
        raise
    print(f"{hashlib.sha256(data).hexdigest()}  {args.out}")


if __name__ == "__main__":
    main()
