"""Fresh-server checks, exact Qwen snapshot download, and a synthetic CUDA run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from vte_cascade.deployment_feasibility.r3_runtime import model_spec


def verify_file(path, expected):
    size = path.stat().st_size
    if size != expected["size"]:
        raise ValueError(f"Model file size mismatch: {path.name}")
    with path.open("rb") as stream:
        if "sha256" in expected:
            valid = hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]
        else:
            header = f"blob {size}\0".encode()
            valid = hashlib.sha1(header + stream.read()).hexdigest() == expected["git_blob"]
    if not valid:
        raise ValueError(f"Model file checksum mismatch: {path.name}")


def download_model():
    from huggingface_hub import snapshot_download

    spec = model_spec()
    path = Path(
        snapshot_download(spec["repo_id"], revision=spec["revision"], allow_patterns=list(spec["files"]), token=False)
    )
    if path.name != spec["revision"]:
        raise ValueError("Downloaded model cache is at a different revision")
    for name, expected in spec["files"].items():
        verify_file(path / name, expected)
    print(f"Verified {len(spec['files'])} publisher file checksums at {spec['revision']}", flush=True)


def runtime_check():
    import torch

    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise ValueError("R3 requires an isolated Python 3.12 environment")
    for line in Path("requirements.txt").read_text().splitlines():
        if "==" in line:
            package, expected = line.split("==")
            if version(package) != expected:
                raise ValueError(f"{package} must be pinned to {expected}")
    if torch.version.cuda != "12.6" or not torch.cuda.is_available() or "RTX 3090" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected PyTorch CUDA 12.6 and a visible RTX 3090")
    matrix = torch.ones((32, 32), device="cuda:0", dtype=torch.float16)
    if (matrix @ matrix)[0, 0].item() != 32:
        raise ValueError("CUDA matrix multiplication check failed")
    print(f"Python {sys.version.split()[0]}, Torch {torch.__version__}, {torch.cuda.get_device_name(0)}")


def synthetic_smoke():
    from vte_cascade.api_cost.local_stage import SMALL_MODEL
    from vte_cascade.deployment_feasibility import r3, r3_p4
    from vte_cascade.deployment_feasibility.r3_sample import digest, question_hash, write_json

    runtime_check()
    spec = model_spec()
    if spec["repo_id"] != SMALL_MODEL:
        raise ValueError("The snapshot model differs from the R3 draft model")
    row = {
        "id": "synthetic:0",
        "question": "A display has 7 red lights and 4 blue lights. How many lights are lit?",
        "gold": 11,
    }
    with TemporaryDirectory(prefix="r3-cuda-", dir="logs") as temp:
        root = Path(temp)
        path = root / "inputs/cal.json"
        path.parent.mkdir()
        write_json(path, [row])
        manifest = {
            "draft_revision": spec["revision"],
            "input_sha256": {"cal": digest(path)},
            "splits": {"cal": [{"id": row["id"], "question_sha256": question_hash(row["question"])}]},
            "p4": {},
        }
        write_json(root / "manifest.json", manifest)
        r3.draft(root, manifest, "cal")
        drafts, greedy_seconds = r3.draft_rows(root, manifest, "cal")
        features, router_seconds = r3_p4.read_features(root, manifest, "cal", r3.BATCH)
        if not drafts[0]["text"].strip() or features.shape != (1, r3_p4.WIDTH):
            raise ValueError("Synthetic CUDA check did not produce a draft and P4 vector")
        print(
            json.dumps(
                {
                    "rows": 1,
                    "draft_revision": spec["revision"],
                    "p4_width": r3_p4.WIDTH,
                    "greedy_gpu_seconds": greedy_seconds,
                    "p4_gpu_seconds": router_seconds,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    functions = {"env": runtime_check, "download": download_model, "smoke": synthetic_smoke}
    parser.add_argument("stage", choices=functions)
    functions[parser.parse_args().stage]()
