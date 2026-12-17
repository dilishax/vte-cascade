import hashlib
import os
import runpy
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from vte_cascade.deployment_feasibility.r3_runtime import model_spec

ROOT = Path.cwd()


def test_model_manifest_and_file_checksums(tmp_path):
    spec = model_spec()
    assert spec["repo_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert spec["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert sum(p.endswith(".safetensors") for p in spec["files"]) == 4
    verify_file = runpy.run_path(str(ROOT / "scripts/r3_server.py"))["verify_file"]
    data = b"fixture"
    file = tmp_path / "fixture"
    file.write_bytes(data)
    sha = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    git = {"size": len(data), "git_blob": hashlib.sha1(b"blob 7\0" + data).hexdigest()}
    verify_file(file, sha)
    verify_file(file, git)
    file.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_file(file, sha)
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_file(file, git)


def test_background_launcher_releases_ssh_and_resumes_failed_worker(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/r3_server.sh", scripts / "r3_server.sh")
    fake_python = tmp_path / ".venv/bin/python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        "#!/bin/bash\nset -eu\n"
        '[[ -z "${OPENROUTER_API_KEY:-}" && "$HF_HUB_OFFLINE" == 1 && "$2" == smoke ]]\n'
        "if [[ ! -f attempted ]]; then touch attempted; exit 7; fi\n"
        "while [[ ! -f finish ]]; do sleep .05; done\n"
        "echo complete\n"
    )
    fake_python.chmod(0o700)
    env = dict(os.environ, OPENROUTER_API_KEY="test-key")

    def command(action, stage, check=True):
        return subprocess.run(
            ["bash", "scripts/r3_server.sh", action, stage],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=check,
            timeout=5,
        )

    def wait_for(code):
        status = tmp_path / "logs/smoke.exit"
        for _ in range(100):
            if status.exists() and status.read_text().strip() == code:
                return
            time.sleep(0.025)
        pytest.fail(f"Did not see worker exit status {code}")

    assert "Started smoke" in command("start", "smoke").stdout
    wait_for("7")
    assert command("status", "smoke", check=False).returncode == 1
    # The first worker has persisted its failure. Let it release its file lock.
    for _ in range(100):
        retry = command("start", "smoke", check=False)
        if retry.returncode == 0:
            break
        time.sleep(0.025)
    else:
        pytest.fail("Could not resume the smoke worker")
    try:
        assert "Started smoke" in retry.stdout
        assert "already running" in command("start", "cal", check=False).stderr
        assert "running" in command("status", "smoke", check=False).stdout
    finally:
        (tmp_path / "finish").touch()
    wait_for("0")
    assert "complete" in command("status", "smoke").stdout
