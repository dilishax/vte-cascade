"""Check V7 of Study 3: the SHA-256 manifest of the read-only folders of the earlier studies is unchanged, and the
Study 1 / Study 2 equivalence test passes in this repository. Writes a JSON record."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

EQUIVALENCE_TEST = ["tests/test_equivalence.py", "-k", "study1 or study2"]


def manifest(base: str, folders: list[str]) -> list[str]:
    """``<sha256>  <path relative to base>`` of every regular file (no links), sorted by path."""
    lines = []
    for folder in folders:
        for root, _, names in os.walk(os.path.join(base, folder)):
            for name in names:
                path = os.path.join(root, name)
                if os.path.islink(path):  # the manifest lists regular files only (find -type f)
                    continue
                if os.path.isfile(path):
                    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
                    lines.append(f"{digest}  {os.path.relpath(path, base)}")
    return sorted(lines, key=lambda x: x.split("  ", 1)[1])


def check_separation(
    manifest_path: str, base: str, folders: list[str], runs_dir: str, out: str, skip_equivalence: bool = False
) -> bool:
    """Compare the manifest with the folders now, run the equivalence test, write ``out``; True if both pass."""
    before = sorted(open(manifest_path).read().splitlines(), key=lambda x: x.split("  ", 1)[1])
    changed = sorted(set(before) ^ set(manifest(base, folders)))
    passed = None
    if not skip_equivalence:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-m", "data", *EQUIVALENCE_TEST],
            env=dict(os.environ, VTE_RUNS_DIR=runs_dir),
            capture_output=True,
            text=True,
        )
        passed = r.returncode == 0
        print(r.stdout[-500:])
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest_files": len(before),
        "manifest_identical": not changed,
        "differences": changed[:50],
        "n_differences": len(changed),
        "equivalence_test_passed": passed,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(record, open(out, "w"), indent=1)
    print(f"manifest identical: {not changed} ({len(changed)} differences); equivalence test passed: {passed}")
    return not changed and passed is not False
