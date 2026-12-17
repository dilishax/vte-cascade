"""Public registration steps of Study 3 (Study 3 SPEC Section 6), enforced by the stages.

- 6.1: the first non-smoke run (K1 full) refuses to start unless ``<run>/REGISTRATION.md`` holds a line
  ``SPEC: <reference>``; it then writes ``<run>/SPEC_FROZEN.txt`` once (SPEC and code SHA-256, time).
- 6.2: K-TEST refuses to start unless the owner has passed the registration reference of the two prediction files
  on the command line once; it is stored in ``STATUS.txt`` as ``REGISTRATION predictions <reference> <time>``.
"""

from __future__ import annotations

import os
import re
import time

from ..core.formatting import code_sha256
from .prediction_files import sha256_file

SPEC_LINE = re.compile(r"^SPEC:\s*(\S.*)$", re.M)


def spec_registration(runs_dir: str) -> str | None:
    """The SPEC registration reference written in ``<run>/REGISTRATION.md``, or None."""
    path = f"{runs_dir}/REGISTRATION.md"
    if not os.path.exists(path):
        return None
    match = SPEC_LINE.search(open(path).read())
    return match.group(1).strip() if match else None


def freeze_spec(runs_dir: str, spec_path: str) -> str:
    """Refuse without a SPEC registration; write ``SPEC_FROZEN.txt`` once and check the SPEC hash afterwards."""
    reference = spec_registration(runs_dir)
    if not reference:
        raise SystemExit(
            f"REFUSED: no SPEC registration in {runs_dir}/REGISTRATION.md (a line 'SPEC: <registration reference>'). "
            "Register SPEC.md publicly first (SPEC 6.1)."
        )
    if not os.path.exists(spec_path):
        raise SystemExit(f"REFUSED: SPEC file {spec_path} not found.")
    frozen = f"{runs_dir}/SPEC_FROZEN.txt"
    digest = sha256_file(spec_path)
    if os.path.exists(frozen):
        recorded = re.search(r"spec_sha256=(\w+)", open(frozen).read()).group(1)
        if recorded != digest:
            raise SystemExit(f"REFUSED: {spec_path} changed after the freeze ({digest[:16]}.. != {recorded[:16]}..).")
        return recorded
    with open(frozen, "w") as f:
        f.write(
            f"spec_sha256={digest}\ncode_sha256={code_sha256()}\nfrozen_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"spec_registration={reference}\n"
        )
    return digest


def record_prediction_registration(status_path: str, reference: str) -> None:
    """Store the owner's registration reference of the prediction files (first one wins)."""
    if prediction_registration(status_path)[0]:
        return
    if not reference.strip() or any(c.isspace() for c in reference.strip()):
        raise SystemExit("REFUSED: the registration reference must be one non-empty word (a link or an id).")
    with open(status_path, "a") as f:
        f.write(f"REGISTRATION predictions {reference.strip()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def prediction_registration(status_path: str) -> tuple[str | None, str | None]:
    """(reference, time) of the prediction-file registration in STATUS.txt, or (None, None)."""
    lines = open(status_path).read().splitlines() if os.path.exists(status_path) else []
    for line in lines:
        if line.startswith("REGISTRATION predictions "):
            parts = line.split(" ", 3)
            return parts[2], parts[3]
    return None, None
