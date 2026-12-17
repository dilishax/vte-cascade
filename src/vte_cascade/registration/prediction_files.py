"""Pre-registered prediction files: written and hashed before any TEST stage, checked by a guard.

A prediction file is a JSON document. Its SHA-256 is appended to ``STATUS.txt`` of the run folder as
``PREDICTION <name> sha256=<hex> <time>``. TEST stages call :func:`require_prediction_file` and stop
unless the file exists and its current hash is the recorded one.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any


def sha256_file(path: str) -> str:
    """Hex SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        digest.update(f.read())
    return digest.hexdigest()


def to_json_value(x: Any) -> Any:
    """``json.dump`` default: arrays and numpy scalars via ``tolist``, None stays None, else ``str``."""
    if hasattr(x, "tolist"):
        return x.tolist()
    return None if x is None else str(x)


def write_prediction_file(path: str, payload: dict, status_path: str, name: str) -> str:
    """Write the prediction file atomically (fsync), then record its hash in STATUS.txt.

    Adds ``written_at`` (local time string) and ``written_at_unix`` to the payload.

    Returns
    -------
    str
        The SHA-256 of the written file.
    """
    payload = dict(payload)
    payload["written_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload["written_at_unix"] = time.time()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True, default=to_json_value)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    digest = sha256_file(path)
    with open(status_path, "a") as f:
        f.write(f"PREDICTION {name} sha256={digest} {payload['written_at']}\n")
        f.flush()
        os.fsync(f.fileno())
    return digest


def require_prediction_file(path: str, status_path: str, name: str) -> tuple[str, str]:
    """Refuse (SystemExit) unless the file exists and its SHA-256 is recorded in STATUS.txt.

    Returns
    -------
    (sha256, time hashed)
    """
    if not os.path.exists(path):
        raise SystemExit(
            f"REFUSED: prediction file {path} is missing; this stage cannot start before it is written and hashed."
        )
    digest = sha256_file(path)
    lines = open(status_path).read().splitlines() if os.path.exists(status_path) else []
    records = [line for line in lines if line.startswith(f"PREDICTION {name} sha256={digest} ")]
    if not records:
        raise SystemExit(
            f"REFUSED: the SHA-256 of {path} ({digest[:16]}..) is not recorded in {status_path} "
            "(file changed after hashing, or not hashed)."
        )
    return digest, records[0].split(" ", 3)[3]


def prediction_record(status_path: str, name: str) -> tuple[str | None, str | None]:
    """(sha256, time) of the first ``PREDICTION <name>`` line in STATUS.txt, or (None, None)."""
    lines = open(status_path).read().splitlines() if os.path.exists(status_path) else []
    records = [line for line in lines if line.startswith(f"PREDICTION {name} ")]
    if not records:
        return None, None
    return records[0].split(" ")[2][7:], records[0].split(" ", 3)[3]
