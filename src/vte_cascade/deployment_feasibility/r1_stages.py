"""Isolated restart and policy guards; callers must use them for every relevant read/write.

Single writer only: these helpers do not coordinate concurrent processes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _incomplete(data):
    """Recognize only clearly unfinished JSON; ambiguous malformed tails fail closed."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return exc.reason == "unexpected end of data" and exc.end == len(data)
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        return exc.msg.startswith("Unterminated string") or (
            exc.pos == len(text.rstrip()) and exc.msg in {
                "Expecting value", "Expecting property name enclosed in double quotes", "Expecting ':' delimiter",
                "Expecting ',' delimiter",
            }
        )
    return False


class StageWriter:
    """Append one JSON object per expected string ID; completed contains validated IDs."""

    def __init__(self, path, fingerprint, stage, expected_ids):
        self.path = Path(path)
        ids = list(expected_ids)
        if (not isinstance(fingerprint, str) or not fingerprint or not isinstance(stage, str) or not stage
                or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids))):
            raise ValueError("invalid fingerprint, stage, or expected IDs")
        self.fingerprint, self.stage, self.expected = fingerprint, stage, set(ids)
        self.completed = set()
        raw = self.path.read_bytes() if self.path.exists() else b""
        lines = raw.splitlines(keepends=True)
        truncate_at = None
        offset = 0
        for index, line in enumerate(lines):
            terminated = line.endswith(b"\n")
            try:
                record = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                if index == len(lines) - 1 and not terminated and _incomplete(line):
                    truncate_at = offset
                    break
                raise ValueError("invalid JSONL row") from exc
            self._validate(record)
            if record["id"] in self.completed:
                raise ValueError("duplicate row ID")
            self.completed.add(record["id"])
            offset += len(line)
        if truncate_at is not None:
            with self.path.open("r+b") as f:
                f.truncate(truncate_at)
                f.flush()
                os.fsync(f.fileno())
        elif raw and not raw.endswith(b"\n"):
            with self.path.open("ab") as f:
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())

    def _validate(self, record):
        if (not isinstance(record, dict) or set(record) != {"fingerprint", "stage", "id", "data"}
                or record["fingerprint"] != self.fingerprint or record["stage"] != self.stage
                or not isinstance(record["id"], str) or record["id"] not in self.expected
                or not isinstance(record["data"], dict)):
            raise ValueError("row conflicts with stage, fingerprint, or expected IDs")
        _json_bytes(record)

    def append(self, row_id, data):
        record = {"fingerprint": self.fingerprint, "stage": self.stage, "id": row_id, "data": data}
        self._validate(record)
        if row_id in self.completed:
            raise ValueError("duplicate row ID")
        encoded = _json_bytes(record) + b"\n"
        with self.path.open("ab") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        self.completed.add(row_id)


def freeze_policy(path, policy, dependencies, *, protected_inputs):
    """Freeze a policy after rejecting protected inputs and their aliases before any reads."""
    protected = [Path(p) for p in protected_inputs]
    dependencies = list(dependencies)
    for candidate in [Path(path), *(Path(p) for p in dependencies)]:
        for excluded in protected:
            if candidate.resolve() == excluded.resolve() or (
                candidate.exists() and excluded.exists() and os.path.samefile(candidate, excluded)
            ):
                raise ValueError("protected input cannot be a policy destination or dependency")
    paths = [str(Path(p).resolve()) for p in dependencies]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate policy dependencies")
    payload = {"policy": policy, "dependencies": {p: _file_hash(p) for p in sorted(paths)}}
    data = _json_bytes(payload) + b"\n"
    try:
        with Path(path).open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError as exc:
        raise ValueError("policy already frozen") from exc
    return hashlib.sha256(data).hexdigest()


def open_test(test_path, policy_path, policy_hash):
    """Open TEST only after the supplied policy hash and every dependency match."""
    if (not isinstance(policy_hash, str) or len(policy_hash) != 64
            or any(c not in "0123456789abcdef" for c in policy_hash)):
        raise ValueError("policy SHA-256 required")
    try:
        if Path(policy_path).resolve() == Path(test_path).resolve() or (
            Path(policy_path).exists() and Path(test_path).exists() and os.path.samefile(policy_path, test_path)
        ):
            raise ValueError("TEST input cannot be the policy")
        data = Path(policy_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != policy_hash:
            raise ValueError("policy hash mismatch")
        payload = json.loads(data)
        if (not isinstance(payload, dict) or set(payload) != {"policy", "dependencies"}
                or not isinstance(payload["dependencies"], dict)):
            raise ValueError("invalid policy")
        for path, digest in payload["dependencies"].items():
            if Path(path).resolve() == Path(test_path).resolve() or (
                Path(path).exists() and Path(test_path).exists() and os.path.samefile(path, test_path)
            ):
                raise ValueError("TEST input cannot be a dependency")
            if _file_hash(path) != digest:
                raise ValueError("policy dependency mismatch")
    except (OSError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid policy or dependency") from exc
    return Path(test_path).open("r", encoding="utf-8")
