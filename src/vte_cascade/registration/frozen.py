"""Check the archives in ``frozen/``: archive SHA-256, the code hash recomputed the way it was recorded, the places
where that hash is recorded, and the per-file hashes of the freeze records in ``preregistration/``."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile


def archive_files(path: str) -> dict[str, bytes]:
    """{member path: bytes} of a gzip tar archive."""
    with tarfile.open(path, "r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def code_hash(files: dict[str, bytes], method: str, folder: str) -> str:
    """SHA-256 over the .py files in sorted path order: ``flat`` = only ``folder/*.py`` (original research code),
    ``package`` = every ``folder/**/*.py`` (the package hash of ``core.formatting.code_sha256``)."""
    prefix = folder.rstrip("/") + "/"
    names = [n for n in files if n.startswith(prefix) and n.endswith(".py")]
    if method == "flat":
        names = [n for n in names if "/" not in n[len(prefix) :]]
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(files[name])
    return digest.hexdigest()


def frozen_records(path: str) -> list[tuple[str, str]]:
    """(sha256, path) lines of a freeze record (``<hex>  <path>``)."""
    return [tuple(m.groups()) for m in re.finditer(r"^([0-9a-f]{64})  (\S+)$", open(path).read(), re.M)]


def verify_archive(entry: dict, frozen: str, root: str) -> list[tuple[bool | None, str]]:
    """Checks of one archive: (True = match, False = mismatch, None = recorded as known, not checkable), text."""
    path = f"{frozen}/{entry['file']}"
    out = [(hashlib.sha256(open(path, "rb").read()).hexdigest() == entry["sha256"], "archive sha256")]
    files = archive_files(path)
    spec = entry.get("code_hash")
    if spec:
        value = code_hash(files, spec["method"], spec["folder"])
        out.append((value == spec["sha256"], f"code hash {value[:16]}.. ({spec['method']} over {spec['folder']}/)"))
        for file, key in spec.get("recorded_fields", []):
            out.append((json.load(open(f"{root}/{file}"))[key] == value, f"recorded in {file} [{key}]"))
        for file, prefix in spec.get("recorded_lines", []):
            line = next(x for x in open(f"{root}/{file}").read().splitlines() if x.startswith(prefix))
            out.append((line[len(prefix) :] == value, f"recorded in {file} ({prefix}...)"))
        if spec.get("recorded_in"):
            out.append((None, f"also recorded in: {spec['recorded_in']}"))
    for record in entry.get("file_records", []):
        for digest, name in frozen_records(f"{root}/{record}"):
            if name == "SPEC.md":
                spec_path = f"{root}/{os.path.dirname(record)}/SPEC.md"
                if os.path.exists(spec_path):
                    ok = hashlib.sha256(open(spec_path, "rb").read()).hexdigest() == digest
                    out.append((ok, f"{record}: SPEC.md"))
                else:
                    out.append((None, f"{record}: SPEC.md withheld in this copy"))
            elif name not in files:
                out.append((False, f"{record}: {name} missing in the archive"))
            elif hashlib.sha256(files[name]).hexdigest() == digest:
                out.append((True, f"{record}: {name}"))
            elif name in entry.get("changed_after_freeze", {}):
                out.append((None, f"{record}: {name} changed after the freeze ({entry['changed_after_freeze'][name]})"))
            else:
                out.append((False, f"{record}: {name} differs"))
    for value, why in entry.get("not_reproducible", {}).items():
        out.append((None, f"not reproducible: {value[:16]}.. - {why}"))
    return out


def verify_all(frozen: str = "frozen", preregistration: str = "preregistration", results: str = "results") -> bool:
    """Print every check; True unless a check fails (known, logged differences do not fail)."""
    root = os.path.dirname(os.path.abspath(preregistration))
    assert os.path.abspath(results) == f"{root}/results", "results/ and preregistration/ must share one root"
    ok = True
    for entry in json.load(open(f"{frozen}/MANIFEST.json"))["archives"]:
        print(entry["file"])
        for passed, text in verify_archive(entry, frozen, root):
            print(f"  {'OK  ' if passed else 'FAIL' if passed is False else 'NOTE'} {text}")
            ok &= passed is not False
    print("FROZEN CODE OK" if ok else "FROZEN CODE: FAILED CHECKS")
    return ok
