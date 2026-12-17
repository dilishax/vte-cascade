"""Build the release folder and the anonymous single-commit export from committed HEAD code and saved outputs.

  python scripts/build_release.py --runs runs --release release --export export
  VTE_LEAK_TERMS="term1,term2" python scripts/build_release.py --skip-runs-tar

release/   vte-cascade/ (committed HEAD with identifying SPECs withheld and machine paths sanitized in the
           export copy only), runs/ (omitted with --skip-runs-tar), SHA256SUMS
export/    vte-cascade/ (single-commit git repo: placeholder identity, fixed UTC date, branch main, no remote,
           automated privacy/path/key leak check), vte_cascade_runs.tar.gz (unless --skip-runs-tar), SHA256SUMS

Sources in the main repository are strictly read-only; frozen artifacts in HEAD are never modified.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from vte_cascade import labels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC_STUDY4 = "docs/study4/SPEC.md"
WITHHELD = [
    (labels.SPEC_STUDY1_ROUND1, "Study 1 round 1 specification"),
    (labels.SPEC_STUDY2, "Study 1 round 2 and Study 2 specification"),
    (SPEC_STUDY4, "Study 4 protocol document omitted from public companion repo; SHA-256 and .ots proof preserved"),
]
_WITHHELD_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")
SKIP = {"groundtruth.pkl", "__pycache__"}
IDENTITY = {"GIT_AUTHOR_NAME": "AUTHOR NAME", "GIT_AUTHOR_EMAIL": "author@example.com"}
DATE = "2026-12-17T00:00:00+00:00"

# Generic workstation-path patterns applied ONLY inside the exported anonymous copy (main repo remains untouched).
# Constructed from parts so this script itself never embeds literal home-path prefixes.
_USER_SEG = r"[^/\s\"'`]+"
_HOME_ROOT = r"(?:/" + "home/" + _USER_SEG + r"|/" + "Users/" + _USER_SEG + r")"
_HOME_OR_TILDE = r"(?:" + _HOME_ROOT + r"|~)"
_DESKTOP_WS = _HOME_OR_TILDE + "/" + "Desktop/" + _USER_SEG
EXPORT_PATH_REPLACEMENTS = [
    (re.compile(_DESKTOP_WS + r"/vte-cascade-advisor-revision"), "<REPO_ROOT>"),
    (re.compile(_DESKTOP_WS + r"/vte-cascade-unified"), "<PRIOR_REPO>"),
    (re.compile(_DESKTOP_WS + r"/vte-cascade-study4"), "<STUDY4_REPO>"),
    (re.compile(_DESKTOP_WS), "<WORKSPACE>"),
    (re.compile(_HOME_ROOT), "<HOME>"),
    (re.compile(r"~" + "/" + "Desktop"), "<HOME>/Desktop"),
]

# Generic hardcoded leak patterns (no personal names or workspace-specific folder names).
_GENERIC_LEAK_TOKENS = (
    ("api_key_prefix", "sk" + "-or-"),
    ("linux_home_path", "/" + "home/"),
    ("macos_home_path", "/" + "Users/"),
    ("tilde_desktop_path", "~/" + "Desktop/"),
)

# Explicit security-guard files whose assertions check that no API key is present (not actual keys).
GUARD_ALLOWLIST = {
    "tests/test_configs.py": ('assert "sk' + '-or-" not in',),
    "scripts/study4_sync.sh": ("sk" + "-or-v[1]",),
    "scripts/study4_server_setup.sh": ("sk" + "-or-v[1]",),
}
BINARY_EXTS = {".gz", ".png", ".pdf", ".ots", ".npz", ".pkl", ".tar", ".zip", ".whl"}


def build_leak_regex(extra_terms: list[str] | None = None) -> re.Pattern[str]:
    """Compile generic leak patterns plus any runtime-provided extra terms."""
    parts = [f"(?P<{name}>{re.escape(tok)})" for name, tok in _GENERIC_LEAK_TOKENS]
    for idx, term in enumerate(extra_terms or ()):
        clean = term.strip()
        if clean:
            parts.append(f"(?P<extra_{idx}>{re.escape(clean)})")
    return re.compile("|".join(parts), re.IGNORECASE)


def parse_extra_terms(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [t.strip() for t in raw.split(",") if t.strip()]


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sums(folder: str) -> None:
    files = sorted(
        os.path.relpath(os.path.join(r, n), folder)
        for r, _dirs, names in os.walk(folder)
        if ".git" not in r.split(os.sep)
        for n in names
        if n != "SHA256SUMS"
    )
    with open(f"{folder}/SHA256SUMS", "w") as f:
        f.writelines(f"{sha256(f'{folder}/{name}')}  {name}\n" for name in files)
    print(f"{folder}/SHA256SUMS: {len(files)} files")


def sanitize_export_paths(tree_root: str) -> list[tuple[str, str, str]]:
    """Replace workstation paths ONLY inside the exported copy; return (relpath, orig_sha256, new_sha256)."""
    sanitized: list[tuple[str, str, str]] = []
    root_path = Path(tree_root)
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or ".git" in path.parts or path.suffix.lower() in BINARY_EXTS:
            continue
        rel = path.relative_to(root_path).as_posix()
        if rel == "scripts/build_release.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        updated = text
        for pattern, replacement in EXPORT_PATH_REPLACEMENTS:
            updated = pattern.sub(replacement, updated)
        if updated != text:
            orig_sha = sha256(path)
            path.write_text(updated, encoding="utf-8")
            sanitized.append((rel, orig_sha, sha256(path)))
    return sanitized


def scan_leaks(tree_root: str, extra_terms: list[str] | None = None) -> list[str]:
    """Scan every non-binary file in ``tree_root`` for generic path/key leaks and any extra terms."""
    leak_regex = build_leak_regex(extra_terms)
    hits: list[str] = []
    root_path = Path(tree_root)
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or ".git" in path.parts or path.suffix.lower() in BINARY_EXTS:
            continue
        rel = path.relative_to(root_path).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        allowed = GUARD_ALLOWLIST.get(rel, ())
        for lineno, line in enumerate(lines, 1):
            if allowed and any(tok in line for tok in allowed):
                continue
            match = leak_regex.search(line)
            if match:
                hits.append(f"{rel}:{lineno} [{match.lastgroup}] {line.strip()[:120]}")
    return hits


def _read_existing_withheld(path: Path) -> dict[str, str]:
    """Read any pre-recorded ``relpath -> sha256`` rows from an existing ``preregistration/WITHHELD.md``."""
    recorded: dict[str, str] = {}
    if not path.is_file():
        return recorded
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _WITHHELD_ROW_RE.match(line.strip())
        if m:
            recorded[m.group(1)] = m.group(2).lower()
    return recorded


def code_tree(out: str) -> list[tuple[str, str, str]]:
    """Export ``git archive HEAD`` into ``out``, withhold identifying SPECs, and sanitize export paths."""
    os.makedirs(out)
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", out], input=archive, check=True)

    withheld_md = Path(out, labels.PREREGISTRATION, "WITHHELD.md")
    pre_recorded = _read_existing_withheld(withheld_md)

    withheld_rows = []
    for relpath, reason in WITHHELD:
        target = os.path.join(out, relpath)
        if os.path.isfile(target):
            withheld_rows.append(f"| `{relpath}` | `{sha256(target)}` | {reason} |")
            os.remove(target)
        elif relpath in pre_recorded:
            withheld_rows.append(f"| `{relpath}` | `{pre_recorded[relpath]}` | {reason} |")
        else:
            raise FileNotFoundError(f"Expected frozen SPEC to withhold is missing: {relpath}")

    sanitized = sanitize_export_paths(out)

    note = [
        "# Files Withheld or Path-Sanitized in This Anonymous Copy",
        "",
        "## Withheld Specification Files",
        "",
        "The specification files below are withheld during double-blind review and will be released unchanged",
        "afterwards. Their exact SHA-256 digests are fixed here and in the accompanying lock / OpenTimestamps records.",
        "",
        "| File | SHA-256 (Original Frozen File) | Reason |",
        "|---|---|---|",
        *withheld_rows,
    ]
    if sanitized:
        note.extend(
            [
                "",
                "## Export-Only Workstation Path Sanitization",
                "",
                "Local workstation home paths in the files below were replaced with neutral placeholders",
                "(`<REPO_ROOT>`, `<PRIOR_REPO>`, `<WORKSPACE>`, `<HOME>`) solely inside this anonymous export copy.",
                "The archival repository retains the unmodified frozen files with the original SHA-256 digests below.",
                "",
                "| File | Original SHA-256 | Sanitized Export SHA-256 |",
                "|---|---|---|",
                *(f"| `{rel}` | `{orig}` | `{new}` |" for rel, orig, new in sanitized),
            ]
        )
    Path(out, labels.PREREGISTRATION, "WITHHELD.md").write_text("\n".join(note) + "\n", encoding="utf-8")
    return sanitized


def runs_archive(runs: str, path: str) -> None:
    """Deterministic gzip tar of ``runs`` (sorted members, fixed time and owner), without derived files."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for root, dirs, names in sorted(os.walk(runs)):
            dirs[:] = sorted(d for d in dirs if d not in SKIP)
            for name in sorted(n for n in names if n not in SKIP):
                source = os.path.join(root, name)
                info = tarfile.TarInfo(os.path.relpath(source, runs))
                info.size, info.mtime, info.mode = os.path.getsize(source), 0, 0o644
                with open(source, "rb") as f:
                    tar.addfile(info, f)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--release", default="release")
    parser.add_argument("--export", default="export")
    parser.add_argument(
        "--skip-runs-tar",
        action="store_true",
        help="skip copying runs/ and building vte_cascade_runs.tar.gz (faster, saves disk space)",
    )
    parser.add_argument(
        "--check-leaks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fail if any workstation path, API key prefix, or --extra-leak-terms match appears in export/vte-cascade/",
    )
    parser.add_argument(
        "--extra-leak-terms",
        default=os.environ.get("VTE_LEAK_TERMS", ""),
        help="comma-separated extra case-insensitive leak terms (defaults to env var VTE_LEAK_TERMS)",
    )
    a = parser.parse_args()
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        sys.exit("the working tree has uncommitted changes; the release takes the code of HEAD")
    for folder in (a.release, a.export):
        if os.path.exists(folder):
            sys.exit(f"{folder} exists; remove it first")

    sanitized = code_tree(f"{a.release}/vte-cascade")
    if not a.skip_runs_tar:
        shutil.copytree(a.runs, f"{a.release}/runs", ignore=shutil.ignore_patterns(*SKIP))
    write_sums(a.release)

    repo = f"{a.export}/vte-cascade"
    shutil.copytree(f"{a.release}/vte-cascade", repo)

    if a.check_leaks:
        extra_terms = parse_extra_terms(a.extra_leak_terms)
        leaks = scan_leaks(repo, extra_terms=extra_terms)
        if leaks:
            print("PRIVACY / PATH / KEY LEAK CHECK FAILED:", file=sys.stderr)
            for hit in leaks[:50]:
                print(f"  {hit}", file=sys.stderr)
            if len(leaks) > 50:
                print(f"  ... and {len(leaks) - 50} more matches", file=sys.stderr)
            sys.exit(1)
        print(
            f"leak check PASSED: 0 leaks in {repo} "
            f"({len(sanitized)} files path-sanitized in export copy; {len(extra_terms)} extra terms checked)"
        )

    env = dict(os.environ, **IDENTITY, GIT_COMMITTER_NAME=IDENTITY["GIT_AUTHOR_NAME"])
    env |= {"GIT_COMMITTER_EMAIL": IDENTITY["GIT_AUTHOR_EMAIL"], "GIT_AUTHOR_DATE": DATE, "GIT_COMMITTER_DATE": DATE}
    for command in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "add", "-A"],
        ["git", "commit", "-q", "-m", "Code, pre-registration records, and results (Studies 1-4, R3)"],
    ):
        subprocess.run(command, cwd=repo, env=env, check=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    with open(f"{a.export}/SHA256SUMS", "w") as f:
        if not a.skip_runs_tar:
            runs_archive(a.runs, f"{a.export}/vte_cascade_runs.tar.gz")
            f.write(f"{sha256(f'{a.export}/vte_cascade_runs.tar.gz')}  vte_cascade_runs.tar.gz\n")
        f.write(f"{commit}  vte-cascade (git commit)\n")
    if a.skip_runs_tar:
        print(f"export: {repo} (commit {commit[:7]}), runs tarball skipped (--skip-runs-tar)")
    else:
        print(f"export: {repo} (commit {commit[:7]}), {a.export}/vte_cascade_runs.tar.gz")


if __name__ == "__main__":
    main()
