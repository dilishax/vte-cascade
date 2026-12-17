"""Build the release folder and the anonymous single-commit export from the committed code and the saved outputs.

  python scripts/build_release.py --runs runs --release release --export export

release/   vte-cascade/ (the code of HEAD; the two withheld SPEC files replaced by their SHA-256 in
           preregistration/WITHHELD.md), runs/ (saved outputs without the derived ground-truth file), SHA256SUMS
export/    vte-cascade/ (a new git repository with one commit: the same tree, placeholder identity, fixed UTC
           date, branch main, no remote), vte_cascade_runs.tar.gz (runs/, deterministic), SHA256SUMS

Sources are only read; both output folders must not exist. The working tree must be clean.
"""

import argparse
import gzip
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile

from vte_cascade import labels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WITHHELD = [labels.SPEC_STUDY1_ROUND1, labels.SPEC_STUDY2]  # not in the anonymous copy until after review
SKIP = {"groundtruth.pkl", "__pycache__"}
IDENTITY = {"GIT_AUTHOR_NAME": "AUTHOR NAME", "GIT_AUTHOR_EMAIL": "author@example.com"}
DATE = "2026-11-17T00:00:00+00:00"


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sums(folder: str) -> None:
    files = sorted(
        os.path.relpath(os.path.join(r, n), folder)
        for r, dirs, names in os.walk(folder)
        if ".git" not in r.split(os.sep)
        for n in names
        if n != "SHA256SUMS"
    )
    with open(f"{folder}/SHA256SUMS", "w") as f:
        f.writelines(f"{sha256(f'{folder}/{name}')}  {name}\n" for name in files)
    print(f"{folder}/SHA256SUMS: {len(files)} files")


def code_tree(out: str) -> None:
    """``git archive HEAD`` into ``out``, then the withheld SPEC files replaced by a note with their SHA-256."""
    os.makedirs(out)
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", out], input=archive, check=True)
    rows = []
    for name in WITHHELD:
        rows.append(f"| `{os.path.relpath(name, labels.PREREGISTRATION)}` | `{sha256(f'{out}/{name}')}` |")
        os.remove(f"{out}/{name}")
    note = [
        "# Files withheld from this copy",
        "",
        "The two specification files below are withheld during anonymous review. They will be released unchanged",
        "afterwards; their SHA-256 values are fixed here and in the freeze records next to them. Without the files the",
        "equivalence test masks the SPEC hash in the Study 1 and Study 2 results; all other values are compared.",
        "",
        "| file | SHA-256 |",
        "|---|---|",
        *rows,
    ]
    open(f"{out}/{labels.PREREGISTRATION}/WITHHELD.md", "w").write("\n".join(note) + "\n")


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
    a = parser.parse_args()
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        sys.exit("the working tree has uncommitted changes; the release takes the code of HEAD")
    for folder in (a.release, a.export):
        if os.path.exists(folder):
            sys.exit(f"{folder} exists; remove it first")
    code_tree(f"{a.release}/vte-cascade")
    shutil.copytree(a.runs, f"{a.release}/runs", ignore=shutil.ignore_patterns(*SKIP))
    write_sums(a.release)

    repo = f"{a.export}/vte-cascade"
    shutil.copytree(f"{a.release}/vte-cascade", repo)
    env = dict(os.environ, **IDENTITY, GIT_COMMITTER_NAME=IDENTITY["GIT_AUTHOR_NAME"])
    env |= {"GIT_COMMITTER_EMAIL": IDENTITY["GIT_AUTHOR_EMAIL"], "GIT_AUTHOR_DATE": DATE, "GIT_COMMITTER_DATE": DATE}
    for command in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "add", "-A"],
        ["git", "commit", "-q", "-m", "Code, registration records and results of the three studies"],
    ):
        subprocess.run(command, cwd=repo, env=env, check=True)
    runs_archive(a.runs, f"{a.export}/vte_cascade_runs.tar.gz")
    with open(f"{a.export}/SHA256SUMS", "w") as f:
        f.write(f"{sha256(f'{a.export}/vte_cascade_runs.tar.gz')}  vte_cascade_runs.tar.gz\n")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        f.write(f"{commit}  vte-cascade (git commit)\n")
    print(f"export: {repo} (commit {commit[:7]}), {a.export}/vte_cascade_runs.tar.gz")


if __name__ == "__main__":
    main()
