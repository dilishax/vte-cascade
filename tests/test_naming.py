"""Names are version-free: no file or folder name, Python module or identifier, command-line name or documentation
heading carries a working label of the registered runs. Allowed places: ``preregistration/`` (frozen files keep
their names and bytes), ``docs/HISTORY.md`` (the map from studies to registration records), ``results/`` (byte copies
of the saved results, whose text the analyses write unchanged) and the archives in ``frozen/``."""

import argparse
import io
import os
import re
import subprocess
import tokenize

from vte_cascade.cli import build_parser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL = re.compile(r"(?i)v7|v8|v81|part_a|part_c|pilot")
EXEMPT = ("preregistration/", "results/", "frozen/", "docs/HISTORY.md")


def tracked_files() -> list[str]:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    return files or [
        os.path.relpath(os.path.join(r, n), ROOT)
        for r, _, names in os.walk(ROOT)
        for n in names
        if not r.startswith((f"{ROOT}/.git", f"{ROOT}/.venv", f"{ROOT}/runs"))
    ]


def test_file_and_folder_names():
    bad = [f for f in tracked_files() if not f.startswith(EXEMPT) and LABEL.search(f)]
    assert not bad, bad


def test_python_identifiers():
    bad = []
    for f in tracked_files():
        if f.endswith(".py"):
            for t in tokenize.generate_tokens(io.StringIO(open(f"{ROOT}/{f}").read()).readline):
                if t.type == tokenize.NAME and LABEL.search(t.string):
                    bad.append(f"{f}:{t.start[0]} {t.string}")
    assert not bad, bad


def test_command_line_names():
    names = []

    def walk(parser: argparse.ArgumentParser) -> None:
        for action in parser._actions:
            names.extend(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                for name, sub in action.choices.items():
                    names.append(name)
                    walk(sub)

    walk(build_parser())
    assert names and not [n for n in names if LABEL.search(n)]


def test_documentation_headings():
    bad = []
    for f in tracked_files():
        if f.endswith(".md") and not f.startswith(EXEMPT):
            for i, line in enumerate(open(f"{ROOT}/{f}"), 1):
                if line.startswith("#") and LABEL.search(line):
                    bad.append(f"{f}:{i} {line.strip()}")
    assert not bad, bad
