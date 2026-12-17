"""Code-generation task data (Study 3 SPEC Sections 2.2, 2.7, 3.1): EvalPlus HumanEval+ and MBPP+, prompts, visible
examples and the DEV / CAL / TEST split.

The dataset files are the EvalPlus releases pinned by version and SHA-256 (``DATASET_FILES``). Hidden test inputs
(``base_input``, ``plus_input``) are used only for the labels D and Z, never by a score (SPEC 2.6).
"""

from __future__ import annotations

import ast
import doctest
import gzip
import hashlib
import json
import os
import urllib.request

import numpy as np

# EvalPlus 0.3.1 defaults (evalplus/data/humaneval.py, evalplus/data/mbpp.py)
DATASET_FILES = {
    "humaneval": {
        "version": "v0.1.10",
        "file": "HumanEvalPlus.jsonl.gz",
        "url": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
        "sha256": "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
        "n_tasks": 164,
    },
    "mbpp": {
        "version": "v0.2.0",
        "file": "MbppPlus.jsonl.gz",
        "url": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
        "sha256": "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
        "n_tasks": 378,
    },
}
SPLITS = {"dev": (0, 100), "cal": (100, 300), "test": (300, None)}  # SPEC 3.1
MAX_EXCLUDED_SHARE = 0.02
# evalplus 0.3.1 codegen.py (instruction_prefix) and provider/utility.py (make_raw_chat_prompt)
INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
)
CODE_MAX_TOKENS_GENERATE = 1024  # large model G call (SPEC 2.2)
CODE_JUDGE_TEXT = "Check the solution above. Is its code correct for the task? Reply with only Yes or No."


def code_task_prompt(dataset_prompt: str) -> str:
    """User turn of the EvalPlus instruction prompt for chat models (evalplus 0.3.1, verbatim)."""
    return f"{INSTRUCTION_PREFIX}\n```\n{dataset_prompt.strip()}\n```\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_dataset_files(data_dir: str) -> dict:
    """Download missing release files into ``data_dir`` and check every SHA-256 (stops on a mismatch).

    Returns
    -------
    dict
        Per source: version, URL, path and SHA-256 (recorded for check V1).
    """
    os.makedirs(data_dir, exist_ok=True)
    info = {}
    for source, meta in DATASET_FILES.items():
        path = os.path.join(data_dir, meta["file"])
        if not os.path.exists(path):
            urllib.request.urlretrieve(meta["url"], path + ".tmp")
            os.replace(path + ".tmp", path)
        digest = sha256_bytes(open(path, "rb").read())
        if digest != meta["sha256"]:
            raise SystemExit(f"STOPPED: {path} has SHA-256 {digest}, expected {meta['sha256']} ({meta['version']}).")
        info[source] = {"version": meta["version"], "url": meta["url"], "path": path, "sha256": digest}
    return info


def load_tasks(data_dir: str) -> list[dict]:
    """All tasks of both sources, sorted by task id.

    Each task: ``task_id``, ``source``, ``prompt`` (dataset prompt), ``entry_point``, ``canonical`` (prompt +
    canonical solution, as EvalPlus runs it), ``atol``, ``base_input``, ``plus_input`` (hidden; MBPP inputs
    deserialised as in EvalPlus), ``visible`` (examples of SPEC 2.7) and ``user_prompt`` (SPEC 2.2).
    """
    from evalplus.data.mbpp import mbpp_deserialize_inputs

    ensure_dataset_files(data_dir)
    tasks = []
    for source, meta in DATASET_FILES.items():
        rows = [json.loads(line) for line in gzip.open(os.path.join(data_dir, meta["file"]), "rt")]
        assert len(rows) == meta["n_tasks"], (source, len(rows))
        for r in rows:
            base, plus = r["base_input"], r["plus_input"]
            if source == "mbpp":
                base = mbpp_deserialize_inputs(r["task_id"], base)
                plus = mbpp_deserialize_inputs(r["task_id"], plus)
            tasks.append(
                {
                    "task_id": r["task_id"],
                    "source": source,
                    "prompt": r["prompt"],
                    "entry_point": r["entry_point"],
                    "canonical": r["prompt"] + r["canonical_solution"],
                    "atol": r["atol"],
                    "base_input": base,
                    "plus_input": plus,
                    "visible": visible_examples(source, r["prompt"]),
                    "user_prompt": code_task_prompt(r["prompt"]),
                }
            )
    return sorted(tasks, key=lambda t: t["task_id"])


def visible_examples(source: str, prompt: str) -> list[dict]:
    """Examples written in the task prompt (SPEC 2.7).

    HumanEval+: the doctest examples (standard ``doctest.DocTestParser``); ``expr`` = example source, ``want`` =
    expected output text; passed iff ``repr(value) == want`` or ``ast.literal_eval(want) == value``.
    MBPP+: the ``assert`` lines of the prompt docstring; for ``assert X == Y`` the compared value is ``X``,
    otherwise the whole test expression; passed iff the test expression is true.
    """
    examples = []
    if source == "humaneval":
        for ex in doctest.DocTestParser().get_examples(prompt):
            want = []
            for line in ex.want.splitlines():  # the docstring may close right after the example
                if line.strip().startswith(('"""', "'''")):
                    break
                want.append(line)
            examples.append({"expr": ex.source.strip(), "want": "\n".join(want).strip(), "assert_expr": None})
        return examples
    for line in prompt.splitlines():
        line = line.strip()
        if not line.startswith("assert"):
            continue
        try:
            test = ast.parse(line).body[0].test
        except (SyntaxError, AttributeError, IndexError):
            continue
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
            expr = ast.unparse(test.left)
        else:
            expr = ast.unparse(test)
        examples.append({"expr": expr, "want": None, "assert_expr": ast.unparse(test)})
    return examples


def split_tasks(task_ids: list[str]) -> dict[str, list[str]]:
    """SPEC 3.1: sort by task id, permutation ``default_rng(0)``; DEV 0:100, CAL 100:300, TEST 300:end."""
    ordered = sorted(task_ids)
    perm = np.random.default_rng(0).permutation(len(ordered))
    shuffled = [ordered[i] for i in perm]
    return {name: shuffled[a:b] for name, (a, b) in SPLITS.items()}


def check_splits(splits: dict[str, list[str]], n_pool: int, n_excluded: int) -> dict:
    """Check V1 (data part): sizes, disjointness, exclusions <= 2%."""
    sets = {k: set(v) for k, v in splits.items()}
    disjoint = not (sets["dev"] & sets["cal"] or sets["dev"] & sets["test"] or sets["cal"] & sets["test"])
    share = n_excluded / (n_pool + n_excluded) if n_pool + n_excluded else 0.0
    return {
        "sizes": {k: len(v) for k, v in splits.items()},
        "disjoint": disjoint,
        "covers_pool": sum(len(v) for v in splits.values()) == n_pool,
        "excluded": n_excluded,
        "excluded_share": share,
        "ok": disjoint and share <= MAX_EXCLUDED_SHARE and sum(len(v) for v in splits.values()) == n_pool,
    }
