"""Answers, labels and execution-based scores of the code task (SPEC v8.2 Sections 2.3-2.7, 3.1, 3.5).

- Answer: the program extracted from a reply with the EvalPlus sanitizer and the task's entry point (None if
  nothing is extracted).
- Z: the program passes every base and plus input against the canonical outputs (EvalPlus comparison).
- D: 1 if either program is None or their outputs differ on any base or plus input (inputs only, no expected
  outputs). Outputs are compared through one digest of the whole output vector.
- Scores P5 and P9 use only the deployment view of a task (prompt, entry point, visible examples). Passing a full
  task (with hidden inputs) to them raises ``HiddenTestsError`` (SPEC 2.6).
"""

from __future__ import annotations

import ast
import hashlib

import numpy as np

from .sandbox import Job, JobResult, input_time_limits, run_jobs

GROUPS = ("base", "plus")
HIDDEN_KEYS = {"base_input", "plus_input", "canonical", "expected", "gt"}
DEPLOYMENT_KEYS = ("task_id", "source", "prompt", "user_prompt", "entry_point", "visible")
# A canonical solution "times out" if one input group would exceed the EvalPlus total cap (60 s + 2 s).
CANONICAL_INPUT_LIMIT_S = 60.0
CANONICAL_GROUP_BUDGET_S = 62.0
VISIBLE_LIMIT_S = 1.0  # EvalPlus DEFAULT_MIN_TIME_LIMIT; visible examples have no canonical timing
NO_VISIBLE_P9 = 0.5  # SPEC 3.5


class HiddenTestsError(ValueError):
    """A score received hidden test inputs or expected outputs (forbidden by SPEC 2.6)."""


# ---------------------------------------------------------------- answers
def extract_program(reply: str | None, entry_point: str) -> str | None:
    """EvalPlus sanitizer (evalplus 0.3.1 ``sanitize``) with the entry point.

    None if nothing is extracted, i.e. the sanitized text does not parse or defines no top-level function, class
    or variable named ``entry_point`` (the sanitizer returns plain prose unchanged).
    """
    from evalplus.sanitize import sanitize

    if not reply:
        return None
    try:
        code = sanitize(reply, entrypoint=entry_point).strip()
    except Exception:
        return None
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    names |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    return code if entry_point in names else None


def normalized_ast(code: str | None) -> str | None:
    """``ast.dump`` of a program (P5 fallback for tasks without visible examples); None if it does not parse."""
    if code is None:
        return None
    try:
        return ast.dump(ast.parse(code))
    except (SyntaxError, ValueError):
        return None


# ---------------------------------------------------------------- canonical solutions (SPEC 3.1)
def canonical_jobs(task: dict) -> list[Job]:
    """Two sandbox jobs (base inputs, plus inputs) that run the canonical solution of a task."""
    output_not_none = task["source"] == "mbpp" and task["entry_point"] in _not_none_tasks()
    return [
        Job(
            "canonical",
            task["canonical"],
            task["entry_point"],
            task[f"{g}_input"],
            [CANONICAL_INPUT_LIMIT_S] * len(task[f"{g}_input"]),
            dataset=task["source"],
            output_not_none=output_not_none,
            budget=CANONICAL_GROUP_BUDGET_S,
        )
        for g in GROUPS
    ]


def _not_none_tasks() -> list[str]:
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS

    return MBPP_OUTPUT_NOT_NONE_TASKS


def canonical_check(tasks: list[dict], workers: int | None = None) -> dict[str, dict]:
    """Run every canonical solution on all its inputs in the sandbox, then check it against its own outputs.

    A task is excluded (``ok`` False) if the canonical solution raises, crashes or times out on any input, or if,
    run again as a program, it does not pass all its inputs under our Z comparison in this execution environment
    (e.g. the HumanEval/32 ``find_zero`` oracle on some floating-point platforms, or a non-deterministic solution).

    Returns
    -------
    dict
        Per task id: ``ok``, ``reason``, and for ok tasks the ground truth ``expected`` / ``seconds`` per group
        (expected outputs, canonical seconds per input).
    """
    jobs = [job for t in tasks for job in canonical_jobs(t)]
    results = run_jobs(jobs, workers)
    out = {}
    for k, t in enumerate(tasks):
        groups = dict(zip(GROUPS, results[2 * k : 2 * k + 2]))
        bad = [(g, o) for g, r in groups.items() for o in r.outputs if not o.startswith("V:")]
        out[t["task_id"]] = {
            "ok": not bad,
            "reason": f"{bad[0][0]}: {bad[0][1]} ({len(bad)} inputs)" if bad else "",
            "infra_failures": sum(r.infra_failures for r in groups.values()),
            "expected": {g: r.values for g, r in groups.items()} if not bad else None,
            "seconds": {g: r.seconds for g, r in groups.items()} if not bad else None,
        }
    passed = [t for t in tasks if out[t["task_id"]]["ok"]]
    labels = label_programs([t["canonical"] for t in passed], passed, out, workers)
    for t, label in zip(passed, labels):
        if not label["Z"]:
            out[t["task_id"]].update(
                ok=False,
                reason=f"canonical solution fails our Z comparison ({label['n_exc']} exceptions, "
                f"{label['n_timeout']} timeouts, {label['n_inputs']} inputs)",
                expected=None,
                seconds=None,
            )
    return out


# ---------------------------------------------------------------- Z and D (SPEC 2.5)
def label_jobs(code: str, task: dict, gt: dict) -> list[Job]:
    """Two jobs (base, plus) of one program with expected outputs (for Z) and EvalPlus time limits."""
    return [
        Job(
            "program",
            code,
            task["entry_point"],
            task[f"{g}_input"],
            input_time_limits(gt["seconds"][g]),
            dataset=task["source"],
            expected=gt["expected"][g],
            atol=task["atol"],
        )
        for g in GROUPS
    ]


def summarize(results: list[JobResult]) -> dict:
    """One program on one task: Z, output digest (for D), counts, cap hits, CPU seconds."""
    outputs = [o for r in results for o in r.outputs]
    passed = [p for r in results for p in r.passed]
    return {
        "Z": bool(all(p is True for p in passed)),
        "digest": hashlib.sha256("\n".join(outputs).encode()).hexdigest(),
        "n_inputs": len(outputs),
        "n_timeout": sum(o == "TIMEOUT" for o in outputs),
        "n_exc": sum(o.startswith("EXC:") for o in outputs),
        "n_infra": sum(r.infra_failures for r in results),
        "cap_hit": any(r.cap_hit for r in results),
        "cpu_s": float(sum(r.cpu_seconds for r in results)),
        "wall_s": float(sum(r.wall_seconds for r in results)),
        "network": results[0].network if results else "",
    }


NONE_SUMMARY = {"Z": False, "digest": None, "n_inputs": 0, "n_timeout": 0, "n_exc": 0, "n_infra": 0, "cap_hit": False}


def label_programs(programs: list[str | None], tasks: list[dict], gts: dict, workers: int | None = None) -> list[dict]:
    """Z and output digests of programs[i] on tasks[i] (None program -> Z = 0, digest None)."""
    todo = [i for i, p in enumerate(programs) if p is not None]
    jobs = [job for i in todo for job in label_jobs(programs[i], tasks[i], gts[tasks[i]["task_id"]])]
    results = run_jobs(jobs, workers)
    out = [dict(NONE_SUMMARY, cpu_s=0.0, wall_s=0.0) for _ in programs]
    for k, i in enumerate(todo):
        out[i] = summarize(results[2 * k : 2 * k + 2])
    return out


def disagreement(small: dict, large: dict) -> int:
    """D = 1 if either program is None or the output vectors differ (SPEC 2.5)."""
    if small["digest"] is None or large["digest"] is None:
        return 1
    return int(small["digest"] != large["digest"])


# ---------------------------------------------------------------- scores from visible examples (SPEC 2.6, 2.7)
def deployment_view(task: dict) -> dict:
    """What a deployed system has for a new task: prompt, entry point and the examples written in the prompt."""
    return {k: task[k] for k in DEPLOYMENT_KEYS if k in task}


def require_deployment_view(task: dict) -> None:
    """Raise HiddenTestsError if a task given to a score carries hidden inputs or expected outputs."""
    leaked = HIDDEN_KEYS & set(task)
    if leaked:
        raise HiddenTestsError(f"score received hidden test data {sorted(leaked)} for {task.get('task_id')}")


def visible_job(code: str, view: dict) -> Job:
    """Sandbox job that runs a program on the visible examples of the prompt only."""
    require_deployment_view(view)
    n = len(view["visible"])
    return Job(
        "visible", code, view["entry_point"], list(view["visible"]), [VISIBLE_LIMIT_S] * n, dataset=view["source"]
    )


def run_visible(programs: list[str | None], views: list[dict], workers: int | None = None) -> list[dict | None]:
    """Outputs (digests) and pass flags of programs on the visible examples of their task (None: no program)."""
    todo = [i for i, p in enumerate(programs) if p is not None and views[i]["visible"]]
    for v in views:
        require_deployment_view(v)
    results = run_jobs([visible_job(programs[i], views[i]) for i in todo], workers)
    out: list[dict | None] = [None] * len(programs)
    for i, p in enumerate(programs):
        if p is not None and not views[i]["visible"]:
            out[i] = {"outputs": [], "passed": [], "cpu_s": 0.0}
    for k, i in enumerate(todo):
        r = results[k]
        out[i] = {"outputs": r.outputs, "passed": [p is True for p in r.passed], "cpu_s": r.cpu_seconds}
    return out


def p9_score(view: dict, small_visible: dict | None) -> float:
    """P9: share of the visible examples the small program passes; no examples: 0.5; no program: 0."""
    require_deployment_view(view)
    if small_visible is None:
        return 0.0
    if not view["visible"]:
        return NO_VISIBLE_P9
    return float(np.mean(small_visible["passed"]))


def p5_score(
    view: dict, small_program: str | None, small_visible: dict | None, samples: list[str | None], sample_visible: list
) -> float:
    """P5: share of the 5 sample programs whose visible-example outputs equal those of a_s; tasks without
    visible examples: share of samples identical to a_s after AST normalisation; no small program: 0."""
    require_deployment_view(view)
    if small_program is None or small_visible is None:
        return 0.0
    if not view["visible"]:
        reference = normalized_ast(small_program)
        return float(np.mean([reference is not None and normalized_ast(s) == reference for s in samples]))
    return float(np.mean([v is not None and v["outputs"] == small_visible["outputs"] for v in sample_visible]))


# ---------------------------------------------------------------- official EvalPlus evaluator (check V2a)
def _official_task(args: tuple) -> list[bool]:
    """Worker (separate process): EvalPlus ground truth (``trusted_exec`` on the canonical solution, as
    ``get_groundtruth``) and ``check_correctness`` for each program; True = base and plus both pass."""
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.evaluate import PASS, check_correctness
    from evalplus.gen.util import trusted_exec

    task, programs = args
    not_none = task["source"] == "mbpp" and task["entry_point"] in MBPP_OUTPUT_NOT_NONE_TASKS
    expected = {}
    for g in GROUPS:
        expected[g], expected[f"{g}_time"] = trusted_exec(
            task["canonical"], task[f"{g}_input"], task["entry_point"], record_time=True, output_not_none=not_none
        )
    problem = {k: task[k] for k in ("task_id", "entry_point", "atol", "base_input", "plus_input")}
    out = []
    for program in programs:
        if program is None:
            out.append(False)
            continue
        r = check_correctness(task["source"], 0, problem, program, expected, fast_check=True)
        out.append(r["base"][0] == PASS and r["plus"][0] == PASS)
    return out


def official_z(tasks: list[dict], programs: list[list[str | None]], workers: int | None = None) -> list[list[bool]]:
    """Z of the official EvalPlus evaluator for programs[k] (a list) on tasks[k], in spawned worker processes."""
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_official_task, list(zip(tasks, programs))))
