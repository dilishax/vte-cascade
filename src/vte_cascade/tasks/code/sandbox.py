"""Separate-process execution of model-written programs (Study 3 SPEC Section 2.4).

Every program runs in its own child process (:mod:`vte_cascade._sandbox_child`), never in the calling process:
own temporary working directory, no network (seccomp: ``socket`` / ``socketpair`` fail), 4 GB address-space limit,
EvalPlus reliability guard. The child reports one result per input through a pipe; this module enforces the time
limits from outside, so a program stuck in C code is killed as well:

- per input: the EvalPlus limit ``max(1.0, 4.0 x canonical seconds)`` (plus a start-up allowance for the first
  input of a child); a child that overruns it is killed, the input gets ``TIMEOUT`` and a fresh child continues
  with the next input;
- per (program, input group): the EvalPlus total ``min(60, sum of limits) + 2`` seconds; inputs not reached get
  ``TIMEOUT`` and the job is marked ``cap_hit`` (SPEC_DEVIATIONS D3).

Only the call of the program is timed: after it returns, the child reports it, and hashing the value and the Z
comparison get their own allowance (``POST_CALL_S``) that is not charged to the per-input limit or the group cap
(EvalPlus times the call; its comparison is cheap, our hash of a very large value is not).

A child that dies during an input (segmentation fault, memory kill) gives that input ``EXC:ProcessDied``.
A child that cannot start or breaks the protocol is an infrastructure failure (``INFRA``), counted separately
(check V2b). Output values never leave the child, only their SHA-256 (except for canonical solutions).
"""

from __future__ import annotations

import os
import pickle
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from evalplus.config import DEFAULT_GT_TIME_LIMIT_FACTOR, DEFAULT_MIN_TIME_LIMIT

CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sandbox_child.py")
MEMORY_BYTES = 4 * 1024**3
GROUP_CAP_S = 60.0  # EVALPLUS_TIMEOUT_PER_TASK default
STARTUP_ALLOWANCE_S = 5.0
KILL_GRACE_S = 0.5
POST_CALL_S = 60.0  # hashing / comparing one returned value (not charged to the time limits)
INFRA_RETRIES = 2
TIMEOUT, INFRA, PROCESS_DIED = "TIMEOUT", "INFRA", "EXC:ProcessDied"


def input_time_limits(canonical_seconds: list[float]) -> list[float]:
    """EvalPlus per-input limits: max(DEFAULT_MIN_TIME_LIMIT, DEFAULT_GT_TIME_LIMIT_FACTOR x canonical time)."""
    return [max(DEFAULT_MIN_TIME_LIMIT, DEFAULT_GT_TIME_LIMIT_FACTOR * t) for t in canonical_seconds]


def group_budget(time_limits: list[float]) -> float:
    """EvalPlus total per (program, input group), all inputs checked: min(60, sum of limits) + 2 seconds."""
    return min(GROUP_CAP_S, sum(time_limits)) + 2.0


@dataclass
class Job:
    """One program on one ordered list of inputs.

    Attributes
    ----------
    kind : {"program", "canonical", "visible"}
        ``program``: call ``entry_point(*input)``. ``canonical``: same on a deep copy, and the values are returned
        (trusted canonical solutions only). ``visible``: each input is a visible example dict (``expr`` and
        ``want`` or ``assert_expr``), evaluated in the program's globals.
    expected : list, optional
        Expected outputs for Z (EvalPlus comparison inside the child). Never given for scores.
    """

    kind: str
    code: str
    entry_point: str
    inputs: list
    time_limits: list[float]
    dataset: str = ""
    expected: list | None = None
    atol: float = 0.0
    output_not_none: bool = False
    budget: float | None = None


@dataclass
class JobResult:
    """Result of one sandbox job: outputs and pass flags per input, cap hit, failure and restart counts, times."""

    outputs: list[str]
    passed: list
    values: list | None = None
    cap_hit: bool = False
    infra_failures: int = 0
    process_deaths: int = 0
    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    network: str = ""
    restarts: int = 0
    seconds: list = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _child_env() -> dict:
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"}


def _kill(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _reap(process: subprocess.Popen) -> float:
    """Wait for the child and return its user + system CPU seconds."""
    try:
        _, _, usage = os.wait4(process.pid, 0)
        process.returncode = 0
        return usage.ru_utime + usage.ru_stime
    except ChildProcessError:
        return 0.0


def run_job(job: Job) -> JobResult:
    """Run one job to the end (see the module docstring for the rules)."""
    n = len(job.inputs)
    result = JobResult(
        outputs=[None] * n,
        passed=[None] * n,
        values=[None] * n if job.kind == "canonical" else None,
        seconds=[None] * n,
    )
    budget = job.budget if job.budget is not None else group_budget(job.time_limits)
    t0 = time.monotonic()
    start, infra_tries, paused = 0, 0, 0.0
    payload = {
        "kind": job.kind,
        "code": job.code,
        "entry_point": job.entry_point,
        "inputs": job.inputs,
        "time_limits": job.time_limits,
        "dataset": job.dataset,
        "expected": job.expected,
        "atol": job.atol,
        "output_not_none": job.output_not_none,
        "memory_bytes": MEMORY_BYTES,
    }
    while start < n:
        if time.monotonic() - t0 - paused > budget:
            result.cap_hit = True
            break
        with tempfile.TemporaryDirectory(prefix="sbx_") as workdir:
            read_fd, write_fd = os.pipe()
            try:
                process = subprocess.Popen(
                    [sys.executable, "-I", CHILD, str(write_fd)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    cwd=workdir,
                    env=_child_env(),
                    pass_fds=(write_fd,),
                    start_new_session=True,
                )
            except OSError as e:
                os.close(read_fd)
                os.close(write_fd)
                result.notes.append(f"start failed: {e}")
                infra_tries += 1
                if infra_tries > INFRA_RETRIES:
                    break
                continue
            os.close(write_fd)
            try:
                process.stdin.write(pickle.dumps(dict(payload, start=start)))
                process.stdin.close()
            except OSError:
                pass
            buffer, got_hello, done, current = b"", False, False, start
            last_event = time.monotonic()
            killed, post_call_since = None, None
            while True:
                if post_call_since is not None:  # the call returned: the group clock is paused
                    deadline = post_call_since + POST_CALL_S
                else:
                    limit = job.time_limits[current] if current < n else 1.0
                    allowance = STARTUP_ALLOWANCE_S if current == start else 0.0
                    deadline = min(last_event + allowance + limit + KILL_GRACE_S, t0 + budget + paused)
                wait = deadline - time.monotonic()
                ready = select.select([read_fd], [], [], max(0.0, wait))[0] if wait > 0 else []
                if not ready:
                    if post_call_since is not None:
                        killed = "post_call"
                        result.notes.append(f"input {current}: hashing / comparison exceeded {POST_CALL_S:.0f} s")
                    else:
                        killed = "cap" if time.monotonic() >= t0 + budget + paused else "input"
                    _kill(process)
                    break
                chunk = os.read(read_fd, 1 << 16)
                if not chunk:
                    break
                buffer += chunk
                while len(buffer) >= 4:
                    size = struct.unpack("<I", buffer[:4])[0]
                    if len(buffer) < 4 + size:
                        break
                    message = pickle.loads(buffer[4 : 4 + size])
                    buffer = buffer[4 + size :]
                    if message[0] == "network":
                        got_hello, result.network = True, message[1]
                    elif message[0] == "done":
                        done = True
                    elif message[0] == "called":
                        post_call_since = time.monotonic()
                    else:
                        i, output, passed, value, seconds = message
                        result.outputs[i], result.passed[i], result.seconds[i] = output, passed, seconds
                        if result.values is not None and value is not None:
                            result.values[i] = pickle.loads(value)  # canonical solutions only (trusted)
                        current, last_event = i + 1, time.monotonic()
                        if post_call_since is not None:
                            paused += last_event - post_call_since
                            post_call_since = None
                if done:
                    break
            os.close(read_fd)
            if killed is None and not done:
                _kill(process)
            result.cpu_seconds += _reap(process)
        if done or current >= n:
            start = n
        elif killed == "cap":
            result.cap_hit = True
            break
        elif killed in ("input", "post_call"):
            result.outputs[current], result.passed[current] = TIMEOUT, (None if job.expected is None else False)
            start = current + 1
            result.restarts += 1
        elif not got_hello:
            infra_tries += 1
            result.notes.append("child died before starting")
            if infra_tries > INFRA_RETRIES:
                break
        else:
            result.outputs[current] = PROCESS_DIED
            result.passed[current] = None if job.expected is None and job.kind != "visible" else False
            result.process_deaths += 1
            start = current + 1
            result.restarts += 1
    missing = TIMEOUT if result.cap_hit else INFRA
    for i in range(n):
        if result.outputs[i] is None:
            result.outputs[i] = missing
            result.passed[i] = None if job.expected is None and job.kind != "visible" else False
            result.infra_failures += missing == INFRA
    result.wall_seconds = time.monotonic() - t0
    return result


def run_jobs(jobs: list[Job], workers: int | None = None) -> list[JobResult]:
    """Run jobs in parallel (default: half the CPU cores, as the EvalPlus evaluator); order is kept."""
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run_job, jobs))
