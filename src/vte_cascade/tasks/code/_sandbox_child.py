"""Child process of the code sandbox (Study 3 SPEC Section 2.4). Never imported by the analysis.

Started by :mod:`vte_cascade.sandbox` as ``python -I _sandbox_child.py <result fd>`` inside a fresh temporary
working directory. Reads one pickled job from stdin, then:

1. points stdin / stdout / stderr at /dev/null (a program's printing goes nowhere);
2. installs a seccomp filter that makes ``socket`` and ``socketpair`` fail with EPERM (no network);
3. applies the EvalPlus reliability guard (4 GB address-space limit, destructive OS functions disabled)
   and also disables ``io.open`` / ``os.open`` and directory / link creation;
4. defines the program and runs it on every input, sending one result per input to the result pipe:
   ``(index, output, passed, value, seconds)``; output is ``"V:<sha256 of the canonical value>"``,
   ``"EXC:<class>"`` or ``"TIMEOUT"``; ``passed`` is the EvalPlus comparison against the expected output
   (``None`` without one).

The job may start at input ``start`` (the parent restarts a child after a crash or a hard kill).
"""

import ast
import ctypes
import hashlib
import os
import pickle
import platform
import struct
import sys
import time

SECCOMP_BLOCKED = {"x86_64": (0xC000003E, (41, 53)), "aarch64": (0xC00000B7, (198, 199))}  # socket, socketpair


def install_no_network_filter() -> str:
    """seccomp BPF: socket() and socketpair() return EPERM; everything else is allowed. Returns how."""
    arch = platform.machine()
    if arch not in SECCOMP_BLOCKED:
        return f"none (unsupported architecture {arch})"
    audit_arch, numbers = SECCOMP_BLOCKED[arch]
    ld_abs, jeq, ret = 0x20, 0x15, 0x06
    allow, deny = 0x7FFF0000, 0x00050000 | 1  # SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO | EPERM
    n = len(numbers)
    program = [(ld_abs, 0, 0, 4), (jeq, 0, n + 1, audit_arch), (ld_abs, 0, 0, 0)]
    program += [(jeq, n - i, 0, nr) for i, nr in enumerate(numbers)]
    program += [(ret, 0, 0, allow), (ret, 0, 0, deny)]
    buffer = b"".join(struct.pack("HBBI", *ins) for ins in program)
    filters = ctypes.create_string_buffer(buffer)

    class Fprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = Fprog(len(program), ctypes.addressof(filters))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        return f"none (PR_SET_NO_NEW_PRIVS failed, errno {ctypes.get_errno()})"
    if libc.prctl(22, 2, ctypes.byref(fprog), 0, 0) != 0:  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        return f"none (seccomp failed, errno {ctypes.get_errno()})"
    return "seccomp: socket/socketpair -> EPERM"


def canonical(value, depth: int = 0):
    """Type-tagged, order-independent form of a value; equal forms <=> equal type and value (NaN = NaN)."""
    if depth > 200:
        raise RecursionError("value nested too deeply")
    t = type(value)
    name = t.__name__
    if t is int:
        return (name, hex(value))  # hex() has no digit limit (str() of ints > 4300 digits raises)
    if value is None or t in (bool, str, bytes):
        return (name, value)
    if t is float:
        return (name, "nan" if value != value else repr(value + 0.0))
    if t is complex:
        return (name, canonical(value.real, depth + 1), canonical(value.imag, depth + 1))
    if t in (list, tuple):
        return (name, tuple(canonical(x, depth + 1) for x in value))
    if t is dict:
        items = [(canonical(k, depth + 1), canonical(v, depth + 1)) for k, v in value.items()]
        return (name, tuple(sorted(items, key=repr)))
    if t in (set, frozenset):
        return (name, tuple(sorted((canonical(x, depth + 1) for x in value), key=repr)))
    if name == "ndarray":
        return (name, str(value.dtype), value.shape, value.tobytes())
    return ("object", f"{t.__module__}.{t.__qualname__}", repr(value))


def output_hash(value) -> str:
    try:
        form = canonical(value)
    except Exception:  # too deep or not representable: pickle bytes, else a unique token (never equal, so D = 1)
        try:
            form = ("pickle", pickle.dumps(value))
        except Exception:
            form = ("unencodable", os.urandom(16).hex())
    return "V:" + hashlib.sha256(repr(form).encode()).hexdigest()


def evalplus_compare(dataset, entry_point, out, exp, inp, atol_state):
    """The EvalPlus 0.3.1 ``unsafe_execute`` comparison, unchanged (including the atol carried across inputs)."""
    import numpy as np
    from evalplus.eval import is_floats
    from evalplus.eval._special_oracle import (
        MBPP_OUTPUT_NOT_NONE_TASKS,
        MBPP_OUTPUT_SET_EQ_TASKS,
        _digit_distance_nums,
        _poly,
        _surface_Area,
    )

    atol = atol_state[0]
    exact_match = out == exp
    if dataset == "mbpp":
        if "are_equivalent" == entry_point:
            exact_match = exact_match or True
        elif "sum_div" == entry_point:
            exact_match = exact_match or out == 0
        elif "surface_Area" == entry_point:
            exact_match = exact_match or abs(out - _surface_Area(*inp)) <= atol
        elif "digit_distance_nums" == entry_point:
            exact_match = exact_match or out == _digit_distance_nums(*inp)
        elif entry_point in MBPP_OUTPUT_SET_EQ_TASKS:
            exact_match = set(out) == set(exp)
        elif entry_point in MBPP_OUTPUT_NOT_NONE_TASKS:
            if isinstance(out, bool):
                exact_match = out == exp
            else:
                exact_match = exp == (out is not None)
    if dataset == "humaneval" and "find_zero" == entry_point:
        assert abs(_poly(*inp, out)) <= atol
        return True
    if atol == 0 and is_floats(exp):
        atol = 1e-6
        atol_state[0] = atol
    if not exact_match and atol != 0:
        assert type(out) == type(exp)  # noqa: E721 (EvalPlus rule)
        if isinstance(exp, (list, tuple)):
            assert len(out) == len(exp)
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert exact_match
    return True


def visible_passed(example: dict, out, namespace: dict) -> bool:
    """Visible example check (SPEC 2.7): doctest ``want`` (repr or literal) or the MBPP assert expression."""
    if example.get("assert_expr") is not None:
        return bool(eval(example["assert_expr"], namespace))
    want = example["want"]
    if out is None and want == "":
        return True
    if repr(out) == want:
        return True
    try:
        return ast.literal_eval(want) == out
    except Exception:
        return False


def main() -> None:
    """Read one pickled job from stdin, block the network, apply the resource limits, run the job and send each
    result to the result descriptor given as the first argument."""
    result_fd = int(sys.argv[1])
    job = pickle.load(sys.stdin.buffer)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    write = os.write

    def send(item) -> None:
        data = pickle.dumps(item)
        write(result_fd, struct.pack("<I", len(data)) + data)

    send(("network", install_no_network_filter()))
    import copy
    import io
    import random

    if job.get("expected") is not None or job["kind"] == "canonical":
        import evalplus.eval  # noqa: F401
        import numpy  # noqa: F401  (imported before the guard limits memory)
    from evalplus.eval.utils import reliability_guard, swallow_io, time_limit  # noqa: F401

    random.seed(0)
    reliability_guard(maximum_memory_bytes=job["memory_bytes"])
    io.open = None
    os.open = None
    for name in ("mkdir", "makedirs", "link", "symlink", "mknod", "mkfifo", "_exit"):
        setattr(os, name, None)
    namespace: dict = {}
    entry_point = job["entry_point"]
    try:
        with swallow_io():
            exec(job["code"], namespace)
            fn = namespace[entry_point] if job["kind"] != "visible" else None
        program_error = None
        # visible examples are evaluated in a copy of the program globals that also has ``math`` (MBPP asserts
        # use math.isclose); the program's own functions keep their own globals
        expression_namespace = dict(namespace, math=__import__("math"))
    except BaseException as e:  # the program cannot be defined: every input gets this exception
        program_error = f"EXC:{type(e).__name__}"
    atol_state = [job.get("atol") or 0]
    expected = job.get("expected")
    for i in range(job["start"], len(job["inputs"])):
        if program_error:
            send((i, program_error, False if expected is not None or job["kind"] == "visible" else None, None, 0.0))
            continue
        inp = job["inputs"][i]
        value = None
        started = time.perf_counter()
        try:
            with time_limit(job["time_limits"][i]):
                with swallow_io():
                    if job["kind"] == "visible":
                        out = eval(inp["expr"], expression_namespace)
                    else:
                        out = fn(*(copy.deepcopy(inp) if job["kind"] == "canonical" else inp))
            seconds = time.perf_counter() - started
            send(("called", i))  # the time limit covers the call only; hashing and comparison come after
            output = output_hash(out)
            if job["kind"] == "canonical":
                value = pickle.dumps(out is not None if job.get("output_not_none") else out)
        except BaseException as e:  # EvalPlus time_limit raises its own TimeoutException
            seconds = time.perf_counter() - started
            send(("called", i))
            output = "TIMEOUT" if type(e).__name__ == "TimeoutException" else f"EXC:{type(e).__name__}"
        passed = None
        if output.startswith("V:"):
            if job["kind"] == "visible":
                try:
                    with time_limit(job["time_limits"][i]):
                        with swallow_io():
                            passed = visible_passed(inp, out, expression_namespace)
                except BaseException:
                    passed = False
            elif expected is not None:
                try:
                    passed = evalplus_compare(job["dataset"], entry_point, out, expected[i], inp, atol_state)
                except BaseException:
                    passed = False
        elif expected is not None or job["kind"] == "visible":
            passed = False
        send((i, output, passed, value, seconds))
    send(("done",))


if __name__ == "__main__":
    main()
