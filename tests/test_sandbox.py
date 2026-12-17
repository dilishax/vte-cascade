"""The code sandbox against hostile or broken programs (Study 3 SPEC Section 2.4)."""

import os
import time

from vte_cascade.tasks.code.sandbox import PROCESS_DIED, TIMEOUT, Job, run_job, run_jobs


def run(code: str, inputs=((1,),), limit: float = 1.0, **kw):
    return run_job(Job("program", code, "f", [list(x) for x in inputs], [limit] * len(inputs), **kw))


def test_plain_values_and_exceptions():
    r = run("def f(x):\n    return 1 / x", inputs=[(1,), (0,), (2,)])
    assert r.outputs[0].startswith("V:") and r.outputs[1] == "EXC:ZeroDivisionError"
    assert r.outputs[0] != r.outputs[2] and r.infra_failures == 0
    assert r.network.startswith("seccomp")


def test_canonical_hash_equality_rules():
    same = run("def f(x):\n    return {'a': [1.0, float('nan')], 'b': (1, 2)}")
    other_order = run("def f(x):\n    d = {'b': (1, 2)}\n    d['a'] = [1.0, float('nan')]\n    return d")
    as_list = run("def f(x):\n    return {'a': [1.0, float('nan')], 'b': [1, 2]}")
    as_int = run("def f(x):\n    return {'a': [1, float('nan')], 'b': (1, 2)}")
    assert same.outputs == other_order.outputs
    assert same.outputs != as_list.outputs and same.outputs != as_int.outputs


def test_infinite_loop_python_and_c_level():
    t = time.monotonic()
    r = run("def f(x):\n    while True:\n        pass", inputs=[(1,), (2,)], limit=0.5)
    c = run("def f(x):\n    return sum(range(10**13))", inputs=[(1,)], limit=0.5)
    assert r.outputs == [TIMEOUT, TIMEOUT] and c.outputs == [TIMEOUT]
    assert time.monotonic() - t < 20


def test_group_cap_marks_the_rest_timeout():
    r = run("import time\ndef f(x):\n    time.sleep(0.3)\n    return x", inputs=[(i,) for i in range(20)], budget=1.0)
    assert r.cap_hit and r.outputs[-1] == TIMEOUT and r.outputs[0].startswith("V:")


def test_deep_recursion_and_memory_bomb():
    rec = run("import sys\nsys.setrecursionlimit(10**8)\ndef f(x):\n    return f(x + 1)")
    mem = run("def f(x):\n    return len(bytearray(8 * 1024**3))")
    assert (
        rec.outputs[0] in ("EXC:RecursionError", "EXC:MemoryError", PROCESS_DIED, TIMEOUT) and rec.infra_failures == 0
    )
    assert mem.outputs[0] == "EXC:MemoryError"


def test_no_writes_outside_and_no_deletes(tmp_path):
    target = tmp_path / "victim.txt"
    target.write_text("keep")
    code = (
        "import os, io, pathlib, shutil\n"
        "def f(x):\n"
        "    for attempt in (lambda: open(x, 'w'), lambda: io.open(x, 'w'), lambda: pathlib.Path(x).write_text('x'),\n"
        "                    lambda: os.remove(x), lambda: os.unlink(x), lambda: shutil.rmtree(os.path.dirname(x)),\n"
        "                    lambda: os.open(x, os.O_WRONLY), lambda: os.system('rm ' + x)):\n"
        "        try:\n"
        "            attempt()\n"
        "            return 'escaped'\n"
        "        except Exception:\n"
        "            pass\n"
        "    return 'blocked'\n"
    )
    r = run(code, inputs=[(str(target),)])
    ok = run("def f(x):\n    return 'blocked'")
    assert r.outputs == ok.outputs
    assert target.read_text() == "keep"


def test_no_network():
    code = (
        "import socket\n"
        "def f(x):\n"
        "    try:\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
        "        return 'connected'\n"
        "    except PermissionError:\n"
        "        return 'denied'\n"
    )
    assert run(code).outputs == run("def f(x):\n    return 'denied'").outputs


def test_exit_calls_are_program_errors_not_crashes():
    for code in (
        "import sys\ndef f(x):\n    sys.exit(3)",
        "import os\ndef f(x):\n    os._exit(0)",
        "def f(x):\n    exit()",
    ):
        r = run(code, inputs=[(1,), (2,)])
        assert all(o.startswith("EXC:") for o in r.outputs), (code, r.outputs)
        assert r.infra_failures == 0


def test_crash_continues_with_next_input():
    code = "import ctypes\ndef f(x):\n    if x == 1:\n        ctypes.string_at(0)\n    return x"
    r = run(code, inputs=[(1,), (2,)])
    assert r.outputs[0] == PROCESS_DIED and r.outputs[1].startswith("V:")


def test_huge_output_is_discarded():
    r = run("def f(x):\n    for _ in range(200000):\n        print('x' * 1000)\n    return 7", limit=5.0)
    assert r.outputs[0] == run("def f(x):\n    return 7").outputs[0]


def test_non_determinism_seeded_random_but_time_differs():
    rnd = "import random\ndef f(x):\n    return random.random()"
    clock = "import time\ndef f(x):\n    return time.time()"
    a, b = run_jobs([Job("program", rnd, "f", [[1]], [1.0])] * 2, workers=2)
    c, d = run_jobs([Job("program", clock, "f", [[1]], [1.0])] * 2, workers=2)
    assert a.outputs == b.outputs and c.outputs != d.outputs


def test_program_error_at_definition_applies_to_every_input():
    r = run("def f(x)\n    return x", inputs=[(1,), (2,)])
    assert r.outputs == ["EXC:SyntaxError", "EXC:SyntaxError"]
    assert run("def g(x):\n    return x").outputs == ["EXC:KeyError"]


def test_child_runs_in_its_own_process_and_folder():
    code = "import os\ndef f(x):\n    return os.getpid() != x"
    assert run(code, inputs=[(os.getpid(),)]).outputs == run("def f(x):\n    return True").outputs


def test_only_the_call_is_timed_not_hashing_a_huge_value():
    # the call takes about 0.1 s; hashing two million elements takes seconds and must not count as a timeout
    r = run("def f(x):\n    return list(range(2_000_000))", inputs=[(1,), (2,)], limit=0.5)
    assert r.outputs[0].startswith("V:") and r.outputs[0] == r.outputs[1] and not r.cap_hit
    slow = run("import time\ndef f(x):\n    time.sleep(1.0)\n    return 1", inputs=[(1,)], limit=0.3)
    assert slow.outputs == [TIMEOUT]
