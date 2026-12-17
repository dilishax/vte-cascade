"""Code-task labels on real EvalPlus tasks: canonical check, D = 0 implies equal Z, Z = official EvalPlus Z,
visible examples, and the hidden-test guard of the scores (Study 3 SPEC Sections 2.4-2.7)."""

import os

import pytest

from vte_cascade.tasks.code.data import load_tasks, split_tasks, visible_examples
from vte_cascade.tasks.code.labels import (
    HiddenTestsError,
    canonical_check,
    deployment_view,
    disagreement,
    extract_program,
    label_programs,
    official_z,
    p5_score,
    p9_score,
    run_visible,
)

DATA_DIR = os.environ.get("VTE_EVALPLUS_DIR", "data/evalplus")
TASK_IDS = [
    "HumanEval/0",
    "HumanEval/2",
    "HumanEval/12",
    "HumanEval/32",
    "HumanEval/53",
    "Mbpp/2",
    "Mbpp/3",
    "Mbpp/4",
    "Mbpp/17",
    "Mbpp/581",
    "Mbpp/603",
    "Mbpp/12",
]
# evalplus 0.3.1 unsafe_execute: the find_zero oracle ends with `continue` before the progress counter, so the
# official evaluator fails every program on this task (our Z applies the oracle as intended)
OFFICIAL_NEVER_PASSES = "HumanEval/32"
MUTATIONS = [
    ("+ 1", "+ 2"),
    ("<", "<="),
    (">", ">="),
    ("True", "False"),
    ("==", "!="),
    ("0", "1"),
    ("sorted(", "list("),
    ("return ", "return 0 or "),
]


@pytest.fixture(scope="module")
def tasks():
    by_id = {t["task_id"]: t for t in load_tasks(DATA_DIR)}
    return [by_id[i] for i in TASK_IDS if i in by_id]


@pytest.fixture(scope="module")
def gts(tasks):
    return canonical_check(tasks)


def programs_for(task):
    body = task["canonical"]
    out = [body, body + "\n# a comment changes the text, not the behaviour\n", "def wrong(:\n"]
    out += [body.replace(a, b, 1) for a, b in MUTATIONS if a in body[len(task["prompt"]) :]]
    out.append(
        body.replace(
            f"def {task['entry_point']}(",
            f"def {task['entry_point']}(*args):\n    while True:\n        pass\ndef _unused(",
            1,
        )
    )
    return out


@pytest.mark.datasets
def test_pool_and_split():
    all_tasks = load_tasks(DATA_DIR)
    assert len(all_tasks) == 542
    splits = split_tasks([t["task_id"] for t in all_tasks])
    assert [len(splits[k]) for k in ("dev", "cal", "test")] == [100, 200, 242]
    assert splits == split_tasks(list(reversed([t["task_id"] for t in all_tasks])))
    srcs = {k: {i.split("/")[0] for i in v} for k, v in splits.items()}
    assert all(s == {"HumanEval", "Mbpp"} for s in srcs.values())


@pytest.mark.datasets
def test_canonical_solutions_pass(tasks, gts):
    assert all(gts[t["task_id"]]["ok"] for t in tasks)


@pytest.mark.datasets
def test_d0_implies_equal_z_and_official_agreement(tasks, gts):
    progs = [programs_for(t) for t in tasks]
    flat_tasks = [t for t, ps in zip(tasks, progs) for _ in ps]
    labels = label_programs([p for ps in progs for p in ps], flat_tasks, gts)
    official = official_z(tasks, progs)
    k, n_d0_distinct, n_pairs = 0, 0, 0
    for t, ps, off in zip(tasks, progs, official):
        lab = labels[k : k + len(ps)]
        k += len(ps)
        assert lab[0]["Z"] and lab[1]["Z"] and not lab[2]["Z"], t["task_id"]
        if t["task_id"] == OFFICIAL_NEVER_PASSES:
            assert not any(off)
        else:
            assert [x["Z"] for x in lab] == off, (t["task_id"], [x["Z"] for x in lab], off)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                n_pairs += 1
                if disagreement(lab[i], lab[j]) == 0:
                    assert lab[i]["Z"] == lab[j]["Z"]
                    n_d0_distinct += ps[i] != ps[j]
    assert n_d0_distinct >= len(tasks) and n_pairs > 100


@pytest.mark.datasets
def test_visible_examples_and_scores(tasks):
    he = next(t for t in tasks if t["task_id"] == "HumanEval/2")
    mb = next(t for t in tasks if t["task_id"] == "Mbpp/2")
    assert he["visible"] == [{"expr": "truncate_number(3.5)", "want": "0.5", "assert_expr": None}]
    assert mb["visible"][0]["expr"].startswith("set(similar_elements(")
    views = [deployment_view(he), deployment_view(mb)]
    good = [he["canonical"], mb["canonical"]]
    bad = [he["canonical"].replace("number - int(number)", "number"), mb["canonical"].replace("&", "|")]
    vis_good, vis_bad = run_visible(good, views), run_visible(bad, views)
    assert [p9_score(v, x) for v, x in zip(views, vis_good)] == [1.0, 1.0]
    assert [p9_score(v, x) for v, x in zip(views, vis_bad)] == [0.0, 0.0]
    samples = [good[0], bad[0], None, good[0], good[0]]
    sample_vis = run_visible(samples, [views[0]] * 5)
    assert p5_score(views[0], good[0], vis_good[0], samples, sample_vis) == 0.6
    assert p9_score(views[0], None) == 0.0


@pytest.mark.datasets
def test_scores_refuse_hidden_tests(tasks):
    full = tasks[0]
    with pytest.raises(HiddenTestsError):
        p9_score(full, {"passed": [True]})
    with pytest.raises(HiddenTestsError):
        p5_score(full, "x", {"outputs": []}, [], [])
    with pytest.raises(HiddenTestsError):
        run_visible(["def f(): pass"], [full])
    assert not ({"base_input", "plus_input", "canonical"} & set(deployment_view(full)))


def test_visible_parsing_without_data():
    he = '''def f(x):\n    """Add one.\n    >>> f(1)\n    2\n    >>> f(2)\n    3\n    """\n'''
    assert [e["expr"] for e in visible_examples("humaneval", he)] == ["f(1)", "f(2)"]
    mb = '"""\nWrite f.\nassert math.isclose(f(1), 2.0, rel_tol=0.001)\nassert not f(0)\n"""\n'
    ex = visible_examples("mbpp", mb)
    assert [e["expr"] for e in ex] == ["math.isclose(f(1), 2.0, rel_tol=0.001)", "not f(0)"]
    assert visible_examples("humaneval", "def f():\n    '''For example: f() == 1'''\n") == []


def test_extract_program():
    reply = "Here:\n```python\nimport math\n\ndef f(x):\n    return math.sqrt(x)\n\nprint(f(4))\n```\nDone."
    code = extract_program(reply, "f")
    assert "def f(x)" in code and "import math" in code and "print(" not in code
    assert extract_program("no code here", "f") is None and extract_program(None, "f") is None


def test_canonical_check_excludes_solutions_that_fail_our_z():
    def task(tid, body):
        return {
            "task_id": tid,
            "source": "humaneval",
            "entry_point": "f",
            "canonical": body,
            "atol": 0,
            "base_input": [[1], [2]],
            "plus_input": [[3]],
        }

    tasks = [
        task("ok", "def f(x):\n    return x * 2.5"),
        task("clock", "import time\ndef f(x):\n    return time.perf_counter()"),
        task("raises", "def f(x):\n    return 1 / (x - 3)"),
    ]
    gts = canonical_check(tasks)
    assert gts["ok"]["ok"] and gts["ok"]["expected"]["base"] == [2.5, 5.0]
    assert not gts["clock"]["ok"] and "fails our Z comparison" in gts["clock"]["reason"]
    assert not gts["raises"]["ok"] and "ZeroDivisionError" in gts["raises"]["reason"]
