"""A small, model-free code-task run folder built from real EvalPlus tasks (for API, analysis and verdict tests).

Small programs are the canonical solution (correct) or a mutated one (usually wrong); labels and visible-example
scores are computed for real in the sandbox; model features are synthetic. ``mock_answers`` gives the mock server's
G replies per task: the small reply, a correct code block and a broken one.
"""

import json
import os
import pickle

import numpy as np

from vte_cascade.tasks.code.data import load_tasks
from vte_cascade.tasks.code.labels import (
    canonical_check,
    deployment_view,
    label_programs,
    p5_score,
    p9_score,
    run_visible,
)

DATA_DIR = os.environ.get("VTE_EVALPLUS_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data/evalplus"))
TASKS = {
    "dev": ["HumanEval/2", "Mbpp/3", "Mbpp/4", "Mbpp/6", "Mbpp/7", "Mbpp/8", "Mbpp/9", "Mbpp/11", "Mbpp/12", "Mbpp/14"],
    "cal": [
        "HumanEval/0",
        "Mbpp/16",
        "Mbpp/17",
        "Mbpp/18",
        "Mbpp/19",
        "Mbpp/20",
        "Mbpp/56",
        "Mbpp/57",
        "Mbpp/58",
        "Mbpp/59",
    ],
    "test": [
        "HumanEval/12",
        "Mbpp/61",
        "Mbpp/62",
        "Mbpp/63",
        "Mbpp/64",
        "Mbpp/65",
        "Mbpp/66",
        "Mbpp/67",
        "Mbpp/68",
        "Mbpp/69",
    ],
}
MUTATIONS = [("return ", "return None if False else 1 + "), ("==", "!="), ("<", ">"), ("+", "-")]


def block(code: str) -> str:
    return f"Here is the solution:\n```python\n{code}\n```\n"


def mutate(code: str, k: int) -> str:
    for a, b in MUTATIONS[k % len(MUTATIONS) :] + MUTATIONS[: k % len(MUTATIONS)]:
        if a in code:
            return code.replace(a, b, 1)
    return code + "\nraise ValueError\n"


def fake_code_run(out: str, judge_tokens: int = 30) -> dict:
    """Write k0/, small/, env_K1.json into ``out``; return the mock answers {user prompt: [replies]}."""
    all_tasks = {t["task_id"]: t for t in load_tasks(DATA_DIR)}
    chosen = [all_tasks[i] for ids in TASKS.values() for i in ids]
    gts = canonical_check(chosen)
    os.makedirs(f"{out}/k0", exist_ok=True)
    os.makedirs(f"{out}/small", exist_ok=True)
    pickle.dump(
        {k: {"expected": g["expected"], "seconds": g["seconds"]} for k, g in gts.items()},
        open(f"{out}/k0/groundtruth.pkl", "wb"),
    )
    files = {
        s: {"path": os.path.join(os.path.abspath(DATA_DIR), f), "sha256": "-", "version": "-"}
        for s, f in (("humaneval", "HumanEvalPlus.jsonl.gz"), ("mbpp", "MbppPlus.jsonl.gz"))
    }
    k0 = {
        "files": files,
        "evalplus": "0.3.1",
        "n_tasks": len(chosen),
        "excluded": {},
        "splits": TASKS,
        "check_V1_data": {
            "sizes": {k: len(v) for k, v in TASKS.items()},
            "disjoint": True,
            "covers_pool": True,
            "excluded": 0,
            "excluded_share": 0.0,
            "ok": True,
        },
        "visible_coverage": {},
        "canonical_infra_failures": 0,
    }
    json.dump(k0, open(f"{out}/k0/k0.json", "w"))
    json.dump({"judge_suffix_tokens": judge_tokens, "small": "fake"}, open(f"{out}/env_K1.json", "w"))
    rng = np.random.default_rng(0)
    timing, answers = {}, {}
    for split, ids in TASKS.items():
        tasks = [all_tasks[i] for i in ids]
        views = [deployment_view(t) for t in tasks]
        bodies = [t["canonical"] if k % 2 == 0 else mutate(t["canonical"], k) for k, t in enumerate(tasks)]
        labels = label_programs(bodies, tasks, gts)
        vis = run_visible(bodies, views)
        sc = [[b, b, mutate(b, 1), b, None] for b in bodies]
        sc_vis = [run_visible(s, [v] * 5) for s, v in zip(sc, views)]
        rows = []
        for i, t in enumerate(tasks):
            text = block(bodies[i])
            answers[views[i]["user_prompt"]] = [text, block(t["canonical"]), block(mutate(t["canonical"], i + 1))]
            rows.append(
                {
                    "qid": i,
                    "id": t["task_id"],
                    "task_id": t["task_id"],
                    "source": t["source"],
                    "entry_point": t["entry_point"],
                    "prompt": views[i]["user_prompt"],
                    "text": text,
                    "program": bodies[i],
                    "answer_none": False,
                    "trunc": False,
                    "len": 120 + i,
                    "len_prompt": 150 + i,
                    "sc_programs": sc[i],
                    "self_lo": float(rng.normal()),
                    "self_case": "yes+no",
                    "S": rng.normal(size=6).tolist(),
                    "Zs": bool(labels[i]["Z"]),
                    "label": labels[i],
                    "n_visible": len(t["visible"]),
                    "visible_small": vis[i],
                    "cpu_vis_sc": float(sum(x["cpu_s"] for x in sc_vis[i] if x)),
                    "p9": p9_score(views[i], vis[i]),
                    "p5": p5_score(views[i], bodies[i], vis[i], sc[i], sc_vis[i]),
                    "automix_samples": [],
                    "p10": float(rng.uniform()),
                    "p10_k32": float(rng.uniform()),
                }
            )
        with open(f"{out}/small/{split}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        np.savez(
            f"{out}/small/{split}.npz",
            S=np.array([r["S"] for r in rows]),
            self_lo=np.array([r["self_lo"] for r in rows]),
            H=rng.normal(size=(len(rows), 16)).astype(np.float32),
            Zs=np.array([r["Zs"] for r in rows], float),
            p5=np.array([r["p5"] for r in rows]),
            p9=np.array([r["p9"] for r in rows]),
            p10=np.array([r["p10"] for r in rows]),
            p10_k32=np.array([r["p10_k32"] for r in rows]),
            len=np.array([r["len"] for r in rows]),
            trunc=np.zeros(len(rows), bool),
        )
        timing[split] = {
            c: {"seconds": 2.0, "n": len(rows), "batch": 4}
            for c in ("greedy", "sc", "tf", "hidden", "automix8", "automix_extra")
        }
    json.dump(timing, open(f"{out}/small/timing.json", "w"))
    json.dump(answers, open(f"{out}/mock_answers.json", "w"))
    return answers
