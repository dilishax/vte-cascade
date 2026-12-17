"""Code task, local stages (Study 3 SPEC Sections 3.1, 3.3, 3.10).

K0 (CPU): EvalPlus files (pinned, hashed), canonical-solution check in the sandbox, exclusions, DEV / CAL / TEST.
K1 (GPU): Qwen2.5-7B-Instruct on every task of DEV, CAL and TEST: greedy reply and program, SC-5, self-verify
log-odds, S1-S6, prompt hidden mean, AutoMix samples (8 primary + 24 more for the k = 32 sensitivity row), and the
sandbox runs (small program on all inputs for Z and D; small and SC programs on the visible examples for P5 / P9).
Every component is saved before the next starts and timed (local cost = seconds x rent). Resumable per (set,
component). Outputs: ``<out>/k0/``, ``<out>/small/<set>.jsonl`` and ``.npz``, ``<out>/small/timing.json``.
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import shutil
import sys
import time
import traceback
from dataclasses import dataclass

import numpy as np

from ..automix import self_verify as automix
from ..providers.local.generation import SC_SAMPLES, generate_batched, sample_seed
from ..providers.local.run_dir import RunDir
from ..registration.prediction_files import to_json_value
from ..tasks.code.data import (
    CODE_JUDGE_TEXT,
    DATASET_FILES,
    check_splits,
    ensure_dataset_files,
    load_tasks,
    split_tasks,
)
from ..tasks.code.labels import (
    canonical_check,
    deployment_view,
    extract_program,
    label_programs,
    p5_score,
    p9_score,
    run_visible,
)

SMALL_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = 768  # SPEC 2.2
INITIAL_BATCH = {"greedy": 32, "tf": 8, "hidden": 16, "automix_questions": 4}
SMOKE_TASKS = 6
SPLIT_NAMES = ("dev", "cal", "test")


@dataclass
class CodeLocalConfig:
    """Settings of one K0 + K1 run (defaults = the pre-registered full run)."""

    out_dir: str
    data_dir: str = "data/evalplus"
    smoke: bool = False
    model: str = SMALL_MODEL
    device: str = "cuda:0"
    dtype: str = "float16"
    max_new_tokens: int = MAX_NEW_TOKENS
    tasks_per_set: int | None = None  # None = all; smoke default 6
    workers: int | None = None  # sandbox processes (default: half the cores)
    automix_k_extra: int = automix.K_CODE_SENSITIVITY - automix.K_PRIMARY

    def __post_init__(self):
        if self.smoke and self.tasks_per_set is None:
            self.tasks_per_set = SMOKE_TASKS


# ---------------------------------------------------------------- K0
def stage_k0(cfg: CodeLocalConfig, run: RunDir) -> dict:
    """Data, canonical check, exclusions and splits; saved in ``<out>/k0/``. Returns the K0 record."""
    os.makedirs(f"{run.path}/k0", exist_ok=True)
    record = run.load_json("k0/k0.json")
    if record is not None:
        return record
    ensure_dataset_files(cfg.data_dir)
    for meta in DATASET_FILES.values():  # the run folder keeps its own copy (analysis on another machine)
        shutil.copy(os.path.join(cfg.data_dir, meta["file"]), f"{run.path}/k0/{meta['file']}")
    files = ensure_dataset_files(f"{run.path}/k0")
    tasks = load_tasks(f"{run.path}/k0")
    start = time.time()
    gts = canonical_check(tasks, cfg.workers)
    excluded = {tid: g["reason"] for tid, g in gts.items() if not g["ok"]}
    pool = [t["task_id"] for t in tasks if t["task_id"] not in excluded]
    splits = split_tasks(pool)
    check = check_splits(splits, len(pool), len(excluded))
    with open(f"{run.path}/k0/groundtruth.pkl", "wb") as f:
        pickle.dump({tid: {"expected": g["expected"], "seconds": g["seconds"]} for tid, g in gts.items() if g["ok"]}, f)
    record = {
        "files": files,
        "evalplus": _version("evalplus"),
        "n_tasks": len(tasks),
        "n_per_source": {s: sum(t["source"] == s for t in tasks) for s in ("humaneval", "mbpp")},
        "excluded": excluded,
        "canonical_infra_failures": sum(g["infra_failures"] for g in gts.values()),
        "canonical_check_seconds": time.time() - start,
        "splits": splits,
        "check_V1_data": check,
        "visible_coverage": {
            name: float(np.mean([bool(t["visible"]) for t in tasks if t["task_id"] in set(ids)]))
            for name, ids in splits.items()
        },
        "machine": platform.node(),
        "network_block": "",
    }
    run.dump_json(record, "k0/k0.json")
    run.log(
        f"K0: {len(tasks)} tasks, excluded {len(excluded)} {sorted(excluded)}, splits {check['sizes']},"
        f" ok {check['ok']}"
    )
    if not check["ok"]:
        raise RuntimeError(f"check V1 (data) failed: {check}")
    return record


def _version(package: str) -> str:
    from importlib.metadata import version

    try:
        return version(package)
    except Exception as e:  # pragma: no cover
        return f"unknown ({e})"


def load_k0(out_dir: str, prefer_local: bool = True) -> tuple[dict, dict, dict]:
    """(K0 record, tasks by id, ground truth by id) of a run folder.

    With ``prefer_local`` the ground truth re-computed on this machine (``local/groundtruth.pkl``, SPEC_DEVIATIONS
    D4) is used when it exists.
    """
    record = json.load(open(f"{out_dir}/k0/k0.json"))
    copy = f"{out_dir}/k0/{DATASET_FILES['humaneval']['file']}"
    data_dir = f"{out_dir}/k0" if os.path.exists(copy) else os.path.dirname(record["files"]["humaneval"]["path"])
    tasks = {t["task_id"]: t for t in load_tasks(data_dir)}
    local = f"{out_dir}/local/groundtruth.pkl"
    gts = pickle.load(open(local if prefer_local and os.path.exists(local) else f"{out_dir}/k0/groundtruth.pkl", "rb"))
    return record, tasks, gts


# ---------------------------------------------------------------- K1
class CodeLocalPipeline:
    """Study 3 local stages: K0 (data, canonical check, splits) and K1 (small model, local scores, AutoMix, timing)."""

    def __init__(self, cfg: CodeLocalConfig):
        self.cfg = cfg
        self.run = RunDir(cfg.out_dir)
        os.makedirs(f"{cfg.out_dir}/small/_work", exist_ok=True)

    def load_model(self) -> None:
        import torch
        import transformers

        from ..providers.local import models

        self.torch = torch
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[self.cfg.dtype]
        self.tok, self.mod = models.load_model(self.cfg.model, self.cfg.device, dtype)
        self.stop_ids = models.stop_ids_for((self.tok, self.mod))
        self.judge = models.judge_suffix_ids(self.tok, CODE_JUDGE_TEXT)
        self.prompt_ids = lambda text: models.user_prompt_ids(self.tok, text)
        torch.set_grad_enabled(False)
        env = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "evalplus": _version("evalplus"),
            "small": self.cfg.model,
            "dtype": self.cfg.dtype,
            "device": self.cfg.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "smoke": self.cfg.smoke,
            "tasks_per_set": self.cfg.tasks_per_set,
            "max_new_tokens": self.cfg.max_new_tokens,
            "judge_suffix": self.tok.decode(self.judge),
            "judge_suffix_tokens": len(self.judge),
        }
        self.run.dump_json(env, "env_K1.json")
        self.run.log(f"model {self.cfg.model} loaded ({dtype}); judge suffix {env['judge_suffix']!r}")

    def timed(self, fn):
        cuda = self.torch.cuda.is_available()
        if cuda:
            self.torch.cuda.synchronize()
        start = time.time()
        result = fn()
        if cuda:
            self.torch.cuda.synchronize()
        return result, time.time() - start

    def component(self, split: str, name: str, n: int, fn, gpu: bool = True):
        """Run and save one component once; record its seconds in ``small/timing.json``."""
        path = f"{self.run.path}/small/_work/{split}_{name}.json"
        if os.path.exists(path):
            return json.load(open(path))
        start = time.time()
        (result, batch, extra), seconds = self.timed(fn) if gpu else ((fn()), time.time() - start)
        tmp = path + ".tmp"
        json.dump(result, open(tmp, "w"), default=to_json_value)
        os.replace(tmp, path)
        timing = self.run.load_json("small/timing.json", {})
        timing.setdefault(split, {})[name] = {"seconds": seconds, "n": n, "batch": batch} | (extra or {})
        self.run.dump_json(timing, "small/timing.json")
        self.run.log(f"  {split} {name}: {seconds:.1f} s for {n} tasks (batch {batch})")
        return result

    def run_split(self, split: str, items: list[dict], gts: dict, few_shot: list[dict] | None) -> list[dict]:
        """Every SPEC 3.3 component for one set (``items`` = full tasks; hidden parts only reach the labels)."""
        from ..core.verifier import hidden_mean_batch, teacher_forced_batch
        from ..providers.local.models import DecodeConfig

        cfg = self.cfg
        n = len(items)
        log = self.run.log
        views = [deployment_view(t) for t in items]
        prompts = [self.prompt_ids(v["user_prompt"]) for v in views]
        decode = DecodeConfig(self.stop_ids, cfg.max_new_tokens)

        def greedy():
            results, bs = generate_batched(self.tok, self.mod, prompts, INITIAL_BATCH["greedy"], decode, log)
            return [[x[0], x[2]] for x in results], bs, {"tokens": sum(len(x[0]) for x in results)}

        answers = self.component(split, "greedy", n, greedy)
        texts = [self.tok.decode(a[0], skip_special_tokens=True) for a in answers]
        programs = [extract_program(t, v["entry_point"]) for t, v in zip(texts, views)]

        def samples():
            seeds = [sample_seed(f"K:{v['task_id']}", k) for v in views for k in range(SC_SAMPLES)]
            results, bs = generate_batched(
                self.tok,
                self.mod,
                [p for p in prompts for _ in range(SC_SAMPLES)],
                INITIAL_BATCH["greedy"],
                decode,
                log,
                seeds=seeds,
            )
            out = [[results[i * SC_SAMPLES + k][0] for k in range(SC_SAMPLES)] for i in range(n)]
            return out, bs, {"tokens": sum(len(x[0]) for x in results)}

        sc = self.component(split, "sc", n, samples)
        sc_texts = [[self.tok.decode(o, skip_special_tokens=True) for o in row] for row in sc]
        sc_programs = [[extract_program(t, v["entry_point"]) for t in row] for row, v in zip(sc_texts, views)]

        def teacher_forced():
            results, bs = teacher_forced_batch(
                self.mod,
                self.tok,
                [(prompts[i], answers[i][0]) for i in range(n)],
                self.judge,
                INITIAL_BATCH["tf"],
                log,
            )
            return [[x[0], x[2], x[3], x[4]] for x in results], bs, None

        tf = self.component(split, "tf", n, teacher_forced)

        def hidden():
            results, bs = hidden_mean_batch(self.mod, prompts, INITIAL_BATCH["hidden"], log)
            return results, bs, None

        hidden_means = self.component(split, "hidden", n, hidden)

        def execute_labels():  # evaluation only (Z, D): not a method cost
            labels = label_programs(programs, items, gts, cfg.workers)
            return labels, cfg.workers, {"cpu_s": sum(x.get("cpu_s", 0.0) for x in labels)}

        labels = self.component(split, "exec_labels", n, execute_labels, gpu=False)

        def execute_visible():  # P5 / P9 / P8 / P11 cost: sandbox CPU seconds
            small_vis = run_visible(programs, views, cfg.workers)
            flat = run_visible([p for row in sc_programs for p in row], [v for v in views for _ in range(SC_SAMPLES)])
            sc_vis = [flat[i * SC_SAMPLES : (i + 1) * SC_SAMPLES] for i in range(n)]
            cpu_small = sum(x["cpu_s"] for x in small_vis if x)
            cpu_sc = sum(x["cpu_s"] for row in sc_vis for x in row if x)
            return [small_vis, sc_vis], cfg.workers, {"cpu_s_small": cpu_small, "cpu_s_sc": cpu_sc}

        small_vis, sc_vis = self.component(split, "exec_visible", n, execute_visible, gpu=False)
        rows = []
        for i, t in enumerate(items):
            rows.append(
                {
                    "qid": i,
                    "id": t["task_id"],
                    "task_id": t["task_id"],
                    "source": t["source"],
                    "entry_point": t["entry_point"],
                    "prompt": views[i]["user_prompt"],
                    "text": texts[i],
                    "program": programs[i],
                    "answer_none": programs[i] is None,
                    "trunc": bool(answers[i][1]),
                    "len": len(answers[i][0]),
                    "len_prompt": len(prompts[i]),
                    "sc_programs": sc_programs[i],
                    "self_lo": tf[i][2],
                    "self_case": tf[i][3],
                    "S": tf[i][0],
                    "Zs": bool(labels[i]["Z"]),
                    "label": labels[i],
                    "n_visible": len(t["visible"]),
                    "visible_small": small_vis[i],
                    "cpu_vis_sc": float(sum(x["cpu_s"] for x in sc_vis[i] if x)),
                    "p9": p9_score(views[i], small_vis[i]),
                    "p5": p5_score(views[i], programs[i], small_vis[i], sc_programs[i], sc_vis[i]),
                }
            )
        if few_shot is None:  # DEV: the AutoMix examples come from these rows
            few_shot = self.few_shot_examples(rows)
        prefix = automix.few_shot_prefix(few_shot)
        suffixes = [automix.verifier_prompt("", r["prompt"], r["text"]) for r in rows]

        def automix_run(first: int, k: int):
            def fn():
                seeds = [[sample_seed(f"AM:{r['task_id']}", j) for j in range(first, first + k)] for r in rows]
                out = automix.generate_samples(
                    self.tok, self.mod, prefix, suffixes, seeds, INITIAL_BATCH["automix_questions"], log=log
                )
                return out, INITIAL_BATCH["automix_questions"], {"k": k}

            return fn

        am8 = self.component(split, "automix8", n, automix_run(0, automix.K_PRIMARY))
        am_extra = self.component(split, "automix_extra", n, automix_run(automix.K_PRIMARY, cfg.automix_k_extra))
        for i, r in enumerate(rows):
            r["automix_samples"] = am8[i] + am_extra[i]
            r["p10"] = automix.fraction_correct(am8[i])
            r["p10_k32"] = automix.fraction_correct(am8[i] + am_extra[i])
        tmp = f"{self.run.path}/small/{split}.jsonl.tmp"
        with open(tmp, "w") as f:
            for row in rows:
                f.write(json.dumps(row, default=to_json_value) + "\n")
        os.replace(tmp, f"{self.run.path}/small/{split}.jsonl")
        np.savez_compressed(
            f"{self.run.path}/small/{split}.npz",
            S=np.array([r["S"] for r in rows], float),
            self_lo=np.array([r["self_lo"] for r in rows], float),
            H=np.array(hidden_means, np.float32),
            Zs=np.array([r["Zs"] for r in rows], float),
            p5=np.array([r["p5"] for r in rows], float),
            p9=np.array([r["p9"] for r in rows], float),
            p10=np.array([r["p10"] for r in rows], float),
            p10_k32=np.array([r["p10_k32"] for r in rows], float),
            len=np.array([r["len"] for r in rows]),
            trunc=np.array([r["trunc"] for r in rows]),
        )
        self.run.dump_json({"few_shot_task_ids": [x["task_id"] for x in few_shot]}, f"small/automix_{split}.json")
        log(
            f"{split}: n {n}, pass@1 small {np.mean([r['Zs'] for r in rows]):.3f}, None"
            f" {np.mean([r['answer_none'] for r in rows]):.3f}, trunc {np.mean([r['trunc'] for r in rows]):.3f},"
            f" P9 {np.mean([r['p9'] for r in rows]):.3f}, P10 {np.mean([r['p10'] for r in rows]):.3f}"
        )
        return rows

    def few_shot_examples(self, dev_rows: list[dict]) -> list[dict]:
        """SPEC 3.6 rule on DEV; smoke runs with too few correct / wrong tasks take what exists (logged)."""
        try:
            idx = automix.choose_few_shot(dev_rows)
        except ValueError as e:
            if not self.cfg.smoke:
                raise
            self.run.log(f"smoke: {e}; using the available DEV tasks")
            idx = [i for i, r in enumerate(dev_rows) if r["Zs"]][:2] + [
                i for i, r in enumerate(dev_rows) if not r["Zs"]
            ][:2]
            idx = sorted(idx)
        return [
            {
                "task_id": dev_rows[i]["task_id"],
                "question": dev_rows[i]["prompt"],
                "answer": dev_rows[i]["text"],
                "correct": dev_rows[i]["Zs"],
            }
            for i in idx
        ]

    def run_all(self) -> int:
        self.run.stage = "K0"
        try:
            record = stage_k0(self.cfg, self.run)
            self.run.status("K0", "DONE")
        except BaseException as e:
            self.run.log(traceback.format_exc())
            self.run.status("K0", "FAILED", f"{type(e).__name__}: {str(e)[:200]}")
            return 1
        self.run.stage = "K1"
        try:
            _, tasks, gts = load_k0(self.cfg.out_dir)
            self.load_model()
            few_shot = None
            limit = self.cfg.tasks_per_set
            for split in SPLIT_NAMES:
                ids = record["splits"][split][:limit] if limit else record["splits"][split]
                if split == "test":
                    with open(f"{self.run.path}/test_loads.log", "a") as f:
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} stage=K1 ran the small model on TEST\n")
                rows = self.run_split(split, [tasks[i] for i in ids], gts, few_shot)
                if split == "dev":
                    few_shot = self.few_shot_examples(rows)
                    self.run.dump_json(few_shot, "small/automix_few_shot.json")
            self.run.mark_done("K1", time.time() - self.run.t0)
        except BaseException as e:
            self.run.log(traceback.format_exc())
            self.run.status("K1", "FAILED", f"{type(e).__name__}: {str(e)[:200]}".replace("\n", " "))
            return 1
        return 0


def smoke_check(out_dir: str) -> bool:
    """One final line ``SMOKE PASS`` / ``SMOKE FAIL: <reason>`` after a K1 smoke run."""
    status = open(f"{out_dir}/STATUS.txt").read() if os.path.exists(f"{out_dir}/STATUS.txt") else ""
    if "K1 DONE" not in status:
        failed = [line for line in status.splitlines() if "FAILED" in line][-1:] or "see logs"
        print(f"SMOKE FAIL: K1 not done ({failed})")
        return False
    problems = []
    k0 = json.load(open(f"{out_dir}/k0/k0.json"))
    for split in SPLIT_NAMES:
        rows = [json.loads(line) for line in open(f"{out_dir}/small/{split}.jsonl")]
        z = np.load(f"{out_dir}/small/{split}.npz")
        if not (np.all(np.isfinite(z["S"])) and np.all(np.isfinite(z["H"])) and len(rows) == len(z["S"])):
            problems.append(f"{split}: non-finite features or size mismatch")
        infra = sum(r["label"]["n_infra"] for r in rows)
        if infra:
            problems.append(f"{split}: {infra} sandbox infrastructure failures")
        blocks = {r["label"].get("network", "") for r in rows if r["program"]}
        if any(not b.startswith("seccomp") for b in blocks):
            problems.append(f"{split}: network not blocked in the sandbox ({sorted(blocks)})")
        print(
            f"  {split}: n {len(rows)} pass@1 {np.mean([r['Zs'] for r in rows]):.2f} None"
            f" {np.mean([r['answer_none'] for r in rows]):.2f} trunc {np.mean([r['trunc'] for r in rows]):.2f}"
            f" P9 {np.mean([r['p9'] for r in rows]):.2f} P10 {np.mean([r['p10'] for r in rows]):.2f}"
            f" network {sorted({r['label'].get('network', '') for r in rows if r['label'].get('network')})}"
        )
    print(f"  K0: excluded {len(k0['excluded'])}, splits {k0['check_V1_data']['sizes']}")
    timing = json.load(open(f"{out_dir}/small/timing.json"))
    per_task = sum(v["seconds"] / v["n"] for t in timing.values() for v in t.values()) / len(timing)
    n_full = sum(k0["check_V1_data"]["sizes"].values())
    print(f"  estimated full K1 time: {per_task * n_full / 3600:.1f} h ({per_task:.1f} s per task x {n_full} tasks)")
    if problems:
        print("SMOKE FAIL: " + "; ".join(problems))
        return False
    open(f"{out_dir}/SMOKE_PASS", "w").write("K1 smoke passed\n")
    print("SMOKE PASS")
    return True


def main(cfg: CodeLocalConfig) -> None:
    """Run K0 and K1 with ``cfg``; exit code 0 when done."""
    sys.exit(CodeLocalPipeline(cfg).run_all())
