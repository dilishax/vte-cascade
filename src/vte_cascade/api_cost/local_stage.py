"""Study 2 local small-model stage C1 (Study 2 SPEC 5.5): Qwen2.5-7B-Instruct on DEV, CAL and TEST of
GSM8K, MATH and TriviaQA.

Per question: greedy answer, SC-5 samples, self-verify log-odds, S1-S6 features, prompt hidden mean.
Per component the batched GPU seconds are measured (local cost = seconds x rent). This is the only
stage that loads the TEST sets (logged in ``test_loads.log``). Resumable per (dataset, set, component).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from ..providers.local.generation import SC_SAMPLES, generate_batched, sample_seed
from ..providers.local.run_dir import RunDir
from ..registration.prediction_files import to_json_value
from ..tasks.answers import DATASETS, answers_equal, is_correct, parse_answer, short_answer_prompt, task_prompt
from ..tasks.loaders import check_api_cost_data, load_api_cost_dataset

SMALL_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = {"gsm8k": 1024, "math": 2048, "triviaqa": 64}  # SPEC 5.4
INITIAL_BATCH = {"greedy": {"gsm8k": 48, "math": 24, "triviaqa": 128}, "tf": 16, "hidden": 32}
SMOKE_QUESTIONS = 8


@dataclass
class ApiCostLocalConfig:
    """Settings of one C1 run (defaults = the pre-registered full run)."""

    out_dir: str
    smoke: bool = False
    model: str = SMALL_MODEL
    device: str = "cuda:0"
    dtype: str = "float16"
    max_new_tokens: dict = field(default_factory=lambda: dict(MAX_NEW_TOKENS))
    datasets: list = field(default_factory=lambda: list(DATASETS))
    questions_per_set: int | None = None  # None = all (full run); smoke default 8
    revision: str | None = None

    def __post_init__(self):
        if self.smoke and self.questions_per_set is None:
            self.questions_per_set = SMOKE_QUESTIONS


class ApiCostLocalPipeline:
    """Study 2 local stage C1: small-model answers, SC-5 samples, self-verify, scores and timing per dataset and set."""

    def __init__(self, cfg: ApiCostLocalConfig):
        self.cfg = cfg
        self.run = RunDir(cfg.out_dir)
        os.makedirs(f"{cfg.out_dir}/small", exist_ok=True)

    def load_model(self) -> None:
        import torch
        import transformers

        from ..providers.local import models

        self.torch = torch
        cfg = self.cfg
        env = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "small": cfg.model,
            "maxnew": cfg.max_new_tokens,
            "smoke": cfg.smoke,
            "n_per_set": cfg.questions_per_set,
            "datasets": cfg.datasets,
            "device": cfg.device,
        }
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            try:
                env["driver"] = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                ).stdout.strip()
            except Exception as e:
                env["driver"] = str(e)
        try:
            from importlib.metadata import version

            for p in ("datasets", "math-verify", "scikit-learn", "numpy"):
                env[p] = version(p)
        except Exception as e:
            env["versions_error"] = str(e)
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[cfg.dtype]
        pinned = {"revision": cfg.revision} if cfg.revision else {}
        self.run.dump_json(env | pinned, "env_C1.json")
        self.tok, self.mod = models.load_model(cfg.model, cfg.device, dtype, **pinned)
        self.stop_ids = models.stop_ids_for((self.tok, self.mod))
        self.judge = models.judge_suffix_ids(self.tok)
        self.prompt_ids = lambda text: models.user_prompt_ids(self.tok, text)
        torch.set_grad_enabled(False)
        self.run.log(
            f"model {cfg.model} loaded ({dtype}); stop ids {sorted(self.stop_ids)}; judge suffix"
            f" {self.tok.decode(self.judge)!r}"
        )

    def timed_seconds(self, fn):
        cuda = self.torch.cuda.is_available()
        if cuda:
            self.torch.cuda.synchronize()
        start = time.time()
        result = fn()
        if cuda:
            self.torch.cuda.synchronize()
        return result, time.time() - start

    def run_set(self, dataset: str, split: str, items: list[dict]) -> None:
        """All SPEC 5.5 components for one (dataset, set); each component is saved before the next starts."""
        from ..core.verifier import hidden_mean_batch, teacher_forced_batch
        from ..providers.local.models import DecodeConfig

        out = self.run.path
        work = f"{out}/small/_work/{dataset}_{split}"
        os.makedirs(os.path.dirname(work), exist_ok=True)
        timing = self.run.load_json("small/timing.json", {})
        set_timing = timing.setdefault(dataset, {}).setdefault(split, {})
        prompts = [self.prompt_ids(task_prompt(dataset, r["question"])) for r in items]
        n = len(prompts)
        decode = DecodeConfig(self.stop_ids, self.cfg.max_new_tokens[dataset])
        log = self.run.log

        def component(name, fn):
            path = f"{work}_{name}.json"
            if os.path.exists(path):
                return json.load(open(path))
            (result, batch, tokens), seconds = self.timed_seconds(fn)
            json.dump(result, open(path + ".tmp", "w"), default=to_json_value)
            os.replace(path + ".tmp", path)
            set_timing[name] = {"seconds": seconds, "n": n, "batch": batch, "tokens": tokens}
            self.run.dump_json(timing, "small/timing.json")
            log(f"  {dataset}/{split} {name}: {seconds:.1f} s for {n} questions (batch {batch}, {tokens} tokens)")
            return result

        def greedy():
            results, bs = generate_batched(self.tok, self.mod, prompts, INITIAL_BATCH["greedy"][dataset], decode, log)
            return [[x[0], x[2]] for x in results], bs, sum(len(x[0]) for x in results)

        answers = component("greedy", greedy)

        def samples():
            seeds = [sample_seed(f"C:{dataset}:{split}:{r['id']}", k) for r in items for k in range(SC_SAMPLES)]
            results, bs = generate_batched(
                self.tok,
                self.mod,
                [p for p in prompts for _ in range(SC_SAMPLES)],
                INITIAL_BATCH["greedy"][dataset],
                decode,
                log,
                seeds=seeds,
            )
            return (
                [[results[i * SC_SAMPLES + k][0] for k in range(SC_SAMPLES)] for i in range(n)],
                bs,
                sum(len(x[0]) for x in results),
            )

        sc = component("sc", samples)

        def teacher_forced():
            results, bs = teacher_forced_batch(
                self.mod,
                self.tok,
                [(prompts[i], answers[i][0]) for i in range(n)],
                self.judge,
                INITIAL_BATCH["tf"],
                log,
            )
            return (
                [[x[0], x[2], x[3], x[4]] for x in results],
                bs,
                sum(len(prompts[i]) + len(answers[i][0]) + len(self.judge) for i in range(n)),
            )

        tf = component("tf", teacher_forced)

        def hidden():
            results, bs = hidden_mean_batch(self.mod, prompts, INITIAL_BATCH["hidden"], log)
            return results, bs, sum(map(len, prompts))

        hidden_means = component("hidden", hidden)
        rows = []
        for i, r in enumerate(items):
            text = self.tok.decode(answers[i][0], skip_special_tokens=True)
            answer = parse_answer(dataset, text)
            sample_answers = [parse_answer(dataset, self.tok.decode(o, skip_special_tokens=True)) for o in sc[i]]
            rows.append(
                {
                    "qid": i,
                    "id": r["id"],
                    "question": r["question"],
                    "gold": r["gold"],
                    "prompt": task_prompt(dataset, r["question"]),
                    "short_prompt": short_answer_prompt(dataset, r["question"]),
                    "text": text,
                    "answer": answer,
                    "Zs": bool(is_correct(dataset, answer, r["gold"])),
                    "trunc": bool(answers[i][1]),
                    "len": len(answers[i][0]),
                    "len_prompt": len(prompts[i]),
                    "sc_answers": sample_answers,
                    "sc_share": float(np.mean([answers_equal(dataset, answer, x) for x in sample_answers])),
                    "self_lo": tf[i][2],
                    "self_case": tf[i][3],
                    "S": tf[i][0],
                    "nobox_s": tf[i][1],
                }
            )
        with open(f"{out}/small/{dataset}_{split}.jsonl.tmp", "w") as f:
            for row in rows:
                f.write(json.dumps(row, default=to_json_value) + "\n")
        os.replace(f"{out}/small/{dataset}_{split}.jsonl.tmp", f"{out}/small/{dataset}_{split}.jsonl")
        np.savez_compressed(
            f"{out}/small/{dataset}_{split}.npz",
            S=np.array([r["S"] for r in rows], float),
            self_lo=np.array([r["self_lo"] for r in rows], float),
            sc_share=np.array([r["sc_share"] for r in rows]),
            H=np.array(hidden_means, np.float32),
            Zs=np.array([r["Zs"] for r in rows], float),
            len=np.array([r["len"] for r in rows]),
            trunc=np.array([r["trunc"] for r in rows]),
        )
        log(
            f"{dataset}/{split}: n {n}, acc small {np.mean([r['Zs'] for r in rows]):.3f}, trunc"
            f" {np.mean([r['trunc'] for r in rows]):.3f}, parse-fail"
            f" {np.mean([r['answer'] is None for r in rows]):.3f}, SC share"
            f" {np.mean([r['sc_share'] for r in rows]):.3f}"
        )

    def stage_c1(self, dataset: str) -> None:
        """Load and check one dataset (check C6'), then run every set that is not done yet."""
        sets = load_api_cost_dataset(dataset, "C1", log_path=f"{self.run.path}/test_loads.log")
        check = check_api_cost_data(dataset, sets)
        checks = self.run.load_json("checks_C1.json", {})
        checks[dataset] = check
        self.run.dump_json(checks, "checks_C1.json")
        self.run.log(f"C6' data {dataset}: {check}")
        if not check["ok"]:
            raise RuntimeError(f"C6' data check failed for {dataset}: {check}")
        limit = self.cfg.questions_per_set
        for split in ("dev", "cal", "test"):
            if os.path.exists(f"{self.run.path}/small/{dataset}_{split}.npz"):
                self.run.log(f"{dataset}/{split} already done")
                continue
            self.run_set(dataset, split, sets[split][:limit] if limit else sets[split])

    def run_all(self) -> int:
        self.run.stage = "C0"
        self.run.log(
            f"pilot v8.1 Part C local stage, out={self.cfg.out_dir}, smoke={self.cfg.smoke}, small={self.cfg.model}, "
            f"datasets={self.cfg.datasets}"
        )
        try:
            self.load_model()
        except BaseException as e:
            self.run.log(traceback.format_exc())
            self.run.status("C0", "FAILED", f"{type(e).__name__}: {str(e)[:200]}")
            return 1
        for dataset in self.cfg.datasets:
            stage = f"C1_{dataset}"
            self.run.stage = stage
            if self.run.done(stage):
                self.run.log("already DONE, skipped")
                continue
            try:
                cuda = self.torch.cuda.is_available()
                if cuda:
                    self.torch.cuda.reset_peak_memory_stats()
                start = time.time()
                self.stage_c1(dataset)
                peak = round(self.torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
                open(f"{self.run.path}/{stage}.done", "w").write(f"{time.time() - start:.0f}s\n")
                self.run.status(stage, "DONE", f"{time.time() - start:.0f}s peak VRAM {peak} GB")
            except BaseException as e:
                self.run.log(traceback.format_exc())
                self.run.status(stage, "FAILED", f"{type(e).__name__}: {str(e)[:200]}".replace("\n", " "))
                return 1
        self.run.status("C1", "DONE")
        self.run.log("C1 complete")
        return 0


def smoke_check(out_dir: str, datasets: list[str] = DATASETS) -> bool:
    """Print a per-set summary and one final line ``SMOKE PASS`` / ``SMOKE FAIL: <reason>``."""
    status = open(f"{out_dir}/STATUS.txt").read() if os.path.exists(f"{out_dir}/STATUS.txt") else ""
    missing = [d for d in datasets if f"C1_{d} DONE" not in status]
    if missing:
        failed = [line for line in status.splitlines() if "FAILED" in line][-1:] or "see logs"
        print(f"SMOKE FAIL: stage C1_{missing[0]} not done ({failed})")
        return False
    problems = []
    for d in datasets:
        for split in ("dev", "cal", "test"):
            rows = [json.loads(line) for line in open(f"{out_dir}/small/{d}_{split}.jsonl")]
            z = np.load(f"{out_dir}/small/{d}_{split}.npz")
            if not (np.all(np.isfinite(z["S"])) and np.all(np.isfinite(z["H"])) and len(rows) == len(z["S"])):
                problems.append(f"{d}/{split} non-finite or size mismatch")
            print(
                f"  {d}/{split}: n {len(rows)} acc {np.mean([r['Zs'] for r in rows]):.2f} parse-fail"
                f" {np.mean([r['answer'] is None for r in rows]):.2f} trunc {np.mean([r['trunc'] for r in rows]):.2f}"
                f" self-verify cases {sorted(set(r['self_case'] for r in rows))}"
            )
    if problems:
        print("SMOKE FAIL: " + "; ".join(problems))
        return False
    open(f"{out_dir}/SMOKE_PASS", "w").write("C1 smoke passed\n")
    print("SMOKE PASS")
    return True


def main(cfg: ApiCostLocalConfig) -> None:
    """Run every C1 stage of ``cfg``; exit code 0 when done."""
    sys.exit(ApiCostLocalPipeline(cfg).run_all())
