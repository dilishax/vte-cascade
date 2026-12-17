"""The AutoMix comparison, GPU stage (Study 3 SPEC Section 4.1): AutoMix self-verification samples of the small model
(Qwen2.5-7B-Instruct) for its SAVED Study 2 greedy answers on every CAL and TEST question of GSM8K, MATH and TriviaQA.

Reads the Study 2 small-model outputs (``<Study 2 run folder>/small/<dataset>_<set>.jsonl``) and writes nothing there.
Few-shot examples: 4 per dataset from Study 2 DEV by the SPEC 3.6 rule (correctness of the saved small answers).
k = 8, temperature 1.0 (SPEC_DEVIATIONS D1). Outputs ``<out>/samples/<dataset>_<set>.jsonl`` (samples and P10 per
question), ``<out>/few_shot.json``, ``<out>/timing.json`` (GPU seconds per set). Resumable per (dataset, set).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field

from ..providers.local.generation import sample_seed
from ..providers.local.run_dir import RunDir
from ..tasks.answers import DATASETS
from . import self_verify as automix

SMALL_MODEL = "Qwen/Qwen2.5-7B-Instruct"
QUESTIONS_PER_BATCH = {"gsm8k": 4, "math": 2, "triviaqa": 8}
SMOKE_QUESTIONS = 4


@dataclass
class AutomixLocalConfig:
    """Settings of one AutoMix sampling run (AM1) on the saved Study 2 answers."""

    out_dir: str
    study2_dir: str  # Study 2 run folder (read only)
    smoke: bool = False
    model: str = SMALL_MODEL
    device: str = "cuda:0"
    dtype: str = "float16"
    datasets: list = field(default_factory=lambda: list(DATASETS))
    questions_per_set: int | None = None

    def __post_init__(self):
        if self.smoke and self.questions_per_set is None:
            self.questions_per_set = SMOKE_QUESTIONS


def read_study2_rows(study2_dir: str, dataset: str, split: str, test_log: str) -> list[dict]:
    """Saved Study 2 small-model rows (read only); TEST reads are logged in our own run folder."""
    if split == "test":
        with open(test_log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} stage=AM1 read v8.1 TEST small outputs {dataset}\n")
    return [json.loads(line) for line in open(f"{study2_dir}/small/{dataset}_{split}.jsonl")]


def run_all(cfg: AutomixLocalConfig) -> int:
    """Sample AutoMix self-verifications for every CAL and TEST question; resumable. Returns an exit code."""
    import torch

    from ..providers.local import models

    run = RunDir(cfg.out_dir)
    run.stage = "AM1"
    os.makedirs(f"{cfg.out_dir}/samples", exist_ok=True)
    try:
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[cfg.dtype]
        tok, mod = models.load_model(cfg.model, cfg.device, dtype)
        torch.set_grad_enabled(False)
        few_shot_all = run.load_json("few_shot.json", {})
        for dataset in cfg.datasets:
            dev = read_study2_rows(cfg.study2_dir, dataset, "dev", f"{cfg.out_dir}/test_loads.log")
            idx = automix.choose_few_shot(dev)
            few_shot = [
                {"qid": dev[i]["qid"], "question": dev[i]["prompt"], "answer": dev[i]["text"], "correct": dev[i]["Zs"]}
                for i in idx
            ]
            few_shot_all[dataset] = few_shot
            run.dump_json(few_shot_all, "few_shot.json")
            prefix = automix.few_shot_prefix(few_shot)
            for split in ("cal", "test"):
                path = f"{cfg.out_dir}/samples/{dataset}_{split}.jsonl"
                if os.path.exists(path):
                    run.log(f"{dataset}/{split} already done")
                    continue
                rows = read_study2_rows(cfg.study2_dir, dataset, split, f"{cfg.out_dir}/test_loads.log")
                rows = rows[: cfg.questions_per_set] if cfg.questions_per_set else rows
                suffixes = [automix.verifier_prompt("", r["prompt"], r["text"]) for r in rows]
                seeds = [
                    [sample_seed(f"AM:{dataset}:{split}:{r['id']}", j) for j in range(automix.K_PRIMARY)] for r in rows
                ]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.time()
                samples = automix.generate_samples(
                    tok, mod, prefix, suffixes, seeds, QUESTIONS_PER_BATCH[dataset], log=run.log
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                seconds = time.time() - start
                with open(path + ".tmp", "w") as f:
                    for r, s in zip(rows, samples):
                        record = {"qid": r["qid"], "id": r["id"], "samples": s, "p10": automix.fraction_correct(s)}
                        f.write(json.dumps(record) + "\n")
                os.replace(path + ".tmp", path)
                timing = run.load_json("timing.json", {})
                timing.setdefault(dataset, {})[split] = {"seconds": seconds, "n": len(rows), "k": automix.K_PRIMARY}
                run.dump_json(timing, "timing.json")
                run.log(
                    f"{dataset}/{split}: {len(rows)} questions, {seconds:.0f} s ({seconds / max(1, len(rows)):.2f} s/q)"
                )
        run.mark_done("AM1", time.time() - run.t0)
        return 0
    except BaseException as e:
        run.log(traceback.format_exc())
        run.status("AM1", "FAILED", f"{type(e).__name__}: {str(e)[:200]}".replace("\n", " "))
        return 1


def smoke_check(out_dir: str, datasets: list[str] = DATASETS) -> bool:
    """SMOKE PASS / FAIL of a finished smoke run: AM1 done; prints the share of samples with a decision per set
    and the estimated time of the full run."""
    status = open(f"{out_dir}/STATUS.txt").read() if os.path.exists(f"{out_dir}/STATUS.txt") else ""
    if "AM1 DONE" not in status:
        print("SMOKE FAIL: AM1 not done (see logs)")
        return False
    for d in datasets:
        for split in ("cal", "test"):
            rows = [json.loads(line) for line in open(f"{out_dir}/samples/{d}_{split}.jsonl")]
            valid = sum("the ai generated answer is" in s.lower() for r in rows for s in r["samples"])
            print(
                f"  {d}/{split}: n {len(rows)}, samples with a decision {valid}/{sum(len(r['samples']) for r in rows)}"
            )
    timing = json.load(open(f"{out_dir}/timing.json"))
    per_q = {d: sum(t["seconds"] for t in x.values()) / sum(t["n"] for t in x.values()) for d, x in timing.items()}
    full = {"gsm8k": 500 + 1319, "math": 500 + 500, "triviaqa": 500 + 1000}  # Study 2 CAL + TEST sizes
    hours = sum(per_q[d] * full[d] for d in per_q if d in full) / 3600
    print(f"  estimated full AM1 time: {hours:.1f} h (s per question: {per_q})")
    open(f"{out_dir}/SMOKE_PASS", "w").write("AM1 smoke passed\n")
    print("SMOKE PASS")
    return True


def main(cfg: AutomixLocalConfig) -> None:
    """Run AM1 with ``cfg``; exit code 0 when done."""
    sys.exit(run_all(cfg))
