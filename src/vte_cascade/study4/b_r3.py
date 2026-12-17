"""Optional step B-R3 (SPEC 10; go word "R3 RIVALS"): the small-only rivals P3 and P6 on the saved R3 drafts.

**Retrospective.** No new generation: one teacher-forced forward pass of Qwen2.5-7B-Instruct (R3 revision,
FP16) over prompt + saved draft + judge suffix gives S1-S6 (P3 features) and the self-verify log-odds (P6),
exactly as Study 2 (``core.verifier.teacher_forced_batch``). The saved R3 drafts are text, so the answer
tokens are re-encoded from the text (``add_special_tokens=False``); a re-encoding can differ from the
original token ids in rare cases (reported as a limit, not corrected).

Thresholds come from R3 CAL (LTT, eps 0.05, delta 0.10); TEST is evaluated once with them. P3 uses the
frozen Study 2 GSM8K DEV scorer of the same teacher (as R3 did for P4); P6 is training-free.

GPU:  ``bash scripts/study4_b_r3.sh /path/to/cuda/python {cal|test}``   (resumes per batch)
CPU:  ``python -m vte_cascade.study4.b_r3 analyse``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core.ltt import PRIMARY_EPSILON, accept, ltt_threshold
from ..core.scorers import apply_logistic_scorer
from ..deployment_feasibility.gate import clopper_pearson_interval
from ..deployment_feasibility.r3_sample import digest, write_json

R3_RUN = Path("runs/advisor-revision/r3_20261127")
OUT = Path("runs/study4/b_r3")
BATCH = 48
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
RENT = 0.09 / 3600  # USD per GPU second (Study 2)


def forward(split: str) -> None:
    import torch

    from ..api_cost.local_stage import ApiCostLocalConfig, ApiCostLocalPipeline
    from ..core.verifier import teacher_forced_batch
    from ..deployment_feasibility import r3 as r3mod
    from ..tasks.answers import task_prompt

    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 16 * 1024**3:
        raise SystemExit("B-R3 needs CUDA with >= 16 GB (FP16 7B)")
    manifest = r3mod.manifest_of(R3_RUN)
    rows, _ = r3mod.draft_rows(R3_RUN, manifest, split)
    dest = OUT / split
    dest.mkdir(parents=True, exist_ok=True)
    pipe = ApiCostLocalPipeline(ApiCostLocalConfig(out_dir=str(dest), datasets=["gsm8k"], revision=REVISION))
    pipe.load_model()
    for start in range(0, len(rows), BATCH):
        path = dest / f"{start:04d}.npz"
        if path.exists():
            continue
        batch = rows[start : start + BATCH]
        items = [
            (pipe.prompt_ids(task_prompt("gsm8k", r["question"])), pipe.tok.encode(r["text"], add_special_tokens=False))
            for r in batch
        ]
        torch.cuda.synchronize()
        t0 = time.time()
        results, _ = teacher_forced_batch(pipe.mod, pipe.tok, items, pipe.judge, 16, pipe.run.log)
        torch.cuda.synchronize()
        seconds = time.time() - t0
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            ids=np.array([r["id"] for r in batch]),
            S=np.array([x[0] for x in results], float),
            self_lo=np.array([x[3] for x in results], float),
            seconds=seconds,
        )
        tmp.rename(path)
    files = sorted(dest.glob("[0-9]*.npz"))
    write_json(dest / "receipt.json", {"files": {p.name: digest(p) for p in files}, "split": split})


def load(split: str) -> dict:
    files = sorted((OUT / split).glob("[0-9]*.npz"))
    parts = [dict(np.load(p)) for p in files]
    n = sum(len(p["ids"]) for p in parts)
    return {
        "ids": np.concatenate([p["ids"] for p in parts]),
        "S": np.concatenate([p["S"] for p in parts]),
        "self_lo": np.concatenate([p["self_lo"] for p in parts]),
        "usd_per_q": sum(float(p["seconds"]) for p in parts) * RENT / n,
    }


def analyse() -> dict:
    """P3 and P6 on R3 with R3-CAL thresholds (retrospective)."""
    from .phase_a import TEACHERS5, r3

    d = r3()
    feats = {s: load(s) for s in ("cal", "test")}
    for s in ("cal", "test"):
        if list(feats[s]["ids"]) != [r["id"] for r in d[s]["rows"]]:
            raise ValueError(f"B-R3 {s}: question order differs from the R3 drafts")
    scorers = json.load(open("runs/study2/predictions_C.json"))["settings"]
    out = {"label": "retrospective (R3 outcomes already seen); thresholds from R3 CAL", "teachers": {}}
    for t in TEACHERS5:
        cal, test = d["cal"]["settings"][t], d["test"]["settings"][t]
        p2 = 1 - d["report"]["teachers"][t]["observation"]["saving_percent"] / 100
        row = {}
        for m in ("P3", "P6"):
            score = {
                s: (
                    apply_logistic_scorer(feats[s]["S"], scorers[f"{t}|gsm8k"]["scorers"]["P3"])
                    if m == "P3"
                    else feats[s]["self_lo"]
                )
                for s in ("cal", "test")
            }
            th = ltt_threshold(score["cal"], cal["D"], PRIMARY_EPSILON)
            a = accept(score["test"], th)
            k = int((a & (test["D"] == 1)).sum())
            g = test["cost"]["large"]
            cost = test["cost"]["small"] + feats["test"]["usd_per_q"] + (~a) * g  # draft + forward + teacher on reject
            ratio = float(cost.mean() / g.mean())
            row[m] = {
                "t_hat": th,
                "accept": float(a.mean()),
                "test_risk": k / test["n"],
                "risk_cp95": clopper_pearson_interval(k, test["n"]),
                "cost_ratio": ratio,
                "M_vs_P2_pp": 100 * (ratio - p2),
            }
        out["teachers"][t] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["forward", "analyse"])
    ap.add_argument("--split", choices=["cal", "test"])
    a = ap.parse_args()
    if a.step == "forward":
        forward(a.split)
    else:
        res = analyse()
        (OUT / "b_r3_rivals.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
