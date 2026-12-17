"""Dataset splits and loaders.

Study 1 (GPU, rounds 1 and 2) uses only the GSM8K ``train`` split. Study 2 uses GSM8K, MATH and TriviaQA;
their TEST sets may be loaded only by the local small-model stage C1 (assert), and every TEST load is
logged.
"""

from __future__ import annotations

import time

import numpy as np

from .gsm8k import gsm8k_gold
from .math import boxed_content, math_parse
from .triviaqa import triviaqa_normalize

GSM8K_TRAIN_ROWS = 7473
SPLIT_SEED = 0
GSM8K_TRAIN_SPLITS = {"dev": (0, 300), "cal": (300, 800), "test": (800, 1300)}
API_COST_DEV, API_COST_CAL = (0, 300), (300, 800)
MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
MATH_POOL_SIZE = 4500
TRIVIAQA_TEST_SIZE = 1000
TEST_LOADING_STAGES = {"C1"}


# ---------------------------------------------------------------- Study 1 (GSM8K train only)
def load_gsm8k_split(split: str):
    """Load a GSM8K split for Study 1. The ``test`` split is refused (assert)."""
    assert split != "test", "GSM8K test split must never be loaded in Part A"
    from datasets import load_dataset

    return load_dataset("openai/gsm8k", "main", split=split)


def gsm8k_train_splits() -> dict[str, list[int]]:
    """DEV/CAL/TEST row indices of GSM8K train: slices of ``default_rng(0).permutation(7473)``."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(GSM8K_TRAIN_ROWS)
    return {name: [int(i) for i in perm[a:b]] for name, (a, b) in GSM8K_TRAIN_SPLITS.items()}


# ---------------------------------------------------------------- Study 2
def _log_test_load(log_path: str | None, stage: str, what: str) -> None:
    if log_path:
        with open(log_path, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} stage={stage} loaded TEST {what}\n")


def load_api_cost_dataset(
    dataset: str,
    stage: str,
    sets: tuple[str, ...] = ("dev", "cal", "test"),
    log_path: str | None = None,
) -> dict[str, list[dict]]:
    """Questions of one Study 2 dataset (SPEC 5.3).

    Parameters
    ----------
    dataset : {"gsm8k", "math", "triviaqa"}
    stage : str
        Calling stage; only "C1" may ask for "test".
    sets : tuple of {"dev", "cal", "test"}
    log_path : str, optional
        Every TEST load is appended to this log.

    Returns
    -------
    dict
        ``{set: [{"id", "question", "gold"}, ...]}``. Gold: GSM8K float, MATH boxed string,
        TriviaQA sorted list of normalised aliases.

    Notes
    -----
    GSM8K: DEV/CAL from train (round 1 permutation), TEST = official test (1319).
    MATH: pool = MATH test minus the MATH-500 problems (exactly 4500, matched on problem text),
    DEV/CAL from the pool, TEST = MATH-500. TriviaQA rc.nocontext: DEV/CAL from train, TEST = the
    first 1000 of the validation split after ``default_rng(0).permutation``.
    """
    if "test" in sets:
        assert stage in TEST_LOADING_STAGES, f"TEST of {dataset} may be loaded only by stage C1 (asked by {stage})"
    from datasets import load_dataset

    out: dict[str, list[dict]] = {}
    dev, cal = slice(*API_COST_DEV), slice(*API_COST_CAL)
    if dataset == "gsm8k":
        train = load_dataset("openai/gsm8k", "main", split="train")
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(train))

        def gsm8k_row(rows, i, prefix):
            row = rows[int(i)]
            return {"id": f"{prefix}:{int(i)}", "question": row["question"], "gold": gsm8k_gold(row["answer"])}

        if "dev" in sets:
            out["dev"] = [gsm8k_row(train, i, "train") for i in perm[dev]]
        if "cal" in sets:
            out["cal"] = [gsm8k_row(train, i, "train") for i in perm[cal]]
        if "test" in sets:
            test = load_dataset("openai/gsm8k", "main", split="test")
            _log_test_load(log_path, stage, "gsm8k test (official, 1319)")
            out["test"] = [gsm8k_row(test, i, "test") for i in range(len(test))]
    elif dataset == "math":
        math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        math500_problems = {r["problem"].strip() for r in math500}
        pool = []
        for subject in sorted(MATH_SUBJECTS):
            for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", subject, split="test")):
                if r["problem"].strip() not in math500_problems:
                    pool.append(
                        {"id": f"{subject}:{i}", "question": r["problem"], "gold": boxed_content(r["solution"])}
                    )
        assert (
            len(pool) == MATH_POOL_SIZE
        ), f"MATH pool must have exactly 4500 problems after removing MATH-500, has {len(pool)}"
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(pool))
        if "dev" in sets:
            out["dev"] = [pool[i] for i in perm[dev]]
        if "cal" in sets:
            out["cal"] = [pool[i] for i in perm[cal]]
        if "test" in sets:
            _log_test_load(log_path, stage, "MATH-500")
            out["test"] = [
                {
                    "id": r["unique_id"],
                    "question": r["problem"],
                    "gold": boxed_content(r["solution"]),
                    "answer_field": r["answer"],
                }
                for r in math500
            ]
    else:
        train = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(train))

        def triviaqa_row(r):
            aliases = list(r["answer"]["aliases"]) + [r["answer"]["value"]]
            return {
                "id": r["question_id"],
                "question": r["question"],
                "gold": sorted({triviaqa_normalize(a) for a in aliases} - {""}),
            }

        if "dev" in sets:
            out["dev"] = [triviaqa_row(train[int(i)]) for i in perm[dev]]
        if "cal" in sets:
            out["cal"] = [triviaqa_row(train[int(i)]) for i in perm[cal]]
        if "test" in sets:
            validation = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
            _log_test_load(log_path, stage, "TriviaQA validation sample (1000)")
            order = np.random.default_rng(SPLIT_SEED).permutation(len(validation))[:TRIVIAQA_TEST_SIZE]
            out["test"] = [triviaqa_row(validation[int(i)]) for i in order]
    return out


def check_api_cost_data(dataset: str, sets: dict[str, list[dict]]) -> dict:
    """Check C6' for one dataset: disjoint ids, no TEST question text in DEV/CAL, gold parse failures.

    ``ok`` requires disjoint sets, no overlap and a gold parse-failure rate <= 1%.
    """
    ids = {k: {r["id"] for r in v} for k, v in sets.items()}
    texts = {k: {r["question"].strip() for r in v} for k, v in sets.items()}
    names = list(sets)
    disjoint = all(not (ids[a] & ids[b]) for i, a in enumerate(names) for b in names[i + 1 :])
    overlap = len(texts.get("test", set()) & (texts.get("dev", set()) | texts.get("cal", set())))
    golds = [r["gold"] for v in sets.values() for r in v]
    failures = sum(g is None or g == [] or (dataset == "math" and math_parse(g) is None) for g in golds)
    rate = failures / max(len(golds), 1)
    return {
        "sizes": {k: len(v) for k, v in sets.items()},
        "disjoint_ids": disjoint,
        "test_text_in_devcal": overlap,
        "gold_parse_fail": failures,
        "gold_parse_fail_rate": rate,
        "ok": disjoint and overlap == 0 and rate <= 0.01,
    }
