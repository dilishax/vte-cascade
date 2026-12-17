"""R3 preflight for the frozen prospective GSM8K protocol, using IDs only."""

import json
from pathlib import Path

import numpy as np

from ..tasks.loaders import API_COST_CAL, API_COST_DEV, GSM8K_TRAIN_ROWS, SPLIT_SEED, gsm8k_train_splits

FROZEN_EXCLUDED = 540
FROZEN_SEED = 20261125
N_CAL = 200
N_TEST = 2000
N_TEACHERS = 5


def frozen_indices():
    """Recover the specified sample in dataset order with the frozen seed."""
    train = np.arange(GSM8K_TRAIN_ROWS)
    perm = np.random.default_rng(SPLIT_SEED).permutation(train)
    eligible = np.setdiff1d(train, perm[:FROZEN_EXCLUDED])
    sample = eligible[np.random.default_rng(FROZEN_SEED).permutation(len(eligible))[: N_CAL + N_TEST]]
    return {"cal": sample[:N_CAL], "test": sample[N_CAL:]}


def preflight(runs):
    """Confirm prior exposure against saved GSM8K IDs. Load no question dataset."""
    runs = Path(runs)
    study1_ids = set()
    for split, expected in gsm8k_train_splits().items():
        path = runs / f"study1/round2/raw_{split}.npz"
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["ids"]
        if not np.array_equal(ids, expected):
            raise ValueError(f"saved Study 1 IDs differ from the registered {split} split")
        study1_ids.update(map(int, ids))

    study2_ids = set()
    perm = np.random.default_rng(SPLIT_SEED).permutation(GSM8K_TRAIN_ROWS)
    for split, (start, end) in (("dev", API_COST_DEV), ("cal", API_COST_CAL)):
        with (runs / f"study2/small/gsm8k_{split}.jsonl").open() as source:
            ids = [json.loads(line)["id"] for line in source]
        expected = perm[start:end]
        if ids != [f"train:{i}" for i in expected]:
            raise ValueError(f"saved Study 2 IDs differ from the registered {split} split")
        study2_ids.update(map(int, expected))

    exposed = study1_ids | study2_ids
    splits = {}
    for split, indices in frozen_indices().items():
        selected = set(map(int, indices))
        splits[split] = {
            "rows": len(indices),
            "seen_study1": len(selected & study1_ids),
            "seen_study2": len(selected & study2_ids),
            "seen_in_either": len(selected & exposed),
        }
    return {
        "ready": not any(info["seen_in_either"] for info in splits.values()),
        "splits": splits,
        "confirmed_exposed_train_rows": len(exposed),
        "train_rows_outside_confirmed_exposure": GSM8K_TRAIN_ROWS - len(exposed),
        "planned_api_calls": 2 * N_TEACHERS * (N_CAL + N_TEST),
        "api_estimate_usd_scaled_from_protocol": round(0.90 * (N_CAL + N_TEST) / 1000, 2),
        "documented_api_cap_usd": 1.50,
    }
