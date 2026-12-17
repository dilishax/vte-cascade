"""Offline preparation, feature checkpoints, and scoring for the proposed R3 P4 comparison."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from ..api_cost.setting import read_small_outputs
from ..core.ltt import PRIMARY_EPSILON, accept, clopper_pearson_upper, ltt_threshold
from ..core.scorers import apply_pca_logistic_scorer, fit_pca_logistic_scorer
from ..core.stats import mean_diff_ci
from ..providers.api_client import model_dirname, response_text
from ..tasks.answers import disagreement_label, parse_answer
from .r3_sample import digest, read_json, write_json

PROPOSAL = Path("docs/advisor-revision/R3_P4_PROPOSED.md")
SCORERS = "p4-scorers.json"
WIDTH = 3584


def freeze_dev_scorers(study2, config, dest):
    """Recreate the original P4 scorers using only historical GSM8K DEV."""
    if dest.exists():
        raise FileExistsError(dest)
    small, arrays = read_small_outputs(str(study2), "gsm8k", "dev", "C2")
    ids = [row["id"] for row in small]
    hidden = arrays["H"]
    if len(ids) != 300 or len(set(ids)) != 300 or hidden.shape != (300, WIDTH) or not np.isfinite(hidden).all():
        raise ValueError("Invalid historical GSM8K DEV draft features")
    paths = [study2 / "small" / name for name in ("gsm8k_dev.jsonl", "gsm8k_dev.npz")]
    projection = None
    teachers = {}
    for label, model in read_json(config)["models"].items():
        path = study2 / "api" / model_dirname(model["id"]) / "gsm8k_dev_G.jsonl"
        paths.append(path)
        records = [json.loads(line) for line in path.open()]
        by_id = {r["id"]: r for r in records}
        if len(records) != len(ids) or set(by_id) != set(ids):
            raise ValueError(f"Historical DEV generation IDs differ for {label}")
        disagreement = np.array(
            [
                disagreement_label("gsm8k", row["answer"], parse_answer("gsm8k", response_text(by_id[row["id"]])))
                for row in small
            ]
        )
        scorer = fit_pca_logistic_scorer(hidden, 1 - disagreement)
        current = {key: scorer.pop(key) for key in ("mean", "components", "k")}
        if projection is not None and current != projection:
            raise ValueError("Historical P4 scorers must share a DEV projection")
        projection = current
        teachers[label] = {"model": model["id"], "scorer": scorer}
    write_json(
        dest,
        {
            "config_sha256": digest(config),
            "source_sha256": {str(path): digest(path) for path in paths},
            "projection": projection,
            "teachers": teachers,
        },
    )


def validate_scorers(path, config):
    artifact = read_json(path)
    models = read_json(config)["models"]
    if artifact["config_sha256"] != digest(config) or set(artifact["teachers"]) != set(models):
        raise ValueError("Historical P4 scorers do not match the R3 configuration")
    projection = artifact["projection"]
    if (
        projection["k"] != 32
        or np.shape(projection["mean"]) != (WIDTH,)
        or np.shape(projection["components"]) != (32, WIDTH)
        or not all(np.isfinite(projection[key]).all() for key in ("mean", "components"))
    ):
        raise ValueError("Invalid historical P4 projection")
    for label, model in models.items():
        row = artifact["teachers"][label]
        scorer = row["scorer"]
        if (
            row["model"] != model["id"]
            or np.shape(scorer["coef"]) != (32,)
            or not np.isfinite(scorer["coef"]).all()
            or not math.isfinite(scorer["intercept"])
        ):
            raise ValueError(f"Invalid historical P4 scorer for {label}")
    return artifact


def write_batch(path, ids, features, seconds, input_hash):
    features = np.asarray(features, dtype=np.float32)
    if (
        features.shape != (len(ids), WIDTH)
        or not np.isfinite(features).all()
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("Invalid P4 features or timing")
    archive = path.with_suffix(".npz")
    tmp = archive.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle, ids=np.asarray(ids, dtype=str), hidden=features, seconds=seconds, input_sha256=input_hash
        )
    os.replace(tmp, archive)
    write_json(path, {"sha256": digest(archive)})


def read_batch(path, ids, input_hash):
    metadata = read_json(path)
    archive = path.with_suffix(".npz")
    if digest(archive) != metadata["sha256"]:
        raise ValueError(f"P4 checkpoint hash mismatch: {path}")
    with np.load(archive, allow_pickle=False) as saved:
        hidden = saved["hidden"]
        if (
            saved["input_sha256"].item() != input_hash
            or saved["ids"].tolist() != ids
            or hidden.shape != (len(ids), WIDTH)
            or hidden.dtype != np.float32
        ):
            raise ValueError(f"P4 checkpoint IDs or feature shape differ: {path}")
        seconds = saved["seconds"].item()
    if not np.isfinite(hidden).all() or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid P4 features or timing: {path}")
    return hidden, seconds


def read_features(run, manifest, split, batch_size):
    dest = run / "drafts" / split
    receipt = read_json(dest / "receipt.json")
    ids = [row["id"] for row in manifest["splits"][split]]
    expected = {f"p4_{start:04d}.json": ids[start : start + batch_size] for start in range(0, len(ids), batch_size)}
    if set(receipt.get("p4_files", {})) != set(expected):
        raise ValueError(f"Incomplete P4 feature receipt for {split}")
    features, seconds = [], 0.0
    for name, batch_ids in expected.items():
        path = dest / name
        if digest(path) != receipt["p4_files"][name]:
            raise ValueError(f"P4 checkpoint metadata hash mismatch: {path}")
        hidden, elapsed = read_batch(path, batch_ids, manifest["input_sha256"][split])
        features.append(hidden)
        seconds += elapsed
    return np.concatenate(features), seconds


def scores(hidden, artifact, label):
    return apply_pca_logistic_scorer(hidden, artifact["projection"] | artifact["teachers"][label]["scorer"])


def calibrate(hidden, artifact, settings):
    return {
        label: ltt_threshold(scores(hidden, artifact, label), s["D"], PRIMARY_EPSILON) for label, s in settings.items()
    }


def paired(setting, vte_accept, p4_score, threshold, router_cost, resamples):
    p4_accept = accept(p4_score, threshold)
    costs = setting["cost"]
    p4_cost = router_cost + p4_accept * costs["small"] + (~p4_accept) * costs["large"]
    vte_cost = costs["small"] + costs["verify"] + (~vte_accept) * costs["large"]
    # Positive values favor VtE. The denominator matches the primary cost scale.
    absolute = mean_diff_ci(p4_cost, vte_cost, resamples)
    normalized = mean_diff_ci(p4_cost, vte_cost, resamples, costs["large"])
    risk_p4, risk_vte = p4_accept * setting["D"], vte_accept * setting["D"]
    loss = setting["Zl"].astype(float) - setting["Zs"]
    k = int(risk_p4.sum())
    p4_risk = float(risk_p4.mean())
    p4_loss = float((p4_accept * loss).mean())
    return {
        "p4_accept_rate": float(p4_accept.mean()),
        "p4_mean_cost_usd": float(p4_cost.mean()),
        "vte_mean_cost_usd": float(vte_cost.mean()),
        "p4_minus_vte_usd_per_query": absolute[0],
        "p4_minus_vte_usd_per_query_ci95": absolute[1:],
        "p4_minus_vte_pp_of_direct_cost": 100 * normalized[0],
        "p4_minus_vte_pp_of_direct_cost_ci95": [100 * x for x in normalized[1:]],
        "p4_accepted_disagreements": k,
        "p4_risk": p4_risk,
        "p4_risk_90_upper": float(clopper_pearson_upper(k, setting["n"])),
        "p4_accuracy_loss": p4_loss,
        "p4_fidelity_pass": p4_risk <= PRIMARY_EPSILON and p4_loss <= p4_risk + 1e-9,
        "vte_minus_p4_risk_ci95": mean_diff_ci(risk_vte, risk_p4, resamples),
        "vte_minus_p4_accuracy_loss_ci95": mean_diff_ci(vte_accept * loss, p4_accept * loss, resamples),
    }
