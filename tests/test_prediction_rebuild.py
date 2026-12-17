"""The pre-registered prediction files did not use TEST: rebuild each one from DEV and CAL outputs only and compare
its SHA-256 with the value recorded in STATUS.txt before the first TEST use.

For every study the test copies into a temporary run folder only what the prediction stage reads for DEV and CAL
(TEST entries of shared files are removed). While the stage runs, every open() of a file in the saved run folder or
of a path in the temporary folder whose name mentions TEST raises. The real stage functions then run unchanged; only
the two clock readings of ``write_prediction_file`` are fixed to the values stored in the saved file, and the API
client is replaced by one that fails if used (every call is in the cache).

- Study 1 round 2: ``predictions_A.json`` (DEV scorers, CAL thresholds, DEV batch-1 timings ``regime_dev.json``).
- Study 2: ``predictions_C.json`` (L1-L4) and ``predictions_C_L5.json`` (L5), via ``api_stages.write_predictions``.
- Study 3: ``predictions_code_apriori.json`` (before any large-model call) and ``predictions_code.json``, via
  ``api_stages.write_apriori`` and ``api_stages.devcal``. The a-priori file records the path of the Study 2 results
  file as it was given, so the stage reads it through that relative path.

Round 1 of Study 1 had no prediction file. Run with: VTE_RUNS_DIR=runs pytest -m data tests/test_prediction_rebuild.py
"""

import builtins
import contextlib
import json
import os
import shutil

import numpy as np
import pytest

from vte_cascade import labels
from vte_cascade.api_cost import api_stages as api_cost_stages
from vte_cascade.code_transfer import api_stages as code_stages
from vte_cascade.code_transfer.setting import CONFIG_NAME
from vte_cascade.core.ltt import EPSILONS, ltt_threshold
from vte_cascade.core.regime import gpu_regime_prediction
from vte_cascade.core.scorers import fit_logistic_scorer, fit_pca_logistic_scorer, round2_scores
from vte_cascade.providers import api_client
from vte_cascade.registration import prediction_files
from vte_cascade.tasks.answers import DATASETS

pytestmark = pytest.mark.data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ("dev", "cal")


def saved_run(study: str) -> str:
    runs = os.environ.get("VTE_RUNS_DIR", f"{ROOT}/runs")
    if not os.path.exists(f"{runs}/{study}/STATUS.txt"):
        pytest.skip("set VTE_RUNS_DIR to the saved run outputs")
    return f"{runs}/{study}"


def recorded(saved: str, name: str) -> str:
    sha, _ = prediction_files.prediction_record(f"{saved}/STATUS.txt", name)
    assert sha, f"no PREDICTION {name} line in {saved}/STATUS.txt"
    return sha


def fix_clock(monkeypatch, saved: str, names: list[str]) -> None:
    """The two clock readings of write_prediction_file, taken from the saved files in write order."""
    stored = iter([json.load(open(f"{saved}/{name}.json")) for name in names])

    class Clock:
        @staticmethod
        def strftime(_):
            Clock.current = next(stored)
            return Clock.current["written_at"]

        @staticmethod
        def time():
            return Clock.current["written_at_unix"]

    monkeypatch.setattr(prediction_files, "time", Clock)


@contextlib.contextmanager
def no_test_reads(saved: str, run: str):
    """While active, open() of any saved file or of a TEST path in ``run`` raises."""
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        path = os.path.abspath(os.fspath(file)) if isinstance(file, (str, os.PathLike)) else ""
        in_saved = path.startswith(os.path.abspath(saved) + os.sep)
        test_in_run = path.startswith(os.path.abspath(run) + os.sep) and "test" in os.path.relpath(path, run).lower()
        if in_saved or test_in_run:
            raise PermissionError(f"read blocked during the rebuild: {path}")
        return real_open(file, *args, **kwargs)

    builtins.open = guarded_open
    try:
        with pytest.raises(PermissionError):
            open(f"{saved}/STATUS.txt")
        yield
    finally:
        builtins.open = real_open


def copy(saved: str, run: str, names: list[str]) -> None:
    for name in names:
        os.makedirs(os.path.dirname(f"{run}/{name}"), exist_ok=True)
        shutil.copy(f"{saved}/{name}", f"{run}/{name}")


def copy_api(saved: str, run: str, kinds: tuple[str, ...], prefixes: tuple[str, ...]) -> None:
    for kind in kinds:
        for model in os.listdir(f"{saved}/{kind}"):
            os.makedirs(f"{run}/{kind}/{model}")
            for name in os.listdir(f"{saved}/{kind}/{model}"):
                if name.startswith(prefixes):
                    shutil.copy(f"{saved}/{kind}/{model}/{name}", f"{run}/{kind}/{model}/{name}")


def no_requests(monkeypatch) -> None:
    class NoClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("a request would have been sent")

    monkeypatch.setattr(api_client, "Client", NoClient)
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-used")


def test_study1_round2_prediction_file(tmp_path, monkeypatch):
    saved = saved_run("study1/round2")
    run = str(tmp_path / "round2")
    copy(
        saved, run, ["raw_dev.npz", "raw_cal.npz", "hidden_dev.npy", "hidden_cal.npy", "kstar.json", "regime_dev.json"]
    )
    fix_clock(monkeypatch, saved, ["predictions_A"])
    with no_test_reads(saved, run):  # the stage-A2 computation after generation, as in local_gpu.round2
        dev, cal = (dict(np.load(f"{run}/raw_{k}.npz")) for k in SETS)
        hidden_dev, hidden_cal = np.load(f"{run}/hidden_dev.npy"), np.load(f"{run}/hidden_cal.npy")
        scorers = {
            "VtE": fit_logistic_scorer(dev["V"], 1 - dev["D"]),
            "Small": fit_logistic_scorer(dev["S"], 1 - dev["D"]),
            "Router": fit_pca_logistic_scorer(hidden_dev, 1 - dev["D"]),
        }
        cal_scores = round2_scores(cal, hidden_cal, scorers)
        thresholds = {n: {str(e): ltt_threshold(s, cal["D"], e) for e in EPSILONS} for n, s in cal_scores.items()}
        kstar, timing = (json.load(open(f"{run}/{n}.json")) for n in ("kstar", "regime_dev"))
        payload = gpu_regime_prediction(dev, cal, scorers, thresholds, kstar, timing)
        digest = prediction_files.write_prediction_file(
            f"{run}/predictions_A.json", payload, f"{run}/STATUS.txt", "predictions_A"
        )
    assert digest == recorded(saved, "predictions_A")


def test_study2_prediction_files(tmp_path, monkeypatch):
    saved = saved_run("study2")
    run = str(tmp_path / "study2")
    copy(saved, run, ["config_C.json", "models_resolved.json"])
    copy(saved, run, [f"small/{d}_{s}.{e}" for d in DATASETS for s in SETS for e in ("jsonl", "npz")])
    timing = json.load(open(f"{saved}/small/timing.json"))
    json.dump({d: {s: timing[d][s] for s in SETS} for d in timing}, open(f"{run}/small/timing.json", "w"))
    copy_api(saved, run, ("api",), tuple(f"{d}_{s}_" for d in DATASETS for s in SETS))
    fix_clock(monkeypatch, saved, ["predictions_C", "predictions_C_L5"])
    no_requests(monkeypatch)
    l5 = json.load(open(f"{saved}/predictions_C_L5.json"))["models"]  # the model chosen by the hash rule
    with no_test_reads(saved, run):
        models = json.load(open(f"{run}/models_resolved.json"))["models"]
        digest = api_cost_stages.write_predictions(run, models, DATASETS, "predictions_C")
        digest_l5 = api_cost_stages.write_predictions(run, l5, DATASETS, "predictions_C_L5")
    assert digest == recorded(saved, "predictions_C") and digest_l5 == recorded(saved, "predictions_C_L5")
    candidates = json.load(open(f"{saved}/models_resolved.json"))["L5_candidates_passed"]
    assert candidates[int(digest[:8], 16) % len(candidates)] == l5["L5"]["id"], "L5 follows from the rebuilt hash"


def test_study3_prediction_files(tmp_path, monkeypatch):
    saved = saved_run("study3")
    run = str(tmp_path / "study3")
    copy(saved, run, [CONFIG_NAME, "models_resolved.json", "env_K1.json"])
    copy(
        saved,
        run,
        [f"small/{s}.{e}" for s in SETS for e in ("jsonl", "npz")] + [f"local/{s}_labels.jsonl" for s in SETS],
    )
    timing = json.load(open(f"{saved}/small/timing.json"))
    json.dump({s: timing[s] for s in SETS}, open(f"{run}/small/timing.json", "w"))
    report = json.load(open(f"{saved}/local/relabel_report.json"))
    json.dump(report | {"sets": {s: report["sets"][s] for s in SETS}}, open(f"{run}/local/relabel_report.json", "w"))
    staging = tmp_path / "staging"  # the Study 2 results file under the path recorded in the a-priori file
    study2_results = staging / labels.RECORDED_INPUTS["study2_results"]
    study2_results.parent.mkdir(parents=True)
    shutil.copy(f"{ROOT}/results/study2/results_C.json", study2_results)
    monkeypatch.chdir(staging)
    fix_clock(monkeypatch, saved, ["predictions_code_apriori", "predictions_code"])
    no_requests(monkeypatch)
    with no_test_reads(saved, run):
        digest_apriori = code_stages.write_apriori(run, labels.RECORDED_INPUTS["study2_results"])
    copy_api(saved, run, ("api", "exec"), ("code_dev_", "code_cal_", "dev_", "cal_"))  # only after the a-priori file
    with no_test_reads(saved, run):
        n_sent = code_stages.devcal(run, None, pause=False)
    assert n_sent == 0
    assert not any("test" in name.lower() for _, _, names in os.walk(run) for name in names)
    assert digest_apriori == recorded(saved, "predictions_code_apriori")
    assert prediction_files.sha256_file(f"{run}/predictions_code.json") == recorded(saved, "predictions_code")
