"""Every analysis of the three studies, AutoMix and the market map, from the saved run outputs (CPU only).

``reproduce_all(runs, out)`` reads ``runs/`` (``study1/round1``, ``study1/round2``, ``study2``, ``study3``,
``automix``, ``market_map``) and writes the same layout as ``results/`` into ``out``: results JSON and Markdown,
figure CSV files, both DECISION.md files and the paper tables.

Two kinds of recorded input strings are reproduced exactly: some results files record the path of an input as it was
given (``labels.RECORDED_INPUTS``), and some Markdown lines name the run folder. The analyses therefore read their
inputs through a temporary folder that has the original relative layout (symbolic links to ``runs/`` and to the new
results). Study 3 compares wall-clock times of its run folder with Unix times of the API calls; those times were
written in the zone of the analysis machine, so the Study 3 analysis runs with that zone (``labels.ANALYSIS_TZ``).
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import shutil
import tempfile
import time

from . import labels
from .api_cost.analysis import analyze_api_cost
from .api_cost.verdict import write_decision as write_decision_study2
from .automix.analysis import analyze_automix
from .code_transfer.analysis import analyze_code
from .code_transfer.decision import write_decision as write_decision_study3
from .local_gpu.analysis_round1 import analyze_round1
from .local_gpu.analysis_round2 import analyze_round2
from .market_map.analysis import build_map, task_profiles
from .paper.tables import export_tables


@contextlib.contextmanager
def time_zone(tz: str):
    """Run the block with ``TZ`` set (local-time conversions of this process follow it)."""
    old = os.environ.get("TZ")
    os.environ["TZ"] = tz
    time.tzset()
    try:
        yield
    finally:
        if old is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = old
        time.tzset()


@contextlib.contextmanager
def working_dir(path: str):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def link(target: str, name: str) -> None:
    os.makedirs(os.path.dirname(name), exist_ok=True)
    os.symlink(os.path.abspath(target), name)


def reproduce_all(runs: str, out: str, root: str = ".") -> None:
    """Re-run every analysis on ``runs`` into ``out`` (``root``: repository with configs/ and preregistration/)."""
    runs, out, root = (os.path.abspath(p) for p in (runs, out, root))
    spec2, spec3 = f"{root}/{labels.SPEC_STUDY2}", f"{root}/{labels.SPEC_STUDY3}"
    stage = tempfile.mkdtemp(prefix="vte_reproduce_")
    try:
        for name, target in labels.RUN_FOLDERS.items():
            link(f"{runs}/{target}", f"{stage}/{name}")
        with working_dir(stage):
            r = labels.RUN_FOLDERS_INVERSE
            analyze_round1(
                r["study1/round1"],
                f"{out}/study1/round1",
                f"{root}/configs/study1/t4_reference.json",
                f"{root}/{labels.DEVIATIONS_STUDY1_ROUND1}",
            )
            link(f"{out}/study1/round1/results.json", labels.RECORDED_INPUTS["round1_results"])
            analyze_round2(r["study1/round2"], f"{out}/study1/round2", labels.RECORDED_INPUTS["round1_results"], spec2)
            analyze_api_cost(r["study2"], f"{out}/study2", f"{out}/study1/round2", spec2)
            write_decision_study2(
                f"{out}/study2/DECISION.md",
                json.load(open(f"{out}/study1/round2/results_A.json")),
                json.load(open(f"{out}/study2/results_C.json")),
                r["study1/round2"],
                r["study2"],
            )
            link(f"{out}/study2/results_C.json", labels.RECORDED_INPUTS["study2_results"])
            with time_zone(labels.ANALYSIS_TZ):
                analyze_code(r["study3"], f"{out}/study3", spec3, f"{runs}/study3/separation_check.json")
                analyze_automix(
                    r["study2"],
                    labels.RECORDED_INPUTS["study2_results"],
                    f"{runs}/automix/samples",
                    f"{out}/automix",
                    spec3,
                )
            (snapshot,) = glob.glob(f"{runs}/market_map/prices_snapshot_*.json")
            profiles = task_profiles(
                [f"{r['study2']}/predictions_C.json", f"{r['study2']}/predictions_C_L5.json"],
                f"{r['study3']}/predictions_code.json",
            )
            build_map(
                snapshot,
                profiles,
                labels.RECORDED_INPUTS["study2_results"],
                f"{r['study2']}/config_C.json",
                f"{out}/market_map",
            )
        write_decision_study3(
            f"{out}/study3/DECISION.md", f"{out}/study3/results_code.json", f"{out}/automix/results_automix.json"
        )
        export_tables(out, out)
    finally:
        shutil.rmtree(stage)
    for leftover in (
        "study1/round2/scores_A.npz",
        "study2/test_loads.log",
        "study3/test_loads.log",
        "automix/test_loads.log",
    ):  # working files of the analyses, not results
        if os.path.exists(f"{out}/{leftover}"):
            os.remove(f"{out}/{leftover}")
