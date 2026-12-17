"""The AutoMix comparison analysis on a small copy of the released Study 2 outputs (read only), synthetic scores."""

import json
import os

import numpy as np
import pytest

from vte_cascade.automix.analysis import analyze_automix
from vte_cascade.tasks.answers import DATASETS

pytestmark = pytest.mark.data
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 40


def study2_dir():
    d = os.path.abspath(f"{os.environ.get('VTE_RUNS_DIR', f'{ROOT}/runs')}/study2")
    if not os.path.exists(f"{d}/config_C.json"):
        pytest.skip("set VTE_RUNS_DIR to the saved run outputs")
    return d


def test_automix_analysis_on_small_copy(tmp_path):
    src = study2_dir()
    copy = tmp_path / "out_C"
    (copy / "small").mkdir(parents=True)
    os.symlink(f"{src}/api", copy / "api")
    for name in ("config_C.json",):
        (copy / name).write_text(open(f"{src}/{name}").read())
    (copy / "small" / "timing.json").write_text(open(f"{src}/small/timing.json").read())
    samples = tmp_path / "out_automix" / "samples"
    samples.mkdir(parents=True)
    rng = np.random.default_rng(0)
    timing = {}
    for ds in DATASETS:
        for split in ("dev", "cal", "test"):
            lines = open(f"{src}/small/{ds}_{split}.jsonl").read().splitlines()[:N]
            (copy / "small" / f"{ds}_{split}.jsonl").write_text("\n".join(lines) + "\n")
            os.symlink(f"{src}/small/{ds}_{split}.npz", copy / "small" / f"{ds}_{split}.npz")
            if split != "dev":
                rows = [json.loads(x) for x in lines]
                with open(samples / f"{ds}_{split}.jsonl", "w") as f:
                    for r in rows:
                        f.write(
                            json.dumps({"qid": r["qid"], "id": r["id"], "samples": [], "p10": float(rng.uniform())})
                            + "\n"
                        )
        timing[ds] = {s: {"seconds": 10.0, "n": N, "k": 8} for s in ("cal", "test")}
    json.dump(timing, open(tmp_path / "out_automix" / "timing.json", "w"))
    out = tmp_path / "out_automix"
    before = sorted(os.listdir(src))
    res = analyze_automix(str(copy), f"{ROOT}/results/study2/results_C.json", str(samples), str(out), n_boot=20)
    assert sorted(os.listdir(src)) == before and not os.path.exists(f"{copy}/test_loads.log")
    assert len(res["settings"]) == 15 and 0 <= res["K-A"]["V5_wins"] <= 15
    assert "posthoc_gsm8k_split" in res["settings"]["L1|gsm8k"]
    assert "K-A" in open(out / "results_automix.md").read()
