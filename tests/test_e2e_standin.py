"""End-to-end run of every pipeline with small stand-in models and the mock API server.

1. round 2 (A0-A5) with Llama-3 stand-ins -> interrupted A4 is resumed -> analysis -> smoke check.
2. round 1 (S0-S4) with Qwen2.5 stand-ins (large vocabulary padded as in the real 0.5B/7B pair) -> analysis -> smoke.
3. C1 with Qwen2.5-0.5B on 3 questions per set of GSM8K, MATH, TriviaQA -> the four API stages against the mock
   server -> Study 2 analysis -> DECISION.md from the round 2 and Study 2 results.
Needs the stand-in models and the datasets in the local Hugging Face cache.
Run with: pytest -m models tests/test_e2e_standin.py
"""

# ruff: noqa: E402  (the package imports torch: they follow the importorskip check)

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.models
DEVICE = os.environ.get("TEST_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # deterministic eager path (no CUDA-graph acceleration choice)

pytest.importorskip("torch")

from test_api_mock import env as api_env, start_mock

from vte_cascade.api_cost import local_stage as api_cost_local
from vte_cascade.api_cost.verdict import write_decision
from vte_cascade.local_gpu.analysis_round1 import analyze_round1
from vte_cascade.local_gpu.analysis_round2 import analyze_round2
from vte_cascade.local_gpu.round1 import Round1Config, Round1Pipeline
from vte_cascade.local_gpu.round2 import Round2Config, Round2Pipeline
from vte_cascade.local_gpu.smoke import smoke_check

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DTYPE = "float32" if DEVICE == "cpu" else "float16"
SIZES = dict(dev=8, cal=8, test=6, time=3, s0=2, s0_sd=2, s1=3, kdev=4, warm=1, c8=4)
MICRO = dict(micro_repeats=1, micro_block_lengths=[1, 16, 256])


@pytest.fixture(scope="module", autouse=True)
def offline():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


@pytest.fixture(scope="module")
def round2_run(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("out_A"))
    cfg = Round2Config(
        out_dir=out,
        smoke=True,
        small_model="trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        large_model="unsloth/Llama-3.2-1B-Instruct",
        device=DEVICE,
        dtype=DTYPE,
        max_new_tokens=48,
        sizes=SIZES,
        **MICRO,
    )
    assert Round2Pipeline(cfg).run_all() == 0, open(f"{out}/STATUS.txt").read()
    return out, cfg


def test_round2_resume_analysis_smoke(round2_run):
    out, cfg = round2_run
    # simulate a crash in the middle of A4: drop the stage marker and the last finished questions
    os.remove(f"{out}/A4.done")
    lines = open(f"{out}/s4_partial.jsonl").read().splitlines()
    open(f"{out}/s4_partial.jsonl", "w").write("\n".join(lines[: len(lines) - 4]) + "\n")
    os.remove(f"{out}/timing_time.json")
    assert Round2Pipeline(cfg).run_all() == 0
    log = open(f"{out}/logs/A0.log").read() + open(f"{out}/logs/A4.log").read()
    assert (
        "A0 already DONE, skipped" in log and "M6: 2 done, 1 to do" in log
    ), "only the missing A4 questions are redone"
    keys = [json.loads(line)["key"] + str(json.loads(line)["i"]) for line in open(f"{out}/s4_partial.jsonl")]
    assert len(keys) == len(set(keys)) == 12 * SIZES["time"]
    result = analyze_round2(out, None, None, f"{ROOT}/preregistration/v8_1/SPEC.md", n_boot=50)
    assert result["checks"]["C11 prediction file hashed before the first TEST timing"]["ok"]
    assert all(result["consistency"].values()), result["consistency"]
    assert smoke_check(out, f"{out}/results_A.json", ["A0", "A1", "A2", "A3", "A4", "A5"], ("C3", "C6", "C8"))


def test_round1_pipeline(tmp_path):
    out = str(tmp_path / "out_v7")
    cfg = Round1Config(
        out_dir=out,
        smoke=True,
        small_model="Qwen/Qwen2.5-0.5B-Instruct",
        large_model="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        device=DEVICE,
        dtype=DTYPE,
        max_new_tokens=64,
        sizes={k: v for k, v in SIZES.items() if k != "c8"},
        pad_vocab=152064,
    )
    assert Round1Pipeline(cfg).run_all() == 0, open(f"{out}/STATUS.txt").read()
    result = analyze_round1(
        out, None, f"{ROOT}/configs/study1/t4_reference.json", f"{ROOT}/preregistration/v7/SPEC_DEVIATIONS.md"
    )
    assert result["gate"]["verdict"] in ("INVALID", "RED", "YELLOW", "GREEN") and all(result["consistency"].values())
    assert smoke_check(out, f"{out}/results.json", ["S0", "S1", "S2", "S3", "S4"], ("C3", "C6"))


def test_api_cost_local_api_and_decision(round2_run, tmp_path):
    run = str(tmp_path / "out_C")
    cfg = api_cost_local.ApiCostLocalConfig(
        out_dir=run,
        model="Qwen/Qwen2.5-0.5B-Instruct",
        device=DEVICE,
        dtype=DTYPE,
        max_new_tokens={"gsm8k": 96, "math": 96, "triviaqa": 32},
        questions_per_set=3,
    )
    assert api_cost_local.ApiCostLocalPipeline(cfg).run_all() == 0, open(f"{run}/STATUS.txt").read()
    assert api_cost_local.smoke_check(run)
    stages = {line.split("stage=")[1].split()[0] for line in open(f"{run}/test_loads.log")}
    assert stages == {"C1"}, "only C1 loads the TEST sets"
    answers = {}
    for name in os.listdir(f"{run}/small"):
        if name.endswith(".jsonl"):
            for line in open(f"{run}/small/{name}"):
                r = json.loads(line)
                answers[r["question"]] = r["text"]
    json.dump(answers, open(tmp_path / "answers.json", "w"))
    proc, base = start_mock(
        ["--answers", str(tmp_path / "answers.json"), "--agree", "0.6", "--rate429", "0.05", "--rate500", "0.03"]
    )
    try:
        from test_api_mock import CFG

        json.dump(CFG, open(tmp_path / "cfg.json", "w"))
        environment = api_env(base)
        for args in (
            ["study2", "api-smoke", "--out", run, "--config", str(tmp_path / "cfg.json")],
            ["study2", "api-devcal", "--out", run, "--config", str(tmp_path / "cfg.json"), "--repeat-n", "2"],
            ["study2", "api-test", "--out", run],
            ["study2", "api-l5", "--out", run, "--repeat-n", "2"],
        ):
            r = subprocess.run(
                [sys.executable, "-m", "vte_cascade.cli", *args],
                capture_output=True,
                text=True,
                env=environment,
                cwd=ROOT,
                timeout=1800,
            )
            assert r.returncode == 0, (args, r.stdout[-2000:] + r.stderr[-2000:])
    finally:
        proc.kill()
    out_a, _ = round2_run
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "vte_cascade.cli",
            "study2",
            "analyze",
            "--run",
            run,
            "--out",
            str(tmp_path / "res_C"),
            "--round2-results",
            out_a,
            "--n-boot",
            "50",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=1800,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    results_c = json.load(open(tmp_path / "res_C" / "results_C.json"))
    assert len(results_c["settings"]) == 15 and results_c["checks"]["C6' data"]["ok"], results_c["checks"]["C6' data"]
    results_a = json.load(open(f"{out_a}/results_A.json"))
    verdict = write_decision(str(tmp_path / "DECISION.md"), results_a, results_c, out_a, run)
    assert verdict in ("INVALID", "CONTINUE", "CONTINUE-REFRAMED", "CHANGE-METHOD")
    assert "## Verdict:" in open(tmp_path / "DECISION.md").read()
