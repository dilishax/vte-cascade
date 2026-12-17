"""API client and API stages against the mock server: retries, HTTP-200 errors, provider pinning, spend cap,
missing key, kill and resume, model resolution (incl. the Qwen3 non-thinking switch), the order
DEV/CAL -> hashed prediction file -> TEST, the L5 hash rule, and the Study 2 analysis on the result."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

from vte_cascade.api_cost.setting import read_small_outputs
from vte_cascade.providers import api_client
from vte_cascade.registration import prediction_files
from vte_cascade.tasks.answers import DATASETS, MATH_SUFFIX, parse_answer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CFG = {
    "provider": "mock",
    "api_base": "http://127.0.0.1:1/v1/openai",
    "prices_verified_on": "2026-11-12 (mock)",
    "RENT_USD_PER_HOUR": 0.3,
    "MAX_USD": 30,
    "models": {
        "L1": {"id": "m/one"},
        "L2": {"id": "m/two"},
        "L3": {"id": "m/three"},
        "L4": {"id": "m/qwen3-think", "no_think": True},
    },
    "L4_fallbacks": ["m/fallback1"],
    "L5_candidates": ["m/c1", "m/c2", "m/c3", "m/c4-nolp"],
    "prices": {
        m: {"in": 0.1, "out": 0.5, "provider": "Mock", "provider_tag": "mock/fp8", "quantization": "fp8"}
        for m in [
            "m/one",
            "m/two",
            "m/three",
            "m/qwen3-think",
            "m/fallback1",
            "m/c1",
            "m/c2",
            "m/c3",
            "m/c4-nolp",
            "m/dead",
            "m/missing",
        ]
    },
}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_mock(args=()):
    port = free_port()
    proc = subprocess.Popen(
        [PY, f"{ROOT}/tests/mock_api_server.py", "--port", str(port), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc.stdout.readline()
    return proc, f"http://127.0.0.1:{port}/v1/openai"


def mock_stats(base: str) -> dict:
    return json.loads(urllib.request.urlopen(base.replace("/v1/openai", "/stats")).read())


def fake_run(d: str, n: int = 12, dataset: str = "gsm8k") -> None:
    """A minimal Study 2 run folder (small-model outputs + timing) for one dataset."""
    os.makedirs(f"{d}/small", exist_ok=True)
    timing = {}
    for split in ("dev", "cal", "test"):
        gold = lambda i: {"gsm8k": float(i + 1), "math": str(i + 1), "triviaqa": [str(i + 1)]}[dataset]  # noqa: E731
        rows = [
            {
                "qid": i,
                "id": f"{split}:{i}",
                "question": f"Q{split}{i}: what is {i}+1?",
                "gold": gold(i),
                "prompt": f"Q{split}{i}: what is {i}+1?" + MATH_SUFFIX,
                "short_prompt": f"Q{split}{i}: short",
                "text": f"... \\boxed{{{i + 1}}}",
                "answer": parse_answer(dataset, f"\\boxed{{{i + 1}}}"),
                "Zs": True,
                "trunc": False,
                "len": 10,
                "sc_answers": [],
                "sc_share": float(i % 3) / 2,
                "self_lo": float(i % 5) - 2,
                "self_case": "yes+no",
                "S": [0.1 * i, -1, 1, 0.5, 10, -0.5],
            }
            for i in range(n)
        ]
        with open(f"{d}/small/{dataset}_{split}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        np.savez(
            f"{d}/small/{dataset}_{split}.npz",
            S=np.array([r["S"] for r in rows]),
            self_lo=np.array([r["self_lo"] for r in rows]),
            sc_share=np.array([r["sc_share"] for r in rows]),
            H=np.random.default_rng(0).normal(size=(n, 16)).astype(np.float32),
            Zs=np.ones(n),
            len=np.full(n, 10),
            trunc=np.zeros(n, bool),
        )
        timing[split] = {
            c: {"seconds": 1.0, "n": n, "batch": 4, "tokens": 100} for c in ("greedy", "sc", "tf", "hidden")
        }
    path = f"{d}/small/timing.json"
    all_timing = json.load(open(path)) if os.path.exists(path) else {}
    all_timing[dataset] = timing
    json.dump(all_timing, open(path, "w"))


def env(base: str, **extra) -> dict:
    return dict(
        os.environ, OPENROUTER_API_KEY="test-key-not-real", API_BASE=base, **{k: str(v) for k, v in extra.items()}
    )


def run_script(args, environment, timeout=900):
    r = subprocess.run(
        [PY, "-m", "vte_cascade.cli", *args], capture_output=True, text=True, env=environment, timeout=timeout, cwd=ROOT
    )
    return r.returncode, r.stdout + r.stderr


@pytest.fixture
def mock():
    procs = []

    def start(args=()):
        proc, base = start_mock(args)
        procs.append(proc)
        return base

    yield start
    for p in procs:
        p.kill()


def test_retries_and_records(tmp_path, mock):
    base = mock(
        [
            "--rate429",
            "0.15",
            "--rate500",
            "0.1",
            "--rate_timeout",
            "0.05",
            "--rate_err200",
            "0.1",
            "--timeout_sleep",
            "3",
            "--cost_factor",
            "1.5",
        ]
    )
    d = str(tmp_path)
    fake_run(d)
    json.dump(CFG, open(f"{d}/cfg.json", "w"))
    config = api_client.frozen_config(d, f"{d}/cfg.json")
    rows, _ = read_small_outputs(d, "gsm8k", "dev", "C3-DEVCAL")
    jobs = api_client.make_jobs(d, "m/one", "gsm8k", "dev", rows, ["G", "V", "S"], False)
    client = api_client.Client(base, "k", config, 30, 0.0, 4, time_scale=0.002).run(jobs)
    st = mock_stats(base)
    assert not client.failed and client.n_ok == 36 and st["429"] + st["500"] + st["timeout"] > 0 and st["err200"] > 0, (
        client.failed,
        st,
    )
    records = api_client.cached_records(f"{d}/api/m__one/gsm8k_dev_V.jsonl")
    r0 = next(iter(records.values()))
    assert (
        len(records) == 12
        and r0["usage"]["prompt_tokens"] > 0
        and r0["usd"] > 0
        and r0["provider_model"] == "m/one-mock"
    )
    assert "Authorization" not in json.dumps(r0)
    assert (
        all(api_client.top_logprobs(r) for r in records.values())
        and r0["request"]["top_logprobs"] == 20
        and r0["request"]["max_tokens"] == 1
    )
    assert (
        r0["request"]["provider"] == {"order": ["mock/fp8"], "allow_fallbacks": False, "require_parameters": True}
        and r0["provider"] == "mock/fp8"
    )
    assert (
        r0["usd_reported"] > r0["usd_list"] > 0 and r0["usd"] == r0["usd_reported"]
    ), "spend counted = max(list price, reported cost)"
    assert all(
        r["response"].get("choices") for r in records.values()
    ), "HTTP-200 error bodies are retried, never recorded"
    assert abs(sum(api_client.total_spend(d).values()) - client.spent) < 1e-12
    assert not api_client.make_jobs(
        d, "m/one", "gsm8k", "dev", rows, ["G", "V", "S"], False
    ), "finished calls are not made again"
    assert "test-key" not in "".join(
        open(os.path.join(r, f)).read() for r, _, fs in os.walk(d) for f in fs if f.endswith(".jsonl")
    )


EXECUTE_SNIPPET = (
    "import sys; from vte_cascade.providers import api_client as a;"
    " from vte_cascade.api_cost.setting import read_small_outputs as"
    " r; d = sys.argv[1]; cfg = a.frozen_config(d, sys.argv[2] if len(sys.argv) > 2 else None); rows, _ = r(d, 'gsm8k',"
    " 'dev', 'C3-DEVCAL'); a.execute(d, cfg, a.make_jobs(d, sys.argv[3] if len(sys.argv) > 3 else 'm/one', 'gsm8k',"
    " 'dev', rows, ['G', 'V', 'S'][:int(sys.argv[4]) if len(sys.argv) > 4 else 3], False), 'test')"
)


def test_kill_and_resume(tmp_path, mock):
    base = mock(["--sleep", "0.2"])
    d = str(tmp_path)
    fake_run(d, n=40)
    json.dump(CFG, open(f"{d}/cfg.json", "w"))
    cmd = [PY, "-c", EXECUTE_SNIPPET, d, f"{d}/cfg.json"]
    proc = subprocess.Popen(cmd, env=env(base), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    n_first = sum(len(api_client.cached_records(f"{d}/api/m__one/gsm8k_dev_{c}.jsonl")) for c in "GVS")
    assert 0 < n_first < 120, n_first
    r = subprocess.run(cmd, env=env(base), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    keys = [
        json.loads(line)["key"]
        for c in "GVS"
        for line in open(f"{d}/api/m__one/gsm8k_dev_{c}.jsonl")
        if line.strip().endswith("}")
    ]
    assert len(keys) == len(set(keys)) == 120, "nothing lost, nothing recorded twice"
    assert mock_stats(base)["ok"] <= 120 + 8, "at most the in-flight calls (concurrency 8) are sent again after a kill"


def test_spend_cap_missing_key_and_failures(tmp_path, mock):
    base = mock()
    d = str(tmp_path)
    fake_run(d, n=40)
    json.dump(dict(CFG, MAX_USD=0.003), open(f"{d}/cfg.json", "w"))
    cmd = [PY, "-c", EXECUTE_SNIPPET, d, f"{d}/cfg.json", "m/one", "1"]
    r = subprocess.run(cmd, env=env(base), capture_output=True, text=True)
    assert r.returncode != 0 and "MAX_USD" in r.stdout + r.stderr
    assert 0 < sum(api_client.total_spend(d).values()) <= 0.003 + 1e-12
    no_key = env(base)
    no_key.pop("OPENROUTER_API_KEY")
    r = subprocess.run(cmd, env=no_key, capture_output=True, text=True)
    assert r.returncode == 2 and "OPENROUTER_API_KEY is not set" in r.stdout
    rows, _ = read_small_outputs(d, "gsm8k", "cal", "C3-DEVCAL")
    dead = api_client.Client(base, "k", dict(CFG), 30, 0.0, 2, time_scale=0.001)
    dead.max_tries = 3
    dead.run(api_client.make_jobs(d, "m/dead", "gsm8k", "cal", rows[:2], ["S"], False))
    assert len(dead.failed) == 2 and "gave up after 3 tries" in dead.failed[0][1]
    import http.client

    def flaky(client, always):  # an exception outside the retried list must be reported, never lost silently
        calls, real = [0], client.post

        def post(body, timeout):
            calls[0] += 1
            if always or calls[0] == 1:
                raise RuntimeError("boom") if always else http.client.IncompleteRead(b"")
            return real(body, timeout)

        client.post = post
        return client

    retried = flaky(api_client.Client(base, "k", dict(CFG), 30, 0.0, 1, time_scale=0.001), False).run(
        api_client.make_jobs(d, "m/one", "gsm8k", "cal", rows[2:3], ["S"], False)
    )
    reported = flaky(api_client.Client(base, "k", dict(CFG), 30, 0.0, 1, time_scale=0.001), True).run(
        api_client.make_jobs(d, "m/one", "gsm8k", "cal", rows[3:4], ["S"], False)
    )
    assert retried.n_ok == 1 and not retried.failed
    assert reported.n_ok == 0 and len(reported.failed) == 1 and "unexpected RuntimeError" in reported.failed[0][1]


def test_full_flow_and_analysis(tmp_path, mock):
    """smoke -> devcal -> prediction file -> test (refused before) -> l5 -> Study 2 analysis."""
    d = str(tmp_path)
    run = f"{d}/C"
    for ds in DATASETS:
        fake_run(run, n=24, dataset=ds)
    answers = {}
    for ds in DATASETS:
        for split in ("dev", "cal", "test"):
            for line in open(f"{run}/small/{ds}_{split}.jsonl"):
                r = json.loads(line)
                answers[r["question"]] = r["text"]
    json.dump(answers, open(f"{d}/answers.json", "w"))
    base = mock(["--answers", f"{d}/answers.json", "--agree", "0.6"])
    json.dump(CFG, open(f"{d}/cfg.json", "w"))
    e = env(base)
    rc, out = run_script(["study2", "api-test", "--out", run], e)
    assert rc != 0 and "models_resolved.json missing" in out
    rc, out = run_script(["study2", "api-smoke", "--models-only", "--out", f"{d}/M", "--config", f"{d}/cfg.json"], e)
    assert (
        rc == 0
        and out.strip().endswith("API SMOKE PASS")
        and "models-only smoke calls: 16 (limit 30)" in out
        and not os.path.exists(f"{d}/M/api")
    ), out
    resolved = json.load(open(f"{d}/M/models_resolved.json"))
    assert (
        resolved["L5_candidates_passed"] == ["m/c1", "m/c2", "m/c3"]
        and "No endpoints found" in resolved["probe"]["L5:m/c4-nolp"]["reason"]
    )
    assert (
        resolved["models"]["L4"]["id"] == "m/qwen3-think"
        and resolved["probe"]["L4"]["ok"]
        and not resolved["probe"]["L4"]["thinking"]
    )
    bad = dict(CFG, models=dict(CFG["models"], L4={"id": "m/qwen3-think", "no_think": False}), L4_fallbacks=[])
    json.dump(bad, open(f"{d}/cfg_bad.json", "w"))
    rc, out = run_script(
        ["study2", "api-smoke", "--models-only", "--out", f"{d}/M2", "--config", f"{d}/cfg_bad.json"], e
    )
    assert rc != 0 and "thinking/reasoning True" in out, "reasoning returned -> L4 must fail"
    rc, out = run_script(
        ["study2", "api-smoke", "--out", run, "--smoke-out", f"{d}/none", "--config", f"{d}/cfg.json"], e
    )
    assert rc == 0 and "API SMOKE PASS" in out, out
    rc, out = run_script(["study2", "api-test", "--out", run], e)
    assert rc != 0 and "REFUSED" in out
    rc, out = run_script(["study2", "api-devcal", "--out", run, "--config", f"{d}/cfg.json", "--repeat-n", "3"], e)
    assert rc == 0 and "API DEVCAL DONE" in out, out[-3000:]
    assert not [f for f in os.listdir(f"{run}/api/m__one") if "_test_" in f], "no TEST call before the prediction file"
    pred = json.load(open(f"{run}/predictions_C.json"))
    assert len(pred["settings"]) == 12 and "a_star_P2" in pred["settings"]["L1|gsm8k"]
    rc, out = run_script(["study2", "api-test", "--out", run], e)
    assert rc == 0 and "API TEST DONE" in out, out[-3000:]
    rc, out = run_script(["study2", "api-l5", "--out", run, "--repeat-n", "3"], e)
    assert rc == 0 and "API L5 DONE" in out, out[-3000:]
    digest = prediction_files.prediction_record(f"{run}/STATUS.txt", "predictions_C")[0]
    expected = ["m/c1", "m/c2", "m/c3"][int(digest[:8], 16) % 3]
    assert f"L5_CHOSEN {expected}" in open(f"{run}/STATUS.txt").read(), "L5 follows the hash rule"
    rc, out = run_script(["study2", "analyze", "--run", run, "--out", f"{d}/res", "--n-boot", "50"], e)
    assert rc == 0, out[-3000:]
    res = json.load(open(f"{d}/res/results_C.json"))
    assert len([k for k in res["settings"] if "missing" not in res["settings"][k]]) == 15
    assert (
        res["checks"]["C11 prediction files hashed before TEST calls"]["ok"]
        and res["checks"]["C6' data"]["value"]["TEST read by stages"]
    )
    assert all(
        os.path.exists(f"{d}/res/figures/{f}") for f in ("price_sweep.csv", "regime_map.csv", "pareto_L1_gsm8k.csv")
    )
    sv = res["settings"]["L1|gsm8k"]
    s2, s4 = sv["C-$_rent_sens"]["0.2"], sv["C-$_rent_sens"]["0.4"]
    assert set(res["rent_sensitivity"]["rents"]) == {"0.2", "0.4"} and "H3a" in res["rent_sensitivity"]["rents"]["0.4"]
    assert abs(s2["P1"]["usd_per_q"] - sv["C-$"]["P1"]["usd_per_q"]) < 1e-12
    assert s4["P5"]["usd_per_q"] > sv["C-$"]["P5"]["usd_per_q"] > s2["P5"]["usd_per_q"]  # mock primary rent 0.3
    robust = sv["robust_gsm8k_test_resplit"]
    assert (
        len(robust) == 21 and robust[0]["n_cal"] == 12 and "robust_gsm8k_test_resplit" not in res["settings"]["L1|math"]
    )
    assert not os.path.exists(f"{run}/results_C.json"), "the analysis writes only into --out"
