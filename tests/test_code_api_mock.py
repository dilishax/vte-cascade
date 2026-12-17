"""Code-task API stages against the mock server: model probe, the a-priori guard, DEV/CAL with the pause for
registration, the K-TEST guards (hashes, registration), MAX_USD stop and resume, and the pipeline smoke
(Study 3 SPEC Sections 3.8-3.10, 6.2)."""

import json
import os
import shutil

import pytest
from code_fixtures import fake_code_run
from test_api_mock import PY, ROOT, env, mock_stats, run_script, start_mock

pytestmark = pytest.mark.datasets

MODELS = {"L1": "m/one", "L2": "m/two", "L5": "m/five"}
STUDY2_RESULTS = f"{ROOT}/results/study2/results_C.json"


def config(base: str, path: str, max_usd: float = 15) -> str:
    cfg = {
        "provider": "mock",
        "api_base": base,
        "prices_verified_on": "2026-11-14 (mock)",
        "RENT_USD_PER_HOUR": 0.09,
        "MAX_USD": max_usd,
        "models": {r: {"id": m} for r, m in MODELS.items()},
        "prices": {m: {"in": 0.1, "out": 0.5, "provider_tag": "mock/fp8"} for m in MODELS.values()},
    }
    json.dump(cfg, open(path, "w"))
    return path


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("code") / "out_code")
    fake_code_run(d)
    return d


@pytest.fixture(scope="module")
def mock(base_run):
    proc, base = start_mock(["--answers", f"{base_run}/mock_answers.json", "--rate429", "0.05", "--rate500", "0.03"])
    yield base
    proc.terminate()


def fresh(base_run, tmp_path, name="run"):
    d = str(tmp_path / name)
    shutil.copytree(base_run, d)
    return d


STAGES = {
    "code_api_smoke.py": ["study3", "api-smoke"],
    "code_apriori.py": ["study3", "apriori"],
    "code_api_devcal.py": ["study3", "api-devcal"],
    "code_api_test.py": ["study3", "api-test"],
    "code_relabel_local.py": ["study3", "relabel"],
}


def stage(script, out, e, *extra):
    return run_script([*STAGES[script], "--out", out, *extra], e)


def test_full_order_and_guards(base_run, mock, tmp_path):
    out = fresh(base_run, tmp_path)
    cfg = config(mock, str(tmp_path / "cfg.json"))
    e = env(mock)
    code, text = stage("code_api_devcal.py", out, e, "--config", cfg)
    assert code != 0 and "REFUSED" in text and "vte study3 relabel" in text
    code, text = stage(
        "code_api_smoke.py", out, e, "--config", cfg, "--study2-results", STUDY2_RESULTS, "--models-only"
    )
    assert code == 0 and "API SMOKE PASS" in text, text
    code, text = stage("code_apriori.py", out, e, "--config", cfg, "--study2-results", STUDY2_RESULTS)
    assert code != 0 and "REFUSED" in text and "vte study3 relabel" in text
    code, text = stage("code_relabel_local.py", out, e)
    assert code == 0 and "RELABEL DONE" in text, text
    code, text = stage("code_api_devcal.py", out, e, "--config", cfg)
    assert code != 0 and "REFUSED" in text and "predictions_code_apriori" in text
    code, text = stage("code_apriori.py", out, e, "--config", cfg, "--study2-results", STUDY2_RESULTS)
    assert code == 0 and "written and hashed" in text, text
    apriori = json.load(open(f"{out}/predictions_code_apriori.json"))
    assert set(apriori["models"]) == {"L1", "L2", "L5"} and 0 < apriori["inputs"]["a0"] <= 1
    code, text = stage("code_api_test.py", out, e, "--registration", "osf-x")
    assert code != 0 and "REFUSED" in text and "predictions_code.json" in text
    code, text = stage("code_api_devcal.py", out, e, "--config", cfg, "--repeat-n", "4")
    assert code == 3 and "OpenTimestamps" in text and "API DEVCAL DONE" in text, text
    pred = json.load(open(f"{out}/predictions_code.json"))
    assert set(pred["settings"]) == {"L1", "L5", "L2"}
    assert {"P2", "P9", "P10", "P11"} <= set(pred["settings"]["L1"]["methods"])
    assert len(open(f"{out}/exec/m__one/dev_Grep.jsonl").readlines()) == 4
    code, text = stage("code_api_test.py", out, e)
    assert code != 0 and "no registration reference" in text
    code, text = stage("code_apriori.py", out, e, "--config", cfg, "--study2-results", STUDY2_RESULTS)
    assert "already written" in text
    tampered = fresh(out, tmp_path, "tampered")
    with open(f"{tampered}/predictions_code.json", "a") as f:
        f.write(" ")
    code, text = stage("code_api_test.py", tampered, e, "--registration", "osf-x")
    assert code != 0 and "REFUSED" in text
    code, text = stage("code_api_test.py", out, e, "--registration", "osf-abc123")
    assert code == 0 and "API TEST DONE" in text, text
    status = open(f"{out}/STATUS.txt").read()
    assert "REGISTRATION predictions osf-abc123" in status
    assert status.index("PREDICTION predictions_code_apriori") < status.index("K-DEVCAL START")
    assert status.index("REGISTRATION predictions") < status.index("K-TEST START")
    for m in ("m__one", "m__two", "m__five"):
        assert len(open(f"{out}/exec/{m}/test_G.jsonl").readlines()) == 10
    code, text = run_script(["study3", "analyze", "--run", out, "--n-boot", "30"], e)
    assert code == 0 and "K-R " in text, text
    res = json.load(open(f"{out}/results_code.json"))
    assert set(res["models"]) == {"L1", "L5", "L2"} and len(res["K-G"]) and res["checks"]["V5 prediction files"]["ok"]
    assert res["checks"]["V2 execution"]["value"]["b_infra_failure_share"] == 0.0
    assert not res["checks"]["V7 separation"]["ok"] and res["invalid"]
    assert "## 7. Regime (K-R)" in open(f"{out}/results_code.md").read()


def test_apriori_refused_after_any_large_call(base_run, mock, tmp_path):
    out = fresh(base_run, tmp_path)
    cfg = config(mock, str(tmp_path / "cfg.json"))
    stage("code_api_smoke.py", out, env(mock), "--config", cfg, "--study2-results", STUDY2_RESULTS, "--models-only")
    stage("code_relabel_local.py", out, env(mock))
    os.makedirs(f"{out}/api/m__one", exist_ok=True)
    open(f"{out}/api/m__one/code_dev_G.jsonl", "w").write('{"key": "x"}\n')
    code, text = stage("code_apriori.py", out, env(mock), "--config", cfg, "--study2-results", STUDY2_RESULTS)
    assert code != 0 and "REFUSED" in text


def test_max_usd_stop_then_resume(base_run, mock, tmp_path):
    out = fresh(base_run, tmp_path)
    cfg = config(mock, str(tmp_path / "cfg.json"))
    e = env(mock)
    stage("code_api_smoke.py", out, e, "--config", cfg, "--study2-results", STUDY2_RESULTS, "--models-only")
    stage("code_relabel_local.py", out, e)
    stage("code_apriori.py", out, e, "--config", cfg, "--study2-results", STUDY2_RESULTS)
    code, text = stage("code_api_devcal.py", out, env(mock, MAX_USD=0.003), "--config", cfg, "--repeat-n", "4")
    assert code != 0 and "MAX_USD" in text, text
    sent_first = sum(len(open(os.path.join(r, f)).readlines()) for r, _, fs in os.walk(f"{out}/api") for f in fs)
    assert 0 < sent_first < 3 * (10 + 10 + 10 + 4)
    code, text = stage("code_api_devcal.py", out, e, "--config", cfg, "--repeat-n", "4")
    assert code == 3, text
    lines = [json.loads(x) for r, _, fs in os.walk(f"{out}/api") for f in fs for x in open(os.path.join(r, f))]
    keys = [x["key"] for x in lines]
    assert len(keys) == len(set(keys)) == 3 * (10 + 10 + 10 + 10 + 4)


def test_pipeline_smoke(base_run, mock, tmp_path):
    out, smoke_out = str(tmp_path / "out_code"), fresh(base_run, tmp_path, "out_code_smoke")
    cfg = config(mock, str(tmp_path / "cfg.json"))
    before = mock_stats(mock)["ok"]
    code, text = run_script(
        [
            "study3",
            "api-smoke",
            "--out",
            out,
            "--smoke-out",
            smoke_out,
            "--config",
            cfg,
            "--study2-results",
            STUDY2_RESULTS,
        ],
        env(mock),
    )
    assert code == 0 and "API SMOKE PASS" in text, text
    assert mock_stats(mock)["ok"] - before <= 60
    assert os.path.exists(f"{out}/models_resolved.json") and not os.path.exists(f"{out}/predictions_code.json")
    assert "SMOKE-NOT-A-REGISTRATION" in open(f"{smoke_out}/STATUS.txt").read()
    assert PY


def test_relabel_reports_server_differences(base_run, tmp_path):
    from vte_cascade.code_transfer.setting import read_small
    from vte_cascade.tasks.code.relabel import relabel_local

    out = fresh(base_run, tmp_path)
    rows = [json.loads(x) for x in open(f"{out}/small/dev.jsonl")]
    rows[0]["label"]["digest"] = "0" * 64  # as if the server had produced other outputs
    rows[1]["Zs"] = not rows[1]["Zs"]
    rows[1]["label"]["Z"] = rows[1]["Zs"]
    with open(f"{out}/small/dev.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    report = relabel_local(out)
    dev = report["sets"]["dev"]
    assert dev["n_relabelled"] == 10 and dev["n_digest_differs"] == 1 and dev["n_Z_differs"] == 1
    assert report["sets"]["cal"]["n_digest_differs"] == 0 and report["sets"]["cal"]["n_Z_differs"] == 0
    here, _ = read_small(out, "dev", "K-AN")
    assert here[1]["Zs"] != here[1]["Zs_server"] and here[0]["label"]["digest"] != "0" * 64
    assert "K-RELABEL DONE" in open(f"{out}/STATUS.txt").read()
