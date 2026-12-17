"""Study 4 Phase B driver: job building, cache resume, step order guards (no network, no GPU)."""

import pytest
from test_study4_api import CONFIG, MMLU_ROW

from vte_cascade.study4 import regime, run_gate


def test_jobs_cover_g_v_s_and_resume(tmp_path):
    rows = [dict(MMLU_ROW, qid=i, id=f"q{i}") for i in range(3)]
    j = run_gate.jobs(tmp_path, CONFIG, "T1", "mmlu_pro", "probe", rows)
    assert len(j) == 9 and {x["call"] for x in j} == {"G", "V", "S"}
    assert all(x["key"].startswith("m/one|mmlu_pro|probe|") for x in j)
    v = [x for x in j if x["call"] == "V"][0]["body"]
    assert v["messages"][1]["content"] == "draft" and v["top_logprobs"] == 20
    # a cached record is not sent again
    import json

    first = j[0]
    with open(first["path"], "a") as f:
        f.write(json.dumps({"key": first["key"], "model": "m/one", "usd": 0.001}) + "\n")
    assert len(run_gate.jobs(tmp_path, CONFIG, "T1", "mmlu_pro", "probe", rows)) == 8
    assert run_gate.spent(tmp_path) == pytest.approx(0.001)
    fb = run_gate.jobs(tmp_path, CONFIG, "T1", "mmlu_pro", "probe", rows, fallback=True)
    assert len(fb) == 9 and "T1_fallback" in fb[0]["path"]


def test_calls_refused_before_the_locks(tmp_path):
    with pytest.raises(PermissionError):
        run_gate.step_calls(tmp_path, CONFIG, "router_train")  # no L0
    regime.write_lock(tmp_path, regime.L0_FILE, regime.l0_record({}))
    with pytest.raises(PermissionError):
        run_gate.step_calls(tmp_path, CONFIG, "gate")  # no L1
    with pytest.raises(PermissionError):
        run_gate.step_calls(tmp_path, CONFIG, "router_train")  # L0 written but not committed
