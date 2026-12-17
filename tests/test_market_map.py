"""The market map with a saved sample of the public model list (no network): filtering, logprob support, the ratio
formula against the Study 2 prediction file, caching, transfer check and outputs."""

import json
import os

import pytest

from vte_cascade.market_map import analysis as market_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = f"{ROOT}/tests/data/openrouter_models_sample.json"


def fake_fetch(url):
    if url.endswith("/endpoints"):
        return {
            "data": {"endpoints": [{"supported_parameters": ["logprobs"]}, {"supported_parameters": ["top_logprobs"]}]}
        }
    return json.load(open(SAMPLE))


def test_snapshot_and_filter(tmp_path):
    path = market_map.take_snapshot(str(tmp_path), fetch=fake_fetch)
    snap = json.load(open(path))
    assert list(snap["endpoints"]) == ["e/router", "f/no-params"]
    kept, dropped = market_map.kept_models(snap)
    ids = {m["id"]: m for m in kept}
    assert set(ids) == {"qwen/qwen3-235b-a22b-2507", "a/cheap-reader", "b/flat", "f/no-params"}
    assert dropped == {"not text-to-text": 1, "price missing or <= 0": 2}
    assert ids["a/cheap-reader"]["cache_read"] == 1e-8 and ids["b/flat"]["logprobs"] is False
    assert ids["f/no-params"]["logprobs"] and ids["f/no-params"]["logprobs_source"] == "endpoint list"


@pytest.mark.data
def test_ratio_formula_reproduces_study2_prediction_and_map(tmp_path):
    out_c = f"{os.environ.get('VTE_RUNS_DIR', f'{ROOT}/runs')}/study2"
    if not os.path.exists(f"{out_c}/config_C.json"):
        pytest.skip("set VTE_RUNS_DIR to the saved run outputs")
    preds = [f"{out_c}/predictions_C.json", f"{out_c}/predictions_C_L5.json"]
    profiles = market_map.task_profiles(preds, None)
    config = json.load(open(f"{out_c}/config_C.json"))
    for key, s in json.load(open(preds[0]))["settings"].items():
        role, ds = key.split("|")
        p = config["prices"][s["model"]]
        ratio = market_map.predicted_ratio(profiles[ds][role], p["in"] / 1e6, p["out"] / 1e6)
        assert abs(ratio - s["methods"]["P2"]["pred_ratio"]) < 1e-6, key
    snap = market_map.take_snapshot(str(tmp_path), fetch=fake_fetch)
    res = market_map.build_map(
        snap, profiles, f"{ROOT}/results/study2/results_C.json", f"{out_c}/config_C.json", str(tmp_path / "out_map")
    )
    assert set(res["tasks"]) == {"gsm8k", "math", "triviaqa"} and len(res["transfer_check"]) == 15
    l1 = [x for x in res["transfer_check"] if x["setting"] == "L1|gsm8k"][0]
    assert l1["abs_err"] < 0.2
    cache = res["tasks"]["gsm8k"]["caching"]
    assert cache["n_models_with_cache_price"] == 1 and cache["share_pays_with"] >= cache["share_pays_without"]
    assert "not pre-registered" in open(tmp_path / "out_map" / "results_map.md").read()
    assert os.path.exists(tmp_path / "out_map" / "figures" / "map_ratio_vs_r.csv")
