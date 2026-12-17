"""configs/<study>/settings.json documents the registered settings; the code holds them as constants. They must agree.
Every settings file follows the shared schema of ``vte_cascade.config``; the API configs equal the copies frozen in
the run folders except for their documentation text."""

import ast
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from vte_cascade import config, labels
from vte_cascade.api_cost import analysis as api_cost
from vte_cascade.automix import self_verify as automix
from vte_cascade.code_transfer import analysis as code_analysis
from vte_cascade.core import ltt, stats
from vte_cascade.providers import api_client
from vte_cascade.tasks.code import data as code_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDIES = ("study1", "study2", "study3")
DOC_KEYS = {"_note", "_README"}


def constants(module: str) -> SimpleNamespace:
    """Module-level literal constants read from the source file; the GPU modules (torch) are not imported."""
    out = {}
    for node in ast.parse(open(f"{ROOT}/src/vte_cascade/{module}.py").read()).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                out[target.id] = value
            elif isinstance(target, ast.Tuple):
                out.update({name.id: v for name, v in zip(target.elts, value) if isinstance(name, ast.Name)})
    return SimpleNamespace(**out)


generation = constants("providers/local/generation")
round1, round2 = constants("local_gpu/round1"), constants("local_gpu/round2")
api_cost_local, code_local = constants("api_cost/local_stage"), constants("code_transfer/local_stage")


def settings(study: str) -> dict:
    return config.load_settings(f"{ROOT}/configs/{study}/settings.json")


@pytest.mark.parametrize("study", STUDIES)
def test_shared_statistics(study):
    s = settings(study)["statistics"]
    assert (s["delta"], s["epsilons"], s["primary_epsilon"]) == (ltt.DELTA, ltt.EPSILONS, ltt.PRIMARY_EPSILON)
    assert (s["resplit"]["n_splits"], s["resplit"]["seed0"]) == (ltt.N_SPLITS, ltt.RESPLIT_SEED0)
    assert s["bootstrap"]["resamples"] == stats.N_BOOTSTRAP
    grids = s["ltt_grid"].values() if study == "study1" else [s["ltt_grid"]]
    assert {g["points"] for g in grids} <= {len(ltt.QUANTILE_LEVELS), len(ltt.FIXED_GRID)}
    assert np.array_equal(ltt.QUANTILE_LEVELS, np.round(np.linspace(1, 0, 201), 3))


def test_study1_settings_match_code():
    c = settings("study1")
    assert c["statistics"]["resplit"]["n_cal"] == ltt.N_CAL_RESPLIT
    assert c["statistics"]["ltt_grid"]["round1"]["points"] == len(ltt.FIXED_GRID)
    assert c["statistics"]["ltt_grid"]["round2"]["points"] == len(ltt.QUANTILE_LEVELS)
    m = c["models"]
    for name, module in (("round1", round1), ("round2", round2)):
        assert (m[name]["small"], m[name]["large"], m[name]["max_new_tokens"]) == (
            module.SMALL_MODEL,
            module.LARGE_MODEL,
            module.MAX_NEW_TOKENS,
        )
    assert (c["sc5"]["samples"], c["sc5"]["temperature"], c["sc5"]["top_p"]) == (
        generation.SC_SAMPLES,
        generation.SC_TEMPERATURE,
        generation.SC_TOP_P,
    )
    assert c["sd_block_sizes"] == round2.SD_BLOCK_SIZES and c["speccascade_v3_alphas"] == round2.ALPHAS_V3
    assert c["speccascade_diff_alphas"] == round2.ALPHAS_DIFF


def test_study2_settings_match_code():
    c = settings("study2")
    assert c["statistics"]["resplit"]["n_cal"] == ltt.N_CAL_RESPLIT
    assert (
        c["rent_sensitivity_usd_per_hour"] == api_cost.SENSITIVITY_RENTS
        and c["price_sweep_r"] == api_cost.PRICE_SWEEP_R
    )
    robust = c["gsm8k_robustness_resplit_post_hoc"]
    assert (robust["n_splits"], robust["seed0"], robust["n_cal"]) == (
        api_cost.ROBUST_N_SPLITS,
        api_cost.ROBUST_SEED0,
        api_cost.ROBUST_N_CAL,
    )
    m = c["models"]
    assert (
        m["small"]["model"] == api_cost_local.SMALL_MODEL
        and m["small"]["max_new_tokens"] == api_cost_local.MAX_NEW_TOKENS
    )
    assert m["large_api"]["max_tokens_generate"] == api_client.MAX_TOKENS_GENERATE
    assert m["large_api"]["top_logprobs"] == api_client.TOP_LOGPROBS == 20


def test_study3_settings_match_code():
    c = settings("study3")
    assert c["statistics"]["resplit"]["n_cal"] == code_analysis.N_CAL_CODE
    assert c["rent_sensitivity_usd_per_hour"] == code_analysis.SENSITIVITY_RENTS
    assert c["price_sweep_r"] == code_analysis.PRICE_SWEEP_R
    assert (c["models"]["small"]["model"], c["models"]["small"]["max_new_tokens"]) == (
        code_local.SMALL_MODEL,
        code_local.MAX_NEW_TOKENS,
    )
    assert c["models"]["large_api"]["max_tokens_generate"] == code_data.CODE_MAX_TOKENS_GENERATE
    split = c["splits"]["code"]
    assert {k: tuple(split[k]) for k in ("dev", "cal", "test")} == code_data.SPLITS
    a = c["automix"]
    assert (a["k"], a["k_sensitivity_code"], a["temperature"], a["top_p"], a["max_new_tokens"]) == (
        automix.K_PRIMARY,
        automix.K_CODE_SENSITIVITY,
        automix.TEMPERATURE,
        automix.TOP_P,
        automix.MAX_NEW_TOKENS,
    )


def test_schema_rejects_missing_keys(tmp_path):
    bad = tmp_path / "settings.json"
    bad.write_text(json.dumps({"study": "x", "name": "x", "note": "", "statistics": {}, "models": {}, "splits": {}}))
    with pytest.raises(ValueError, match="statistics keys missing"):
        config.load_settings(str(bad))


def test_study2_api_config_is_complete():
    c = config.load_api_config(f"{ROOT}/configs/study2/api.json")
    api_client.check_config(
        c, [c["models"][k]["id"] for k in ("L1", "L2", "L3", "L4")] + c["L4_fallbacks"] + c["L5_candidates"]
    )
    assert c["prices_verified_on"] == "2026-11-12" and c["RENT_USD_PER_HOUR"] == 0.09
    assert "sk-or-" not in json.dumps(c), "no API key in the config"


def test_study3_api_config_is_complete():
    c = config.load_api_config(f"{ROOT}/configs/study3/api.json")
    api_client.check_config(c, [m["id"] for m in c["models"].values()])
    assert "sk-or-" not in json.dumps(c), "no API key in the config"


@pytest.mark.data
@pytest.mark.parametrize("study, frozen", [("study2", "config_C.json"), ("study3", "config_code.json")])
def test_api_config_equals_frozen_run_copy(study, frozen):
    runs = os.environ.get("VTE_RUNS_DIR", f"{ROOT}/runs")
    if not os.path.exists(f"{runs}/{study}/{frozen}"):
        pytest.skip("set VTE_RUNS_DIR to the saved run outputs")
    new = json.load(open(f"{ROOT}/configs/{study}/api.json"))
    old = json.load(open(f"{runs}/{study}/{frozen}"))
    renamed = labels.FROZEN_CONFIG_KEYS
    assert {renamed.get(k, k): v for k, v in new.items() if k not in DOC_KEYS} == {
        k: v for k, v in old.items() if k not in DOC_KEYS
    }
