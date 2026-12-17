"""Study 4 teacher calls and task rules on synthetic records (no network)."""

import math

import numpy as np

from vte_cascade.study4 import api, tasks

CONFIG = {
    "RENT_USD_PER_HOUR": 0.09,
    "G_reasoning": {"effort": "medium"},
    "teachers": {
        "T1": {
            "id": "m/one",
            "min_effort": "none",
            "pinned": {"tag": "a/fp8", "provider_name": "A", "in": 0.1, "out": 1.0},
            "fallback": {"tag": "b", "provider_name": "B", "in": 0.2, "out": 1.0},
        },
        "T3": {
            "id": "m/three",
            "min_effort": "low",
            "pinned": {"tag": "c", "provider_name": "C", "in": 0.1, "out": 0.75},
            "fallback": None,
        },
    },
}
MMLU_ROW = {"question": "Q?", "options": ["w", "x", "y", "z"], "text": "draft"}


def record(text, provider="A", finish="stop", logprobs=None, usage=(100, 10)):
    choice = {"message": {"content": text}, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {
        "provider": provider,
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
        "response": {"choices": [choice]},
    }


def judge(yes, no):
    return [
        {
            "token": "Yes",
            "logprob": yes,
            "top_logprobs": [{"token": "Yes", "logprob": yes}, {"token": "No", "logprob": no}]
            + [{"token": f"t{i}", "logprob": -20.0} for i in range(18)],
        }
    ]


def test_mmlu_pro_parse_takes_last_letter_inside_the_options():
    assert tasks.parse("mmlu_pro", "the answer is (B) ... so The answer is (C).", 4) == "C"
    assert tasks.parse("mmlu_pro", "Answer is: D", 4) == "D"
    assert tasks.parse("mmlu_pro", "The answer is (H)", 4) is None  # only 4 options
    assert tasks.parse("mmlu_pro", "I think B", 4) is None
    assert tasks.parse("math", "so \\boxed{\\frac12}") == "\\frac12"
    assert not tasks.equal("mmlu_pro", None, None)


def test_request_bodies():
    g = api.request_body(CONFIG, "T1", "G", "mmlu_pro", MMLU_ROW)
    assert g["max_tokens"] == 16384 and g["reasoning"] == {"effort": "medium"} and "logprobs" not in g
    assert "D. z" in g["messages"][0]["content"] and "The answer is (X)" in g["messages"][0]["content"]
    v = api.request_body(CONFIG, "T1", "V", "mmlu_pro", MMLU_ROW)
    assert v["max_tokens"] == 1 and v["top_logprobs"] == 20 and v["reasoning"] == {"effort": "none"}
    assert [m["role"] for m in v["messages"]] == ["user", "assistant", "user"] and v["messages"][1][
        "content"
    ] == "draft"
    v3 = api.request_body(CONFIG, "T3", "V", "math", {"question": "1+1?", "text": "2"})
    assert v3["max_tokens"] == api.REASONING_MAX_TOKENS and v3["reasoning"] == {"effort": "low"}
    s = api.request_body(CONFIG, "T1", "S", "math", {"question": "1+1?"})
    assert s["max_tokens"] == 32 and s["logprobs"] and "with no explanation" in s["messages"][0]["content"]


def test_client_config_pins_the_endpoint():
    c = api.client_config(CONFIG)
    assert c["prices"]["m/one"] == {"provider_tag": "a/fp8", "in": 0.1, "out": 1.0}
    assert api.client_config(CONFIG, {"T1": True})["prices"]["m/one"]["provider_tag"] == "b"


def test_mean_logprob():
    assert tasks.mean_logprob(record("x", logprobs=[{"logprob": -1.0}, {"logprob": -3.0}])) == -2.0
    assert tasks.mean_logprob(record("x")) == -math.inf


def test_probe_check():
    rows = [MMLU_ROW] * 10
    g = [record("The answer is (A)")] * 8 + [record("no answer")] * 2
    v = [record("Yes", logprobs=judge(-0.1, -2.5))] * 10
    s = [record("The answer is (A)", logprobs=[{"logprob": -0.2}])] * 10
    out = api.probe_check(CONFIG, "T1", "mmlu_pro", rows, g, v, s)
    assert out["passed"] and out["G_parsed"] == 8 and out["tokens"]["S_out"] == 10
    assert not api.probe_check(CONFIG, "T1", "mmlu_pro", rows, g[:7] + [record("x")] * 3, v, s)["passed"]
    assert not api.probe_check(
        CONFIG, "T1", "mmlu_pro", rows, g, v[:9] + [record("Yes", provider="B", logprobs=judge(-1, -1))], s
    )["passed"]
    # S without token logprobs fails the probe (P9 needs them)
    assert not api.probe_check(CONFIG, "T1", "mmlu_pro", rows, g, v, s[:9] + [record("The answer is (A)")])["passed"]


def test_build_cell_labels_and_costs():
    rows = [dict(MMLU_ROW, answer=a) for a in ("A", "B", "C")]
    recs = {
        "G": [record("The answer is (A)"), record("The answer is (A)"), record("The answer is (C)", finish="length")],
        "V": [record("Yes", logprobs=judge(-0.1, -3.0))] * 3,
        "S": [
            record("The answer is (A)", logprobs=[{"logprob": -0.5}]),
            record("The answer is (B)", logprobs=[{"logprob": -0.1}]),
            record("The answer is (C)"),
        ],
    }
    small = {m: np.zeros(3) for m in ("P3", "P4", "P6")}
    c = api.build_cell(
        "mmlu_pro", rows, recs, {"in": 0.1, "out": 1.0}, {k: 1e-6 for k in ("s", "s16", "self", "router")}, small
    )
    assert c["D"].tolist() == [0, 1, 1]  # truncated teacher answer counts as D = 1
    assert c["D9"].tolist() == [0, 1, 1]
    assert c["scores"]["P7"].tolist() == [1, 1, 1]
    assert c["scores"]["P9"][0] == -0.5 and c["scores"]["P9"][2] == -math.inf
    assert c["costs"]["G"][0] == 100 * 0.1e-6 + 10 * 1e-6
    assert c["trunc_share"] == 1 / 3 and c["logprob_share"] == 1.0
    assert c["scores"]["ACC-ALL"].tolist() == [0, 0, 0]  # constant score: accept all or nothing
    assert np.isnan(c["latency_s"]["G"]).all()  # records without latency_s
    for r in recs["V"][:1] + recs["G"] + recs["S"]:
        r["latency_s"] = 2.5
    c = api.build_cell(
        "mmlu_pro", rows, recs, {"in": 0.1, "out": 1.0}, {k: 1e-6 for k in ("s", "s16", "self", "router")}, small
    )
    assert c["latency_s"]["G"].tolist() == [2.5] * 3 and c["latency_s"]["Sapi"].tolist() == [2.5] * 3
