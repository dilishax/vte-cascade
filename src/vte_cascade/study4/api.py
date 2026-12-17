"""Study 4 teacher calls: request bodies, the eligibility probe, and API records -> cell (L0: ``regime.l0_cell``).

``configs/study4/teachers.json`` has the Study 2 config layout (``prices`` keyed by model with
``provider_tag``, ``in``, ``out``), so ``providers.api_client.Client`` sends every request pinned
(``order: [tag]``, ``allow_fallbacks: false``, ``require_parameters: true``) and stops before a call
that could cross the spend cap. The key is read from ``OPENROUTER_API_KEY`` only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..providers.api_client import response_text, top_logprobs
from ..tasks.answers import JUDGE_TEXT, yes_no_log_odds
from . import tasks

CONFIG = Path("configs/study4/teachers.json")
G_MAX_TOKENS = 16384
V_MAX_TOKENS, S_MAX_TOKENS = 1, 32  # Study 2
REASONING_MAX_TOKENS = 1024  # V and S of a teacher whose reasoning cannot be switched off
TOP_LOGPROBS = 20


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def request_body(config: dict, teacher: str, call: str, task: str, row: dict) -> dict:
    """Chat body of one call (temperature 0). G: thinking on. V: judge turn, top-20 logprobs. S: short
    answer with logprobs (P7, P9). V and S switch reasoning off, or use the lowest effort the
    endpoint allows and room for the reasoning tokens."""
    t = config["teachers"][teacher]
    if call == "G":
        messages, max_tokens = [{"role": "user", "content": tasks.prompt(task, row)}], G_MAX_TOKENS
        reasoning = config["G_reasoning"]
    else:
        if call == "V":
            messages = [
                {"role": "user", "content": tasks.prompt(task, row)},
                {"role": "assistant", "content": row["text"]},
                {"role": "user", "content": JUDGE_TEXT},
            ]
        else:
            messages = [{"role": "user", "content": tasks.short_prompt(task, row)}]
        reasoning = {"effort": t["min_effort"]}
        max_tokens = (
            (V_MAX_TOKENS if call == "V" else S_MAX_TOKENS) if t["min_effort"] == "none" else REASONING_MAX_TOKENS
        )
    body = {"model": t["id"], "messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning": reasoning}
    if call in ("V", "S"):
        body["logprobs"] = True
        body["top_logprobs"] = TOP_LOGPROBS
    return body


def client_config(config: dict, fallback: dict[str, bool] | None = None) -> dict:
    """Study 2-layout ``prices`` for ``api_client.Client`` (pinned endpoint, or the listed fallback)."""
    prices = {}
    for name, t in config["teachers"].items():
        e = t["fallback"] if (fallback or {}).get(name) else t["pinned"]
        prices[t["id"]] = {"provider_tag": e["tag"], "in": e["in"], "out": e["out"]}
    return {"prices": prices, "RENT_USD_PER_HOUR": config["RENT_USD_PER_HOUR"]}


def finish_reason(record: dict) -> str | None:
    return ((record.get("response") or {}).get("choices") or [{}])[0].get("finish_reason")


def probe_check(
    config: dict,
    teacher: str,
    task: str,
    rows: list[dict],
    g: list[dict],
    v: list[dict],
    s: list[dict],
    fallback: bool = False,
) -> dict:
    """SPEC 5.1 eligibility on the 10 PROBE questions. Reads token counts only; D is not computed."""
    t = config["teachers"][teacher]
    expected = (t["fallback"] if fallback else t["pinned"])["provider_name"]
    n_opts = [len(r.get("options") or "ABCDEFGHIJ") for r in rows]
    parsed = sum(
        tasks.parse(task, response_text(x), k) is not None and finish_reason(x) != "length" for x, k in zip(g, n_opts)
    )
    top = [top_logprobs(x) for x in v]
    lines = {
        "no fallback": all(x.get("provider") == expected for x in g + v + s),
        "G parseable >= 8/10": parsed >= 8,
        "V top-20 at the Yes/No position 10/10": all(
            len(tp) >= TOP_LOGPROBS and yes_no_log_odds(tp)[1] != "neither" for tp in top
        ),
        "S token logprobs 10/10": all(tasks.mean_logprob(x) > -float("inf") for x in s),
        "V and S completion tokens recorded": all(
            isinstance((x.get("usage") or {}).get("completion_tokens"), int) for x in v + s
        ),
    }
    usage = lambda recs, k: float(np.mean([(x.get("usage") or {}).get(k, 0) for x in recs]))  # noqa: E731
    return {
        "lines": lines,
        "passed": all(lines.values()) and len(g) == len(v) == len(s) == len(rows),
        "G_parsed": parsed,
        "tokens": {
            "G_in": usage(g, "prompt_tokens"),
            "G_out": usage(g, "completion_tokens"),
            "V_in": usage(v, "prompt_tokens"),
            "V_out": usage(v, "completion_tokens"),
            "S_in": usage(s, "prompt_tokens"),
            "S_out": usage(s, "completion_tokens"),
        },
    }


LATENCY_CALLS = (("G", "G"), ("V", "V"), ("Sapi", "S"))  # cost key, record call


def build_cell(
    task: str, rows: list[dict], records: dict[str, list[dict]], price: dict, local_usd: dict, small_scores: dict
) -> dict:
    """A ``study4.gate`` cell from the small rows (``answer`` = parsed draft answer), the G/V/S records
    (same order) and the small-model scores P3, P4, P6.

    D = 1 unless the draft answer equals the teacher's thinking answer (a truncated or unparseable
    teacher answer gives D = 1); D9 = 1 unless the short answer equals the thinking answer.
    """
    n_opts = [len(r.get("options") or "ABCDEFGHIJ") for r in rows]
    big = [
        None if finish_reason(x) == "length" else tasks.parse(task, response_text(x), k)
        for x, k in zip(records["G"], n_opts)
    ]
    short = [tasks.parse(task, response_text(x), k) for x, k in zip(records["S"], n_opts)]
    small = [r["answer"] for r in rows]
    log_odds = [yes_no_log_odds(top_logprobs(x)) for x in records["V"]]
    p_in, p_out = price["in"] / 1e6, price["out"] / 1e6

    def usd(recs):
        u = [(x.get("usage") or {}) for x in recs]
        return np.array([x.get("prompt_tokens", 0) * p_in + x.get("completion_tokens", 0) * p_out for x in u])

    n = len(rows)
    return {
        "D": np.array([0.0 if tasks.equal(task, b, s) else 1.0 for b, s in zip(big, small)]),
        "D9": np.array([0.0 if tasks.equal(task, b, s) else 1.0 for b, s in zip(big, short)]),
        "scores": {
            "P2": np.array([x[0] for x in log_odds], float),
            "P7": np.array([float(tasks.equal(task, y, s)) for y, s in zip(short, small)]),
            "P9": np.array([tasks.mean_logprob(x) for x in records["S"]]),
        }
        | {m: np.asarray(small_scores[m], float) for m in ("P3", "P4", "P6")}
        | {"ACC-ALL": np.zeros(n)},
        "costs": {"G": usd(records["G"]), "V": usd(records["V"]), "Sapi": usd(records["S"])}
        | {k: np.full(n, float(local_usd[k])) for k in ("s", "s16", "self", "router")},
        # logged wall-clock seconds per API call (descriptive only, owner request 2026-12-14)
        "latency_s": {k: np.array([float(x.get("latency_s", np.nan)) for x in records[c]]) for k, c in LATENCY_CALLS},
        "logprob_share": float(np.mean([c != "neither" for _, c in log_odds])),
        "trunc_share": float(np.mean([finish_reason(x) == "length" for x in records["G"]])),
    }
