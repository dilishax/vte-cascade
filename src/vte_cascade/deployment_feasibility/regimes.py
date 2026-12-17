"""The two regimes of advisor change 2: API dollars and cross-tokenizer models.

Regime 1 (API dollars, "zero-GPU experiment"). The teacher's generation is billed at the
price of its output tokens, the teacher's verification pass at the price of its input
tokens. Every number is replayed from the saved API cache: no call is repeated. Three cost
notions are kept apart and never mixed:

``logged_list``    the cost the runner computed from the pinned endpoint's list price
                   (the tariff of 2026-11-12 recorded in ``config_C.json``);
``logged_billed``  what the provider actually charged (``usage.cost``);
``repriced``       the same token counts priced with the dated public snapshot
                   (``prices_snapshot_2026-11-16.json``), which lists the cheapest
                   provider of each model and is therefore a different tariff.

Regime 2 (cross-tokenizer / cross-family). Speculative decoding needs the draft and the
target to share a vocabulary; a small Qwen draft and a Llama teacher cannot be used that
way. The cascade has no such restriction. The hybrid evidence (local small model, API
teacher) is reused from the saved runs; an independent all-local run is not possible
offline and is described as a dry-run plan.
"""

from __future__ import annotations

import json
import os

import numpy as np

from ..providers.api_client import CALLS, cached_records, model_dirname

API_CALLS = ("G", "V", "S")
CALL_ROLE = {"G": "teacher_generation", "V": "teacher_verification", "S": "teacher_short_answer"}


def snapshot_prices(path: str) -> dict[str, tuple[float, float]]:
    """``{model_id: (input USD per token, output USD per token)}`` of a dated price snapshot.

    The snapshot lists the cheapest provider of each model, not the pinned endpoint of the
    registered run; it is used as a *dated repricing*, never as the run's own tariff.
    """
    if not os.path.exists(path):
        return {}
    snap = json.load(open(path))
    out = {}
    for m in snap.get("models", {}).get("data", []):
        pr = m.get("pricing") or {}
        try:
            out[m["id"]] = (float(pr["prompt"]), float(pr["completion"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def replay_api_cost(run_dir: str, model: str, dataset: str, split: str) -> dict:
    """Replay the saved API calls of one setting: tokens, billed dollars and latency.

    Returns one row per call type with the summed prompt / completion tokens, the summed
    ``usd_list`` (tariff of the pinned endpoint), the summed ``usd_reported`` (what the
    provider charged) and the summed latency. Repeated or smoke calls are not part of the
    cache of the core stages (only ``G``, ``V``, ``S`` are read), so they cannot leak in.
    """
    folder = f"{run_dir}/api/{model_dirname(model)}"
    out = {}
    for call in API_CALLS:
        path = f"{folder}/{dataset}_{split}_{call}.jsonl"
        records = cached_records(path)
        if not records:
            raise RuntimeError(f"missing API cache {path}: the replay never regenerates a cache miss")
        prompt = completion = 0
        usd_list = usd_reported = 0.0
        latency = 0.0
        for r in records.values():
            usage = r.get("usage") or {}
            prompt += int(usage.get("prompt_tokens") or 0)
            completion += int(usage.get("completion_tokens") or 0)
            usd_list += float(r.get("usd_list") or 0.0)
            usd_reported += float(r.get("usd_reported") or 0.0)
            latency += float(r.get("latency_s") or 0.0)
        out[call] = {
            "role": CALL_ROLE[call],
            "n_calls": len(records),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "usd_list": usd_list,
            "usd_billed": usd_reported,
            "latency_s": latency,
        }
    return out


def repriced_cost(replay: dict, model: str, prices: dict[str, tuple[float, float]]) -> dict:
    """Price the replayed token counts with the dated snapshot tariff."""
    p_in, p_out = prices.get(model, (float("nan"), float("nan")))
    out = {}
    for call, row in replay.items():
        out[call] = row["prompt_tokens"] * p_in + row["completion_tokens"] * p_out
    return out


def small_model_as_api(setting: dict, p_in: float, p_out: float) -> dict:
    """Cost of the small model when it is a paid API model instead of a local one.

    The token counts are the measured ones of the local small model (``len_s_prompt`` input
    tokens, ``len_s`` output tokens); only the tariff changes.
    """
    tok = setting["tokens"]
    per_q = tok["len_s_prompt"] * p_in + tok["len_s"] * p_out
    return {
        "per_question_usd_mean": float(per_q.mean()),
        "per_question_usd": per_q,
        "p_in": p_in,
        "p_out": p_out,
        "note": "measured token counts of the local small model; only the tariff changes",
    }


def check_uad() -> dict:
    """Whether the pinned transformers supports assisted decoding across tokenizers.

    The check reads the *installed* source (no import, so it also runs without torch).
    Two things are reported:

    * ``classic_sd_possible``: the classic speculative decoding passes the draft's token
      ids to the target, so it needs one shared vocabulary. This is false for a
      cross-family pair.
    * ``cross_tokenizer_assisted_generation``: the installed version has the
      cross-tokenizer candidate generator (``AssistedCandidateGeneratorDifferentTokenizers``
      with its ``AssistantToTargetTranslator``), which translates the assistant's tokens
      into the target's space.

    Whether the translated assisted decoding is *faster* than the teacher's own greedy
    decoding is an empirical question: it is answered by the aligned comparison of the run
    plan, not by this inspection. Until that run exists the comparison is N/A.
    """
    import importlib.util
    import re

    out = {
        "transformers": None,
        "classic_sd_possible": False,
        "cross_tokenizer_assisted_generation": False,
        "assistant_tokenizer_argument": False,
        "measured": False,
        "detail": "",
        "sources": [],
    }
    try:
        spec = importlib.util.find_spec("transformers")
    except Exception as exc:  # pragma: no cover
        out["detail"] = f"transformers not found: {exc}"
        return out
    if spec is None or not spec.submodule_search_locations:
        out["detail"] = "transformers is not installed in this environment"
        return out
    root = list(spec.submodule_search_locations)[0]
    init = os.path.join(root, "__init__.py")
    if os.path.exists(init):
        text = open(init, encoding="utf-8", errors="ignore").read()
        m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
        if m:
            out["transformers"] = m.group(1)
    candidate = os.path.join(root, "generation", "candidate_generator.py")
    utils = os.path.join(root, "generation", "utils.py")
    for path in (candidate, utils):
        if not os.path.exists(path):
            continue
        out["sources"].append(path)
        source = open(path, encoding="utf-8", errors="ignore").read()
        if "AssistedCandidateGeneratorDifferentTokenizers" in source:
            out["cross_tokenizer_assisted_generation"] = True
        if "AssistantToTargetTranslator" in source:
            out["cross_tokenizer_assisted_generation"] = True
        if "assistant_tokenizer" in source:
            out["assistant_tokenizer_argument"] = True
    if out["cross_tokenizer_assisted_generation"]:
        out["detail"] = (
            "the installed transformers has the cross-tokenizer candidate generator and its token translator: "
            "assisted generation across tokenizers is implemented. Whether it beats the teacher's own greedy "
            "decoding is unmeasured here (N/A) until the aligned comparison of the run plan exists."
        )
    else:
        out["detail"] = (
            "the installed transformers has no cross-tokenizer assisted generation: assisted decoding needs one "
            "shared vocabulary"
        )
    return out


def speculative_decoding_eligible(regime: str, same_tokenizer: bool, customer_has_api: bool) -> dict:
    """Whether speculative decoding is an eligible rival in a regime.

    The API customer has no access to speculative decoding because the draft model runs
    inside the provider's infrastructure; this is a statement about the customer's access,
    not a claim that the provider does not use it internally.
    """
    if regime == "api":
        return {
            "eligible": False,
            "reason": "the API customer cannot run a draft model next to the teacher",
            "note": "does not imply that the provider does not use speculative decoding internally",
        }
    if not same_tokenizer:
        return {
            "eligible": False,
            "reason": "draft and teacher use different tokenizers; speculative decoding needs a shared vocabulary",
            "note": "different tokenizers do not rule out every form of speculative decoding",
        }
    return {
        "eligible": True,
        "reason": "same family and tokenizer, one GPU: the draft model can run next to the teacher",
        "note": "",
    }


def cross_tokenizer_hybrid(study2_run: str, small_model: str, teacher: str, dataset: str) -> dict:
    """Evidence of the cross-tokenizer regime from the saved runs.

    The small model is the local Qwen2.5-7B of Study 2 and the teacher is an API Llama
    3.3 70B: the two have different tokenizers, so speculative decoding cannot couple them,
    while the verification pass can.
    """
    from ..core.ltt import EPSILONS, PRIMARY_EPSILON, accept, ltt_threshold

    from .settings import study2_settings

    cal = study2_settings(study2_run, teacher, dataset, "cal", "C5")
    dev = study2_settings(study2_run, teacher, dataset, "dev", "C5")
    thresholds = {str(e): ltt_threshold(cal["score"], cal["D"], e) for e in EPSILONS}
    accepted = accept(cal["score"], thresholds[str(PRIMARY_EPSILON)])
    return {
        "small_model": small_model,
        "small_model_kind": "local",
        "teacher": teacher,
        "teacher_kind": "api",
        "dataset": dataset,
        "tokenizers_differ": True,
        "sd_eligible": speculative_decoding_eligible("cross_tokenizer", False, False),
        "thresholds": thresholds,
        "accept_rate_cal": float(accepted.mean()),
        "n_cal": cal["n"],
        "agreement_cal": float(1 - cal["D"].mean()),
        "note": "hybrid evidence only: the small model is local, so this overlaps the API regime",
    }
