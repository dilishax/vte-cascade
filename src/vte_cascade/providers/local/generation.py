"""Batched generation for DEV/CAL answers and seeded self-consistency (SC-5) sampling."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import transformers

from .models import DecodeConfig, cut_at_stop, greedy_generate_kwargs

SC_TEMPERATURE, SC_TOP_P = 0.7, 0.95  # Study 2 SPEC 4.5 / 5.5
SC_SAMPLES = 5


class LogprobRecorder(transformers.LogitsProcessor):
    """Records the log-prob of the token greedy decoding picks (the max of the log-softmax) per step."""

    def __init__(self):
        self.rows: list[torch.Tensor] = []

    def __call__(self, input_ids, scores):
        self.rows.append(torch.log_softmax(scores.float(), -1).max(-1).values)
        return scores


class SeededSampler(transformers.LogitsProcessor):
    """Temperature + top-p sampling (default 0.7 / 0.95, SC-5) with one fixed numpy seed per row.

    Each sample then depends only on its (question, k) seed, not on the batch it is in. Returns
    scores where only the sampled token is finite, so HF greedy decoding picks it.
    """

    def __init__(self, seeds: list[int], temperature: float = SC_TEMPERATURE, top_p: float = SC_TOP_P):
        self.rngs = [np.random.default_rng(s) for s in seeds]
        self.temperature, self.top_p = temperature, top_p

    def __call__(self, input_ids, scores):
        probs = torch.softmax(scores.float() / self.temperature, -1)
        sorted_probs, order = probs.sort(-1, descending=True)
        cumulative = sorted_probs.cumsum(-1)
        sorted_probs = torch.where(cumulative - sorted_probs < self.top_p, sorted_probs, torch.zeros_like(sorted_probs))
        cumulative = sorted_probs.cumsum(-1)
        u = torch.tensor([r.random() for r in self.rngs], device=scores.device, dtype=cumulative.dtype)[:, None]
        u = u * cumulative[:, -1:]
        pick = torch.searchsorted(cumulative, u).clamp(max=cumulative.shape[1] - 1)
        token = order.gather(1, pick)
        out = torch.full_like(scores, -math.inf)
        out.scatter_(1, token, 0.0)
        return out


def sample_seed(question_key: str, k: int) -> int:
    """Fixed seed of sample k of a question: first 8 hex digits of sha256("<key>|<k>")."""
    return int(hashlib.sha256(f"{question_key}|{k}".encode()).hexdigest()[:8], 16)


@torch.no_grad()
def generate_batched(
    tokenizer,
    model,
    prompts: list[list[int]],
    batch_size: int,
    cfg: DecodeConfig,
    log=print,
    max_new_tokens: int | None = None,
    seeds: list[int] | None = None,
):
    """Left-padded batched generation, longest prompts first; out-of-memory halves the batch.

    Parameters
    ----------
    prompts : list of prompt id lists
    seeds : list of int, optional
        None: greedy. One seed per prompt: SC sampling with :class:`SeededSampler`.

    Returns
    -------
    (results, final batch size)
        results[i] = (answer ids cut at the first stop id, decode-time log-probs, truncated).
    """
    order = list(np.argsort([-len(p) for p in prompts], kind="stable"))
    results = [None] * len(prompts)
    i = 0
    while i < len(order):
        batch = order[i : i + batch_size]
        try:
            encoded = tokenizer.pad({"input_ids": [prompts[j] for j in batch]}, return_tensors="pt").to(model.device)
            recorder = LogprobRecorder()
            processors = [recorder] + ([SeededSampler([seeds[j] for j in batch])] if seeds is not None else [])
            out = model.generate(
                **encoded,
                **greedy_generate_kwargs(tokenizer, max_new_tokens or cfg.max_new_tokens),
                logits_processor=transformers.LogitsProcessorList(processors),
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            assert batch_size > 1, "OOM at batch 1"
            batch_size //= 2
            log(f"OOM: batch lowered to {batch_size} ({model.name_or_path})")
            continue
        sequences = out[:, encoded.input_ids.shape[1] :].tolist()
        logprobs = torch.stack(recorder.rows, 1).cpu().numpy()
        for b, j in enumerate(batch):
            ids, truncated = cut_at_stop(sequences[b], cfg.stop_ids)
            results[j] = (ids, logprobs[b, : len(ids)].tolist(), truncated)
        i += len(batch)
        log(f"  gen {model.name_or_path} {i}/{len(prompts)} (batch {batch_size})")
    torch.cuda.empty_cache()
    return results, batch_size
