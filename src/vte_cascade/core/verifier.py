"""Verifier features of the large model, small-only features and the other local scores.

Verifier features V1-V6 (one large forward over prompt + small answer + judge suffix):
V1 mean and V2 min large log-prob of the answer tokens, V3 share of answer tokens equal to the large
argmax, V4 mean (large - small) log-prob, V5 P(Yes) / (P(Yes) + P(No)) at the judge position,
V6 mean large log-prob over the tokens of the last ``\\boxed{}`` (V2 if there is none).

Small-only features S1-S6 (teacher-forced small forward over the answer): S1 mean and S2 min
log-prob, S3 mean entropy, S4 max probability at the first answer position, S5 answer length,
S6 mean log-prob over the boxed tokens (S2 if there is none).
"""

from __future__ import annotations

import numpy as np
import torch

from ..tasks.answers import yes_no_log_odds
from ..tasks.math import last_boxed_span

SOFTMAX_CHUNK = 256  # rows per fp32 softmax chunk (bounds memory for long answers)
JUDGE_TOP_K = 20  # top tokens used by the V5 log-odds rule (= API top_logprobs)


def _byte_decoder() -> dict[str, int]:
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    return {c: b for b, c in bytes_to_unicode().items()}


_BYTE_DECODER = _byte_decoder()


def token_char_spans(tokenizer, ids: list[int]) -> tuple[list[int], list[int]]:
    """Exact character spans of each token by prefix decoding (slow, O(n^2)); reference version."""
    ends = [len(tokenizer.decode(ids[: k + 1])) for k in range(len(ids))]
    return [0] + ends[:-1], ends


def boxed_mask_reference(tokenizer, ids: list[int]) -> np.ndarray | None:
    """Tokens overlapping the last boxed content, via prefix decoding; None if no box."""
    text = tokenizer.decode(ids)
    span = last_boxed_span(text)
    if span is None:
        return None
    starts, ends = token_char_spans(tokenizer, ids)
    mask = np.array([s < span[1] and e > span[0] for s, e in zip(starts, ends)])
    return mask if mask.any() else None


def boxed_mask(tokenizer, ids: list[int]) -> np.ndarray | None:
    """Same mask as :func:`boxed_mask_reference` in O(n) via byte spans of byte-level BPE tokens.

    Falls back to the reference when the token bytes do not decode to the text.
    """
    text = tokenizer.decode(ids)
    span = last_boxed_span(text)
    if span is None:
        return None
    pieces = [
        bytes(_BYTE_DECODER[c] for c in t) if all(c in _BYTE_DECODER for c in t) else t.encode()
        for t in tokenizer.convert_ids_to_tokens(ids)
    ]
    try:
        consistent = b"".join(pieces).decode("utf-8") == text
    except UnicodeDecodeError:
        consistent = False
    if not consistent:
        return boxed_mask_reference(tokenizer, ids)
    byte_start, byte_end = len(text[: span[0]].encode()), len(text[: span[1]].encode())
    ends = np.cumsum([len(x) for x in pieces])
    starts = ends - [len(x) for x in pieces]
    mask = (starts < byte_end) & (ends > byte_start)
    return mask if mask.any() else None


def target_logprobs(rows: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """fp32 log p(target) per row = logit - logsumexp, computed in chunks."""
    if not len(targets):
        return rows.new_zeros(0, dtype=torch.float32)
    return torch.cat(
        [
            rows[s : s + SOFTMAX_CHUNK].float().gather(1, targets[s : s + SOFTMAX_CHUNK, None])[:, 0]
            - torch.logsumexp(rows[s : s + SOFTMAX_CHUNK].float(), -1)
            for s in range(0, len(targets), SOFTMAX_CHUNK)
        ]
    )


def verify(
    large,
    tokenizer,
    prompt_ids: list[int],
    answer_ids: list[int],
    answer_logprobs: list[float],
    truncated: bool,
    judge_ids: list[int],
    yes_id: int,
    no_id: int,
    judge_top_k: int | None = JUDGE_TOP_K,
) -> dict:
    """One large forward over prompt + answer + judge suffix (the cache is kept for rollback).

    Parameters
    ----------
    large : decoding.Runner
    answer_logprobs : list of float
        Small model's decode-time log-probs of the answer (for V4).
    truncated : bool
        The small answer hit the length limit.
    judge_top_k : int or None
        Top-k of the judge row for the V5 log-odds (Study 2). None = round 1 verifier: V5 from a softmax
        by token id, no log-odds (kept so the round 1 run can be reproduced).

    Returns
    -------
    dict
        ``V`` (6,), mismatch position ``m`` (first answer position whose token differs from the
        large argmax; ``len(answer)`` if the large model would not stop there; None if none),
        ``g_m`` (large argmax at m), ``am0`` (large argmax after the prompt), ``tl`` (large
        log-probs of the answer tokens), ``nobox``, and (Study 2) ``lo`` / ``lo_case``.
    """
    n = len(answer_ids)
    large.reset()
    logits = large.forward(prompt_ids + answer_ids + judge_ids, keep=n + 1 + len(judge_ids))
    # row i predicts answer_ids[i]; row n predicts judge_ids[0]
    argmax = logits[: n + 1].argmax(-1)  # fp16 -> fp32 is exact, so this equals the fp32 argmax
    token_logprobs = target_logprobs(logits[:n], torch.tensor(answer_ids, device=logits.device, dtype=torch.long))
    log_odds = log_odds_case = None
    if judge_top_k is None:
        judge_probs = torch.softmax(logits[-1].float(), -1)
        pack = (
            torch.cat([argmax.double(), token_logprobs.double(), judge_probs[[yes_id, no_id]].double()]).cpu().numpy()
        )
        argmax, token_logprobs, (p_yes, p_no) = (
            pack[: n + 1].astype(np.int64),
            pack[n + 1 : 2 * n + 1],
            pack[2 * n + 1 :],
        )
    else:
        judge_logprobs = torch.log_softmax(logits[-1].float(), -1)
        top_values, top_ids = torch.topk(judge_logprobs, judge_top_k)
        pack = (
            torch.cat(
                [
                    argmax.double(),
                    token_logprobs.double(),
                    judge_logprobs[[yes_id, no_id]].exp().double(),
                    top_values.double(),
                    top_ids.double(),
                ]
            )
            .cpu()
            .numpy()
        )  # one host sync
        argmax, token_logprobs = pack[: n + 1].astype(np.int64), pack[n + 1 : 2 * n + 1]
        p_yes, p_no = pack[2 * n + 1 : 2 * n + 3]
        tops = zip(pack[2 * n + 3 : 2 * n + 3 + judge_top_k], pack[2 * n + 3 + judge_top_k :])
        log_odds, log_odds_case = yes_no_log_odds([(tokenizer.decode([int(i)]), float(v)) for v, i in tops])
    mask = boxed_mask(tokenizer, answer_ids) if n else None
    if n:
        v1, v2 = token_logprobs.mean(), token_logprobs.min()
        v3 = float((argmax[:n] == np.array(answer_ids)).mean())
        v4 = float((token_logprobs - np.array(answer_logprobs)).mean())
        v6 = token_logprobs[mask].mean() if mask is not None else v2
    else:  # empty answer (immediate stop): flagged via length 0
        v1 = v2 = v3 = v4 = v6 = 0.0
    features = np.array([v1, v2, v3, v4, p_yes / (p_yes + p_no), v6], np.float64)
    mismatches = np.nonzero(argmax[:n] != np.array(answer_ids, dtype=np.int64))[0]
    if len(mismatches):
        m = int(mismatches[0])
    else:
        m = n if not truncated and argmax[n] != judge_ids[0] else None
    out = {
        "V": features,
        "m": m,
        "g_m": int(argmax[m]) if m is not None else None,
        "am0": int(argmax[0]),
        "tl": token_logprobs,
        "nobox": mask is None,
    }
    if judge_top_k is not None:
        out.update(lo=log_odds, lo_case=log_odds_case)
    return out


# ---------------------------------------------------------------- small-only features (untimed)
@torch.no_grad()
def small_features(small_model, tokenizer, prompt_ids: list[int], answer_ids: list[int]):
    """Teacher-forced small forward: features S1-S6, answer token log-probs, no-box flag.

    Returns
    -------
    (S (6,), token log-probs (n,), nobox)
    """
    if not answer_ids:
        return np.zeros(6), np.zeros(0), True
    p, n = len(prompt_ids), len(answer_ids)
    x = torch.tensor([prompt_ids + answer_ids], device=small_model.device)
    logits = small_model(x, logits_to_keep=n + 1).logits[0]  # rows for positions p-1 .. p+n-1
    targets = x[0, p : p + n]
    token_logprobs, entropy = [], []
    for s in range(0, n, SOFTMAX_CHUNK):
        lp = torch.log_softmax(logits[s : min(s + SOFTMAX_CHUNK, n)].float(), -1)
        token_logprobs.append(lp.gather(1, targets[s : s + SOFTMAX_CHUNK, None])[:, 0])
        entropy.append(-(lp.exp() * lp).sum(-1))
        if s == 0:
            first_max_prob = float(lp[0].exp().max())
    t = torch.cat(token_logprobs).cpu().numpy()
    entropy = torch.cat(entropy)
    mask = boxed_mask(tokenizer, answer_ids)
    features = [
        t.mean(),
        t.min(),
        float(entropy.mean()),
        first_max_prob,
        float(len(answer_ids)),
        t[mask].mean() if mask is not None else t.min(),
    ]
    return np.array(features, np.float64), t, mask is None


def top_log_odds(tokenizer, row: torch.Tensor, top_k: int = JUDGE_TOP_K) -> tuple[float, str]:
    """V5 log-odds rule (SPEC 2.4) on the top-k tokens of one logits row."""
    values, ids = torch.topk(torch.log_softmax(row.float(), -1), top_k)
    return yes_no_log_odds([(tokenizer.decode([int(a)]), float(b)) for a, b in zip(ids.tolist(), values.tolist())])


@torch.no_grad()
def self_verify(runner, tokenizer, prompt_ids, answer_ids, judge_ids) -> tuple[float, str]:
    """Small self-verify: the small model judges its own answer (one prefill). Returns (log-odds, case)."""
    runner.reset()
    return top_log_odds(tokenizer, runner.forward(list(prompt_ids) + list(answer_ids) + list(judge_ids))[-1])


@torch.no_grad()
def prompt_hidden_mean(model, prompt_ids: list[int]) -> np.ndarray:
    """Mean of the final-norm last-layer hidden states over the prompt tokens (router / P4 input)."""
    hidden = model.model(input_ids=torch.tensor([prompt_ids], device=model.device)).last_hidden_state
    return hidden[0].float().mean(0).cpu().numpy()


@torch.no_grad()
def teacher_forced_batch(model, tokenizer, items, judge_ids, batch_size: int, log=print):
    """Batched (right-padded) teacher-forced forward over prompt + answer + judge suffix.

    Per item: S1-S6 (same formulas as :func:`small_features`), token log-probs, no-box flag, and
    the self-verify log-odds of the last row. Out-of-memory halves the batch size.

    Parameters
    ----------
    items : list of (prompt ids, answer ids)

    Returns
    -------
    (results, final batch size)
        results[i] = (S, token log-probs, nobox, log-odds, case).
    """
    results = [None] * len(items)
    order = list(np.argsort([-(len(a) + len(b)) for a, b in items], kind="stable"))
    i = 0
    while i < len(order):
        batch = order[i : i + batch_size]
        try:
            seqs = [list(items[j][0]) + list(items[j][1]) + list(judge_ids) for j in batch]
            width = max(map(len, seqs))
            x = torch.full((len(batch), width), tokenizer.pad_token_id, device=model.device)
            attention = torch.zeros_like(x)
            for b, q in enumerate(seqs):
                x[b, : len(q)] = torch.tensor(q)
                attention[b, : len(q)] = 1
            hidden = model.model(input_ids=x, attention_mask=attention).last_hidden_state
            for b, j in enumerate(batch):
                prompt, answer = items[j]
                p, n = len(prompt), len(answer)
                log_odds = top_log_odds(tokenizer, model.lm_head(hidden[b, len(seqs[b]) - 1]))
                if not n:
                    results[j] = (np.zeros(6), np.zeros(0), True, log_odds[0], log_odds[1])
                    continue
                logits = model.lm_head(hidden[b, p - 1 : p + n - 1])
                targets = x[b, p : p + n]
                token_logprobs, entropy = [], []
                for s in range(0, n, SOFTMAX_CHUNK):
                    lp = torch.log_softmax(logits[s : s + SOFTMAX_CHUNK].float(), -1)
                    token_logprobs.append(lp.gather(1, targets[s : s + SOFTMAX_CHUNK, None])[:, 0])
                    entropy.append(-(lp.exp() * lp).sum(-1))
                    if s == 0:
                        first_max_prob = float(lp[0].exp().max())
                t = torch.cat(token_logprobs).cpu().numpy()
                mask = boxed_mask(tokenizer, answer)
                features = [
                    t.mean(),
                    t.min(),
                    float(torch.cat(entropy).mean()),
                    first_max_prob,
                    float(n),
                    t[mask].mean() if mask is not None else t.min(),
                ]
                results[j] = (np.array(features, np.float64), t, mask is None, log_odds[0], log_odds[1])
            del hidden
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            assert batch_size > 1, "OOM at batch 1"
            batch_size //= 2
            log(f"OOM: tf batch lowered to {batch_size}")
            continue
        i += len(batch)
    torch.cuda.empty_cache()
    return results, batch_size


@torch.no_grad()
def hidden_mean_batch(model, prompts: list[list[int]], batch_size: int, log=print):
    """Batched (right-padded) prompt hidden-state means (same values as :func:`prompt_hidden_mean`)."""
    results = [None] * len(prompts)
    order = list(np.argsort([-len(p) for p in prompts], kind="stable"))
    i = 0
    while i < len(order):
        batch = order[i : i + batch_size]
        try:
            width = max(len(prompts[j]) for j in batch)
            x = torch.full((len(batch), width), 0, device=model.device)
            attention = torch.zeros_like(x)
            for b, j in enumerate(batch):
                x[b, : len(prompts[j])] = torch.tensor(prompts[j])
                attention[b, : len(prompts[j])] = 1
            hidden = model.model(input_ids=x, attention_mask=attention).last_hidden_state.float()
            for b, j in enumerate(batch):
                results[j] = hidden[b, : len(prompts[j])].mean(0).cpu().numpy()
            del hidden
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            assert batch_size > 1, "OOM at batch 1"
            batch_size //= 2
            log(f"OOM: hidden batch lowered to {batch_size}")
            continue
        i += len(batch)
    torch.cuda.empty_cache()
    return results, batch_size
