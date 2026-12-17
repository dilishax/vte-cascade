"""Isolated R1 judge pass; not wired into the historical collector.

The draft crosses the model boundary as text only. The teacher's chat template renders
all three turns at once and the teacher tokenizer tokenizes the entire rendered text;
no draft token ids, log-probabilities, or cache are aligned with teacher tokens.
Empty and truncated drafts are judged as supplied, not silently accepted or rejected.

The score is the historical top-k Yes/No log-odds rule, not a trained classifier.
Ties at the top-k boundary are resolved by lower teacher token id. Missing one side
uses the lowest returned log-probability as its floor; missing both returns -inf.
The returned case makes that policy visible to the caller.
"""

from __future__ import annotations

import torch

from ..providers.local.models import render_chat, stop_ids_for
from ..tasks.answers import JUDGE_TEXT, MATH_SUFFIX, yes_no_log_odds


def judge(runner, teacher_tokenizer, question: str, draft: str, *, truncated: bool = False, top_k: int = 20):
    """Return ``(log_odds, case)`` from one fresh teacher forward pass.

    ``truncated`` records caller intent but does not change the text or score. The
    caller must retain that flag separately. ``runner`` is a local decoding Runner.
    """
    if not isinstance(question, str) or not isinstance(draft, str):
        raise TypeError("question and draft must be text")
    messages = [
        {"role": "user", "content": question + MATH_SUFFIX},
        {"role": "assistant", "content": draft},
        {"role": "user", "content": JUDGE_TEXT},
    ]
    rendered = render_chat(teacher_tokenizer, messages)
    ids = teacher_tokenizer(rendered, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError("teacher chat tokenization produced no tokens")
    runner.reset()
    with torch.no_grad():
        logits = runner.forward(ids)[-1].float()
        if logits.ndim != 1 or not torch.isfinite(logits).all():
            raise ValueError("judge logits must be a finite vector")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= logits.numel():
            raise ValueError("top_k must be between 1 and the vocabulary size")
        logprobs = torch.log_softmax(logits, dim=-1)
        order = torch.argsort(logits, descending=True, stable=True)[:top_k].tolist()
        tokens = [(teacher_tokenizer.decode([i]), float(logprobs[i])) for i in order]
    return yes_no_log_odds(tokens)


def separate_stop_ids(draft_pair, teacher_pair) -> tuple[set[int], set[int]]:
    """Return draft and teacher stop sets independently, never their union."""
    return stop_ids_for(draft_pair), stop_ids_for(teacher_pair)
