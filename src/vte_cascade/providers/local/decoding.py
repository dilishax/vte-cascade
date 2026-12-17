"""Batch-1 decoding primitives and methods M1-M8 (round-1 SPEC Section 7, Study 2 SPEC 4.4).

All methods share four primitives of :class:`Runner`: prefill (``forward``), single-token step
(``step``), multi-token block forward (``forward``) and cache crop (``crop``).

| id | method                                                        |
|----|---------------------------------------------------------------|
| M1 | large greedy                                                   |
| M2 | small greedy                                                   |
| M3 | lossless speculative decoding SD(K), small drafts K tokens     |
| M4 | VtE: small answer + one large verify pass; reject -> large greedy |
| M5 | VtE + SD: reject -> SD from the prompt                         |
| M6 | VtE-R: reject -> roll back to the first mismatch, continue with SD |
| M7 | SpecCascade Token-V3(alpha)                                    |
| M8 | SpecCascade Diff(alpha)                                        |
"""

from __future__ import annotations

import math

import torch
import transformers

from ...core.scorers import score_one
from ...core.verifier import verify
from .models import DecodeConfig, cut_at_stop


class Runner:
    """One model and its KV cache; ``n`` = number of valid cache entries.

    Parameters
    ----------
    model : transformers causal LM
    max_len : int
        Static cache length (prompt + answer + judge suffix + block margin).
    static : bool
        False: ``DynamicCache``, crop = ``cache.crop(n)``. True: ``StaticCache``, crop = rewind ``n``
        (stale entries beyond ``n`` are masked by the cache-position causal mask); on CUDA the
        single-token step is replayed from one captured CUDA graph.
    graph : bool
        Capture the CUDA graph (static cache on CUDA only).

    Notes
    -----
    ``nfwd`` / ``ntok`` count forward calls and processed tokens (hardware-independent cost).
    """

    def __init__(self, model, max_len: int, static: bool = False, graph: bool = True):
        self.mod, self.static, self.dev = model, static, model.device
        self.n = self.nfwd = self.ntok = 0
        self.graph = None
        if static:
            self.cache = transformers.StaticCache(
                config=model.config, max_batch_size=1, max_cache_len=max_len, device=self.dev, dtype=model.dtype
            )
            self.max_len = max_len
            self.ids_buf = torch.zeros(1, 1, dtype=torch.long, device=self.dev)
            self.pos_buf = torch.zeros(1, dtype=torch.long, device=self.dev)
            self.tok_buf = torch.zeros((), dtype=torch.long, device=self.dev)
            self.lp_buf = torch.zeros((), dtype=torch.float32, device=self.dev)
            if graph and self.dev.type == "cuda":
                self._capture()
        else:
            self.cache = transformers.DynamicCache()

    def _body(self) -> None:
        logits = (
            self.mod(input_ids=self.ids_buf, cache_position=self.pos_buf, past_key_values=self.cache, use_cache=True)
            .logits[0, -1]
            .float()
        )
        logprob, token = torch.log_softmax(logits, -1).max(-1)
        self.tok_buf.copy_(token)
        self.lp_buf.copy_(logprob)

    @torch.no_grad()
    def _capture(self) -> None:
        stream = torch.cuda.Stream(self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for _ in range(3):  # warm-up writes garbage at position 0; overwritten by every prefill
                self._body()
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()

    def reset(self) -> None:
        self.n = 0
        if not self.static:
            self.cache = transformers.DynamicCache()

    @torch.no_grad()
    def forward(self, ids: list[int], keep: int = 1) -> torch.Tensor:
        """Eager forward of ``ids`` at the current position; returns the last ``keep`` logits rows."""
        length = len(ids)
        if self.static:
            assert self.n + length <= self.max_len, f"static cache overflow {self.n}+{length}>{self.max_len}"
        x = torch.tensor([ids], device=self.dev)
        positions = torch.arange(self.n, self.n + length, device=self.dev)
        logits = self.mod(
            input_ids=x, cache_position=positions, past_key_values=self.cache, use_cache=True, logits_to_keep=keep
        ).logits[0]
        self.n += length
        self.nfwd += 1
        self.ntok += length
        return logits

    @torch.no_grad()
    def step(self, token: int) -> tuple[int, float]:
        """Feed one token; returns (argmax id, its log-prob) for the next position."""
        if self.graph is not None:
            assert self.n < self.max_len, "static cache overflow"
            self.ids_buf.fill_(token)
            self.pos_buf.fill_(self.n)
            self.graph.replay()
            self.n += 1
            self.nfwd += 1
            self.ntok += 1
            return int(self.tok_buf), float(self.lp_buf)
        return top_token(self.forward([token])[-1])

    def crop(self, n: int) -> None:
        """Keep only the first ``n`` cache entries."""
        self.n = min(self.n, n)
        if not self.static:
            self.cache.crop(self.n)

    def counters(self) -> tuple[int, int]:
        return (self.nfwd, self.ntok)


def top_token(row: torch.Tensor) -> tuple[int, float]:
    """Greedy token of one logits row and its fp32 log-prob."""
    logprob, token = torch.log_softmax(row.float(), -1).max(-1)
    return int(token), float(logprob)


def finish(seq: list[int], prompt_len: int, cfg: DecodeConfig) -> tuple[list[int], bool]:
    """Answer ids (<= max_new_tokens, cut at the first stop id) and the truncated flag."""
    return cut_at_stop(seq[prompt_len : prompt_len + cfg.max_new_tokens], cfg.stop_ids)


def greedy(
    runner: Runner,
    prompt_ids: list[int],
    cfg: DecodeConfig,
    first: tuple[int, float] | None = None,
    max_new_tokens: int | None = None,
) -> tuple[list[int], list[float], bool]:
    """M1 (large) / M2 (small): loop of single-token steps.

    Parameters
    ----------
    first : (token, logprob), optional
        Continue from a cache that already holds the prompt (M4 reject path).
    max_new_tokens : int, optional
        Override of ``cfg.max_new_tokens`` (large short answer).

    Returns
    -------
    (answer ids, decode-time log-probs, truncated)
    """
    limit = max_new_tokens or cfg.max_new_tokens
    if first is None:
        runner.reset()
        token, logprob = top_token(runner.forward(prompt_ids)[-1])
    else:
        token, logprob = first
    out, logprobs = [], []
    while token not in cfg.stop_ids:
        out.append(token)
        logprobs.append(logprob)
        if len(out) >= limit:
            return out, logprobs, True
        token, logprob = runner.step(token)
    return out, logprobs, False


def speculative_loop(
    large: Runner,
    small: Runner,
    seq: list[int],
    prompt_len: int,
    k: int,
    cfg: DecodeConfig,
    rule: str = "sd",
    alpha: float = 0.0,
) -> int:
    """Shared draft/verify loop of M3 (rule "sd"), M7 ("v3") and M8 ("diff"). Mutates ``seq``.

    Invariant on entry and exit: ``large.n == len(seq) - 1`` (last token pending) and the small cache
    holds a prefix of ``seq``.

    Rules for accepting draft token d with small prob q:
    - sd: d equals the large argmax (lossless).
    - v3: p_large(d) >= (1 - alpha) * max p_large.
    - diff: defer (take the large argmax) when q < max p_large - alpha.

    Returns
    -------
    int
        Number of tokens emitted by the large model (corrections and bonus tokens).
    """
    log_threshold = math.log(1 - alpha) if rule == "v3" and alpha < 1 else -math.inf
    emitted = 0
    while seq[-1] not in cfg.stop_ids and len(seq) - prompt_len < cfg.max_new_tokens:
        while small.n < len(seq) - 1:  # small catch-up (single steps)
            small.step(seq[small.n])
        block = min(k, cfg.max_new_tokens - (len(seq) - prompt_len))
        draft, draft_logprobs = [], []
        token, logprob = small.step(seq[-1])
        while True:
            draft.append(token)
            draft_logprobs.append(logprob)
            if token in cfg.stop_ids or len(draft) == block:
                break
            token, logprob = small.step(token)
        logits = large.forward([seq[-1]] + draft, keep=len(draft) + 1).float()  # one large verify block
        row_max, argmax = logits.max(-1)
        lse = torch.logsumexp(logits, -1)
        draft_vs_max = (
            torch.cat([logits[:-1].gather(1, torch.tensor(draft, device=logits.device)[:, None])[:, 0], row_max[-1:]])
            - row_max
        )
        argmax, draft_vs_max, p_max = torch.stack(
            [argmax.double(), draft_vs_max.double(), (row_max - lse).exp().double()]
        ).tolist()  # one host sync
        argmax = [int(x) for x in argmax]
        n_ok = 0
        while n_ok < len(draft):
            if rule == "sd":
                ok = draft[n_ok] == argmax[n_ok]
            elif rule == "v3":
                ok = draft_vs_max[n_ok] >= log_threshold
            else:  # diff: defer -> accept only the large argmax
                ok = not (math.exp(draft_logprobs[n_ok]) < p_max[n_ok] - alpha) or draft[n_ok] == argmax[n_ok]
            if not ok:
                break
            n_ok += 1
        accepted = draft[:n_ok] + [argmax[n_ok]]
        stop_at = next((i for i, x in enumerate(accepted) if x in cfg.stop_ids), None)
        if stop_at is not None:
            accepted = accepted[: stop_at + 1]
        emitted += stop_at is None or stop_at == n_ok
        seq += accepted
        large.crop(len(seq) - 1)
        small.crop(len(seq) - 1)
    return emitted


def speculative(
    large: Runner, small: Runner, prompt_ids: list[int], k: int, cfg: DecodeConfig, rule: str = "sd", alpha: float = 0.0
) -> tuple[tuple[list[int], bool], int]:
    """M3 SD(K) / M7 SpecCascade Token-V3(alpha) / M8 SpecCascade Diff(alpha) from the prompt.

    Returns
    -------
    ((answer ids, truncated), large-emitted tokens)
    """
    prompt_len = len(prompt_ids)
    large.reset()
    small.reset()
    token, _ = top_token(large.forward(prompt_ids)[-1])
    small.forward(prompt_ids)
    seq = list(prompt_ids) + [token]
    emitted = 1 + speculative_loop(large, small, seq, prompt_len, k, cfg, rule, alpha)
    return finish(seq, prompt_len, cfg), emitted


# ---------------------------------------------------------------- VtE family (M4-M6)
def verify_small_answer(
    small: Runner,
    large: Runner,
    tokenizer,
    prompt_ids: list[int],
    judge_ids: list[int],
    yes_id: int,
    no_id: int,
    cfg: DecodeConfig,
    judge_top_k: int | None = 20,
):
    """Step 1 (small greedy with decode-time log-probs) and step 2 (one large verify pass).

    ``judge_top_k`` = None reproduces the round 1 verifier (no V5 log-odds); see :func:`verify`.

    Returns
    -------
    (answer ids, log-probs, truncated, verifier features dict)
    """
    answer, logprobs, truncated = greedy(small, prompt_ids, cfg)
    return (
        answer,
        logprobs,
        truncated,
        verify(large, tokenizer, prompt_ids, answer, logprobs, truncated, judge_ids, yes_id, no_id, judge_top_k),
    )


def rollback(
    large: Runner, small: Runner, prompt_ids, answer, truncated: bool, features: dict, k: int, cfg: DecodeConfig
) -> tuple[tuple[list[int], bool], int]:
    """VtE-R reject path from the caches left by the verify pass.

    The answer is cut at the first mismatch m with the large argmax, the large token at m is
    appended, and SD(K) continues from there. If there is no mismatch and the answer ended normally,
    the small answer equals the large greedy answer and is returned without large work.
    """
    prompt_len, m = len(prompt_ids), features["m"]
    if m is None and not truncated:
        return (list(answer), False), 0  # small answer == large greedy answer
    if m is None:
        seq = list(prompt_ids) + list(answer)
    else:
        seq = list(prompt_ids) + list(answer[:m]) + [features["g_m"]]
    large.crop(len(seq) - 1)
    small.crop(len(seq) - 1)  # small cache cropped to the same prefix (not rebuilt)
    emitted = (m is not None) + speculative_loop(large, small, seq, prompt_len, k, cfg)
    return finish(seq, prompt_len, cfg), emitted


def verify_then_escalate(
    small: Runner,
    large: Runner,
    tokenizer,
    prompt_ids,
    judge_ids,
    yes_id,
    no_id,
    scorer: dict,
    t_hat: float | None,
    k: int,
    cfg: DecodeConfig,
    mode: str = "R",
    judge_top_k: int | None = 20,
):
    """M4 (``mode="restart"``: large greedy on reject), M5 (``"restart_sd"``: SD on reject),
    M6 VtE-R (``"R"``: rollback). ``t_hat`` None = reject everything.

    Returns
    -------
    ((answer ids, truncated), info)
        info: ``accept``, VtE score ``s``, mismatch ``m``, large-emitted tokens ``emit``.
    """
    answer, logprobs, truncated, features = verify_small_answer(
        small, large, tokenizer, prompt_ids, judge_ids, yes_id, no_id, cfg, judge_top_k
    )
    s = score_one(features["V"], scorer)
    if t_hat is not None and s >= t_hat:
        return (answer, truncated), {"accept": True, "s": s, "m": features["m"], "emit": 0}
    prompt_len = len(prompt_ids)
    if mode == "R":
        out, emitted = rollback(large, small, prompt_ids, answer, truncated, features, k, cfg)
    elif mode == "restart":
        large.crop(prompt_len)
        ids, _, trunc = greedy(large, prompt_ids, cfg, first=(features["am0"], 0.0))
        out, emitted = (ids, trunc), len(ids) + (not trunc)
    else:
        large.crop(prompt_len)
        small.crop(prompt_len)
        seq = list(prompt_ids) + [features["am0"]]
        emitted = 1 + speculative_loop(large, small, seq, prompt_len, k, cfg)
        out = finish(seq, prompt_len, cfg)
    return out, {"accept": False, "s": s, "m": features["m"], "emit": emitted}
