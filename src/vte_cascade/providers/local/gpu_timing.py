"""Wall-clock timing on the GPU and the decode / block-forward micro-benchmark (Study 2 SPEC 4.7)."""

from __future__ import annotations

import time

import numpy as np
import torch
import transformers

from .decoding import Runner, top_token

MICRO_REPEATS = 20
MICRO_WARMUP = 3
MICRO_DECODE_BATCHES = [1, 2, 4, 8, 16]
MICRO_BLOCK_BATCHES = [1, 4, 8]
MICRO_BLOCK_LENGTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, device: torch.device):
    """Run ``fn()`` between two device synchronisations. Returns (result, milliseconds)."""
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    return result, (time.perf_counter() - start) * 1000


def ms_per_decode_step(runner: Runner, prompt_ids: list[int], n_steps: int = 64) -> float:
    """Milliseconds per single-token decode step after a prefill and 3 warm-up steps."""
    runner.reset()
    token, _ = top_token(runner.forward(prompt_ids)[-1])
    for _ in range(3):
        token, _ = runner.step(token)

    def run():
        nonlocal token
        for _ in range(n_steps):
            token, _ = runner.step(token)

    _, ms = timed(run, runner.dev)
    return ms / n_steps


@torch.no_grad()
def microbenchmark(
    models: dict, repeats: int = MICRO_REPEATS, block_lengths: list[int] = MICRO_BLOCK_LENGTHS, log=print
) -> dict:
    """Decode-step and block-forward timings and the GPU write/read ratio r_GPU(B) (report only).

    Eager HF forwards on a ``DynamicCache`` (cropped back after each call), random token ids
    (``torch.Generator`` seed 0), median of ``repeats`` runs after 3 warm-up calls.

    r_GPU(B) = decode-step time at batch B / (batch-1 256-token block time / 256) (SPEC literal);
    a per-token same-batch version is reported too.

    Parameters
    ----------
    models : dict
        name -> causal LM (e.g. {"small": ..., "large": ...}).
    """
    result = {
        "quick_local_test": repeats != MICRO_REPEATS,
        "note": (
            "eager HF forward on a DynamicCache (cache cropped back after each call); median of 20 repeats "
            "after 3 warm-up calls; random token ids"
        ),
        "models": {},
    }
    device = next(iter(models.values())).device

    def median_ms(fn) -> float:
        for _ in range(MICRO_WARMUP):
            fn()
        times = []
        for _ in range(repeats):
            _, ms = timed(fn, device)
            times.append(ms)
        return float(np.median(times))

    generator = torch.Generator(device="cpu").manual_seed(0)
    for name, model in models.items():
        decode, block = {}, {}
        for b in MICRO_DECODE_BATCHES:
            try:
                cache = transformers.DynamicCache()
                context = torch.randint(1000, 30000, (b, 512), generator=generator).to(model.device)
                model(input_ids=context, past_key_values=cache, use_cache=True, logits_to_keep=1)
                x = torch.randint(1000, 30000, (b, 1), generator=generator).to(model.device)
                position = torch.tensor([512], device=model.device)

                def one_step(x=x, position=position, cache=cache):
                    model(input_ids=x, cache_position=position, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache.crop(512)

                decode[str(b)] = median_ms(one_step)
                del cache
            except torch.cuda.OutOfMemoryError:
                decode[str(b)] = "OOM"
                torch.cuda.empty_cache()
        for b in MICRO_BLOCK_BATCHES:
            try:
                cache = transformers.DynamicCache()
                context = torch.randint(1000, 30000, (b, 256), generator=generator).to(model.device)
                model(input_ids=context, past_key_values=cache, use_cache=True, logits_to_keep=1)
                for length in block_lengths:
                    x = torch.randint(1000, 30000, (b, length), generator=generator).to(model.device)
                    positions = torch.arange(256, 256 + length, device=model.device)

                    def one_block(x=x, positions=positions, cache=cache):
                        model(
                            input_ids=x,
                            cache_position=positions,
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        cache.crop(256)

                    block[f"{b}x{length}"] = median_ms(one_block)
                del cache
            except torch.cuda.OutOfMemoryError:
                block[f"{b}x?"] = "OOM"
                torch.cuda.empty_cache()
        per_token = block.get("1x256", float("nan")) / 256
        r_gpu = {b: v / per_token if isinstance(v, float) else None for b, v in decode.items()}
        r_same_batch = {
            b: decode[b] / int(b) / (block[f"{b}x256"] / (256 * int(b)))
            for b in ("1", "4", "8")
            if isinstance(decode.get(b), float) and isinstance(block.get(f"{b}x256"), float)
        }
        result["models"][name] = {
            "decode_ms_ctx512": decode,
            "block_ms_ctx256": block,
            "r_GPU": r_gpu,
            "r_GPU_per_token_same_batch": r_same_batch,
            "r_GPU_rule": (
                "r_GPU(B) = decode step time at batch B / (time of a batch-1 256-token block forward / 256) "
                "(SPEC 4.7 literal); per_token_same_batch = (decode step / B) / (block(B,256) / (256 B))"
            ),
        }
        log(f"  micro {name}: decode {decode}; r_GPU {r_gpu}")
    return result
