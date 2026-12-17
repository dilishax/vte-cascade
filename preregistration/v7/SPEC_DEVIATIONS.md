# SPEC deviations and implementation choices — pilot v7 (written before any 3090 run)

Each item: what, why, what instead. None of them changes a gate rule (SPEC 11). All apply identically to every method.

- Local stand-in large model = `Qwen/Qwen2.5-Coder-0.5B-Instruct` (embedding padded to 152064 rows to imitate the 7B vocab size), not 1.5B. Why: the laptop GPU has 4 GB; 0.5B + 1.5B in fp16 do not fit. Only for local tests; the 3090 run uses `Qwen/Qwen2.5-7B-Instruct` (fp16).
- Acceleration (SPEC 7.1): "eager" = HF DynamicCache, crop = `DynamicCache.crop`. "Accelerated" = HF StaticCache + the single-token decode step of each model captured once as a CUDA graph (`torch.cuda.CUDAGraph`, no torch.compile). Crop = rewind the cache position; stale entries are masked by the cache_position causal mask. Multi-token forwards (prefill, verifier, SD block) stay eager on the same cache.
- C5 is pooled over 20 DEV M1 + 20 DEV M2 + 10 DEV SD(K=5) runs (accelerated vs eager, final-answer equality >= 0.95; SD runs exercise the static-cache rewind). The acceleration is used only if C5 passes AND the accelerated 0.5B step is faster; if it is not used, C5 is "not applicable" (recorded as pass with `used: false`).
- V4 decode-time log-probs for DEV/CAL come from the batched (left-padded) generation of S2, recorded with a logits processor as max log-softmax of each step (= log-prob of the greedy token). TEST uses the batch-1 decode. C7 compares against teacher-forced log-probs on TEST.
- T_v = 7B verifier forward + feature computation (fp32 log-softmax on answer rows, V1–V6, boxed-token mask, m), i.e. the full verifier cost that the end-to-end method pays. The previous gate timed the forward only.
- Boxed-token mask (V6/S6): token byte spans from the byte-level BPE tokens (linear time) instead of the reference prefix decoding (quadratic). If the bytes do not decode exactly to the text, the reference method is used. Unit-tested to give the same mask.
- Feature softmaxes are computed in chunks of 256 answer rows (fp32), and only the answer rows' logits are kept (`logits_to_keep`), to bound GPU memory for 512-token answers. Same values as the reference full-softmax formulas (unit test `t_chunked_features_equal_reference`). The 7B argmax for V3/m is taken on the fp16 logits (identical to the fp32 argmax).
- Mismatch at the end position: the 7B argmax is compared with `<|im_end|>` (= IJ[0]) as written in SPEC 1, also in the rare case the 0.5B stopped with `<|endoftext|>`.
- Empty 0.5B answer (immediate EOS): V1–V4, V6 and S-features are set to 0 (V5 computed normally); counted via length 0.
- SD / cascades: the first answer token comes from the 7B prompt prefill (as reference `sd_greedy`); each block drafts min(K, remaining budget) tokens; output cut to 512 tokens. M7 acceptance is evaluated in log space: logit(v) − max logit >= log(1−α) (same as p7B(v) >= (1−α)·max p7B). M8 uses max 0.5B prob from the draft step and max 7B prob from the verify block, both fp32 softmax.
- "7B tokens emitted" (A6/A7) = number of 7B-argmax tokens that end up in the output (SD/cascades: one per block unless cut by an accepted EOS).
- S1 runs mini versions of C1/C2/C4 on DEV[0:10] (K = 5) plus C3 and C6, and stops the run if C3/C6 fail or any mini rate is < 0.7 (gross-bug guard, saves GPU time). The formal C1–C7 values are computed in S5 from the full data.
- t_hat (full CAL, ε = 0.05) and the scorers are computed at the end of S2 (they use DEV/CAL only), so S3/S4 can use them; S5 recomputes them from the saved files and checks equality.
- R4 "final T_s/T_l" = mean T_s / mean T_l over the 500 TEST questions (batch-1, final primitives). The S0 value (20 DEV) is reported too.
- C2 compares the TIME rollback outputs with the S3 batch-1 M1 outputs; C4 uses m and the 0.5B/M1 outputs of S3 for the TIME questions. S4 also reports whether its 0.5B answers and m equal S3 (determinism).
- NaN/inf rule (SPEC 3): checked in S0 (decode log-probs + verifier features on 20 DEV). If found in fp16, both models are reloaded in bf16 for everything. A NaN in a later stage stops that stage with a message (re-run in a fresh out/ with DTYPE=bfloat16).
- Warm-up: DEV[0:3] before S3, before each K in the K* choice, and before each S4 method (again after a resume).
- Guarantee simulation (A3) is run for all three ε; R1 uses ε = 0.05. In smoke runs n_cal is capped at the CAL size.
- A7 approx FLOPs = 2 · num_parameters (incl. embeddings) · tokens processed, per model.
- Bootstrap: 1000 resamples over TIME questions (rng 0 for the paired differences, rng 1 for per-method ratio CIs); AUROC CIs on TEST with rng 0, resamples with one class dropped.
- Packages: torch 2.11.0+cu126 (PyTorch CUDA 12.6 index; needs NVIDIA driver >= 525), transformers 4.51.3 as in SPEC 3; full pinned list in `run_3090/requirements.txt`.
