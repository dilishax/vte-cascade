# Pilot v7 results — VtE-R gate (RTX 3090) — 2026-11-14

All numbers produced by `vte_cascade.analysis.v7` from files in `out/`. Smoke or full: full, n = 300/500/500, TIME 200

## 1. Verdict
**RED**

| rule | pass? | numbers |
|---|---|---|
| R0 validity (C1–C6) | yes | failed checks: none |
| R1 guarantee (ε=0.05) | yes | violation n_cal=100: 0.016; n_cal=300: 0.003 (need <= 0.12) |
| R2 beats SD | NO | VtE-R@t_hat: 0.446; SD(K*): 0.396; diff [95% CI]: 0.050 [0.023, 0.077]; acc drop vs 7B on TEST: 1.60 pt (need <= 1.0) |
| R3 beats SpecCascade | NO | VtE-R: 0.446; best of M7/M8 at matched α: 0.362 (M8, α=0.05); diff [95% CI]: 0.084 [0.056, 0.112] |
| R2 beats SD — report only (e2e) | NO | M6 e2e: 0.446; SD(K*): 0.396; diff [95% CI]: 0.050 [0.024, 0.077]; acc drop vs 7B on TEST: 1.60 pt |
| R3 beats SpecCascade — report only (e2e) | NO | M6 e2e: 0.446; best of M7/M8 at matched α: 0.362 (M8, α=0.05); diff [95% CI]: 0.085 [0.056, 0.112] |
| R4 T_s/T_l <= 0.30 | yes | final T_s/T_l: 0.192 (TEST, batch-1, final primitives) |

## 2. Key numbers (one line each)
1. AUROC(D=0) on TEST: VtE 0.925 [0.900, 0.947], Small-combined 0.844 [0.810, 0.877], diff 0.081 [0.051, 0.115]
2. At t_hat=0.83 (ε=0.05, n_cal=500) on TEST: accept rate 0.484, risk E[A·D] 0.040, accuracy 0.904, drop vs 7B 1.60 pt
3. Latency ratio on TIME (mean ms / mean T_l): M1 1.000, M2 0.197, M3 SD(K*=8) 0.396, M4 VtE 0.794, M5 VtE+SD 0.453, M6 VtE-R 0.446, M7 best 0.370, M8 best 0.333
4. Rollback: share of rejects with m=None 0.000; median m/len(ia) 0.000; mean 7B tokens emitted per reject 46.074 vs M1 310.435

## 3. Stage 0 — speed of the primitives
| model | eager ms/token | final ms/token | acceleration used |
|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | 14.25 | 4.31 | StaticCache + CUDA graph single-token step (both models) |
| Qwen/Qwen2.5-7B-Instruct | 23.18 | 23.79 | StaticCache + CUDA graph single-token step (both models) |
Choice reason: C5 answer equality 1.000 (need >= 0.95), 0.5B accel 4.31 vs eager 14.25 ms/token. dtype float16
Ratios (final): T_s/T_l 0.192 (TEST) / 0.181 (S0 DEV), T_v/T_l 0.021, T_sd/T_l 0.396. S0 eager T_s/T_l 0.624.
K* = 8 with DEV means for K = 3: 3312 ms, 5: 2856 ms, 8: 2642 ms (n=50)

## 4. Descriptives (A1)
| set | n | acc 0.5B | acc 7B | P(D=0) | 00/01/10/11 | trunc 0.5B/7B | parse-fail 0.5B/7B | mean len 0.5B/7B |
|---|---|---|---|---|---|---|---|---|
| DEV | 300 | 0.623 | 0.957 | 0.627 | 0.040/0.337/0.003/0.620 | 0.033/0.030 | 0.003/0.000 | 301.8/288.4 |
| CAL | 500 | 0.602 | 0.950 | 0.604 | 0.038/0.360/0.012/0.590 | 0.030/0.026 | 0.002/0.000 | 298.6/288.1 |
| TEST | 500 | 0.568 | 0.920 | 0.564 | 0.068/0.364/0.012/0.556 | 0.044/0.026 | 0.002/0.000 | 307.5/293.4 |

## 5. Signal (A2)
| score | AUROC D=0 [95% CI] |
|---|---|
| VtE | 0.925 [0.900, 0.947] |
| Small-combined | 0.844 [0.810, 0.877] |
| V1 | 0.888 [0.855, 0.916] |
| V2 | 0.872 [0.838, 0.901] |
| V3 | 0.838 [0.801, 0.873] |
| V4 | 0.896 [0.864, 0.924] |
| V5 | 0.929 [0.907, 0.951] |
| V6 | 0.793 [0.760, 0.829] |
| S1 | 0.780 [0.738, 0.820] |
| S2 | 0.785 [0.744, 0.826] |
| S3 | 0.786 [0.745, 0.826] |
| S4 | 0.514 [0.460, 0.565] |
| S5 | 0.701 [0.653, 0.747] |
| S6 | 0.738 [0.695, 0.782] |
| diff VtE-Small | 0.081 [0.051, 0.115] |

## 6. Guarantee (A3)
| ε | t_hat (n=500) | accept | risk | accuracy | drop (pt) |
|---|---|---|---|---|---|
| 0.03 | 0.91 | 0.404 | 0.018 | 0.926 | -0.60 |
| 0.05 | 0.83 | 0.484 | 0.040 | 0.904 | 1.60 |
| 0.1 | 0.59 | 0.608 | 0.098 | 0.852 | 6.80 |

| n_cal | ε | violation rate | mean risk | mean accept |
|---|---|---|---|---|
| 100 | 0.03 | 0.033 | 0.009 | 0.218 |
| 100 | 0.05 | 0.016 | 0.018 | 0.354 |
| 100 | 0.1 | 0.120 | 0.061 | 0.536 |
| 300 | 0.03 | 0.009 | 0.014 | 0.353 |
| 300 | 0.05 | 0.003 | 0.032 | 0.457 |
| 300 | 0.1 | 0.184 | 0.084 | 0.586 |

## 7. Latency and accuracy on TIME (A4, A5)
| method | setting | accuracy | drop vs M1 (pt) | latency ratio [95% CI] | mean ms |
|---|---|---|---|---|---|
| M1 | 7B greedy | 0.925 | 0.00 | 1.000 [1.000, 1.000] | 6933 |
| M2 | 0.5B greedy | 0.525 | 40.00 | 0.197 [0.190, 0.203] | 1363 |
| M3 | SD K*=8 | 0.930 | -0.50 | 0.396 [0.390, 0.402] | 2745 |
| M4 | t_hat=0.83 | 0.895 | 3.00 | 0.794 [0.724, 0.859] | 5508 |
| M5 | t_hat=0.83 | 0.900 | 2.50 | 0.453 [0.424, 0.480] | 3142 |
| M6 | t_hat=0.83 | 0.895 | 3.00 | 0.446 [0.418, 0.472] | 3092 |
| M6 e2e | true end-to-end, t_hat=0.83 | 0.895 | 3.00 | 0.446 [0.418, 0.473] | 3095 |
| M7@0.1 | alpha=0.1 | 0.920 | 0.50 | 0.393 [0.386, 0.399] | 2724 |
| M7@0.2 | alpha=0.2 | 0.920 | 0.50 | 0.384 [0.377, 0.390] | 2661 |
| M7@0.3 | alpha=0.3 | 0.915 | 1.00 | 0.383 [0.376, 0.390] | 2654 |
| M7@0.5 | alpha=0.5 | 0.935 | -1.00 | 0.370 [0.363, 0.377] | 2564 |
| M8@0.05 | alpha=0.05 | 0.885 | 4.00 | 0.362 [0.353, 0.371] | 2509 |
| M8@0.1 | alpha=0.1 | 0.865 | 6.00 | 0.356 [0.348, 0.365] | 2471 |
| M8@0.2 | alpha=0.2 | 0.835 | 9.00 | 0.344 [0.335, 0.353] | 2383 |
| M8@0.3 | alpha=0.3 | 0.805 | 12.00 | 0.333 [0.325, 0.342] | 2311 |
- Matched α: M7 = 0.5, M8 = 0.05 (no α reaches M6 accuracy: most accurate α used); faster of the two: M8@0.05. Diff M6 − M3 0.050 [0.023, 0.077]; M6 − M8@0.05 0.084 [0.056, 0.112]
- Path-cost vs end-to-end latency for M6@t_hat: -0.1% (accept decisions agree on 1.000 of TIME)
- R2/R3 outcome, path-cost vs e2e: same (path-cost R2 NO, R3 NO; e2e R2 NO, R3 NO; report only, the verdict uses path-cost)
- Curve table for M4/M5/M6 over thresholds (every 0.05):

| t | accept | M4 acc | M4 ratio | M5 acc | M5 ratio | M6 acc | M6 ratio |
|---|---|---|---|---|---|---|---|
| 1.00 | 0.000 | 0.925 | 1.218 | 0.930 | 0.614 | 0.925 | 0.601 |
| 0.95 | 0.265 | 0.930 | 0.983 | 0.935 | 0.527 | 0.930 | 0.517 |
| 0.90 | 0.390 | 0.925 | 0.867 | 0.930 | 0.481 | 0.925 | 0.473 |
| 0.85 | 0.450 | 0.900 | 0.805 | 0.905 | 0.458 | 0.900 | 0.450 |
| 0.80 | 0.480 | 0.890 | 0.775 | 0.895 | 0.445 | 0.890 | 0.438 |
| 0.75 | 0.515 | 0.875 | 0.742 | 0.880 | 0.432 | 0.875 | 0.425 |
| 0.70 | 0.535 | 0.870 | 0.720 | 0.875 | 0.424 | 0.870 | 0.417 |
| 0.65 | 0.565 | 0.855 | 0.694 | 0.860 | 0.413 | 0.855 | 0.407 |
| 0.60 | 0.580 | 0.845 | 0.679 | 0.850 | 0.407 | 0.845 | 0.401 |
| 0.55 | 0.610 | 0.830 | 0.651 | 0.835 | 0.396 | 0.830 | 0.390 |
| 0.50 | 0.625 | 0.815 | 0.631 | 0.820 | 0.389 | 0.815 | 0.384 |
| 0.45 | 0.640 | 0.810 | 0.619 | 0.815 | 0.384 | 0.810 | 0.379 |
| 0.40 | 0.640 | 0.810 | 0.619 | 0.815 | 0.384 | 0.810 | 0.379 |
| 0.35 | 0.655 | 0.800 | 0.604 | 0.805 | 0.378 | 0.800 | 0.373 |
| 0.30 | 0.660 | 0.795 | 0.597 | 0.800 | 0.375 | 0.795 | 0.370 |
| 0.25 | 0.675 | 0.785 | 0.583 | 0.790 | 0.369 | 0.785 | 0.364 |
| 0.20 | 0.685 | 0.775 | 0.575 | 0.780 | 0.365 | 0.775 | 0.360 |
| 0.15 | 0.710 | 0.750 | 0.549 | 0.755 | 0.354 | 0.750 | 0.350 |
| 0.10 | 0.755 | 0.715 | 0.495 | 0.720 | 0.331 | 0.715 | 0.327 |
| 0.05 | 0.800 | 0.675 | 0.447 | 0.680 | 0.312 | 0.675 | 0.309 |
| 0.00 | 1.000 | 0.525 | 0.218 | 0.525 | 0.218 | 0.525 | 0.218 |

## 8. Rollback statistics (A6)
rejects at t_hat on TIME: 108; share m=None 0.000; m/len(ia): mean 0.012, median 0.000, Q1 0.000, Q3 0.001; 0.5B tokens kept per reject 3.417; 7B tokens emitted per reject 46.074 (M6) vs 310.435 (M1)

## 9. Hardware-independent costs (A7)
| method | sequential 7B forwards | 7B tokens processed | 7B tokens emitted | 0.5B forwards | 0.5B tokens | approx TFLOPs |
|---|---|---|---|---|---|---|
| M1 | 290.8 | 395.6 | 290.8 | 0.0 | 0.0 | 6.03 |
| M2 | 0.0 | 0.0 | 0.0 | 312.5 | 417.3 | 0.41 |
| M3 | 43.2 | 482.2 | 42.3 | 359.9 | 464.7 | 7.80 |
| M4@t_hat | 168.6 | 671.8 | 167.6 | 312.5 | 417.3 | 10.65 |
| M5@t_hat | 26.7 | 729.2 | 25.2 | 526.1 | 689.8 | 11.79 |
| M6@t_hat | 25.8 | 666.8 | 24.9 | 522.8 | 627.6 | 10.78 |
| M6 e2e | 25.8 | 666.8 | 24.9 | 522.8 | 627.6 | 10.78 |
| M7@0.1 | 42.8 | 478.8 | 42.0 | 357.1 | 461.9 | 7.75 |
| M7@0.2 | 41.8 | 469.2 | 40.9 | 349.1 | 453.9 | 7.60 |
| M7@0.3 | 41.6 | 467.9 | 40.7 | 348.5 | 453.3 | 7.57 |
| M7@0.5 | 40.1 | 454.4 | 39.2 | 337.0 | 441.8 | 7.36 |
| M8@0.05 | 39.1 | 445.1 | 38.2 | 330.7 | 435.5 | 7.21 |
| M8@0.1 | 38.4 | 439.4 | 37.6 | 326.0 | 430.8 | 7.12 |
| M8@0.2 | 37.0 | 425.9 | 36.1 | 314.9 | 419.7 | 6.90 |
| M8@0.3 | 35.7 | 414.8 | 34.8 | 305.8 | 410.5 | 6.72 |

## 10. Checks
| check | pass? | value |
|---|---|---|
| C1 lossless SD (DEV[0:50], M3 vs M1 answer eq >= 0.94) | yes | {"answer_eq": 1.0, "token_eq": 0.94, "first_diff": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, 10, null, null, null, null, null, null, null, 14, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, 48, null, null, null, null, null, null], "n": 50} |
| C2 rollback (TIME, RB vs M1 answer eq >= 0.94) | yes | {"answer_eq": 1.0, "token_eq": 0.915, "n": 200} |
| C3 verifier alignment (V3 self >= 0.98) | yes | {"mean": 1.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]} |
| C4 mismatch position (TIME, m == first diff >= 0.90) | yes | {"equal": 0.995, "unequal": [{"i": 152, "m": 8, "first_diff": 0}]} |
| C5 acceleration correctness (if used) | yes | {"answer_eq_rate": 1.0, "n": 50, "token_eq_rate": 0.9, "used": true, "reason": "C5 answer equality 1.000 (need >= 0.95), 0.5B accel 4.31 vs eager 14.25 ms/token"} |
| C6 data (test never loaded, DEV==ref, disjoint, gold 100%, y01<=D) | yes | {"data": {"train_rows": 7473, "dev_eq_reference_pool": true, "disjoint": true, "sizes": [300, 500, 500], "gold_parse_fail": 0, "test_split_loaded": false, "loader": "vte.load_split asserts split != 'test'; the only call is split='train'"}, "y01<=D": true} |
| C7 online V4 (first 20 TEST, same decision >= 0.95) | yes | {"same_decision": 1.0, "max_abs_V4_diff": 0.00026540938076363707, "n": 20} |
| noise floor (7B batch-1 vs batched, DEV[0:20], report only) | yes | {"answer_eq": 1.0, "token_eq": 0.95, "n": 20} |
| determinism S4 vs S3 (report only) | yes | {"ia_equal": 1.0, "m_equal": 1.0} |
| consistency analysis vs GPU run (scorer, t_hat, scores) | yes | {"scorer_equal_gpu_run": true, "t_hat_equal_gpu_run": true, "test_scores_equal_gpu_run": true} |

## 11. Comparison with the T4 gate (A9, informational)
| item | T4 (AWQ, previous gate) | 3090 (this run) |
|---|---|---|
| AUROC VtE | 0.920 | 0.925 |
| AUROC Small-combined | 0.836 | 0.844 |
| T_s/T_l | 0.149 | 0.192 |
| T_v/T_l | 0.054 | 0.021 |
| T_sd/T_l | 0.351 | 0.396 |

## 12. Deviations and bug fixes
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

## 13. Environment
GPU NVIDIA GeForce RTX 3090, driver 550.142, CUDA 12.6, torch 2.11.0+cu126, transformers 4.51.3, python 3.12.3, dtype float16, attention sdpa, acceleration StaticCache + CUDA graph single-token step (both models).
Clocks at start: 1800 MHz, 9751 MHz, 2100 MHz, 57, 260.00 W. Peak VRAM GB per stage: {'S0': 15.589, 'S1': 15.637, 'S2_gen_small': 15.571, 'S2_gen_large': 15.985, 'S2': 15.794, 'S3': 15.794, 'S4_M3': 15.239, 'S4_RB': 15.658, 'S4_M7@0.1': 15.239, 'S4_M7@0.2': 15.239, 'S4_M7@0.3': 15.239, 'S4_M7@0.5': 15.239, 'S4_M8@0.05': 15.239, 'S4_M8@0.1': 15.239, 'S4_M8@0.2': 15.239, 'S4_M8@0.3': 15.239, 'S4_M6': 15.658, 'S4': 15.214}. Total GPU stage time: 3.60 h.
