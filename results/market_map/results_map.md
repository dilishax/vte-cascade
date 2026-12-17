# Results: market regime map (SPEC v8.2 Part MAP) — descriptive analysis, not pre-registered as a hypothesis

Snapshot prices_snapshot_2026-11-16.json (2026-11-16); 468 models listed, 123 kept (text-to-text, input and output price > 0); dropped {'not text-to-text': 335, 'price missing or <= 0': 10}. Logprob support (logprobs and top_logprobs listed; source: model supported_parameters): 0.553 of kept models.

## Task profiles and share of models where VtE pays (descriptive analysis, not pre-registered as a hypothesis)

| task | P | L_l | V_in | c_s (USD) | a | kappa | share pays (L1) [min, max] | same, logprob models |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 82.138 | 296.978 | 399.216 | 1.66e-05 | 0.996 | 1.055 | 0.894 [0.878, 0.894] | 0.882 [0.868, 0.882] |
| math | 90.156 | 1308.804 | 736.794 | 1.00e-04 | 0.666 | 1.854 | 0.585 [0.179, 0.618] | 0.603 [0.162, 0.618] |
| triviaqa | 47.160 | 7.958 | 81.992 | 6.30e-07 | 0.386 | 1.015 | 0.024 [0.016, 0.024] | 0.044 [0.029, 0.044] |
| code | 100.810 | 270.970 | 289.740 | 1.44e-05 | 0.465 | 1.140 | 0.480 [0.073, 0.480] | 0.500 [0.103, 0.500] |

## Profile transfer check (5.4, descriptive analysis, not pre-registered as a hypothesis)

| setting | model | predicted (L1 profile, own prices) | observed v8.1 TEST | abs error |
|---|---|---|---|---|
| L1|gsm8k | qwen/qwen3-235b-a22b-2507 | 0.299 | 0.347 | 0.048 |
| L1|math | qwen/qwen3-235b-a22b-2507 | 0.812 | 0.804 | 0.008 |
| L1|triviaqa | qwen/qwen3-235b-a22b-2507 | 1.619 | 1.658 | 0.039 |
| L2|gsm8k | meta-llama/llama-3.3-70b-instruct | 0.572 | 0.678 | 0.106 |
| L2|math | meta-llama/llama-3.3-70b-instruct | 0.975 | 1.299 | 0.324 |
| L2|triviaqa | meta-llama/llama-3.3-70b-instruct | 1.916 | 1.905 | 0.011 |
| L3|gsm8k | meta-llama/llama-4-maverick | 0.487 | 0.529 | 0.042 |
| L3|math | meta-llama/llama-4-maverick | 0.887 | 0.993 | 0.105 |
| L3|triviaqa | meta-llama/llama-4-maverick | 1.863 | 1.975 | 0.112 |
| L4|gsm8k | qwen/qwen3-32b | 0.564 | 0.611 | 0.047 |
| L4|math | qwen/qwen3-32b | 1.000 | 1.223 | 0.224 |
| L4|triviaqa | qwen/qwen3-32b | 1.901 | 1.970 | 0.068 |
| L5|gsm8k | qwen/qwen3-next-80b-a3b-instruct | 0.176 | 0.165 | 0.011 |
| L5|math | qwen/qwen3-next-80b-a3b-instruct | 0.740 | 0.684 | 0.056 |
| L5|triviaqa | qwen/qwen3-next-80b-a3b-instruct | 1.360 | 1.405 | 0.045 |

## Caching sensitivity (5.5, report only, descriptive analysis, not pre-registered as a hypothesis)

| task | models with cache-read price | share pays without caching | with caching |
|---|---|---|---|
| gsm8k | 72 | 0.958 | 0.958 |
| math | 72 | 0.681 | 0.681 |
| triviaqa | 72 | 0.042 | 0.042 |
| code | 72 | 0.569 | 0.625 |

Figure data: `figures/map_ratio_vs_r.csv` (predicted ratio vs r per task, measured models marked); full table `map.csv`.
