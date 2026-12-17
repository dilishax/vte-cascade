# Part A results — meta-llama/Llama-3.2-1B-Instruct → meta-llama/Llama-3.1-8B-Instruct, GSM8K-train splits — 2026-11-14

All numbers produced by `vte_cascade.analysis.part_a` from files in `out_A/`. full run; n = 300/500/500, TIME 200. code sha256 f763c242ef8c1731.., SPEC.md sha256 341113e6d47bd050..

## 1. Hypothesis rows (Part A side)
| row | result | numbers |
|---|---|---|
| H1-A signal | PASS | AUROC(VtE) − AUROC(Small-combined) on TEST: 0.062 [0.025, 0.100] (need > 0 with CI above 0) |
| H2-A cells (VtE re-split) | see DECISION.md | n_cal 100 ε 0.03: 0.041; n_cal 100 ε 0.05: 0.033; n_cal 100 ε 0.1: 0.050; n_cal 300 ε 0.03: 0.067; n_cal 300 ε 0.05: 0.082; n_cal 300 ε 0.1: 0.092 |
| H4-GPU | PASS | predicted winner M5 vs M3: M3; observed on TIME: M3 |

## 2. Validity checks C1–C8, C11 and noise floor
| check | pass? | value |
|---|---|---|
| C1 lossless SD (DEV[0:50], M3 vs M1 answer eq >= 0.94) | yes | {"answer_eq": 1.0, "token_eq": 0.88, "n": 50} |
| C2 rollback (TIME, RB vs M1 answer eq >= 0.94) | yes | {"answer_eq": 0.99, "token_eq": 0.885, "n": 200} |
| C3 verifier alignment (V3 self >= 0.98) | yes | {"mean": 1.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]} |
| C4 mismatch position (TIME, m == first diff >= 0.90) | yes | {"equal": 0.995, "unequal": [{"i": 182, "m": 23, "first_diff": 18}]} |
| C5 acceleration correctness (if used) | yes | {"answer_eq_rate": 0.98, "n": 50, "token_eq_rate": 0.92, "used": true, "reason": "C5 answer equality 0.980 (need >= 0.95), small accel 5.97 vs eager 10.67 ms/token"} |
| C6 data (GSM8K test never loaded, DEV==ref, disjoint, gold 100%, y01<=D) | yes | {"data": {"train_rows": 7473, "dev_eq_reference_pool": true, "disjoint": true, "sizes": [300, 500, 500], "gold_parse_fail": 0, "test_split_loaded": false, "loader": "vte.load_split asserts split != 'test'; the only call is split='train'"}, "y01<=D": true} |
| C7 online V4 (first 20 TEST, same decision >= 0.95) | yes | {"same_decision": 1.0, "max_abs_V4_diff": 0.00035346793983900837, "n": 20} |
| C8 template prefix property (string prefix + judge-suffix ids on DEV; token equality reported) | yes | {"n": 20, "string_prefix": 1.0, "suffix_ids_equal": 1.0, "token_equal": 1.0, "token_mismatch_q": [], "answer_trimmed_by_template": 0.0} |
| C11 prediction file hashed before the first TEST timing | yes | {"hash_recorded": "64613c3c1f2979987de95484a2df18af9079a93b8fa3168ea79d6fefa100ffe0", "hash_now": "64613c3c1f2979987de95484a2df18af9079a93b8fa3168ea79d6fefa100ffe0", "hashed_at": "2026-11-12 16:02:02", "first_TEST_timing": "2026-11-12 16:14:43"} |
| noise floor (large batch-1 vs batched, DEV[0:20], report only) | yes | {"answer_eq": 1.0, "n": 20} |
| determinism A4 vs A3 (report only) | yes | {"ia_equal": 1.0, "m_equal": 1.0} |
| consistency analysis vs GPU run (scorers, t_hat, scores) | yes | {"scorer_equal_gpu_run": true, "t_hat_equal_gpu_run": true, "test_scores_equal_gpu_run": true, "router_test_scores_equal_gpu_run": true} |
INVALID (any of C1–C8 failed): False 

## 3. Stage 0
| model | eager ms/token | final ms/token | acceleration |
|---|---|---|---|
| meta-llama/Llama-3.2-1B-Instruct | 10.67 | 5.97 | StaticCache + CUDA graph single-token step (both models) |
| meta-llama/Llama-3.1-8B-Instruct | 24.67 | 26.83 | StaticCache + CUDA graph single-token step (both models) |
Choice reason: C5 answer equality 0.980 (need >= 0.95), small accel 5.97 vs eager 10.67 ms/token. dtype float16. T_s/T_l 0.198, T_v/T_l 0.021, T_sd/T_l 0.475; K* = 8 (DEV means: K=3: 3612 ms, K=5: 3209 ms, K=8: 3043 ms)

## 4. Descriptives
| set | n | acc small | acc large | P(D=0) | 00/01/10/11 | trunc s/l | parse-fail s/l | mean len s/l | V5 'neither' | self 'neither' |
|---|---|---|---|---|---|---|---|---|---|---|
| DEV | 300 | 0.597 | 0.937 | 0.590 | 0.050/0.353/0.013/0.583 | 0.003/0.003 | 0.000/0.000 | 200.8/239.8 | 0.000 | 0.000 |
| CAL | 500 | 0.600 | 0.932 | 0.592 | 0.048/0.352/0.020/0.580 | 0.010/0.010 | 0.000/0.000 | 210.5/244.2 | 0.000 | 0.000 |
| TEST | 500 | 0.596 | 0.920 | 0.576 | 0.054/0.350/0.026/0.570 | 0.014/0.008 | 0.000/0.000 | 214.4/243.1 | 0.000 | 0.000 |

## 5. Signal table (A-S), TEST
| score | AUROC [CI] | VtE − score [CI] | accept @ε=0.05 | ratio to oracle | batch-1 cost ms (÷T_l) on TIME |
|---|---|---|---|---|---|
| VtE | 0.876 [0.843, 0.908] | — | 0.366 | 0.604 | 141 (0.021) |
| V5 | 0.802 [0.762, 0.841] | 0.074 [0.044, 0.108] | 0.250 | 0.412 | 141 (0.021) |
| Small-combined | 0.813 [0.772, 0.850] | 0.062 [0.025, 0.100] | 0.244 | 0.402 | 24 (0.004) |
| Small self-verify | 0.433 [0.384, 0.486] | 0.443 [0.382, 0.507] | 0.120 | 0.198 | 23 (0.003) |
| Small SC-5 | 0.876 [0.841, 0.908] | 0.000 [-0.038, 0.038] | 0.262 | 0.432 | 3444 (0.520) |
| Large short answer | 0.587 [0.563, 0.613] | 0.289 [0.249, 0.328] | 0.124 | 0.205 | 235 (0.036) |
| Large prefill router | 0.560 [0.511, 0.611] | 0.316 [0.259, 0.370] | 0.084 | 0.139 | 49 (0.007) |
Oracle accept rate min(1, P(D=0)/(1−ε)) on TEST: 0.606. Single features: V1 0.833, V2 0.807, V3 0.777, V4 0.848, V5 0.802, V6 0.768, S1 0.708, S2 0.713, S3 0.725, S4 0.578, S5 0.700, S6 0.676

## 6. Guarantee (A-G)
| ε | t_hat (CAL n=500) | accept | risk | accuracy | drop (pt) |
|---|---|---|---|---|---|
| 0.03 | 0.910 | 0.136 | 0.012 | 0.912 | 0.80 |
| 0.05 | 0.808 | 0.366 | 0.034 | 0.898 | 2.20 |
| 0.1 | 0.656 | 0.558 | 0.086 | 0.870 | 5.00 |

Re-split test (SPEC 2.6; the only guarantee test used in decisions):
| n_cal | ε | violation rate | mean risk | mean accept |
|---|---|---|---|---|
| 100 | 0.03 | 0.041 | 0.009 | 0.085 |
| 100 | 0.05 | 0.033 | 0.019 | 0.179 |
| 100 | 0.1 | 0.050 | 0.057 | 0.440 |
| 300 | 0.03 | 0.067 | 0.016 | 0.160 |
| 300 | 0.05 | 0.082 | 0.033 | 0.312 |
| 300 | 0.1 | 0.092 | 0.075 | 0.515 |
Footnote (not used in any decision): fixed-TEST subset simulation violation rates: n_cal 100 ε 0.03: 0.018, n_cal 100 ε 0.05: 0.015, n_cal 100 ε 0.1: 0.038, n_cal 300 ε 0.03: 0.006, n_cal 300 ε 0.05: 0.005, n_cal 300 ε 0.1: 0.015

## 7. Latency and accuracy on TIME
| method | setting | accuracy | drop vs M1 (pt) | latency ratio [95% CI] | mean ms |
|---|---|---|---|---|---|
| M1 | large greedy | 0.930 | 0.00 | 1.000 [1.000, 1.000] | 6626 |
| M2 | small greedy | 0.555 | 37.50 | 0.209 [0.192, 0.228] | 1387 |
| M3 | SD K*=8 | 0.925 | 0.50 | 0.475 [0.467, 0.483] | 3146 |
| M4 | t_hat=0.808 | 0.890 | 4.00 | 0.963 [0.900, 1.025] | 6381 |
| M5 | t_hat=0.808 | 0.885 | 4.50 | 0.581 [0.547, 0.618] | 3848 |
| M6 | t_hat=0.808 | 0.890 | 4.00 | 0.561 [0.529, 0.596] | 3718 |
| M6 e2e | true end-to-end, t_hat=0.808 | 0.890 | 4.00 | 0.562 [0.530, 0.597] | 3723 |
| M7@0.1 | alpha=0.1 | 0.940 | -1.00 | 0.467 [0.455, 0.478] | 3091 |
| M7@0.2 | alpha=0.2 | 0.960 | -3.00 | 0.446 [0.428, 0.462] | 2953 |
| M7@0.3 | alpha=0.3 | 0.940 | -1.00 | 0.431 [0.413, 0.451] | 2857 |
| M7@0.5 | alpha=0.5 | 0.920 | 1.00 | 0.412 [0.398, 0.426] | 2728 |
| M8@0.05 | alpha=0.05 | 0.795 | 13.50 | 0.384 [0.363, 0.405] | 2547 |
| M8@0.1 | alpha=0.1 | 0.780 | 15.00 | 0.378 [0.356, 0.403] | 2507 |
| M8@0.2 | alpha=0.2 | 0.715 | 21.50 | 0.352 [0.333, 0.373] | 2334 |
| M8@0.3 | alpha=0.3 | 0.695 | 23.50 | 0.358 [0.332, 0.388] | 2373 |
M5 − M3 0.106 [0.071, 0.141]; M6 − M3 0.086 [0.053, 0.120]; path-cost vs end-to-end M6 -0.1%.
| t (CAL quantile) | accept | M4 acc / ratio | M5 acc / ratio | M6 acc / ratio |
|---|---|---|---|---|
| 0.986 | 0.000 | 0.930 / 1.231 | 0.925 / 0.706 | 0.930 / 0.676 |
| 0.962 | 0.030 | 0.925 / 1.210 | 0.920 / 0.696 | 0.925 / 0.667 |
| 0.934 | 0.095 | 0.910 / 1.159 | 0.905 / 0.673 | 0.910 / 0.646 |
| 0.908 | 0.135 | 0.910 / 1.127 | 0.905 / 0.658 | 0.910 / 0.633 |
| 0.873 | 0.210 | 0.905 / 1.062 | 0.900 / 0.628 | 0.905 / 0.605 |
| 0.841 | 0.270 | 0.895 / 1.011 | 0.890 / 0.604 | 0.895 / 0.582 |
| 0.817 | 0.310 | 0.890 / 0.976 | 0.885 / 0.587 | 0.890 / 0.567 |
| 0.788 | 0.360 | 0.890 / 0.928 | 0.885 / 0.565 | 0.890 / 0.547 |
| 0.761 | 0.390 | 0.890 / 0.900 | 0.885 / 0.552 | 0.890 / 0.535 |
| 0.722 | 0.440 | 0.875 / 0.845 | 0.870 / 0.527 | 0.875 / 0.511 |
| 0.681 | 0.510 | 0.865 / 0.774 | 0.860 / 0.492 | 0.865 / 0.479 |
| 0.634 | 0.570 | 0.855 / 0.711 | 0.850 / 0.462 | 0.855 / 0.451 |
| 0.562 | 0.620 | 0.845 / 0.662 | 0.840 / 0.439 | 0.840 / 0.429 |
| 0.487 | 0.670 | 0.815 / 0.606 | 0.810 / 0.412 | 0.810 / 0.404 |
| 0.425 | 0.710 | 0.790 / 0.566 | 0.785 / 0.392 | 0.790 / 0.384 |
| 0.352 | 0.730 | 0.775 / 0.545 | 0.770 / 0.381 | 0.775 / 0.374 |
| 0.267 | 0.790 | 0.730 / 0.456 | 0.725 / 0.339 | 0.730 / 0.333 |
| 0.192 | 0.830 | 0.705 / 0.417 | 0.700 / 0.321 | 0.705 / 0.316 |
| 0.143 | 0.895 | 0.655 / 0.347 | 0.650 / 0.288 | 0.655 / 0.285 |
| 0.084 | 0.940 | 0.615 / 0.293 | 0.610 / 0.261 | 0.615 / 0.260 |
| 0.004 | 1.000 | 0.555 / 0.231 | 0.555 / 0.231 | 0.555 / 0.231 |

## 8. Regime on GPU (A-R)
| method | predicted ratio (DEV[0:50]) | observed ratio (TIME) | abs diff |
|---|---|---|---|
| M3 | 0.471 | 0.475 | 0.004 |
| M5 | 0.555 | 0.581 | 0.025 |
| M6 | 0.529 | 0.561 | 0.032 |
Winner M5 vs M3: predicted M3, observed M3; M6 vs M3: predicted M3, observed M3.
Oracle bound (prediction): front cost 1283 ms vs max saving 1708 ms (a_oracle 0.623) → cascade cannot beat SD even with a perfect verifier: False. Observed on TIME: front 1528 ms vs max saving 1756 ms.
κ predicted 0.750, observed on TIME 0.808; accept rate CAL 0.322, TIME 0.325.

## 9. Micro-benchmark and r_GPU(B) (report only)
- small: decode step ms (ctx 512) by batch {'1': 9.929724503308535, '2': 10.983345498971175, '4': 10.055692502646707, '8': 10.101983505592216, '16': 13.041137004620396}; r_GPU(B) {"1": 169.42, "2": 187.4, "4": 171.57, "8": 172.36, "16": 222.51}; per-token same batch {"1": 169.42, "4": 53.4, "8": 28.03}
  block forward ms (ctx 256, BxL): {"1x1": 9.92, "1x2": 10.93, "1x4": 11.73, "1x8": 11.13, "1x16": 11.09, "1x32": 10.49, "1x64": 10.64, "1x128": 11.45, "1x256": 15.0, "1x512": 27.56, "4x1": 10.08, "4x2": 10.61, "4x4": 10.59, "4x8": 10.7, "4x16": 10.58, "4x32": 10.7, "4x64": 15.07, "4x128": 27.28, "4x256": 48.21, "4x512": 94.07, "8x1": 11.01, "8x2": 10.62, "8x4": 10.56, "8x8": 10.72, "8x16": 11.13, "8x32": 15.64, "8x64": 27.83, "8x128": 48.33, "8x256": 92.27, "8x512": 178.47}
- large: decode step ms (ctx 512) by batch {'1': 25.655584504420403, '2': 27.2183170018252, '4': 30.207180003344547, '8': 37.95518849801738, '16': 51.01404449669644}; r_GPU(B) {"1": 77.94, "2": 82.69, "4": 91.77, "8": 115.31, "16": 154.98}; per-token same batch {"1": 77.94, "4": 26.89, "8": 17.09}
  block forward ms (ctx 256, BxL): {"1x1": 25.0, "1x2": 25.73, "1x4": 25.78, "1x8": 26.25, "1x16": 26.78, "1x32": 29.58, "1x64": 30.59, "1x128": 48.51, "1x256": 84.26, "1x512": 150.87, "4x1": 27.61, "4x2": 28.54, "4x4": 29.3, "4x8": 32.08, "4x16": 33.02, "4x32": 50.67, "4x64": 85.48, "4x128": 148.88, "4x256": 287.54, "4x512": 575.01, "8x1": 31.49, "8x2": 32.59, "8x4": 35.69, "8x8": 36.86, "8x16": 54.38, "8x32": 88.92, "8x64": 150.88, "8x128": 287.87, "8x256": 568.4, "8x512": 1073.13}

## 10. Cross-family table (A-X): Qwen v7 vs Llama
| item | Qwen 0.5B→7B (v7) | Llama 1B→8B (this run) |
|---|---|---|
| AUROC VtE | 0.925 | 0.876 |
| AUROC Small-combined | 0.844 | 0.813 |
| AUROC V5 | 0.929 | 0.802 |
| T_s/T_l | 0.192 | 0.198 |
| T_v/T_l | 0.021 | 0.021 |
| T_sd/T_l | 0.396 | 0.475 |
| M5 ratio | 0.453 | 0.581 |
| M6 ratio | 0.446 | 0.561 |
| P(D=0) TEST | 0.564 | 0.576 |

## 11. Deviations, bug fixes, environment
Deviations: see preregistration/v8_1/SPEC_DEVIATIONS.md.
GPU NVIDIA GeForce RTX 3090, driver 550.142, CUDA 12.6, torch 2.11.0+cu126, transformers 4.51.3, dtype float16, acceleration StaticCache + CUDA graph single-token step (both models). Peak VRAM GB per stage: {'A0': 18.13, 'A1': 17.849, 'A2_gen_small': 19.02, 'A2_gen_large': 20.006, 'A2': 20.412, 'A3': 20.492, 'A4_M3': 17.533, 'A4_RB': 17.999, 'A4_M7@0.1': 17.533, 'A4_M7@0.2': 17.533, 'A4_M7@0.3': 17.533, 'A4_M7@0.5': 17.533, 'A4_M8@0.05': 17.533, 'A4_M8@0.1': 17.533, 'A4_M8@0.2': 17.533, 'A4_M8@0.3': 17.533, 'A4_M6': 17.999, 'A4_SC5': 17.731, 'A4': 17.503, 'A5': 19.215}. GPU stage hours: A0 0.11, A1 0.06, A2 0.97, A3 1.39, A4 2.04, A5 0.03; total 4.59 h.
