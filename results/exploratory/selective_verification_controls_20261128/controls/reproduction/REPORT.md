# Exploratory Study 2 DEV results

Each policy cell shows cost as % of direct teacher, verification rate %, and fidelity risk %. Paired differences are percentage points of direct-teacher cost with question-bootstrap 95% intervals. Positive differences favor selective verification.

| Dataset | Teacher | Selective cost / verify / risk | P4 cost / verify / risk | VtE cost / verify / risk | Saving vs P4 [95% CI] | Saving vs VtE [95% CI] | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| gsm8k | meta-llama/llama-3.3-70b-instruct | 73.3 / 40.0 / 1.33 | 82.5 / 0.0 / 0.67 | 111.0 / 100.0 / 1.33 | +9.17 [+6.33, +11.94] | +37.71 [+34.03, +41.39] | Clears screen |
| gsm8k | meta-llama/llama-4-maverick | 66.6 / 40.0 / 0.67 | 81.0 / 0.0 / 0.67 | 97.2 / 100.0 / 0.67 | +14.39 [+11.43, +17.45] | +30.63 [+27.57, +33.56] | Clears screen |
| gsm8k | qwen/qwen3-235b-a22b-2507 | 78.1 / 40.0 / 0.67 | 100.2 / 0.0 / 0.00 | 94.0 / 100.0 / 0.67 | +22.12 [+16.82, +28.15] | +15.86 [+13.76, +18.14] | Clears screen |
| gsm8k | qwen/qwen3-32b | 69.9 / 59.7 / 1.67 | 83.6 / 0.0 / 0.67 | 92.1 / 100.0 / 1.33 | +13.68 [+9.91, +17.33] | +22.11 [+18.61, +25.68] | Clears screen |
| gsm8k | qwen/qwen3-next-80b-a3b-instruct | 72.0 / 38.3 / 1.00 | 100.2 / 0.0 / 0.00 | 100.0 / 100.0 / 0.67 | +28.18 [+22.38, +34.48] | +27.96 [+22.76, +33.97] | Clears screen |
| math | meta-llama/llama-3.3-70b-instruct | 99.4 / 0.0 / 0.67 | 99.4 / 0.0 / 0.67 | 168.8 / 100.0 / 1.67 | +0.00 [+0.00, +0.00] | +69.35 [+63.78, +75.24] | Inconclusive |
| math | meta-llama/llama-4-maverick | 85.7 / 16.7 / 3.67 | 88.2 / 0.0 / 3.00 | 153.0 / 100.0 / 0.00 | +2.54 [+0.97, +4.22] | +67.26 [+62.66, +72.32] | Inconclusive |
| math | qwen/qwen3-235b-a22b-2507 | 94.3 / 20.0 / 1.67 | 95.6 / 0.0 / 1.33 | 115.0 / 100.0 / 0.33 | +1.30 [+0.21, +2.62] | +20.70 [+16.85, +25.20] | Inconclusive |
| math | qwen/qwen3-32b | 98.0 / 0.0 / 1.33 | 98.0 / 0.0 / 1.33 | 144.4 / 100.0 / 0.67 | +0.00 [+0.00, +0.00] | +46.40 [+41.61, +51.49] | Inconclusive |
| math | qwen/qwen3-next-80b-a3b-instruct | 87.9 / 27.3 / 2.33 | 93.6 / 0.0 / 1.33 | 108.6 / 100.0 / 0.33 | +5.62 [+2.96, +8.99] | +20.68 [+16.94, +25.04] | Clears screen |
| triviaqa | meta-llama/llama-3.3-70b-instruct | 99.3 / 0.0 / 0.67 | 99.3 / 0.0 / 0.67 | 221.6 / 100.0 / 0.00 | +0.00 [+0.00, +0.00] | +122.27 [+120.39, +124.44] | Inconclusive |
| triviaqa | meta-llama/llama-4-maverick | 99.4 / 0.0 / 0.67 | 99.4 / 0.0 / 0.67 | 221.8 / 100.0 / 0.00 | +0.00 [+0.00, +0.00] | +122.47 [+118.45, +126.06] | Inconclusive |
| triviaqa | qwen/qwen3-235b-a22b-2507 | 101.1 / 0.0 / 0.33 | 101.1 / 0.0 / 0.33 | 199.8 / 100.0 / 0.00 | +0.00 [+0.00, +0.00] | +98.77 [+96.88, +100.84] | Inconclusive |
| triviaqa | qwen/qwen3-32b | 102.5 / 0.0 / 0.67 | 102.5 / 0.0 / 0.67 | 226.6 / 100.0 / 0.00 | +0.00 [+0.00, +0.00] | +124.15 [+122.32, +126.15] | Inconclusive |
| triviaqa | qwen/qwen3-next-80b-a3b-instruct | 100.2 / 5.7 / 1.33 | 100.9 / 0.0 / 1.00 | 174.7 / 100.0 / 0.00 | +0.75 [-0.23, +1.67] | +74.47 [+71.92, +77.14] | Inconclusive |

Screen passed in 6 of 15 settings. Consider fresh confirmation for the listed setting(s).

Zero-width checks passed on every held-out row at each of 7 thresholds. The JSON includes all metric intervals, fidelity bounds, fold choices, and input hashes. See DESIGN.md for the replay assumptions and inference limits.

All three routes were used in 1 of 30 held-out folds among the passing settings. The screen applies to a threshold-selection procedure that can omit routes.

Run from the repository root with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=src .venv/bin/python results/exploratory/p4_selective_verification_dev_20261128/run.py`.
