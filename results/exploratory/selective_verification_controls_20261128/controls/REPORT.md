# Selective verification controls — 2026-11-28

The unchanged replay reproduced exactly: 6/15 passing settings and all three routes in 1/30 passing held-out folds. New controls use only the same saved DEV questions and outer folds. All costs below are modeled list-price/local-rental USD, not live measurements.

Each cell is cost as % of direct teacher / disagreement risk %. Positive savings favor full selective verification. Intervals are paired 95% question-ID bootstrap intervals. A comparable result requires both 90% risk upper bounds ≤5% and the paired upper bound on additional full-method risk ≤1 percentage point.

| Dataset | Teacher | Full cost/risk | Selected simpler cost/risk | No verification cost/risk | Saving vs simpler [95% CI], pp | Comparable / passes cost screen |
|---|---|---:|---:|---:|---:|---|
| gsm8k | meta-llama/llama-3.3-70b-instruct | 73.32 / 1.33 | 72.96 / 1.33 | 82.48 / 0.67 | -0.36 [-0.39, -0.34] | True / False |
| gsm8k | meta-llama/llama-4-maverick | 66.58 / 0.67 | 66.34 / 0.67 | 80.97 / 0.67 | -0.24 [-0.25, -0.23] | True / False |
| gsm8k | qwen/qwen3-235b-a22b-2507 | 78.11 / 0.67 | 77.88 / 0.67 | 100.24 / 0.00 | -0.24 [-0.27, -0.21] | True / False |
| gsm8k | qwen/qwen3-32b | 69.94 / 1.67 | 69.61 / 1.67 | 83.62 / 0.67 | -0.33 [-0.37, -0.30] | True / False |
| gsm8k | qwen/qwen3-next-80b-a3b-instruct | 72.01 / 1.00 | 71.86 / 1.00 | 100.18 / 0.00 | -0.15 [-0.17, -0.13] | True / False |
| math | meta-llama/llama-3.3-70b-instruct | 99.42 / 0.67 | 99.22 / 0.67 | 99.42 / 0.67 | -0.20 [-0.22, -0.18] | True / False |
| math | meta-llama/llama-4-maverick | 85.70 / 3.67 | 87.23 / 3.33 | 88.24 / 3.00 | +1.53 [+0.43, +2.78] | False / False |
| math | qwen/qwen3-235b-a22b-2507 | 94.35 / 1.67 | 94.31 / 1.67 | 95.65 / 1.33 | -0.03 [-0.04, -0.03] | True / False |
| math | qwen/qwen3-32b | 98.03 / 1.33 | 97.87 / 1.33 | 98.03 / 1.33 | -0.16 [-0.18, -0.14] | True / False |
| math | qwen/qwen3-next-80b-a3b-instruct | 87.95 / 2.33 | 88.40 / 2.33 | 93.57 / 1.33 | +0.45 [+0.12, +0.93] | True / True |
| triviaqa | meta-llama/llama-3.3-70b-instruct | 99.32 / 0.67 | 99.30 / 0.00 | 99.32 / 0.67 | -0.02 [-1.52, +1.82] | False / False |
| triviaqa | meta-llama/llama-4-maverick | 99.36 / 0.67 | 99.75 / 0.00 | 99.36 / 0.67 | +0.40 [-1.04, +2.13] | False / False |
| triviaqa | qwen/qwen3-235b-a22b-2507 | 101.06 / 0.33 | 99.33 / 0.33 | 101.06 / 0.33 | -1.73 [-2.22, -0.96] | True / False |
| triviaqa | qwen/qwen3-32b | 102.46 / 0.67 | 100.12 / 0.33 | 102.46 / 0.67 | -2.34 [-3.46, -0.91] | True / False |
| triviaqa | qwen/qwen3-next-80b-a3b-instruct | 100.18 / 1.33 | 99.25 / 1.00 | 100.93 / 1.00 | -0.94 [-2.08, +0.22] | True / False |

Full beats the training-selected simpler family under the prespecified screen in 1/15 settings. 0 settings qualify for fresh confirmation under the plan.

In all five GSM8K settings, the selected simpler policy has the same route counts and disagreement risk as full, at 0.15–0.36 percentage points lower cost relative to direct teacher. Its fold choices include direct teacher, direct draft, P4, VtE, and verification with no direct-draft route. Choosing the simpler implementation avoids unnecessary router work in constant-teacher/draft or always-verify folds. These results support better policy selection, with no added GSM8K benefit from the full three-route method.

The exception is MATH with qwen/qwen3-next-80b-a3b-instruct: full saves 0.45 percentage points versus the selected simpler family (95% interval 0.12 to 0.93), at the same observed 2.33% disagreement risk. This passes the adjusted cost/comparability comparison against simpler, but fails comparability against no verification under the prespecified 1-percentage-point noninferiority margin. It is a small exploratory signal, not a passing confirmation candidate. MATH/Maverick has a positive cost interval but fails the fidelity comparison. No other setting passes against simpler.

The original 6/15 result compared selection over a larger policy family against fixed P4 and always-verify VtE families. The controlled comparison determines whether those gains require the full three-route method. Verification can still help relative to P4 alone even when a simpler verification policy matches full. That is evidence about verification versus no verification, not evidence that selective three-route verification adds value beyond simpler policy selection.

A fresh GSM8K confirmation of the full selective-verification method is not justified by this screen. Stop this modification at the offline report.

All 15 settings, including failures, are retained. `method_metrics.csv` reports all nine methods, observed fidelity, 90% risk bounds, accuracy loss and route counts. `contrasts.csv` gives all six paired cost/risk contrasts per setting, absolute USD and normalized intervals, comparability failures and multiplicity screens. `results.json` records all fitted/tuning/held-out IDs, chosen thresholds, infeasible candidates, fallbacks, parsing audits, hashes and checks. `heldout.jsonl` records every per-question decision and cost.

Route counts below are direct draft / verification / direct teacher (each row totals 300). They describe initial routing; verifier rejection additionally escalates to teacher. Final acceptance/escalation counts are in method_metrics.csv.

| Dataset | Teacher | Full routes | Selected simpler routes |
|---|---|---:|---:|
| gsm8k | meta-llama/llama-3.3-70b-instruct | 60 / 120 / 120 | 60 / 120 / 120 |
| gsm8k | meta-llama/llama-4-maverick | 60 / 120 / 120 | 60 / 120 / 120 |
| gsm8k | qwen/qwen3-235b-a22b-2507 | 0 / 120 / 180 | 0 / 120 / 180 |
| gsm8k | qwen/qwen3-32b | 60 / 179 / 61 | 60 / 179 / 61 |
| gsm8k | qwen/qwen3-next-80b-a3b-instruct | 0 / 115 / 185 | 0 / 115 / 185 |
| math | meta-llama/llama-3.3-70b-instruct | 11 / 0 / 289 | 11 / 0 / 289 |
| math | meta-llama/llama-4-maverick | 58 / 50 / 192 | 58 / 33 / 209 |
| math | qwen/qwen3-235b-a22b-2507 | 26 / 60 / 214 | 26 / 60 / 214 |
| math | qwen/qwen3-32b | 25 / 0 / 275 | 25 / 0 / 275 |
| math | qwen/qwen3-next-80b-a3b-instruct | 43 / 82 / 175 | 28 / 97 / 175 |
| triviaqa | meta-llama/llama-3.3-70b-instruct | 9 / 0 / 291 | 4 / 0 / 296 |
| triviaqa | meta-llama/llama-4-maverick | 7 / 0 / 293 | 2 / 0 / 298 |
| triviaqa | qwen/qwen3-235b-a22b-2507 | 8 / 0 / 292 | 7 / 0 / 293 |
| triviaqa | qwen/qwen3-32b | 5 / 0 / 295 | 2 / 0 / 298 |
| triviaqa | qwen/qwen3-next-80b-a3b-instruct | 9 / 17 / 274 | 8 / 0 / 292 |

The standalone draft comparator is conditional on tuning feasibility: when infeasible it explicitly falls back to teacher. Read its fold fallback flags rather than interpreting it as unconditional draft performance. All other families retain their own reject-all fallback and its executed-stage costs.

Limits: DEV was previously inspected; this is retrospective exploration. Confidence intervals condition on the fitted folds and do not include retraining uncertainty. Teachers share questions and are not independent replications. No claim of post-selection risk certification is made. The simpler family is prespecified and finite, not every possible simple policy. Local costs reuse batch timing constants and omit extra CPU routing/setup, changed batching, and live endpoint behavior. The original full family pays router cost even on direct-teacher decisions; the constant teacher comparator correctly avoids that overhead. Missing cache identities cause a hard failure; missing verifier scores reject; parse failures count as disagreement. No questions were excluded.

Reproduce from repository root (choose a fresh output directory; existing outputs are never overwritten):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python results/exploratory/selective_verification_controls_20261128/run.py --out /tmp/selective-controls-reproduction
```

The command reruns the unchanged legacy replay first, requires exact agreement with the original saved JSON, then runs controls. See ../ANALYSIS_PLAN.md for the pre-outcome plan. Focused pytest results are in CHECKS.md.
