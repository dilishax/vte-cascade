# DECISION v8.2 — 2026-11-16

Code SHA-256 `d6e812878309f439178ab8df07672c8651d82f4aab26ceb3dd3044266ec71e62` · SPEC.md SHA-256 `8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7`

## Verdict: **ADOPT-8.2**

SPEC 9.3 row: ADOPT-8.2 | K-R PASS and K-G PASS | the paper is written on v8.1 + v8.2; K-S and K-A results are reported whatever they are

## Hypotheses

| hypothesis | role | result | key numbers |
|---|---|---|---|
| K-R regime on code | verdict | PASS | scorable ['L1', 'L2', 'L5']; sign correct ['L1', 'L2', 'L5']; |pred - obs| <= 0.10 in 2 of 3 |
| K-G guarantee on code | verdict | PASS | 17 of 18 cells <= 0.13; max 0.134 |
| K-R0 a-priori regime | reported | - | L1: correct, L2: too close, L5: correct |
| K-S signal on code | reported | PASS | point > 0 in 3 of 3; CI > 0 in 1 of 3 |
| K-A V5 vs AutoMix (v8.1 settings) | reported | PASS | V5 > P10 in 15 of 15 |

## What the results mean (SPEC 9.2, verbatim)

- K-R PASS → Claim 3 extends to a new task type; the regime model is the paper's main contribution.
- K-R0 → reported as evidence of how far the model predicts with no large-model data; never used to rescue K-R.

## Validity

| check | ok |
|---|---|
| V1 data | yes |
| D4 server vs this machine, small programs (report) | yes |
| V2 execution | yes |
| V3 non-determinism (report) | yes |
| V4 logprob availability | yes |
| V5 prediction files | yes |
| V6 spend | yes |
| V7 separation | yes |
| C9 determinism (report) | yes |
| consistency (t_hat vs prediction file) | yes |

INVALID: False; failed: none

## Prediction files and registration

| item | SHA-256 | hashed / recorded | before first call |
|---|---|---|---|
| predictions_code_apriori.json | 68b015303ec3644b61a4b302141fcced277ab50a8cbfca8e968ab3933c80932d | 2026-11-16 11:44:43 | True |
| predictions_code.json | 07f0d7ebba530f752e4b5ee961f3151881158b1765a7fbcceae389b9ba6e6d75 | 2026-11-16 12:07:32 | True |
| registration of the prediction files | OTS-predictions-2026-11-16 | 2026-11-16 12:16:14 | True |

- SPEC registration (SPEC_FROZEN.txt): spec_sha256=8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7; code_sha256=1bbf1d3469758a2b47ed780b79d6ab8a8204f61b34d51655cd758ac9c5e25c40; frozen_at=2026-11-14 18:30:17; spec_registration=OpenTimestamps SPEC.md.ots, sha256 8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7
- First K-DEVCAL call: 2026-11-16 11:45:53; first K-TEST call: 2026-11-16 12:16:18

## Spend and GPU hours

- API: total 0.4929 USD (MAX_USD 15.0); per model meta-llama/llama-3.3-70b-instruct 0.1169, qwen/qwen3-next-80b-a3b-instruct 0.2071, qwen/qwen3-235b-a22b-2507 0.1688
- GPU K1 (code): 7.67 h
- GPU AM1 (AutoMix on v8.1 answers): 9.18 h
