# DECISION — pilot v8.1 — 2026-11-14

Full run. Part A sizes 300/500/500; Part C settings 15. code sha256 f763c242ef8c1731.. (A: f763c242ef8c1731..), SPEC.md sha256 341113e6d47bd050.. Produced by `vte_cascade.analysis.verdict` from results_A.json and results_C.json.

## Verdict: CONTINUE
H1, H2, H3a and H4 passed (SPEC 9.3). Next (SPEC 9.3): phase 2 (MMLU-Pro + second GPU pair), paper with Claims 1–3.

| hypothesis | PASS/FAIL | key numbers |
|---|---|---|
| H1 signal | PASS | Part A: VtE − Small-combined 0.062 [0.025, 0.100]; Part C: point > 0 in 12/12, CI > 0 in 8/12 |
| H2 guarantee | PASS | share of 96 cells ≤ 0.13: 1.000 (need ≥ 0.90); max cell 0.098 (need ≤ 0.20); C10-excluded: [] |
| H3a pays (L1) | PASS | P2/P1 cost ratio [CI] per dataset: gsm8k: 0.347 [0.324, 0.374]; math: 0.804 [0.752, 0.847]; triviaqa: 1.658 [1.628, 1.689]; datasets passing: 2/3 |
| H3b competitive (L1) | PASS | frontier membership: gsm8k: P2 True, P8 False, cheapest rival P4; math: P2 True, P8 False, cheapest rival P6; triviaqa: P2 True, P8 False, cheapest rival P6 |
| H4 regime | PASS | in-sample 11/11 scorable correct (evaluable True); L5 sign errors 0 of 3 scorable (3/3 settings present); GPU winner correct: True |

H3a fails for L1 AND L2 on all datasets: False. H3b: strong.

## Validity
INVALID flags: Part A (C1–C8) False ; Part C (C6', C11, > 3 settings failing C10) False.
Failed checks: none.
Prediction hashes: predictions_A 64613c3c1f297998.. hashed 2026-11-12 16:02:02 vs first TEST timing 2026-11-12 16:14:43; predictions_C 714bfa7b79776592.. hashed 2026-11-13 16:24:03 vs first TEST call 2026-11-13 16:24:14; predictions_C_L5 32586f9279c44572.. hashed 2026-11-13 21:39:24 vs first TEST call 2026-11-13 21:39:31.
L5: ["L5_CHOSEN qwen/qwen3-next-80b-a3b-instruct index 1 of 5 = int('714bfa7b', 16) mod 5 from predictions_C sha256 2026-11-13 20:50:36"].

## Spend and GPU time
API USD per model: {"meta-llama/llama-3.3-70b-instruct": 1.3781, "qwen/qwen3-32b": 1.114, "qwen/qwen3-next-80b-a3b-instruct": 3.0112, "qwen/qwen3-235b-a22b-2507": 2.5275, "meta-llama/llama-4-maverick": 2.4706}; total 10.5014 (MAX_USD 30.0).
GPU hours per stage: Part A A0 0.11 h, A1 0.06 h, A2 0.97 h, A3 1.39 h, A4 2.04 h, A5 0.03 h; Part C C1_gsm8k 2.57 h, C1_math 7.65 h, C1_triviaqa 0.10 h.

## What this verdict means for the paper (SPEC 9.2 lines that apply)
- All hypotheses passed; no SPEC 9.2 failure line applies.
