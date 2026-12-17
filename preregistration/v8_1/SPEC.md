# SPEC v8.1 — Paper experiments, phase 1 (decision experiment) — 2026-11-12

Authority file. It REPLACES `pilot_v8/SPEC.md` (v8 was never run; do not use it). Read it fully before writing
code, together with `CLAUDE.md` (working rules), `RESULTS_TEMPLATE.md`, `../pilot_v7/SPEC.md` (definitions
reused here unless this file says otherwise), `../pilot_v7/code/` (tested implementation to reuse) and
`../pilot_v7/out/results.md`.

This file is FROZEN once the first non-smoke run of a part starts. Never change a rule in Section 9 after
seeing any non-smoke data. If something cannot be done as written, choose the closest option that is identical
for all methods, write it to `SPEC_DEVIATIONS.md` (what, why, what instead) and continue.

This document says WHAT to do and HOW it must behave. It deliberately contains no code.

===================================================================================================
## 0. Why this experiment exists and what it decides

Pilot v7 (RTX 3090, Qwen2.5 0.5B → 7B, GSM8K) showed:
- the one-pass verifier of the large model separates "small answer = large answer" well (AUROC 0.925 vs 0.844
  for small-only scores);
- the label-free LTT guarantee held (re-split violation 0.032–0.093, all ≤ δ = 0.10);
- on a GPU at batch 1 the cascade is SLOWER than lossless speculative decoding (0.446 vs 0.396 of 7B time),
  and even an oracle verifier would lose (fixed cost 0.218 > maximum saving 0.181).

An independent review (2026-11-12) found four weaknesses that this experiment fixes:
1. the cost formula of v8 is an accounting identity; checking it DEV→TEST only checks sampling stability;
2. no rivals of comparable cost (small self-consistency, small self-verification, large short answer,
   large prefill router);
3. one dataset family (maths) and one model family;
4. the fixed-TEST violation at ε = 0.10 in v7 is sampling noise, not distribution shift; only the re-split
   test is a valid check of the guarantee.

The paper's three candidate claims:
- **Claim 1 (method, signal):** one verification pass of the large model predicts agreement with the large
  model better than small-only scores of the same cost, across model families and datasets.
- **Claim 2 (method, guarantee):** the label-free LTT threshold keeps the disagreement risk below ε.
- **Claim 3 (finding, regime):** whether generate-then-verify pays is decided by two measurable quantities,
  the accept rate a and the write/read cost ratio r (output vs input token cost). A regime model fixed before
  the test data predicts the winner, including for a large model chosen at random AFTER the model is frozen.
  On a GPU, speculative decoding makes reading-by-the-large-model cheap relative to the cascade's fixed cost,
  so the cascade loses; on a paid API with high r it can win.

The experiment ends with ONE automatic verdict (Section 9.3): CONTINUE, CONTINUE-REFRAMED, or CHANGE-METHOD.

===================================================================================================
## 1. Execution model

- Code is written and tested on the owner's laptop (GTX 1650 4 GB; cannot run 7B/8B) with small stand-in
  models, exactly as in v7. Every code path, including the API client, is tested locally. The API client is
  tested against a MOCK server (local HTTP server that returns fixed chat-completion responses with
  `usage` and `logprobs`, and can be told to return errors, timeouts, rate limits, or missing logprobs).
  No paid calls during development.
- GPU stages run UNATTENDED on the owner's rented RTX 3090. The owner says the server already has the v7
  environment (Python packages, Qwen models in the HF cache). Scripts must REUSE what is present: detect the
  existing environment, verify versions, install only what is missing (pinned versions), download only
  missing models/datasets. If the environment is absent, build it from `requirements.txt`.
- The API stage needs no GPU. It runs on the laptop or the server from saved small-model outputs, is resumable
  (each response is written to disk before it counts), uses bounded concurrency (default 8) and retries with
  exponential backoff. The key comes ONLY from the environment variable `OPENROUTER_API_KEY`. Never write a key
  to any file, log or archive.
- Analysis runs on the laptop (CPU) from saved files only. Every number in a results file is produced by the
  analysis scripts.

===================================================================================================
## 2. Shared definitions

2.1 Decoding. Greedy everywhere unless a method says "sample". Override every model's generation defaults
explicitly (Qwen: repetition_penalty, top_k; Llama: temperature, top_p). Default chat template of each model,
`add_generation_prompt=True`, zero-shot, no system prompt added by us (keep the template's default).

2.2 Prompts (user turn).
- Maths (GSM8K, MATH): `{question}\nPlease reason step by step, and put your final answer within \boxed{}.`
- TriviaQA: `Answer the following question with a short phrase only, and put it within \boxed{}.\nQuestion: {question}`
- Judge (user turn after the answer, all datasets): `Check the solution above. Is its final answer correct?
  Reply with only Yes or No.`
- Short-answer request (method P7, user turn): maths `{question}\nGive only the final answer within \boxed{},
  with no explanation.`; TriviaQA identical to the TriviaQA prompt above.

2.3 Answers and labels.
- GSM8K: v7 `extract` / `same`. MATH: `math_verify` (`parse`, `verify`) on the last `\boxed{}` (pin version).
  TriviaQA: text of the last `\boxed{}` (else the whole reply, first line), normalised as in the official
  TriviaQA/SQuAD evaluation (lower case, strip punctuation and articles, collapse spaces); correctness = match
  with any normalised gold alias; equality of two answers = equal normalised strings.
- D = 1{a_s ≠ a_l or either is None} (label-free; uses the dataset's equality function).
- Zs, Zl = correctness vs gold (reported, never used for calibration).

2.4 Scores. Every method that accepts the small answer has a real-valued score s (higher = more likely D = 0).
- V5 log-odds: logit = log P("yes") − log P("no"), where P("yes") is the sum of probabilities of the returned
  top tokens whose stripped, lower-cased text is "yes" (same for "no"). If only one of them appears, use the
  smallest returned top-token log-probability as the missing value (conservative). If neither appears,
  s = −∞ (always reject) and count it (check C10).
- All scores are used as-is; LTT only needs their order.

2.5 LTT (identical for every method). Loss L_D = 1{accepted and D = 1}. Candidate thresholds = the CAL score
quantiles at levels 1.000, 0.995, …, 0.000 (201 values, de-duplicated), tested in fixed sequence from the
strictest; Clopper–Pearson upper bound; δ = 0.10; ε ∈ {0.03, 0.05, 0.10}; primary ε = 0.05. Deployment
threshold t_hat from the full CAL set at the primary ε. A binary score (P7) has only two candidates.

2.6 Guarantee test = RE-SPLIT ONLY. Pool CAL ∪ TEST of a setting; 1000 random splits (rng 5000 + j) into two
halves; calibrate on n_cal ∈ {100, 300} questions drawn from one half, evaluate the realised risk on the whole
other half; violation = realised risk > ε. The fixed-TEST subset simulation of v7 is reported only as a
footnote and is not used in any decision.

2.7 Statistics. Bootstrap 1000 resamples, paired whenever two methods are compared on the same questions;
95% percentile CIs. AUROC for the event D = 0.

2.8 Accept rate relative to the oracle. For each method at the primary ε on TEST: accept rate, and the ratio
to the oracle accept rate min(1, P(D=0)/(1 − ε)) (the best any score could do at risk ε).

===================================================================================================
## 3. Settings

| part | small (local) | large | datasets | settings |
|---|---|---|---|---|
| A (GPU) | Llama-3.2-1B-Instruct | Llama-3.1-8B-Instruct (local) | GSM8K-train splits | 1 |
| C (API, in-sample) | Qwen2.5-7B-Instruct | L1, L2, L3, L4 (API) | GSM8K, MATH, TriviaQA | 12 |
| C (API, out-of-sample) | Qwen2.5-7B-Instruct | L5 (API, chosen after freeze) | GSM8K, MATH, TriviaQA | 3 |

===================================================================================================
## 4. Part A — GPU, second model family (Llama)

4.1 Models. Small `meta-llama/Llama-3.2-1B-Instruct`, large `meta-llama/Llama-3.1-8B-Instruct`, fp16 (bf16
fallback rule of v7), both resident on the 3090. Gated repos: `HF_TOKEN` required; the setup script tests
access to both first and stops with a clear Persian message if it fails. Assert equal vocabularies and identical
encodings on 100 DEV prompts. Stop ids `<|eot_id|>` and `<|end_of_text|>`. Log the rendered prompt of DEV[0].

4.2 Data. GSM8K `train` only, the SAME splits as v7 (perm rng 0; DEV 0:300, CAL 300:800, TEST 800:1300,
TIME = first 200 of TEST). GSM8K `test` must not be loaded in Part A (assert). Max new tokens 1024 for both
models (report truncation per model).

4.3 Verifier input with a non-Qwen template. Judge suffix ij = the ids that follow the assistant answer when
the conversation [user: prompt, assistant: answer, user: judge] is rendered with the model's template and
`add_generation_prompt=True`. Verifier input = ip + ia + ij (no re-tokenisation of the answer). Check C8: on
20 DEV questions the rendered conversation tokenises exactly to ip + ia + ij; if not, use direct concatenation
anyway, log mismatches, record a deviation.

4.4 Methods (latency on TIME; definitions and shared primitives as v7 Section 7):
M1 large-only, M2 small-only, M3 SD (K ∈ {3, 5, 8}, K* chosen on DEV[0:50]), M5 VtE+SD (accept → small answer,
reject → SD), M6 VtE-R (v7 rollback), M7 SpecCascade Token-V3 α ∈ {0.1, 0.2, 0.3, 0.5}, M8 SpecCascade Diff
α ∈ {0.05, 0.1, 0.2, 0.3}. Acceleration (StaticCache + CUDA graph) chosen automatically as in v7 7.1.

4.5 Scores compared in Part A (signal and accept rate; all computed on DEV, CAL, TEST):
- VtE: v7 logistic regression on V1–V6, trained on DEV (primary for A-H1, as the v7 replication).
- V5: log-odds alone (Section 2.4).
- Small-combined: v7 small-only logistic regression on S1–S6, trained on DEV.
- Small self-verify: the SMALL model answers the judge question about its own answer; V5-style log-odds from
  its own next-token distribution (one local prefill).
- Small SC-5: 5 extra samples of the small model (temperature 0.7, top_p 0.95, seeds fixed per question);
  score = share of the 5 samples whose answer equals the greedy small answer.
- Large short answer: the large model answers the P7 short-answer prompt greedily (max 32 new tokens);
  score = 1{its answer equals the greedy small answer}.
- Large prefill router: mean of the large model's last-layer hidden states over the prompt tokens;
  PCA(32) + logistic regression (C = 1) on DEV, label 1 − D.
For each score: measured batch-1 cost on TIME (ms per question), AUROC on TEST, accept rate at ε = 0.05 on TEST,
ratio to oracle.

4.6 Regime prediction on GPU (written BEFORE stage A3). After A2 (DEV/CAL labels, scorers, t_hat, K*) and
before any TEST timing:
1. Time batch-1 on DEV[0:50] with the final primitives: T_s, T_v, T_l, T_sd(K*), T_rb.
2. a = accept rate on CAL at t_hat (VtE scorer). κ = mean T_sd over DEV[0:50] questions with score ≥ t_hat,
   divided by mean T_sd over all DEV[0:50] (selection effect; if fewer than 5 accepted questions, κ = 1).
3. Predicted latency ratios (÷ mean T_l over DEV[0:50]):
   pred_M3 = mean T_sd; pred_M5 = mean(T_s + T_v) + (1 − a)·mean over rejected (T_sd);
   pred_M6 = mean(T_s + T_v) + (1 − a)·mean over rejected (T_rb); predicted winner of M5 vs M3 and M6 vs M3.
4. Oracle bound (with ε slack): best possible saving = a_oracle · mean over D=0 (T_sd) with a_oracle =
   min(1, P_CAL(D=0)/(1 − ε)); "the cascade cannot beat SD even with a perfect verifier" is predicted iff
   mean(T_s + T_v) > a_oracle · mean_{D=0}(T_sd) (report the two sides).
5. Write `out_A/predictions_A.json` (all inputs, outputs, timestamp), append its SHA-256 to
   `out_A/STATUS.txt`. Stage A3 refuses to start without it.

4.7 Batch analysis (report only, no decision rule). Micro-benchmark after warm-up, 20 repeats, median, both
models: decode step at batch B ∈ {1, 2, 4, 8, 16} (context 512) and block forward at B ∈ {1, 4, 8},
L ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512} (context 256). From it compute the GPU "write/read ratio"
r_GPU(B) = (time of one decode step) / (time per token of a 256-token block forward) and place Part A on the
same regime map as Part C. No batched SD implementation is required.

4.8 Stages (output `out_A/`; smoke `out_A_smoke/` with DEV/CAL/TEST 8/8/8, TIME 4):
A0 environment + gated access + Stage-0 benchmark and acceleration choice (v7 7.1).
A1 checks C1–C8 on DEV[0:10]; stop on gross failure.
A2 DEV and CAL: answers of both models (batched allowed), all scores of 4.5, labels; scorers on DEV; K*; t_hat;
   then 4.6 (prediction file).
A3 TEST (500): batch-1 T_s, T_v, T_l, labels, features, all scores; re-split guarantee test.
A4 TIME (200): M3, RB path, M7 ×4, M8 ×4, one true end-to-end M6 (v7 S4); batch-1 cost of every score of 4.5.
A5 micro-benchmark (4.7).
A6 analysis (CPU) → `results_A.json`, `results_A.md`.

===================================================================================================
## 5. Part C — paid API regime

5.1 Small model (local, RTX 3090): `Qwen/Qwen2.5-7B-Instruct`, fp16.

5.2 Large models (provider OpenRouter, OpenAI-compatible chat completions, temperature 0; provider changed from DeepInfra on
2026-11-12 before any non-smoke run, see SPEC_DEVIATIONS.md). Every request is pinned to ONE provider endpoint per model:
`provider: {order: [<endpoint tag>], allow_fallbacks: false, require_parameters: true}`; the endpoint is the cheapest one in
OpenRouter's endpoint list of that model that supports `logprobs` and `top_logprobs` (endpoint, quantisation and prices in `config_C.json`).
| role | model (record the exact provider id) | why |
|---|---|---|
| L1 main | `qwen/qwen3-235b-a22b-2507` (Parasail, fp8) | high r, strong |
| L2 other family | `meta-llama/llama-3.3-70b-instruct` (AkashML, fp8) | medium r |
| L3 | `meta-llama/llama-4-maverick` (Parasail, fp8) | r ≈ 2.9 (Qwen2.5-72B, r ≈ 1.1, has no OpenRouter endpoint with logprobs) |
| L4 mid size | `qwen/qwen3-32b` (Tenstorrent, fp8) in non-thinking mode (`reasoning: {effort: "none"}`); if reasoning cannot be disabled or logprobs are missing, the first of `mistralai/mistral-small-3.2-24b-instruct`, `google/gemma-3-27b-it` that passes the API smoke test | Pareto point |
| L5 out-of-sample | chosen automatically AFTER predictions_C.json is hashed (Section 5.7) | tests the regime model |
- Before freeze, the API smoke test (≤ 60 calls) checks every L1–L4 model and every L5 candidate for: id
  available, `logprobs` with `top_logprobs` ≥ 5 returned for a 1-token reply, `usage` and `usage.cost` returned, no reasoning
  text or reasoning tokens returned. A model that
  fails is replaced (L4: by the listed fallbacks) BEFORE freeze; record it.
- Prices (USD per 1M tokens, input / output): the owner verifies them on OpenRouter for the pinned endpoint and writes
  them with the date into `config_C.json`; these list prices (no discounts, no caching) are used for every
  prediction and result.
- Local GPU price: `RENT_USD_PER_HOUR` in `config_C.json`.

5.3 Data.
- GSM8K: DEV = train perm[0:300], CAL = train perm[300:800] (v7 splits); TEST = official `test` (1319).
- MATH: pool = MATH `test` (5000, `EleutherAI/hendrycks_math` or equivalent) MINUS the 500 problems of
  `HuggingFaceH4/MATH-500` (match on problem text; assert exactly 4500 remain); perm rng 0; DEV 0:300,
  CAL 300:800. TEST = MATH-500. Gold = last `\boxed{}` of the solution; parse failures ≤ 1% (report).
- TriviaQA: `rc.nocontext`; DEV/CAL from `train` (perm rng 0; 0:300, 300:800); TEST = first 1000 of the
  `validation` split after perm rng 0. Gold = answer aliases.
- Assert disjointness of DEV/CAL/TEST and that no TEST question text appears in DEV/CAL.
- TEST sets may be loaded ONLY by stage C1 (local small model) and the TEST API stages; nothing is tuned on them.

5.4 Token limits. Small local generation: GSM8K 1024, MATH 2048, TriviaQA 64. Large generation G: GSM8K 2048,
MATH 4096, TriviaQA 64. Truncation counted per model and set; a truncated answer is still used (its parsed
answer may be None, so D = 1).

5.5 Local small-model stage (C1) per question of DEV, CAL, TEST of all three datasets:
- greedy answer a_s (batched; record wall time, batch size, tokens);
- SC-5: 5 samples (temperature 0.7, top_p 0.95, fixed seeds), batched; record wall time;
- self-verify log-odds (Section 4.5 definition, small model);
- S1–S6 small-only features (v7, teacher-forced);
- prompt hidden-state mean (for P4).
Local cost per question for each component = measured batched GPU seconds ÷ questions × RENT_USD_PER_HOUR/3600.
If the measured throughput implies more than 10 GPU-hours for C1, the agent may use vLLM for the GENERATION
parts only (same greedy / sampling settings), after testing it locally; record it as a deviation.

5.6 API calls per question (temperature 0; save full response, `usage`, latency, provider model id):
- G: [user: task prompt]; max_tokens per 5.4. Gives a_l, D, Zl; also the fallback answer on reject.
- V: [user: task prompt, assistant: SMALL ANSWER TEXT, user: judge]; max_tokens 1, logprobs, top_logprobs =
  provider maximum (≤ 20).
- S (short answer, for P7): [user: short-answer prompt]; max_tokens 32.
- Determinism (check C9): repeat G on DEV[0:100] once per model; report final-answer agreement.

5.7 Choice of L5 (out-of-sample, cannot be cherry-picked). Before freeze, `config_C.json` lists 3–5 L5
candidates (OpenRouter instruct models with a logprob endpoint, non-thinking, not L1–L4: DeepSeek-V3-0324, Qwen3-Next-80B-A3B,
Gemma-3-27B-it, Mistral-Small-3.2, Qwen3-30B-A3B-Instruct-2507) that passed the smoke test. After `predictions_C.json` (L1–L4) is hashed,
the script picks L5 = candidate number (int(first 8 hex digits of that hash, 16) mod n). It then runs L5
DEV/CAL, writes `predictions_C_L5.json` (same rules), hashes it, and only then runs L5 TEST.

5.8 Methods (Part C). All use the same small answers; all accept-or-defer methods use LTT (Section 2.5) on CAL
with the same loss, ε and δ. Accepted → small greedy answer; rejected → G answer.
| id | method | score | cost per question |
|---|---|---|---|
| P1 | always large | — | C_G |
| P2 | VtE-API (primary) | V5 log-odds | C_s + C_V + (1−A)·C_G |
| P3 | small-only features | LR on S1–S6 (DEV) | C_s + C_S16 + (1−A)·C_G |
| P4 | pre-generation router | PCA32+LR on prompt hidden mean (DEV) | A·C_s + C_router + (1−A)·C_G |
| P5 | small SC-5 | vote share | C_s + C_SC + (1−A)·C_G |
| P6 | small self-verify | self log-odds | C_s + C_self + (1−A)·C_G |
| P7 | large short answer | 1{S answer = a_s} | C_s + C_Sapi + (1−A)·C_G |
| P8 | VtE + SC (pre-registered combination) | LR on [V5 log-odds, SC vote share] (DEV) | C_s + C_SC + C_V + (1−A)·C_G |
A = 1 for accepted questions, else 0 (costs are per question, then averaged). API costs from `usage` × list
prices; local costs per 5.5. Every cost result is reported with and without local costs. For P4, a routed-to-
small question costs C_s; a routed-to-large question costs only C_G (the small model does not generate).

5.9 Regime model and prediction (written BEFORE any TEST API call of the setting). Per setting, from CAL only:
- token means: P (G input), L_l (G output), V_in (V input), c_s (local cost of the method's local parts, in USD);
  prices p_in, p_out; r = p_out / p_in.
- a = accept rate on CAL at t_hat; κ = mean over CAL-rejected (C_G) ÷ mean over CAL (C_G) (selection effect).
- Predicted cost ratio vs P1 for every method P2–P8: [mean(local + call costs) + (1 − a)·κ·mean(C_G)] / mean(C_G).
- Break-even accept rate for P2 (κ = 1 form, for the regime figure):
  a*(r) = [(V_in)/r + 1 + c_s/p_out] / [P/r + L_l]   (all token counts in tokens, prices per token).
- Predicted winner among P1–P8 (lowest predicted ratio) and predicted sign of (P2 − P1) with margin
  m = predicted P2 ratio − 1.
- Write `out_C/predictions_C.json` (all inputs and outputs), append its SHA-256 to `out_C/STATUS.txt`. Every
  TEST API stage refuses to start without the hashed file for its models.

5.10 Stages (output `out_C/`; smoke `out_C_smoke/`: 8 questions per set, GSM8K only, L1 only, ≤ 60 calls).
C0 environment (GPU).
C1 local small model on DEV, CAL, TEST of the three datasets (Section 5.5). Loads the TEST sets; log it.
C2 local scorers on DEV (P3, P4, P6 as-is, P5 as-is); saved and frozen.
C-API-smoke: model availability / logprob check (5.2), mock-free, ≤ 60 calls, prints spend.
C3-DEVCAL: G, V, S for DEV and CAL, L1–L4; determinism repeat; P8 fit on DEV; t_hat for all methods; 5.9.
C3-TEST: G, V, S for TEST, L1–L4 (refuses without the hashed prediction file).
C4-L5: choose L5 (5.7), DEV/CAL calls, prediction file, hash, TEST calls.
C5 analysis (CPU) → `results_C.json`, `results_C.md`.
Spend order if money runs short: L1, L2, L3, L4, L5; `MAX_USD` (default 30) stops all calls with a clear message.

===================================================================================================
## 6. Validity checks (all reported; failures marked)

Part A: C1–C7 as v7 (Llama in place of Qwen); C8 template prefix property (4.3).
Part C:
- C6' data: TEST sets loaded only where allowed; splits disjoint; no TEST text in DEV/CAL; MATH pool = 4500;
  gold parse failures ≤ 1%.
- C9 API determinism (report only).
- C10 logprob availability: share of V calls where "yes" or "no" is among the returned top tokens ≥ 98% per
  model and dataset; otherwise that setting is excluded from P2/P8 results and listed.
- C11 prediction files present and hashed before the first TEST timing (A) / TEST API call (C); show the
  timestamps.
- C12 spend: per call max(`usage` × list prices, OpenRouter `usage.cost`), total vs `MAX_USD`; per model; list-price and reported
  totals are shown side by side.
INVALID = any of C1–C8 (A) or C6', C11 (C) fails, or more than 3 of the 15 API settings fail C10. An invalid
part is fixed and the affected stages are re-run in full (allowed; must be listed).

===================================================================================================
## 7. Analysis

Part A (per v7 Section 10 for the Llama pair) plus:
- A-S Signal table: every score of 4.5 → AUROC [CI], accept at ε = 0.05, ratio to oracle, batch-1 cost
  (ms, and ratio to T_l). Paired AUROC differences VtE − each other score [CI].
- A-G Re-split guarantee table (2.6).
- A-R Regime on GPU: predicted vs observed latency ratios (M3, M5, M6), predicted vs observed winner, oracle
  bound, κ predicted vs observed on TIME.
- A-B Micro-benchmark and r_GPU(B) (report).
- A-X Cross-family table: Qwen (v7 `../pilot_v7/out/`) vs Llama.

Part C (per setting):
- C-D Descriptives: accuracy of small and large, P(D=0), truncation, parse failures, mean tokens per call type,
  local seconds per question per component, API latency (median, p90) per call type.
- C-S Signal: AUROC of every score [CI]; paired V5 − best of {P3, P6} [CI]; V5 − P5, V5 − P7, P8 − P5 [CI];
  accept at ε = 0.05 and ratio to oracle.
- C-G Guarantee: t_hat, accept, realised TEST risk, accuracy and drop vs P1 (pt) per method; re-split table.
- C-$ Cost: mean USD per question, ratio vs P1 [paired CI], with and without local cost, accuracy, total USD;
  cost–accuracy Pareto table and frontier membership per method.
- C-L Latency (report): median end-to-end sequential latency per question for P1, P2, P5, P8.
- C-R Regime: predicted vs observed ratio and winner for every method; κ predicted vs observed; observed
  break-even r for P2 from a price sweep r ∈ {0.5, 1, 2, 3, 4, 6, 8, 12, 16} (p_in fixed; measured tokens);
  a vs a*(r) per setting (CSV for the regime figure, including the Part A GPU point at r_GPU(1)).
- C-T Transfer (report only): t_hat from one dataset's CAL applied to another dataset's TEST (all 6 ordered
  pairs) for P2; realised risk vs ε. This is the real distribution-shift test.

Write all figure data as CSV in `out_*/figures/`: Pareto (cost, accuracy) per setting; regime map
(r, a, a*(r), observed winner); price sweep curves.

===================================================================================================
## 8. Outputs

`out_A/`: as v7 Section 12 plus `predictions_A.json`, `microbench.json`, `scores_A.npz`, `figures/`,
`results_A.json`, `results_A.md`.
`out_C/`: `config_C.json` (prices + date, provider ids, RENT_USD_PER_HOUR, MAX_USD, L5 candidates),
`small/{ds}_{set}.jsonl` + `.npz`, `api/{model}/{ds}_{set}_{G|V|S}.jsonl` (raw responses with usage, logprobs,
latency), `predictions_C.json`, `predictions_C_L5.json`, `figures/`, `results_C.json`, `results_C.md`.
Top level: `DECISION.md` (Section 9.3, produced by the analysis), `LOCAL_TEST_REPORT.md`, `SPEC_DEVIATIONS.md`.

===================================================================================================
## 9. Pre-registered hypotheses and decision (FROZEN)

Thresholds are deliberately realistic: they allow for normal sampling noise and a few close calls, but they
cannot be passed by a method that does not work.

9.1 Hypotheses (the analysis prints PASS / FAIL with the numbers).

H1 Signal (Claim 1).
- Part A: AUROC(VtE) − AUROC(Small-combined) on TEST > 0 with the 95% CI above 0 (v7 replication on Llama).
- Part C: AUROC(V5) − max(AUROC(P3), AUROC(P6)) on TEST: point estimate > 0 in ≥ 9 of the 12 in-sample
  settings, and 95% CI above 0 in ≥ 6 of 12.
- PASS = both parts pass. (Settings excluded by C10 count as not passing.)

H2 Guarantee (Claim 2). Re-split violation rate (2.6) for P2 (Part C) and VtE (Part A):
- ≤ 0.13 in ≥ 90% of all (setting × ε × n_cal) cells (0.13 = δ plus room for Monte-Carlo error and the
  dependence between overlapping splits), and no cell > 0.20.
- PASS = both conditions.

H3a Pays (Claim 3, API side). P2 mean cost (WITH local cost) < P1 on TEST with the paired 95% CI of the
difference below 0, for L1 on ≥ 2 of the 3 datasets.

H3b Competitive (strength of Claims 1 and 3). For L1 on ≥ 2 of the 3 datasets, P2 or P8 is on the cost–accuracy
Pareto frontier among P1–P8: no other method is at least 5% cheaper AND not lower in accuracy by more than
0.5 points.

H4 Regime model (Claim 3, prediction).
- In-sample (L1–L4, 12 settings): among settings with |m| ≥ 0.05 (predictions closer than 5% are "too close
  to call", reported but not scored), the predicted sign of (P2 − P1) matches the observed TEST sign in ≥ 80%.
- Out-of-sample (L5, 3 settings): at most one sign error among L5 settings with |m| ≥ 0.05.
- GPU (Part A): predicted winner of M5 vs M3 matches the observed winner on TIME.
- Calibration (report, not scored): |predicted − observed| ratio ≤ 0.10 count; κ-aware vs κ = 1 error.
- If fewer than 4 in-sample settings have |m| ≥ 0.05, H4 is NOT EVALUABLE and counts as FAIL.
- PASS = the three scored conditions.

9.2 What each result means (fixed in advance, so no result can be re-read later as success).
- H1 FAIL → Claim 1 is not supported (the signal is not general). Claims 2–3 cannot rescue the method.
- H2 FAIL → first look for a bug; if none, Claim 2 is dropped (the label-free guarantee is not reliable).
- H3a FAIL → the method does not pay even in its best regime; Claim 3 can only be a negative finding.
- H3b FAIL → a cheaper rival (most likely SC-5) does as well; the paper must present VtE as one option on the
  map, not the best method.
- H4 FAIL → the regime model does not predict; Claim 3 is dropped. Not passing H4 is NOT "Claim 3 holds as a
  pure finding".

9.3 Automatic verdict (written to `DECISION.md` with the table of H1–H4).
| verdict | condition | what to do next |
|---|---|---|
| INVALID | any check of Section 6 that defines INVALID fails | fix, re-run affected stages, re-evaluate |
| CONTINUE | H1, H2, H3a, H4 pass (H3b pass = strong; H3b fail = note) | phase 2 (MMLU-Pro + second GPU pair), paper with Claims 1–3 |
| CONTINUE-REFRAMED | H1 and H2 pass, and exactly one of H3a or H4 fails | phase 2 only after the reviewer rewrites Claim 3 (map-only or win-only); paper aims at Findings with Claims 1–2 + a weaker Claim 3 |
| CHANGE-METHOD | H1 fails, OR both H3a and H4 fail, OR H3a fails for L1 AND L2 on all datasets | stop VtE as the main method; reviewer + owner redesign before spending more |
If H2 fails but nothing else does, the verdict is CONTINUE-REFRAMED with Claim 2 removed.
If H1 passes, H2 fails and exactly one of H3a/H4 fails: CONTINUE-REFRAMED with Claims 2 and 3 rewritten if H3a passes; CHANGE-METHOD if H3a fails. (Row added 2026-11-12, before any non-smoke run.)

9.4 Never: tune anything on any TEST set; re-run with changed settings and report only the better run; make a
TEST API call or TEST timing before its prediction file exists; edit Section 9 after the first non-smoke run;
choose L5 by hand. Bug fixes followed by a full re-run of the affected stages are allowed and listed.
