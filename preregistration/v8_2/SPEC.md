# SPEC v8.2 — Code generation, an AutoMix rival, and a market regime map — 2026-11-14

Authority file for experiment v8.2. Read it fully before writing code, together with `RESULTS_TEMPLATE.md`,
the v8.1 pre-registration (`../vte-cascade/preregistration/v8_1/SPEC.md`, definitions reused here unless this file
says otherwise) and the v8.1 results (`../vte-cascade/results/`).

v8.2 is an EXTENSION of v8.1, run separately. It never changes, re-runs or re-analyses v8.1 data in a way that
alters a published v8.1 number. If v8.2 fails, the v8.1 study stands as it is.

This file is FROZEN once the first non-smoke run starts (Section 6 defines when). Never change a rule in Section 9
after seeing any non-smoke data. If something cannot be done as written, choose the closest option that is identical
for all methods, record it in `SPEC_DEVIATIONS.md` (what, why, what instead) and continue.

This document says WHAT to do and HOW it must behave. It contains no code.

===================================================================================================
## 0. Why this experiment exists and what it decides

v8.1 (verdict CONTINUE) supports three claims on maths and short-answer QA: a one-pass verification signal of the
large model (Claim 1), a label-free LTT guarantee (Claim 2), and a regime model that predicts, from calibration data,
whether generate-then-verify is cheaper than the large model alone (Claim 3). Its main limits:
1. VtE is the best method on one task family only (MATH-500, high-r models). Three datasets, two task types.
2. The regime prediction is made from calibration data of the same task, so it partly checks sampling stability.
3. The best-known verifier cascade, AutoMix (small-model few-shot self-verification), was not a rival.
4. Whether the regime finding matters beyond five models is not shown.

v8.2 answers four questions:
- **Q1 (main): does the regime model predict a new task type?** Code generation, scored by execution. Predictions
  are written and publicly registered before any TEST data is used, including one prediction made before ANY
  large-model data of the task exists (Section 3.9).
- **Q2: does the signal and the guarantee carry over to code?** D for code is defined by program behaviour.
- **Q3: is V5 a better signal than AutoMix?** On the code task and on the 15 v8.1 settings (from saved v8.1 outputs,
  read only).
- **Q4: where in the API market does VtE pay?** A descriptive map from v8.1 measurements and a dated price snapshot.

The experiment ends with ONE automatic verdict (Section 9.3): ADOPT-8.2, KEEP-8.1, or INVALID.

===================================================================================================
## 1. Separation from v8.1 and execution model

1.1 Read-only inputs. `../pilot_v7/`, `../pilot_v8_1/` and `../vte-cascade/` are never written to. A SHA-256 manifest
of every file under these three folders is taken before the first change and compared at the end of every working
session and before the final report (check V7). v8.2 reads from them only:
- v8.1 saved small-model outputs and API responses (for Part AUTOMIX), from `../pilot_v8_1/run_3090/out_C/` or from
  the released archive of `../vte-cascade/` (same content);
- v8.1 results (`../vte-cascade/results/part_c/results_C.json`) for Part MAP and the a-priori prediction.

1.2 Working folder. `pilot_v8_2/` (this folder). Its code lives in `pilot_v8_2/repo/`, a copy of `../vte-cascade/`
taken at the start (own local git history, no remote). New functionality goes into new modules. Existing modules
may be extended only in backward-compatible ways; the v8.1 equivalence test (`tests/test_reproduce_results.py`) must
still pass in the copy at the end (check V7). Run outputs go to `pilot_v8_2/runs/`.

1.3 Where things run.
- Development and all tests: the laptop, with small stand-in models, a mock API server and the local sandbox.
- GPU stages: the rented RTX 3090 (existing v8.1 environment reused; only missing pinned packages installed).
- API stages: laptop or server, from saved small-model outputs; resumable; bounded concurrency (default 8);
  exponential backoff. The key comes only from `OPENROUTER_API_KEY`; no key is ever written to a file, log or archive.
- Program execution (sandbox): the machine that runs the stage (server for local stages, either for analysis).
- Analysis: laptop CPU, from saved files only. Every reported number is produced by analysis code.

===================================================================================================
## 2. Shared definitions (v8.1 Section 2 unless stated)

2.1 Decoding. As v8.1 2.1 (greedy, explicit overrides, default chat template, no system prompt added).

2.2 Code prompts.
- Task prompt (user turn; the EvalPlus instruction prompt for chat models, verbatim, recorded with its source and
  version): `Please provide a self-contained Python script that solves the following problem in a markdown code
  block:\n```\n{prompt}\n```` where `{prompt}` is the dataset prompt (function signature and docstring).
- Judge (user turn after the answer): `Check the solution above. Is its code correct for the task? Reply with only
  Yes or No.`
- Token limits: small 768 new tokens, large G 1024. Truncation counted per model and set.

2.3 Answers. The answer of a reply is the program extracted with the EvalPlus sanitizer (pinned version) using the
task's entry point. No extractable program → answer None.

2.4 Execution (sandbox). Every model-written program runs in a separate process, never in the analysis process:
own temporary working directory, no network (a network namespace or equivalent; record how), memory limit 4 GB,
per-input time limit = the EvalPlus default limit for that task, destructive OS functions disabled as in the EvalPlus
reliability guard. The output of a program on one input is one of: the returned value (compared by exact equality of
type and value; NaN equals NaN; floats compared exactly), `EXC:<exception class name>`, or `TIMEOUT`.
Infrastructure failures (sandbox crash, not a program error) are counted separately (check V2).

2.5 Labels.
- Z (correctness vs gold, for evaluation only): the program passes ALL test inputs of the task (base + plus) against
  the expected outputs computed from the canonical solution, with the EvalPlus comparison rule. Never used to
  calibrate any method.
- D (label-free disagreement): D = 1 if either answer is None, or if the small and large programs give a different
  output (2.4) on ANY test input of the task. Only inputs are used, never expected outputs.
- Consequence (to be stated in the paper): D = 0 implies identical outputs on every graded input, hence identical Z;
  so the v8.1 fidelity bound (accuracy drop vs the large model ≤ risk of accepted D = 1) holds exactly for code.
  Limitation (to be stated): computing D on CAL needs test inputs (not outputs).

2.6 Deployment rule for scores. A score may use only what a deployed system has for a new question: the task prompt
(including examples written in it), model outputs, and execution on inputs that appear in the prompt. Hidden test
inputs are used only for D and Z.

2.7 Visible examples. MBPP+: the assert statement(s) in the prompt docstring. HumanEval+: the doctest examples in the
prompt, parsed with the standard doctest parser. A task with no parsable example has none (count reported).

2.8 Scores, LTT, guarantee test, statistics, oracle accept rate: v8.1 2.4–2.8 unchanged (V5 log-odds; 201 CAL
quantiles; δ = 0.10; ε ∈ {0.03, 0.05, 0.10}, primary 0.05; re-split test with 1000 splits, rng 5000 + j; paired
bootstrap 1000; AUROC for D = 0). For the code task the re-split uses n_cal ∈ {100, 200} (the pool is smaller).

===================================================================================================
## 3. Part CODE — code generation via API

3.1 Data. Pool = HumanEval+ (164 tasks) ∪ MBPP+ (378 tasks), EvalPlus releases pinned by version (record versions
and SHA-256 of the dataset files). Before splitting, run every canonical solution on all its inputs in the sandbox;
tasks whose canonical solution fails or times out are excluded (list them; more than 2% excluded = check V1 fails).
Split: permutation rng 0 of the remaining pool, sorted by task id first; DEV = 0:100, CAL = 100:300, TEST = 300:end.
The split mixes both sources on purpose so CAL and TEST are exchangeable (the GSM8K lesson of v8.1).

3.2 Models.
- Small (local, RTX 3090): `Qwen/Qwen2.5-7B-Instruct`, fp16, as v8.1.
- Large (OpenRouter, temperature 0, one pinned endpoint per model, no fallbacks, `require_parameters: true`):
  L1 `qwen/qwen3-235b-a22b-2507`, L2 `meta-llama/llama-3.3-70b-instruct`, L5 `qwen/qwen3-next-80b-a3b-instruct`.
  Use the v8.1 endpoints. If an endpoint no longer exists or no longer returns `top_logprobs`, choose the cheapest
  endpoint that does (v8.1 rule) BEFORE freeze and record it.
- Prices: the owner verifies the list prices of the pinned endpoints on OpenRouter and writes them with the date into
  the v8.2 API config BEFORE freeze. These prices are used for every prediction and result. If they differ from
  v8.1, record both.
- `RENT_USD_PER_HOUR` = 0.09 (as v8.1); `MAX_USD` = 15.

3.3 Local small-model stage (K1), per task of DEV, CAL, TEST:
- greedy reply and program a_s (record wall time, batch size, tokens);
- SC-5: 5 samples (temperature 0.7, top_p 0.95, v8.1 seed rule);
- self-verify log-odds (v8.1 4.5 definition, code judge prompt);
- S1–S6 small-only features (v7 definitions, teacher-forced on the small reply);
- prompt hidden-state mean (for P4);
- AutoMix verification samples (Section 3.6, P10).
- Execution of a_s and of the SC-5 programs on visible-example inputs; of a_s on all test inputs (for D and Z).
Local cost per task of each component = measured batched GPU seconds ÷ tasks × RENT/3600; sandbox CPU seconds are
added to the cost of the method that needs them at the same rent (conservative).

3.4 API calls per task (save full response, `usage`, latency, provider model id):
- G: [user: task prompt]; max_tokens 1024. Gives a_l, D, Zl; the fallback answer on reject.
- V: [user: task prompt, assistant: SMALL REPLY TEXT (full reply, not only the extracted program), user: judge];
  max_tokens 1, logprobs, top_logprobs = provider maximum (≤ 20).
- Determinism (check C9): repeat G on DEV[0:50] once per model; report agreement of program behaviour (D between the
  two runs).
No short-answer call (v8.1 P7 does not apply to code).

3.5 Methods. Same small answers; every accept-or-defer method uses LTT on CAL with the same loss, ε and δ.
Accepted → small program; rejected → G program.
| id | method | score | cost per task |
|---|---|---|---|
| P1 | always large | — | C_G |
| P2 | VtE-API (primary) | V5 log-odds | C_s + C_V + (1−A)·C_G |
| P3 | small-only features | LR on S1–S6 (DEV) | C_s + C_S16 + (1−A)·C_G |
| P4 | pre-generation router | PCA32+LR on prompt hidden mean (DEV) | A·C_s + C_router + (1−A)·C_G |
| P5 | small SC-5 | share of the 5 sample programs whose outputs equal those of a_s on the visible-example inputs; tasks without visible examples: share of samples whose program is identical to a_s after normalisation (AST dump) | C_s + C_SC + C_exec + (1−A)·C_G |
| P6 | small self-verify | self log-odds | C_s + C_self + (1−A)·C_G |
| P8 | VtE + SC | LR on [V5, P5 score] (DEV) | C_s + C_SC + C_exec + C_V + (1−A)·C_G |
| P9 | visible-example check | share of visible examples that a_s passes; tasks with none: 0.5 | C_s + C_exec + (1−A)·C_G |
| P10 | AutoMix-style self-verification | Section 3.6 | C_s + C_automix + (1−A)·C_G |
| P11 | VtE + visible examples | LR on [V5, P9 score] (DEV) | C_s + C_exec + C_V + (1−A)·C_G |
Costs: API from `usage` × list prices; local per 3.3. Every cost is reported with and without local cost.

3.6 AutoMix rival (P10). Reimplement the few-shot self-verification of AutoMix (Aggarwal et al., NeurIPS 2024): the
SMALL model is shown few-shot examples, the question and its own answer, and asked whether the answer is correct;
k samples are drawn; score = share of samples that say "correct". Take the verification prompt, k and the sampling
temperature from the official AutoMix repository or paper (record URL, commit or section); if they cannot be
retrieved, use k = 8, temperature 0.7 and record a deviation. Few-shot examples: 4 per dataset, taken from DEV by a
fixed rule (the first 2 tasks in DEV order where the small answer is correct and the first 2 where it is wrong, by
Z). AutoMix's own routing (meta-verifier) is NOT used: P10 goes through the same LTT as every method, so the methods
are compared at the same guaranteed risk. State this in the paper.

3.7 Regime quantities (CAL only, per model). Token means P (G input), L_l (G output), V_in (V input); local cost c_s
of each method's local parts; prices p_in, p_out; r = p_out/p_in; a = accept rate on CAL at t_hat;
κ = mean over CAL-rejected (C_G) ÷ mean over CAL (C_G). Predicted cost ratio vs P1 of every method:
[mean(local + call costs) + (1 − a)·κ·mean(C_G)] / mean(C_G). Break-even accept rate (κ = 1):
a*(r) = [V_in/r + 1 + c_s/p_out] / [P/r + L_l]. Margin m = predicted P2 ratio − 1.

3.8 CAL prediction file. After K-DEVCAL (all methods fitted, t_hat for all methods) and before any TEST API call,
write `runs/out_code/predictions_code.json` (all inputs and outputs of 3.7 for every model and method, predicted
winner, predicted sign of P2 − P1) and record its SHA-256 and time in `runs/out_code/STATUS.txt`.

3.9 A-priori prediction (before ANY large-model call of the code task). After K1 and before K-DEVCAL, per model,
using only v8.1 results, local small-model DEV data and the verified prices:
- p0 = small pass rate (Z) on DEV (proxy for P(D = 0));
- q = mean over the 15 v8.1 settings of P2's TEST accept rate at ε = 0.05 divided by the oracle accept rate (v8.1
  results file);
- a0 = q · min(1, p0/(1 − 0.05)); κ = 1;
- token proxies from small DEV replies (Qwen tokenizer): P = prompt tokens, L_l = small reply tokens,
  V_in = P + small reply tokens + judge tokens;
- c_s = mean measured local cost of P2's local part on DEV;
- predicted P2 ratio and sign of P2 − P1.
Write `runs/out_code/predictions_code_apriori.json`, hash it, record time. K-DEVCAL refuses to start without it.

3.10 Stages (outputs `runs/out_code/`; smoke `runs/out_code_smoke/`: 6 DEV + 6 CAL + 6 TEST tasks, L1 only, ≤ 60 calls).
- K0 data + canonical-solution check + splits (CPU).
- K1 local small model on DEV, CAL, TEST (3.3), GPU; sandbox runs of small programs.
- K2 local scorers fitted on DEV (P3, P4); a-priori prediction (3.9).
- K-API-smoke: availability, `top_logprobs` ≥ 5 returned, `usage` and `usage.cost` returned, no reasoning text.
- K-DEVCAL: G and V for DEV and CAL, all models; determinism repeat; P8 and P11 fitted on DEV; t_hat for all methods
  on CAL; CAL prediction file (3.8). Then the run PAUSES for public registration (Section 6).
- K-TEST: G and V for TEST, all models. Refuses to start unless both prediction files exist, their hashes match
  STATUS.txt, and a registration reference is recorded (Section 6).
- K-AN analysis (CPU) → `results_code.json`, `results_code.md`.
Spend order if money runs short: L1, L5, L2.

===================================================================================================
## 4. Part AUTOMIX — AutoMix on the 15 v8.1 settings (read-only reuse of v8.1 outputs)

4.1 For GSM8K, MATH and TriviaQA, for every v8.1 CAL and TEST question, the small model (Qwen2.5-7B-Instruct, same
environment) produces the AutoMix verification samples of 3.6 for its saved v8.1 greedy answer (read from v8.1
outputs; nothing is regenerated). Few-shot examples per dataset: 4 from v8.1 DEV by the rule of 3.6 (correctness of
the saved v8.1 small answers). Record GPU seconds per question.

4.2 For each of the 15 v8.1 settings (L1–L5 × 3 datasets): D from the saved v8.1 API outputs; AUROC of P10 and the
paired difference V5 − P10 [CI]; t_hat on CAL; TEST accept rate, realised risk, accuracy and cost ratio vs P1 at
ε = 0.05 for P2 and P10 (P10 cost = C_s + C_automix + (1−A)·C_G with v8.1 costs). For GSM8K also report the same with
the v8.1 post-hoc split (CAL drawn from the official test, v8.1 results Section 12), labelled as such.

4.3 Outputs `runs/out_automix/` (scores per question, `results_automix.json`, `results_automix.md`). Nothing is
written under v8.1 folders. No v8.1 number is recomputed for a decision; v8.1 numbers are read from v8.1 results.

===================================================================================================
## 5. Part MAP — market regime map (descriptive, no hypothesis)

5.1 Price snapshot. One request to OpenRouter's public model list (`GET /api/v1/models`, no key needed) on a date
recorded in the file; save the raw JSON. Keep text-to-text models with input and output prices > 0. For each: p_in,
p_out, r, cache-read price if listed, and whether any endpoint lists `logprobs` and `top_logprobs` support (if the
list does not say, query that model's endpoint list; record how).

5.2 Task profiles. For each v8.1 dataset and the code task (after K-AN): profile = (P, L_l, V_in, c_s, a, κ) from
measured CAL values of L1 (primary) and, as a range, the min and max over the measured large models.

5.3 Map. For every model in the snapshot and every profile: predicted P2/P1 cost ratio (3.7 formula, κ-aware) and
whether VtE pays (< 1). Report: share of models where VtE pays, per task, with the min–max range; share of models
that support logprobs; a figure of predicted ratio vs r (log scale) per task with the measured models marked.

5.4 Profile transfer check. For the 5 measured v8.1 models, compare the map's prediction (L1 profile with each model's
own prices) with the observed v8.1 TEST ratio; report the error. This shows how far a profile from one model carries
to another.

5.5 Caching sensitivity (report only). Where a cache-read price is listed: when the escalation call G follows the
verify call V, the task-prompt tokens of G are a prefix of V's input; recompute P2 with those tokens at the cache-read
price. P1 is unchanged.

5.6 Outputs `runs/out_map/` (`prices_snapshot_<date>.json`, `map.csv`, `results_map.json`, `results_map.md`,
figure data). Every table is labelled "descriptive analysis, not pre-registered as a hypothesis".

===================================================================================================
## 6. Public registration

6.1 Freeze. Before the first non-smoke run (K1 on the full pool), the owner registers this SPEC.md publicly with a
timestamp (OSF registration; an embargo or anonymised view-only link is allowed for double-blind review) and records
the reference in `runs/REGISTRATION.md`. From then on this file is frozen; its SHA-256 and the code SHA-256 at the
start of K1 are written to `SPEC_FROZEN.txt`.

6.2 Prediction registration. After K-DEVCAL the run stops with a Persian message telling the owner to register
`predictions_code_apriori.json` and `predictions_code.json` (the files, or at least their SHA-256 values) publicly.
K-TEST continues only when the owner passes the registration reference on the command line; it is stored in
`STATUS.txt` with the time. The paper reports both registration times and the time of the first TEST call.

===================================================================================================
## 7. Validity checks (all reported; failures marked)

- V1 data: pool sizes, exclusions (≤ 2%), split sizes, splits disjoint, dataset versions and hashes recorded.
- V2 execution: (a) our Z agrees with the official EvalPlus evaluator on ≥ 99% of the TEST programs of the small model
  and of each large model; (b) sandbox infrastructure failures ≤ 1% of executions.
- V3 non-determinism (report): 100 random (program, task) pairs re-executed; share whose outputs differ.
- V4 logprob availability: share of V calls with "yes" or "no" among the returned top tokens ≥ 98% per model;
  otherwise P2, P8, P11 are excluded for that model and listed.
- V5 prediction files: both present, hashes match STATUS.txt, written before the first K-DEVCAL call (a-priori) and
  before the first K-TEST call (CAL), registration reference recorded before the first K-TEST call; show times.
- V6 spend: per call max(`usage` × list price, `usage.cost`), totals per model, vs MAX_USD.
- V7 separation: the read-only manifest (1.1) is identical; the v8.1 equivalence test passes in `repo/`.
- C9 determinism (report).
INVALID = V1, V2, V5 or V7 fails, or V4 fails for more than one model. An invalid part is fixed and the affected
stages are re-run in full (allowed; listed).

===================================================================================================
## 8. Analysis and outputs

8.1 Part CODE (`results_code.md`), per model unless stated:
- K-D Descriptives: pass@1 of small and large on DEV/CAL/TEST, P(D=0), truncation, answers None, tokens per call
  type, local seconds per task per component, API latency (median, p90), visible-example coverage.
- K-S Signal: AUROC of every score [CI]; paired V5 − best small-only score (max of P3, P5, P6, P9, P10) [CI];
  V5 − P9, V5 − P10, P11 − P9, P8 − P5 [CI]; accept rate at ε = 0.05 and ratio to oracle.
- K-G Guarantee: t_hat, accept, realised TEST risk, accuracy and drop vs P1 per method and ε; re-split table.
- K-$ Cost: USD per task, ratio vs P1 [paired CI], with and without local cost, accuracy; Pareto table and frontier
  membership (v8.1 H3b rule: no other method ≥ 5% cheaper and not lower in accuracy by more than 0.5 points).
- K-R Regime: a-priori prediction vs observed; CAL prediction vs observed for every method; κ predicted vs observed;
  a vs a*(r); observed break-even r from a price sweep r ∈ {0.5, 1, 2, 3, 4, 6, 8, 12, 16}.
- Rent sensitivity (report only): RENT 0.20 and 0.40 USD/h, as v8.1 Section 11.
8.2 Part AUTOMIX (`results_automix.md`): Section 4.2 tables.
8.3 Part MAP (`results_map.md`): Section 5.
8.4 `DECISION_v8_2.md`: Section 9.3, produced by the analysis, with the hypothesis table, validity table, spend and
GPU hours, registration references and times.
Figure data as CSV in `runs/*/figures/` (Pareto per model, regime map including the code points, price sweep, market
map).

===================================================================================================
## 9. Pre-registered hypotheses and decision (FROZEN)

9.1 Hypotheses (the analysis prints PASS / FAIL with the numbers).

K-R Regime on a new task (main).
- Scorable models: |m| ≥ 0.05 for the CAL prediction (3.8).
- PASS iff (i) at least 2 of the 3 models are scorable, (ii) the predicted sign of (P2 − P1) matches the observed TEST
  sign for every scorable model, and (iii) |predicted − observed P2 ratio| ≤ 0.10 for at least 2 of the 3 models.
- Fewer than 2 scorable models → NOT EVALUABLE, counts as FAIL.

K-R0 A-priori regime (scored, reported, not part of the verdict). Same sign rule on the a-priori prediction (3.9);
reported as correct / wrong / too close per model.

K-G Guarantee on code. Re-split violation rate of P2 ≤ 0.13 in ≥ 90% of the 18 cells (3 models × 3 ε × 2 n_cal) and
no cell > 0.20.

K-S Signal on code. AUROC(V5) − max over small-only scores (P3, P5, P6, P9, P10) on TEST: point estimate > 0 for
≥ 2 of 3 models, and 95% CI above 0 for ≥ 1 of 3.

K-A V5 vs AutoMix on v8.1 settings. AUROC(V5) > AUROC(P10) (point estimate) in ≥ 10 of the 15 v8.1 settings.

9.2 What each result means (fixed in advance).
- K-R PASS → Claim 3 extends to a new task type; the regime model is the paper's main contribution.
- K-R FAIL → the regime model did not predict the new task; report as a limitation of Claim 3.
- K-R0 → reported as evidence of how far the model predicts with no large-model data; never used to rescue K-R.
- K-G FAIL → first look for a bug; if none, Claim 2 does not extend to behaviour-defined D.
- K-S FAIL → Claim 1 is limited to maths and QA; on code the large model's single read is not a better signal than
  small-only scores of the same cost (most likely P9, running the visible examples).
- K-A FAIL → the AutoMix signal is at least as good as V5 on v8.1 tasks; the paper must say so and compare cost at
  equal guaranteed risk (Section 4.2). This applies to the v8.1 paper too.

9.3 Automatic verdict (written to `DECISION_v8_2.md`).
| verdict | condition | what follows |
|---|---|---|
| INVALID | any check that defines INVALID (Section 7) fails | fix, re-run affected stages, re-evaluate |
| ADOPT-8.2 | K-R PASS and K-G PASS | the paper is written on v8.1 + v8.2; K-S and K-A results are reported whatever they are |
| KEEP-8.1 | otherwise | the paper stays on v8.1; v8.2 is reported as a registered extension with its results |

9.4 Never: tune anything on TEST; re-run with changed settings and report only the better run; make a TEST call before
both prediction files are hashed and registered; edit Section 9 after the first non-smoke run; use hidden test
inputs or expected outputs in any score; write to v8.1 folders. Bug fixes followed by a full re-run of the affected
stages are allowed and listed.
