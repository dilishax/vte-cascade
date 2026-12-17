# Study 4 — Stage 0 report (2026-12-06)

CPU only, $0, no new labels. Inputs: the saved Study 2 runs (retrospective; every TEST read is in
`test_loads.log`), the cached MATH / MATH-500 / MMLU datasets, MMLU-Pro (downloaded 2026-12-06),
and the public OpenRouter endpoint list (no key). Code: `src/vte_cascade/study4/stage0.py`
(`python -m vte_cascade.study4.stage0` reproduces 0a, 0b, 0d).

## 0. Prerequisite §1.1 (R3 closeout lock) — done

* `vte-cascade-advisor-revision`: all R1/R2/R3 and exploratory work committed unchanged as
  `17de9faffc143651b4061f1312bddaebafc95d1d` ("Freeze R1/R2/R3 records before Study 4",
  2026-12-06 08:07:17 +03:30, 101 files). A stale empty `.git/index.lock` (2026-11-26, no git
  process running) had to be removed first.
* OpenTimestamps proofs (pending Bitcoin confirmation, upgrade later) in
  `vte-cascade-advisor-revision/runs/advisor-revision/r3_closeout_20261206/`: `manifest.json.ots`,
  `predictions.json.ots`, `prediction-lock.json.ots`, `report.json.ots` (of the files in
  `r3_20261127/`, which were not touched) and `closeout_commit.txt(.ots)` (commit hash + SHA-256
  of the four files).
* `vte-cascade-study4` = `git clone --no-hardlinks --no-local` at that commit (origin removed);
  `runs/study2`, `runs/advisor-revision`, `data/` copied with `cp -a`.

## 0a. Study 2 margins: decomposition and TEST-oracle diagnostic (retrospective)

`M_R = 100 (c_R − c_P2)` on TEST with the Study 2 CAL thresholds (ε = 0.05), split exactly into
`100 [Δacc − r_v + r_R]` (`0a_decomposition.csv`, 60 rows = 15 settings × P3/P4/P6/P7).

MATH, M_R in pp of P1 cost, TEST observed (CAL in-sample prediction in brackets):

| setting | teacher | vs P3 | vs P4 | vs P6 | vs P7 | r_v |
|---|---|---|---|---|---|---|
| L1 | qwen3-235b-a22b-2507 | +5.9 (+2.5) | +6.1 (+2.4) | −6.0 (−5.6) | +2.2 (+9.5) | 0.094 |
| L2 | llama-3.3-70b | −32.0 (−36.0) | −43.7 (−51.2) | −41.8 (−45.5) | −9.9 (−12.8) | 0.423 |
| L3 | llama-4-maverick | −17.9 (−21.5) | −20.9 (−25.2) | −34.5 (−34.9) | +13.1 (+12.6) | 0.350 |
| L4 | qwen3-32b | −16.9 (−17.4) | −30.9 (−33.0) | −32.4 (−31.6) | −4.8 (−4.1) | 0.314 |
| L5 | qwen3-next-80b | +13.5 (+11.5) | +17.5 (+13.8) | −1.1 (−0.2) | +32.2 (+30.7) | 0.054 |

* `M = min_R M_R` is negative in 5/5 MATH settings (best rival P6 in 4, P4 in 1): no win, as §2 says.
* CAL-predicted vs TEST-observed `M_R`: sign agrees in 60/60; MAE 2.7 pp (MATH 2.69, max 7.5;
  GSM8K 3.34, max 18.1; TriviaQA 2.08).
* The first-order formula with κ = 1 is **biased on MATH**: MAE 5.5 pp, up to 22.7 pp (L5 vs P7).
  On MATH κ is 0.3–0.9 against P4/P6/P7: the questions VtE accepts in addition are cheaper
  than average for the teacher. The exact decomposition (with κ measured) is an identity
  (max error 7e-14). Use κ from CAL, not κ = 1, in any analytic prediction.

**Study 4 criteria applied to Study 2 MATH** (`0a_criteria_math_retrospective.csv`, CAL 500 /
TEST 500, rivals P3/P4/P6/P7, no P9):

| setting | P2 TEST risk | C1 | C2a net(2000) | P6 label (TEST risk) | best valid rival | C2b margin [95% CI] | C2b |
|---|---|---|---|---|---|---|---|
| L1 | 0.038 | met | 2.5% not met | infeasible (0.056) | P7 | +2.2 [−4.4, 8.9] | not met |
| L2 | 0.054 | not met | −54.5% | infeasible (0.062) | — | — | not met (VtE infeasible) |
| L3 | 0.032 | met | −21.1% | infeasible (0.058) | P4 | −20.9 [−25.8, −15.9] | not met |
| L4 | 0.032 | met | −46.4% | infeasible (0.060) | P4 | −30.9 [−35.4, −26.5] | not met |
| L5 | 0.042 | met | 15.8% met | infeasible (0.056) | P3 | +13.5 [8.1, 19.1] | **met** |

**Finding (needs an owner/advisor decision, not applied):** under the C2b rule as written, L5
would be a retrospective *decisive win* (C1 ∧ C2a ∧ C2b). It exists only because P6 is
excluded at TEST risk 0.056, which is "infeasible" but not "clearly infeasible" (the 95% CP lower
bound is below 0.05), and §2 shows P6's LTT is valid (re-split violation 0.07–0.09 ≤ δ). Counting
P6, VtE loses by 1.1 pp. Options: (a) keep the rule (advisor's decision of 2026-12-05) and always
also report the margin against every rival; (b) exclude only *clearly* infeasible rivals from the
best valid rival. The TEST-oracle diagnostic on the same data agrees with (b): oracle cost ratios
for L5 are P2 0.645, P3 0.709, P6 0.718 (VtE ahead by 6.4 pp), for L1 P3 0.751 < P2 0.759.

TEST-oracle diagnostic (`0a_oracle_math.csv`, curves `0a_oracle_curves_math.csv`; TEST-oracle,
not a criterion): cost / P1 at the loosest TEST threshold with TEST risk ≤ 0.05.

| setting | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|
| L1 | 0.759 | 0.751 | 0.762 | 1.072 | 0.767 | 0.826 | 1.099 |
| L2 | 1.318 | 0.927 | 0.821 | 2.064 | 0.943 | 1.200 | 2.398 |
| L3 | 0.898 | 0.680 | 0.701 | 1.232 | 0.672 | 1.124 | 1.516 |
| L4 | 1.173 | 0.921 | 0.863 | 2.101 | 0.945 | 1.176 | 2.380 |
| L5 | 0.645 | 0.709 | 0.761 | 0.896 | 0.718 | 1.006 | 0.925 |

## 0b. Simulation of the GO rule

**Result: with the draft GO rule, P(confirm | GO) = 0.48, below the 0.80 target. No change of the
M and LB80 thresholds reaches 0.80 (best 0.60), so no threshold change is proposed; the owner decides.**

Set-up (`stage0.part_0b`, files `0b_*`): 4 candidate prices (T1–T4 in/out) × 5 Study 2 MATH
teachers (L1–L5, their D labels and scores) × 2 length variants (`as_is` = Study 2 token counts;
`thinking` = G output tokens scaled to the SPEC 8 assumed thinking length) = 40 settings,
2,000 replicates each (80,000; 20,000 per candidate price). Each replicate draws GATE 200,
CAL 300, TEST 2,000 with replacement from the setting's 1,000 pooled Study 2 CAL+TEST
questions, runs the gate (point M, LB80 with 2,000 resamples, S∞, net(2000)), then CAL
thresholds and the TEST criteria C1 (without the re-split), C2a, C2b. "Confirm" = C1 ∧ C2a ∧ C2b.
"True M" of a setting = mean over its replicates of the TEST margin of P2 against the best
valid rival (CAL thresholds). Runtime 4 h 28 min on 10 processes.

| rule | P(GO) | P(confirm \| GO) | P(confirm) | P(GO \| true M ≥ 5) |
|---|---|---|---|---|
| draft: M ≥ 7, LB80 ≥ 3, S∞ ≥ 30, net ≥ 15 (SPEC projection) | 0.040 (3,239/80,000) | **0.479** | 0.120 | **0.158** |
| same, joint-rate projection (comparison; replicates 0–999) | 0.037 (1,462/40,000) | 0.479 | 0.119 | 0.151 |
| same, SPEC projection on replicates 0–999 | 0.040 (1,585/40,000) | 0.476 | 0.119 | 0.157 |

Settings with true M ≥ 5 (8 of 40; SPEC projection, 2,000 replicates each):

| setting | true M (pp) | P(GO) | P(confirm \| GO) | P(confirm) |
|---|---|---|---|---|
| T1 price, L5, thinking | 9.6 | 0.323 | 0.693 | 0.671 |
| T2 price, L5, thinking | 8.5 | 0.234 | 0.544 | 0.547 |
| T3 price, L5, thinking | 7.5 | 0.154 | 0.399 | 0.434 |
| T1 price, L3, thinking | 7.4 | 0.245 | 0.565 | 0.577 |
| T2 price, L3, thinking | 6.1 | 0.186 | 0.507 | 0.492 |
| T1 price, L5, as_is | 5.9 | 0.000 (1 GO) | 0 | 0.000 |
| T1 price, L1, thinking | 5.3 | 0.042 | 0.205 | 0.246 |
| T4 price, L5, thinking | 5.2 | 0.083 | 0.217 | 0.220 |

Every `as_is` setting except T1/L5 has true M < 5 (as low as −52 pp): with Study 2's short
non-thinking answers the teacher call is cheap and verification does not pay. All 32 settings
that are not listed have P(confirm) ≤ 0.32 (max: T4 price, L3, thinking, 0.312).

Why no threshold change reaches 0.80 (my reasoning, checked on the grid):

* Among the 3,239 GO replicates, C2b fails in 42%, C2a in 23%, C1 in 6%.
* GATE and TEST are separate draws, so GO can only pick a setting; it cannot raise the confirm
  rate inside a setting. The best setting confirms in 67% of all its replicates, so no M/LB80
  pair can push P(confirm | GO) much above about 0.67.
* Grid search (M 7–20, LB80 3–20, step 0.5; `0b_threshold_grid_spec.csv`), pairs with ≥ 20 GO
  replicates: maximum P(confirm | GO) = 0.605 (M ≥ 19.5, LB80 ≥ 13.5, 185 GO).

Both versions (the prompt asks for both; neither is applied):

| version | thresholds | P(GO) | P(confirm \| GO) | P(GO \| true M ≥ 5) |
|---|---|---|---|---|
| A, draft (kept in SPEC_PROPOSED) | M ≥ 7, LB80 ≥ 3 | 0.040 | 0.479 | 0.158 |
| B, smallest change with the highest reachable rate | M ≥ 12, LB80 ≥ 13.5 | 0.0024 (195) | 0.600 | 0.011 |

B still misses 0.80 and almost never says GO, so it is not proposed. What limits the rate
is the confirmation's power (C2b: margin ≥ 5 pp with the CI above 0 at TEST 2,000; C2a: net
≥ 15%), not the gate thresholds. Any change there is outside the Stage 0 permission of §9
(only GO thresholds) and is the owner's/advisor's decision.

Projection rule: the SPEC's `project_acceptance` uses `n_cal · k / n_accepted` (the
disagreement rate among accepted questions), while LTT bounds `k / n` (the rate over all
questions), so it is more conservative than LTT by about 1 / acceptance. The joint-rate
version changes the GO results very little (table above: 0.479 vs 0.476, 0.151 vs 0.157),
because both rules project every method the same way and M is a difference. No change is
proposed. Note: the first run ignored the `joint` flag (bug in `gate.project_accept_batch`,
found because both rows were identical; fixed, the test now requires a difference). The
joint rows were re-run on replicates 0–999 with the same draws (`0b_joint_replicates.csv`;
checked equal draws on two replicates). `python -m vte_cascade.study4.stage0` now runs the
joint rule on all 2,000 replicates, so its joint rows will differ slightly from these files.

Limits of the simulation:

* No P9 (Study 2 has no short teacher answer); rivals are P3, P4, P6, P7.
* D labels and scores are from Study 2 non-thinking teacher answers on MATH levels 1–5; Study 4
  uses thinking answers and levels 3–5. The `thinking` variant only rescales costs; it pairs a
  candidate's price with another model's agreement labels.
* Probe, logprob and truncation GO lines are assumed to pass; C1 is checked without the re-split.
* Replicates are drawn with replacement from 1,000 questions, so GATE, CAL and TEST of one
  replicate can share questions.

## 0c. Prompts, answer regex, P9 score, price snapshot

* Appendix A text is in `docs/study4/SPEC_PROPOSED.md`; code in `study4/tasks.py` and
  `study4/api.py`, config draft `configs/study4/teachers.json`.
* Price snapshot `price_snapshot_2026-12-06.json` (public endpoints API, 2026-12-06 04:53 UTC):

| id | model | pinned (price in/out, status) | fallback (price in/out) |
|---|---|---|---|
| T1 | deepseek/deepseek-v4.1-flash-1017 | wafer/us, mxfp4, 0.036/0.50, status 0 | morph/fp8 0.059/0.52 |
| T2 | qwen/qwen4-35b-a3b | akashml/fp8, 0.06/0.36, status 0 | alibaba 0.06/0.36 |
| T3 | openai/gpt-oss-120b | parasail/fp4, 0.10/0.75, **status −2, uptime 73% (30 min)** | `cerebras` does **not** exist; `cerebras/fp16` 0.35/0.75 (r = 2.14) |
| T4 | qwen/qwen3-32b | tenstorrent/fp8, 0.14/0.40, status 0, context 20,000, max output 16,400 | none |

  All pinned endpoints list `logprobs`, `top_logprobs` and `reasoning`. Not verified (only the
  probe can show it): that `reasoning: {effort: "none"}` is accepted by T1/T2, and that T3 returns
  logprobs at the first content token after its reasoning.

## 0d. LTT audit (advisor's check)

* Unit tests (`tests/test_study4_ltt_audit.py`): the count LTT bounds for every candidate equals
  `sum(score ≥ t and D = 1)`, i.e. CAL calibration and TEST acceptance use the same `score ≥ t`
  rule; LTT is a fixed sequence that stops at the first failure; a tie group is never split;
  a binary score has exactly two candidates {1, 0} (P7: accept on agreement, or nothing).
* Tie groups and jitter (1e-9 × N(0,1), seed 0) on the 15 Study 2 settings × P2–P8 at ε = 0.05
  (`0d_ltt_ties_jitter.csv`, 105 rows): continuous scores P2, P3, P4, P6: `t_hat` unchanged in
  60/60 (tie group size 1 at every MATH threshold); P8 unchanged in 14/15, one FAIL (L5 TriviaQA:
  near-ties 1.5e-9 apart reorder, 2 decisions change; P8 is not run in Study 4). Discrete scores
  P5 (6 values) and P7 (binary): unchanged in 4/15 each, "discrete tie split" in 11/15 each —
  jitter breaks the large tie groups that plain LTT never splits, and every changed decision is
  inside one tie group. Provider-rounded V5 log-odds show near-ties 1e-11 apart (tolerance 1e-8 used).
* P6 re-split (`0d_p6_resplit.csv`; reproduces the 2026-12-05 check of §2 with the repository code):

| teacher | t_hat | CAL risk | TEST risk | re-split violation (n_cal 300, 1000 splits) | mean risk |
|---|---|---|---|---|---|
| L1 qwen3-235b | 5.25 | 0.036 | 0.056 | 0.072 | 0.032 |
| L2 llama-3.3-70b | 5.94 | 0.036 | 0.062 | 0.094 | 0.032 |
| L3 llama-4-maverick | 4.69 | 0.036 | 0.058 | 0.089 | 0.033 |
| L4 qwen3-32b | 5.00 | 0.036 | 0.060 | 0.082 | 0.032 |
| L5 qwen3-next-80b | 4.56 | 0.034 | 0.056 | 0.085 | 0.032 |

## 0e. Exact pools (`study4/sampler.py`; dry run, nothing frozen)

| pool | count | steps |
|---|---|---|
| MATH-H B1 (MATH test, levels 3–5) | **2,691** | 3,669 − 579 Study 2 DEV/CAL by ID − 399 by text (367 MATH-500 + 32 found verbatim in pilot-used MMLU questions), 0 duplicates → CAL 300 + TEST 2,000, 391 unused |
| MATH train, levels 3–5 | 5,531 | 5,586 − 54 by text (in MATH test or exposed) − 1 duplicate; blocks need 3,710 |
| MMLU-PRO test | 6,721 | 12,032 − 5,147 by text − 164 stem duplicates; blocks need 6,010 |

* Every MATH ID found anywhere under `~/Desktop/FINAL_CHANCE` is one of the 1,300 Study 2 IDs
  (checked by search); 500/500 MATH-500 problems are found in MATH test by text; 800/800 Study 2
  DEV/CAL IDs match their text.
* **New exposure found:** the early P1/P3 pilots used 10,500 of the 14,042 MMLU test questions
  (`coding/p1/p1.py`, `default_rng(0)`, reserved list in `coding/out_p1/reserved_ids.json`).
  5,117 MMLU-Pro rows have the stem of one of them and are excluded. MMLU also contains some MATH
  problems verbatim (that is the 32 above and 54 in train). 1,691 MMLU-Pro rows match the 3,542
  "reserved for the final paper" MMLU questions; they are unexposed and stay in (owner decision).
* 357 MMLU-Pro stems repeat with different options; dedup is by stem.
* Dry-run overlap audit of all 16 blocks (12,020 questions): 0 repeated IDs, 0 repeated texts,
  0 exposed IDs, 0 exposed texts.

## Code and tests

`src/vte_cascade/study4/`: `sampler.py` (pools, exposure, blocks, audit, manifest), `api.py`
(request bodies, probe check, P0, records → cell), `tasks.py` (prompts, regex, P9 score),
`gate.py` (gate statistics, GO rule, selection), `confirm.py` (CAL thresholds, prediction lock,
TEST guard, C1/C2a/C2b/C3, oracle diagnostic), `stage0.py`. Reused unchanged: `core/ltt.py`,
`core/stats.py`, `core/scorers.py`, `api_cost/methods.py` (via `gate.cost_of`, which adds P9),
`deployment_feasibility/gate.py`, `deployment_feasibility/economics.py`,
`deployment_feasibility/r3_sample.py` (text hash, lock helpers), `providers/api_client.py`.

Tests (2026-12-06): `pytest tests/test_study4_*.py` → 26 passed (sampler, gate incl. batch
projection = scalar `project_acceptance` on 3,000 random cases, confirm incl. the TEST guard and
prediction lock, LTT audit, API bodies/probe/cell on synthetic records; no network). Lint clean
(ruff, black, isort). Older repository tests that fail here fail for reasons outside Study 4:
missing torch/evalplus in this venv, missing `runs/study1` (not copied), and the naming test
on the R1 "pilot" files that came with the closeout commit.
