# Study 4: prospective regime characterization of teacher verification (gate stage)

**Status: FINAL DRAFT (2026-12-14), written after the advisor's reply of 2026-12-14 (Dr. Kashefi). Phase A edits of 2026-12-14 (Appendix A, snapshot, counts, wording; list in `docs/study4/SPEC_CHANGES_PHASE_A.md`) applied.**
It replaces `SPEC_PROPOSED.md` from the Phase 0 run. Nothing in Phase B may run until
`docs/study4/APPROVAL.txt` exists and this file (after the Phase A edits allowed in §11) is frozen:
SHA-256 recorded, OpenTimestamps proof created, freeze commit made.

Working copy: `~/Desktop/FINAL_CHANCE/vte-cascade-study4` (made in Phase 0). All other folders under
`~/Desktop/FINAL_CHANCE` are read-only.

---

## 0. Advisor decisions of 2026-12-14 (binding for this file)

| # | decision | where it is applied |
|---|---|---|
| D1 | The main claim moves from "VtE wins benchmarks" to **Regime Characterization**: the cost model predicts, before any outcome is seen, in which economic regime VtE pays, where a simpler rival pays, and where nothing pays. | §1, §6, §7 |
| D2 | A transparent explanation of LTT error correlation that closes the Study 2 P6 5/5 violation. | §9 (A1) |
| D3 | Complete the rival matrix, including **P9** (teacher short-to-long self-cascade). | §4, §9 (A3), §6 |
| D4 (Q1) | Exclude a rival from "best valid rival" only if it is **clearly infeasible** (95% Clopper–Pearson lower bound of its TEST risk > ε). Always also report the comparison against all rivals. | §8 |
| D5 (Q2) | Record the real confirmation power (≈ 0.48 from the Phase 0 simulation; best case 0.67) in the protocol. **Criteria are not changed.** | §8 |
| D6 (Q3) | Drop T3 (gpt-oss-120b). The gate runs with **3 teachers** (6 cells). | §3 |
| D7 (Q4) | Run the **gate only** (API hard cap USD 10.00, ≈ 2–3 h RTX 3090). The confirmation is decided after the gate result is seen and is **not** authorized by this file. | §10 |

## 1. Claim structure (what this study can and cannot show)

**Main claim (C-REG).** The cost model of §2, fed only with prices, a 10-question length probe and a
small labeled development block, predicts the economic regime of VtE in a new task–teacher cell before
the decisive data are seen: the sign and size of VtE's saving against always-large (P1) and its margin
against each simpler rival.

**Sub-claims.** (a) The label-free LTT certificate holds at the stated level when calibration and
deployment are exchangeable, and its known failure modes (shared calibration draws, distribution shift,
near-trivial regimes) are characterized, not hidden. (b) The regime boundary is set mainly by the
verification cost ratio `r_v` against the acceptance gap.

**Not claimed.** That VtE beats all rivals in general; that the certificate survives distribution shift;
that a gate cell with GO is a confirmed win (that needs the separate confirmation stage).

Chronology is reported as is: Studies 1–3 and R3 (prospective GSM8K check, 2026-11-27) came first;
the regime framing was adopted on 2026-12-14; Study 4 is the first study registered under it.

## 2. The cost model (registered)

For policy `m`, cost per question relative to always-large (P1):

`c_m = [mean(local_m + calls_m) + mean((1 − A_m) · C_G)] / mean(C_G)`

Margin of VtE (P2) over rival `R`, in percentage points of P1 cost: `M_R = 100 · (c_R − c_P2)`.
First order: `M_R ≈ 100 · [(α_P2 − α_R) · κ − r_v + r_R]`, with `α` the acceptance at the common risk
budget, `κ` the relative teacher cost of the questions whose acceptance differs, `r_v = mean(C_V)/mean(C_G)`
and `r_R` the rival's own scoring cost ratio. Because `C_V` is paid mostly in input tokens and `C_G` in
output tokens, `r_v ≈ L_V,in / (r · L_G,out)` with `r` the output/input price ratio.
Saving vs P1: `S∞ = 100 · (1 − c_P2)`. `M = min_R M_R` over the run rivals.

**Regime labels (registered).** For each cell, from the point values:

| label | condition |
|---|---|
| `VTE-PAYS` | `S∞ > 0` and `M ≥ +2 pp` |
| `TIE` | `S∞ > 0` and `|M| < 2 pp` |
| `RIVAL-PAYS` | `S∞ > 0` and `M ≤ −2 pp` |
| `NO-SAVING` | `S∞ ≤ 0` |

The ±2 pp tie zone is fixed here and never changed.

## 3. Cells (2 tasks × 3 teachers = 6)

**Draft model:** `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`
(as R3), FP16, greedy, HF transformers as pinned for R3, one RTX 3090. Max new tokens: MATH 1024,
MMLU-Pro 768.

**Tasks** (pool counts from Phase 0, `results/study4/stage0/REPORT.md`):

| id | source | pool | answer / D rule |
|---|---|---|---|
| MATH-H | `EleutherAI/hendrycks_math`, levels 3–5 | dev blocks from **train** (5,531 after exclusions); B1 from **test** minus MATH-500 and Study 2 DEV/CAL (2,691) | last `\boxed{}`, `math_verify` (`tasks/math.py`) |
| MMLU-PRO | `TIGER-Lab/MMLU-Pro` test, 14 categories, CoT prompt | 6,721 after removing 5,147 items overlapping earlier MMLU exposure | final letter A–J by the frozen regex of Appendix A; no letter = missing |

**Teachers** (thinking ON for G; thinking OFF or the lowest allowed for V and S). Prices are re-checked
at the freeze from `https://openrouter.ai/api/v1/models/<id>/endpoints`; the **frozen snapshot is the
cost basis**. The endpoint must list `logprobs` and `top_logprobs`.

| id | model | pinned endpoint (one listed fallback) | price in/out at 2026-12-05 | role |
|---|---|---|---|---|
| T1 | `deepseek/deepseek-v4.1-flash-1017` | `wafer/*` (fallback: `morph/fp8`, owner decision 2026-12-14, Appendix A.4) | 0.036 / 0.50 | high-r candidate |
| T2 | `qwen/qwen4-35b-a3b` | `akashml/fp8` (fallback `alibaba` only if it lists logprobs) | 0.06 / 0.36 | mid-r candidate |
| T4 | `qwen/qwen3-32b` | `tenstorrent/fp8` (= Study 2 L4) | 0.14 / 0.40 | low-r negative control |

T3 (`openai/gpt-oss-120b`) is dropped (advisor, D6). The label T4 is kept so that it matches earlier
documents. If the freeze-time price of a pinned endpoint differs from the table, the new price is used
and recorded; the regime predictions of §6 are made from the frozen price, so a changed `r` is not a
deviation. Provider fallbacks are disabled in every request (`allow_fallbacks: false`, `order: [pinned]`).
G uses `max_tokens = 16384`; a truncated or unparseable teacher answer counts as `D = 1` and its tokens
are charged. V asks the Study 2 judge question with `top_logprobs = 20`; the V5 log-odds rule is
unchanged. S asks for the short final answer with `logprobs`. Thinking off as in Study 2
(`reasoning: {effort: "none"}` or the endpoint's lowest setting, recorded per endpoint).

## 4. Methods (the full rival set)

Definitions and cost formulas as Study 2 (`api_cost/methods.py`).

* **P1** always large (teacher, thinking). Cost reference, no LTT, risk 0.
* **P2** VtE: small draft → teacher verify (non-thinking, V5 log-odds) → accept the draft or run the
  full teacher. LTT-calibrated.
* **P3** small-answer router: LR on the small model's features S1–S6. LTT-calibrated.
* **P4** question router: PCA32 + LR on the prompt hidden mean, decides before drafting. LTT-calibrated.
* **P6** small self-verify cascade: the small model's own Yes/No log-odds. LTT-calibrated.
* **P7** teacher short-answer agreement cascade: accept the **small** answer if the teacher's short
  non-thinking answer agrees, else run the full teacher. Binary score; LTT either certifies
  "accept on agreement" or accepts nothing.
* **P9** teacher short-to-long self-cascade (advisor's rival): teacher short answer (non-thinking) with
  `logprobs`; score = mean token log-probability of the short answer; accept the **teacher's short
  answer** if the score passes the LTT threshold, else run the teacher with thinking. Loss label for
  P9: short answer ≠ thinking answer. Uses the S call; no small model. LTT-calibrated.
* **ACC-ALL** accept-all small model with LTT on a constant score (certifies "accept everything" only if
  the CAL upper confidence bound of raw `P(D = 1)` is ≤ ε). Added because R3 showed regimes where the
  small model alone is nearly enough (§9, A2).

Rivals in the "best valid rival" set: P3, P4, P6, P7, P9, ACC-ALL. Not run: P5 (SC-5; never cheapest
in the 15 Study 2 settings and the most expensive local cost) and P8 (a VtE variant). P3 and P4 are
trained on ROUTER-TRAIN only and then frozen.

## 5. Data blocks (per task; frozen manifest, seed `20261205`)

Each source pool → `numpy.random.default_rng(20261205).permutation` → consecutive blocks.

| block | size | used by | labels |
|---|---|---|---|
| PROBE | 10 | eligibility + length probe (§5.1) | none read |
| ROUTER-TRAIN | 200 | fitting P3/P4; development estimates for the locked regime predictions (§6) | teacher D |
| GATE | 200 | regime test and GO decision | teacher D, read only after the prediction lock |
| B1, B2 | 300 CAL + 2000 TEST each | reserved for a later confirmation; **not touched in this study** | none |
| UNLABELED | 1000 | draft length and local-time estimates | none |

MATH-H: development blocks, B2 and UNLABELED from the MATH train split (levels 3–5); B1 from the MATH test
split as in §3. MMLU-PRO: test split for all blocks. Overlap checks (stable ID and normalized-text hash,
within and across blocks, across sources, against all prior exposure) must pass before any inference.
The manifest also assigns B1/B2 now, so that later confirmation questions are fixed before the gate.

### 5.1 Eligibility and length probe (PROBE, 10 questions per teacher and task)

A teacher passes if, on its pinned endpoint: no fallback occurs; G returns a parseable final answer
for ≥ 8/10; V returns top-20 log probabilities at the Yes/No position for 10/10; S returns token
logprobs for 10/10; V and S completion tokens are recorded. A failing teacher gets its one listed
fallback endpoint; if that also fails the two cells of that teacher are dropped and reported (the gate
then runs on the remaining cells; this is not a deviation). Only token counts are read from the probe.

## 6. Prediction locks (the core of the regime test)

**Lock L0 (label-free; after the probe, before any ROUTER-TRAIN API call).** For every cell: frozen
prices, `r`, probe lengths, `r_v`, `r_R` for P7/P9, and the break-even acceptance gap
`Δα* = r_v − r_R` for each rival. Registered qualitative claims: (i) within each task, the measured gate
margin `M` is ordered inversely to `r_v` across the three teachers; (ii) T4 (low r) is predicted not
`VTE-PAYS` in both tasks. File `predictions_L0.json`, SHA-256, `.ots`, commit.

**Lock L1 (after ROUTER-TRAIN labels, before any GATE API call).** ROUTER-TRAIN receives G, V and S
calls. For P3/P4 the ROUTER-TRAIN scores are **5-fold cross-fitted** (the frozen final models are then
fitted on all 200). For every cell and every method, project deployment acceptance with
`gate.project_acceptance(score, D, n_cal = 300, ε = 0.05, whole_score_groups = True)` (δ = 0.10, equal
risk budget for all methods). Local cost and `r_s` from UNLABELED drafts, teacher and verify cost from
ROUTER-TRAIN tokens × frozen prices, GPU seconds × USD 0.09/h. Write, for each cell: predicted `S∞`,
`M_R` for each rival, `M`, the regime label, and 95% prediction intervals (bootstrap over ROUTER-TRAIN
with thresholds re-chosen inside each resample, combined with GATE sampling variance at n = 200). Also
write the expected MAE from sampling noise alone at n = 200 (the "noise floor"). File
`predictions_L1.json`, SHA-256, `.ots`, commit. **The GATE evaluator refuses to run without this file
and checks its hash.**

## 7. Gate evaluation and registered regime hypotheses

On GATE (200 per cell), with the same projection rule as L1 (P3/P4 frozen from ROUTER-TRAIN), compute
`S∞`, every `M_R`, `M`, the label, and the joint bootstrap (2,000 resamples of GATE questions,
thresholds re-chosen inside every resample; `LB80(M)` = 20th percentile).

Registered hypotheses (each reported as `met / not met / not comparable / not measured`):

* **H-R1 coverage:** at least 80% of the locked quantities (`S∞` and each `M_R`, all cells) fall
  inside their 95% PI. Quantities share questions within a cell; this is reported with the count.
* **H-R2 regime label:** the observed label equals the L1 label in at least 5 of 6 cells (if cells
  were dropped: at least ⌈5/6 · k⌉ of k). Also reported: agreement counted only on cells whose 80%
  bootstrap interval of `M` lies entirely outside the tie zone.
* **H-R3 accuracy:** MAE over `S∞` and `M` of all cells ≤ 3 pp (advisor's threshold), reported next to
  the noise floor of §6.
* **H-R4 bias (targets the R3 optimism):** mean signed error (predicted − observed) of `S∞` with a 95%
  bootstrap CI; met if the CI contains 0.
* **H-R5 ordering (L0):** Spearman ρ between `r_v` and observed `M` within each task and over all cells,
  reported with its value; L0 claim (ii) reported as met / not met.

**Gate verdict:** `REGIME-SUPPORTED` if H-R1 and H-R2 are met; `REGIME-PARTIAL` if exactly one is met;
`REGIME-NOT-SUPPORTED` otherwise. H-R3 to H-R5 are reported in all cases.

**Secondary: GO for a later confirmation (unchanged from the draft).** A cell is GO if: probe passed;
logprob availability ≥ 0.98; G truncation ≤ 5%; `M ≥ 7 pp`; `LB80(M) ≥ 3 pp`; `S∞ ≥ 30%`;
`net(2000) ≥ 15%` (setup counted as in `sh-1`). Selection rule for a possible confirmation (advisor,
2026-12-05): if both tasks have GO cells, one MATH-H and one MMLU-PRO cell with different teachers;
otherwise the best GO cell (B1) plus, if present, another GO cell with a different teacher (B2). Two
cells on the same questions never count as two wins. A gate with zero GO cells is a valid regime
result, not a failure of the main claim.

## 8. Rules carried to any later confirmation (recorded now, not run now)

* **C2b with the advisor's Q1 rule:** every method uses only its CAL threshold. TEST risk > ε →
  `Infeasible`; 95% Clopper–Pearson lower bound of TEST risk > ε → `Clearly infeasible`. Only clearly
  infeasible methods leave the best-valid-rival set; borderline infeasible ones stay in it. The result
  against all rivals is always reported too.
* **Registered power (Q2):** the Phase 0 simulation gives P(confirm | GO) ≈ 0.48 (0.479 over 3,239 GO
  replicates of 80,000; best case 0.67 = 0.671 for the T1 price with the L5 labels and thinking lengths); 0.80 is not reachable with these criteria. Criteria stay unchanged; a
  non-confirmation is therefore weak evidence against a real margin and is reported that way.
* C1, C2a, C3 and the symmetric 5% risk–cost diagnostic as in the 2026-12-05 draft.

## 9. Phase A analyses (offline, CPU, existing data only, before the freeze)

All are labeled **retrospective** where outcomes were already seen; nothing here changes a registered
result of Studies 1–3 or R3.

* **A1 LTT error correlation (D2).** On saved Study 2 data: (a) explain and show that the five MATH
  settings share one CAL and one TEST draw and that P6 depends on the small model only, so the five
  accept sets are nested by threshold; (b) 1,000 random CAL/TEST re-splits (n_cal = 300): per-setting
  violation rate, the 5×5 correlation (phi) of violation indicators, P(all five violate) vs the product
  of the marginals; (c) the 95% CP interval of each observed TEST risk (0.056–0.062) to show how much of
  the excess is TEST sampling noise; (d) the same for VtE's L2 violation (0.054) and for R3's five
  same-sign prediction errors (shared CAL 200 and draft set); (e) what a simultaneous guarantee over k
  settings costs (δ/k Bonferroni): thresholds and acceptance with δ = 0.02. Output
  `docs/study4/LTT_CORRELATION.md` with a one-paragraph plain statement for the paper.
* **A2 R3 weak spots.**
  1. *Optimistic errors (5/5 same sign, < 2 pp rule failed):* decompose each error into acceptance,
     draft-cost, verify-cost and teacher-cost terms; re-split the pooled 2,200 R3 questions (CAL 200 /
     TEST 2000) to get the distribution of the mean error and of P(5/5 same sign) under exchangeability;
     check CAL-vs-TEST draft length and difficulty differences. The UNLABELED-based draft cost of §6 is
     the registered fix; report how much of the R3 bias it would have removed (exploratory).
  2. *Near-trivial guarantee:* raw `P(D = 1)` per teacher; ACC-ALL with LTT on CAL 200 (certified or
     not) and its TEST risk and saving; n_cal needed for ACC-ALL to be certifiable; "value added by
     verification" = VtE saving − certifiable ACC-ALL saving. State the regime rule this implies (the
     guarantee is informative only when raw D is clearly above ε).
  3. *Small-only rival on R3:* list which R3 artifacts exist. Compute every rival that needs no GPU.
     If P3 or P6 need small-model forward passes, prepare the optional GPU step B-R3 (§10) instead.
  4. *Shift:* tabulate the measured breaks (GSM8K official test .06–.08, MATH .13–.26, TriviaQA
     .31–.52) with raw D, small accuracy and score-distribution shift (KS statistic and a domain
     classifier AUC on label-free scores, CAL vs shifted set). Report whether a label-free check would
     have flagged each shift. Importance-weighted LTT is exploratory only.
  Output `docs/study4/R3_WEAK_SPOTS.md`.
* **A3 rival matrix (D3), retrospective part.** Rows: P1, P2, P3, P4, P5, P6, P7, P8, P9, ACC-ALL,
  SD (Study 1). Columns: every setting of Studies 1–3 and R3. Cell: cost ratio, TEST risk, and status
  (`measured`, `infeasible`, `clearly infeasible`, `not measured: <reason>`, `not applicable`). P9 is
  computed retrospectively only where saved teacher short answers with logprobs exist; otherwise
  `not measured` with the reason. No API call. The Study 4 gate adds its 6 columns later.
  Output `docs/study4/RIVAL_MATRIX.md` + CSV.
* **A4 retrospective regime map (D1).** Place every earlier setting in the plane (`r_v`, acceptance gap
  to the best rival) and on the raw-D axis; show predicted vs observed label, separating predictions that
  were registered before data (Study 2 cost formula, Study 3, R3 sign) from post-hoc ones. Output
  `docs/study4/REGIME_MAP.md` + one figure.
* **A5 SPEC completion.** Fill Appendix A, the price snapshot, the endpoint table and the noise-floor
  method; record the Phase 0 numbers used in §8.

## 10. Budget and stop rules (gate only)

| item | API cap (USD) | estimate | RTX 3090 |
|---|---|---|---|
| probe + ROUTER-TRAIN + GATE (6 cells) | **10.00 hard** | ≈ 4–7 | ≈ 2–3 h |
| optional B-R3 (forward passes on existing R3 drafts, retrospective) | 0 | 0 | ≈ 0.5 h |

The OpenRouter key has a hard limit of USD 10.00; the client stops before any call that could take
cumulative spend above USD 9.50. After the probe the cost is re-quoted from measured lengths; if the
quote is above USD 8.50 the run stops and asks the owner. The confirmation stage (≈ USD 9–12, 7–10 GPU h)
needs a new advisor decision and a new go word; it is not part of this file.

## 11. Integrity

Phase A may edit this file only in Appendix A, the price/endpoint snapshot, counts, and wording that
does not change a rule; every such edit is listed in `docs/study4/SPEC_CHANGES_PHASE_A.md`. After that:
freeze (SHA-256 + `.ots` + commit) before PROBE; manifest before inference; L0 before ROUTER-TRAIN calls;
L1 before GATE calls; B1/B2 never touched; one deviation log `docs/study4/DEVIATIONS.md` written before
the affected step; the API key never enters the repository or logs; AI coding assistance is disclosed in
the paper's checklist. Study names in all outputs: Study 1, Study 2, Study 3, R3 (prospective GSM8K
check), Study 4. No version labels.

## Appendix A (filled in Phase A, 2026-12-14)

Code: `src/vte_cascade/study4/tasks.py` (prompts, regex, P9 score), `study4/api.py` (request bodies, probe),
`study4/gate.py` (projection, costs, GO rule), `study4/regime.py` (locks, prediction intervals, noise
floor, evaluator, hypotheses), `configs/study4/teachers.json` (endpoints, prices).

### A.1 Prompts, parsing and calls

**MATH-H** reuses Study 2 verbatim (`tasks/answers.py`). Draft and G prompt = question +
`"\nPlease reason step by step, and put your final answer within \boxed{}."`. S prompt = question +
`"\nGive only the final answer within \boxed{}, with no explanation."`. Answer = content of the last
balanced `\boxed{}`. Equality is decided by `math_verify` (`tasks/math.py`).

**MMLU-PRO** (zero-shot chain of thought). `OPTIONS` = one line per option, `"A. <text>"`, `"B. <text>"`, …
(letters A–J in dataset order).
* Draft and G prompt: `"<question>\n\nOptions:\n<OPTIONS>\n\nThink step by step, and then finish your answer
  with \"The answer is (X)\" where X is the letter of the correct option."`
* S prompt: `"<question>\n\nOptions:\n<OPTIONS>\n\nGive only the letter of the correct option, in the form
  \"The answer is (X)\", with no explanation."`
* Answer regex (frozen, case-insensitive, the **last** match counts):
  `answer is:?\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])`. A letter outside the row's options, or no match,
  is missing. A missing answer never equals anything, so it gives D = 1.

**Both tasks.** V = [user: task prompt, assistant: draft text, user: `"Check the solution above. Is its
final answer correct? Reply with only Yes or No."`], `max_tokens = 1`, `logprobs = true`,
`top_logprobs = 20`. V5 = log P(yes) − log P(no) over the top-20 tokens (Study 2 rule). A reply with
neither Yes nor No in its top 20 scores −∞ (always escalated). S: `max_tokens = 32`, `logprobs = true`,
`top_logprobs = 20`. G: `max_tokens = 16384`, `reasoning = {effort: "medium"}`. V and S use
`reasoning = {effort: "none"}`. If the probe shows that an endpoint refuses "none", the lowest effort it
accepts is used with `max_tokens = 1024` for V and S, and V5 is read at the first content token. This is
recorded per endpoint and is not a deviation (SPEC §3). Temperature 0 for every call. Every request is sent
with `provider = {order: [pinned tag], allow_fallbacks: false, require_parameters: true}`.

**Small-model features.** S1–S6 and the self-verify log-odds come from one teacher-forced forward pass,
exactly as in Study 2 (`core.verifier.teacher_forced_batch`). S6 is the mean log-probability of the tokens
inside the last `\boxed{}`. MMLU-PRO drafts have no `\boxed{}`, so there S6 falls back to S2 (the minimum
token log-probability), as the Study 2 code does for any answer without a box.

### A.2 Scores

* **P2** V5 log-odds of the teacher's verify call. **P3** LR on S1–S6. **P4** PCA32 + LR on the prompt
  hidden mean. **P6** small self-verify log-odds. **P7** `1{S answer = draft answer}` (binary: LTT has two
  candidates, "accept on agreement" or nothing).
* **P9 score** = mean log-probability of the generated content tokens of the S reply (finite values only). A
  reply without content logprobs scores −∞ (always escalated). P9 accepts the **S answer**. Loss label
  D9 = 1{S answer ≠ G answer}; a missing answer counts as ≠. Cost per question: S call, plus the G call when
  rejected. No small model.
* **ACC-ALL** score = 0 for every question (a constant). The projection and LTT can only accept all or
  nothing. Cost: the draft, plus the G call when it accepts nothing.
* D = 1{draft answer ≠ G answer}. A truncated (`finish_reason = length`) or unparseable G answer gives
  D = 1, and its tokens are charged.

### A.3 Lock L0, prediction intervals, noise floor and hypothesis details

* **L0 `r_R`** (label-free, share of mean C_G from probe tokens × frozen prices and UNLABELED GPU seconds):
  P3 the feature pass; P6 the self-verify pass; P7 the S call; P9 the S call minus the draft that P9 does
  not pay; P4 the router pass minus the draft (first order: P4 pays the draft only on accepted questions);
  ACC-ALL 0. `Δα*_R = r_v − r_R` is the acceptance gap VtE needs to break even with κ = 1.
* **L1 95% prediction interval** of each quantity (S∞, every M_R, M). Each draw is one bootstrap resample of
  ROUTER-TRAIN (2,000 resamples, seed 20261214, thresholds re-chosen by the projection inside each resample)
  **plus** an independent, centred draw of the GATE sampling noise at n = 200. The noise draw is the same
  bootstrap statistic taken from a randomly permuted resample. ROUTER-TRAIN and GATE both have 200
  questions, so the spread of the projected statistic at n = 200 is its own GATE noise. The PI is the 2.5
  and 97.5 percentiles of these draws.
* **Noise floor (§6).** For each quantity, the expected absolute difference between two independent
  n = 200 estimates of the same cell, `mean_b |q_b − q_π(b)|` over the bootstrap draws. This is the MAE
  that sampling noise alone would give with a perfect model. The noise floor of H-R3 is its mean over S∞
  and M of all cells.
* **H-R1** counts S∞ and each M_R (not M, which is their minimum): 6 cells × 7 = 42 quantities.
* **H-R2** "80% bootstrap interval of M" = 10th–90th percentile of the GATE joint bootstrap (2,000
  resamples, seed 20261205, thresholds re-chosen).
* **H-R4 95% CI** (owner decision 2026-12-14). The L1 prediction is locked and is treated as fixed. The CI is
  the mean over cells of (L1 point − GATE point) for S∞, minus the 2.5/97.5 percentiles of the mean over cells
  of the centred GATE bootstrap draw of S∞ (2,000 resamples, seed 20261205, thresholds re-chosen). The CI
  therefore carries the GATE sampling noise only.
* **H-R5** uses the L0 `r_v`. Claim (i) is reported by the value of Spearman ρ (no pass/fail), and claim (ii)
  as met / not met.
* **Raw D reporting** (exploratory, from `R3_WEAK_SPOTS.md` §2): every cell's raw P(D = 1) on GATE is
  reported with its 95% CP interval. A cell whose lower bound is ≤ 0.05 is flagged *near-trivial*. The flag
  changes no rule.
* **API latency** (descriptive only, not a criterion; owner request 2026-12-14): for every cell and for P1,
  P2 and each rival, the median and the 90th percentile over GATE questions of the per-question API
  seconds, from the logged `latency_s` of each call. The calls are taken in sequence on the method's
  projected accept decisions (e.g. P2 = V, plus G on reject; P9 = S, plus G on reject; P3/P4/P6/ACC-ALL = G on
  reject only). Local GPU time is not included. Output: `evaluation.json` (`api_latency_s`) and
  `results/study4/gate/api_latency.csv`.

### A.4 Endpoint and price snapshot (frozen cost basis)

Read 2026-12-14 12:42 UTC from the public endpoints API (no key). Raw replies and SHA-256 are in
`results/study4/phaseA/prices/` and `results/study4/phaseA/price_snapshot_2026-12-14.json`. USD per 1M tokens,
input/output.

| id | model | pinned endpoint | price in/out | r | logprobs / top_logprobs / reasoning | status, uptime 30 min | listed fallback (price, r) |
|---|---|---|---|---|---|---|---|
| T1 | `deepseek/deepseek-v4.1-flash-1017` | `wafer/us` (Wafer, mxfp4) | 0.036 / 0.50 | 13.9 | yes / yes / yes | 0, 100% | `morph/fp8` (Morph, fp8; 0.059 / 0.52, r 8.8; lists logprobs / top_logprobs / reasoning; status 0, 100%) = owner decision 2026-12-14 (keeps r closest to the pinned endpoint) |
| T2 | `qwen/qwen4-35b-a3b` | `akashml/fp8` (AkashML) | 0.06 / 0.36 | 6.0 | yes / yes / yes | 0, 100% | `alibaba` (0.06 / 0.36, r 6.0; lists logprobs) |
| T4 | `qwen/qwen3-32b` | `tenstorrent/fp8` (Tenstorrent; context 20,000, max output 16,400) | 0.14 / 0.40 | 2.86 | yes / yes / yes | 0, 100% | none (no other endpoint lists logprobs) |

The prices equal the 2026-12-05/06 values. GPU rent USD 0.09/h (Study 2). Draft model revision
`a09a35458c702b33eeacc393d103063234e8bc28`.
