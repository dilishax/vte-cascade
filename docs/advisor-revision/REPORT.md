# Advisor revision of the VtE cascade: report

Working copy: `~/Desktop/FINAL_CHANCE/vte-cascade-advisor-revision`
Source (read only): `~/Desktop/FINAL_CHANCE/vte-cascade-unified` at commit
`bc645e80e822735ebc39728cf54db7f997ef4f61`.
Advisor note: `~/Downloads/ShrfI-1.pdf` (two pages, read as page images).
Date: 2026-11-25.

The analyses below were computed on a CPU from saved outputs. The R1 timing data in
Section 2.2 came from the owner's RTX 3090 run. The laptop review made no live API calls.

## 0. Status of the five changes

| change | status | evidence |
|---|---|---|
| A - break-even volume and phase diagram | **implemented and evaluated** | `results/advisor-revision/economics.json`, `economics_*.csv`, `figures/phase_*.{png,pdf}` |
| B - two realistic regimes (API dollars, cross-tokenizer) | **implemented and evaluated** for the API regime and the hybrid evidence. The all-local R1 feasibility pilot found no economic case against direct teacher | `results/advisor-revision/regimes.json`, `api_regime.csv`, Section 2.2 and `RUNBOOK.md` (stage R1) |
| C - pre-deployment feasibility gate | **implemented and evaluated** | `results/advisor-revision/gate.json`, `gate.csv`, `gate_check.csv` |
| D - teacher fidelity, training-free verifier, shift | **implemented and evaluated** | `results/advisor-revision/fidelity.json`, `fidelity.csv`, `shift.csv` |
| E - predicted against observed saving on 3-4 task profiles | **implemented and evaluated** (retrospective; the criterion is not met on code) | `results/advisor-revision/evaluation.json`, `prediction_vs_observed.csv` |

"Implemented and evaluated" means the code runs and produced numbers from the saved data.
It does **not** mean that the numbers support the advisor's expectations: two of them do
not, and they are reported as they are.

---

## 1. Change A - break-even volume and phase diagram

**The reference model of the note is implemented and reproduces its own example.**
`alpha > r_s + r_v`, `N* = n (1 + r_s + r_v) / (alpha - r_s - r_v)`; with
`n = 100, r_s = 0.149, r_v = 0.054, alpha = 0.465` it gives `N* = 459.1603...` and **460**
post-calibration queries is the first integer with a strictly positive net saving
(`net(459) = -0.042`, `net(460) = +0.22`). The exact tie, the zero setup cost and the
non-positive saving are unit-tested (`tests/test_deployment_feasibility.py`).

The general form `net_b(N) = N mean(C_b - C_VtE) - (U_VtE - U_b)` is used everywhere else,
with `mean(A * C_L)` computed from the accepted questions and **not** replaced by
`alpha * mean(C_L)`. The pilot, the calibration and the rivals' setup are each counted
once; a sunk calibration is reported separately from a cold start.

**The measured ratios do not look like the example.** The example's `r_v = 0.054` is a
*local GPU* ratio. In the API regime the verify pass reads the whole prompt **plus** the
small answer and writes one token, while the teacher's answer is short on the knowledge
task, so the verify pass is expensive:

| regime | `r_s` | `r_v` | note |
|---|---|---|---|
| local GPU (Study 1 round 2, batch 1) | 0.198 | 0.021 | the verify pass is 2 % of the teacher's answer |
| API, GSM8K (Llama 3.3 70B) | 0.112 | 0.553 | the verify pass is 55 % of the teacher's answer |
| API, TriviaQA | 0.034 | 1.181 | **the verify pass costs more than the whole teacher answer** |

`r_v` over the 15 Study 2 settings runs from 0.058 to 1.208. The advisor's assumption
that "the input token tariff is 3-5 times cheaper than the output token, so the
verification stage is cheap" does not hold here: the input of the verify pass is 4-5
times longer than the input of the generate call (it carries the small answer), and on
TriviaQA the teacher's answer is only a few tokens.

**Phase diagrams** (`results/advisor-revision/figures/`):

* `phase_local.png` - the local GPU regime. Speculative decoding wins nearly the whole
  plane (its measured cost ratio is 0.471 against the teacher's answer); the cascade wins
  only in a small corner where the acceptance rate is high and the verify pass is very
  cheap. The measured point of round 2 (alpha = 0.27, `r_v` = 0.021) sits just inside
  that corner. This reproduces the registered result that the GPU round is red.
* `phase_api.png` - the API regime (Llama 3.3 70B, GSM8K). Speculative decoding is
  **not eligible**: an API customer cannot run a draft model next to the teacher. The
  ordinary small-only cascade wins almost everywhere, because on GSM8K the teacher accepts
  everything at risk 0.05 (the small model agrees with the teacher 96.4 % of the time),
  so the verify pass buys nothing. The small model alone is drawn as a reference line and
  is **not** a rival: it does not control the disagreement with the teacher.
* `phase_response_length_api_gsm8k.png` - the second axis pair of the note: the acceptance
  rate against the length of the teacher's answer. The verify cost ratio falls with the
  length of the answer, so a long answer makes the cascade cheap and a one-token answer
  makes it expensive. This is the mechanism behind the results of change 5 below.

The CSVs (`phase_grid_local.csv`, `phase_grid_api_*.csv`, `phase_response_length.csv`)
hold every cell of the diagrams; `economics_traffic.csv` holds the net saving at the
traffic horizons 100 / 500 / 1000 / 10000.

---

## 2. Change B - the two regimes

### 2.1 API dollars (the zero-GPU replay)

Every number is replayed from the saved API cache; no call was repeated. Three cost
notions are kept apart (for the 15 Study 2 settings, CAL split):

| notion | total over the 15 settings | what it is |
|---|---|---|
| `usd_list` | 2.996 USD | the tariff of the pinned endpoint of 2026-11-12 |
| `usd_reported` | 2.978 USD | what the provider actually charged |
| repriced with the snapshot of 2026-11-16 | larger | the cheapest *listed* provider of each model - a different tariff, not the run's own |

The difference between the first two (0.6 %) is the provider's discount on the cached
tokens; the difference against the snapshot is the price level of a different endpoint.

**The API regime is not a free win for the cascade.** Per question and per teacher
(GSM8K CAL, Llama 3.3 70B): the small model 0.0000166 USD (local), the verify pass
0.0000818 USD, the teacher's answer 0.0001480 USD. The cascade is cheaper than the
teacher alone by 33 % of the teacher's cost, but the *ordinary small-only cascade* is
cheaper still, at the same risk bound, because the teacher accepts everything on GSM8K.
On TriviaQA the cascade costs **more** than the teacher alone (the saving is -40 % to
-97 % of the teacher's cost).

**The "all-API" variant is reported separately.** With the small model charged at the
tariff of a named small API endpoint (`mistralai/mistral-small-3.2-24b-instruct`,
0.09 / 0.30 USD per 1M tokens, the pinned endpoint of 2026-11-12) and its measured token
counts, the small model costs 0.0000970 USD per question instead of 0.0000166 USD - six
times more, and `r_s` rises accordingly. The measured setup is a *local small model with
an API teacher*; it is never presented as an all-API deployment.

### 2.2 Cross-tokenizer / cross-family

* The classic speculative decoding needs one shared vocabulary, so it cannot couple a
  Qwen draft with a Llama teacher. This is a statement about the classic method.
* **The pinned transformers (4.51.3) does implement a cross-tokenizer assisted
  generation**: `AssistedCandidateGeneratorDifferentTokenizers` with its
  `AssistantToTargetTranslator`, reached through `generate(assistant_model=...,
  tokenizer=..., assistant_tokenizer=...)`. So the note's "SD does not work at all across
  tokenizers" is **too strong for this environment**. Whether the translated assisted
  decoding is faster than the teacher's own greedy decoding is **unmeasured here** and is
  marked N/A, not "no". The inspection is in `regimes.json["uad"]`.
* The hybrid evidence (the local Qwen2.5-7B small model and the API Llama teachers) is in
  `regimes.json["cross_tokenizer"]`: the accept rate on CAL is 1.000 for both Llama
  teachers on GSM8K and the agreement with the teacher is 0.964 / 0.968. This overlaps
  the API regime and is labelled as such.

**Independent all-local R1.** The advisor note (change 2, p. 2) asks for an
experiment with a fast small model and a large model from different families with
different tokenizers. The revision specifies Qwen2.5-0.5B-Instruct and
Llama-3.1-8B-Instruct. The teacher tokenizes the draft answer as text for its
training-free yes/no judgment. On rejection it restarts generation from the question.
Evidence of a win requires paired serving times against the best eligible rival at
comparable teacher fidelity with the prespecified margin. Compare with direct Llama
and the ordinary small-only cascade, and check greedy output parity before treating
cross-tokenizer assisted decoding as a measured rival.

**Timed DEV smoke, 2026-11-26.** The bundled verifier passed on the saved batch-1
RTX 3090 run. The first 20 registered GSM8K DEV IDs were all present, in order, once
each. The earlier 128- and 512-token smokes used the same IDs. They count as one
retrospective exploratory sample. At the smoke's log-odds threshold of 0, 3 answers
were accepted and 17 escalated. There were 5 draft/teacher disagreements, with 0
among the accepted answers. The GSM8K diagnostic found zero missing parses, missing
judge scores, and recorded truncations. Disagreement measures teacher fidelity.

| Batch-1 phase | Rows | Total (s) | Median (s) |
|---|---:|---:|---:|
| Draft generation | 20 | 53.157 | 2.604 |
| Teacher verification | 20 | 2.541 | 0.125 |
| Teacher generation on escalation, including reset | 17 | 100.572 | 5.648 |
| Whole cascade | 20 | 156.269 | 8.430 |
| Separate direct teacher generation | 20 | 114.963 | 5.461 |

The whole cascade took **41.306 s more, or 35.93% longer** than direct generation
on the same questions (7.813 vs 5.748 s per question). The paired timings exclude
warm-up. Draft and verification totals were 46.24% and 2.21% of direct teacher
time. In an exploratory calculation using direct teacher time as the avoided work,
accepting every observed agreement would save 1.342 s per question before other
overhead. That calculation uses both answers to decide acceptance. The tested
routing rule lost time, and the 20 rows cannot decide the economic gate or certify risk.

**Pilot decision, 2026-11-26.** The owner selected §3, with 50 unlabeled questions
at registered DEV positions 31–80 and 100 planned CAL questions under §6 if the
gate passes. The dated R1 clarification records the split, scoring, timings and
decision rule. The pilot gate uses direct teacher in seconds and checks a positive
paired savings lower bound and conservative payback within 10,000 requests at
primary risk 0.05. Any retrospective TEST requires a certificate from CAL and the
locked policy and prediction hash. Assisted decoding is still unmeasured.

**Pilot result, 2026-11-26.** The pinned upload and returned checksums verified, and
the bundled verifier reproduced the saved gate report byte for byte. The recorded
RTX 3090 ran all 50 ordered retrospective DEV questions at positions 31–80. At
log-odds threshold 0, it accepted 8 and escalated 42. There were 21 draft–teacher
disagreements and zero accepted disagreements. There were no missing judge scores,
failed parses, or text mismatches between escalated and direct teacher output.
The draft, whole cascade and direct teacher reached the token cap on 2, 1 and 1
rows respectively. All 50 rows were scored under the stated rule.

| Pilot phase | Rows | Total (s) | Median (s) |
|---|---:|---:|---:|
| Draft generation | 50 | 388.991 | 7.506 |
| Teacher verification | 50 | 6.562 | 0.130 |
| Teacher generation on escalation, including reset | 42 | 368.294 | 8.415 |
| Whole cascade | 50 | 763.848 | 15.754 |
| Separate direct teacher generation | 50 | 417.982 | 8.023 |

The cascade took **82.75% longer** (15.277 vs 8.360 s/question). Its paired
mean saving was −6.917 s/question (95% bootstrap interval −7.924 to −5.797).
Draft generation alone took 93.1% of direct teacher time. Agreement was 58% and
agreement AUROC was 0.913 (95% interval 0.813 to 0.981). At primary risk 0.05, the
gate projected 28% acceptance and a saving of −6.176 s/question. The projected
95% bootstrap interval was −7.312 to −3.163 s/question (1,000 feasible resamples).
Neither 25-row fold could produce an independent threshold at the primary risk.
The gate returned **no economic case: use the eligible baseline** at all registered
horizons and risk levels. There is no finite payback under the gate. The deployment
path for this pair stops at the pilot under the dated clarification. CAL, TEST and
the best-rival comparison remain unmeasured. The result establishes no risk certificate.

Saved pilot and gate: `/home/dili/r1-pilot-dev50-results.nAvGAK2p/`.

### 2.3 The wins the note asks for

The note asks for **two independent wins over the best eligible rivals** at comparable
fidelity. What the data shows:

| rival | regime | result |
|---|---|---|
| always large | API | **win** on GSM8K for 5 of 5 teachers (the saving is 32 % to 84 % of the teacher's cost) and on MATH for 3 of 5 (one of them by 0.7 points); a loss on TriviaQA for 5 of 5 |
| always large | local GPU | win per query, but the break-even volume is 16 763 queries on the TEST split of round 2 |
| ordinary small-only cascade | API | **loss** on GSM8K (it accepts everything at the same risk, so the verify pass is pure overhead), a loss on MATH and on TriviaQA |
| speculative decoding | local GPU | **loss** (SD's cost ratio is 0.471 against the teacher's answer; the cascade needs 16 763 queries after a 100-question calibration to pay it back) |
| speculative decoding | API | not eligible (the customer has no access to a draft model) |

So there is **one** clearly supported win (against "always large", in the API regime, on
the long-answer tasks) and **no** win against the best eligible rival (the ordinary
cascade). The second win the note asks for is **not** there. The reason is specific and
not a coding artefact: on GSM8K the two models agree so often that the teacher's
verification has nothing to reject, and paying for a verification pass on every question
is pure overhead.

---

## 3. Change C - the pre-deployment feasibility gate

**The five-line decision rule** (fixed before the pilot is read, in `gate.decide`):

1. missing scores or a one-class AUROC -> *insufficient evidence*;
2. the pilot cannot project a threshold that fits the accepted-disagreement budget of the
   planned calibration set -> *insufficient evidence* (unless even the optimistic saving
   is negative, which is a *no economic case*);
3. the lower bound of the projected per-question saving is not positive -> *no economic
   case: use the eligible baseline*;
4. the conservative break-even volume is above the traffic horizon -> *no economic case*;
5. otherwise -> *proceed to full calibration*, with the predicted saving and the
   conservative break-even volume. A full deployment still needs the separate risk
   certificate on CAL.

**How the acceptance rate is projected.** The AUROC is neither the acceptance rate nor a
certificate. The projection uses the *deployment's* accepted-disagreement budget: for
every candidate threshold the pilot's share of accepted questions that disagree is
multiplied by the planned size of the calibration set, and the loosest threshold that
fits the budget is kept. This matters because the rule is very sensitive to the size of
the calibration set: **a 50-question pilot cannot certify a threshold at risk 0.05**
(the Clopper-Pearson bound of zero accepted disagreements needs 45 questions; a
split-half needs 90), while at risk 0.10 it needs 22. The pilot's own acceptance rate is
a *pessimistic* estimate of the deployment's: measured on the saved runs, the pilot's
acceptance rate at risk 0.03 is 0.00 against a deployment rate of 0.93 on GSM8K.

**The decisions** (pilot = the first 50 DEV questions; 15 settings x 3 risk levels x 2
planned calibration sizes = 90 rows):

| risk level | proceed | no economic case | insufficient evidence |
|---|---|---|---|
| 0.03 | 8 | 22 | 0 |
| 0.05 | 10 | 20 | 0 |
| 0.10 | 11 | 19 | 0 |

Ten of the eleven proceeds at risk 0.10 are the GSM8K settings (one MATH setting also
proceeds there); at risk 0.03 two GSM8K settings already fall back to "no economic case".
MATH and TriviaQA are "no economic case" in every other cell.

**The false cases** (`gate_check.csv`, the gate against the measurement on TEST):

* **0 false-go** in 90 checks: the gate never said "proceed" when the saving was not
  there.
* **15 false-no**: the gate said "no economic case" where the deployment was in fact
  worth it. The cause is systematic, not noise: the pilot's acceptance rate is far below
  the deployment's, because the pilot's calibration set is too small for the rule. The
  fix is not more clever statistics but a larger pilot or a looser risk level.
* The decision at risk 0.03 with the planned calibration size of 500 is the most
  conservative; the projections at 0.10 are the most usable.

---

## 4. Change D - fidelity, the training-free verifier and the shift

**The bound holds everywhere it was checked.** `Delta = E[A (Z_L - Z_s)] <= E[A D]` holds
in all 15 Study 2 settings (the largest `Delta` is 0.032 against a bound of 0.036), and
the implication behind it - that `D = 0` implies equal correctness - has **0 violations**
in every setting. The audit of that implication (missing parses, the numeric tolerance,
the normalisation) is in `fidelity.py` and its results in `fidelity.csv`.

Fidelity, absolute accuracy, the disagreement conditional on acceptance and the accepted
disagreements per request are reported separately, and gold is used only for the
accuracy columns.

**The verifier is training-free.** The score is the teacher's "Yes" probability: the V5
log-odds of the API runs, `sigmoid(lo)` of the local round-2 runs, `V[:, 4]` of round 1.
The fitted logistic verifier of Study 1 is reported for comparison only and never routes.
The missing-score policy is *reject* (a question whose judge reply contains neither
"Yes" nor "No" in its top tokens is escalated); the counts are in `fidelity.csv` (0 for
every Study 2 setting).

**The knowledge-QA case: the small model's signal cancels out, the teacher's does not.**
The error correlation of the two models and the two events are kept apart
(`error_correlation.csv`):

| task | error correlation (phi) | both models wrong | AUROC of the **small model's** score for "the teacher is right and the small model is wrong" | AUROC of the **teacher's** score for the agreement |
|---|---|---|---|---|
| GSM8K | +0.33 to +0.54 | 0.008 - 0.018 | **0.17 - 0.22** (worse than chance) | 0.77 - 0.97 |
| MATH-500 | +0.33 to +0.65 | 0.012 - 0.036 | **0.11 - 0.18** | 0.89 - 0.97 |
| TriviaQA | +0.65 to +0.76 | 0.048 - 0.092 | **0.24 - 0.31** | 0.89 - 0.94 |

On the knowledge task the two models fail together (phi 0.65 - 0.76) and the small
model's own score is *anti-correlated* with the event a small-model router would need
(AUROC below 0.5), while the teacher's verification still separates the agreement with
an AUROC of 0.89 - 0.94. This is the signal cancellation of the note, measured.

**The stress test: the source certificate does not transfer.** A threshold locked on the
GSM8K CAL set was applied unchanged to the GSM8K TEST (the in-distribution control) and to
MATH and TriviaQA TEST (cross-dataset):

| shift | realised risk, source -> target | above the risk level 0.05? |
|---|---|---|
| in-distribution (GSM8K) | 0.032 - 0.036 -> 0.060 - 0.080 | yes, in 5 of 5 |
| cross-dataset (MATH) | 0.032 - 0.036 -> 0.126 - 0.258 | yes, in 5 of 5 |
| cross-dataset (TriviaQA) | 0.032 - 0.036 -> 0.308 - 0.517 | yes, in 5 of 5 |

Even the in-distribution control exceeds the risk level (this is the known GSM8K
calibration issue of Study 2: the calibration questions come from the train split, where
the small model is more accurate than on the test set). Under a cross-dataset shift the
risk is 3 to 15 times the source risk, while the coverage hardly moves (0.81 - 1.00), so
the threshold does not even notice that it is out of distribution. **The source
certificate is not transferable**; the shifted set was never revisited for calibration.

---

## 5. Change E - predicted against observed saving

The prediction uses DEV and CAL only (the threshold by Learn-then-Test on CAL, the costs
from CAL); the measurement uses TEST with that threshold unchanged, behind the SHA-256 of
the prediction file (`runs/advisor-revision/prediction_advisor.json`, recorded in
`STATUS.txt`). The comparison is **retrospective**: the TEST sets of Study 2 were already
used by Study 2.

| profile | task | settings | mean absolute error | worst | sign agreement |
|---|---|---|---|---|---|
| long reasoning, numeric | GSM8K | 5 | **1.81 pp** | 4.84 pp | 5 of 5 |
| long reasoning | MATH-500 | 5 | **1.97 pp** | 7.00 pp | 4 of 5 |
| knowledge QA, short answers | TriviaQA | 5 | **2.13 pp** | 3.92 pp | 5 of 5 |
| code transfer | HumanEval+/MBPP+ | 3 | **7.62 pp** | 12.74 pp | 3 of 3 |

Overall: **2.91 pp** over 18 profiles, the sign of the saving is right in 17 of 18.

The frozen criterion of the draft SPEC is a mean absolute error below **2.0 pp**. It is
met on the three QA profiles (1.81, 1.97, 2.13 pp - TriviaQA is just above it) and it is
**not met on code** (7.62 pp, worst case 12.74 pp for `qwen3-next-80b-a3b-instruct`, whose
predicted saving of 15.95 % becomes 3.21 % on TEST). The criterion is reported as it
stands; it is not weakened after the fact.

**What the profiles show.** The cascade is worth deploying on the long-answer task
(GSM8K: +32 % to +84 % of the teacher's cost) and is not worth it on the knowledge task
with short answers (TriviaQA: -40 % to -97 %) or, for three of the five teachers, on MATH, exactly as the note predicts for the two
regimes - but the reason is the opposite of the note's argument for the API regime: the
verify pass is cheap on long answers because the teacher's answer is expensive, and
expensive on short answers because the teacher's answer is cheap while the verify pass
still reads the whole prompt.

The setup-inclusive results (the net saving after 100 / 500 / 1000 / 10000 queries, with
the calibration counted once) are in `evaluation.json["profiles"][*]["comparison"]`.

**The short/single-token profile** is covered by the response-length panel of the phase
diagram and by the measured TriviaQA answer lengths. A capped 32-token reply is never
presented as a one-token policy.

**The cost bases are labelled**: the numbers above are a replay of the logged component
costs (the token counts times the dated list price of the pinned endpoint). The endpoint
billing and the dated repricing are in `api_regime.csv`.

**R2 live API latency (2026-11-27).** The laptop run completed all 50 prespecified
GSM8K CAL sequences in 150 completion attempts, with zero failures or retries.
Preflight and post-run verification matched all 50 ordered IDs and all 150 request
bodies to the saved Study 2 drafts and logs. All verification calls returned token
log probabilities. Four focused R2 tests passed. The output is in
`runs/advisor-revision/live_api_r2/`, including the request plan, per-call response
and timing records, `paired.jsonl`, and `summary.json`.

The dedicated OpenRouter key had a $0.10 limit, $0.10 remaining, and no reset
schedule when the batch started. The owner confirmed that no separate AkashML key
applied, and every response reported `is_byok=false`. OpenRouter's per-response
charges summed to $0.01261300, matching the final key usage. The key had
$0.087387 remaining. The same live token counts at the dated list tariff
give $0.01319380. The saved historical calls cost an estimated $0.01301752 at that
tariff. The runner allowed one attempt per call and checked recorded spend plus an
estimate for the next call. OpenRouter enforced the billing limit on the key.

| Live timing | Median (s) | p95 (s) |
|---|---:|---:|
| G, teacher generation | 9.922 | 28.517 |
| V, teacher verification | 1.296 | 2.687 |
| S, teacher short answer | 1.293 | 3.290 |
| Sum of the three API call times | 12.625 | 32.891 |
| Complete serial sequence elapsed time | 12.648 | 32.910 |

Each API call timer covers the request through reading and decoding the full
response. The complete serial interval also includes client work and record writes.
The run uses saved drafts, so local draft generation falls outside the timer. The
historical logs provide individual call times, which are summed for the paired
comparison. The mean sum rose from 8.690 s in the saved logs to 15.233 s live
(+6.543 s, paired 95% bootstrap interval +4.811 to +8.641 s). Generation accounted
for +5.576 s of that increase.

Both runs used `meta-llama/llama-3.3-70b-instruct` pinned to AkashML (`akashml/fp8`),
with all request parameters required and provider fallbacks disabled. Temperature
was 0. The G, V and S output caps were 2,048, 1 and 32 tokens respectively, and V
requested top-20 log probabilities. The endpoint listed $0.20 per million input
tokens and $0.52 per million output tokens. Live responses all reported backend
fingerprint `vllm-0.31.0-tp2-e1f0aa81`, which appeared on 29 of 150 saved calls.
The other 121 saved calls reported `vllm-0.31.0-tp2-260b81aa`. Both batches reported
cached input tokens on all calls (5,808 live and 5,952 saved). These differences
limit what can be attributed to any one cause. The historical replay underestimated
API latency in this laptop session on the 50 matched CAL questions.

---

## 6. What is blocked, and what it would cost

| blocked item | why | what it would settle | cost |
|---|---|---|---|
| the cross-tokenizer assisted generation comparison | needs a parity check, a GPU and approval | whether assisted decoding beats the teacher's own greedy decoding | pending the comparison plan |
| prospective evaluation on untouched data | the frozen sample includes previously used questions and needs a protocol amendment | prospective confirmation of the prediction | 22,000 teacher calls at the frozen size. The old estimate scales to $1.98, above the $1.50 cap |

The frozen prospective protocol is in `PROSPECTIVE.md`.

---

## 7. Where everything is

| what | where |
|---|---|
| the new package | `src/vte_cascade/deployment_feasibility/` (`economics`, `settings`, `regimes`, `gate`, `fidelity`, `prediction`, `figures`, `analysis`) |
| the command group | `vte deployment-feasibility {audit,economics,regimes,gate,fidelity,predict,evaluate,report}` |
| the draft SPEC (frozen before the evaluation) | `preregistration/advisor-revision/SPEC_DRAFT.md` |
| the requirements matrix | `docs/advisor-revision/requirements.md` |
| the reuse manifest | `docs/advisor-revision/reuse_manifest.md` |
| the run plan of the blocked stages | `docs/advisor-revision/RUNBOOK.md` |
| the prospective protocol | `docs/advisor-revision/PROSPECTIVE.md` |
| the collector of the cross-tokenizer pair | `scripts/collect_cross_tokenizer.py` |
| the results | `results/advisor-revision/` (JSON, CSV, figures) |
| the tests | `tests/test_deployment_feasibility.py` (26 tests) |
| the provenance of the copy | `docs/advisor-revision/PROVENANCE.md` |

## 8. The checks that were run

| check | command | result |
|---|---|---|
| the new package | `pytest tests/test_deployment_feasibility.py` | 26 passed |
| the unit tests of the repository | `pytest -m "not data and not models and not datasets"` | 87 passed (the sandbox tests need `psutil`, a dependency the analysis venv did not have at first) |
| the naming rule of the repository | `pytest tests/test_naming.py` | 4 passed (the new package avoids the working labels of the registered runs) |
| the frozen archives | `vte frozen verify --frozen frozen --preregistration preregistration --results results` | FROZEN CODE OK |
| the legacy data tests | `VTE_RUNS_DIR=$PWD/runs pytest -m data` | 88 passed, 22 skipped (the 22 need `VTE_ORIGINAL_DIR`) |
| the legacy data tests with the original run folders | `VTE_RUNS_DIR=$PWD/runs VTE_ORIGINAL_DIR=/home/dili/Desktop/FINAL_CHANCE pytest -m data -k equal_files_written` | 22 passed (the files written at run time by the research code are reproduced byte for byte, apart from the date and the code hash) |

The legacy data tests need, in the analysis venv, the packages that the analyses of the
three studies import: `torch` (the small model's features), `psutil` (the code sandbox)
and `datasets` (the EvalPlus data loader). They are not part of `requirements-analysis.txt`
because the analyses of the three studies were not meant to run there.

To reproduce from the saved outputs:

```
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-analysis.txt && pip install -e . --no-deps
vte deployment-feasibility audit
vte deployment-feasibility economics
vte deployment-feasibility regimes
vte deployment-feasibility gate
vte deployment-feasibility fidelity
vte deployment-feasibility predict
vte deployment-feasibility evaluate
vte deployment-feasibility report
pytest tests/test_deployment_feasibility.py
```
