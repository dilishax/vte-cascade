# R3 weak spots (SPEC §9 A2)

**Status: retrospective (Phase A, 2026-12-14).** R3 (prospective GSM8K check, 2026-11-27) is closed. Its
registered results stay as reported: risk met 5/5, sign of the saving met 5/5, the < 2 pp error rule
**not met** (MAE 3.11 pp, all five errors optimistic). Nothing here changes them.
Data: `runs/advisor-revision/r3_20261127/` in this repository. It is a `cp -a` copy of the read-only
original and was checked equal with `diff -rq`. Code: `src/vte_cascade/study4/phase_a.py` (`a2_*`) and
`phase_a_matrix.py`. Outputs: `results/study4/phaseA/a2_*.csv`, `a1_a2.json`.

## 1. Optimistic errors (5/5 same sign; the < 2 pp rule failed)

**Decomposition (exact).** The saving is `S = 100 [mean(A·C_L)/L − s/L − v/L]`, where L is the mean
teacher cost, s the draft cost and v the verify cost per question. The error `S_CAL − S_TEST` splits into
four terms that add up exactly (`term_total` = error in every row):

| teacher | predicted | observed | error | acceptance | draft cost | verify cost | teacher cost (normalisation) | accept CAL → TEST |
|---|---|---|---|---|---|---|---|---|
| L1 qwen3-235b | 65.22 | 62.02 | +3.20 | +3.76 | +1.15 | +0.72 | −2.43 | 0.975 → 0.971 |
| L2 llama-3.3-70b | 18.09 | 17.09 | +1.00 | −1.18 | +2.09 | +1.59 | −1.50 | 0.910 → 0.919 |
| L3 llama-4-maverick | 39.56 | 35.42 | +4.14 | +3.28 | +1.10 | +1.43 | −1.67 | 0.955 → 0.939 |
| L4 qwen3-32b | 22.46 | 18.05 | +4.41 | +2.35 | +2.50 | +1.58 | −2.01 | 0.895 → 0.880 |
| L5 qwen3-next-80b | 78.02 | 75.22 | +2.79 | +3.44 | +0.85 | +0.38 | −1.88 | 0.980 → 0.977 |
| mean | | | **+3.11** | +2.33 | +1.54 | +1.14 | −1.90 | |

Reading: the acceptance term is the largest. Most of it is not a change in the acceptance **rate**
(between −1.6 and +0.9 points); it comes from *which* questions are accepted. On TEST the accepted questions are
relatively cheaper for the teacher than on CAL. Draft cost and verify cost each add 1–2.5 pp. TEST
questions are longer, so drafts and verify inputs cost more per question. The teacher was also more
expensive per question on TEST, and this offsets about 1.5–2.4 pp.

**CAL versus TEST (label-free and labeled descriptives):**

| | CAL (200) | TEST (2,000) | change |
|---|---|---|---|
| question length (characters) | 223.4 | 234.1 | +4.8% |
| draft length (characters / words) | 903.8 / 162.9 | 941.1 / 169.4 | +4.1% / +4.0% |
| draft GPU cost per question (USD) | 2.135 × 10⁻⁵ | 2.440 × 10⁻⁵ | **+14.3%** |
| teacher cost per question, L1…L5 (USD × 10⁻⁴) | 2.45, 1.43, 2.70, 1.18, 3.24 | 2.65, 1.46, 2.78, 1.22, 3.60 | +1 to +11% |
| small-model accuracy | 0.940 | 0.955 | TEST is not harder for the small model |
| raw P(D=1), L1…L5 | .045 .055 .055 .060 .035 | .052 .045 .045 .039 .048 | mixed |

The draft cost grows more than the draft length (+14% vs +4%). Drafts are generated in batches of 48 and
each batch runs until its longest member stops, so a few long drafts raise the cost of the whole batch.
CAL 200 has only 5 batches, so its draft cost is a noisy estimate. *(My reading of the batch mechanism;
the per-batch seconds are in the draft files, the cause was not timed separately.)*

**Re-splits under exchangeability.** 1,000 re-splits of the pooled 2,200 questions (CAL 200 / TEST 2,000,
same LTT, each question keeps the per-question draft cost of its own batch):

| statistic | value |
|---|---|
| mean of the 5-teacher mean error | +0.18 pp (95% range −3.91 to +3.87) |
| P(mean error ≥ observed +3.11) | 0.066 |
| P(all 5 errors same sign) | **0.248** (0.067 if the five were independent) |
| P(all 5 positive) | 0.155 |
| mean pairwise correlation of the 5 errors | 0.35 |
| mean absolute error; P(MAE ≥ 2 pp) | 2.24 pp; **0.54** |

So, under exchangeability: (i) 5/5 same sign is common (25%) because the five teachers share one draft
set and one CAL draw; (ii) an MAE ≥ 2 pp happens in **54%** of re-splits, so the frozen < 2 pp rule with
CAL 200 would fail about half the time **even with an unbiased predictor**; (iii) the observed size
(+3.11) is in the upper 6.6% tail. That is an unlucky draw plus, possibly, a small systematic part.
These data cannot separate the two.

**Registered fix and how much it would have removed (exploratory).** Study 4 takes the draft cost from
1,000 UNLABELED drafts (SPEC §6), not from the 200 labeled ones. R3 had no UNLABELED block. The closest
label-free stand-in is the mean draft cost of the 2,000 TEST drafts, which needs no labels. With it, the five
errors become +1.95, −1.14, +3.01, +1.83, +1.85 pp: mean +1.50 (was +3.11), MAE 1.95 (was 3.11). That
removes about half the bias. The acceptance term remains. *(Exploratory: TEST drafts stand in for
UNLABELED drafts here; in Study 4 UNLABELED is a separate block.)*

## 2. Near-trivial guarantee

| teacher | raw D CAL (k/200) | CP90 upper | ACC-ALL certified on CAL 200? | raw D TEST [95% CP] | accept-all TEST risk | accept-all saving | n_cal needed (pooled rate) | VtE saving (TEST) | VtE TEST risk |
|---|---|---|---|---|---|---|---|---|---|
| L1 | 0.045 | 0.070 | no | 0.052 [0.043, 0.063] | 0.052 | 90.8% | never (pooled 0.0514 > ε) | 62.0% | 0.035 |
| L2 | 0.055 | 0.082 | no | 0.045 [0.036, 0.054] | 0.045 | 83.3% | 3,960 | 17.1% | 0.017 |
| L3 | 0.055 | 0.082 | no | 0.045 [0.036, 0.055] | 0.045 | 91.2% | 4,858 | 35.4% | 0.019 |
| L4 | 0.060 | 0.088 | no | 0.039 [0.031, 0.048] | 0.039 | 80.0% | 1,006 | 18.1% | 0.017 |
| L5 | 0.035 | 0.058 | no | 0.048 [0.039, 0.058] | 0.048 | 93.2% | 7,885 | 75.2% | 0.033 |

* ACC-ALL (LTT on a constant score) is **not certifiable** on CAL 200 for any teacher. So the "value added
  by verification" against a *certifiable* ACC-ALL equals the full VtE saving: 17–75 pp.
* But **accept-all without any check would have met the 5% risk target on TEST for 4 of 5 teachers**
  (0.039–0.048; L1 0.052). Accept-all saves 80–93%, against 17–75% for VtE. Against this uncertified
  accept-all, verification "costs" 18–66 pp of saving for 4 of 5 teachers.
* Certifying accept-all would need 1,006–7,885 CAL questions at the pooled rates, and is impossible for L1.
* In Study 2 GSM8K the same thing happened with the opposite sign. Raw D on the train-split CAL was
  0.032–0.038, so accept-all **was** certified on CAL 500 for 4 of 5 teachers. On the official test split its
  risk was 0.071–0.083, "clearly infeasible" (see `RIVAL_MATRIX.md`).

**Regime rule this implies.** The LTT certificate is informative only when raw P(D=1) is clearly above ε.
When raw D is close to ε (R3 GSM8K: 0.035–0.060), two things are true: the certificate mostly says "you
may accept almost everything", and whether accept-all is certifiable is decided by the size of CAL, not by
the verifier. Proposed reporting rule for Study 4 (not a SPEC change, exploratory): report the raw P(D=1)
of every cell with its 95% CP interval next to every certificate. Flag the cell **near-trivial** when the
lower bound of raw D is ≤ ε = 0.05. The Study 4 SPEC already makes ACC-ALL a rival (§4), so a near-trivial
cell cannot be counted as a VtE win unless VtE beats a certifiable ACC-ALL.

## 3. Small-only rivals on R3

**Inventory of the saved R3 artifacts** (`runs/advisor-revision/r3_20261127/`):

| artifact | content | gives |
|---|---|---|
| `inputs/{cal,test}.json` | 200 / 2,000 GSM8K train questions with gold | questions |
| `drafts/{cal,test}/NNNN.json` | draft **text**, truncation flag, GPU seconds per batch of 48 | P2 drafts, draft cost |
| `drafts/{cal,test}/p4_NNNN.npz` | prompt hidden mean (3,584-d), router seconds | P4 |
| `api/<teacher>/gsm8k_{cal,test}_{G,V}.jsonl` | teacher generate + verify calls | D, V5 (P2), teacher cost |
| `p4-scorers.json`, `predictions.json`, `report.json` | frozen Study 2 GSM8K DEV P4 scorers, CAL thresholds, TEST report | P4 result |

Not saved: S1–S6 features, the small self-verify log-odds, SC samples, any teacher short-answer call.

| rival | status on R3 | why |
|---|---|---|
| P1 | measured | direct teacher (cost reference) |
| P4 | **measured** in R3 (secondary) | VtE − P4 margin −9.6, −35.2, −8.9, −13.5, +9.5 pp (L1…L5) |
| ACC-ALL | **computed now** (no GPU) | §2 above: not certified, so it accepts nothing |
| P3 | not measured | needs S1–S6 from a small-model forward pass → optional GPU step B-R3 |
| P6 | not measured | needs the small self-verify log-odds → optional GPU step B-R3 |
| P5, P8 | not measured | no SC samples; out of the Study 4 rival set |
| P7, P9 | not measured | R3 made no teacher short-answer (S) call; computing them needs new paid API calls, which this phase does not allow |

**Prepared, not run: optional GPU step B-R3** (go word "R3 RIVALS", about 0.5 GPU hour, USD 0).
Code `src/vte_cascade/study4/b_r3.py`, wrapper `scripts/study4_b_r3.sh`. It runs one teacher-forced forward
pass over prompt + saved draft + judge suffix. There is no new generation. S1–S6 and the self-verify
log-odds are computed exactly as in Study 2 (`core.verifier.teacher_forced_batch`), and the pass resumes per
batch of 48. Then `python -m vte_cascade.study4.b_r3 analyse` (CPU) computes P3 and P6 with thresholds
from R3 CAL (P3 uses the frozen Study 2 GSM8K DEV scorer of the same teacher, as R3 did for P4) and
evaluates TEST once. Every output is labeled **retrospective**. Known limit: the drafts are saved as text,
so the answer tokens are re-encoded and may differ from the original ids in rare cases.

```bash
# on the RTX 3090 machine, in the repository root, after "R3 RIVALS"
bash scripts/study4_b_r3.sh /path/to/cuda/python cal
bash scripts/study4_b_r3.sh /path/to/cuda/python test
.venv/bin/python -m vte_cascade.study4.b_r3 analyse      # CPU; writes runs/study4/b_r3/b_r3_rivals.json
```

## 4. Shift: would a label-free check have flagged the breaks?

The measured breaks (`results/advisor-revision/shift.csv`): the VtE threshold certified on the Study 2
GSM8K CAL set (500, from the GSM8K **train** split) was applied unchanged to three targets. The risks below
are reproduced exactly by `a2_shift`. Label-free statistics compare the CAL scores with the target scores:
the KS statistic of the teacher's V5 log-odds and of the small self-verify score (P6), and a domain
classifier AUC. The classifier is a logistic regression on [S1–S6, P6, V5], with 5-fold cross-validated
CAL-versus-target probabilities.

| target | teachers | risk source → target | raw D source → target | small acc. source → target | KS(V5) | KS(P6) | domain AUC |
|---|---|---|---|---|---|---|---|
| GSM8K official test (n 1,319) | L1…L5 | 0.032–0.036 → 0.060–0.080 | 0.032–0.038 → 0.071–0.092 | 0.962 → 0.920 | 0.07–0.17 (p 0.066 for L2, ≤ 0.009 others) | 0.100 (p 0.001) | 0.58–0.60 |
| MATH-500 (n 500) | L1…L5 | → 0.126–0.258 | → 0.248–0.282 | → 0.764 | 0.30–0.49 (p < 10⁻⁶) | 0.406 (p < 10⁻⁶) | 0.91–0.92 |
| TriviaQA (n 1,000) | L1…L5 | → 0.308–0.517 | → 0.514–0.549 | → 0.488 | 0.32–0.42 (p < 10⁻⁶) | 0.379 (p < 10⁻⁶) | 1.00 |

Would a label-free check have flagged each shift? *(Retrospective; the flag rules were chosen now and
are exploratory.)*

* **Cross-dataset (MATH, TriviaQA): yes, in 10 of 10.** The domain AUC is 0.91–1.00, and both KS tests
  have p < 10⁻⁶. Any reasonable rule flags these.
* **In-distribution split change (GSM8K train → test): weakly, in 5 of 5 with the P6 KS test**
  (p = 0.001 at n 500 vs 1,319). The V5 KS test reaches p < 0.01 for 4 of 5, and the domain AUC is only
  0.58–0.60. A check with a pre-set level of 0.01 on the P6 KS test would have warned. The raw-D jump that
  caused the break (0.035 → 0.08) is a labeled quantity and cannot be seen label-free.
* Importance-weighted LTT: **not done** (SPEC: exploratory only; not needed for any registered step).

Consequence for Study 4: the sub-claim "the certificate does not survive shift" stays a *not claimed* item
(SPEC §1). Study 4 GATE and ROUTER-TRAIN come from the same pool and permutation, so the gate test is
exchangeable by design. The MATH-H B1 block (MATH test split) versus the train-split development blocks
is a known source change, already registered in SPEC §5.
