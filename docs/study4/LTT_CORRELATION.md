# LTT error correlation: why Study 2 P6 failed in 5 of 5 MATH settings (advisor D2)

**Status: retrospective (Phase A, 2026-12-14).** Saved Study 2 data only. CPU only. No API call.
Nothing here changes a registered result of Study 2 or R3.
Code: `src/vte_cascade/study4/phase_a.py` (`a1`, `a2_errors`). Command: `python -m vte_cascade.study4.phase_a`.
Outputs: `results/study4/phaseA/a1_settings.csv`, `a1_phi_P6.csv`, `a1_phi_P6_cal500.csv`, `a1_a2.json`.
Update 2026-12-14 (owner request): the re-splits are also run with n_cal = 500 / TEST = 500, the real Study 2
sizes (`python -m vte_cascade.study4.phase_a --a1-only`; same seeds, same permutations; the n_cal = 300
numbers are unchanged), and §(f) gives the MATH-500 sampling source. Second update the same day (owner
request): §(b3), a population bootstrap that separates the LTT guarantee from TEST noise and from the
finite-pool split. Everything in this file is **retrospective** (Study 2 outcomes already seen).
Cross-check: the owner's script `regime_gate/checks/p6_ltt_check.py` was run unchanged on `runs/study2`. It
imports `mathtask` from `/tmp/ana`, which does not exist on this laptop, so a 1-line shim gave it the
repository's `boxed_content` and `math_equal`. Its output (`results/study4/phaseA/a1_owner_check_p6_ltt_output.txt`)
matches the numbers below exactly: CAL risk 0.034–0.036, TEST 0.056–0.062, re-split violation 0.072–0.094.

## Answer in one paragraph

The five P6 violations are **five strongly linked results of one shared draw**, not five independent
failures. The five MATH settings share the same 500 CAL and 500 TEST questions. The P6 score is the small
model's own Yes/No log-odds. It does not depend on the teacher, so all five settings rank the questions in
the same order, and their five accept sets are nested. Every observed TEST risk (0.056–0.062, 28–31 of 500)
has a 95% Clopper–Pearson interval that contains 0.05 (lower ends 0.038–0.043).

**The LTT guarantee holds at the real sizes; the 11–13% rate is TEST noise.** The table compares three
ways to count a "violation" (risk above ε = 0.05) for P6 at n_cal 500, the Study 2 size:

| design | what counts as a violation | P6 per setting | all five together | if independent |
|---|---|---|---|---|
| complementary split (1,000 splits; CAL 500 + TEST = the other 500) | TEST risk > 0.05 | 11.2–13.1% | 1.6% | 2.4 × 10⁻⁵ |
| population bootstrap (2,000 draws with replacement from the 1,000 questions) | **true risk** (risk of t̂ on all 1,000) > 0.05 | **4.6–6.7%** (every 95% CP upper end ≤ 7.8%) | **0.3%** (6/2000) | 5.2 × 10⁻⁷ |
| same draws, plus an independent TEST of 500 (with replacement) | TEST risk > 0.05 | 11.3–11.9% | 1.4% | 2.1 × 10⁻⁵ |

Plain reading:
* The **true** risk of the chosen threshold exceeds 5% in 4.6–6.7% of draws, below δ = 10% in every setting.
  This is what LTT promises, and it holds.
* An **independent** 500-question TEST, with no link to CAL, still shows TEST risk above 5% in 11.3–11.9% of
  draws, about the same as the complementary split (11.2–13.1%; per-setting differences −0.7 to +1.5
  points, within the Monte Carlo noise of about ±1 point). So the finite-pool split (an easy CAL forcing a
  hard TEST) explains at most about 1–2 points of the excess. The rest, 5–7 points, is the sampling
  noise of a 500-question TEST: a threshold with true risk 0.037 on average often shows 0.05+ on 500
  questions.
* The joint 5/5 event stays rare (0.3% on true risk, 1.4–1.6% on TEST risk) and stays hundreds to thousands
  of times more likely than under independence.

So the owner's hypothesis (finite-pool split) is **not** the main cause; TEST noise is. VtE (P2) gives the
same picture (true 5.0–7.5%, independent TEST 11.5–12.4%). With n_cal 300 the true-risk violation is
4.0–5.6% (P6). A simultaneous guarantee for all five settings (δ/5 = 0.02) costs 2.2–8.0 points of P6
acceptance and would not have removed the event on this fixed split: one setting still had TEST risk 0.056.

## (a) Shared draws and nested accept sets

| fact | value |
|---|---|
| CAL / TEST size, shared by all 5 MATH settings | 500 / 500 (same question IDs; same `small/math_{cal,test}` files) |
| P6 CAL scores identical across the 5 settings | yes (`np.array_equal`) |
| P6 TEST scores identical across the 5 settings | yes |
| TEST accept sets nested (sorted by threshold, each ⊂ the next) | yes |
| mean pairwise phi of the TEST D labels across teachers | 0.80 (the teachers disagree with the same wrong small answers) |

The only thing that differs between settings is the D label (whether the small answer equals that
teacher's answer), and those labels are strongly correlated (phi 0.80). So the five settings differ only in
where their thresholds fall on one shared ranking.

## (b) 1,000 shared re-splits (ε = 0.05; n_cal = 300 and n_cal = 500, TEST = the other half)

The split convention is that of `core.ltt.resplit_test`: split j uses `default_rng(5000 + j)`, CAL = the
first n_cal of the first half, TEST = the second half (500). **The same split is used for all five
settings**, as in the real study. n_cal = 300 is the `core.ltt.resplit_test` convention (used in Study 2's
`guarantee_resplit_*.csv`); n_cal = 500 is the real Study 2 CAL size. Both use the same permutations. The
table columns "re-split violation" and "re-split mean risk" are for n_cal = 300.

| setting | teacher | P6 t̂ (CAL 500) | CAL risk | TEST risk (k/500) | 95% CP interval of TEST risk | TEST accept | raw D TEST | re-split violation | re-split mean risk |
|---|---|---|---|---|---|---|---|---|---|
| L1 | qwen3-235b-a22b-2507 | 5.250 | 0.036 | 0.056 (28) | [0.038, 0.080] | 0.632 | 0.270 | 0.072 | 0.032 |
| L2 | llama-3.3-70b | 5.938 | 0.036 | 0.062 (31) | [0.043, 0.087] | 0.586 | 0.282 | 0.094 | 0.032 |
| L3 | llama-4-maverick | 4.688 | 0.036 | 0.058 (29) | [0.039, 0.082] | 0.660 | 0.248 | 0.089 | 0.033 |
| L4 | qwen3-32b | 5.000 | 0.036 | 0.060 (30) | [0.041, 0.085] | 0.648 | 0.262 | 0.082 | 0.032 |
| L5 | qwen3-next-80b | 4.563 | 0.034 | 0.056 (28) | [0.038, 0.080] | 0.672 | 0.252 | 0.085 | 0.032 |

Per-setting violation rate (TEST risk > 0.05) with its 95% CP interval over the 1,000 splits, and the mean
TEST risk:

| setting | P6, n_cal 300 | P6, n_cal 500 | P6 mean risk 300 → 500 | P2 (VtE), n_cal 300 | P2 (VtE), n_cal 500 |
|---|---|---|---|---|---|
| L1 | 0.072 [0.057, 0.090] | **0.131 [0.111, 0.154]** | 0.032 → 0.037 | 0.069 [0.054, 0.087] | 0.096 [0.078, 0.116] |
| L2 | 0.094 [0.077, 0.114] | **0.114 [0.095, 0.135]** | 0.032 → 0.037 | 0.079 [0.063, 0.097] | **0.128 [0.108, 0.150]** |
| L3 | 0.089 [0.072, 0.108] | **0.112 [0.093, 0.133]** | 0.033 → 0.037 | 0.075 [0.059, 0.093] | **0.127 [0.107, 0.149]** |
| L4 | 0.082 [0.066, 0.101] | **0.114 [0.095, 0.135]** | 0.032 → 0.037 | 0.077 [0.061, 0.095] | 0.086 [0.069, 0.105] |
| L5 | 0.085 [0.068, 0.104] | **0.125 [0.105, 0.147]** | 0.032 → 0.037 | 0.063 [0.049, 0.080] | 0.096 [0.078, 0.116] |

Bold = above δ = 0.10. Joint behaviour of the violation indicators over the same 1,000 splits:

| method, n_cal | mean off-diagonal phi | P(all 5 violate) [95% CP] | product of the 5 marginals | P(at least 1 violates) | same, if independent |
|---|---|---|---|---|---|
| P6 (small self-verify), 300 | 0.32 | **0.004** [0.001, 0.010] | 4.2 × 10⁻⁶ | 0.223 | 0.357 |
| P6, 500 | 0.34 | **0.016** [0.009, 0.026] | 2.4 × 10⁻⁵ | 0.299 | 0.470 |
| P2 (VtE, teacher's V5), 300 | 0.15 | 0.001 [0.000, 0.006] | 2.0 × 10⁻⁶ | 0.256 | 0.314 |
| P2, 500 | 0.17 | 0.003 [0.001, 0.009] | 1.3 × 10⁻⁵ | 0.346 | 0.431 |

The 5×5 phi matrix of P6 has off-diagonal values 0.17–0.60 at n_cal 300 (`a1_phi_P6.csv`) and 0.19–0.55 at
n_cal 500 (`a1_phi_P6_cal500.csv`). VtE's indicators are less correlated (mean 0.15–0.17): its score comes
from a different teacher in each setting, so only the questions are shared, not the ranking.

Why the rate rises from n_cal 300 to 500 (my reading, not a separate test): with more CAL questions the
fixed-sequence test certifies a lower threshold, so the mean TEST risk moves from 0.032 to 0.037, closer
to ε. A 500-question TEST then lands above 0.05 more often from sampling noise alone. §(b2) separates
this noise from the certificate.

## (b2) Violation of the threshold's pool risk (exploratory)

Same splits and thresholds. Here a violation is "the risk of t̂ on all 1,000 questions (CAL + TEST) is
above 0.05", so the 1,000 questions are treated as the population and the TEST noise is removed. This is a
lenient measure, especially at n_cal 500, where CAL is half of that population and t̂ was chosen on it.

| method, n_cal | per-setting violation of the pool risk | P(all 5) | P(at least 1) |
|---|---|---|---|
| P6, 300 | 0.024–0.031 | 0/1000 | 0.092 |
| P6, 500 | 0.008–0.017 | 1/1000 | 0.044 |
| P2, 300 | 0.017–0.025 | 0/1000 | 0.085 |
| P2, 500 | 0.006–0.030 | 0/1000 | 0.074 |

On this measure every setting is far within δ = 0.10 at both sizes.

## (b3) Population bootstrap (owner request 2026-12-14; retrospective)

The 1,000 pooled MATH questions (Study 2 CAL + TEST) are taken as the population. Replicate r
(r = 0 … 1,999; `default_rng((20261215, n_cal, r))`) draws CAL of n_cal questions **with replacement** and an
independent TEST of 500 with replacement. The same draws are used by all five settings, as in the real
study. t̂ = `core.ltt.ltt_threshold` on CAL (ε 0.05, δ 0.10, same 201-level grid, fixed sequence). True
risk = risk of t̂ on all 1,000 questions. Code `phase_a.population_bootstrap`; JSON keys `popboot_*` in
`a1_a2.json`. A known limit: bootstrap CAL samples contain repeated questions, so they are slightly less
varied than a real CAL of the same size.

Violation rate per setting, 2,000 replicates, with 95% CP interval:

| setting | P6 true, n_cal 500 | P6 TEST, n_cal 500 | TEST − true | P6 true, n_cal 300 | P6 TEST, n_cal 300 | P2 true, n_cal 500 | P2 TEST, n_cal 500 |
|---|---|---|---|---|---|---|---|
| L1 | 0.054 [0.045, 0.065] | 0.116 [0.102, 0.130] | +0.062 | 0.049 [0.040, 0.059] | 0.085 [0.073, 0.098] | 0.051 [0.041, 0.061] | 0.124 [0.110, 0.140] |
| L2 | 0.067 [0.056, 0.078] | 0.115 [0.101, 0.130] | +0.049 | 0.056 [0.046, 0.066] | 0.085 [0.073, 0.098] | 0.075 [0.064, 0.088] | 0.123 [0.109, 0.139] |
| L3 | 0.046 [0.037, 0.056] | 0.119 [0.105, 0.134] | +0.073 | 0.040 [0.032, 0.050] | 0.083 [0.071, 0.096] | 0.050 [0.041, 0.060] | 0.119 [0.105, 0.134] |
| L4 | 0.051 [0.041, 0.061] | 0.116 [0.102, 0.131] | +0.066 | 0.042 [0.033, 0.051] | 0.086 [0.074, 0.099] | 0.065 [0.055, 0.077] | 0.119 [0.106, 0.135] |
| L5 | 0.062 [0.052, 0.074] | 0.113 [0.099, 0.128] | +0.051 | 0.045 [0.036, 0.055] | 0.084 [0.072, 0.096] | 0.053 [0.044, 0.064] | 0.115 [0.101, 0.130] |

Mean true risk of t̂: P6 0.037 (n_cal 500), 0.032 (n_cal 300). Joint behaviour:

| method, n_cal, measure | P(all 5) [95% CP] | product of marginals | P(at least 1) | same, if independent | mean phi |
|---|---|---|---|---|---|
| P6, 500, true | 0.0030 [0.0011, 0.0065] (6/2000) | 5.2 × 10⁻⁷ | 0.165 | 0.250 | 0.29 |
| P6, 500, TEST | 0.0140 [0.0093, 0.0202] (28/2000) | 2.1 × 10⁻⁵ | 0.293 | 0.459 | 0.35 |
| P6, 300, true | 0.0045 [0.0021, 0.0085] (9/2000) | 2.0 × 10⁻⁷ | 0.146 | 0.210 | 0.28 |
| P6, 300, TEST | 0.0060 [0.0031, 0.0105] (12/2000) | 4.3 × 10⁻⁶ | 0.217 | 0.357 | 0.35 |
| P2, 500, true | 0 [0, 0.0018] (0/2000) | 6.6 × 10⁻⁷ | 0.222 | 0.262 | 0.10 |
| P2, 500, TEST | 0.0035 [0.0014, 0.0072] (7/2000) | 2.5 × 10⁻⁵ | 0.386 | 0.473 | 0.16 |
| P2, 300, true | 0 [0, 0.0018] (0/2000) | 2.0 × 10⁻⁷ | 0.188 | 0.215 | 0.09 |
| P2, 300, TEST | 0.0005 [0, 0.0028] (1/2000) | 3.2 × 10⁻⁶ | 0.283 | 0.341 | 0.12 |

Comparison with the complementary split of §(b), in plain words. In §(b) CAL and TEST are the two halves of
one fixed set of 1,000, so a CAL that happens to be easy leaves a TEST that is hard, and that pushes the
TEST risk up. If this link were the main cause, removing it should bring the TEST-risk rate down a lot.
It does not: with an independent TEST the rate is 11.3–11.9% instead of 11.2–13.1%. What does bring the
rate down is measuring the true risk instead of a 500-question estimate of it: 4.6–6.7%. So, at n_cal 500,
**LTT's guarantee is met in every setting (true-risk violation < δ = 0.10)**, and the excess seen on TEST
comes from TEST sampling noise. Note that the §(b2) pool-risk measure (0.8–1.7%) was too lenient, because
its CAL questions were half of the "population"; §(b3) replaces it as the main check.

## (c) How much of the excess is TEST sampling noise

The observed TEST risks are 28–31 accepted disagreements out of 500. Every 95% Clopper–Pearson interval
contains 0.05, and the lower ends are 0.038–0.043. The mean re-split risk is 0.032 for every setting. So
the fixed split is a draw about 2.4–3.0 points above the average risk, and n = 500 alone allows that size of
difference. A TEST risk above ε on a single draw is therefore not evidence against the certificate. The
certificate is a statement about the share of draws whose **true** risk exceeds ε (≤ δ = 0.10). The share
of draws whose **500-question TEST** risk exceeds ε is 0.072–0.094 at n_cal 300 and 0.112–0.131 at n_cal 500;
the share whose **true** risk exceeds ε in the population bootstrap (§(b3)) is 0.040–0.056 and 0.046–0.067.

## (d) The same reading for VtE L2 and for R3

* **VtE, L2 MATH (Study 2):** TEST risk 0.054 (27/500). 95% CP interval [0.036, 0.078] contains 0.05.
  Re-split violation 0.079 at n_cal 300 (this equals `results/study2/tables/guarantee_resplit_P2.csv`),
  mean risk 0.032; **0.128 at n_cal 500**. Population bootstrap at n_cal 500: true-risk violation 0.075,
  independent-TEST violation 0.123. Same reading: one shared draw; the guarantee holds on true risk, the
  500-question TEST estimate exceeds δ because of its noise.
* **R3's five same-sign prediction errors** (all five teachers share CAL 200, TEST 2,000 and one set of
  drafts). Errors predicted − observed: +3.20, +1.00, +4.14, +4.41, +2.79 pp (mean +3.11). Over 1,000
  re-splits of the pooled 2,200 questions (CAL 200 / TEST 2,000, each question keeps the draft cost of its
  own GPU batch), the five errors have a mean pairwise correlation of 0.35. **P(all five have the same sign)
  = 0.248**, against 0.067 if they were independent. So 5/5 same sign is a common outcome of one shared draw,
  not five confirmations. The **size** is less common: a mean error ≥ +3.11 pp happens in 6.6% of re-splits
  (mean over re-splits +0.18 pp, 95% range [−3.9, +3.9]). Details and the cost decomposition are in
  `R3_WEAK_SPOTS.md` §1.

## (e) Cost of a simultaneous guarantee over the five settings (δ/5 = 0.02, Bonferroni)

Same 201-level grid, same fixed-sequence test, same `score ≥ t` rule; only the one-sided Clopper–Pearson
level changes (`phase_a.ltt_delta`, tested equal to `core.ltt.ltt_threshold` at δ = 0.10).

| setting | P6 t̂ δ=0.10 → 0.02 | TEST accept | TEST risk | P2 t̂ δ=0.10 → 0.02 | TEST accept | TEST risk |
|---|---|---|---|---|---|---|
| L1 | 5.25 → 5.84 | 0.632 → 0.594 | 0.056 → 0.048 | 1.00 → 2.50 | 0.690 → 0.646 | 0.038 → 0.026 |
| L2 | 5.94 → 6.78 | 0.586 → 0.506 | 0.062 → 0.040 | 1.75 → 2.25 | 0.576 → 0.564 | 0.054 → 0.052 |
| L3 | 4.69 → 5.13 | 0.660 → 0.638 | 0.058 → 0.050 | 5.50 → 7.50 | 0.650 → 0.610 | 0.032 → 0.028 |
| L4 | 5.00 → 5.38 | 0.648 → 0.626 | 0.060 → **0.056** | 1.00 → 1.00 | 0.626 → 0.606 | 0.032 → 0.030 |
| L5 | 4.56 → 5.13 | 0.672 → 0.638 | 0.056 → 0.050 | 0.75 → 2.00 | 0.738 → 0.714 | 0.042 → 0.032 |

In re-splits with δ = 0.02 at n_cal 300, P6 violates in 2.1–3.1% of splits per setting, and in 8.9% of
splits at least one of the five violates (VtE: 11.0%). At n_cal 500: P6 3.7–4.1% per setting, at least one
in 11.9% (VtE: 3.4–5.9%, at least one in 15.9%). So even the Bonferroni version exceeds 0.10 for the family
on the TEST-risk measure at the real sizes, again because of TEST noise. Cost: 2.2–8.0 points
of acceptance for P6 and 1.2–4.4 points for VtE on this split. Even with this correction, L4 P6 has TEST
risk 0.056 on the fixed split, which again shows that a single shared draw cannot be removed by a stricter
threshold.

## What this changes for Study 4

* Study 4 reports risk claims **per cell**, with the δ = 0.10 meaning stated in words. Several cells that
  share the same GATE questions (the three teachers of one task share the draft and the small-model scores
  of P3, P4, P6 and ACC-ALL) are **not** independent evidence. That is already in SPEC §7 (H-R1 note) and in
  the selection rule ("two cells on the same questions never count as two wins").
* The Bonferroni version is reported as a sensitivity only. It is not a SPEC rule, and SPEC §11 does not
  allow it to be added now.

## (f) How MATH-500 was drawn (CAL/TEST exchangeability)

Study 2 MATH did **not** split one pool at random. CAL = positions 300:800 of `default_rng(0).permutation` of
the 4,500 MATH test problems that are not in MATH-500 (`configs/study2/settings.json`, `tasks/loaders.py`).
TEST = MATH-500 (`HuggingFaceH4/MATH-500`).

Source of MATH-500: H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, T. Lee, J. Leike,
J. Schulman, I. Sutskever, K. Cobbe, "Let's Verify Step by Step", arXiv:2305.20050 (v1, 31 May 2023),
<https://arxiv.org/abs/2305.20050>, Appendix C "Evaluation" (p. 18 of the arXiv PDF), verbatim:

> "In order to avoid the risk of over-fitting on the 7,500 MATH training problems, we expanded the training
> set to include 4,500 MATH test split problems. We therefore evaluate our models only on the remaining 500
> held-out problems. We selected these 500 test problems uniformly at random. In Figure 5, we show that the
> distribution of difficulty levels and subjects in this subset is representative of the MATH test set as
> a whole."

The same sentence ("We selected these 500 test problems uniformly at random, and we believe they are
representative of the test set as a whole.") is quoted in the README of <https://github.com/openai/prm800k>
(section "MATH Splits"). The Hugging Face card of `HuggingFaceH4/MATH-500` says only that it is the subset
"that OpenAI created in their Let's Verify Step by Step paper"; it gives no selection method. No source says
the draw was stratified, and none gives a seed or code for it (not found in Appendix C, the README or the card).

Consequence: if the authors' statement holds, TEST is a uniform random 500 of the 5,000 MATH test
problems, and CAL is a uniform random 500 of the remaining 4,500. Both are then uniform random disjoint
subsets of the same 5,000, so CAL and TEST are exchangeable, which is what LTT and the re-splits assume.
Check (exploratory, subject only, from the question IDs; no labels used): the CAL and TEST subject counts
do not differ (χ² = 3.63, df 6, p = 0.73). Difficulty level was not checked (the saved files do not carry it).
Limit (my inference, not tested): MATH-500 is a widely used benchmark, so the models may have seen it in
training more often than the other 4,500 problems. That would break exchangeability in the D labels
without changing the subject mix.

## Paragraph for the paper

> In Study 2, the small model's self-verification cascade (P6) exceeded the 5% risk target on the TEST set
> for all five MATH teachers (TEST risk 0.056–0.062; each 95% Clopper–Pearson interval contains 0.05).
> These are five strongly linked results of one shared draw, not five independent failures: all five
> settings used the same 500 calibration and 500 test questions, and the P6 score depends only on the
> small model, so the five accept sets are nested subsets of one ranking. The test set is MATH-500, which
> its authors drew uniformly at random from the MATH test set [Lightman et al., 2023, App. C]; the
> calibration set is a random draw from the remaining 4,500 problems, so the two sets are exchangeable if
> that draw was uniform as stated. In a retrospective population bootstrap over the 1,000 questions
> (2,000 draws with replacement, Study 2 sizes), the true risk of the calibrated threshold exceeded 5% in
> 4.6–6.7% of draws per setting, within the 10% the guarantee allows. A 500-question test set drawn
> independently of calibration showed a test risk above 5% in 11–12% of draws, almost the same as random
> complementary re-splits (11–13%), so this excess is test-set sampling noise and not a failure of the
> calibration. All five settings exceeded the target together in 0.3% of draws on true risk (1.4% on
> test risk), rare but several thousand (several hundred) times more often than independence would
> imply. A simultaneous guarantee over the five settings (δ/5) would have cost 2–8 points of acceptance
> and would still have left one violation on this split. We therefore report risk guarantees per
> setting, state that a single test estimate of risk is noisy at n = 500, and do not count settings that
> share questions as independent replications.
