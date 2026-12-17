# SPEC (draft) - advisor revision of the VtE cascade

Status: **draft**, written 2026-11-25, before the evaluation stage of this revision runs.
Source of the requirements: the two-page advisor note `~/Downloads/ShrfI-1.pdf` (read as
page images; the text layer is a broken right-to-left extraction).

Frozen here: the cost unit, the traffic horizons, the risk level, the eligible baselines,
the margin, the pilot size, the split roles, and the order of the decision rule. Nothing in
this file may be changed after the TEST sets are read; a change needs a new version.

## 0. Scope and honesty rules

1. The five changes of the advisor note are implemented in the package
   `vte_cascade.deployment_feasibility` and the command group `vte deployment-feasibility`.
2. Money (USD per question) and serving time (seconds per question) are never mixed.
3. Label-free quantities (``D``, agreement, the teacher's accept rate) and gold-based
   quantities (absolute accuracy) are reported separately and never conflated.
4. The old fitted logistic verifier is never used to route in the new primary method. The
   score is the training-free "Yes" probability of the teacher's judge pass.
5. Unfavourable results are kept and reported.
6. The TEST sets of Study 2 were already used by Study 2. Every comparison that uses them is
   labelled **retrospective**. A new prediction hash does not make seen data untouched. A
   prospective claim needs de-duplicated untouched data; its split, seed, settings,
   comparison criteria and analysis are frozen before its TEST is opened (Section 7).

## 1. Change 1 - break-even volume and phase diagram

Reference model of the note:

    alpha > r_s + r_v            (economic condition per query)
    N* = n (1 + r_s + r_v) / (alpha - r_s - r_v)

with ``r_s = C_s / C_L`` and ``r_v = C_v / C_L``. ``n`` is the number of calibration
questions. The calibration cost is counted once: ``U_VtE = n (C_L + C_s + C_v)``.

Sanity case (the number of the note): ``n = 100``, ``r_s = 0.149``, ``r_v = 0.054``,
``alpha = 0.465`` gives ``N* = 459.1603...``; 460 post-calibration queries is the first
integer with a strictly positive net saving.

General model, used everywhere else:

    net_b(N) = N mean(C_b - C_VtE) - (U_VtE - U_b)

* ``mean(C_b - C_VtE)`` is computed from the accepted questions, not as
  ``alpha * mean(C_L)``.
* With a full teacher restart on reject, the saving against "always large" is
  ``mean(A C_L - C_s - C_v)``.
* The pilot, the calibration and the rivals' setup are each counted once. The pilot is the
  first ``n0`` questions of the calibration set (``pilot_is_subset_of_calibration``: true).
* A cold-start deployment pays the calibration; a deployment whose calibration is already
  sunk does not (both are reported).
* Exact ties (``alpha == r_s + r_v``) have no finite payback; a zero upfront cost gives a
  break-even at ``N* = 0``; a non-positive per-query saving has no payback at all.

Phase diagram: two axes, ``alpha`` (accept rate at the risk level) and ``r_v`` (verify cost
ratio), with ``r_s`` fixed at the measured value of the setting. Regions: "always large",
"our system (VtE)", "small model alone", "ordinary small-only cascade" (its measured
accept rate), and "speculative decoding" where it is eligible (local regime only). A second
panel sweeps the response length, because the verify cost ratio falls with the length of
the teacher's answer.

## 2. Change 2 - two realistic regimes

**API dollars (zero-GPU experiment).** Every number is replayed from the saved API cache.
Three cost notions are kept apart: the logged cost at the pinned endpoint's list price
(2026-11-12), the amount the provider actually billed, and a dated repricing with the
public price snapshot of 2026-11-16 (which lists the cheapest provider of each model and is
therefore a different tariff). The teacher generation is charged at the output price, the
verification pass at the input price, the small model at its own price. Speculative
decoding is **not an eligible rival** for an API customer (the customer cannot run a draft
model next to the teacher). This is a statement about the customer's access; it is not a
claim that the provider does not use speculative decoding internally.

The configuration "local small model + API teacher" is the measured Study 2 setup and is
**not** presented as an all-API deployment. The all-API variant (the small model charged at
the tariff of a named small API endpoint, with its measured token counts) is reported
separately.

**Cross-tokenizer / cross-family.** The saved local-Qwen small model and API-Llama teacher
are reused as hybrid evidence; this overlaps the API regime and is labelled as such. An
independent all-local pair (Qwen2.5-0.5B-Instruct -> Llama-3.1-8B-Instruct) is **not**
available offline: the collector and the dry-run plan are in `docs/advisor-revision/`, the run
needs an approved GPU. The claim "different tokenizers rule out speculative decoding" is
made for the shared-vocabulary form of speculative decoding only.

## 3. Change 3 - pre-deployment feasibility gate

Pilot: ``n0 = 50`` unlabeled questions from DEV (no gold labels; ``D`` needs only the two
models' answers). From the pilot: ``r_s``, ``r_v``, the agreement rate, the agreement
AUROC, the projected acceptance rate and the paired per-question saving, each with an
interval.

* The acceptance rate is projected with the Learn-then-Test rule on the pilot, not read off
  the AUROC. The AUROC is neither the acceptance rate nor a certificate.
* To avoid the selection bias of picking a threshold on the pilot and reporting its
  performance on the same questions, a two-fold split of the pilot is also reported: the
  threshold is calibrated on one half and the acceptance rate and the saving are measured
  on the other half.
* The decision rule has five lines, in this fixed order: (1) missing scores or a one-class
  AUROC -> *insufficient evidence*; (2) the lower bound of the per-query saving is not
  positive -> *no economic case: use the eligible baseline*; (3) the conservative break-even
  volume is above the traffic horizon -> *no economic case*; (4) otherwise -> *proceed to full
  calibration*, with the predicted saving and the conservative break-even volume; (5) a full
  deployment still needs the separate risk certificate on CAL.
* A non-positive lower bound on the saving never gets a finite payback volume promised.

## 4. Change 4 - teacher fidelity, training-free verifier, stress test

Fidelity: ``A`` is the accept indicator, ``D`` the label-free disagreement, ``Z_L`` and
``Z_s`` the correctness of the teacher and of the small model against gold.

    Delta = E[A (Z_L - Z_s)]  <=  E[A D]

The bound needs ``D = 0`` to imply equal correctness under the evaluation rule. Before it is
claimed, the audit checks: missing parses, the numeric tolerance, the normalisation of the
answers and, for code, the digest of the output. Fidelity, absolute accuracy, the
disagreement conditional on acceptance and the accepted disagreements per request are
reported separately.

Training-free verifier: the score is the teacher's "Yes" probability - the V5 log-odds of
the API runs, ``sigmoid(lo)`` of the local round-2 runs, ``V[:, 4]`` of round 1. The
top-k limitation (the first reply's top tokens only) and the missing-score policy (reject)
are documented. The fitted logistic verifier is reported for comparison only.

Stress test: a threshold locked on the source CAL set is applied **unchanged** to an
in-distribution control and to a shifted distribution (cross-dataset). The shifted set is
never revisited for calibration. Reported: risk, coverage, teacher-relative accuracy and
the cost prediction error.

## 5. Change 5 - predicted versus observed saving

Three task profiles with different structure: long multi-step reasoning (GSM8K, MATH-500),
knowledge QA with short answers (TriviaQA), and code transfer (HumanEval+/MBPP+). A
short/single-token response is covered by the response-length panel of the phase diagram
and by the measured TriviaQA answer lengths; a 32-token capped reply is never presented as
a one-token policy.

Prediction: DEV and CAL only (threshold by Learn-then-Test on CAL, costs from CAL).
Measurement: TEST with the threshold unchanged, behind the SHA-256 of the prediction file.

Reported per profile: the predicted and the observed saving against the same comparator, the
error in percentage points, the sign and winner agreement, and both the steady-state and the
setup-inclusive results (net saving at the traffic horizons). The advisor's 2-3 percentage
points are an example target; the frozen criterion in this file is
``margin_pp = 2.0`` and it is applied descriptively.

Cost bases are labelled separately: a replay of the logged component costs, the actual
endpoint billing, and a true live end-to-end latency measurement.

## 6. Frozen settings

    cost_unit = usd            (seconds reported separately for the local regime)
    primary_epsilon = 0.05     (0.03 and 0.10 also reported)
    n0_pilot = 50
    calibration_sizes = 100
    traffic_horizons = 100, 500, 1000, 10000
    margin_pp = 2.0
    eligible baselines = always large, ordinary small-only cascade, speculative decoding
                            (speculative decoding is ineligible in the API regime)
    price snapshot = runs/market_map/prices_snapshot_2026-11-16.json (dated 2026-11-16)

## 7. Prospective claim (not executed in this revision)

The official GSM8K TEST (1319 rows) was used by Study 2; the MATH-500 and TriviaQA TEST
sets were used as well. A prospective claim therefore needs data that no run has seen. The
proposal (split, seed, settings, comparison criteria, analysis) is frozen in
`docs/advisor-revision/PROSPECTIVE.md` and is **not** executed here: it needs approved GPU
and API budget.

## 8. The registration record of this revision

The prediction file of this revision is `runs/advisor-revision/prediction_advisor.json`; its
SHA-256 is written to `runs/advisor-revision/STATUS.txt` when it is written and is checked
by the evaluation stage before any TEST row is read. A copy is kept in
`preregistration/advisor-revision/prediction_advisor.json`.

The TEST sets of Study 2 had already been used by Study 2 when this file was written, so
this prediction file is a *registration of a retrospective comparison*, not a
pre-registration of a fresh evaluation. The prospective protocol is in
`docs/advisor-revision/PROSPECTIVE.md`.
