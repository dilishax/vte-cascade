# Prospective protocol (frozen before the data is opened)

The TEST sets of Study 2 (the official GSM8K TEST of 1319 rows, MATH-500 and the first
1000 TriviaQA validation rows) were already used by Study 2 itself. Every comparison of
this revision that uses them is **retrospective**: a new prediction hash does not make
seen data untouched.

This file freezes a prospective protocol on data that **no run has seen**. It is written
before the data is loaded and before any call is made. It is executed only after an
approval (see `RUNBOOK.md`, stage R3); until then it is a plan, not a result.

## 1. The data

The GSM8K **train** rows outside the 540-row pool of Study 1.

* The pool of Study 1 is `default_rng(0).permutation(7473)[:540]` of the GSM8K train
  split (DEV 100, CAL 200, TEST 240). The remaining **6933** train rows were never used
  by any stage of Studies 1-3.
* The official GSM8K TEST is **not** used here (it was used by Study 2).

## 2. The split (frozen)

```
rows   = the GSM8K train rows whose index is not in the 540-row pool
sample = default_rng(20261125).permutation(len(rows))[:2200]
CAL    = sample[:200]        (the calibration set of the threshold)
TEST   = sample[200:2200]    (the evaluation set, opened once)
```

2200 rows, because the measured precision of the per-question saving is about 6
percentage points at 240 rows and about 1.2 points at 1319 rows, so 2200 rows resolve a
margin of about 2 percentage points (the frozen margin of the draft SPEC).

## 3. What is run (frozen)

For every row and every one of the five Study 2 teachers:

1. the small model answers (the local Qwen2.5-7B of Study 2, greedy, the same settings);
2. the teacher answers (its own prompt, greedy, the same settings);
3. the teacher verifies the small answer in one judge pass (the V5 log-odds).

`D` is recomputed for the pair. The score is the training-free one (the "Yes"
probability). The threshold is calibrated on CAL with Learn-then-Test at the risk level
of the primary setting (0.05); the delta is 0.10; the candidate grid is the 201-level
quantile grid of the CAL set.

## 4. The comparison criteria (frozen, before the TEST is opened)

* **Primary:** the sign of the per-question saving of the cascade against "always large"
  (the teacher restarts fully on reject; the saving is `mean(A C_L - C_s - C_v)`), per
  teacher and per dataset, with the paired bootstrap of the rows.
* **Margin:** the signed error of the predicted saving (the model applied to CAL) against
  the measured saving must be below **2.0 percentage points** in absolute value. This is
  the frozen criterion of the draft SPEC; the note's "2 to 3 percentage points" is an
  example, not a licence to change the criterion afterwards.
* **Fidelity:** the realised risk (the accepted disagreements) must stay at or below the
  risk level on the TEST set, and `Delta <= E[A D]` must hold.
* **Pass rule:** the margin criterion holds for every teacher of the primary dataset and
  the sign of the saving is right for every teacher. A single failure is reported; the
  criterion is not weakened afterwards.

## 5. What is forbidden

* re-opening the TEST set after seeing its result, or revisiting it to choose a
  threshold, a method, a dataset or a pass rule;
* selecting the teachers, the rows or the analysis after the TEST is opened;
* reusing the Study 2 prediction file for this comparison.

## 6. The cost

About 0.90 USD of API calls (1000 rows x 2 calls x 5 teachers at the tariffs of
2026-11-12) and about 30 GPU minutes for the small model. The caps are in `RUNBOOK.md`.
