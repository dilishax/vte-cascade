# Study 4, Phase A report (2026-12-14)

CPU only, USD 0, no paid call, no GPU inference, no new labels. Free metadata only: the OpenRouter
endpoint lists. Every analysis of earlier outcomes is **retrospective**. Repository
`vte-cascade-study4`, commits `832fe22` … (see `git log`). Run log `docs/study4/RUNLOG.md`.

## What was done

| step | output | result |
|---|---|---|
| A0 setup | `docs/study4/SPEC.md` (= `regime_gate/SPEC_STUDY4.md` + Phase A edits), `SPEC_CHANGES_PHASE_A.md`, `SPEC_PHASE_A.diff` | repository clean at start (HEAD `8db457a`) |
| A0 code | `study4/regime.py` (new), `gate.py`, `api.py`, `tasks.py`, `configs/study4/teachers.json` | 3 teachers / 6 cells; ACC-ALL; P9 in the probe; 5-fold cross-fitting; locks L0/L1 (write once + SHA-256 + `ots` + commit); GATE evaluator that refuses without a committed, matching L1; ±2 pp labels; H-R1…H-R5 and the verdict; spend guard (stop 9.50, re-quote stop 8.50) |
| A0 Phase B tools (not run) | `study4/local.py` + `scripts/study4_gpu.sh` (B3 GPU drafts), `study4/run_gate.py` (B0–B7 driver), `study4/b_r3.py` + `scripts/study4_b_r3.sh` (optional B-R3) | tested offline only |
| A1 | `docs/study4/LTT_CORRELATION.md` | P6 5/5 = five strongly linked results of one shared draw (below) |
| A2 | `docs/study4/R3_WEAK_SPOTS.md` | R3 errors, near-trivial guarantee, rivals inventory, shift |
| A3 | `docs/study4/RIVAL_MATRIX.md`, `results/study4/phaseA/rival_matrix.csv` | 25 earlier settings × 11 rows; D4 rule applied |
| A4 | `docs/study4/REGIME_MAP.md`, `regime_map.png/.pdf/.csv` | 18/19 registered-number labels correct |
| A5 | SPEC Appendix A, `price_snapshot_2026-12-14.json`, raw replies in `prices/` | pinned endpoints unchanged |
| A6 | this report, `GOZARESH_FA.md`, `docs/study4/APPROVAL_TEMPLATE.txt` | |

**Tests.** Start of session, unit group (`-m "not models and not data and not datasets"`): 215 passed,
9 failed, 10 not collected, 2 skipped. Every failure comes from the environment: no torch/evalplus in this
venv, no `runs/study1`, and R1 file names. End of session: **40 Study 4 tests pass**
(`tests/test_study4_*.py`, was 26). Full unit group at the end: 229 passed (215 + 14 new), with the same 9 failed and 10 not collected for the same environment reasons.
Lint (ruff) is clean for `study4`. Two real bugs were found by the new tests and fixed before any use:
H-R1 counted M as a quantity, and the B3 driver imported GPU code before refusing a reserved block.

## Key numbers

* **A1 (D2; updated 2026-12-14 twice; retrospective).** The five Study 2 MATH settings share CAL 500 /
  TEST 500, and the P6 score is identical in all five (checked), so the accept sets are nested: five
  strongly linked results of one shared draw. The TEST risks 0.056–0.062 all have 95% CP intervals that
  contain 0.05. Complementary re-splits (TEST risk > 0.05): 0.072–0.094 per setting with n_cal 300,
  0.112–0.131 with n_cal 500. **Population bootstrap** (2,000 draws with replacement from the 1,000
  questions, n_cal 500): **true-risk violation 0.046–0.067 per setting (< δ in all five)**, while an
  independent 500-question TEST still shows 0.113–0.119. So the excess is TEST sampling noise, not the
  finite-pool split and not LTT. P(all five): 0.003 on true risk (vs 5.2 × 10⁻⁷ independent), 0.014 on
  TEST risk, 0.016 in complementary splits. MATH-500 was drawn "uniformly at random" from the MATH test
  set (Lightman et al. 2023, arXiv:2305.20050, App. C); CAL is a random 500 of the other 4,500, so CAL
  and TEST are exchangeable if that holds (subject mix CAL vs TEST: χ² p = 0.73).
* **A2 (R3).** The mean error +3.11 pp splits into acceptance +2.33, draft cost +1.54, verify cost +1.14
  and teacher cost −1.90. The draft cost per question was 14% higher on TEST. Under exchangeable re-splits,
  P(5/5 same sign) = 0.248 and **P(MAE ≥ 2 pp) = 0.54 even for an unbiased predictor**, and a mean error
  ≥ 3.11 has probability 0.066. A label-free draft cost (the UNLABELED fix) would have halved the bias
  (mean +1.50; exploratory). Accept-all is not certifiable on CAL 200 (n_cal needed 1,006–7,885, never
  for L1), yet its TEST risk was ≤ 0.05 for 4 of 5 teachers with 80–93% saving. That is a near-trivial
  regime. A label-free shift check flags 10/10 cross-dataset shifts (domain AUC 0.91–1.00) and 5/5 GSM8K
  train→test shifts only through the P6 KS test (p = 0.001; AUC 0.58–0.60).
* **A3 (D3, D4).** P9 is not measured in any earlier setting: 0 of 26,095 saved Study 2 short answers have
  logprobs, and R3/Study 1 made no short-answer call. The Study 2 recompute equals `cost.csv` for all 105
  ratios. With the D4 rule, Study 2 L5 MATH is a TIE (−1.1 pp, P6 kept). In 3 Study 2 GSM8K settings every
  rival and VtE are clearly infeasible, so the comparison there is "not comparable".
* **A4 (D1).** Observed labels: RIVAL-PAYS 11, NO-SAVING 8, not comparable 3, VTE-PAYS 2, TIE 1. The
  registered numbers give the right label in 18/19 settings (miss: Study 2 L3 MATH, S∞ −0.7 predicted,
  +0.7 observed). R3 S∞ sign 5/5, post-hoc M vs P4 5/5. This is weak evidence: 18/19 of those settings
  have |M| ≥ 5 pp.
* **A5 prices (2026-12-14 12:42 UTC).** T1 `wafer/us` 0.036/0.50, T2 `akashml/fp8` 0.06/0.36, T4
  `tenstorrent/fp8` 0.14/0.40. All are unchanged since 2026-12-05/06, all list logprobs + top_logprobs +
  reasoning, all have status 0.

## Open issues (owner)

Owner decisions of 2026-12-14 (after the first version of this report): T1 fallback = `morph/fp8`
(E11/E12); H-R4 CI = GATE sampling noise only (E7); `ots` = opentimestamps-client 0.8.0 in this venv; A1
re-run with 500/500. Details in `docs/study4/SPEC_CHANGES_PHASE_A.md` §3.

1. **Hardware.** This laptop has a GTX 1650 (4 GB). B3 runs on a rented RTX 3090 server (owner
   decision 2026-12-14): `docs/study4/SERVER_RUNBOOK.md` (renting options, commands in order, sync with
   SHA-256 on both sides, recovery). The OpenRouter key stays on the laptop.
2. **Not done in Phase A.** A live or mock run of the Phase B driver: the mock server returns no S logprobs,
   so its probe would fail by design. The GATE cohort table (small accuracy, teacher accuracy, raw D) is
   computed only in Phase B, after L1. Importance-weighted LTT (exploratory, optional) was not done.
3. **Cost (my estimate, Phase 0 assumed thinking lengths):** probe + ROUTER-TRAIN + GATE ≈ USD 3.7 for 6
   cells (T1 1.27, T2 1.17, T4 1.26). The probe re-quote decides; the stop is at 8.50.

## Phase B commands (after you type "FREEZE AND GATE" and APPROVAL.txt exists)

The full order, with the server part, is in `docs/study4/SERVER_RUNBOOK.md` §3. Laptop steps:

```bash
cd ~/Desktop/FINAL_CHANCE/vte-cascade-study4
.venv/bin/python -m vte_cascade.study4.run_gate check           # approval hash, keys present, ots, laptop disk
.venv/bin/python -m vte_cascade.study4.run_gate freeze-spec     # B1
.venv/bin/python -m vte_cascade.study4.run_gate manifest        # B2
bash scripts/study4_sync.sh code && bash scripts/study4_sync.sh inputs
# B3 on the rented RTX 3090 (runbook step 5), then:
bash scripts/study4_sync.sh pull                                # outputs back, SHA-256 checked on both sides
.venv/bin/python -m vte_cascade.study4.run_gate probe           # B4 (stops if the re-quote > 8.50)
.venv/bin/python -m vte_cascade.study4.run_gate lock-l0         # B5
.venv/bin/python -m vte_cascade.study4.run_gate calls --block router_train
.venv/bin/python -m vte_cascade.study4.run_gate lock-l1         # B6: prints the L1 labels
.venv/bin/python -m vte_cascade.study4.run_gate calls --block gate
.venv/bin/python -m vte_cascade.study4.run_gate evaluate        # B7: once; also writes api_latency.csv (descriptive)
```
