# Status of the advisor revision (2026-11-26)

Checklist of the task, with the state of every step. The paths are relative to
`~/Desktop/FINAL_CHANCE/vte-cascade-advisor-revision`.

## 0. Isolation

- [x] the source `~/Desktop/FINAL_CHANCE/vte-cascade-unified` audited: clean, HEAD `bc645e8`
- [x] an independent clone created (`git clone --no-hardlinks --no-local`), no `origin`, no
      alternates file, no shared objects
- [x] `runs/` and `data/` copied into the new folder (not linked)
- [x] an isolated venv (`.venv`, Python 3.11, the pinned analysis requirements)
- [x] the provenance recorded in `docs/advisor-revision/PROVENANCE.md`
- [x] at the end: the source's HEAD and status and the checksums of the reused files
      re-checked against the initial audit

## 1. Audit and reuse

- [x] the requirements matrix: `docs/advisor-revision/requirements.md`
- [x] the reuse manifest: `docs/advisor-revision/reuse_manifest.md`
- [x] the saved run folders inspected (Study 1 rounds 1 and 2, Study 2, Study 3, AutoMix,
      market map, the dated price snapshot)
- [x] the joins validated by the stable id and by the call key; the token counts of a judge
      score come from the same call as the answer it judges
- [x] the missing inputs listed (the cross-tokenizer GPU run, the live latency, the
      teacher's sandbox time in the code task, the gold rationales, a fresh TEST set)
- [x] the offline mode never regenerates a cache miss (`replay_api_cost` raises) and never
      falls through to an API

## 2. The five changes

- [x] **A** break-even volume: the note's formula, its example (N* = 459.1603, 460 queries),
      the general model, the phase diagrams (local, API, response length) and the traffic
      table
- [x] **B1** the API-dollar regime: the zero-GPU replay, the three cost notions, the
      all-API variant, the SD eligibility of the API customer
- [x] **B2** the cross-tokenizer regime: the hybrid evidence, the UAD inspection of the
      pinned transformers, the collector and the run plan
- [ ] **B2** the full all-local cross-tokenizer experiment. The timed smoke and the
      50-question feasibility pilot are verified. The gate found no economic case
      against direct teacher, so the deployment path stops before CAL and TEST.
- [x] **C** the feasibility gate: the n0 = 50 sample, the projection of the acceptance
      rate, the five-line decision rule, the false-go and false-no cases
- [x] **D** the fidelity bound and its audit, the training-free score, the shift
      experiment
- [x] **E** the predicted against observed saving on four profiles (GSM8K, MATH-500,
      TriviaQA, HumanEval+/MBPP+)

## 3. Execution and verification

- [x] the draft SPEC written before the evaluation: `preregistration/advisor-revision/SPEC_DRAFT.md`
- [x] the prediction file written from DEV and CAL only and hashed
      (`runs/advisor-revision/prediction_advisor.json`)
- [x] the evaluation guarded by that hash
- [x] the tests of the new package: `tests/test_deployment_feasibility.py` (26 tests)
- [x] the naming test of the repository still passes
- [x] the frozen archives still verify (`vte frozen verify`)
- [x] the legacy data tests (`pytest -m data`) re-run in the new folder: 88 passed, 22 skipped;
      with `VTE_ORIGINAL_DIR=/home/dili/Desktop/FINAL_CHANCE` the 22 skipped ones pass too
      (22 passed). The analysis venv needed `torch`, `psutil` and `datasets` on top of
      `requirements-analysis.txt`.
- [x] the report, the tables and the figures written: `docs/advisor-revision/REPORT.md`

## 4. Remaining experiments

- **R1 DEV smoke.** `/home/dili/r1-longer-result/rows.jsonl` contains the first 20
  registered DEV IDs, in order with no repeats within the file. The previous 128-token
  smoke used the same 20 IDs. The saved 512-token rows and `run.log` share fingerprint
  `3b288b422a1d3173dd20a8db5443cebc736458fcda3bacc66b776add4e1b128e`. The input and
  DEV source hashes match the two local smoke bundles. The recorded snapshot entries
  reconstruct the expected manifest hash. The server files, runtime fingerprint payload,
  GPU identity and process exit code cannot be independently verified from these artifacts.
  The log has a final 20-row summary. The `exit_status` file was absent from the copy.
  The diagnostic found 3 accepts, 17 escalations, 5 draft/teacher disagreements, no
  accepted disagreements, and no recorded truncations or parse failures. The old timings
  total 271.014 s for the cascade and 153.176 s for direct generation.
- **R1 timed DEV smoke verified.** The saved result is
  `/home/dili/r1-timed-dev-512-results/timed-dev-512`. The original bundle verifier
  passed the saved exit code (0), checksums, snapshot manifest, run settings,
  ordered IDs, fingerprint and timing totals. The saved runtime identifies an RTX
  3090. The original DEV source hashes and question texts also matched. The same
  first 20 registered DEV questions appear in the prior smokes. Count them once.
  The smoke accepted 3 and escalated 17. The saved answers gave 5 draft/teacher
  disagreements, 0 on accepted rows, and 0 missing parses, missing scores or
  recorded truncations. Draft took 53.157 s, verification 2.541 s, and teacher
  escalation 100.572 s. The full cascade took 156.269 s versus 114.963 s for
  direct teacher generation, a 35.93% slowdown (see `REPORT.md` §2.2).
- **R1 feasibility pilot verified, no economic case.** The saved RTX 3090 result
  in `/home/dili/r1-pilot-dev50-results.nAvGAK2p/` passed the bundled verifier,
  including checksums and all 50 ordered DEV IDs at positions 31–80. The gate
  report reproduced byte for byte. It accepted 8 and escalated 42, with 21 total
  draft–teacher disagreements and zero accepted disagreements. The cascade took
  763.848 s versus 417.982 s for direct teacher (82.75% longer). At risk 0.05 the
  projected savings lower bound was −7.312 s/question. The dated protocol calls
  for stopping before CAL and TEST. The best-rival comparison, including
  assisted decoding, is still unmeasured. See `REPORT.md` §2.2.
- **R2 live API latency complete (2026-11-27).** All 50 GSM8K CAL sequences and 150
  request bodies matched the saved Study 2 plan. The dedicated $0.10 OpenRouter key
  was used for 150 attempts with zero failures or retries. Per-response charges
  summed to $0.01261300, and the dated list-price estimate was $0.01319380. The live
  sequence elapsed time had a median of 12.648 s and p95 of 32.910 s. The mean sum
  of the three call times was 15.233 s live versus 8.690 s saved. The run used saved
  drafts and the pinned AkashML endpoint. Four R2 tests passed. See `REPORT.md` §5
  and `runs/advisor-revision/live_api_r2/`.
- **R3 prospective GSM8K.** The offline preflight rejects the frozen sample. It includes
  20 previously used CAL IDs and 222 previously used TEST IDs. Its 2,200 rows require
  22,000 teacher calls. Scaling the old estimate gives $1.98, above $1.50. A dated
  amendment and new budget are required before prospective collection or CAL/TEST.

  The 2026-11-27 sampling amendment and execution workflow are ready for review.
  The amendment accounts for additional early GSM8K exposure. All five pinned
  endpoints passed toy probes. See [R3 execution and verification](R3_EXECUTION_2026-11-27.md)
  for the revised quote, current key limit and GPU transfer commands.

The exact commands, required inputs and approvals are in `RUNBOOK.md`.
