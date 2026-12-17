# Pre-registration record

Both experiments were pre-registered: the specification (hypotheses, metrics, splits, seeds, thresholds and the
decision rule) was frozen before the first non-smoke run, and every regime prediction was written and hashed before
any TEST data of its setting was timed or requested. The other files here are byte-identical copies of the frozen
record; they were not edited for this repository (they mention the original folder names and working process).
The v8_1 deviation logs in this folder are copy-edited for wording only; content, dates and numbers are unchanged.

| file | what it is |
|---|---|
| `v7/SPEC.md` | pilot v7 specification (Qwen2.5-0.5B → 7B on GSM8K, RTX 3090) and its frozen gate R0–R4 |
| `v7/SPEC_DEVIATIONS.md` | implementation choices of v7, recorded before the run |
| `v7/SPEC_FROZEN.txt` | SHA-256 of the SPEC and of every code file when the v7 full run started (2026-11-11) |
| `v8_1/SPEC.md` | specification of the main experiment (Part A: Llama on GPU; Part C: paid API), Section 9 = hypotheses H1–H4 and the verdict rule |
| `v8_1/SPEC_DEVIATIONS_at_first_full_run.md` | the deviation file as frozen when the first full run started (2026-11-12) |
| `v8_1/SPEC_DEVIATIONS.md` | final deviation file: the same items plus later dated entries (rent sensitivity added before any API call; API bug fix before any TEST call; one post-hoc robustness analysis, marked as post-hoc and not used in the verdict) |
| `v8_1/SPEC_FROZEN_part_A.txt`, `v8_1/SPEC_FROZEN_part_C.txt` | SHA-256 of the SPEC and of every code file when the Part A and the C1 full runs started |
| `v8_1/DECISION.md` | the verdict as written automatically by the original code on 2026-11-13: **CONTINUE** |

SHA-256 of `v8_1/SPEC.md`: `341113e6d47bd05060449f8b814c106d7cf462dc5348291d3fb84130714be59e`
(recorded as `spec_sha256` in `results/study1/round2/results_A.json` and `results/study2/results_C.json`).

## Prediction files

Each prediction file is in the release archive (`runs/study1/round2/`, `runs/study2/`); its hash line is in the
run's `STATUS.txt`, and the TEST stages refuse to start unless the current file hash equals the recorded one.
Check C11 in the results compares the recorded hash, the hash of the released file and the times.

| prediction file | SHA-256 | hashed (run clock) | first TEST use |
|---|---|---|---|
| `predictions_A.json` (GPU regime, Part A) | `64613c3c1f2979987de95484a2df18af9079a93b8fa3168ea79d6fefa100ffe0` | 2026-11-12 16:02:02 | first TEST timing 2026-11-12 16:14:43 |
| `predictions_C.json` (API regime, L1–L4, 12 settings) | `714bfa7b7977659248f7fd24df5e74957d6c994a8e64ecab5c5d37b45330374c` | 2026-11-13 16:24:03 | first TEST call 2026-11-13 16:24:14 |
| `predictions_C_L5.json` (API regime, L5, 3 settings) | `32586f9279c4457284802636fe40375d3397d2d37ed15debe9d1961cb6fdefb4` | 2026-11-13 21:39:24 | first TEST call 2026-11-13 21:39:31 |

The out-of-sample model L5 was not chosen by hand: L5 = candidate `int("714bfa7b", 16) mod 5` = 1 of the five
candidates that passed the smoke test, i.e. `qwen/qwen3-next-80b-a3b-instruct`, computed from the hash of
`predictions_C.json` after it was written.

## Code version

The run-time code hashes in `SPEC_FROZEN*.txt` belong to the original research code. The code in `src/` is a
refactor of that code (names, structure, documentation); `tests/test_equivalence.py` shows that it reproduces
every number of the original results files and of `DECISION.md` from the released outputs (see `docs/HISTORY.md`).

## v8.2 (code task, AutoMix, market map)

| file | what it is |
|---|---|
| `v8_2/SPEC.md` | specification of v8.2, Section 9 = hypotheses K-R, K-G, K-S, K-A and the verdict rule; byte-identical copy |
| `v8_2/SPEC.md.ots` | OpenTimestamps proof of `SPEC.md`, complete: Bitcoin blocks 975819, 975820, 975830 |
| `v8_2/SPEC_DEVIATIONS_registered.md`, `.ots` | the deviation log as it was before the first full run (entries D1–D4, C1–C8) and its proof, complete: the same three blocks |
| `v8_2/SPEC_DEVIATIONS.md` | final deviation log: the registered text plus entry C9 (a memory fix during the GPU run that changes no score, label or rule) and the list of every commit after the freeze |
| `v8_2/SPEC_FROZEN.txt` | SHA-256 of the SPEC and of the package code when the first full run (K1) started |
| `v8_2/predictions_code_apriori.json.ots`, `v8_2/predictions_code.json.ots` | proofs of the two prediction files, complete: Bitcoin block 976105 (the files are in the release archive, `runs/study3/`, next to the proofs as first saved, which were then still pending) |

SHA-256 of `v8_2/SPEC.md`: `8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7`;
of `v8_2/SPEC_DEVIATIONS_registered.md`: `774b3955743e1879409e7ddf8c10e371819b2783ba9a718113febb975a2550b1`;
of `predictions_code_apriori.json`: `68b015303ec3644b61a4b302141fcced277ab50a8cbfca8e968ab3933c80932d`;
of `predictions_code.json`: `07f0d7ebba530f752e4b5ee961f3151881158b1765a7fbcceae389b9ba6e6d75`.

### What each record shows

- **The SPEC proof dates the design before the first full run.** Bitcoin block 975819 (block time 2026-11-14 16:57:27
  UTC) commits to `SPEC.md` and to the registered deviation log, so both existed before that time. The first full run
  started at 18:30:17 (clock of the GPU server, read as UTC), 93 minutes later. The GPU smoke runs (6 tasks per set
  for the code task, 4 per set for AutoMix; used only to catch crashes, in no result) started at 16:37:08, 20 minutes
  before the block time.
- **The prediction proofs date the files at block 976105, after the first TEST call.** Block 976105 (block time
  2026-11-16 09:59:49 UTC) commits to both prediction files. The first TEST call to a large model was at 08:46:18 UTC,
  73 minutes earlier. The proofs therefore show that the files have not changed since 09:59:49; they do not show
  that the files were written before TEST.
- **The claim that the predictions did not use TEST rests on a rebuild test.** `tests/test_prediction_rebuild.py`
  rebuilds both prediction files from the saved DEV and CAL outputs only (and, for the a-priori file, the v8.1
  results, as SPEC 3.9 prescribes), with the stage functions of the released code. No TEST file is present in its
  run folder, and every attempt to open a TEST file or any file of the saved run folder raises. Every large-model call is taken from the saved cache; no request is sent. Only the two time stamps
  written into each file are taken from the saved files. The SHA-256 of both rebuilt files equals the recorded value
  (`68b01530…`, `07f0d7eb…`). So both files are a function of DEV and CAL data alone, whatever the time they were
  written. The only package change after the freeze (`automix.generate_samples`, deviation C9) is GPU sampling code,
  which these two stages do not call.
- The run's own records (clock of the analysis machine, UTC+03:30, converted below) give the order in which the stages
  ran; they are not independent evidence.

| event | time (UTC) | source |
|---|---|---|
| OpenTimestamps proofs of `SPEC.md` and the deviation log created | 2026-11-14 16:21 | file time of the proofs |
| GPU smoke runs start | 2026-11-14 16:37:08 | GPU log |
| Bitcoin block 975819 (`SPEC.md`, deviation log) | 2026-11-14 16:57:27 | block header |
| first full run starts, `SPEC_FROZEN.txt` written | 2026-11-14 18:30:17 | GPU server clock |
| `predictions_code_apriori.json` written and hashed | 2026-11-16 08:14:43 | `STATUS.txt` |
| first DEV / CAL call to a large model | 2026-11-16 08:15:53 | API cache |
| `predictions_code.json` written and hashed | 2026-11-16 08:37:32 | `STATUS.txt` |
| OpenTimestamps proofs of both prediction files created | 2026-11-16 08:43 | file time of the proofs |
| first TEST call to a large model | 2026-11-16 08:46:18 | API cache |
| Bitcoin block 976105 (both prediction files) | 2026-11-16 09:59:49 | block header |

Verify a proof with the OpenTimestamps client: `ots verify v8_2/SPEC.md.ots` (needs a Bitcoin node), or
`ots info v8_2/SPEC.md.ots` and compare the block's Merkle root with a block explorer.

Code version: `SPEC_FROZEN.txt` records `code_sha256` `1bbf1d34…` (SHA-256 over the `.py` files of `src/vte_cascade/`).
One commit after the freeze changed package logic (`automix.py`, now `automix/self_verify.py`; deviation C9); the results files record the hash
after it, `d6e81287…`. After the analysis, for the release, the text of one console message in `code_api.py` (now `code_transfer/api_stages.py`; the
stop message after K-DEVCAL, SPEC 6.2) was translated into English (deviation C10). The released code therefore has
the hash `2d6fb41d…`; it differs from `d6e81287…` only in that message. `tests/test_equivalence.py` re-runs the v8.2
analyses with the current code and compares every value with the saved results. `tests/test_frozen.py` links
the two hashes: it puts the original message text (stored in the test) back into the released package archive in `frozen/` and checks that
the package hash is then `d6e81287…`, and that the released package has `2d6fb41d…`.
