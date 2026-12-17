# History: Studies, Working Labels, and Registration Records

This repository presents one empirical program spanning **Study 1**, **Study 2**, **Study 3** (plus **AutoMix** and **Market Map**), **R3 / Deployment Feasibility**, and **Study 4**. Earlier studies were registered under working labels; this document is the sole reference outside `preregistration/` mapping those working labels to the current study names, frozen SPECs, SHA-256 digests, and OpenTimestamps proofs.

## Chronological Program Map

| Study | Working Label | Scope | Frozen Registration Record | SPEC SHA-256 | Run Date | Registered Verdict |
|---|---|---|---|---|---|---|
| **Study 1, round 1** | `pilot v7` | RTX 3090, Qwen2.5-0.5B -> 7B, GSM8K-train; VtE vs SD | `preregistration/v7/SPEC.md`, `SPEC_DEVIATIONS.md`, `SPEC_FROZEN.txt` | `1e9cdc85a0735272ec9f8854309b5015798d578fa336689598b5a455f70c840e` | 2026-11-11 | Gate **RED** (`results/study1/round1/results.md`) |
| **Study 1, round 2** | `v8.1 Part A` | RTX 3090, Llama-3.2-1B -> 3.1-8B, GSM8K-train; VtE vs SD | `preregistration/v8_1/SPEC.md`, `SPEC_FROZEN_part_A.txt` | `341113e6d47bd05060449f8b814c106d7cf462dc5348291d3fb84130714be59e` | 2026-11-12 | Joint verdict with Study 2 |
| **Study 2** | `v8.1 Part C` | Qwen2.5-7B local + 5 API teachers × GSM8K, MATH-500, TriviaQA | `preregistration/v8_1/SPEC.md`, `SPEC_FROZEN_part_C.txt`, `DECISION.md` | `341113e6d47bd05060449f8b814c106d7cf462dc5348291d3fb84130714be59e` | 2026-11-12 to 11-13 | **CONTINUE** (`results/study2/DECISION.md`) |
| **Study 3** | `v8.2 Part CODE` | Qwen2.5-Coder-7B local + 3 API teachers on HumanEval+ & MBPP+ | `preregistration/v8_2/SPEC.md` (+ `.ots`, BTC block `975819`), `SPEC_FROZEN.txt` | `8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7` | 2026-11-14 to 11-16 | **ADOPT-8.2** (`results/study3/DECISION.md`) |
| **AutoMix** | `v8.2 Part AUTOMIX` | AutoMix self-verification (`P10`) vs `V5` on 15 Study 2 settings | `preregistration/v8_2/SPEC.md` | same as Study 3 | 2026-11-14 to 11-16 | In Study 3 verdict (`V5 > P10`: 15/15) |
| **Market Map** | `v8.2 Part MAP` | OpenRouter price snapshot (`2026-11-16`) regime share | `preregistration/v8_2/SPEC.md` | same as Study 3 | 2026-11-16 | Descriptive |
| **R3 / Deployment Feasibility** | `advisor-revision` (`R1`/`R2`/`R3`) | Break-even volume, fidelity/shift, R1 local check, R2 live latency, prospective R3 GSM8K (`200` cal, `2000` test, 5 teachers + `P4`) | `preregistration/advisor-revision/SPEC_DRAFT.md`, `prediction_advisor.json`, `docs/advisor-revision/R3_AMENDMENT_2026-11-27.md`, `R3_P4_PROPOSED.md` | `9d1b47c50894c7a9a6d295114dba0130b787558989b6a51c52bcd371d8a84671` | 2026-11-25 to 11-28 | **Failed full R3 criteria** (5/5 sign & fidelity; 2/5 > 3 pp error; VtE beat `P4` only on L5) |
| **Study 4** | `Study 4` (Phase A + Gate B0–B9) | Qwen2.5-7B local + 3 thinking teachers (`T1`, `T2`, `T4`) × MATH-H & MMLU-Pro (6 cells, `P1`–`P9`) | `docs/study4/SPEC.md` (+ `.ots`), `configs/study4/teachers.json` (+ `.ots`) | `1498b5eae24e741d3e5f23a2ad38a8e7cdb996b6a020615fa065db2e319a5d9f` | 2026-12-14 to 12-16 | **`REGIME-SUPPORTED`** (`H-R1`, `H-R2`, `H-R5` met; `H-R3`, `H-R4` not met; 0/6 GO; `B1`/`B2` untouched) |

## Locked Prediction & Manifest Files

| Study | Artifact Path | SHA-256 | Lock / OTS Proof |
|---|---|---|---|
| Study 1 round 2 | `runs/study1/round2/predictions_A.json` | `64613c3c1f2979987de95484a2df18af9079a93b8fa3168ea79d6fefa100ffe0` | `STATUS.txt` (2026-11-12) |
| Study 2 | `runs/study2/predictions_C.json` | `714bfa7b7977659248f7fd24df5e74957d6c994a8e64ecab5c5d37b45330374c` | `STATUS.txt` (2026-11-13) |
| Study 2 (L5) | `runs/study2/predictions_C_L5.json` | `32586f9279c4457284802636fe40375d3397d2d37ed15debe9d1961cb6fdefb4` | `STATUS.txt` (2026-11-13) |
| Study 3 (a-priori) | `runs/study3/predictions_code_apriori.json` | `68b015303ec3644b61a4b302141fcced277ab50a8cbfca8e968ab3933c80932d` | `STATUS.txt` + `.ots` (2026-11-16) |
| Study 3 (CAL) | `runs/study3/predictions_code.json` | `07f0d7ebba530f752e4b5ee961f3151881158b1765a7fbcceae389b9ba6e6d75` | `STATUS.txt` + `.ots` (2026-11-16) |
| Deployment Feasibility | `preregistration/advisor-revision/prediction_advisor.json` | `b0d3a9c57038e0ecfd12e7eb1054ef98d04df9bce28be23fc4c25b3953836cfb` | `runs/advisor-revision/STATUS.txt` (2026-11-25) |
| R3 (manifest) | `runs/advisor-revision/r3_20261127/manifest.json` | `e65686a8e60f7a5bb6d78ac789023424c1e3ad9a0bbe96418db68f217882e448` | `manifest-lock.json` (2026-11-27) |
| R3 (CAL prediction) | `runs/advisor-revision/r3_20261127/predictions.json` | `dbe7d0b292db7a6b180e9419683d919b929168cb83ee554173e132cfc6bd30c0` | `prediction-lock.json` (2026-11-27) |
| Study 4 (teachers) | `configs/study4/teachers.json` | `816434a825b1c99e1a5b245a1c7d0f5b6be351a0e1d40ec3358b0c56c1964cc1` | `teachers.json.ots` (2026-12-15) |
| Study 4 (manifest) | `runs/study4/gate/manifest.json` | `b8ca59044ac545e43f0d6d29e8d6cda9caa43c6ea555dfb750542be8a400a371` | `manifest-lock.json` + `.ots` (2026-12-15) |
| Study 4 (Lock L0) | `runs/study4/gate/predictions_L0.json` | `fc9e520f2baadc6dbb0e1b3a25d0c8d5e47aa5f03a96f20f78ce862cf8bd8ff1` | `predictions_L0-lock.json` + `.ots` (2026-12-15) |
| Study 4 (Lock L1) | `runs/study4/gate/predictions_L1.json` | `6a1e7a3f278c01577b487d40418078763809aca30d34f456eb0b01f5fbde5c0f` | `predictions_L1-lock.json` + `.ots` (2026-12-16) |
| Study 4 (frozen gate eval) | `results/study4/gate/evaluation.json` | `c16a5655e2eba2a0cc648365509a921e191db1b066fc81884d3e6b108ee72a53` | `evaluation.json.ots` (2026-12-16) |

`tests/test_prediction_rebuild.py` rebuilds all five Study 1–3 prediction files from DEV/CAL data alone with TEST reads blocked. `vte study4 verify-locks` checks the complete Study 4 hash chain, `.ots` proof presence, and untouched `B1`/`B2` blocks.

## Frozen Source Archives (`frozen/`)

| Archive | Recorded Code Hash | Recorded In | Produced |
|---|---|---|---|
| `study1_round1.tar.gz` | Per-file SHA-256 (all match) | `preregistration/v7/SPEC_FROZEN.txt` | Study 1 round 1 |
| `study1_round2_study2.tar.gz` | `87333dc9…` (`code/*.py`) | Study 2 run-time results | Study 1 round 2 & Study 2 runs |
| `study1_study2_results_package.tar.gz` | `f763c242…` (package hash) | `results/study1/round2/results_A.json`, `results/study2/results_C.json` | Unified Studies 1–2 results (identical numbers) |
| `study3_at_freeze.tar.gz` | `1bbf1d34…` | `preregistration/v8_2/SPEC_FROZEN.txt` | Study 3 at freeze |
| `study3_results.tar.gz` | `d6e81287…` | `results/study3/results_code.json`, `results/automix/results_automix.json` | Study 3, AutoMix, Market Map (deviation C9) |
| `study3_released.tar.gz` | `2d6fb41d…` | — | Released Study 3 copy (console message translated, deviation C10; linked by `tests/test_frozen.py`) |

Two intermediate round-2 / Study 2 code hashes (`607ad153…` and `089151752fb8d5e3…`) belong to intermediate research states whose raw bytes were not archived; every number produced by them is reproduced exactly from `runs/` (`tests/test_equivalence.py`). Run `vte frozen verify` to check every archive.

## Saved Outputs & Results Path Mapping

| Historical Working Path | Current Repository Path |
|---|---|
| `runs/v7/out/` | `runs/study1/round1/` |
| `runs/v8_1/out_A/` | `runs/study1/round2/` |
| `runs/v8_1/out_C/` | `runs/study2/` |
| `runs/v8_2/out_code/` | `runs/study3/` |
| `runs/v8_2/out_automix/` | `runs/automix/` |
| `runs/v8_2/out_map/` | `runs/market_map/` |
| `results/v7/`, `results/part_a/`, `results/part_c/` | `results/study1/round1/`, `results/study1/round2/`, `results/study2/` |
| `results/v8_2/{code,automix,map}/` | `results/{study3,automix,market_map}/` |
| `results/advisor-revision/`, `runs/advisor-revision/r3_20261127/` | `results/advisor-revision/`, `runs/advisor-revision/r3_20261127/` |
| `results/study4/{stage0,phaseA,gate}/`, `runs/study4/gate/` | `results/study4/{stage0,phaseA,gate}/`, `runs/study4/gate/` |

## Historical Command & Module Mapping

| Legacy Script / Working Command | Current CLI / Module |
|---|---|
| `run_v7_gpu.py`, `analyze_v7.py` | `vte study1 gpu --round 1`, `vte study1 analyze --round 1` |
| `run_part_a_gpu.py`, `analyze_part_a.py` | `vte study1 gpu --round 2`, `vte study1 analyze --round 2` |
| `run_part_c_local.py`, `api_*.py`, `analyze_part_c.py`, `make_decision.py` | `vte study2 {local,api-smoke,api-devcal,api-test,api-l5,analyze,decide}` |
| `run_code_local.py`, `code_*.py`, `analyze_code.py`, `make_decision_v8_2.py` | `vte study3 {local,relabel,rebuild-groundtruth,api-*,separation,analyze,decide}` |
| `run_automix_local.py`, `analyze_automix.py` | `vte automix {local,analyze}` |
| `map_snapshot.py`, `analyze_map.py` | `vte market-map {snapshot,analyze}` |
| `vte_cascade.deployment_feasibility.r3` | `vte deployment-feasibility ...` + `python -m vte_cascade.deployment_feasibility.r3` |
| `vte_cascade.study4.{closeout,phase_a,run_gate}` | `vte study4 {verify-locks,closeout,phase-a,evaluate}` |
| `reproduce_from_outputs.sh`, `pack_release.py` | `vte reproduce`, `scripts/build_release.py` |

Fixed strings written inside Studies 1–3 saved files (`src/vte_cascade/labels.py`, e.g., `v81_results`, `ADOPT-8.2`, `# Part C results`) are preserved verbatim by the analyses so `tests/test_equivalence.py` reproduces every historical file byte-for-byte. All new filenames, Python identifiers, CLI options, and documentation headings outside `preregistration/`, `results/`, `frozen/`, and `docs/HISTORY.md` are checked by `tests/test_naming.py`.
