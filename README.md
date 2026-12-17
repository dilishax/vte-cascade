# vte-cascade: Verify-then-Escalate Cascades & Pre-Deployment Regime Characterization

Code, pre-registration records, frozen artifacts, and reproducible analyses for *[TITLE PLACEHOLDER]* ([AUTHOR NAMES PLACEHOLDER]).

## Overview

A small language model answers first; a large model verifies the small answer in a single forward pass (or single-token API logprob check) and generates only if verification fails. Thresholds are calibrated without gold labels via Learn-then-Test (LTT) on small-vs-large disagreement `D`, and a cost-regime model predicts before test evaluation whether Verify-then-Escalate (`P2` / `VtE`) beats direct generation (`P1`), small-only routers (`P3`–`P6`), and teacher short-to-long cascades (`P7`–`P9`).

This repository covers the complete empirical program across 31 settings: **Study 1** (local GPU latency), **Study 2** (API cost), **Study 3** (code transfer), **AutoMix**, **Market Map**, **R3 / Deployment Feasibility** (prospective GSM8K), and **Study 4** (prospective thinking-LLM gate on MATH-H and MMLU-Pro).

### Empirical Program Summary (Registered Outcomes)

| Study | Scope | Pre-Registration Lock | Registered Verdict | Key Result Files |
|---|---|---|---|---|
| **Study 1 (round 1)** | RTX 3090, Qwen2.5-0.5B -> 7B, GSM8K-train; VtE vs SD | `preregistration/v7/SPEC.md` (`1e9cdc85…`) | Gate **RED** (signal/LTT held; SD faster: `0.396` vs `0.446`) | `results/study1/round1/results.md` |
| **Study 1 (round 2)** | RTX 3090, Llama-3.2-1B -> 3.1-8B, GSM8K-train; VtE vs SD | `preregistration/v8_1/SPEC.md` (`341113e6…`), `predictions_A.json` | Joint **CONTINUE** (SD predicted & observed faster: `0.475` vs `0.561`–`0.581`) | `results/study1/round2/results_A.md` |
| **Study 2** | Qwen2.5-7B local + 5 OpenRouter teachers × GSM8K, MATH-500, TriviaQA (15 settings) | `preregistration/v8_1/SPEC.md`, `predictions_C*.json` | **CONTINUE** (all 4 hypotheses passed; 11/11 sign, 0/3 L5 errors) | `results/study2/results_C.md`, `results/study2/DECISION.md` |
| **Study 3** | Qwen2.5-Coder-7B local + 3 teachers on HumanEval+ & MBPP+ (540 tasks) | `preregistration/v8_2/SPEC.md` (`8ad6963b…`, `.ots` BTC block `975819`), `predictions_code*.json` | **ADOPT-8.2** (3/3 sign, 2/3 within `0.10`, 17/18 LTT cells; cascade not cheapest on code) | `results/study3/results_code.md`, `results/study3/DECISION.md` |
| **AutoMix** | AutoMix self-verification (`P10`) vs `V5` on 15 Study 2 settings | `preregistration/v8_2/SPEC.md` | Reported in Study 3 (`V5 > P10` in 15/15 settings) | `results/automix/results_automix.md` |
| **Market Map** | Descriptive regime share over dated OpenRouter price snapshot (`2026-11-16`) | `preregistration/v8_2/SPEC.md` | Descriptive (no hypothesis) | `results/market_map/results_map.md`, `results/market_map/map.csv` |
| **R3 / Deployment Feasibility** | Break-even volume, fidelity, shift, and prospective GSM8K (`n_cal=200`, `n_test=2000`, 5 teachers) | `preregistration/advisor-revision/SPEC_DRAFT.md`, `r3_20261127/manifest-lock.json`, `predictions.json` | **Failed full criteria** (5/5 sign & fidelity met; 2/5 errors > 3 pp; VtE beat `P4` only on L5 `+9.54 pp`) | `results/advisor-revision/all.json`, `docs/advisor-revision/REPORT.md` |
| **Study 4** | Qwen2.5-7B local + 3 thinking teachers (`T1`, `T2`, `T4`) × MATH-H & MMLU-Pro (6 cells) | `docs/study4/SPEC.md` (`1498b5ea…`, `.ots`), `teachers.json`, `manifest`, `L0`, `L1` locks (`.ots`) | **`REGIME-SUPPORTED`** (`H-R1` 38/42, `H-R2` 5/6, `H-R5` met; `H-R3` 7.01 pp & `H-R4` +6.35 pp not met; 0/6 GO) | `results/study4/gate/evaluation.json`, `results/study4/gate/REPORT.md` |

> **Registered vs. Exploratory Separation & Untouched Confirmation Blocks:**
> Registered verdicts above come strictly from locked, once-evaluated files (e.g., `results/study4/gate/evaluation.json`). Exploratory and retrospective diagnostics (such as Study 4's `joint=True` OOS replay, MMLU-Pro markdown-regex check, `S_MAX_TOKENS` truncation check, and Phase A LTT/GSM8K analyses in `results/study4/gate/closeout_summary.json` and `results/study4/phaseA/`) are clearly segregated and never alter any registered verdict. Because Study 4 yielded **0 / 6 GO cells**, reserved confirmation blocks **`B1` and `B2` were never read, parsed, or executed**.

## Reviewer Quickstart (3 Commands, CPU-Only, USD 0)

Requires Linux (x86-64), Python 3.11, and `uv` (or standard `venv` + `pip`). No GPU or API key is needed.

```bash
# 1. Install pinned CPU-only environment (no torch/CUDA)
make install-dev

# 2. Verify all Study 4 cryptographic locks, frozen code archives, and Study 4 + naming tests
.venv/bin/vte study4 verify-locks && make test-study4

# 3. Reproduce Study 4 offline closeout & gate evaluation and assert exact match against frozen results
make reproduce-study4
```

For full offline reproduction across Studies 1–3, AutoMix, Market Map, R3, and Study 4 (and from-scratch GPU/API instructions), see [REPRODUCE.md](REPRODUCE.md). For double-blind export verification, see [ANONYMOUS_REVIEW.md](ANONYMOUS_REVIEW.md).

## Repository Layout

```
src/vte_cascade/
  cli.py                   Unified CLI (`vte <study> <stage>`) with `-v`/`-q` stderr logging
  logging_utils.py         Structured stderr logging (`[HH:MM:SS] [LEVEL] vte.<stage> | ...`)
  core/                    LTT calibration, logistic/PCA scorers, verifier features, regime formulas, stats
  tasks/                   GSM8K, MATH, TriviaQA, and sandboxed EvalPlus code task loaders & parsers
  providers/               OpenRouter API client (cache, spend cap, provider pinning) and local GPU decoding
  registration/            Pre-registration freeze records, prediction hash guards, archive verification
  local_gpu/               Study 1 (rounds 1 and 2)
  api_cost/                Study 2 (local stage, API stages, P1-P8 methods, verdict)
  code_transfer/           Study 3 (EvalPlus local/API stages, P1-P11 methods, verdict)
  automix/                 AutoMix self-verification (P10) comparison on Study 2
  market_map/              OpenRouter price-snapshot regime map
  deployment_feasibility/  Break-even volume, feasibility gate, fidelity/shift, and prospective R3
  study4/                  Phase A diagnostics, prospective thinking-LLM gate, closeout, and CLI lock tools
  paper/                   Paper figures and CSV/LaTeX table exporters
configs/                   Per-study settings, pinned API endpoints, and price snapshots
preregistration/           Byte-identical copies of frozen SPECs, deviation logs, and `.ots` proofs
frozen/                    Exact source archives that produced Studies 1-3 results (`MANIFEST.json`)
results/                   Frozen results (JSON, CSV, Markdown, PNG/PDF figures, LaTeX tables, `.ots` proofs)
scripts/                   GPU drivers, Study 4 sync/setup scripts, and dual-mode `build_release.py`
tests/                     Unit, mock-API, sandbox, lock, naming, frozen-archive, and equivalence tests
docs/                      ARCHITECTURE.md, HISTORY.md, INTEGRITY.md, advisor-revision/, study4/
runs/                      (Gitignored) Saved local/API run archives for Tier 2 offline reproduction
Makefile                   Convenience targets for install, test, lint, lock check, and reproduction
```

## CLI Overview (`vte --help`)

| Command Group | Purpose |
|---|---|
| `vte study1 <gpu\|analyze>` | Study 1 local GPU latency rounds 1 & 2 |
| `vte study2 <local\|api-*\|analyze\|decide>` | Study 2 API-cost benchmark (15 settings) |
| `vte study3 <local\|relabel\|rebuild-groundtruth\|api-*\|separation\|analyze\|decide>` | Study 3 EvalPlus code transfer |
| `vte automix <local\|analyze>` | AutoMix (`P10`) vs `V5` comparison |
| `vte market-map <snapshot\|analyze>` | OpenRouter market regime map |
| `vte deployment-feasibility <audit\|economics\|regimes\|gate\|fidelity\|predict\|evaluate\|report\|live-latency\|prospective-preflight>` | Break-even volume, fidelity, shift, and R3 |
| `vte study4 <verify-locks\|closeout\|phase-a\|evaluate>` | Study 4 lock audit, offline closeout, Phase A, and read-only gate evaluation |
| `vte paper <figures\|tables>` | Export paper figures and CSV/LaTeX tables |
| `vte frozen verify` | Verify SHA-256 hashes of frozen source archives in `frozen/` |
| `vte reproduce` | End-to-end CPU reproduction of Studies 1–3, AutoMix, and Market Map from `runs/` |

Global flags `-v` / `--verbose` and `-q` / `--quiet` control structured logging on `stderr` without altering `stdout` output.

## Documentation Map

- [REPRODUCE.md](REPRODUCE.md): Tiered reproduction guide (Tier 1 fast CPU check, Tier 2 full offline replay, Tier 3 GPU + API from scratch).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Package map, data flow, logging design, and where every reported quantity is computed.
- [docs/HISTORY.md](docs/HISTORY.md): Chronological map of all studies, working labels, frozen SPECs, SHA-256 hashes, and `.ots` proofs.
- [docs/INTEGRITY.md](docs/INTEGRITY.md): Cryptographic audit guide (freeze workflow, `L0`/`L1`/manifest locks, `ots verify`, frozen vs. derived files, `B1`/`B2` isolation).
- [ANONYMOUS_REVIEW.md](ANONYMOUS_REVIEW.md): Double-blind packaging workflow and leak-check verification via `scripts/build_release.py`.

## License and Citation

Code is released under the MIT License ([LICENSE](LICENSE)). Model weights, datasets, and API outputs follow their upstream licenses (listed in [REPRODUCE.md](REPRODUCE.md)). Citation metadata is in [CITATION.cff](CITATION.cff) (placeholders until publication).
