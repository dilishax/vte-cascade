# vte-cascade

Companion codebase, frozen pre-registration records, and offline reproduction pipeline for *[TITLE PLACEHOLDER]* ([AUTHOR NAMES PLACEHOLDER]).

## What This Package Implements

`vte-cascade` implements **Verify-then-Escalate (`VtE`)** LLM cascades, **label-free Learn-then-Test (`LTT`)** threshold calibration on small-vs-large disagreement `D`, and a **pre-deployment cost-regime predictor** comparing `VtE` (`P2`) against direct generation (`P1`), small-only routers/verifiers (`P3`–`P6`), teacher short-to-long cascades (`P7`–`P9`), `ACC-ALL`, AutoMix (`P10`), and speculative decoding (`SD`).

It covers the full empirical suite: **Study 1** (local GPU latency, rounds 1–2), **Study 2** (API cost across 15 settings), **Study 3** (EvalPlus code transfer), **AutoMix**, **Market Map**, **R3 / Deployment Feasibility**, and **Study 4** (prospective thinking-LLM gate on MATH-H and MMLU-Pro; confirmation blocks `B1`/`B2` untouched).

## Quickstart (3 Commands, CPU-Only, USD 0)

Requires Linux (x86-64), Python 3.11, and `uv` (or `venv` + `pip`). No GPU or API key is required.

```bash
# 1. Install pinned CPU-only environment (no torch/CUDA)
make install-dev

# 2. Verify Study 4 locks, frozen source archives, and Study 4 + naming tests
.venv/bin/vte study4 verify-locks && make test-study4

# 3. Reproduce Study 4 offline gate evaluation & closeout and compare against frozen results
make reproduce-study4
```

## Repository Layout

```text
src/vte_cascade/
  cli.py                   Unified CLI (`vte <study> <stage>`) with `-v`/`-q` stderr logging
  logging_utils.py         Structured stderr logging (`[HH:MM:SS] [LEVEL] vte.<stage> | ...`)
  core/                    LTT calibration, logistic/PCA scorers, verifier features, regime formulas, stats
  tasks/                   GSM8K, MATH, TriviaQA, and sandboxed EvalPlus loaders & parsers
  providers/               OpenRouter API client (JSONL cache, spend cap, provider pinning) & local GPU decoding
  registration/            Pre-registration hash guards and frozen archive verification
  local_gpu/               Study 1 (rounds 1 and 2)
  api_cost/                Study 2 (local/API stages, P1-P8, verdict)
  code_transfer/           Study 3 (EvalPlus local/API stages, P1-P11, verdict)
  automix/                 AutoMix self-verification (P10) vs V5 comparison
  market_map/              OpenRouter price-snapshot regime map
  deployment_feasibility/  Break-even volume, feasibility gate, fidelity/shift, and prospective R3
  study4/                  Phase A audits, prospective thinking-LLM gate, closeout, and lock CLI tools
  paper/                   Paper figure and CSV/LaTeX table exporters
configs/                   Per-study configs, pinned API endpoints, and price snapshots
preregistration/           Frozen Studies 1-3 specs/proofs and withheld Study 4 SPEC SHA-256 (`WITHHELD.md`)
frozen/                    Exact source archives for Studies 1-3 (`MANIFEST.json`)
results/                   Frozen JSON, CSV, PNG/PDF, LaTeX, and `.ots` outputs
scripts/                   GPU/sync drivers and double-blind packager (`build_release.py`)
tests/                     Unit, mock-API, sandbox, lock, naming, frozen-archive, and equivalence tests
docs/                      `ARCHITECTURE.md` and `study4/SPEC.md.ots`
runs/                      (Gitignored) Saved local/API caches for Tier 2 full offline reproduction
Makefile                   Shortcuts for install, test, lint, verify-locks, and offline reproduction
```

## CLI Summary (`vte --help`)

| Command Group | Purpose |
|---|---|
| `vte study1 <gpu\|analyze>` | Study 1 local GPU latency (rounds 1 & 2) |
| `vte study2 <local\|api-*\|analyze\|decide>` | Study 2 API-cost benchmark (15 settings) |
| `vte study3 <local\|relabel\|rebuild-groundtruth\|api-*\|separation\|analyze\|decide>` | Study 3 EvalPlus code transfer |
| `vte automix <local\|analyze>` | AutoMix (`P10`) vs `V5` comparison |
| `vte market-map <snapshot\|analyze>` | OpenRouter market regime map |
| `vte deployment-feasibility <audit\|economics\|regimes\|gate\|fidelity\|predict\|evaluate\|report\|live-latency\|prospective-preflight>` | Break-even volume, fidelity/shift, and R3 |
| `vte study4 <verify-locks\|closeout\|phase-a\|evaluate>` | Study 4 lock check, offline closeout, Phase A, and read-only evaluation |
| `vte paper <figures\|tables>` | Export paper figures and CSV/LaTeX tables |
| `vte frozen verify` | Verify SHA-256 hashes of archives in `frozen/` |
| `vte reproduce` | End-to-end CPU replay of Studies 1–3, AutoMix, and Market Map from `runs/` |

## Documentation & License

- [REPRODUCE.md](REPRODUCE.md): 3-tier reproduction runbook (CPU check, full offline replay, GPU/API from scratch) and cryptographic verification.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Package layout, dependency direction, logging, and metric implementations.
- [ANONYMOUS_REVIEW.md](ANONYMOUS_REVIEW.md): Single-commit double-blind export workflow (`scripts/build_release.py`).
- [LICENSE](LICENSE) (MIT) and [CITATION.cff](CITATION.cff) (placeholders until publication).
