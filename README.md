# vte-cascade

Companion codebase, frozen pre-registration records, and offline reproduction pipeline for *Cost Concentration and Pre-Deployment Forecasting in Language Model Cascades: When Does Verification Pay?* (Mohammadreza Sharifi, Amirhosein Kashefi). Manuscript prepared for Knowledge-Based Systems (Elsevier).

## What This Package Implements

`vte-cascade` implements **Verify-then-Escalate (`VtE`)** LLM cascades, **label-free Learn-then-Test (`LTT`)** threshold calibration on small-vs-large disagreement `D`, and a **pre-deployment cost-regime predictor** comparing `VtE` (`P2`) against direct generation (`Direct`, `P1`), small-only routers/verifiers (`P3`–`P6`), teacher short-to-long cascades (`P7`–`P9`), `AcceptAll` (`ACC-ALL`), `AutoMix-Sig` (`P10`), and speculative decoding (`SD`).

It covers the full empirical suite: **Study 1** (local GPU latency, rounds 1–2), **Study 2** (API cost across 15 settings), **Study 3** (EvalPlus code transfer), **AutoMix**, **Market Map**, **R3 / Deployment Feasibility**, and **Study 4** (prospective thinking-LLM gate on MATH-H and MMLU-Pro; confirmation blocks `B1`/`B2` untouched).

## Paper-to-Code Policy Crosswalk

Unified manuscript policy names map to legacy code identifiers in `src/`, `results/`, and `runs/` as follows:

| Manuscript Name | Legacy Code ID | Description / Scope |
|---|---|---|
| `Direct` | `P1` / `M1` | Direct teacher generation (Studies 1–4, R3) |
| `VtE` | `P2` / `M4` | Verify-then-Escalate cascade using `V_YN` (`V5`) |
| `SmallRouter` | `P3` | Small-model feature router (Studies 2–4) |
| `PromptRouter` | `P4` | Pre-draft prompt router (Studies 2–4, R3) |
| `SmallSC5` | `P5` | Small-model 5-sample self-consistency (Studies 2–3) |
| `SelfVerify` | `P6` | Small-model self-verification log-odds (Studies 2–4) |
| `ShortAgree` | `P7` | Teacher short-answer agreement check (Studies 2, 4) |
| `VtE+SC5` | `P8` | `VtE` combined with `SmallSC5` (Studies 2–3) |
| `CodeTest` | `P9` (Study 3) | Sandboxed code-execution filter (Study 3) |
| `SelfCascade` | `P9` (Study 4) | Teacher short-to-long self-cascade (Study 4) |
| `AutoMix-Sig` | `P10` | AutoMix self-verification baseline (AutoMix) |
| `VtE+CodeTest` | `P11` | `VtE` combined with `CodeTest` (Study 3) |
| `AcceptAll` | `ACC-ALL` | Always accept small-model draft |
| `V_YN` | `V5` | Teacher Yes/No verification log-odds score |

## Quickstart (CPU-Only, USD 0)

Requires Linux (x86-64), Python 3.11, and `uv` (or `venv` + `pip`). No GPU or API key is required.

### 1. Immediate Fresh-Clone Checks (no extra download)

Run directly after cloning this repository:

```bash
# 1. Install pinned CPU-only environment (no torch/CUDA)
make install-dev

# 2. Verify frozen Studies 1-3 source archives (-> FROZEN CODE OK)
.venv/bin/vte frozen verify

# 3. Run Study 4, naming, and frozen-archive tests (58 passed) and linter
make test-study4 && make lint

# 4. Run full CPU test suite (260 passed, 8 skipped)
make test
```

### 2. Study 4 Lock Verification & Offline Replay (requires release archive)

Saved local/API caches (`runs/`, ~258 MiB compressed) are hosted on [GitHub Release `v1.0.0`](https://github.com/dilishax/vte-cascade/releases/tag/v1.0.0). Download, verify SHA-256, unpack into `runs/`, and run the Study 4 lock check and offline replay:

```bash
# Download release run archive from GitHub Release v1.0.0
curl -L -o vte_cascade_runs.tar.gz \
  https://github.com/dilishax/vte-cascade/releases/download/v1.0.0/vte_cascade_runs.tar.gz

# Verify SHA-256 checksum
echo "292109aa0f8885bb197cf55e7b107ba78b61d8366391c8c13ce863091eac6e75  vte_cascade_runs.tar.gz" | sha256sum -c -

# Unpack into runs/
mkdir -p runs && tar -xzf vte_cascade_runs.tar.gz -C runs

# Verify Study 4 SHA-256 lock chain, .ots proofs, and untouched B1/B2 blocks (10/10 checks PASSED)
.venv/bin/vte study4 verify-locks

# Reproduce Study 4 offline gate evaluation & closeout vs frozen results (0 mismatches)
make reproduce-study4
```

## Paper Offline Audits & Figure Scripts

Three standalone offline scripts in `scripts/` reproduce the manuscript's cross-study audits and figures into `results_reproduced/` without modifying frozen `results/`:

- `scripts/compute_kappa_audit.py`: 29-setting cost-concentration (`kappa_0`, `kappa_1`, `kappa_A`) audit (Paper Table 4 & Table C.15; frozen outputs in `results/paper_audits/kappa_cross_study.{csv,json}`). Requires `runs/`.
- `scripts/compute_fixed_grid_ltt.py`: CAL-independent fixed-grid and DEV-quantile LTT audit on Study 2 and R3 (Paper Table 7 & Table C.16; frozen outputs in `results/paper_audits/ltt_fixed_grid_audit.{csv,json}`). Requires `runs/`.
- `scripts/render_paper_figures.py`: Re-renders the manuscript PDF figures into `results_reproduced/paper_figures/` strictly from frozen `results/` (no `runs/` required).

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
results/                   Frozen JSON, CSV, PNG/PDF, LaTeX, `.ots` outputs, and `paper_audits/`
scripts/                   Offline paper audit/figure scripts, GPU/sync drivers, and release packager
tests/                     Unit, mock-API, sandbox, lock, naming, frozen-archive, and equivalence tests
docs/                      `ARCHITECTURE.md` and `study4/SPEC.md.ots`
runs/                      (Gitignored) Unpacked `vte_cascade_runs.tar.gz` for lock verification & Tier 2 replay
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

- [REPRODUCE.md](REPRODUCE.md): 3-tier reproduction runbook (fresh-clone checks, release-archive offline replay, GPU/API from scratch) and cryptographic verification.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Package layout, dependency direction, logging, and metric implementations.
- [ANONYMOUS_REVIEW.md](ANONYMOUS_REVIEW.md): Single-commit double-blind export workflow (`scripts/build_release.py`).
- [LICENSE](LICENSE) (MIT) and [CITATION.cff](CITATION.cff).
