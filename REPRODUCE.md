# Reproducing the Results

Reproduction is organized into three tiers. Run all commands from the repository root. API keys and Hugging Face tokens are read only from environment variables (`OPENROUTER_API_KEY`, `HF_TOKEN`) and are never written to files or logs.

## Tier 1 — Fast CPU Verification (~2 min, USD 0, No GPU)

### 1A. Immediate Fresh-Clone Checks (no extra download)

These checks run immediately after `git clone` without downloading `runs/`:

```bash
# 1. Create CPU-only Python 3.11 virtual environment (no torch/CUDA)
make install-dev
# Equivalent manual commands:
#   uv venv --python 3.11 .venv
#   uv pip install --python .venv/bin/python -r requirements-analysis.txt
#   uv pip install --python .venv/bin/python --no-deps -r requirements-code.txt
#   uv pip install --python .venv/bin/python -r requirements-dev.txt
#   uv pip install --python .venv/bin/python --no-deps -e .

# 2. Verify frozen Studies 1-3 source archives (-> FROZEN CODE OK)
.venv/bin/vte frozen verify

# 3. Run Study 4, naming, and frozen-archive test suites (58 passed) and linter
make test-study4 && make lint

# 4. Run full CPU unit, mock-API, sandbox, lock, naming, and frozen-archive suite (260 passed, 8 skipped)
make test
```

Optional: re-render manuscript PDF figures directly from frozen `results/` (no `runs/` required):

```bash
.venv/bin/python scripts/render_paper_figures.py --out results_reproduced/paper_figures
```

### 1B. Study 4 Lock Verification & Offline Replay (requires `vte_cascade_runs.tar.gz`)

Study 4 lock verification and offline replay read the cached run artifacts from `runs/`, distributed as `vte_cascade_runs.tar.gz` on [GitHub Release `v1.0.0`](https://github.com/dilishax/vte-cascade/releases/tag/v1.0.0).

```bash
# 1. Download and verify SHA-256 of the release archive
curl -L -o vte_cascade_runs.tar.gz \
  https://github.com/dilishax/vte-cascade/releases/download/v1.0.0/vte_cascade_runs.tar.gz
echo "292109aa0f8885bb197cf55e7b107ba78b61d8366391c8c13ce863091eac6e75  vte_cascade_runs.tar.gz" | sha256sum -c -

# 2. Unpack into runs/
mkdir -p runs && tar -xzf vte_cascade_runs.tar.gz -C runs

# 3. Verify Study 4 SHA-256 locks, hash chains, .ots proofs, and untouched B1/B2 blocks
.venv/bin/vte study4 verify-locks

# 4. Re-evaluate Study 4 GATE and recompute closeout outputs into a non-frozen dir
make reproduce-study4
```

Expected Tier 1B outcomes:
- `vte study4 verify-locks`: `10/10 checks PASSED` (`SPEC.md` digest in `preregistration/WITHHELD.md` + `.ots`, `teachers.json`, `manifest.json`, `predictions_L0.json`, `predictions_L1.json`, `L1 -> L0`, `evaluation.json`, `evaluation -> L1`, `api_latency.csv`, and untouched `B1`/`B2`).
- `make reproduce-study4`: `verdict: "REGIME-SUPPORTED"`, `compare_frozen.ok: true` with `0` mismatches across `evaluation.json`, `closeout_summary.json`, and all 9 closeout CSV tables.

Optional Study 4 Phase A offline replay (~1 min CPU, non-destructive):

```bash
.venv/bin/vte study4 phase-a --out results_reproduced/study4/phaseA
```

## Cryptographic Verification

- **Study 4 lock chain (`SPEC` -> `manifest` -> `L0` -> `L1` -> `evaluation`)**: Run `.venv/bin/vte study4 verify-locks` (after unpacking `vte_cascade_runs.tar.gz` into `runs/`). This verifies every SHA-256 lock file, cross-file hash link, `.ots` proof presence, and confirms that reserved confirmation blocks `B1`/`B2` were never drafted, queried, or executed.
- **Studies 1–3 source archives & pre-TEST rebuild**: Run `.venv/bin/vte frozen verify` and `.venv/bin/pytest -m data tests/test_prediction_rebuild.py` (rebuilds all 5 Studies 1–3 prediction files with TEST file reads blocked).
- **OpenTimestamps proofs (`.ots`)**: Verify blockchain anchoring with `opentimestamps-client` (installed via `requirements-dev.txt`):
  ```bash
  .venv/bin/ots verify preregistration/v8_2/SPEC.md.ots
  .venv/bin/ots verify docs/study4/SPEC.md.ots
  .venv/bin/ots verify results/study4/gate/evaluation.json.ots
  ```
- **Frozen-output guards**: `vte study4 {closeout,phase-a,evaluate}` refuse to overwrite frozen `results/study4/{gate,phaseA}/` directories.

## Tier 2 — Full Offline Reproduction from Saved `runs/` (~25–30 min, CPU, USD 0)

Reproduces all tables, figures, offline manuscript audits, prediction files, and verdicts across **Studies 1–3, AutoMix, Market Map, R3 / Deployment Feasibility, and Study 4** from the unpacked `runs/` archive.

### Expected `runs/` Layout

Unpack `vte_cascade_runs.tar.gz` into `runs/` (`mkdir -p runs && tar -xzf vte_cascade_runs.tar.gz -C runs`) so it contains:

| Folder | Contents |
|---|---|
| `runs/study1/round1/`, `round2/` | Local GPU labels, features, scores (`raw_*.npz`), timings, `predictions_A.json`, `STATUS.txt` |
| `runs/study2/` | Local Qwen2.5-7B outputs (`small/`), OpenRouter API cache (`api/`), `config_C.json`, `predictions_C*.json` |
| `runs/study3/` | EvalPlus splits (`k0/`), small-model outputs, API cache, executed labels (`exec/`, `local/`), `predictions_code*.json`, `.ots` proofs |
| `runs/automix/` | AutoMix self-verification samples on Study 2 answers, timing, saved results |
| `runs/market_map/` | Dated OpenRouter price snapshot (`prices_snapshot_2026-11-16.json`) |
| `runs/advisor-revision/` | `prediction_advisor.json`, R2 live API latency (`live_api_r2/`), prospective R3 (`r3_20261127/`) drafts, API cache, locks |
| `runs/study4/gate/` | Frozen `manifest.json`, `predictions_L0.json`, `predictions_L1.json` (+ `-lock.json` & `.ots`), 12 frozen routers, local drafts, API cache (`probe`, `router_train`, `gate`; `B1`/`B2` absent) |

### Commands

```bash
# 1. Rebuild Study 3 canonical ground-truth cache (~2 min, Linux sandbox, omitted from archive to save ~266 MB)
.venv/bin/vte study3 rebuild-groundtruth --run runs/study3

# 2. Reproduce Studies 1-3, AutoMix, Market Map, decisions, and paper tables (~20 min CPU)
.venv/bin/vte reproduce --runs runs --out results_reproduced/studies1_3

# 3. Reproduce Deployment Feasibility / R3 stages into a non-frozen folder
for stage in audit economics regimes gate fidelity report; do
  .venv/bin/vte deployment-feasibility "$stage" --runs runs --out results_reproduced/advisor-revision
done

# 4. Reproduce Study 4 offline evaluation, closeout, and Phase A
make reproduce-study4
.venv/bin/vte study4 phase-a --out results_reproduced/study4/phaseA

# 5. Reproduce manuscript offline audits (Paper Tables 4, 7, C.15, C.16) and figures into results_reproduced/
.venv/bin/python scripts/compute_kappa_audit.py --runs runs --out results_reproduced/paper_audits
.venv/bin/python scripts/compute_fixed_grid_ltt.py --runs runs --out results_reproduced/paper_audits
.venv/bin/python scripts/render_paper_figures.py --out results_reproduced/paper_figures

# 6. Run full CPU unit + equivalence + prediction-rebuild test suites
make test
.venv/bin/pytest -m data
```

### Paper Offline Audits & Figure Scripts

- `scripts/compute_kappa_audit.py`: Computes the 29-setting cross-study cost-concentration audit (`kappa_0`, `kappa_1`, `kappa_A`, Paper Table 4 & Table C.15) into `results_reproduced/paper_audits/kappa_cross_study.{csv,json}` (matches frozen `results/paper_audits/`).
- `scripts/compute_fixed_grid_ltt.py`: Computes the CAL-independent fixed-grid and DEV-quantile LTT audit on Study 2 and R3 (Paper Table 7 & Table C.16) into `results_reproduced/paper_audits/ltt_fixed_grid_audit.{csv,json}` (matches frozen `results/paper_audits/`).
- `scripts/render_paper_figures.py`: Re-renders the manuscript PDF figures into `results_reproduced/paper_figures/` strictly from frozen `results/` (including `results/paper_audits/kappa_cross_study.csv`).

Notes for Tier 2:
- **Study 3 sandbox**: Requires Linux (child processes, `seccomp`, 4 GB `RLIMIT_AS`).
- **Study 3 timezone**: `runs/study3/STATUS.txt` uses UTC+03:30; `vte reproduce` sets `TZ='<+0330>-3:30'` automatically. Prefix direct `vte study3 analyze` or `vte automix analyze` calls with `TZ='<+0330>-3:30'`.
- **Floating-point exactness**: Verified on Linux x86-64 with Python 3.11.15 and pinned `requirements-analysis.txt` wheels.

## Tier 3 — From-Scratch GPU + API Reproduction

Re-running GPU inference and live OpenRouter API calls incurs compute and API costs and produces new stochastic samples; exact reproduction of reported numbers requires Tier 1/2.

### Hardware & Pinned Software

- **GPU**: Single NVIDIA RTX 3090 (24 GB VRAM), CUDA 12.6 (driver >= 525).
- **Python**: `3.11.15` (analysis/API/sandbox) and `3.12.3` (GPU server).
- **Install full GPU stack**:
  ```bash
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps -r requirements-code.txt
  uv pip install --python .venv/bin/python --no-deps -e .
  ```
  Core GPU pins (`requirements-gpu.txt` / `requirements.txt`): `torch==2.11.0+cu126`, `transformers==4.51.3`, `accelerate==1.15.0`, `datasets==5.0.1`, `safetensors==0.8.0`. Core CPU pins (`requirements-analysis.txt`): `numpy==2.2.6`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `math-verify==0.9.0`, `matplotlib==3.11.2`, `evalplus==0.3.1` (`requirements-code.txt`).

### Datasets, Models, and Licenses

| Asset | Source / Revision | License (per upstream source) |
|---|---|---|
| GSM8K | `openai/gsm8k` (`main`) | MIT |
| MATH | `EleutherAI/hendrycks_math` (7 subjects) | MIT |
| MATH-500 | `HuggingFaceH4/MATH-500` | Not stated on card |
| TriviaQA | `mandarjoshi/trivia_qa` (`rc.nocontext`) | Unknown on card |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` (Study 4) | MIT |
| HumanEval+ v0.1.10, MBPP+ v0.2.0 | `evalplus/humanevalplus_release`, `evalplus/mbppplus_release` | Apache-2.0 (extends MIT / CC-BY-4.0) |
| Qwen2.5-0.5B / 7B / Coder-7B-Instruct | `Qwen/Qwen2.5-*-Instruct` (Study 4 & R3 draft pinned at `a09a35458c702b33eeacc393d103063234e8bc28`) | Apache-2.0 |
| Llama-3.2-1B / 3.1-8B-Instruct | `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` (`HF_TOKEN` required) | Llama 3.2 / 3.1 Community License |

### Recorded Compute & API Spend Caps

| Study | GPU Time (RTX 3090) | Recorded API Spend | Hard Cap in Config |
|---|---|---|---|
| Study 1 (rounds 1 + 2) | 3.60 h + 4.59 h | USD 0 | — |
| Study 2 (local + 5 teachers) | 10.32 h | USD 10.50 (+ < 0.01 smoke) | `configs/study2/api.json` |
| Study 3 (local + 3 teachers) | 7.67 h | USD 0.49 | `configs/study3/api.json` |
| AutoMix (local samples) | 9.18 h | USD 0 | — |
| R3 (prospective GSM8K) | ~1.5 h (drafts) | <= USD 3.50 cap | `configs/advisor-revision/r3.json` |
| Study 4 (gate: 2,820 drafts + 7,380 API calls) | 2.57 h (9,251.7 s) | USD 2.5560 (local cache) | USD 10.00 hard / 9.50 client stop (`configs/study4/teachers.json`) |

### From-Scratch Stage Commands

```bash
# Studies 1-3 & AutoMix GPU stages (resumable, smoke-checked first)
export HF_TOKEN=...
bash scripts/gpu_study1_study2.sh runs
bash scripts/gpu_study3_automix.sh runs runs/study2

# Studies 2-3 & Market Map API stages (update prices_verified_on before new live runs)
export OPENROUTER_API_KEY=...
vte study2 api-smoke --out runs/study2 --smoke-out runs/study2_smoke
vte study2 api-devcal --out runs/study2
vte study2 api-test --out runs/study2
vte study2 api-l5 --out runs/study2
vte study3 relabel --out runs/study3
vte study3 api-smoke --out runs/study3 --smoke-out runs/study3_smoke
vte study3 apriori --out runs/study3
vte study3 api-devcal --out runs/study3
vte study3 api-test --out runs/study3 --registration <reference>
vte market-map snapshot --out runs/market_map

# Study 4 prospective gate (new run directory; never overwrite frozen runs/study4/gate)
.venv/bin/python -m vte_cascade.study4.run_gate manifest --run runs/study4/new_run
bash scripts/study4_gpu.sh runs/study4/new_run
.venv/bin/python -m vte_cascade.study4.run_gate probe --run runs/study4/new_run
.venv/bin/python -m vte_cascade.study4.run_gate lock-l0 --run runs/study4/new_run
.venv/bin/python -m vte_cascade.study4.run_gate calls --block router_train --run runs/study4/new_run
.venv/bin/python -m vte_cascade.study4.run_gate lock-l1 --run runs/study4/new_run
.venv/bin/python -m vte_cascade.study4.run_gate calls --block gate --run runs/study4/new_run
```

## Test Suite Markers

| Command | Scope |
|---|---|
| `make test` | All CPU unit, mock-API, sandbox, lock, naming, and frozen-archive tests (GPU tests auto-skip) |
| `.venv/bin/pytest -m data` | Equivalence against `results/` and pre-registered prediction rebuilds (requires `runs/` + rebuilt `groundtruth.pkl`) |
| `.venv/bin/pytest -m datasets` | Real dataset loader checks (requires local Hugging Face dataset cache) |
| `.venv/bin/pytest -m models` | End-to-end decoding & pipeline checks with small stand-in models (requires `torch`/`transformers` + cache) |
