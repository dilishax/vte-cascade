# Reproducing the results

Two levels:
- **(a)** every number, table, figure and verdict from the saved run outputs: CPU only, Linux, about 25 minutes.
- **(b)** everything from scratch: one RTX 3090 (about 35 GPU hours over the three studies) and OpenRouter (about
  11 USD at the dated prices).

All commands run from the repository root. Keys go only into environment variables (`HF_TOKEN`,
`OPENROUTER_API_KEY`); no stage writes them to a file, a log or an archive.

## Software

| | version used |
|---|---|
| Python | 3.11.15 (analysis, API stages, sandbox) / 3.12.3 (GPU server) |
| torch | 2.11.0+cu126 (CUDA 12.6; NVIDIA driver ≥ 525) |
| transformers | 4.51.3 |
| numpy / scipy / scikit-learn | 2.2.6 / 1.15.3 / 1.7.2 |
| math-verify | 0.9.0 |
| evalplus | 0.3.1 (Study 3; installed without dependencies, `requirements-code.txt`) |

`requirements.txt` pins every package of the run environment; `requirements-analysis.txt` is the CPU subset for (a);
`requirements-code.txt` adds what Study 3 needs. The sandbox of Study 3 needs Linux (separate processes, resource
limits).

## (a) From the saved outputs

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-analysis.txt && pip install --no-deps -r requirements-code.txt && pip install -e . --no-deps
mkdir -p runs && tar xzf vte_cascade_runs.tar.gz -C runs
vte study3 rebuild-groundtruth --run runs/study3        # about 2 minutes
vte reproduce --runs runs --out results_reproduced       # about 20 minutes
pytest -m data                                           # about 25 minutes (runs the reproduction again)
```

The saved outputs (`runs/`, about 480 MB unpacked):

| folder | content |
|---|---|
| `study1/round1/` | round 1: labels, features and scores (`raw_*.npz`), timings, Stage-0 record, checks, K*, scorer, TEST texts |
| `study1/round2/` | round 2: the same plus prompt hidden states, `predictions_A.json`, DEV timings `regime_dev.json`, micro-benchmark, `STATUS.txt` |
| `study2/` | small-model outputs (`small/`), API cache (`api/<model>/<dataset>_<set>_<call>.jsonl`), frozen API config, both prediction files, `STATUS.txt`, TEST-read log |
| `study3/` | EvalPlus files and splits (`k0/`), small-model outputs, API cache, executed labels of the large programs (`exec/`) and of the small programs on the analysis machine (`local/`), both prediction files with their OpenTimestamps proofs, `STATUS.txt`, `SPEC_FROZEN.txt`, `REGISTRATION.md`, `separation_check.json`, saved results and `DECISION.md` |
| `automix/` | AutoMix samples on the saved Study 2 answers, few-shot examples, timing, saved results |
| `market_map/` | OpenRouter price snapshot of 2026-11-16, saved results |

`vte reproduce` runs, in order: round 1 and round 2 of Study 1, Study 2 and its decision (rules of the joint SPEC),
Study 3, AutoMix, the market map, the Study 3 decision and the paper tables. The single stages:

```bash
vte study1 analyze --round 1 --run runs/study1/round1 --out results/study1/round1
vte study1 analyze --round 2 --run runs/study1/round2 --out results/study1/round2 --round1-results results/study1/round1/results.json
vte study2 analyze --run runs/study2 --out results/study2 --round2-results results/study1/round2
vte study2 decide --round2-results results/study1/round2 --results results/study2 --round2-run runs/study1/round2 --run runs/study2 --out results/study2/DECISION.md
TZ='<+0330>-3:30' vte study3 analyze --run runs/study3 --out results/study3 --separation runs/study3/separation_check.json
TZ='<+0330>-3:30' vte automix analyze --study2-run runs/study2 --samples runs/automix/samples --out results/automix
vte market-map analyze --snapshot runs/market_map/prices_snapshot_2026-11-16.json --study2-run runs/study2 --code-predictions runs/study3/predictions_code.json --out results/market_map
vte study3 decide --code results/study3/results_code.json --automix results/automix/results_automix.json --out results/study3/DECISION.md
vte paper tables && vte paper figures
```

Notes:
- **Recorded input strings.** A few saved files record the path of an input as it was given (for example the path
  of the Study 2 results file inside the AutoMix results and the Study 3 a-priori prediction file) or print the name
  of the run folder. Single stages run with the paths above give the same numbers but these strings differ; `vte
  reproduce` reads the inputs through a temporary folder with the original relative layout, so its output equals
  the saved files byte for byte except dates and code hashes (`src/vte_cascade/labels.py`, `docs/HISTORY.md`).
- **Time zone of Study 3.** `STATUS.txt` of Study 3 holds wall-clock times of the analysis machine (UTC+03:30)
  without a zone; check V5 compares them with the Unix times of the API calls. Run the Study 3 and AutoMix analyses
  with that zone in `TZ` (as above; `vte reproduce` sets it).
- **Ground truth of Study 3.** `study3/local/groundtruth.pkl` (expected outputs of the canonical solutions, 266 MB)
  is derived data and not in the archive; `vte study3 rebuild-groundtruth` recomputes it in the sandbox. Only check
  V3 of the analysis (re-execution of 100 programs, report only) reads it; its timings are those of your machine.
- **Exactness** was verified on one machine (x86-64, the pinned wheels). On another CPU the last digits of some
  values can differ (BLAS); the verdicts and every value at the printed precision are not expected to change, but
  this was not tested on a second machine.

What `pytest -m data` checks:

| test | check |
|---|---|
| `test_equivalence.py` | every file in `results/` (results JSON and Markdown, figure CSV files, both DECISION.md, 24 paper-table files) equals its reproduction; only the date and the code hash may differ. The `results/` copies of Study 3, AutoMix and the map equal the files saved in the run folders. Every saved Study 2 API request equals the request the code builds today. With `VTE_ORIGINAL_DIR`, Studies 1 and 2 are also compared with the files written at run time by the research code. |
| `test_prediction_rebuild.py` | the five prediction files (Study 1 round 2: 1, Study 2: 2, Study 3: 2) are rebuilt by the stage functions from DEV and CAL data only, with every TEST read blocked and no API request, and have the SHA-256 recorded before the first TEST use |
| `test_configs.py` (data part) | the API configs in `configs/` equal the copies frozen in the run folders (documentation text aside) |
| `test_frozen.py` (no data needed) | the archives in `frozen/` have their recorded hashes; the released Study 3 code with its original console message has the hash in the results |

## (b) From scratch

### Data and models (downloaded from Hugging Face or the EvalPlus release pages on first use)

| item | source | license (as stated by the source) |
|---|---|---|
| GSM8K | `openai/gsm8k` (main) | MIT |
| MATH | `EleutherAI/hendrycks_math` (7 subjects, test) | MIT |
| MATH-500 | `HuggingFaceH4/MATH-500` | not stated on the card |
| TriviaQA | `mandarjoshi/trivia_qa` (rc.nocontext) | "unknown" on the card |
| HumanEval+ v0.1.10, MBPP+ v0.2.0 | `evalplus/humanevalplus_release`, `evalplus/mbppplus_release` (pinned by SHA-256 in `study3/k0/k0.json`) | Apache-2.0 (extend HumanEval, MIT, and MBPP, CC-BY-4.0) |
| Qwen2.5-0.5B / 7B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` | Apache-2.0 |
| Llama-3.2-1B / 3.1-8B-Instruct | `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` (gated: accept the license, set `HF_TOKEN`) | Llama 3.2 / Llama 3.1 Community License |

Splits, seeds, models and statistics of each study: `configs/<study>/settings.json`.

### GPU stages (one RTX 3090, 24 GB)

```bash
pip install -r requirements.txt && pip install --no-deps -r requirements-code.txt && pip install -e . --no-deps
export HF_TOKEN=...
nohup bash scripts/gpu_study1_study2.sh runs > gpu_nohup.log 2>&1 &              # Study 1 rounds 1-2, Study 2 local stage
nohup bash scripts/gpu_study3_automix.sh runs runs/study2 > gpu_study3.log 2>&1 &  # after Study 2; Study 3 and AutoMix
```

Each driver runs a smoke test before every full run and stops on a failure; every stage is resumable. The second
driver stops before the full run until `runs/study3/REGISTRATION.md` holds a line `SPEC: <registration reference>`.

| stage | command | GPU time in the reported runs |
|---|---|---|
| Study 1 round 1 (S0-S4) | `vte study1 gpu --round 1 --out runs/study1/round1` | 3.60 h |
| Study 1 round 2 (A0-A5) | `vte study1 gpu --round 2 --out runs/study1/round2` | 4.59 h |
| Study 2 local stage (C1) | `vte study2 local --out runs/study2` | 10.32 h |
| Study 3 local stage (K0, K1) | `vte study3 local --out runs/study3` | 7.67 h |
| AutoMix samples (AM1) | `vte automix local --study2-run runs/study2 --out runs/automix` | 9.18 h |

Round 2 writes `predictions_A.json` and its hash at the end of A2; A3 and A4 refuse to start without it. The Study 2
local stage is the only stage of that study that loads the TEST sets. Latencies depend on the hardware.

### API stages (OpenRouter; CPU is enough)

Prices, pinned provider endpoints, the rent and `MAX_USD` are in `configs/<study>/api.json`; prices change, so check
them and update `prices_verified_on` before a new run. Every call is cached; a re-run repeats only missing calls.

```bash
export OPENROUTER_API_KEY=...
# Study 2
vte study2 api-smoke  --out runs/study2 --smoke-out runs/study2_smoke
vte study2 api-devcal --out runs/study2          # writes and hashes predictions_C.json
vte study2 api-test   --out runs/study2          # refuses without the hashed file
vte study2 api-l5     --out runs/study2          # L5 from the hash, its DEV/CAL, predictions_C_L5.json, its TEST
# Study 3
vte study3 relabel    --out runs/study3          # every label on the analysis machine
vte study3 api-smoke  --out runs/study3 --smoke-out runs/study3_smoke
vte study3 apriori    --out runs/study3          # a-priori prediction, before any large-model call
vte study3 api-devcal --out runs/study3          # stops (exit 3) for the registration of both prediction files
vte study3 api-test   --out runs/study3 --registration <reference>
vte market-map snapshot --out runs/market_map    # on the day the prices are verified
```

Cost in the reported runs: Study 2 10.50 USD (plus < 0.01 USD of smoke calls), Study 3 0.49 USD. A re-run from
scratch gives new model outputs (GPU kernels and provider endpoints are not bit-reproducible), so its numbers differ
within sampling and hardware noise; only (a) reproduces the reported numbers exactly.

## Tests

```bash
pip install -r requirements-dev.txt && pip install --no-deps -r requirements-code.txt && pip install -e . --no-deps
pytest -m "not models and not data and not datasets"   # unit, mock API, sandbox, frozen code, names: about 3 minutes
pytest -m datasets                                     # data loaders on the real datasets (dataset cache)
pytest -m models                                       # stand-in models: decoding methods, every pipeline (CPU, about 70 minutes)
pytest -m data                                         # equivalence and prediction rebuilds (saved outputs)
```

No test needs a GPU. Stand-in models for `-m models` (no gated access needed):
`trl-internal-testing/tiny-LlamaForCausalLM-3.2`, `unsloth/Llama-3.2-1B-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`,
`Qwen/Qwen2.5-Coder-0.5B-Instruct`; `TEST_DEVICE=cuda` runs them on a GPU as well.
