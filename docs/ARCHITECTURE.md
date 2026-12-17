# Architecture

One Python package (`src/vte_cascade/`), one CLI entry point (`vte`), and one directory per study for configs, saved runs, and frozen results. Shared building blocks live in `core/`, `tasks/`, `providers/`, and `registration/`; each empirical study has its own subpackage.

## Package Layout

```
src/vte_cascade/
  cli.py                     Unified CLI (`vte <study> <stage>`) with global `-v`/`-q` logging flags
  logging_utils.py           Stderr-only structured logging (`[HH:MM:SS] [LEVEL] vte.<stage> | <msg>`)
  reproduce.py               Full CPU reproduction of Studies 1-3, AutoMix, and Market Map
  config.py                  Shared config schema for Study 1-3 settings and API configs
  labels.py                  Fixed historical strings/paths required for byte-exact Studies 1-3 replay
  core/
    scorers.py               Logistic and PCA + logistic scorers for local GPU and API features
    verifier.py              One large-model verification pass (V1-V6, V5 log-odds, small-only features)
    ltt.py                   Learn-then-Test threshold calibration (Clopper-Pearson) and re-split tests
    regime.py                Oracle accept rate, break-even accept rate a*(r), GPU/API regime predictors
    stats.py                 AUROC, paired bootstrap CIs, Pareto frontier
    formatting.py            Markdown table formatting and code/SPEC SHA-256 helpers
  tasks/
    answers.py               Prompts, generic answer parsing/equality, disagreement label D, V5 log-odds
    gsm8k.py, math.py, triviaqa.py   Per-task answer extractors and comparators
    loaders.py               Dataset split loaders with explicit TEST-loading stage guards
    code/                    EvalPlus loader (`data.py`), seccomp/RLIMIT_AS sandbox (`sandbox.py`,
                             `_sandbox_child.py`), program labeling with hidden-test guard (`labels.py`)
  providers/
    api_client.py            OpenRouter HTTP client: JSONL cache, retries, hard USD cap, provider pinning
    local/                   Chat templates, greedy/SD/SpecCascade/VtE/VtE-R decoding, batched sampling,
                             GPU timing, resumable `RunDir`
  registration/
    prediction_files.py      Write + SHA-256 hash prediction files; hard guard refusing unhashed TEST runs
    freeze.py                SPEC freeze records and registration references
    separation.py            Read-only folder integrity verification (check V7)
    frozen.py                SHA-256 verification of source archives in `frozen/`
  local_gpu/                 Study 1 (round 1 S0-S4, round 2 A0-A5, analyses, smoke checks)
  api_cost/                  Study 2 (local stage C1, API stages, P1-P8 methods, analysis, verdict)
  code_transfer/             Study 3 (K0/K1 local stages, API stages, P1-P11 methods, regime, verdict)
  automix/                   AutoMix self-verification (P10) sampling and K-A analysis on Study 2
  market_map/                OpenRouter price snapshot and regime share map
  deployment_feasibility/    Break-even volume (`economics.py`), feasibility gate (`gate.py`),
                             fidelity/shift (`fidelity.py`), prospective R3 (`r3.py`, `r3_sample.py`,
                             `r3_p4.py`), R1/R2 checks (`r1_*.py`, `live_latency.py`), figures, analysis
  study4/
    tasks.py                 MATH-H and MMLU-Pro prompt builders and strict answer parsers
    sampler.py               Deterministic disjoint block sampler (zero prior exposure across 12,020 rows)
    local.py                 Local GPU draft + P3/P4 feature capture (`Qwen2.5-7B-Instruct`)
    api.py                   Study 4 OpenRouter wrapper (G/V/S calls, pinned providers, spend caps)
    gate.py                  Projection (`project_acceptance`, conditional & joint), GO rule, selection
    regime.py                L0/L1 locks, P1-P9 cost evaluation, H-R1..H-R5 gate evaluator
    run_gate.py              End-to-end staged runner (manifest, probe, L0, router_train, L1, gate, evaluate)
    phase_a.py               Phase A offline LTT correlation (A1) and R3 weak-spot diagnostics (A2)
    phase_a_matrix.py        Retrospective rival matrix (A3) and 25-setting regime map (A4)
    closeout.py              Phase B9 closeout: integrity audit, cohort, joint OOS, regex/truncation
                             diagnostics, r_s sensitivity, traffic horizons, 31-setting regime map
    b_r3.py                  Optional retrospective R3 small-answer rival helper (not required for gate)
    stage0.py                Pre-gate Study 4 dataset/pool sizing and feasibility checks
    cli_ops.py               Non-destructive `vte study4` handlers (`verify-locks`, `closeout`,
                             `phase-a`, `evaluate`) with frozen-output overwrite guards
  paper/                     Paper figure generators (`figures.py`) and CSV/LaTeX table exporters (`tables.py`)
```

## Dependency Direction & CPU Isolation

Dependencies flow one way: `core/`, `tasks/`, `providers/`, and `registration/` import nothing from study subpackages. Modules importing `torch` or `transformers` are imported lazily inside GPU-only stages so all offline verification, analyses, closeout scripts, and unit tests run on a CPU-only Python 3.11 environment without installing `torch` or CUDA.

## CLI Routing & Structured Logging

- Every stage is invoked via `vte <study> <stage> [options]`.
- `src/vte_cascade/logging_utils.py` configures the `vte` logger hierarchy exclusively on `stderr` using `[HH:MM:SS] [LEVEL] vte.<stage> | <message>`.
- Global CLI flags `-v` / `--verbose` (`DEBUG`) and `-q` / `--quiet` (`WARNING`) control verbosity without modifying `stdout`, keeping JSON/table pipes and stdout-capturing tests intact.
- `stage_timer` wraps each CLI invocation to log stage start, key input/output paths, and elapsed wall-clock seconds.

## Where Key Quantities Are Computed

| Quantity | Implementation |
|---|---|
| Local GPU verifier features (`V1`–`V6`) | `core.verifier.verify` |
| API verifier score `V5 = log P(yes) - log P(no)` | `tasks.answers.yes_no_log_odds` |
| Label-free disagreement loss `D` | `tasks.answers.disagreement_label`; code: `tasks.code.labels.disagreement` |
| Learn-then-Test threshold & Clopper–Pearson bound | `core.ltt.ltt_threshold`, `core.ltt.clopper_pearson_upper`, `core.ltt.resplit_test` |
| Break-even accept rate `a*(r)` & Study 1–3 regime predictions | `core.regime.break_even_accept_rate`, `gpu_regime_prediction`, `api_regime_prediction` |
| Break-even volume `N*` & pre-deployment gate | `deployment_feasibility.economics`, `deployment_feasibility.gate` |
| Study 4 `P1`–`P9` cost evaluation, `S_inf`, `M`, `H-R1`–`H-R5` | `study4.regime.evaluate_gate`, `study4.gate.gate_cell` |
| Study 4 Phase B9 diagnostics (joint OOS, `r_s` sensitivity, regex/truncation, 31-setting map) | `study4.closeout` |
| Study 4 lock chain verification & frozen-result comparison | `study4.cli_ops.verify_locks`, `compare_closeout_against_frozen` |

## Caching, Integrity, and Overwrite Guards

- **API caching & spend caps**: `providers/api_client.py` keys every API call deterministically, caches responses line-by-line in JSONL, pins providers (`allow_fallbacks: false`, `require_parameters: true`), and enforces hard USD stop limits before dispatching requests.
- **Pre-TEST hash locks**: Studies 1–3 use `registration/prediction_files.py`; R3 uses `manifest-lock.json` and `prediction-lock.json`; Study 4 uses `manifest-lock.json`, `predictions_L0-lock.json`, and `predictions_L1-lock.json` plus OpenTimestamps (`.ots`) proofs.
- **Non-destructive CLI replay**: `vte study4 {closeout,phase-a,evaluate}` refuses to write into the frozen `results/study4/gate/` or `results/study4/phaseA/` directories, defaulting to `results_reproduced/study4/*` and supporting `--compare-frozen` for automated equivalence checks.
- **Untouched confirmation blocks**: Study 4 `B1`/`B2` blocks are enforced absent by `study4.closeout.verify_integrity` and `study4.cli_ops.verify_locks` via filesystem existence checks only.
