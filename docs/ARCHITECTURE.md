# Architecture

One package, `src/vte_cascade/`, one command, `vte`, and one folder per study for configs, saved outputs and results.
The code is organised by role: shared building blocks (`core`, `tasks`, `providers`, `registration`), then one
package per study with its stages (pipelines) and its analysis.

## Package

```
src/vte_cascade/
  cli.py                 `vte <study> <stage>`: one sub-command per stage of every study
  reproduce.py           every analysis from the saved run outputs (used by `vte reproduce` and the equivalence test)
  config.py              shared schema of configs/<study>/settings.json and configs/<study>/api.json
  labels.py              fixed strings of the saved files: recorded input paths, run-folder names, SPEC paths
  core/
    scorers.py           frozen logistic and PCA + logistic scorers; per-question scores of the GPU study
    verifier.py          one large-model forward pass: V1-V6, V5 log-odds; small-only features, self-verify
    ltt.py               Learn-then-Test threshold (CAL quantiles; fixed grid of round 1), re-split guarantee test
    regime.py            oracle accept rate, break-even accept rate a*(r), GPU and API regime predictions
    stats.py             AUROC, paired bootstrap CIs, Pareto frontier
    formatting.py        number formatting of the Markdown tables, code and SPEC hashes
  tasks/
    answers.py           prompts, dataset-generic parsing and equality, disagreement label D, V5 log-odds
    gsm8k.py, math.py, triviaqa.py   answer extraction and equality per task
    loaders.py           GSM8K-train splits (Study 1), GSM8K / MATH / TriviaQA sets with the TEST guard (Study 2)
    code/                data.py (EvalPlus tasks, splits), sandbox.py + _sandbox_child.py (separate-process
                         execution), labels.py (Z, D, visible-example scores, hidden-test guard), relabel.py
  providers/
    api_client.py        OpenRouter client: on-disk cache, retries, hard spend cap, provider pinning
    local/               models.py (chat templates, stop tokens), decoding.py (greedy, speculative decoding,
                         SpecCascade, VtE, VtE-R), generation.py (batched and seeded sampling), gpu_timing.py,
                         run_dir.py (resumable run folders)
  registration/
    prediction_files.py  write + hash prediction files; the guard that makes TEST stages refuse without them
    freeze.py            SPEC freeze record and the registration reference of the prediction files
    separation.py        check that the read-only folders of earlier studies did not change
    frozen.py            checks of the archives in frozen/
  local_gpu/             Study 1: round1.py (S0-S4), round2.py (A0-A5), analysis_round1.py, analysis_round2.py, smoke.py
  api_cost/              Study 2: local_stage.py (C1), api_stages.py, setting.py, methods.py (P1-P8), analysis.py,
                         verdict.py (decision rule of Studies 1-2)
  code_transfer/         Study 3: local_stage.py (K0, K1), api_stages.py, setting.py, methods.py (P1-P11), regime.py,
                         analysis.py, report.py, verdict.py, decision.py
  automix/               self_verify.py (AutoMix P10), local_stage.py (AM1), analysis.py (K-A)
  market_map/            analysis.py (price snapshot, task profiles, map)
  paper/                 figures.py (PNG / PDF), tables.py (CSV + LaTeX of every study)
```

Dependencies point one way: `core`, `tasks` and `providers` import nothing from the study packages; a study package
imports the shared parts and, where a study builds on an earlier one, that study's module (Study 3 and AutoMix read
Study 2 outputs; Study 1 round 1 reuses the round-2 pipeline with its own prompts and features). Modules that import
`torch` are imported only by GPU stages, so the analyses run on a CPU without it.

## Where each reported quantity is computed

| quantity | function |
|---|---|
| verification score of one large-model pass: VtE features (GPU) | `core.verifier.verify` |
| V5 log-odds log P(yes) − log P(no) from top log-probabilities (API) | `tasks.answers.yes_no_log_odds` |
| label-free loss D (small answer ≠ large answer) | `tasks.answers.disagreement_label`; code: `tasks.code.labels.disagreement` |
| program labels Z and output digests (sandbox) | `tasks.code.labels.label_programs` |
| LTT threshold and its Clopper–Pearson bound | `core.ltt.ltt_threshold`, `core.ltt.clopper_pearson_upper` |
| guarantee check by random re-splits of CAL + TEST | `core.ltt.resplit_test` |
| AUROC differences with paired bootstrap CIs; Pareto frontier | `core.stats.auroc_diff_ci`, `core.stats.pareto_frontier` |
| cost per question of each method | `api_cost.methods.cost_components`, `method_cost`; code: `code_transfer.methods` |
| regime predictions written before TEST | `core.regime.gpu_regime_prediction`, `api_regime_prediction`, `break_even_accept_rate`; code: `code_transfer.regime.apriori_prediction`, `cal_prediction` |
| prediction files: write + hash, guard of the TEST stages | `registration.prediction_files.write_prediction_file`, `require_prediction_file` |
| AutoMix self-verification score (P10) | `automix.self_verify.verifier_prompt`, `fraction_correct` |
| registered decision rules | round 1 gate: `local_gpu.analysis_round1.analyze_round1`; H1-H4 and verdict: `api_cost.verdict`; K-R, K-G, K-S, K-A and verdict: `code_transfer.verdict` |

## Data flow of one study

```
GPU stage (vte <study> local / gpu)  ->  run folder runs/<study>/   (outputs, STATUS.txt, logs)
API stages (api-smoke, api-devcal, ...)  ->  same run folder         (cache api/<model>/..., prediction files)
analysis  (vte <study> analyze)      ->  results/<study>/          (results JSON + Markdown, figure CSV files)
verdict   (vte <study> decide)       ->  results/<study>/DECISION.md
paper     (vte paper tables|figures) ->  results/<study>/tables/, figures/
```

Every stage is resumable: finished work is recorded in the run folder and skipped on a re-run. The analyses read only
saved files and never call a model.

## Registration guards in the code

- The first full run of a study refuses to start before its SPEC is registered and writes `SPEC_FROZEN.txt`.
- Each regime prediction is written and hashed (`registration/prediction_files.py`) before any TEST data of its
  setting is used; TEST stages call `require_prediction_file` and stop unless the current file has the recorded hash.
- TEST sets are loaded or read only by the stages listed in each module's `TEST_*_STAGES`; every TEST read is logged.
- No score receives hidden tests or expected outputs of the code task (`tasks/code/labels.py`, `HiddenTestsError`).

## Fixed strings of the saved files

The registered runs used working labels (`docs/HISTORY.md`). Some of them are part of the saved files: JSON keys
(for example the Study 2 values in the AutoMix results), Markdown headings, verdict names, input paths recorded as
they were given and run-folder names printed in the reports. The analyses write these strings unchanged, so every
saved file is reproduced byte for byte. Paths and folder names are kept in `labels.py`; the reproduction reads its
inputs through a temporary folder with the original relative layout (`reproduce.py`).

## Tests

| file | what it checks | needs |
|---|---|---|
| `test_core.py`, `test_configs.py`, `test_api_cost_verdict.py`, `test_code_transfer_verdict.py` | answer parsing, LTT, statistics, regime model, prediction-file guard, configs vs code, decision rules | CPU |
| `test_api_mock.py`, `test_code_api_mock.py` | API client and stages against a local mock server: cache, resume, spend cap, guards | CPU |
| `test_sandbox.py`, `test_code_labels.py` | sandbox against hostile programs, labels, hidden-test guard | CPU (Linux) |
| `test_automix.py`, `test_automix_analysis.py`, `test_market_map.py` | AutoMix prompt and score; AutoMix analysis; map | CPU (+ saved outputs) |
| `test_frozen.py`, `test_naming.py` | frozen archives and recorded hashes; no working labels in names | CPU |
| `test_equivalence.py` | every analysis re-run on the saved outputs equals the saved results | CPU, saved outputs |
| `test_prediction_rebuild.py` | every prediction file rebuilt from DEV / CAL only has its recorded hash | CPU, saved outputs |
| `test_models_standin.py`, `test_e2e_standin.py` | decoding methods and every pipeline with small stand-in models | CPU (slow), model cache |

Markers: `data` (saved outputs, `VTE_RUNS_DIR`), `models` (stand-in models in the Hugging Face cache), `datasets`
(dataset cache). No test needs a GPU; `TEST_DEVICE=cuda` runs the stand-in model tests on a GPU as well.
