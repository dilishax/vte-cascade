# History: studies and their registration records

The paper and this repository present one path of three studies. The studies were registered and run under working
labels; this page is the only place outside `preregistration/` where those labels are used. It maps each study to
its registration records, dates and hashes, and every old name to the current one.

## The path in time order

| study | working label | what ran | registration record (`preregistration/`) | SPEC SHA-256 | first full run | verdict |
|---|---|---|---|---|---|---|
| Study 1 round 1 (local-gpu) | pilot v7 | Qwen2.5-0.5B → 7B on one RTX 3090, GSM8K-train splits; VtE against speculative decoding | `v7/SPEC.md`, `v7/SPEC_DEVIATIONS.md`, `v7/SPEC_FROZEN.txt` | `1e9cdc85a0735272ec9f8854309b5015798d578fa336689598b5a455f70c840e` | 2026-11-11 20:44:30 | gate in `results/study1/round1/results.md` |
| Study 1 round 2 (local-gpu) | v8.1 Part A | Llama-3.2-1B → 3.1-8B on one RTX 3090; regime prediction hashed before TEST | `v8_1/SPEC.md` (shared with Study 2), `v8_1/SPEC_FROZEN_part_A.txt` | `341113e6d47bd05060449f8b814c106d7cf462dc5348291d3fb84130714be59e` | 2026-11-12 14:53:46 | joint verdict with Study 2 |
| Study 2 (api-cost) | v8.1 Part C | Qwen2.5-7B local, five large models by API, GSM8K / MATH-500 / TriviaQA | `v8_1/SPEC.md`, `v8_1/SPEC_FROZEN_part_C.txt`, `v8_1/SPEC_DEVIATIONS*.md`, `v8_1/DECISION.md` | same as round 2 | C1: 2026-11-12 19:29:59 | **CONTINUE** (`results/study2/DECISION.md`) |
| Study 3 (code-transfer) | v8.2 Part CODE | regime model transferred to code generation (HumanEval+, MBPP+), three API models | `v8_2/SPEC.md` (+ `.ots`), `v8_2/SPEC_DEVIATIONS*.md`, `v8_2/SPEC_FROZEN.txt` | `8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7` | 2026-11-14 18:30:17 | **ADOPT-8.2** (`results/study3/DECISION.md`) |
| AutoMix comparison | v8.2 Part AUTOMIX | AutoMix self-verification (P10) on the 15 Study 2 settings (K-A, reported) | `v8_2/SPEC.md` | same as Study 3 | 2026-11-14 | in the Study 3 verdict |
| market map | v8.2 Part MAP | descriptive map over one dated price snapshot (not a hypothesis) | `v8_2/SPEC.md` | same as Study 3 | snapshot 2026-11-16 | — |

Times are the clocks of the run machines as written in the run records (`STATUS.txt`, `SPEC_FROZEN*.txt`). The Study 3
SPEC and its registered deviation log are anchored in Bitcoin block 975819 (2026-11-14 16:57:27 UTC); details and the
time line of the Study 3 prediction files: `preregistration/README.md`.

## Prediction files

| study | file (in `runs/<study>/`) | SHA-256 recorded in `STATUS.txt` | hashed (run clock) |
|---|---|---|---|
| Study 1 round 2 | `predictions_A.json` | `64613c3c1f2979987de95484a2df18af9079a93b8fa3168ea79d6fefa100ffe0` | 2026-11-12 16:02:02 |
| Study 2 | `predictions_C.json` | `714bfa7b7977659248f7fd24df5e74957d6c994a8e64ecab5c5d37b45330374c` | 2026-11-13 16:24:03 |
| Study 2 (L5) | `predictions_C_L5.json` | `32586f9279c4457284802636fe40375d3397d2d37ed15debe9d1961cb6fdefb4` | 2026-11-13 21:39:24 |
| Study 3 | `predictions_code_apriori.json` | `68b015303ec3644b61a4b302141fcced277ab50a8cbfca8e968ab3933c80932d` | 2026-11-16 11:44:43 |
| Study 3 | `predictions_code.json` | `07f0d7ebba530f752e4b5ee961f3151881158b1765a7fbcceae389b9ba6e6d75` | 2026-11-16 12:07:32 |

`tests/test_prediction_rebuild.py` rebuilds all five from DEV and CAL data only (TEST reads blocked) and gets these
hashes. Round 1 of Study 1 had no prediction file (its gate was frozen in its SPEC).

## Code that produced the results (`frozen/`)

| archive | code hash (as recorded) | recorded in | produced |
|---|---|---|---|
| `study1_round1.tar.gz` | per-file SHA-256 (all match) | `preregistration/v7/SPEC_FROZEN.txt` | Study 1 round 1 run and results |
| `study1_round2_study2.tar.gz` | `87333dc9…` (hash of `code/*.py`) | the Study 2 results file written at run time | round 2 and Study 2 runs, API stages, original results, `v8_1/DECISION.md` |
| `study1_study2_results_package.tar.gz` | `f763c242…` (package hash) | `results/study1/round2/results_A.json`, `results/study2/results_C.json` | the results files of Studies 1 and 2 in `results/` (regenerated from the saved outputs, identical numbers) |
| `study3_at_freeze.tar.gz` | `1bbf1d34…` | `preregistration/v8_2/SPEC_FROZEN.txt` | Study 3 at the freeze (first full run) |
| `study3_results.tar.gz` | `d6e81287…` | `results/study3/results_code.json`, `results/automix/results_automix.json` | Study 3, AutoMix and market-map results (freeze + deviation C9) |
| `study3_released.tar.gz` | `2d6fb41d…` | — | released copy: one console message translated (deviation C10); `tests/test_frozen.py` links it to `d6e81287…` |

Not reproducible (the bytes were not kept): `607ad153…`, the code hash in the round-2 `results_A.json` written at run
time, and `089151752fb8d5e3…`, the Study 2 code hash printed in `preregistration/v8_1/DECISION.md`. Both are
intermediate states of the round-2 / Study 2 research code between its freeze (`v8_1/SPEC_FROZEN_part_*.txt`; three
files changed afterwards, each change logged in `v8_1/SPEC_DEVIATIONS.md`) and its final state (`87333dc9…`). The
numbers of both files are reproduced exactly from the saved outputs (`tests/test_equivalence.py`).
`vte frozen verify` checks every other hash.

## Saved outputs: old layout → `runs/`

| old (release archive) | now |
|---|---|
| `runs/v7/out/` | `runs/study1/round1/` |
| `runs/v8_1/out_A/` | `runs/study1/round2/` (plus `regime_dev.json`, the DEV timings read by the prediction rebuild) |
| `runs/v8_1/out_C/` | `runs/study2/` |
| `runs/v8_2/out_code/` | `runs/study3/` |
| `runs/v8_2/{DECISION_v8_2.md, SPEC_FROZEN.txt, REGISTRATION.md, separation_check.json}` | `runs/study3/` (`DECISION_v8_2.md` → `DECISION.md`) |
| `runs/v8_2/out_automix/` | `runs/automix/` |
| `runs/v8_2/out_map/` | `runs/market_map/` |

File names inside the run folders are unchanged: they are recorded in `STATUS.txt`, prediction files and results.

## Results: old path → `results/`

| old | now |
|---|---|
| `results/v7/` | `results/study1/round1/` |
| `results/part_a/` | `results/study1/round2/` |
| `results/part_c/`, `results/DECISION.md` | `results/study2/` |
| `results/v8_2/code/`, `results/v8_2/DECISION_v8_2.md` | `results/study3/` (`DECISION.md`) |
| `results/v8_2/automix/` | `results/automix/` |
| `results/v8_2/map/` | `results/market_map/` |
| `results/figures/` | `results/study1/figures/`, `results/study2/figures/` |
| `results/tables/`; release `paper_tables/` (`part_a_*`, `part_c_*`, `code_*`, `automix_vs_v5`, `market_map`) | `results/<study>/tables/` (`signal`, `latency`, `cost`, `regime`, `guarantee_resplit_P2`, `automix_vs_v5`, `market_map`; byte-identical) |

## Fixed strings inside the saved files

The analyses write these strings unchanged, so the saved files are reproduced byte for byte (`src/vte_cascade/labels.py`
holds the paths and folder names):

- results JSON keys: `A-X.qwen_v7_source` (round 2), `v81_results`, `P2_v81`, `auroc_V5_v81` (AutoMix),
  `inputs.v81_accept_quality` (Study 3 a-priori prediction file);
- recorded input paths: `results/v7/results.json`, `results/part_c/results_C.json`; run-folder names printed in the
  Markdown reports (`out`, `out_A`, `out_C`, `out_code`);
- Markdown headings and table text, for example `# Pilot v7 results …`, `# Part A results …`, `# Part C results …`,
  `# DECISION — pilot v8.1 — …`, `# DECISION v8.2 — …`, and `Part A`, `Part C`, `v8.1`, `v8.2` in rows and notes;
- verdict names `ADOPT-8.2`, `KEEP-8.1` (Study 3 SPEC Section 9.3);
- the Study 3 API config key `prices_v8_1` in the frozen run copy (`prices_study2` in `configs/study3/api.json`).

## Old names → current names

### Commands

| old script | now |
|---|---|
| `run_v7_gpu.py`, `analyze_v7.py` | `vte study1 gpu --round 1`, `vte study1 analyze --round 1` |
| `run_part_a_gpu.py`, `analyze_part_a.py` | `vte study1 gpu --round 2`, `vte study1 analyze --round 2` |
| `run_part_c_local.py`, `api_smoke.py`, `api_devcal.py`, `api_test.py`, `api_l5.py` | `vte study2 local`, `api-smoke`, `api-devcal`, `api-test`, `api-l5` |
| `analyze_part_c.py`, `make_decision.py` | `vte study2 analyze`, `vte study2 decide` |
| `run_code_local.py`, `code_relabel_local.py`, `rebuild_groundtruth.py` | `vte study3 local`, `relabel`, `rebuild-groundtruth` |
| `code_api_smoke.py`, `code_apriori.py`, `code_api_devcal.py`, `code_api_test.py` | `vte study3 api-smoke`, `apriori`, `api-devcal`, `api-test` |
| `check_separation.py`, `analyze_code.py`, `make_decision_v8_2.py` | `vte study3 separation`, `analyze`, `decide` |
| `run_automix_local.py`, `analyze_automix.py` | `vte automix local`, `vte automix analyze` |
| `map_snapshot.py`, `analyze_map.py` | `vte market-map snapshot`, `vte market-map analyze` |
| `make_figures.py`, `export_paper_tables.py` | `vte paper figures`, `vte paper tables` |
| `reproduce_from_outputs.sh` | `vte reproduce` |
| `run_all_gpu.sh`, `run_all_gpu_v8_2.sh` | `scripts/gpu_study1_study2.sh`, `scripts/gpu_study3_automix.sh` |
| `pack_release.py` | `scripts/build_release.py` |
| options `--v81`, `--v81-results`, `--v7-results`, `--part-a` | `--study2-run`, `--study2-results`, `--round1-results`, `--round2-results` |

### Configs

| old | now |
|---|---|
| `configs/experiment.json` | `configs/study1/settings.json`, `configs/study2/settings.json` (+ new `configs/study3/settings.json`); shared schema `vte_cascade.config` |
| `configs/v7_t4_reference.json` | `configs/study1/t4_reference.json` |
| `configs/api_openrouter.json`, `configs/api_openrouter_v8_2.json` | `configs/study2/api.json`, `configs/study3/api.json` (documentation text reworded; values equal the frozen run copies) |
| `requirements-v8_2.txt` | `requirements-code.txt` |

### Modules (previous package → current package)

| previous | current |
|---|---|
| `answers` | `tasks.answers` |
| `api_client` | `providers.api_client` |
| `api_stages` | `api_cost.api_stages` |
| `automix` | `automix.self_verify` |
| `baselines` | `api_cost.methods` |
| `code_api` | `code_transfer.api_stages` |
| `code_baselines` | `code_transfer.methods` |
| `code_data` | `tasks.code.data` |
| `code_labels` | `tasks.code.labels` |
| `code_regime` | `code_transfer.regime` |
| `code_relabel` | `tasks.code.relabel` |
| `code_setting` | `code_transfer.setting` |
| `data` | `tasks.loaders` |
| `decoding` | `providers.local.decoding` |
| `generation` | `providers.local.generation` |
| `gpu_timing` | `providers.local.gpu_timing` |
| `ltt` | `core.ltt` |
| `market_map` | `market_map.analysis` |
| `models` | `providers.local.models` |
| `part_c_setting` | `api_cost.setting` |
| `prediction_files` | `registration.prediction_files` |
| `regime` | `core.regime` |
| `registration` | `registration.freeze` |
| `run_dir` | `providers.local.run_dir` |
| `_sandbox_child` | `tasks.code._sandbox_child` |
| `sandbox` | `tasks.code.sandbox` |
| `scorers` | `core.scorers` |
| `stats` | `core.stats` |
| `verifier` | `core.verifier` |
| `analysis.automix` | `automix.analysis` |
| `analysis.code` | `code_transfer.analysis` |
| `analysis.decision_v8_2` | `code_transfer.decision` |
| `analysis.figures` | `paper.figures` |
| `analysis.formatting` | `core.formatting` |
| `analysis.part_a` | `local_gpu.analysis_round2` |
| `analysis.part_c` | `api_cost.analysis` |
| `analysis.report_code` | `code_transfer.report` |
| `analysis.smoke` | `local_gpu.smoke` |
| `analysis.v7` | `local_gpu.analysis_round1` |
| `analysis.verdict` | `api_cost.verdict` |
| `analysis.verdict_v8_2` | `code_transfer.verdict` |
| `pipelines.automix_local` | `automix.local_stage` |
| `pipelines.code_local` | `code_transfer.local_stage` |
| `pipelines.part_a` | `local_gpu.round2` |
| `pipelines.part_c_local` | `api_cost.local_stage` |
| `pipelines.v7` | `local_gpu.round1` |

`answers.py` was split by task:

| previous | current |
|---|---|
| `answers.NUMBER_PATTERN` | `tasks.gsm8k.NUMBER_PATTERN` |
| `answers.to_number` | `tasks.gsm8k.to_number` |
| `answers.extract_number` | `tasks.gsm8k.extract_number` |
| `answers.numbers_equal` | `tasks.gsm8k.numbers_equal` |
| `answers.gsm8k_gold` | `tasks.gsm8k.gsm8k_gold` |
| `answers.last_boxed_span` | `tasks.math.last_boxed_span` |
| `answers.boxed_content` | `tasks.math.boxed_content` |
| `answers.math_parse` | `tasks.math.math_parse` |
| `answers.math_equal` | `tasks.math.math_equal` |
| `answers.triviaqa_normalize` | `tasks.triviaqa.triviaqa_normalize` |
| `answers.triviaqa_answer` | `tasks.triviaqa.triviaqa_answer` |

### Identifiers

| previous | current |
|---|---|
| `PART_A_SPLITS` | `GSM8K_TRAIN_SPLITS` |
| `PART_C_DEV` | `API_COST_DEV` |
| `PART_C_CAL` | `API_COST_CAL` |
| `SPEC_V8_1` | `SPEC_STUDY2` |
| `V7Config` | `Round1Config` |
| `V7Pipeline` | `Round1Pipeline` |
| `PartAConfig` | `Round2Config` |
| `PartAPipeline` | `Round2Pipeline` |
| `PartCLocalConfig` | `ApiCostLocalConfig` |
| `PartCLocalPipeline` | `ApiCostLocalPipeline` |
| `V7_GRID` | `FIXED_GRID` |
| `V81` | `STUDY2_RESULTS` |
| `analyze_part_a` | `analyze_round2` |
| `analyze_part_c` | `analyze_api_cost` |
| `analyze_v7` | `analyze_round1` |
| `check_part_c_data` | `check_api_cost_data` |
| `load_part_c_dataset` | `load_api_cost_dataset` |
| `decision_v8_2` | `code_decision` |
| `verdict_v8_2` | `code_verdict` |
| `fit_part_c_scorers` | `fit_api_cost_scorers` |
| `part_c_scores` | `api_cost_scores` |
| `h1_part_c` | `h1_api_cost` |
| `part_a_scores` | `round2_scores` |
| `part_a_splits` | `gsm8k_train_splits` |
| `part_c_setting` | `api_cost_setting` |
| `part_a` | `round2` |
| `part_c` | `api_cost` |
| `part_c_local` | `api_cost_local` |
| `v7` | `round1` |
| `part_a_run` | `round2_run` |
| `read_v81_rows` | `read_study2_rows` |
| `test_ltt_fixed_grid_v7` | `test_ltt_fixed_grid_round1` |
| `test_part_a_resume_analysis_smoke` | `test_round2_resume_analysis_smoke` |
| `test_part_c_data_real` | `test_api_cost_data_real` |
| `test_part_c_local_api_and_decision` | `test_api_cost_local_api_and_decision` |
| `test_qwen_template_matches_v7` | `test_qwen_template_matches_round1` |
| `test_ratio_formula_reproduces_v81_prediction_and_map` | `test_ratio_formula_reproduces_study2_prediction_and_map` |
| `test_v7_pipeline` | `test_round1_pipeline` |
| `v7_judge` | `round1_judge` |
| `v7_prompt` | `round1_prompt` |
| `v7_results` | `round1_results` |
| `v81` | `study2` |
| `v81_accept_quality` | `study2_accept_quality` |
| `v81_config` | `study2_config` |
| `v81_dir` | `study2_dir` |
| `v81_out_c` | `study2_dir` |
| `v81_predictions` | `study2_predictions` |
| `v81_results` | `study2_results` |
| `v81_results_path` | `study2_results_path` |
| `V7_FILES` | `ROUND1_FILES` |

### Tests

| previous | current |
|---|---|
| `test_reproduce_results.py`, `test_reproduce_v8_2.py` | `test_equivalence.py` (all studies, AutoMix, map, paper tables) |
| `test_predictions_rebuild.py` | `test_prediction_rebuild.py` (now also Study 1 round 2 and Study 2) |
| `test_code_hash_c10.py` | `test_frozen.py` |
| `test_verdict.py`, `test_verdict_v8_2.py`, `test_automix_part.py` | `test_api_cost_verdict.py`, `test_code_transfer_verdict.py`, `test_automix_analysis.py` |

## Research code → first package

The first package was a refactor of the research code of round 1 and of round 2 / Study 2; its module names are the
"previous" names above. Old paths are relative to the original research folders (`pilot_v7/code/`,
`pilot_v8_1/code/`), whose exact files are in `frozen/`.

### Shared CPU code (`pilot_v8_1/code/common.py`)

| old | new |
|---|---|
| `MATH_SUFFIX`, `JUDGE`, `task_prompt`, `short_prompt` | `answers.MATH_SUFFIX`, `answers.JUDGE_TEXT`, `answers.task_prompt`, `answers.short_answer_prompt` |
| `NUM`, `to_num`, `last_boxed`, `extract`, `same`, `gold_of` | `answers.NUMBER_PATTERN`, `to_number`, `last_boxed_span`, `extract_number`, `numbers_equal`, `gsm8k_gold` |
| `boxed_content`, `math_parse`, `math_equal` | `answers.boxed_content`, `math_parse`, `math_equal` |
| `tqa_norm`, `tqa_answer` | `answers.triviaqa_normalize`, `triviaqa_answer` |
| `answer`, `equal`, `correct`, `D_label` | `answers.parse_answer`, `answers_equal`, `is_correct`, `disagreement_label` |
| `logodds` | `answers.yes_no_log_odds` |
| `DELTA`, `EPSS`, `PRIMARY_EPS`, `LEVELS`, `NSPLIT`, `NCALS` | `ltt.DELTA`, `EPSILONS`, `PRIMARY_EPSILON`, `QUANTILE_LEVELS`, `N_SPLITS`, `N_CAL_RESPLIT` |
| `_cp_table`, `cp_ub`, `candidates`, `accept`, `ltt`, `resplit` | `ltt._clopper_pearson_table`, `clopper_pearson_upper`, `candidate_thresholds`, `accept`, `ltt_threshold`, `resplit_test` |
| `finite_scores`, `auc`, `boots`, `pct`, `auc_ci`, `auc_diff_ci`, `mean_diff_ci`, `ratio_ci`, `NBOOT` | `stats.finite_scores`, `auroc`, `bootstrap_indices`, `percentile_ci`, `auroc_ci`, `auroc_diff_ci`, `mean_diff_ci`, `ratio_ci`, `N_BOOTSTRAP` |
| `frontier` | `stats.pareto_frontier` |
| `oracle_accept`, `a_star` | `regime.oracle_accept_rate`, `regime.break_even_accept_rate` |
| `sha256_file`, `_js`, `write_prediction`, `guard`, `prediction_record` | `prediction_files.sha256_file`, `to_json_value`, `write_prediction_file`, `require_prediction_file`, `prediction_record` |
| `fit_scorer`, `score_all`, `fit_pca_lr`, `score_pca` | `scorers.fit_logistic_scorer`, `apply_logistic_scorer`, `fit_pca_logistic_scorer`, `apply_pca_logistic_scorer` |
| `load_c`, `check_data`, `TEST_STAGES`, `_log_test` | `data.load_part_c_dataset`, `check_part_c_data`, `TEST_LOADING_STAGES`, `_log_test_load` |

### GPU library (`pilot_v8_1/code/vte.py`, `pilot_v7/code/vte.py`)

| old | new |
|---|---|
| `SMALL_ID`, `LARGE_ID`, `MAXNEW` (env-driven globals) | `pipelines.part_a.SMALL_MODEL`, `LARGE_MODEL`, `MAX_NEW_TOKENS` (CLI options) |
| `STOP` (global set), `MAXNEW` read inside methods | `models.DecodeConfig(stop_ids, max_new_tokens)` passed explicitly |
| `cut`, `load_model`, `set_stop`, `fix_pad` | `models.cut_at_stop`, `load_model`, `stop_ids_for`, `ensure_pad_token` |
| `render`, `user_ids`, `chat_ids`, `judge_ids`, `c8_check`, `gk`, `DATE`, `TRIMS` | `models.render_chat`, `user_prompt_ids`, `maths_prompt_ids`, `judge_suffix_ids`, `template_prefix_check`, `greedy_generate_kwargs`, `LLAMA_DATE_STRING`, `TEMPLATE_TRIMS_CONTENT` |
| v7 `JUDGE` (fixed Qwen string), v7 `chat_ids` (no `date_string`) | `models.judge_suffix_ids`, `models.maths_prompt_ids` — identical ids for Qwen (test `test_qwen_template_matches_v7`) |
| `load_split`, `make_sets`, `N_TRAIN` | `data.load_gsm8k_split`, `data.part_a_splits`, `data.GSM8K_TRAIN_ROWS` |
| `Runner`, `top`, `finish` | `decoding.Runner`, `top_token`, `finish` |
| `greedy`, `spec_loop`, `spec` | `decoding.greedy`, `speculative_loop`, `speculative` |
| `front`, `rollback`, `vte` | `decoding.verify_small_answer`, `rollback`, `verify_then_escalate` |
| `score` | `scorers.score_one` |
| `sync`, `timed` | `gpu_timing.synchronize`, `timed` |
| `tok_char_spans`, `boxed_mask_ref`, `boxed_mask`, `tgt_logprobs`, `CHUNK` | `verifier.token_char_spans`, `boxed_mask_reference`, `boxed_mask`, `target_logprobs`, `SOFTMAX_CHUNK` |
| `verify` (v8.1, top-20 log-odds) and v7 `verify` (softmax by id) | `verifier.verify(..., judge_top_k=20)` and `verifier.verify(..., judge_top_k=None)` |
| `small_feats`, `top_logodds`, `self_verify`, `prompt_hidden`, `tf_batch`, `hidden_batch`, `TOPK` | `verifier.small_features`, `top_log_odds`, `self_verify`, `prompt_hidden_mean`, `teacher_forced_batch`, `hidden_mean_batch`, `JUDGE_TOP_K` |
| `LPRec`, `SampleProc`, `sc_seed`, `SC_T`, `SC_P`, `gen_batched` | `generation.LogprobRecorder`, `SeededSampler`, `sample_seed`, `SC_TEMPERATURE`, `SC_TOP_P`, `generate_batched` |

### GPU stages

| old | new |
|---|---|
| `pilot_v8_1/code/pilot_A.py` (globals `X`, `N`, `OUT`; `log`, `jload`, `jdump`, `check`, `status`, `vram`, `smi`, `partial`, `append`) | `pipelines/part_a.py` (`PartAConfig`, `PartAPipeline`); helpers in `run_dir.RunDir`, `run_dir.nvidia_smi` |
| `a0`, `bench_step` | `PartAPipeline.stage_a0`, `gpu_timing.ms_per_decode_step` |
| `a1`, `a2`, `feats_rows`, `save_split`, `gen_all`, `cal_scores` | `stage_a1`, `stage_a2`, `feature_rows`, `save_split`, `generate_all`, `scorers.part_a_scores` |
| `write_prediction_A` | `regime.gpu_regime_prediction` + `PartAPipeline.write_prediction` |
| `a3`, `a4`, `a5` | `stage_a3`, `stage_a4`, `stage_a5` (`gpu_timing.microbenchmark`) |
| `aeq`, `first_diff`, `finite`, `nanf` | `pipelines.part_a.answers_match`, `first_difference`, `all_finite`, `none_to_nan` |
| `pilot_v7/code/pilot.py` (`s0`–`s4`) | `pipelines/v7.py` (`V7Config`, `V7Pipeline`; S0 reuses `stage_a0`) |
| `pilot_v8_1/code/local_C.py` (`env_and_model`, `run_set`, `c1`, `smoke_check`) | `pipelines/part_c_local.py` (`PartCLocalPipeline.load_model`, `run_set`, `stage_c1`, `smoke_check`) |
| `run_3090/*.sh` (setup, smoke, full, run_all_gpu, pack_results) | `scripts/run_*.py`, `scripts/run_all_gpu.sh`; setup → `REPRODUCE.md` |

### API (`pilot_v8_1/code/api.py`)

| old | new |
|---|---|
| `GMAX`, `CALLS`, `TIMEOUT`, `MAX_TRIES`, `PROBE_*` | `api_client.MAX_TOKENS_GENERATE`, `CALLS`, `TIMEOUT_S`, `MAX_TRIES`, `PROBE_TIMEOUT_S`, `PROBE_TRIES` |
| `msan`, `price`, `check_config`, `frozen_config`, `api_key`, `stop`, `status` | `api_client.model_dirname`, `price_per_token`, `check_config`, `frozen_config`, `api_key`, `stop`, `append_status` |
| `body`, `content`, `top_list`, `thinking`, `body_error` | `api_client.request_body`, `response_text`, `top_logprobs`, `returned_reasoning`, `error_in_body` |
| `Client` (`post`, `pin`, `call`, `usd_list`, `usd`, `worst`, `run`) | `api_client.Client` (`post`, `pin_provider`, `call`, `list_price_usd`, `spend_usd`, `worst_case_usd`, `run`) |
| `TSCALE` (env `API_TIMEOUT_SCALE`, tests only) | `Client(time_scale=...)` argument |
| `done_keys`, `total_spend`, `make_jobs`, `execute` | `api_client.cached_records`, `total_spend`, `make_jobs`, `execute` |
| `read_small`, `load_setting` | `part_c_setting.read_small_outputs`, `load_setting` (TEST-read log path is an argument) |
| `cost_parts`, `method_cost`, `METHODS`, `fit_scorers`, `scores`, `c10_share` | `baselines.cost_components`, `method_cost`, `METHODS`, `fit_part_c_scorers`, `part_c_scores`, `logprob_availability` |
| `predict` | `regime.api_regime_prediction` + `api_stages.write_predictions` |
| `probe`, `smoke`, `devcal`, `test`, `l5`, `choose_L5`, `resolved`, `devcal_jobs`, `test_jobs`, `REPEAT_N` (env) | `api_stages.probe_model`, `smoke`, `devcal`, `test`, `l5`, `choose_l5`, `resolved_models`, `devcal_jobs`, `test_jobs`, `REPEAT_N` (CLI `--repeat-n`) |
| `run_api/*.sh` | `scripts/api_smoke.py`, `api_devcal.py`, `api_test.py`, `api_l5.py` |
| `mock_api.py` | `tests/mock_api_server.py` |

### Analysis

| old | new |
|---|---|
| `pilot_v8_1/code/analysis_A.py` `main`, `write_md`, `smoke_check`, `_dig`, `same` | `analysis/part_a.py` `analyze_part_a`, `write_markdown`; `analysis/smoke.py` `smoke_check`; `dig`, `numbers_equal_nan_safe` |
| `pilot_v8_1/code/analysis_C.py` `main`, `analyse_setting`, `write_md` | `analysis/part_c.py` `analyze_part_c`, `analyze_setting`, `write_markdown` |
| `pilot_v8_1/code/verdict.py` `h1_c`, `h1`, `h2`, `h3a_setting`, `h3a`, `h3b`, `h4`, `verdict`, `hypotheses`, `write_decision` | `analysis/verdict.py` `h1_part_c`, `h1`, `h2`, `h3a_setting`, `h3a`, `h3b`, `h4`, `verdict`, `hypotheses`, `write_decision` |
| `verdict.py --selftest` | `tests/test_verdict.py` |
| `pilot_v7/code/analysis.py` `main` (+ its own copies of `fit_scorer`, `score_all`, `cp_ub`, `auc`) | `analysis/v7.py` `analyze_v7` (shared `scorers`, `stats`; v7 LTT grid = `ltt.ltt_threshold_fixed_grid`) |
| v7 A9: regex over `reference/results_p6.md` | `configs/v7_t4_reference.json` (the same five numbers) |
| `f3`, `ci`, `ci6`, `code_hash`, `spec_hash` | `analysis/formatting.py` `f3`, `ci`, `ci6`, `code_sha256`, `spec_sha256` (v7 keeps its own `f3`: NaN-only test) |
| figures as CSV only | same CSV files + `analysis/figures.py` (PNG/PDF plots and CSV tables from the results JSON) |

### Tests

| old | new |
|---|---|
| `tests.py nomodel` | `tests/test_core.py`, `tests/test_verdict.py`, `tests/test_configs.py` |
| `tests.py models` | `tests/test_models_standin.py` (`pytest -m models`) |
| `tests.py api` | `tests/test_api_mock.py` |
| `local_e2e.sh` (with `FAIL_AT` crash injection) | `tests/test_e2e_standin.py` (resume tested by removing finished work from a run folder) |
| — | `tests/test_reproduce_results.py` (equivalence with the published results) |

### Removed (not needed outside the original development)

Env hooks used only for local tests (`FAIL_AT`, `FORCE_ACCEL`, `MICRO_QUICK`, `N_*`, `PAD_VOCAB`, `MAXNEW_C`,
`DSETS_C`, `API_TIMEOUT_SCALE`, `REPEAT_N`) → explicit config arguments or nothing; full-run time estimates printed by
the smoke checks; the server setup script that searched for the v7 environment; the Persian runbook.
`stage0.json` no longer has the `force_accel` key and Part A `env.json` no longer has `pad_vocab_standin`
(neither is read by any analysis).
