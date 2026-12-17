# Reuse manifest: what is read, from where, with which fields, and what is missing

Everything below is read from the saved run folders of the unified repository. The new
folder holds an independent copy (`cp -a`); the source tree is never written to. The
hashes are of the copies inside this folder; the audit stage (`vte deployment-feasibility
audit`) recomputes them and writes `results/advisor-revision/audit.csv`.

## 1. The artifacts

| artifact | path (inside this folder) | what is taken from it |
|---|---|---|
| Study 2 small model | `runs/study2/small/{dataset}_{split}.jsonl`, `.npz` | the small model's answers (`answer`), the gold answer, the prompt, the token counts (`len`, `len_prompt`), the truncation flag, the small-only features `S`, the self-verify log-odds, the self-consistency share |
| Study 2 API cache | `runs/study2/api/<org>__<model>/{dataset}_{split}_{G,V,S}.jsonl` | the teacher generation (`G`), the teacher verification (`V`), the teacher short answer (`S`): the usage (prompt / completion tokens), `usd_list`, `usd_reported`, `latency_s`, the provider, the top log-probabilities of the judge's first token |
| Study 2 config | `runs/study2/config_C.json` | the pinned endpoint of each model, its list price (USD per 1M tokens, dated 2026-11-12), the GPU rent (0.09 USD/h) |
| Study 2 timing | `runs/study2/small/timing.json` | the measured GPU seconds per question of the small model (`greedy`, `sc`, `tf`, `hidden`) |
| Study 1 round 1 | `runs/study1/round1/raw_{dev,cal,test}.npz`, `timing_test.json`, `scorer.json` | the verifier features `V` (column 4 is the judge's "Yes" probability), `D`, `Zs`, `Zl`, the truncation flags, the per-question times `T_s`, `T_v`, `T_l` |
| Study 1 round 2 | `runs/study1/round2/raw_{dev,cal,test}.npz`, `timing_test.json`, `kstar.json`, `scorer.json` | the same, plus `lo` / `lo_case` (the local V5 log-odds), the small-only features `S`, the speculative-decoding timings (`K`) and the large-model timings (`M1`) |
| Study 3 (code) | `runs/study3/small/{dev,cal,test}.jsonl`, `runs/study3/api/<org>__<model>/code_{split}_{G,V}.jsonl`, `runs/study3/exec/...`, `runs/study3/local/{split}_labels.jsonl`, `runs/study3/config_code.json` | the small programs and their labels (`Z`, digest), the teacher's programs and their labels, the teacher's V5 log-odds, the token counts, the GPU and sandbox timings |
| AutoMix | `runs/automix/` | the self-verification rival (reported in the paper tables, not used to route in the new method) |
| Market map | `runs/market_map/map.csv`, `prices_snapshot_2026-11-16.json` | the dated public price snapshot (468 models, the cheapest listed provider of each) used for the repricing |

## 2. The ids and the splits

* Every setting is identified by `model | dataset | split`; every question by the stable
  `id` of the saved row (`train:2822` for the GSM8K train pool, `HumanEval/156` for the
  code task) and by its `qid` inside its split.
* The splits are the ones of the saved runs and are not re-derived: Study 2 uses DEV
  `[0:300]` and CAL `[300:800]` of a fixed permutation of the GSM8K train pool, MATH-500's
  first 500 rows and the TriviaQA train pool, with the official TEST sets as TEST;
  Study 3 uses DEV 100 / CAL 200 / TEST 240 of the 540 code tasks; Study 1 uses the
  GSM8K train pool.
* The join between the small model's row and the API call is the pair
  (`call_key(model, dataset, split, call, qid)`) and the `id` of the row; the API cache
  record carries the same `id` and `qid`, so a mismatch is caught by the loader.
* The code task's join is `task_id`; the ground truth of the labels is
  `runs/study3/local/groundtruth.pkl`.

## 3. The scoring fields

| quantity | field | where |
|---|---|---|
| the teacher's judge score (API) | `lo` = log P("yes") - log P("no") from the top-20 log-probabilities of the judge's first token; `lo_case` in {yes+no, yes, no, neither} | `runs/study2/api/*/…_V.jsonl` -> `tasks.answers.yes_no_log_odds` |
| the teacher's judge score (local round 2) | `lo`, `lo_case` | `runs/study1/round2/raw_*.npz` |
| the teacher's judge score (local round 1) | `V[:, 4]` = p_yes / (p_yes + p_no) | `runs/study1/round1/raw_*.npz` |
| the training-free score of this revision | `sigmoid(lo)` (round 1: `V[:, 4]` already is a probability) | `deployment_feasibility.settings.training_free_score` |
| the label-free loss `D` | 1 when the small answer differs from the teacher's answer (code: the program digests differ) | `tasks.answers.disagreement_label`, `tasks.code.labels.disagreement` |
| correctness `Zs`, `Zl` | against the gold answer | `tasks.answers.is_correct`, `tasks.code.labels` |
| the small-only rivals | `S` (S1-S6), `self_lo` (the small model's own yes/no log-odds), `sc_share`; the frozen scorers of `scorer.json`; the P3/P4/P8 scorers fitted on DEV | `core.scorers`, `api_cost.methods.fit_api_cost_scorers` |

The fitted logistic verifier of Study 1 (`scorer.json["scorers"]["VtE"]`) is **not** used
to route in the new primary method. It is only reported for comparison.

## 4. The cost and timing fields

| component | dollar field | time field |
|---|---|---|
| the teacher's generation | `G_in * p_in + G_out * p_out` (dated list price of the pinned endpoint) | `latency_s` of the `G` record |
| the teacher's verification | `V_in * p_in + V_out * p_out` | `latency_s` of the `V` record |
| the teacher's short answer | `S_in * p_in + S_out * p_out` | `latency_s` of the `S` record |
| the small model (local) | `timing.json[...]["greedy"].seconds / n * rent` | the same seconds |
| the small model as a paid API model | `len_s_prompt * p_in + len_s * p_out` with the measured token counts | not measured (no live run) |
| the speculative decoding (local) | - | `kstar.json["K"][K*]["runs"][*]["ms"]` against `kstar.json["M1"][*]["ms"]` |
| the sandbox (code) | `cpu_vis_small * rent` | the CPU seconds of the record |

Three dollar notions are kept apart and never mixed: `usd_list` (the tariff of the pinned
endpoint on 2026-11-12), `usd_reported` (what the provider charged) and the repricing with
the dated snapshot of 2026-11-16 (the cheapest listed provider of each model).

## 5. The compatibility checks that were run

* every API call of a setting is present in the cache: `api_cost.setting.load_setting`
  raises `RuntimeError` when a call is missing, and `regimes.replay_api_cost` raises on a
  missing cache file. Nothing is ever regenerated and no call is made.
* the same prompt and the same decoding settings for every method of a setting: the judge
  pass reads the same `G`/`V` records that the answers come from.
* the token counts of a judge score come from the same call as the answer it judges
  (`lo` and `lo_case` are read from the `V` record of that question).
* the score of every setting is the training-free one; the fitted verifier is never used
  to route.
* the spent budget of the run does not change when the analyses run (test
  `test_the_api_cache_is_read_without_any_call`).
* the TEST sets are read only by the evaluation stage, behind the SHA-256 of the
  prediction file (`require_prediction_file`).

## 6. The missing inputs

| missing | effect | status |
|---|---|---|
| the GPU timing of the cross-tokenizer pair (Qwen2.5-0.5B-Instruct -> Llama-3.1-8B-Instruct) | the cross-tokenizer regime has the hybrid evidence only (the small model is local, the teacher is an API model) | blocked: needs an approved GPU run (`RUNBOOK.md`) |
| the measured speed of the cross-tokenizer assisted generation of the pinned transformers | the comparison with the translated assisted decoding is N/A, not "no" | blocked: same run |
| a live end-to-end latency of the API regime | only the logged per-call latency is available; no true live measurement | blocked: needs an approved API budget |
| the sandbox CPU time of the teacher's program in the code task | the registered cost model charges the teacher's generation but not its execution; the code comparison is therefore slightly favourable to the teacher | reported as a limitation |
| the gold rationales of the GSM8K rows | the easy/hard split inside GSM8K uses the question length (a question-defined, model-independent variable) instead of the number of reasoning steps | reported as a limitation |
| a fresh, untouched TEST set | every comparison on the Study 2 TEST sets is retrospective | the frozen prospective protocol is in `PROSPECTIVE.md` |
