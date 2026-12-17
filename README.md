# vte-cascade: Verify-then-Escalate cascades

Code, registration records and results for the paper *[TITLE PLACEHOLDER]* ([AUTHOR NAMES PLACEHOLDER]).

## Research question

A small language model answers first; a large model only checks the answer and writes its own answer only when the
check fails. Two questions follow. Can the check keep the cascade's answers within a chosen distance of the large
model's answers, with a guarantee that needs no gold labels? And when does the check cost less than letting the large
model answer every question? We answer both in one path of three pre-registered studies.

## The method

The small model answers every question (greedy decoding). The large model does not generate; it reads the question,
the small answer and a fixed judge question ("Check the solution above. Is its final answer correct? Reply with only
Yes or No.") in one forward pass. On a local GPU the score is a logistic regression over six features of that pass
(VtE); through an API it is the log-odds log P("yes") − log P("no") read from the top-20 log-probabilities of a
one-token reply (V5). If the score passes a threshold the small answer is returned; otherwise the large model answers.

The threshold is calibrated without gold labels. The loss of a question is D = 1 when the small answer is accepted
but differs from the answer the large model would have given. Learn-then-Test tests the score quantiles of a
calibration set from the strictest, with a Clopper–Pearson bound, and keeps the loosest threshold whose bound stays
≤ ε (δ = 0.10). For exchangeable calibration and test questions the rate of accepted disagreements is then ≤ ε with
probability ≥ 1 − δ.

Whether the cascade saves anything is a separate question. Accepting a small answer saves the large model's writing
(output tokens), but every question pays the large model's reading (input tokens of the check) and the small model's
cost. With accept rate a and output/input price ratio r, a regime model predicts the cost ratio against the large
model alone and the break-even accept rate a*(r). Every study wrote this prediction, and hashed it, before any test
data of its settings was used.

## One path, three studies

| study | when | what | registered verdict |
|---|---|---|---|
| **Study 1, local-gpu** | 2026-11-11 to 11-12 | one RTX 3090, batch 1, GSM8K-train splits; round 1: Qwen2.5-0.5B → 7B, round 2: Llama-3.2-1B → 3.1-8B; speculative decoding (SD) is the rival | round 1 gate **RED**; round 2 part of the joint verdict below |
| **Study 2, api-cost** | 2026-11-12 to 11-13 | Qwen2.5-7B run locally as the small model; five large models through OpenRouter; GSM8K, MATH-500, TriviaQA (15 settings) | **CONTINUE** (rounds 2 and Study 2, one SPEC) |
| **Study 3, code-transfer** | 2026-11-14 to 11-16 | the regime model transferred to a new task type, code generation (HumanEval+, MBPP+; 540 tasks), three large models | **ADOPT-8.2** |
| AutoMix comparison | 2026-11-14 to 11-16 | AutoMix self-verification (P10) as a rival score on the 15 Study 2 settings (reported) | in the Study 3 verdict |
| market map | 2026-11-16 | for which of the listed API models the regime model says the cascade pays, one dated price snapshot (descriptive) | — |

**Study 1** showed the signal and the guarantee but not a saving. Round 1: AUROC of agreement on TEST, VtE 0.925
[0.900, 0.947] against the best small-only score 0.844 [0.810, 0.877]; the guarantee held (re-split violation 0.016
and 0.003, limit 0.12); but VtE-R was slower than SD (latency ratio 0.446 against 0.396), so the gate was RED. Round 2
(Llama) repeated the signal (AUROC difference 0.062 [0.025, 0.100]) and the regime model, hashed before TEST, predicted
that SD wins on the GPU: observed latency ratios against the large model alone were 0.475 for SD and 0.561 to 0.581
for the cascades. On one GPU at batch 1, SD already makes the large model's reading cheap.

**Study 2** moved the same cascade to paid APIs, where output tokens cost more than input tokens. All four
registered hypotheses passed: signal (V5 beats the small-only scores in 12 of 12 settings, CI above 0 in 8),
guarantee (96 of 96 re-split cells ≤ 0.13, max 0.098), regime (the cascade costs less than the large model for L1 on
GSM8K and MATH, cost ratio 0.347 and 0.804, but not on TriviaQA, 1.658) and prediction (sign of the saving correct in
11 of 11 settings, 0 of 3 errors on a large model drawn by a hash rule after the freeze, and the GPU winner).

**Study 3** asked whether the regime model transfers to a task it was not built on. Both verdict hypotheses passed:
the predicted sign of the saving was right for all three models and the predicted cost ratio was within 0.10 of the
observed one for 2 of 3 (errors 0.043, 0.060, 0.128); the guarantee held in 17 of 18 cells (max 0.134). The cascade
itself did not win on code (below). V5 beat AutoMix self-verification in 15 of 15 Study 2 settings.

Full numbers: `results/study1/round1/results.md`, `results/study1/round2/results_A.md`, `results/study2/results_C.md`,
`results/study3/results_code.md`, `results/automix/results_automix.md`, `results/market_map/results_map.md`, and the
two decision files `results/study2/DECISION.md`, `results/study3/DECISION.md`.

## Limits

Reported in the results files, not hidden:

- **Thin margins in Study 3.** Both verdict hypotheses pass with the smallest possible margin: K-R needs 2 of 3 models
  within 0.10 and has exactly 2 (L5 misses with 0.128); K-G needs 17 of 18 cells and has exactly 17 (the failing cell,
  0.134, is just above 0.13). One more miss in either would have reversed the verdict.
- **The cascade does not win on code.** For none of the three large models is it the cheapest method or on the
  cost-accuracy frontier: cost ratio against the large model alone at ε = 0.05, L1 0.895 against 0.807 for small
  self-verify; L2 1.370 (more than the large model alone); L5 0.961 [0.918, 1.002]. Its accuracy is 2.5, 0.4 and 1.7
  points below the large model. What Study 3 supports is the regime model, not a saving. The signal is also weaker
  than on the Study 2 tasks (CI above 0 for one of three models).
- **GSM8K calibration.** The calibration questions of GSM8K come from the train split, where the small model is more
  accurate (0.962) than on the official test set (0.920). At ε = 0.05 the realised test risk of the cascade is 0.060
  to 0.080 for the five large models, above ε. A post-hoc check (added after the results, not used in any verdict)
  with 500 calibration questions drawn from the official test set gives mean risk 0.036 to 0.037 and a violation share
  of 0.103 to 0.131 over 1000 splits.
- **Cost depends on the rent of the local GPU.** With 0.40 USD/h instead of the 0.09 USD/h paid, the Study 2 cost
  hypothesis fails (MATH flips); at 0.20 USD/h it passes (report only).
- **"Competitive" means frontier membership, not cheapest.** For L1 the cascade is on the cost-accuracy frontier of
  all three Study 2 datasets, but another method is always cheaper; on MATH, V5 is not better than small
  self-consistency (CI of the difference includes 0 for all five models).
- **AutoMix on MATH** accepts 0.250 for all five large models: its score comes from the small model only and takes 14
  values, and LTT chose the same threshold in all five settings.
- **Set ordering in Study 3.** For 3 tasks (Mbpp/2, Mbpp/579, Mbpp/769) the expected output is built from a set of
  strings, so its order depends on Python's string hash seed. The sandbox starts each child with `python -I`, which
  ignores `PYTHONHASHSEED`, so the seed is random per process. Z (pass / fail) is not affected, but the output digest
  behind D is order-sensitive. This can only turn D = 0 into D = 1 (more questions escalated), never the reverse.
- **Code hashes.** Two code hashes printed in the round-2 / Study 2 records belong to code states whose bytes were not
  kept (`docs/HISTORY.md`); the numbers of those files are reproduced exactly from the saved outputs.
- **Exactness was verified on one machine** (x86-64, Python 3.11, the pinned wheels). Logistic regression and
  bootstrap sums use floating-point BLAS code; on another CPU the last digits of some values can differ.

## Reproduce from the saved outputs

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-analysis.txt && pip install --no-deps -r requirements-code.txt && pip install -e . --no-deps
mkdir -p runs && tar xzf vte_cascade_runs.tar.gz -C runs          # saved outputs: runs/study1, study2, study3, ...
vte study3 rebuild-groundtruth --run runs/study3                 # about 2 minutes, not in the archive
vte reproduce --runs runs --out results_reproduced                # every analysis, about 20 minutes on a CPU
pytest -m data                                                    # equivalence, prediction rebuilds, frozen code
```

`pytest -m data` checks that every value, table and verdict line in `results/` is reproduced (only dates and code
hashes may differ), that all five pre-registered prediction files are rebuilt from DEV and CAL data alone with their
recorded SHA-256, and that the code archives in `frozen/` have their recorded hashes. Step by step, and how to re-run
the GPU and API stages from scratch: [REPRODUCE.md](REPRODUCE.md).

## Repository

```
src/vte_cascade/   the package (core, tasks, providers, registration, one package per study); docs/ARCHITECTURE.md
configs/           settings and API configuration per study (shared schema)
results/           results per study: JSON, Markdown, figure data, figures, paper tables (CSV + LaTeX), DECISION.md
preregistration/   frozen SPECs, deviation logs, freeze records, OpenTimestamps proofs (byte-identical copies)
frozen/            the exact code that produced each result, with its recorded hashes
scripts/           GPU drivers (one per run day) and the release builder
tests/             unit, mock-API, sandbox, stand-in model, equivalence and rebuild tests
docs/              ARCHITECTURE.md (code), HISTORY.md (studies ↔ registration records, old ↔ new names)
```

One command runs every stage: `vte <study> <stage>` (for example `vte study2 analyze`); `vte --help` lists them.

## License and citation

Code: MIT ([LICENSE](LICENSE)). Model weights, datasets and API outputs have their own terms (REPRODUCE.md).
Citation: [CITATION.cff](CITATION.cff) (placeholder until the paper is public).
