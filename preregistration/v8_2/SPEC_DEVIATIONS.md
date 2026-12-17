# SPEC v8.2 deviations and clarifications

Each entry: what, why, what instead, date. Every entry applies identically to all methods.
Entries marked "owner decision" were decided by the owner before any non-smoke run.

## D1. AutoMix number of samples and temperature (SPEC 3.6) — owner decision, 2026-11-14

- What: SPEC 3.6 says take k and the temperature from the official AutoMix repository or paper.
- Why: the sources disagree. Paper (arXiv 2310.12963v5, Appendix B): "For verification, we generate eight
  samples per question (temperature = 1)" and, in the datasets paragraph, "temperature=0.7 and draw 8 samples".
  Repository https://github.com/automix-llm/automix, commit 531af3ee3c4e4f4a53da1ffbc91dec4d6bb73781,
  `colabs/Step2_SelfVerify.ipynb`: `run_verification(..., temperature=1.0, n=8, stop='---', max_tokens=250)`
  defaults, but the call in the notebook uses `n=32`.
- What instead: primary k = 8, temperature 1.0 (paper k + repository default temperature), stop "---",
  max 250 new tokens. Code task only: 32 samples per task are drawn; the first 8 give the primary P10 score;
  the score from all 32 is reported as a sensitivity row (AUROC, accept, cost with its own measured GPU time),
  never used in a hypothesis. The 15 v8.1 settings (Part AUTOMIX) use k = 8 only.

## D2. AutoMix prompt adaptation (SPEC 3.6) — owner decision, 2026-11-14

- What: the official verifier prompt is context-grounded ("Context: ... Question: ... AI Generated Answer: ...
  Instruction: ... based on the provided context and question ... Evaluation: ... Verification Decision: The AI
  generated answer is Correct/Incorrect."), with 4 fixed few-shot examples that include a reasoning line.
- Why: our tasks have no context, and the SPEC few-shot examples (4 per dataset from DEV) have no reasoning text.
- What instead: the "Context:" line is removed and "based on the provided context and question" becomes "based on
  the question"; the four DEV examples (SPEC 3.6 rule)
  replace the official examples; their "Evaluation:" line is a fixed neutral sentence: "The answer solves the
  question as asked." (correct) / "The answer does not solve the question as asked." (wrong). The question is
  the task prompt; the AI generated answer is the full small reply (the same text the V call shows the large
  model). Score = official `compute_fraction_correct`: share of samples containing "the ai generated answer is
  correct" among samples containing "the ai generated answer is" (0 if none). Raw text completion (no chat
  template), as in the repository (completion API). The four examples appear in DEV order. No left truncation
  (the repository truncates to 3950 tokens for a 4k-context model; Qwen2.5-7B has 32k).

## D3. Execution time cap per (program, task) (SPEC 2.4, 2.5) — owner decision, 2026-11-14

- What: SPEC 2.4 gives a per-input time limit = the EvalPlus default.
- Why: EvalPlus 0.3.1 (`evalplus.eval.untrusted_check`) also caps the whole run of one program on one input group
  (base or plus) at min(60 s, sum of per-input limits) + 1 s (+1 s when all inputs are checked). Without the cap a
  program that hangs on every input of a 1000-input HumanEval+ task takes about 17 minutes, and our Z would differ
  from the official evaluator on slow programs.
- What instead: the EvalPlus cap is applied per (program, task, group). Inputs not run when the cap is reached get
  the output TIMEOUT. Z is unchanged (a TIMEOUT already fails the task), and D = 0 still implies equal Z. The number
  of (program, task) pairs that hit the cap is reported per model and split.

## D4. One execution environment for all labels (SPEC 1.3, 2.4, 2.5, 3.1, 7 V2) — owner decision, 2026-11-14, before the freeze

- What: SPEC 1.3 runs the small programs in the sandbox of the server (K1) and leaves the analysis to either machine.
- Why: D compares exact output digests and Z compares floats. Canonical, small and large programs must therefore run
  in one environment; float results can differ between environments (on a Python 3.13 machine the canonical
  HumanEval/32 solution failed the `find_zero` oracle on some plus inputs).
- What instead: after the GPU stage and before the a-priori file, a laptop step (`scripts/code_relabel_local.py`)
  re-runs in the sandbox the canonical solutions of every task in the splits (expected outputs, timings and the
  exclusion rules of SPEC 3.1 / C6 / C7) and the small greedy programs of DEV, CAL and TEST (Z, output digests).
  D, Z and check V2a use these laptop results together with the large programs, which are also run on the laptop.
  The a-priori file, K-DEVCAL and K-TEST refuse to start without this step. A task whose canonical solution fails on
  the laptop is dropped from its set and listed (it counts as excluded in V1). The server labels are kept; per set,
  the number of small-program digests and Z values that differ between server and laptop is reported (report only).
  Not changed: the AutoMix few-shot examples (chosen in K1 on the server by server Z) and the visible-example
  scores P5 / P9 (small and SC programs compared on the server, within one environment).

## Clarifications (no deviation)

- C1. Task prompt: EvalPlus `make_raw_chat_prompt` (evalplus 0.3.1) strips the dataset prompt and ends the user
  turn with a newline: `<instruction>\n```\n{prompt.strip()}\n```\n`. This exact text is used. EvalPlus' own
  local-model path also pre-fills an assistant prefix; that is not used (SPEC 2.1/2.2: user turn only, same for the
  local and the API model).
- C2. Network block (SPEC 2.4, "record how"): a seccomp filter in the program process makes the `socket`,
  `socketpair`, `connect` ... system calls fail with EPERM (unprivileged network namespaces are blocked on the
  laptop by AppArmor). Recorded per run in the sandbox settings file.
- C3. Scores when the small answer is None: P5 and P9 = 0 (no program to run); D = 1 anyway.
- C4. EvalPlus 0.3.1 `unsafe_execute`: the HumanEval/32 (`find_zero`) special oracle ends with `continue` before
  `details[i] = True; progress.value += 1`, so the official evaluator reports FAIL for every program on this task,
  including the canonical solution. Our Z applies the oracle as intended (pass iff |poly(x)| <= atol). Check V2a
  counts this task as a disagreement whenever our Z = 1 there; it is listed in the results.
- C5. "No extractable program" (SPEC 2.3): the sanitizer output does not parse or defines no top-level function,
  class or variable with the entry-point name (the EvalPlus sanitizer returns plain prose unchanged).
- C6. Canonical-solution check (SPEC 3.1): a canonical solution "times out" if one input group (base or plus) does
  not finish within the EvalPlus total cap (60 s + 2 s; per input at most 60 s); any exception, crash or timeout
  excludes the task.
- C7. Canonical-solution check (SPEC 3.1), added 2026-11-14 before the freeze: a task is also excluded if its canonical
  solution, run again as a program, does not pass all its inputs under our Z comparison in the execution environment
  (server K0 and laptop re-run, D4). Such tasks are listed with the reason.
- C8. Timing (SPEC 2.4, D3), fixed 2026-11-14 before the freeze: only the call of the program counts against the
  per-input limit and the group cap, as in EvalPlus (which times the call). Hashing a returned value for D and the Z
  comparison have their own allowance (60 s per input). Found in local tests: HumanEval/100 and HumanEval/130 return
  lists of up to 1,000,000 elements; hashing them took longer than the 1 s limit, so their canonical solutions were
  falsely marked TIMEOUT.
- C9. AutoMix batching (SPEC 3.3, 3.6), fixed 2026-11-15 after the freeze, during K1 full: on the 3090 one long code
  task with k = 24 extra samples ran out of GPU memory even at one question per batch (K1 FAILED, 2026-11-14 23:53).
  After that point the samples of one question are now split over several `generate` calls (halved on each
  out-of-memory). Each sample keeps its own seed. In float32 the texts do not depend on the split (unit test); in
  float16 a different batch size can change a sampled token, exactly as the existing halving of questions per batch
  already did in DEV and CAL. Without out-of-memory the new code gives byte-identical output to the old code (laptop
  check, 2026-11-15). The measured AutoMix GPU seconds (P10 cost, SPEC 3.3) can be a little higher for split
  questions; they are reported as measured. The driver also sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  (byte-identical output with and without it, laptop check). No score, label or rule changes.
  Outcome (3090, 2026-11-15): after the restart one question per batch fitted; the sample split never ran (no
  "samples per call" line in the log), so every K1 and AM1 sample comes from the unchanged code path.
  Commits after the freeze (list added at close-out, 2026-11-16). `SPEC_FROZEN.txt` has `frozen_at=2026-11-14 18:30:17`.
  This is the clock of the GPU server, taken as UTC (inferred: the resumed `K0 DONE 2026-11-15 10:38:19` comes after the
  fix commit of 09:29:29 UTC, which fits UTC and not +03:30). Commit times below are UTC; the repository shows them in
  +03:30. `code_sha256` is the SHA-256 over the `.py` files of `src/vte_cascade/`.
  - Before the freeze, for reference: 3a71e87 (2026-11-14 14:49:00) and 729d5db (2026-11-14 18:07:40, 23 minutes before
    the freeze; files `configs/api_openrouter_v8_2.json` (price date) and `scripts/run_automix_local.py`). Both have
    `code_sha256` 1bbf1d3469758a2b…, the value in `SPEC_FROZEN.txt`. Read in +03:30, 729d5db (21:37:40) looks later
    than "18:30:17"; it is not.
  - 64655ff, 2026-11-15 09:29:29: `scripts/run_all_gpu_v8_2.sh`, `src/vte_cascade/automix.py`, `tests/test_automix.py`
    (this entry C9). `code_sha256` becomes d6e812878309f439…, the value in every v8.2 results file and of HEAD.
  - 8a3d2ca, 2026-11-16 09:57:36: `configs/api_openrouter_v8_2.json` (`prices_verified_on` 2026-11-16). The edit was made
    before the API stages (the run copy `runs/out_code/config_code.json` has the same content) and committed at close-out.
  - 306d8db, 2026-11-16 09:57:36: `.gitignore`.
  - 9a75f23, 2026-11-16 10:12:58: `tests/test_configs.py`, `src/vte_cascade/__init__.py` (empty file, `code_sha256`
    unchanged).
  - d5cecb1, 2026-11-16 10:21:00: `tests/test_reproduce_v8_2.py`, `scripts/rebuild_groundtruth.py`,
    `scripts/export_paper_tables.py`, `results/v8_2/` (14 byte-identical copies of saved result files).
  - 7f08f03, 2026-11-16 10:21:00: `README.md`, `REPRODUCE.md`.
  - ab4486c, 2026-11-16 10:21:59: `preregistration/README.md`, `preregistration/v8_2/` (this file, its registered
    version, the OpenTimestamps proofs of the SPEC and of the registered version, `SPEC_FROZEN.txt`); documents only.
  - 1bb6cef, 2026-11-16 14:03:02: `.gitignore`, `tests/data/openrouter_models_sample.json` (test fixture that the
    ignore rule `data/` had kept out of the repository).
  - faa93e8, 2026-11-16 14:03:02: `tests/test_reproduce_results.py` (the SPEC hash is not compared where the v8.1 SPEC
    file is withheld).
  - 12da3e4, 2026-11-16 14:03:12: `preregistration/v8_2/SPEC_DEVIATIONS.md` (this list).
  - ad43a6e, 2026-11-17 04:29:43: `tests/test_predictions_rebuild.py` (rebuilds both prediction files from DEV and CAL
    data and checks the recorded SHA-256), `preregistration/v8_2/predictions_code_apriori.json.ots`,
    `preregistration/v8_2/predictions_code.json.ots` (completed proofs, Bitcoin block 976105, which is after the first
    TEST call), `preregistration/README.md`, `README.md`, `REPRODUCE.md`.
  - 1400e04, 2026-11-17 04:30: `preregistration/v8_2/SPEC_DEVIATIONS.md` (this list).
  - 134d739, 2026-11-17: `src/vte_cascade/code_api.py`, `preregistration/README.md`, this file (entry C10).
  - 72d627d, 2026-11-17 11:15: `tests/test_code_hash_c10.py`, the set-ordering limit in `README.md`,
    `ANONYMOUS_REVIEW.md`, `preregistration/README.md` and the last line of C10.
  - 3b05fa4, 2026-11-17 12:25: `scripts/code_api_test.py` (example registration reference, docstring only).
  - The commit that adds entry D5 below: this file only.
  The commits of 2026-11-16 were made after the verdict file was written (2026-11-16 09:22 UTC). None changes a number,
  a score, a label or a rule.
- C10. Language of one console message (SPEC 6.2), changed 2026-11-17 for the release, after the analysis: SPEC 6.2
  says the run stops after K-DEVCAL "with a Persian message". The run used that message. For the public code its text
  is translated into English (`code_api.PAUSE_MESSAGE`, same content, same exit code 3, same stop). No score, label,
  rule or saved output changes; the message is printed only. The package hash changes from d6e812878309f439… (the
  hash recorded in every v8.2 results file) to 2d6fb41d85e57373…; `tests/test_reproduce_v8_2.py` and
  `tests/test_predictions_rebuild.py` pass with the new code.
  `tests/test_code_hash_c10.py` puts the original message text back into a copy of the package and checks that the
  package hash is then d6e812878309f439…, and that the released package has 2d6fb41d85e57373….

## D5. Registration service (SPEC 6) — owner decision, 2026-11-14, before the freeze (written here 2026-11-17)

- What: SPEC 6 says public registration on OSF.
- Why: the owner could not create an OSF account.
- What instead: OpenTimestamps proofs (no account needed).
  - `SPEC.md` and `SPEC_DEVIATIONS.md` (the registered version, `SPEC_DEVIATIONS_registered.md`, SHA-256
    774b3955…): proofs created 2026-11-14 16:21 UTC; Bitcoin-confirmed in block 975819 (block time 2026-11-14
    16:57:27 UTC; also blocks 975820 and 975830), before the first full run (18:30:17, GPU server clock read as UTC).
  - `predictions_code_apriori.json` (68b01530…) and `predictions_code.json` (07f0d7eb…): proofs created 2026-11-16
    08:43 UTC, before the first TEST call (08:46:18 UTC); Bitcoin-confirmed in block 976105 (block time 2026-11-16
    09:59:49 UTC), after it.
  - According to the owner, the files and their hashes were also sent to the advisor by e-mail (not recorded in
    this repository).
  - The claim that the predictions do not use TEST rests on `tests/test_predictions_rebuild.py`, not on the proofs.
- The word OSF in `SPEC.md` and in console messages of the code refers to this registration step.
- Placement: D5 is written after C10, not with D1–D4, so that the text before "- C9." stays identical to the
  registered version (SHA-256 774b3955…).
