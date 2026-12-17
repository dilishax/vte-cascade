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
