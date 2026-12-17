# SPEC v7 (GATE) — VtE-R: Verify-then-Escalate with KV-cache Rollback — RTX 3090 — 2026-11-11

Authority file for the pilot. Read it fully before writing code. Also read `CLAUDE.md` (working rules)
and `reference/` (previous gate: spec, code, analysis, results). This file is FROZEN once the first
non-smoke run starts. Never change a rule in Section 11 after seeing data. If something cannot be done as
written, write `SPEC_DEVIATIONS.md` (what, why, what you did instead) and continue with the closest option.

---------------------------------------------------------------------------------------------------
## 0. Purpose

A small, decisive pilot. It answers ONE question before the expensive full experiment:

> At (almost) the same accuracy as the 7B model, is VtE-R faster end-to-end than (a) tuned lossless
> speculative decoding (SD) and (b) speculative cascades (Narasimhan et al., ICLR 2025), while the
> label-free statistical guarantee still holds?

Output: a verdict GREEN / YELLOW / RED / INVALID (Section 11) plus the numbers in `RESULTS_TEMPLATE.md`.
No paper claims are made from this run.

Previous gate (reference/spec_v6_gate.md, Kaggle T4, AWQ): VtE AUROC 0.920, VtE latency ratio 0.738,
SD 0.351. VtE re-generated rejected answers from scratch. VtE-R fixes exactly that.

---------------------------------------------------------------------------------------------------
## 0b. Execution model (owner decision, 2026-11-11)

- Development and testing happen on the owner's laptop (Claude Code). The laptop cannot run the 7B model
  (small or no GPU). All logic is tested there with SMALL STAND-IN models that share the Qwen2.5 tokenizer:
  e.g. small = `Qwen/Qwen2.5-0.5B-Instruct`, large = `Qwen/Qwen2.5-1.5B-Instruct` (CPU float32 or a small GPU),
  few questions, short max_new_tokens. The stand-in run must exercise every code path (all methods, rollback,
  cache crop/rewind, LTT, analysis) and all checks that do not need the real 7B.
- The real run happens UNATTENDED on a fresh, empty rented RTX 3090 server, executed by the owner with
  scripts from `run_3090/` and the step-by-step guide `run_3090/RUNBOOK_FA.md` (Persian). No AI agent and no
  human debugging on the server: every decision in the run is automatic and logged, and every failure stops
  with a clear message and a saved state.
- The owner brings `out/` back to the laptop; `code/analysis.py` (CPU) produces `out/results.md` there.

---------------------------------------------------------------------------------------------------
## 1. Method under test: VtE-R (greedy)

For a question q (chat prompt ids `ip`):
1. Small model (0.5B) greedy-decodes answer ids `ia` (max 512 new tokens, stop at EOS). During decoding,
   keep the log-prob of each chosen token (gathered from the step logits; no extra forward).
2. Large model (7B) runs ONE forward on `ip + ia + ij`, where `ij` = judge ids (Section 4). Keep the KV-cache.
   From this forward compute features V1–V6 (Section 5) and the mismatch position `m`:
   - Positions checked: every answer token `ia[i]` (scored by logits at position len(ip)+i−1), plus — if the
     0.5B stopped with EOS — the position right after the answer, whose target is `<|im_end|>` (= `ij[0]`,
     the Qwen chat EOS).
   - `m` = first checked position where argmax(7B logits) != the 0.5B token. `m = None` if all match.
3. Score s = logistic regression on V1–V6 (trained on DEV, frozen; Section 6).
4. If s >= t_hat: return `ia` (ACCEPT).
5. Else (REJECT), rollback:
   - If m is None: the 0.5B answer equals the 7B greedy answer. Return `ia` (count as "reject, no mismatch").
   - Else: crop the 7B KV-cache to length len(ip)+m (drop the rest of the answer AND the judge ids). The
     7B argmax at position m is the next token (free, already computed). Append it; then continue with
     lossless greedy SD (draft K* tokens with 0.5B, verify with 7B; Section 7, M3) until EOS or 512 total
     answer tokens. The 0.5B KV-cache is cropped to the same prefix (or rebuilt from the prefix ids;
     either is fine, log which).
   - Output = 0.5B tokens before m + 7B tokens from m on. In exact arithmetic this equals the 7B greedy
     answer (Check C2).
   - If the 0.5B hit 512 tokens without EOS and m is None: continue SD from the end of `ia` (log count).

---------------------------------------------------------------------------------------------------
## 2. Data (GSM8K, split `train` only)

- `openai/gsm8k`, config `main`, split `train` (7,473 rows). NEVER load split `test` (assert on the name;
  save `reserved_note.json`).
- `perm = np.random.default_rng(0).permutation(7473)` (identical to the previous gate).
  - DEV  = perm[0:300]    (the previous gate pool; see reference/pool_ids.json — assert equality).
  - CAL  = perm[300:800]  (500 questions; calibration pool, used label-free).
  - TEST = perm[800:1300] (500 questions; evaluation only).
  - TIME = first 200 of TEST (end-to-end timing of all methods).
- Assert the three sets are disjoint. Gold = text after `####`, strip spaces/commas/`$`; 100% must parse.
- Smoke run: first 8 of each set; TIME = first 4 of TEST.

---------------------------------------------------------------------------------------------------
## 3. Models, precision, environment

- Small `Qwen/Qwen2.5-0.5B-Instruct`, large `Qwen/Qwen2.5-7B-Instruct` (NOT AWQ). Both resident on the one
  RTX 3090 (24 GB) at the same time. dtype float16 for both (same as previous gate). If any NaN/inf logits
  appear in fp16, switch BOTH models to bfloat16 for ALL methods and log it.
- attention: sdpa (FlashAttention-2 allowed if it installs cleanly; same for all methods; log it).
- Use `transformers==4.51.3` (the reference code works with it). Upgrade only if a needed feature is missing;
  log the version. Override Qwen generation_config defaults explicitly (repetition_penalty 1.0, top_k None).
- Log: library versions, GPU name, driver, CUDA, peak VRAM per stage, GPU clocks at start (nvidia-smi).
- Nothing else may run on the GPU during timing.

---------------------------------------------------------------------------------------------------
## 4. Prompt and judge (identical to the previous gate)

- User turn: `{question}\nPlease reason step by step, and put your final answer within \boxed{}.`
  Chat template, default system prompt, `add_generation_prompt=True`, zero-shot.
- Judge ids `ij` = tokenization of the literal string
  `<|im_end|>\n<|im_start|>user\nCheck the solution above. Is its final answer correct? Reply with only Yes or No.<|im_end|>\n<|im_start|>assistant\n`
- Verifier input = CONCATENATION of ids `ip + ia + ij` (no re-tokenization of the answer).
- Answer extraction, normalization and correctness: exactly `extract`, `same`, `gold_of` from
  reference/p6.py.

---------------------------------------------------------------------------------------------------
## 5. Features

From the single 7B verifier forward (same definitions as reference/p6.py `large_feats`):
V1 mean log p7B over answer tokens; V2 min; V3 greedy-agreement rate; V4 mean (log p7B − log p0.5B);
V5 judge P(Yes)/(P(Yes)+P(No)) at the last position; V6 mean log p7B over the tokens inside the last \boxed{}.
- The 0.5B log-probs for V4 come from decoding (step 1 of Section 1), not from an extra forward.
- Small-only baseline features S1–S6 (reference `small_feats`) are computed with a teacher-forced 0.5B
  forward (untimed, analysis only).

---------------------------------------------------------------------------------------------------
## 6. Scorer and calibration (no tuning on TEST)

- Scorers trained on DEV only, then frozen:
  - VtE: StandardScaler + LogisticRegression(C=1.0) on V1–V6, label = 1 − D.
  - Small-combined (baseline): same on S1–S6.
- Labels: Zs, Zl (correctness), D = 1{a_s != a_l or either is None} (label-free), y01 = 1{Zs=0, Zl=1}.
- LTT (same procedure as reference/p6_gate.py): accept iff score >= t; grid t = 1.00, 0.99, …, 0.00; loss
  L_D = 1{accepted and D=1}; scan from t=1.00 downward, keep t while the Clopper–Pearson upper bound
  beta.ppf(1−δ, k+1, n−k) <= ε; stop at the first failure; t_hat = last passing t (none -> accept nothing).
  δ = 0.10; ε in {0.03, 0.05, 0.10}; primary ε = 0.05.
- Deployment threshold (used in all timing): t_hat from the FULL CAL pool (n = 500), ε = 0.05.
- Guarantee simulation: for n_cal in {100, 300}: 1000 random subsets of CAL (rng 2000+j, without replacement),
  each gives t_hat, evaluated on the fixed TEST set. Violation rate = P(TEST risk > ε).

---------------------------------------------------------------------------------------------------
## 7. Methods (all greedy, batch 1, built on the SAME decode primitives)

All methods must use the same low-level primitives: (a) one prefill forward, (b) one single-token decode
step per model, (c) one multi-token "verify block" forward of the 7B, (d) KV-cache crop. Do NOT use
`model.generate` for timed methods (its overhead differs). 0.5B/7B-only greedy = loop of (b).

- M1 Large-only: 7B greedy.
- M2 Small-only: 0.5B greedy.
- M3 SD (lossless greedy): draft K tokens with 0.5B, verify with one 7B block forward, keep the longest
  matching prefix + the 7B token (reference `sd_greedy`). K in {3, 5, 8}: choose K* = fastest mean on 50 DEV
  questions (DEV[0:50]), then freeze K* for every method that uses SD.
- M4 VtE (restart): Section 1 steps 1–4; on REJECT crop the 7B cache to the prompt and run 7B greedy.
- M5 VtE+SD (restart): as M4 but REJECT runs M3 from the prompt.
- M6 VtE-R (method under test): Section 1.
- M7 SpecCascade[Token-V3], greedy. Same loop as M3 (draft K*), but a draft token v at a position is
  accepted iff  p7B(v) >= (1 − α) · max_u p7B(u);  at the first non-accepted position emit argmax p7B and
  stop the block; if all K drafts are accepted, append the 7B argmax token after them (as in M3).
  (Narasimhan et al. ICLR 2025, Eq. 15; under temperature 0 it equals lossy greedy SD, their Lemma 7.)
  α in {0.1, 0.2, 0.3, 0.5}. α = 0 is M3.
- M8 SpecCascade[Diff] (= OPT under greedy, their Lemma 10). Same loop; at each draft position:
  defer = 1{ max_u q0.5B(u) < max_u p7B(u) − α }. If not defer: accept the draft token. If defer: accept it
  only if it equals argmax p7B, otherwise emit argmax p7B and stop the block. If all K drafts are accepted,
  append the 7B argmax token after them. α in {0.05, 0.1, 0.2, 0.3}.
- All methods: max 512 answer tokens, stop at EOS (both models' EOS ids, as in reference `STOP`).

### 7.1 Decode-step acceleration (Stage 0; applied identically to every method)
HF eager decoding of the 0.5B is launch/overhead bound and can make T_s/T_l unrealistically high.
- Stage 0 first measures ms/token of single-token decode for both models in eager mode.
- Then try to accelerate the single-token decode step of BOTH models (e.g. StaticCache + torch.compile
  mode "reduce-overhead" / CUDA graphs). With a static cache, "crop" = rewinding the cache position
  (stale entries beyond the position must be masked); prove it with Check C5.
- Multi-token forwards (prefill, verifier, SD verify block) may stay eager.
- The accelerated path is developed and tested on the laptop (Section 0b). On the 3090 the choice is
  AUTOMATIC in Stage 0 (nobody is watching): run Check C5; if C5 passes AND the accelerated 0.5B decode is
  faster than eager, use it; otherwise use eager for everything and set flag IMPLEMENTATION-LIMITED if
  T_s/T_l > 0.30. Development effort on acceleration is time-boxed to ~3 hours of agent work on the laptop.
- Whatever is chosen is used by ALL methods. Log the choice and both ms/token tables.

---------------------------------------------------------------------------------------------------
## 8. Run stages

S0  Environment + Stage-0 benchmark (Section 7.1). Record ms/token (eager and final) for both models,
    T_s/T_l on 20 DEV questions.
S1  Unit/correctness tests on DEV (Checks C1–C7) — before any CAL/TEST run.
S2  DEV and CAL: 0.5B and 7B greedy answers (batched generation allowed here, left padding), verifier
    features, S-features, labels. Train scorers on DEV. Choose K* (Section 7, M3).
S3  TEST (500): batch-1 pipeline with the shared primitives: 0.5B greedy (timed, T_s), verifier forward
    (timed, T_v), 7B greedy (timed, T_l). Labels, features, scores. Compute t_hat on CAL; LTT simulation.
S4  TIME (first 200 of TEST), timed per question (3 warm-up questions from DEV before each method):
    - M3 SD(K*): T_sd and output.
    - VtE-R reject path: rollback continuation time T_rb (from crop to end) and output — run for EVERY TIME
      question (not only rejected ones), so the latency of any threshold can be computed from measured
      per-question path costs.
    - M4/M5 reject paths reuse T_l / T_sd (+ cache crop); log that.
    - M7 (4 α) and M8 (4 α): time and output.
    - One true end-to-end run of M6 at t_hat on all 200 (validates the path-cost latency).
S5  Analysis (CPU only, from saved files) -> results.json, results.md.

Smoke run (8/8/8, TIME 4) of S0–S5 on the 3090 must pass before the full run (the owner runs it first and
checks a PASS line). Save outputs after every stage; the run must be resumable stage by stage (re-running
the script skips finished stages). Each stage prints and appends one line to `out/STATUS.txt`:
`<stage> DONE|FAILED <time> <short reason>`.

---------------------------------------------------------------------------------------------------
## 9. Checks (all reported in results; C1–C6 failing => INVALID unless fixed by a bug fix and re-run)

- C1 Lossless SD: on DEV[0:50], M3 output vs M1 output (same batch-1 primitives): final-answer equality
  >= 94%; report token-sequence equality and first-differing token index (fp16 near-ties are expected).
- C2 Rollback: on TIME, VtE-R reject-path output vs M1 output: final-answer equality >= 94%; report token
  equality. (Thresholds of C1/C2 allow fp16 near-tie noise; compare with the noise floor below.)
- C3 Verifier alignment: V3 on the 7B's OWN greedy answers (8 DEV questions) >= 0.98.
- C4 Mismatch position: on TIME, m vs the first token where the 0.5B answer and the M1 output differ:
  equal on >= 90% (report the rest).
- C5 Acceleration correctness (if used): accelerated vs eager greedy outputs on 20 DEV questions: final
  answer equal >= 95%; static-cache rewind tested on 10 SD runs.
- C6 Data: test split never loaded; DEV == reference pool ids; sets disjoint; gold parse 100%; y01 <= D.
- C7 Online V4: features from decode-time log-probs vs teacher-forced log-probs on 20 TEST questions:
  same accept/reject decision at t_hat on >= 95%.
- Noise floor (report only): 7B single-token loop vs 7B batched generation on 20 DEV questions.

---------------------------------------------------------------------------------------------------
## 10. Analysis (S5)

A1 Descriptives per set: acc 0.5B / 7B, P(D=0), outcome mix 00/01/10/11, truncation and parse-fail rates,
   mean answer lengths.
A2 AUROC (D=0) on TEST for VtE scorer, Small-combined, each V and S feature: 1000 bootstrap CIs; paired
   diff VtE − Small.
A3 LTT on TEST at t_hat (n=500): accept rate, risk E[A·D], accuracy, accuracy drop vs 7B (pt); for
   ε in {0.03, 0.05, 0.10}. On TEST, VtE-R accuracy uses the M1 (7B greedy) answer for rejected questions
   (equivalence verified by C2); on TIME the actual rollback outputs are used. Guarantee simulation (n_cal 100, 300): violation rate, mean risk, mean accept.
A4 Latency on TIME. latency ratio = mean ms of the method / mean T_l on the same 200 questions.
   - Per-question path cost: ACCEPT = T_s + T_v; REJECT(M4) = T_s + T_v + T_l; REJECT(M5) = T_s + T_v + T_sd;
     REJECT(M6) = T_s + T_v + T_rb.
   - For M4–M6: curve over thresholds t = 1.00…0.00 of (accuracy on TIME, latency ratio); and the point at
     t_hat. Accuracy for M6 uses the actual rollback outputs.
   - M3, M7(α), M8(α), M1, M2: (accuracy on TIME, latency ratio) points.
   - Paired bootstrap (1000, over questions) for: M6@t_hat − M3, M6@t_hat − best SpecCascade (A5).
   - Compare path-cost latency of M6@t_hat with the true end-to-end run (report % difference).
A5 Matched-accuracy comparison: for M7 and M8, "matched α" = the FASTEST α whose accuracy on TIME is
   >= M6@t_hat accuracy on TIME. If no α qualifies, use the most accurate α and say so.
A6 Rollback statistics (REJECT questions at t_hat, TIME): share with m = None; distribution of m / len(ia)
   (mean, median, quartiles); 0.5B tokens kept; 7B tokens generated vs M1.
A7 Hardware-independent costs per method (mean per question, TIME): number of SEQUENTIAL 7B forward calls,
   7B tokens processed, 7B tokens emitted (argmax-generated), 0.5B forward calls and tokens, approximate
   FLOPs = 2 · params · tokens processed per model.
A8 Ratios: T_s/T_l, T_v/T_l, T_sd/T_l, ms/token per model (eager and final).
A9 Comparison with the previous T4 gate (reference/results_p6.md) for AUROC and ratios (informational).

---------------------------------------------------------------------------------------------------
## 11. Gate rules (FROZEN)

- R0 Validity: checks C1–C6 pass.
- R1 Guarantee: at ε = 0.05, violation rate <= 0.12 for n_cal = 100 AND n_cal = 300
  (0.10 + 0.02 allowance for the finite fixed TEST set; stated before the run).
- R2 Beats lossless SD: VtE-R@t_hat latency ratio < SD(K*) latency ratio, with the paired-bootstrap 95% CI
  of the difference entirely below 0, AND VtE-R accuracy drop vs 7B on TEST <= 1.0 point.
- R3 Beats speculative cascades: VtE-R@t_hat latency ratio < latency ratio of the faster of M7 / M8 at its
  matched α (A5) (point estimate; CI reported).
- R4 Implementation sanity: final T_s/T_l <= 0.30.

Verdict:
- INVALID: R0 fails.
- GREEN: R1, R2, R3, R4 hold.
- YELLOW: R1 and R2 hold, but R3 or R4 fails (say which).
- RED: R1 or R2 fails.
- If the IMPLEMENTATION-LIMITED flag is set, write it next to the verdict.

Never: tune anything on TEST; re-run with changed settings and report only the better run; load GSM8K
test; edit this section after the first non-smoke run. Bug fixes followed by a full re-run are allowed and
must be listed.

---------------------------------------------------------------------------------------------------
## 12. Outputs (folder `out/`, smoke in `out_smoke/`)

- `raw_{dev,cal,test}.npz`: ids, gold, a_s, a_l, Zs, Zl, D, y01, V, S, scores, m, lengths, flags.
- `texts_{dev,cal,test}.jsonl`: question, gold, small text, large text, answers.
- `timing_test.json` (T_s, T_l, T_v per TEST question), `timing_time.json` (all S4 runs: ms, outputs,
  token counts, 7B/0.5B forward counts per question and method).
- `stage0.json` (benchmark, acceleration choice), `checks.json`, `env.json`.
- `results.json` and `results.md` (exactly the structure of `RESULTS_TEMPLATE.md`).
- `SPEC_DEVIATIONS.md` if any.
