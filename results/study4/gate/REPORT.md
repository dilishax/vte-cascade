# Study 4 Gate Report (Phase B9, 2026-12-16)

**Registered verdict: `REGIME-SUPPORTED` (H-R1 and H-R2 met; H-R3 and H-R4 not met; H-R5 met; 0 of 6 cells GO).**

Protocol: `docs/study4/SPEC.md` (SHA-256 `1498b5eae24e741d3e5f23a2ad38a8e7cdb996b6a020615fa065db2e319a5d9f`, frozen in commit `2668253`).
Registered outputs (untouched, evaluated once): `results/study4/gate/evaluation.json`, `results/study4/gate/api_latency.csv`.
Closeout script (CPU only, USD 0, read-only over all locked files): `src/vte_cascade/study4/closeout.py` (`results/study4/gate/closeout_summary.json` and companion CSVs).
Confirmation blocks `B1` and `B2` were **never read or run**.

---

## 1. Integrity, Budget, and Execution Summary

| item | verified value |
|---|---|
| Protocol freeze (`SPEC.md`, `teachers.json`) | commit `2668253` (2026-12-15 13:17 +03:30), `.ots` stamped |
| Manifest freeze (seed `20261205`, 0 overlaps/exposure) | commit `8b65614` (2026-12-15 13:17 +03:30), `.ots` stamped |
| B3 local GPU drafts (`Qwen2.5-7B-Instruct @ a09a354`, RTX 3090) | 2,820 questions (1,410 MATH-H + 1,410 MMLU-PRO), 9,251.7 s (**2 h 34 min 12 s**), 132 file hashes verified |
| B4 probe (`180` API calls) | T1, T2, T4 passed on pinned endpoints (0 fallbacks); re-quote USD 2.21 (< 8.50 stop) |
| Lock L0 (`predictions_L0.json`) | commit `b75a9ae` (2026-12-15 22:07:59 +03:30), `.ots` stamped |
| ROUTER-TRAIN API (`3,600` calls) | 22:11:50 to 03:58:47 (+03:30) — 100% after L0 commit, 100% before L1 commit |
| Lock L1 (`predictions_L1.json` + 12 frozen P3/P4 routers) | commit `c3ea4fd` (2026-12-16 04:04:11 +03:30), `.ots` stamped |
| GATE API (`3,600` calls) | 04:05:51 to 09:41:41 (+03:30) — 100% after L1 commit |
| Provider pinning across all `7,380` API records | **0** fallback or mismatched providers |
| Recorded API spend (local cache; not billing-reconciled) | probe USD 0.0538 + RT USD 1.2525 + GATE USD 1.2496 = **USD 2.5560** (hard cap USD 10.00, stop 9.50) |
| Reserved confirmation blocks `B1`, `B2` | untouched (0 draft dirs, 0 API files) |
| Deviations (`docs/study4/DEVIATIONS.md`) | None registered. Operational note (`RUNLOG.md`): one HTTP 403 occurred after a network switch on the last `mmlu_pro|T4` G call; resume completed the single missing record on the same pinned endpoint (`tenstorrent/fp8`). |

---

## 2. Registered Gate Results (SPEC §6–§7)

### 2.1 Registered Hypotheses and Verdict

| hypothesis | rule | registered result | status |
|---|---|---|---|
| **H-R1** (coverage) | ≥ 80% of 42 locked quantities (`S∞` and each `M_R`) inside L1 95% PI | **38 / 42 (90.5%)** (all 4 misses in `math\|T1`; cell quantities share GATE questions) | **met** |
| **H-R2** (regime label) | ≥ 5 / 6 observed labels match L1 label | **5 / 6** (5 / 6 on clear cells; only miss: `math\|T4`, `RIVAL-PAYS` vs `NO-SAVING`) | **met** |
| **H-R3** (point accuracy) | MAE over `S∞` and `M` (12 values) ≤ 3.0 pp | **7.01 pp** (L1 noise floor: **5.18 pp**) | **not met** |
| **H-R4** (bias on `S∞`) | 95% CI of mean signed error (L1 − GATE) contains 0 (E7: GATE noise only) | **+6.35 pp**, 95% CI **[+1.10, +10.51]** | **not met** |
| **H-R5** (L0 ordering & T4) | Claim (i) Spearman ρ(`r_v`, `M`); Claim (ii) T4 ≠ `VTE-PAYS` in both tasks | ρ: MATH **−1.00**, MMLU-PRO **−0.50**, all **−0.60**; Claim (ii) **met** | **met** |
| **Gate verdict** | `REGIME-SUPPORTED` iff H-R1 ∧ H-R2 | H-R1 met ∧ H-R2 met | **`REGIME-SUPPORTED`** |
| **Secondary: GO / Selection** | `M ≥ 7`, `LB80 ≥ 3`, `S∞ ≥ 30%`, `net2000 ≥ 15%`, logprob ≥ 0.98, trunc ≤ 0.05 | **0 / 6 cells GO** (`selection = []`); no confirmation run | **0 GO** |

### 2.2 Locked Predictions (L0 / L1) vs Observed GATE (All 6 Cells)

| cell | L0 `r_v` | L1 `S∞` [95% PI] | GATE `S∞` | L1 `M` [95% PI] | GATE `M` [80% CI] | L1 → GATE label | binding rival | GO |
|---|---|---|---|---|---|---|---|---|
| `math\|T1` | 0.071 | −2.4% [−17.4, +6.5] | **−20.5%** | −3.2 [−18.9, +4.1] | **−22.0** [−24.6, −4.6] | `NO-SAVING` → `NO-SAVING` | `P4` | no |
| `math\|T2` | 0.196 | −28.1% [−39.0, −14.7] | **−31.8%** | −27.6 [−38.9, −14.6] | **−34.6** [−42.1, −26.9] | `NO-SAVING` → `NO-SAVING` | `P4` | no |
| `math\|T4` | 0.060 | +10.1% [−11.9, +37.2] | **−3.4%** | −5.8 [−28.3, +19.0] | **−19.4** [−23.8, −4.0] | `RIVAL-PAYS` → `NO-SAVING` | `P6` | no |
| `mmlu_pro\|T1` | 0.029 | −10.3% [−20.4, −3.0] | **−11.5%** | −18.9 [−35.1, −1.6] | **−15.6** [−25.0, −11.7] | `NO-SAVING` → `NO-SAVING` | `P9` | no |
| `mmlu_pro\|T2` | 0.237 | −17.9% [−28.5, −9.4] | **−19.8%** | −20.6 [−36.7, −9.3] | **−22.7** [−32.5, −15.4] | `NO-SAVING` → `NO-SAVING` | `P9` | no |
| `mmlu_pro\|T4` | 0.092 | −10.5% [−12.9, −4.3] | **−10.1%** | −10.6 [−15.0, −4.8] | **−10.2** [−11.3, −7.4] | `NO-SAVING` → `NO-SAVING` | `P4` | no |

Projected acceptance rates on GATE (registered SPEC rule, `n_cal = 300`):
- `P2` (VtE): `math|T1` 0.055, `math|T2` 0.005, `math|T4` 0.145, `mmlu_pro|T1` 0.180, `mmlu_pro|T2` 0.170, `mmlu_pro|T4` 0.005.
- `P9` (teacher short-to-long): `math|T1` 0.005, `math|T2` 0.000, `math|T4` 0.015, `mmlu_pro|T1` **0.295**, `mmlu_pro|T2` **0.205**, `mmlu_pro|T4` 0.075.
- `ACC-ALL`: 0.000 in all 6 cells (none near-trivial). `P7`: 0.000 in 5 cells, 0.025 in `math|T2`.

### 2.3 GATE Cohort Table (`results/study4/gate/cohort.csv`)

Computed only after L1 was locked and evaluated (SPEC §7 & A.3 E9). No cell is flagged *near-trivial* (every 95% CP lower bound of `raw P(D = 1)` is ≥ 0.279, far above ε = 0.05).

| cell | small acc | teacher acc | short acc | raw `P(D=1)` [95% CP] | raw `P(D9=1)` | G parsed (trunc) | S parsed (trunc) | `C_G` (USD) | `r_s` | `r_v` | `AUROC(P2)` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `math\|T1` | 0.645 | 0.950 | 0.390 | 0.370 [0.303, 0.441] | 0.625 | 198 (1) | 135 (65) | 4.76e-4 | 0.160 | 0.056 | 0.939 |
| `math\|T2` | 0.645 | 0.940 | 0.025 | 0.345 [0.279, 0.415] | 0.975 | 198 (2) | 8 (191) | 3.96e-4 | 0.192 | 0.128 | 0.820 |
| `math\|T4` | 0.645 | 0.875 | 0.355 | 0.365 [0.298, 0.436] | 0.655 | 186 (14) | 150 (51) | 2.07e-3 | 0.037 | 0.054 | 0.914 |
| `mmlu_pro\|T1` | 0.510 | 0.895 | 0.660 | 0.490 [0.419, 0.561] | 0.330 | 197 (3) | 175 (25) | 6.64e-4 | 0.095 | 0.039 | 0.906 |
| `mmlu_pro\|T2` | 0.510 | 0.840 | 0.555 | 0.505 [0.434, 0.576] | 0.430 | 194 (6) | 176 (17) | 4.50e-4 | 0.140 | 0.110 | 0.880 |
| `mmlu_pro\|T4` | 0.510 | 0.610* | 0.565 | 0.585* [0.513, 0.654] | 0.525* | 141* (10) | 200 (0) | 1.70e-3 | 0.037 | 0.065 | 0.863 |

*\*Affected by frozen MMLU-Pro regex missing markdown bold `**(X)**` in 48/200 GATE answers; see §3.2.*

### 2.4 Descriptive API Latency (`results/study4/gate/api_latency.csv`)

Descriptive only, not a criterion (SPEC A.3 E13; excludes local GPU time and failed retries; sequential API calls on projected GATE accept masks). Median / p90 seconds:
- `math|T1`: P1 `3.66 / 11.20`, P2 `5.39 / 14.72`, P4 `3.36 / 11.20`, P9 `4.82 / 14.09`.
- `math|T2`: P1 `3.44 / 14.02`, P2 `4.49 / 14.90`, P4 `3.17 / 13.47`, P9 `5.09 / 15.92`.
- `math|T4`: P1 `218.8 / 689.9`, P2 `199.1 / 690.8`, P6 `156.8 / 685.0`, P9 `215.9 / 691.1`.
- `mmlu_pro|T1`: P1 `2.28 / 14.24`, P2 `3.08 / 15.00`, P9 `2.97 / 14.54`.
- `mmlu_pro|T2`: P1 `3.42 / 10.63`, P2 `4.15 / 11.60`, P9 `3.87 / 11.42`.
- `mmlu_pro|T4`: P1 `122.0 / 654.4`, P2 `123.1 / 655.9`, P4 `122.0 / 654.4`, P9 `123.6 / 656.8`.

---

## 3. Exploratory & Diagnostic Analyses (Post-Hoc; Do Not Alter Registered Results)

Everything in this section is **exploratory / diagnostic** on the already-saved Study 4, R3, and Study 2 files. It explains why `H-R3` and `H-R4` failed under the registered SPEC rule and reveals the structural economics of thinking teachers.

### 3.1 Conditional (`k / n_acc`) vs Joint LTT (`k / n`) Projection and True Out-of-Sample LTT (`diagnostics_joint_oos.csv`)

The SPEC gate projection (`deployment_feasibility.gate.project_acceptance`) checks `n_cal * (k_acc / n_acc) <= budget` (conditional error rate among accepted questions) rather than the joint rate `n_cal * (k_acc / n) <= budget` that LTT actually bounds. Under the conditional rule, a single early disagreement collapses acceptance: in `math|T1` GATE, rank 12 had `k = 1` (`300 * 1/12 = 25 > 9`), cutting `P2` acceptance from **0.535** (RT) to **0.055** (GATE) despite `AUROC(P2) = 0.939`. Those two collapses (`math|T1` +18.15 pp, `math|T4` +13.51 pp) drove almost the entire registered `H-R4` bias (+6.35 pp; the other 4 cells averaged +1.61 pp).

| cell | SPEC `S∞` (RT → GT) | `joint=True` `S∞` (RT → GT) | `joint` GATE `P2` acc | `joint` GATE `M` (rival) | OOS LTT `RT200→GT200` `P2` (acc / risk / `S∞`) | OOS `M` (rival) |
|---|---|---|---|---|---|---|
| `math\|T1` | −2.4 → −20.5 | +0.4 → **−1.0** | 0.580 | −5.3 (`P9`) | 0.635 / 0.060 / +2.7% | −11.0 (`P9`) |
| `math\|T2` | −28.1 → −31.8 | −17.1 → **−17.0** | 0.250 | −23.6 (`P4`) | 0.150 / 0.020 / −23.4% | −25.5 (`P4`) |
| `math\|T4` | +10.1 → −3.4 | +24.9 → **+16.5** | 0.470 | −5.4 (`P3`) | 0.555 / 0.050 / +23.3% | +4.2 (`P6`)* |
| `mmlu_pro\|T1` | −10.3 → −11.5 | −5.9 → **−6.0** | 0.365 | −22.2 (`P9`) | 0.430 / 0.055 / −3.5% | −11.9 (`P9`) |
| `mmlu_pro\|T2` | −17.9 → −19.8 | −13.5 → **−12.0** | 0.400 | −25.8 (`P9`) | 0.335 / 0.015 / −15.0% | −27.9 (`P9`) |
| `mmlu_pro\|T4` | −10.5 → −10.1 | −4.2 → **−3.4** | 0.230 | −8.1 (`P9`) | 0.230 / 0.030 / −3.4% | −8.0 (`P4`) |

*\*`math|T4` has 7.0% G truncation (> 5% GO ceiling); under `joint=True` at `n_cal=300` it is `RIVAL-PAYS` (`M = -5.4` vs `P3`).*

Summary under `joint=True` (`k / n`): mean signed `S∞` error drops from **+6.35 pp to +1.24 pp**, and MAE over `(S∞, M)` drops from **7.01 pp to 2.20 pp** (below the 3 pp threshold), with 4/6 regime labels matching (both misses cross near `0%` or `−2 pp`). Crucially, **zero cells become `VTE-PAYS`** under `joint=True`.

### 3.2 Thinking-Token Concentration (`κ`) and Local-Cost Sensitivity (`cohort.csv`, `diagnostics_sensitivity_rs.csv`)

Why does VtE still fail to save money even when `P2` accepts **23–58%** of questions under `joint=True`? Because thinking teachers spend vastly more tokens on hard questions (`D = 1`) than on easy questions (`D = 0`):

| cell | `D=0` share of Qs | `D=0` share of `C_G` | `κ(D=0)` | `κ(D=1)` | `κ(P2_joint)` | `r_s + r_v` | `joint` `S∞` (`r_s=0`) | `joint` `M` (`r_s=0`, rival) |
|---|---|---|---|---|---|---|---|---|
| `math\|T1` | 0.630 | 0.271 | 0.429 | 1.971 | **0.356** | 21.6% | +15.1% | −2.0 (`P3`) |
| `math\|T2` | 0.655 | 0.310 | 0.473 | 2.000 | **0.599** | 32.0% | +2.2% | −17.6 (`P3`) |
| `math\|T4` | 0.635 | 0.390 | 0.614 | 1.671 | **0.545** | 9.1% | +20.2% | −5.7 (`P3`) |
| `mmlu_pro\|T1` | 0.510 | 0.204 | 0.401 | 1.624 | **0.204** | 13.4% | +3.5% | −12.9 (`P7`) |
| `mmlu_pro\|T2` | 0.495 | 0.166 | 0.336 | 1.651 | **0.325** | 25.0% | +2.0% | −11.8 (`P9`) |
| `mmlu_pro\|T4` | 0.415 | 0.173 | 0.416 | 1.414 | **0.297** | 10.2% | +0.3% | −5.7 (`P3`) |

Even if local GPU drafting were **completely free (`r_s = 0`)** under `joint=True`, **every single cell remains `RIVAL-PAYS` (`M` between −2.0 and −17.6 pp)** because `κ = 0.20–0.60` shrinks the teacher cost saved on accepted questions while `r_v` is paid on every question. Meanwhile, `P9` (on MMLU-PRO) and `P4` avoid paying local draft cost on rejected queries, and `P3`/`P6` pay zero API verification cost.

### 3.3 MMLU-Pro Regex Artifact on `T4` (`diagnostics_regex_t4.csv`)

The frozen regex `answer is:?\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])` does not allow markdown bold `**`. `qwen/qwen3-32b` (`T4`) frequently wrote `The answer is **(H)**.` (and occasionally `\boxed{C}`), causing **51/200** non-truncated RT answers and **48/200** non-truncated GATE answers to parse as missing (`D = 1`). `T1`, `T2`, and the small draft had 0 missed parses on GATE (1 missed on `T1` RT). Allowing markdown bold/boxed raises `mmlu_pro|T4` GATE teacher accuracy from **0.610 to 0.825** and lowers `raw D` from **0.585 to 0.485**, without changing the verdict against VtE: `S∞ = −5.35%, M = −5.49` (`NO-SAVING`) under SPEC conditional projection, and `S∞ = +1.92%, M = −5.99` vs `P9` (`RIVAL-PAYS`) under `joint=True`.

### 3.4 Short-Answer (`S`) Truncation on MATH (`diagnostics_s_truncation.csv`)

With `S_MAX_TOKENS = 32` (inherited from Study 2), `qwen/qwen4-35b-a3b` (`T2`) ignored "with no explanation" on MATH and wrote step-by-step prose, truncating **193/200** RT and **191/200** GATE calls (`s_parsed = 8/200`, `short_acc = 0.025`). `T1` truncated 65/200 and `T4` truncated 51/200 on MATH GATE. `probe_check` did not catch this because it verified `S` logprob presence rather than `S` parseability. On MMLU-PRO, `S` parsed cleanly (`175–200/200`), and `P9` became the single cheapest method on `mmlu_pro|T1` (joint cost ratio **0.837**) and `mmlu_pro|T2` (**0.862**). MATH `P7`/`P9` results on `T2` must therefore be reported as truncation-limited, not an intrinsic failure of `P9`.

### 3.5 Analytical Traffic Horizons (`traffic_horizons.csv`)

Alongside `N = 2,000` (`net2000`), per advisor guidance: `N_BE` = break-even query volume (`net(N) = 0`), `N_15%` = volume to reach 15% net saving (`∞` when `S∞ ≤ 15%`), using setup cost `n_cal * (C_G + C_V + C_s)`.

| study | setting | `n_cal` | `S∞` | `net(2000)` | `N_BE` | `N_15%` |
|---|---|---|---|---|---|---|
| Study 4 gate (SPEC registered) | all 6 cells | 300 | −31.8% to −3.4% | −51.6% to −19.8% | ∞ | ∞ |
| Study 4 gate (`joint` exploratory) | `math\|T4` (only positive) | 300 | +16.5% | +0.2% | 1,982 | 21,640 |
| Study 4 gate (`joint` exploratory) | other 5 cells | 300 | −17.0% to −1.0% | −36.8% to −19.2% | ∞ | ∞ |
| R3 (GSM8K prospective) | `L1\|gsm8k` | 200 | +62.0% | +49.0% | 421 | 555 |
| R3 (GSM8K prospective) | `L2\|gsm8k` | 200 | +17.1% | −0.2% | 2,018 | 16,508 |
| R3 (GSM8K prospective) | `L3\|gsm8k` | 200 | +35.4% | +19.8% | 881 | 1,528 |
| R3 (GSM8K prospective) | `L4\|gsm8k` | 200 | +18.1% | +1.4% | 1,844 | 10,907 |
| R3 (GSM8K prospective) | `L5\|gsm8k` | 200 | +75.2% | +63.4% | 314 | 392 |

### 3.6 GSM8K Official Test (1,319) vs R3 Prospective Train Pool (2,000) (`gsm8k_contamination_check.csv`)

Per advisor guidance to address potential train-split contamination in R3:

| split | `n` | small acc | mean teacher acc (L1–L5) | mean raw `P(D=1)` (L1–L5) |
|---|---|---|---|---|
| Study 2 GSM8K official test (retrospective) | 1,319 | 0.920 | 0.954 (range 0.944–0.965) | 0.082 (range 0.071–0.092) |
| R3 GSM8K train pool (prospective) | 2,000 | 0.955 | 0.972 (range 0.964–0.983) | 0.046 (range 0.039–0.052) |

The GSM8K train pool is measurably easier for the small model (+3.5 pp) and teachers (+1.7 pp), halving raw disagreement (0.082 → 0.046). This directly matches both the R3 near-trivial regime (`docs/study4/R3_WEAK_SPOTS.md` §2) and the Study 2 train→test shift break (§4) and must be reported transparently in the paper.

---

## 4. Paper Reporting Notes (Advisor Directives Preserved)

- **Single-token / short-output regimes (ARC, non-CoT MMLU):** Label as `Analytically Predicted; Unmeasured in R3` in the regime table (`L_out → 1 ⇒ r_v → 1 ⇒ S∞ < 0`) and list live validation under Limitations.
- **R2 API latency:** Label as **Component-Based Latency Model** (per-call live timings combined analytically, not end-to-end chained serving latency).
- **Optional step B-R3 (P3/P6 on R3 drafts):** Not run (0.5 h RTX 3090, USD 0 API). If left unrun, state explicitly in abstract/introduction that the 3-way comparison including small-answer rivals was run in Studies 2, 3, and 4, whereas R3 compared VtE against P1, P4, and ACC-ALL.
- **Full companion artifacts:** `docs/study4/RIVAL_MATRIX.md` (31 settings), `docs/study4/REGIME_MAP.md` (+ `results/study4/gate/regime_map_all.{png,pdf,csv}`), `results/study4/gate/GOZARESH_FA.md`.
