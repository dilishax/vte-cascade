# Rival matrix (SPEC §9 A3, advisor D3 and D4)

**Status: complete (Phase A retrospective + Phase B9 Study 4 gate prospective, 2026-12-16).** Earlier
studies (25 settings) come from saved Phase A data; the six Study 4 gate rows come from the single
registered GATE evaluation after lock L1 (`results/study4/gate/evaluation.json`).

Code: `src/vte_cascade/study4/phase_a_matrix.py` (Phase A) and `src/vte_cascade/study4/closeout.py`
(Study 4 gate append). Full 31-setting CSV: `results/study4/gate/rival_matrix_full.csv` (the frozen
Phase A snapshot remains intact at `results/study4/phaseA/rival_matrix.csv`).

**Sources and checks.**
* Study 2 (15 settings): recomputed from `runs/study2` with the **registered** CAL thresholds
  (`predictions_C*.json`, ε = 0.05). All 105 recomputed cost ratios (P2–P8) equal
  `results/study2/tables/cost.csv` (0 mismatches, tolerance 1e-9).
* Study 3 (code, 3 teachers): cost ratios from `results/study3/tables/cost.csv`; TEST risk and accept
  from the ε = 0.05 rows of `results/study3/results_code.md`. The Study 3 run folders are not in this repository.
* Study 1 (local latency, GSM8K, 2 rounds): latency ratios on TIME and the VtE TEST risk from
  `results/study1/round*/results*.md`. **Cost here is latency, not USD.**
* R3 (5 teachers): `runs/advisor-revision/r3_20261127` (P2 and P4 from the locked report; ACC-ALL computed now).

**Cell format:** `cost ratio vs P1 / TEST risk`, with the D4 status: **I** = infeasible (TEST risk > 0.05),
**CI** = clearly infeasible (95% Clopper–Pearson lower bound of TEST risk > 0.05). n.m. = not measured,
n.a. = not applicable. Each method uses only its own CAL threshold.

**Method names.** P1 always large; P2 VtE; P3 small-feature router; P4 question router; P5 SC-5; P6 small
self-verify; P7 teacher short-answer agreement; P8 VtE + SC; P9 teacher short-to-long self-cascade
(Study 4); ACC-ALL accept-all with LTT on a constant score; SD speculative decoding (Study 1 only).
Study 3 used the labels P9–P11 for **other** methods (visible-example check, AutoMix, VtE + visible
examples). Those are not the Study 4 P9 and are listed only in the CSV notes. In Study 1, P2 is the local
VtE-R variant M6, SD is M3, and ACC-ALL corresponds to M2 (accept-all small) under LTT.

| study | setting | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | ACC-ALL | SD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Study 2 | L1 gsm8k | 1.000 / 0.000 | 0.347 / 0.060 **I** | 0.102 / 0.083 **CI** | 0.072 / 0.092 **CI** | 0.430 / 0.071 **CI** | 0.121 / 0.076 **CI** | 0.723 / 0.010 | 0.667 / 0.056 **I** | n.m. | 1.063 / 0.000 | n.a. |
| Study 2 | L1 math | 1.000 / 0.000 | 0.804 / 0.038 | 0.863 / 0.026 | 0.865 / 0.030 | 1.072 / 0.044 | 0.744 / 0.056 **I** | 0.826 / 0.048 | 1.135 / 0.042 | n.m. | 1.091 / 0.000 | n.a. |
| Study 2 | L1 triviaqa | 1.000 / 0.000 | 1.658 / 0.043 | 0.871 / 0.034 | 0.935 / 0.035 | 1.309 / 0.000 | 0.820 / 0.052 **I** | 1.587 / 0.007 | 1.919 / 0.039 | n.m. | 1.059 / 0.000 | n.a. |
| Study 2 | L2 gsm8k | 1.000 / 0.000 | 0.678 / 0.070 **CI** | 0.144 / 0.078 **CI** | 0.125 / 0.079 **CI** | 0.712 / 0.080 **CI** | 0.142 / 0.075 **CI** | 0.283 / 0.080 **CI** | 1.264 / 0.074 **CI** | n.m. | 0.118 / 0.080 **CI** | n.a. |
| Study 2 | L2 math | 1.000 / 0.000 | 1.299 / 0.054 **I** | 0.979 / 0.046 | 0.862 / 0.036 | 2.064 / 0.034 | 0.881 / 0.062 **I** | 1.200 / 0.012 | 2.424 / 0.048 | n.m. | 1.288 / 0.000 | n.a. |
| Study 2 | L2 triviaqa | 1.000 / 0.000 | 1.905 / 0.040 | 0.827 / 0.039 | 0.923 / 0.035 | 1.214 / 0.000 | 0.874 / 0.039 | 1.594 / 0.004 | 2.091 / 0.033 | n.m. | 1.041 / 0.000 | n.a. |
| Study 2 | L3 gsm8k | 1.000 / 0.000 | 0.529 / 0.069 **CI** | 0.080 / 0.067 **CI** | 0.112 / 0.066 **CI** | 0.377 / 0.071 **CI** | 0.077 / 0.066 **CI** | 0.235 / 0.071 **CI** | 0.858 / 0.058 **I** | n.m. | 0.062 / 0.071 **CI** | n.a. |
| Study 2 | L3 math | 1.000 / 0.000 | 0.993 / 0.032 | 0.814 / 0.024 | 0.784 / 0.038 | 1.232 / 0.040 | 0.647 / 0.058 **I** | 1.124 / 0.008 | 1.532 / 0.042 | n.m. | 1.149 / 0.000 | n.a. |
| Study 2 | L3 triviaqa | 1.000 / 0.000 | 1.975 / 0.033 | 0.862 / 0.019 | 0.904 / 0.041 | 1.162 / 0.000 | 0.873 / 0.036 | 1.580 / 0.001 | 2.099 / 0.027 | n.m. | 1.031 / 0.000 | n.a. |
| Study 2 | L4 gsm8k | 1.000 / 0.000 | 0.611 / 0.077 **CI** | 0.173 / 0.079 **CI** | 0.331 / 0.058 **I** | 0.863 / 0.083 **CI** | 0.172 / 0.079 **CI** | 0.270 / 0.083 **CI** | 1.340 / 0.070 **CI** | n.m. | 0.143 / 0.083 **CI** | n.a. |
| Study 2 | L4 math | 1.000 / 0.000 | 1.223 / 0.032 | 1.054 / 0.026 | 0.914 / 0.032 | 2.101 / 0.038 | 0.899 / 0.060 **I** | 1.176 / 0.032 | 2.390 / 0.050 | n.m. | 1.304 / 0.000 | n.a. |
| Study 2 | L4 triviaqa | 1.000 / 0.000 | 1.970 / 0.042 | 0.853 / 0.039 | 0.948 / 0.028 | 1.385 / 0.000 | 0.932 / 0.034 | 1.601 / 0.000 | 2.241 / 0.052 **I** | n.m. | 1.074 / 0.000 | n.a. |
| Study 2 | L5 gsm8k | 1.000 / 0.000 | 0.165 / 0.080 **CI** | 0.069 / 0.079 **CI** | 0.052 / 0.082 **CI** | 0.287 / 0.082 **CI** | 0.064 / 0.077 **CI** | 0.095 / 0.082 **CI** | 0.415 / 0.073 **CI** | n.m. | 0.048 / 0.082 **CI** | n.a. |
| Study 2 | L5 math | 1.000 / 0.000 | 0.684 / 0.042 | 0.819 / 0.024 | 0.858 / 0.028 | 0.957 / 0.038 | 0.673 / 0.056 **I** | 1.006 / 0.010 | 0.942 / 0.040 | n.m. | 1.073 / 0.000 | n.a. |
| Study 2 | L5 triviaqa | 1.000 / 0.000 | 1.405 / 0.033 | 0.868 / 0.028 | 0.943 / 0.031 | 1.293 / 0.000 | 0.812 / 0.047 | 1.579 / 0.006 | 1.609 / 0.039 | n.m. | 1.056 / 0.000 | n.a. |
| Study 3 | L1 code | 1.000 / 0.000 | 0.895 / 0.054 **I** | 0.884 / 0.037 | 0.819 / 0.050 | 1.392 / 0.000 | 0.807 / 0.037 | n.m. | 1.197 / 0.050 | n.m. | acc. none / 0.000 | n.a. |
| Study 3 | L2 code | 1.000 / 0.000 | 1.370 / 0.008 | 0.887 / 0.037 | 0.875 / 0.025 | 1.706 / 0.000 | 0.847 / 0.029 | n.m. | 1.949 / 0.008 | n.m. | acc. none / 0.000 | n.a. |
| Study 3 | L5 code | 1.000 / 0.000 | 0.961 / 0.021 | 0.890 / 0.033 | 0.905 / 0.033 | 1.292 / 0.000 | 0.856 / 0.046 | n.m. | 1.157 / 0.025 | n.m. | acc. none / 0.000 | n.a. |
| Study 1 | round 1 (Qwen2.5 0.5B->7B) gsm8k | 1.000 / 0.000 | 0.446 / 0.040 | n.m. | n.m. | n.m. | n.m. | n.m. | n.m. | n.m. | acc. none / 0.000 | 0.396 / 0.000 |
| Study 1 | round 2 (Llama 1B->8B) gsm8k | 1.000 / 0.000 | 0.561 / 0.034 | n.m. | n.m. | n.m. | n.m. | n.m. | n.m. | n.m. | acc. none / 0.000 | 0.475 / 0.000 |
| R3 | L1 gsm8k | 1.000 / 0.000 | 0.380 / 0.035 | n.m. | 0.284 / 0.040 | n.m. | n.m. | n.m. | n.m. | n.m. | 1.092 / 0.000 | n.a. |
| R3 | L2 gsm8k | 1.000 / 0.000 | 0.829 / 0.017 | n.m. | 0.478 / 0.024 | n.m. | n.m. | n.m. | n.m. | n.m. | 1.167 / 0.000 | n.a. |
| R3 | L3 gsm8k | 1.000 / 0.000 | 0.646 / 0.019 | n.m. | 0.557 / 0.020 | n.m. | n.m. | n.m. | n.m. | n.m. | 1.088 / 0.000 | n.a. |
| R3 | L4 gsm8k | 1.000 / 0.000 | 0.819 / 0.017 | n.m. | 0.684 / 0.015 | n.m. | n.m. | n.m. | n.m. | n.m. | 1.200 / 0.000 | n.a. |
| R3 | L5 gsm8k | 1.000 / 0.000 | 0.248 / 0.033 | n.m. | 0.343 / 0.032 | n.m. | n.m. | n.m. | n.m. | n.m. | 1.068 / 0.000 | n.a. |
| Study 4 gate | MATH-H T1 | 1.000 / 0.000 | 1.205 / proj | 1.154 / proj | 0.985 / proj | n.m. | 1.098 / proj | 1.186 / proj | n.m. | 1.025 / proj | 1.160 / proj | n.a. |
| Study 4 gate | MATH-H T2 | 1.000 / 0.000 | 1.318 / proj | 1.070 / proj | 0.973 / proj | n.m. | 1.114 / proj | 1.234 / proj* | n.m. | 1.048 / proj* | 1.192 / proj | n.a. |
| Study 4 gate | MATH-H T4 | 1.000 / 0.000 | 1.034 / proj | 0.952 / proj | 0.922 / proj | n.m. | 0.840 / proj | 1.048 / proj | n.m. | 0.995 / proj | 1.037 / proj | n.a. |
| Study 4 gate | MMLU-PRO T1 | 1.000 / 0.000 | 1.115 / proj | 1.102 / proj | 1.006 / proj | n.m. | 1.103 / proj | 1.114 / proj | n.m. | 0.959 / proj | 1.095 / proj | n.a. |
| Study 4 gate | MMLU-PRO T2 | 1.000 / 0.000 | 1.198 / proj | 1.147 / proj | 0.998 / proj | n.m. | 1.151 / proj | 1.180 / proj | n.m. | 0.971 / proj | 1.140 / proj | n.a. |
| Study 4 gate | MMLU-PRO T4 | 1.000 / 0.000 | 1.101 / proj | 1.040 / proj | 0.999 / proj | n.m. | 1.036 / proj | 1.058 / proj | n.m. | 1.006 / proj | 1.037 / proj | n.a. |

*Note on Study 4 gate (`proj`):* the gate uses `project_acceptance(n_cal = 300, ε = 0.05)` on the 200-question GATE block (no separate CAL/TEST split; confirmation `B1/B2` was not run because 0/6 cells passed GO). `*` On `MATH-H T2`, 191/200 `S` calls truncated at `S_MAX_TOKENS = 32` (`s_parsed = 8/200`), limiting `P7`/`P9` on that cell (`results/study4/gate/REPORT.md` §3.4). Exploratory out-of-sample LTT (`RT200 -> GATE200`) and joint-rate (`k/n`) projections are in `results/study4/gate/diagnostics_joint_oos.csv`.

Reasons for "not measured" (from the CSV):
* **P9, all earlier settings:** Study 2 asked for the short answers **without** logprobs (26,095 saved S
  calls, 0 with logprobs; checked). R3 and Study 1 made no teacher short-answer call. Study 3's "P9" is a
  different method. P9 is therefore measured for the first time in the Study 4 gate.
* **P7:** not run in Study 3, Study 1 or R3 (no S call).
* **P3, P6 on R3:** need a small-model forward pass on the saved drafts. This is the optional GPU step
  B-R3 (`R3_WEAK_SPOTS.md` §3).
* **Study 1 P3/P5/P6:** their scores and acceptance were reported, but their latency was not timed.
* **ACC-ALL "acc. none":** LTT on CAL did not certify accept-all, so the method accepts nothing and costs
  P1 plus the draft (ratio shown where the draft cost is known).

## D4 rule applied (best valid rival = cheapest rival that is not *clearly* infeasible)

Rival set {P3, P4, P6, P7, P9, ACC-ALL} (SD in Study 1; P9 not measured anywhere yet). M = margin of P2 in
pp of P1 cost; positive favors VtE. The comparison against all rivals is always shown too (advisor D4).

| study | setting | P2 status | best valid rival | M vs best valid | M vs all rivals |
|---|---|---|---|---|---|
| Study 2 | L1 gsm8k | infeasible | P7 | +37.6 | -27.5 |
| Study 2 | L1 math | measured | P6 | -6.0 | -6.0 |
| Study 2 | L1 triviaqa | measured | P6 | -83.8 | -83.8 |
| Study 2 | L2 gsm8k | clearly infeasible | — | not comparable (every rival clearly infeasible) | -56.0 |
| Study 2 | L2 math | infeasible | P4 | -43.7 | -43.7 |
| Study 2 | L2 triviaqa | measured | P3 | -107.8 | -107.8 |
| Study 2 | L3 gsm8k | clearly infeasible | — | not comparable (every rival clearly infeasible) | -46.7 |
| Study 2 | L3 math | measured | P6 | -34.5 | -34.5 |
| Study 2 | L3 triviaqa | measured | P3 | -111.3 | -111.3 |
| Study 2 | L4 gsm8k | clearly infeasible | P4 | -27.9 | -46.8 |
| Study 2 | L4 math | measured | P6 | -32.4 | -32.4 |
| Study 2 | L4 triviaqa | measured | P3 | -111.7 | -111.7 |
| Study 2 | L5 gsm8k | clearly infeasible | — | not comparable (every rival clearly infeasible) | -11.7 |
| Study 2 | L5 math | measured | P6 | -1.1 | -1.1 |
| Study 2 | L5 triviaqa | measured | P6 | -59.3 | -59.3 |
| Study 3 | L1 code | infeasible | P6 | -8.7 | -8.7 |
| Study 3 | L2 code | measured | P6 | -52.4 | -52.4 |
| Study 3 | L5 code | measured | P6 | -10.5 | -10.5 |
| Study 1 | round 1 (Qwen2.5 0.5B->7B) gsm8k | measured | SD | -5.0 | -5.0 |
| Study 1 | round 2 (Llama 1B->8B) gsm8k | measured | SD | -8.6 | -8.6 |
| R3 | L1 gsm8k | measured | P4 | -9.6 | -9.6 |
| R3 | L2 gsm8k | measured | P4 | -35.1 | -35.1 |
| R3 | L3 gsm8k | measured | P4 | -8.9 | -8.9 |
| R3 | L4 gsm8k | measured | P4 | -13.5 | -13.5 |
| R3 | L5 gsm8k | measured | P4 | +9.5 | +9.5 |
| Study 4 gate | MATH-H T1 | projected | P4 | -22.0 | -22.0 |
| Study 4 gate | MATH-H T2 | projected | P4 | -34.6 | -34.6 |
| Study 4 gate | MATH-H T4 | projected | P6 | -19.4 | -19.4 |
| Study 4 gate | MMLU-PRO T1 | projected | P9 | -15.6 | -15.6 |
| Study 4 gate | MMLU-PRO T2 | projected | P9 | -22.7 | -22.7 |
| Study 4 gate | MMLU-PRO T4 | projected | P4 | -10.2 | -10.2 |

Findings (retrospective):
* With the D4 rule, the best valid rival **changes** only where the cheapest rival is clearly infeasible.
  This happens in Study 2 GSM8K, where CAL comes from the GSM8K train split and TEST is the official test
  split: P3 and P6 are clearly infeasible in 5 of 5 settings, P4 in 4 of 5, and ACC-ALL in the 4 settings
  where it was certified (TEST risk 0.066–0.092). In 3 of these 5 settings
  **every** rival, and VtE itself, is clearly infeasible, so the comparison is "not comparable".
* Study 2 L5 MATH: P6 has TEST risk 0.056. That is "infeasible" but not "clearly infeasible"
  (CP lower 0.038), so P6 stays in the valid set (D4). VtE then **loses by 1.1 pp**, which is the TIE zone,
  not a win. (Under the earlier rule, which excluded every infeasible rival, this would have been a
  +13.5 pp "win"; see `results/study4/stage0/REPORT.md` §0a.)
* R3 L5 is the only setting where VtE beats every measured rival by more than 2 pp (+9.5 pp vs P4). But
  P3 and P6 are not measured there (B-R3), and P7/P9 cannot be measured without new API calls.
* ACC-ALL is certified on CAL in Study 2 GSM8K for 4 of 5 teachers (raw D on CAL 0.032–0.036) and is
  clearly infeasible on TEST (0.071–0.083). Everywhere else it is not certified and accepts nothing.
* **Study 4 gate (prospective, P9 measured for the first time):** VtE loses to the best rival in 6 of 6
  thinking-teacher cells (`M` = −10.2 to −34.6 pp, all `NO-SAVING`). On MMLU-PRO, the advisor's new rival
  **P9** (teacher short-to-long self-cascade) is the cheapest method for both T1 (ratio 0.959 registered,
  0.837 exploratory joint) and T2 (0.971 registered, 0.862 exploratory joint).
