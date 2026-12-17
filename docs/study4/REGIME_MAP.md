# Retrospective regime map (SPEC §9 A4, advisor D1)

**Status: retrospective (Phase A, 2026-12-14).** Every outcome here was seen before the regime framing was
adopted (2026-12-14). This map shows how the earlier settings fall into the four regimes of SPEC §2. It is
**not** evidence for the Study 4 claim C-REG, which is tested only on the GATE block after lock L1.

Code `src/vte_cascade/study4/phase_a_matrix.py` (`regime_map`, `figure`). Data `results/study4/phaseA/regime_map.csv`,
`a3_a4.json`. Figure `results/study4/phaseA/regime_map.png` (+ `.pdf`).

![regime map](../../results/study4/phaseA/regime_map.png)

**Definitions** (SPEC §2): S∞ = 100 (1 − c_P2); M = margin of VtE against the best valid rival (D4 rule,
`RIVAL_MATRIX.md`); label VTE-PAYS (S∞ > 0, M ≥ +2), TIE (|M| < 2), RIVAL-PAYS (M ≤ −2),
NO-SAVING (S∞ ≤ 0). r_v = mean C_V / mean C_G on TEST. Raw D = P(D = 1) on TEST. Study 1 uses latency
instead of USD and has no r_v (a local verifier).

**Two kinds of prediction, kept apart:**
* **registered**: the predicted cost ratios were written and hashed **before** TEST was seen: the Study 2
  CAL predictions (`runs/study2/predictions_C*.json`), the Study 3 CAL predictions (results_code.md
  "pred ratio"), and the Study 1 round 2 GPU regime prediction (DEV[0:50]). The **label rule is new**
  (2026-12-14) and is applied now to these registered numbers. The registered rival set lacked ACC-ALL, so the
  predicted M uses the registered rivals only.
* **post-hoc**: computed now from CAL data that was available before TEST, but never registered. R3
  registered only the saving S∞ (its sign is registered). The margin against P4 is computed now from the
  locked CAL P4 thresholds.

| study | setting | r_v | raw D | S∞ | best valid rival | M (valid) | M (all rivals) | observed label | predicted S∞ / M | predicted label | prediction basis | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Study 2 | L1 gsm8k | 0.203 | 0.092 | +65.3 | P7 | +37.6 | -27.5 | VTE-PAYS | +70.1 / +19.4 | VTE-PAYS | registered | yes |
| Study 2 | L1 math | 0.094 | 0.270 | +19.6 | P6 | -6.0 | -6.0 | RIVAL-PAYS | +18.8 / -5.6 | RIVAL-PAYS | registered | yes |
| Study 2 | L1 triviaqa | 0.948 | 0.519 | -65.8 | P6 | -83.8 | -83.8 | NO-SAVING | -61.9 / -78.3 | NO-SAVING | registered | yes |
| Study 2 | L2 gsm8k | 0.545 | 0.080 | +32.2 | — | — | -56.0 | not comparable (no rival passes D4) (all rivals: RIVAL-PAYS) | +33.5 / -54.8 | RIVAL-PAYS | registered | yes |
| Study 2 | L2 math | 0.423 | 0.282 | -29.9 | P4 | -43.7 | -43.7 | NO-SAVING | -36.9 / -51.2 | NO-SAVING | registered | yes |
| Study 2 | L2 triviaqa | 1.180 | 0.549 | -90.5 | P3 | -107.8 | -107.8 | NO-SAVING | -91.5 / -109.3 | NO-SAVING | registered | yes |
| Study 2 | L3 gsm8k | 0.465 | 0.071 | +47.1 | — | — | -46.7 | not comparable (no rival passes D4) (all rivals: RIVAL-PAYS) | +46.4 / -47.4 | RIVAL-PAYS | registered | yes |
| Study 2 | L3 math | 0.350 | 0.248 | +0.7 | P6 | -34.5 | -34.5 | RIVAL-PAYS | -0.7 / -34.9 | NO-SAVING | registered | **no** |
| Study 2 | L3 triviaqa | 1.212 | 0.536 | -97.5 | P3 | -111.3 | -111.3 | NO-SAVING | -95.3 / -109.2 | NO-SAVING | registered | yes |
| Study 2 | L4 gsm8k | 0.459 | 0.083 | +38.9 | P4 | -27.9 | -46.8 | RIVAL-PAYS | +40.8 / -45.3 | RIVAL-PAYS | registered | yes |
| Study 2 | L4 math | 0.314 | 0.262 | -22.3 | P6 | -32.4 | -32.4 | NO-SAVING | -21.8 / -33.0 | NO-SAVING | registered | yes |
| Study 2 | L4 triviaqa | 1.196 | 0.514 | -97.0 | P3 | -111.7 | -111.7 | NO-SAVING | -94.2 / -110.2 | NO-SAVING | registered | yes |
| Study 2 | L5 gsm8k | 0.110 | 0.082 | +83.5 | — | — | -11.7 | not comparable (no rival passes D4) (all rivals: RIVAL-PAYS) | +83.1 / -11.8 | RIVAL-PAYS | registered | yes |
| Study 2 | L5 math | 0.054 | 0.252 | +31.6 | P6 | -1.1 | -1.1 | TIE | +31.7 / -0.2 | TIE | registered | yes |
| Study 2 | L5 triviaqa | 0.679 | 0.517 | -40.5 | P6 | -59.3 | -59.3 | NO-SAVING | -39.4 / -56.6 | NO-SAVING | registered | yes |
| Study 3 | L1 code | 0.178 | 0.275 | +10.5 | P6 | -8.7 | -8.7 | RIVAL-PAYS | +14.9 / -5.1 | RIVAL-PAYS | registered | yes |
| Study 3 | L2 code | 0.483 | 0.296 | -37.0 | P6 | -52.4 | -52.4 | NO-SAVING | -31.0 / -46.3 | NO-SAVING | registered | yes |
| Study 3 | L5 code | 0.096 | 0.287 | +3.9 | P6 | -10.5 | -10.5 | RIVAL-PAYS | +16.7 / -2.3 | RIVAL-PAYS | registered | yes |
| Study 1 | round 1 (Qwen2.5 0.5B->7B) gsm8k | — | 0.436 | +55.4 | SD | -5.0 | -5.0 | RIVAL-PAYS | — | — | none | — |
| Study 1 | round 2 (Llama 1B->8B) gsm8k | — | 0.424 | +43.9 | SD | -8.6 | -8.6 | RIVAL-PAYS | +47.1 / -5.8 | RIVAL-PAYS | registered | yes |
| R3 | L1 gsm8k | 0.213 | 0.052 | +62.0 | P4 | -9.6 | -9.6 | RIVAL-PAYS | +65.2 / -5.0 | RIVAL-PAYS | S∞ sign registered, M post-hoc | yes |
| R3 | L2 gsm8k | 0.557 | 0.044 | +17.1 | P4 | -35.1 | -35.1 | RIVAL-PAYS | +18.1 / -40.2 | RIVAL-PAYS | S∞ sign registered, M post-hoc | yes |
| R3 | L3 gsm8k | 0.472 | 0.045 | +35.4 | P4 | -8.9 | -8.9 | RIVAL-PAYS | +39.6 / -9.2 | RIVAL-PAYS | S∞ sign registered, M post-hoc | yes |
| R3 | L4 gsm8k | 0.464 | 0.038 | +18.1 | P4 | -13.5 | -13.5 | RIVAL-PAYS | +22.5 / -9.6 | RIVAL-PAYS | S∞ sign registered, M post-hoc | yes |
| R3 | L5 gsm8k | 0.114 | 0.048 | +75.2 | P4 | +9.5 | +9.5 | VTE-PAYS | +78.0 / +10.1 | VTE-PAYS | S∞ sign registered, M post-hoc | yes |

## Counts

| group | settings | with a label prediction | label correct | S∞ sign correct |
|---|---|---|---|---|
| registered numbers (Study 2 ×15, Study 3 ×3, Study 1 round 2) | 19 | 19 | **18 / 19** | 18 / 19 |
| post-hoc (R3 ×5: S∞ sign registered, M vs P4 from CAL now) | 5 | 5 | 5 / 5 | 5 / 5 (registered) |
| no prediction (Study 1 round 1) | 1 | 0 | — | — |

The one miss is Study 2 L3 MATH. Predicted S∞ = −0.7% (NO-SAVING), observed +0.7% (RIVAL-PAYS). It is a
boundary case: |S∞| < 1 pp and M ≈ −35 pp in both cases. For the three Study 2 GSM8K settings that are "not
comparable" (every rival clearly infeasible on the official test split), the prediction was checked against the
all-rivals label. Observed labels over the 25 settings: RIVAL-PAYS 11, NO-SAVING 8, not comparable 3,
VTE-PAYS 2 (Study 2 L1 GSM8K against P7 only, with VtE itself infeasible; R3 L5), TIE 1 (Study 2 L5 MATH).

## What the map shows (retrospective reading)

* **Panel (a): `r_v` against the acceptance gap.** VtE pays only where the gap to the best rival exceeds
  r_v (above the dashed κ = 1 line). This happens in 2 settings: Study 2 L1 GSM8K against P7, and R3 L5
  against P4. Every point with r_v > 0.6 (TriviaQA, and Study 2 L2–L4 on GSM8K) is NO-SAVING or a large
  rival win. This is the structure the cost model of §2 predicts: the boundary is set mainly by r_v against
  the acceptance gap (sub-claim b).
* **Panel (b): raw D against M.** Two clusters. (1) Raw D ≈ 0.25–0.55 (MATH, TriviaQA, code, Study 1).
  Here the verifier has room to select, and VtE still loses because the small-model rivals reach similar
  acceptance with almost no scoring cost. (2) Raw D ≈ 0.04–0.09 (GSM8K: R3 and Study 2). This is the
  near-trivial regime of `R3_WEAK_SPOTS.md` §2. The margins there are set by verify cost and by shift,
  not by verification quality.
* The registered numbers would have labeled 18 of 19 earlier settings correctly. **This is weak evidence.**
  Most of these settings are far from the boundaries (|M| ≥ 5 pp in 18 of 19), so the labels are easy. Only two
  are near a boundary: Study 2 L5 MATH (M −1.1) and L3 MATH (S∞ +0.7). Study 4 is designed to test the claim on cells chosen to
  span the boundary (T1 high r, T4 low r).

---

## Prospective Study 4 Gate Update (Phase B9, 2026-12-16)

Combined 31-setting figure (25 retrospective + 6 prospective Study 4 gate ★):
`results/study4/gate/regime_map_all.png` (+ `.pdf`, `.csv`, generated by `src/vte_cascade/study4/closeout.py`).

![combined regime map](../../results/study4/gate/regime_map_all.png)

| study | setting | `r_v` | raw D | `S∞` | best rival | `M` | observed label | L1 predicted `S∞` / `M` | L1 predicted label | basis | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Study 4 (gate) | `math\|T1` | 0.056 | 0.370 | −20.5 | P4 | −22.0 | `NO-SAVING` | −2.4 / −3.2 | `NO-SAVING` | prospective (L1 locked) | yes |
| Study 4 (gate) | `math\|T2` | 0.128 | 0.345 | −31.8 | P4 | −34.6 | `NO-SAVING` | −28.1 / −27.6 | `NO-SAVING` | prospective (L1 locked) | yes |
| Study 4 (gate) | `math\|T4` | 0.054 | 0.365 | −3.4 | P6 | −19.4 | `NO-SAVING` | +10.1 / −5.8 | `RIVAL-PAYS` | prospective (L1 locked) | **no** |
| Study 4 (gate) | `mmlu_pro\|T1` | 0.039 | 0.490 | −11.5 | P9 | −15.6 | `NO-SAVING` | −10.3 / −18.9 | `NO-SAVING` | prospective (L1 locked) | yes |
| Study 4 (gate) | `mmlu_pro\|T2` | 0.110 | 0.505 | −19.8 | P9 | −22.7 | `NO-SAVING` | −17.9 / −20.6 | `NO-SAVING` | prospective (L1 locked) | yes |
| Study 4 (gate) | `mmlu_pro\|T4` | 0.065 | 0.585 | −10.1 | P4 | −10.2 | `NO-SAVING` | −10.5 / −10.6 | `NO-SAVING` | prospective (L1 locked) | yes |

* **Prospective count:** **5 / 6** labels correct (verdict **`REGIME-SUPPORTED`**, H-R1 38/42 = 90.5% met, H-R2 5/6 met).
* **Combined count across all 30 predicted settings** (19 earlier registered + 5 R3 post-hoc M + 6 Study 4 prospective): **28 / 30** labels match (23 / 25 strictly registered/prospective before outcomes were seen).
* **Structural lesson from Study 4 thinking teachers:** even with low `r_v` (0.039–0.056 on T1/T4), thinking tokens concentrate heavily on hard questions (`κ = 0.20–0.61` on accepted questions) while local drafting adds `r_s = 3.7–19.2%`. All 6 cells therefore land in `NO-SAVING` under the registered rule (and `NO-SAVING` or `RIVAL-PAYS` even under exploratory `joint=True` and `r_s = 0`; see `results/study4/gate/REPORT.md` §3.1–3.2).
* **Single-token / short-output regime (ARC, non-CoT MMLU):** `Analytically Predicted; Unmeasured in R3` (`L_out -> 1 => r_v -> 1 => S_inf < 0`, `NO-SAVING`); live validation remains in Limitations.
