# Scientific Integrity & Cryptographic Audit Guide

This document describes the pre-registration controls, cryptographic lock chains, frozen vs. derived artifacts, and automated audit commands used across the repository.

## 1. Pre-Registration Freeze Workflow

Every study follows the same lock-before-test discipline:

1. **Protocol freeze**: A written `SPEC.md` (plus model/endpoint config) is frozen and hashed before data collection or evaluation.
2. **Prediction lock before TEST / GATE**: Regime predictions and calibrated thresholds/routers are written from `DEV` / `CAL` (or `PROBE` / `ROUTER-TRAIN` in Study 4) only, hashed into a lock record, and committed/timestamped before any `TEST` / `GATE` query is evaluated.
3. **Single registered evaluation**: `TEST` / `GATE` evaluation runs once against the locked predictions to produce the registered verdict.
4. **Strict registered vs. exploratory separation**: Any post-hoc diagnostic (e.g., Study 4 `joint=True` OOS replay, MMLU-Pro markdown-regex check, `S_MAX_TOKENS` truncation check, Phase A LTT/GSM8K checks) is written to separate files and labeled exploratory/retrospective.

## 2. Study 4 Lock Chain (`SPEC` -> `manifest` -> `L0` -> `L1` -> `evaluation`)

Study 4 enforces a five-stage cryptographic chain verified offline by `vte study4 verify-locks`:

1. **`docs/study4/SPEC.md`** (`1498b5eae24e741d…`) + **`configs/study4/teachers.json`** (`816434a825b1c99e…`): frozen protocol and pinned OpenRouter endpoints (`allow_fallbacks: false`, `require_parameters: true`, 0 fallback providers across all 7,380 API records).
2. **`runs/study4/gate/manifest.json`** (`b8ca59044ac545e4…`, matched by `manifest-lock.json`): disjoint question assignment across 12,020 rows with zero overlap or prior exposure.
3. **`runs/study4/gate/predictions_L0.json`** (`fc9e520f2baadc6d…`, matched by `predictions_L0-lock.json`): locked after the 180-call `PROBE` block and before all 3,600 `ROUTER-TRAIN` API calls.
4. **`runs/study4/gate/predictions_L1.json`** (`6a1e7a3f278c0157…`, matched by `predictions_L1-lock.json`): embeds `predictions_L0_sha256` and SHA-256 digests of all 12 frozen `P3`/`P4` router JSON files under `runs/study4/gate/routers/`; locked before all 3,600 `GATE` API calls.
5. **`results/study4/gate/evaluation.json`** (`c16a5655e2eba2a0…`): embeds `l1_sha256`; produced by a single evaluation of `GATE`.

Run the automated lock audit:

```bash
.venv/bin/vte study4 verify-locks
```

## 3. OpenTimestamps Verification (`ots verify`)

OpenTimestamps (`.ots`) proofs accompany:
- Study 3: `preregistration/v8_2/{SPEC.md,SPEC_DEVIATIONS.md}.ots` (anchored in Bitcoin block `975819`, 2026-11-14 16:57:27 UTC) and `runs/study3/predictions_code*.json.ots`.
- Study 4: `docs/study4/SPEC.md.ots`, `configs/study4/teachers.json.ots`, `runs/study4/gate/{manifest,manifest-lock,predictions_L0,predictions_L0-lock,predictions_L1,predictions_L1-lock}.json.ots`, and `results/study4/gate/{evaluation.json,closeout_summary.json,REPORT.md}.ots`.

To verify a timestamp proof against the Bitcoin blockchain (requires `opentimestamps-client` installed via `requirements-dev.txt` and network access to public calendars or a local Bitcoin node):

```bash
.venv/bin/ots verify preregistration/v8_2/SPEC.md.ots
.venv/bin/ots verify docs/study4/SPEC.md.ots
.venv/bin/ots verify results/study4/gate/evaluation.json.ots
```

If a recently created `.ots` file is still pending Bitcoin block attestation, upgrade it first with `.venv/bin/ots upgrade <file>.ots` (never overwrite the underlying frozen artifact).

## 4. Frozen vs. Derived Files

| Category | Paths | Policy |
|---|---|---|
| **Frozen protocol & archives** | `preregistration/**`, `frozen/**`, `docs/study4/SPEC.md*`, `configs/study4/teachers.json*` | Immutable (never edit). In double-blind exports, identifying SPECs are withheld by `scripts/build_release.py` and replaced with SHA-256 hashes in `preregistration/WITHHELD.md`. |
| **Frozen registered outputs** | `results/{study1,study2,study3,automix,market_map,advisor-revision}/**`, `results/study4/{stage0,phaseA}/**`, `results/study4/gate/{evaluation.json*,api_latency.csv,closeout_summary.json*,REPORT.md*,*.csv,regime_map_all.*,test_loads.log}` | Immutable. `vte study4 {closeout,phase-a,evaluate}` explicitly refuses to overwrite frozen Study 4 output directories. |
| **Frozen raw run caches** | `runs/**` (gitignored) | Read-only inputs for Tier 2 reproduction. |
| **Derived / reproduced outputs** | `results_reproduced/**`, `runs/study3/local/groundtruth.pkl`, `export/**`, `release/**` | Regenerable offline on CPU; gitignored. |

## 5. Untouched Reserved Confirmation Blocks (`B1` / `B2`)

Study 4's protocol pre-allocated two confirmation blocks (`B1`, `B2`) to be opened only if at least one cell passed the registered `GO` criteria in `GATE`. Because **0 / 6 cells** passed `GO`, blocks `B1` and `B2` were never drafted, never queried via API, and never read or parsed. Both `vte study4 verify-locks` and `vte study4 closeout` explicitly verify that zero `B1`/`B2` draft directories or API files exist under `runs/study4/gate/`.

## 6. Automated Audit Checklist

```bash
.venv/bin/vte study4 verify-locks                                        # Study 4 locks, hash chains, .ots, B1/B2
.venv/bin/vte frozen verify                                              # Studies 1-3 frozen source archives
.venv/bin/pytest -q tests/test_frozen.py tests/test_naming.py            # Archive link (C10) & version-free names
.venv/bin/pytest -m data tests/test_prediction_rebuild.py                # Rebuilds all 5 Studies 1-3 predictions with TEST blocked
.venv/bin/vte study4 evaluate --out /tmp/s4_eval --compare-frozen results/study4/gate
.venv/bin/vte study4 closeout --out /tmp/s4_close --compare-frozen results/study4/gate
```
