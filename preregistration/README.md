# Pre-Registration Records

This directory holds frozen pre-registration records for Studies 1–3 (`v7`, `v8_1`, `v8_2`) and the recorded SHA-256 digest of the omitted Study 4 protocol (`WITHHELD.md`). Frozen files under `v7/`, `v8_1/`, and `v8_2/` are byte-identical archival copies preserved for hash verification.

## Frozen Specifications & Proofs

| Study | Frozen Files | SPEC SHA-256 | Timestamp / Lock |
|---|---|---|---|
| Study 1 (round 1) | `v7/SPEC.md`, `v7/SPEC_DEVIATIONS.md`, `v7/SPEC_FROZEN.txt` | `1e9cdc85a0735272ec9f8854309b5015798d578fa336689598b5a455f70c840e` | `v7/SPEC_FROZEN.txt` |
| Study 1 (round 2) & Study 2 | `v8_1/SPEC.md`, `v8_1/SPEC_DEVIATIONS*.md`, `v8_1/SPEC_FROZEN_part_{A,C}.txt`, `v8_1/DECISION.md` | `341113e6d47bd05060449f8b814c106d7cf462dc5348291d3fb84130714be59e` | `v8_1/SPEC_FROZEN_part_{A,C}.txt` |
| Study 3, AutoMix & Market Map | `v8_2/SPEC.md`, `v8_2/SPEC_DEVIATIONS*.md`, `v8_2/SPEC_FROZEN.txt`, `v8_2/*.ots` | `8ad6963b5b2c74797d10ce3c7e1e0d7c759cfc43505fc39bb7b421d2d46b61b7` | OpenTimestamps BTC blocks `975819` / `976105` |
| Study 4 | `WITHHELD.md`, `../docs/study4/SPEC.md.ots` | `1498b5eae24e741d3e5f23a2ad38a8e7cdb996b6a020615fa065db2e319a5d9f` | OpenTimestamps `.ots` + `vte study4 verify-locks` |

## Verification Commands

- Studies 1–3 frozen source archives: `.venv/bin/vte frozen verify`
- Studies 1–3 prediction rebuild (TEST reads blocked): `.venv/bin/pytest -m data tests/test_prediction_rebuild.py`
- Study 4 lock chain (`SPEC` -> `manifest` -> `L0` -> `L1` -> `evaluation`) and untouched `B1`/`B2`: `.venv/bin/vte study4 verify-locks`
- OpenTimestamps proof check: `.venv/bin/ots verify preregistration/v8_2/SPEC.md.ots` and `.venv/bin/ots verify docs/study4/SPEC.md.ots`
