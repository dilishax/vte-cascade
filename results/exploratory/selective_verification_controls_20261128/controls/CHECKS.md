# Focused checks — 2026-11-28

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/pytest -q results/exploratory/selective_verification_controls_20261128/test_controls.py`

Result: **4 passed in 0.97s**.

- Across all five synthetic outer folds, changing held-out disagreement labels, prompt features, verifier scores and costs leaves fitted-training policy choices unchanged.
- Every candidate satisfies independent per-stage cost accounting. Explicit verifier rejection pays router + draft + verification + full generation. Constants avoid unexecuted stages. Zero-width full equals P4.
- Duplicate question IDs remain in one fold; fit/tune/held-out ID sets are disjoint. The simpler family includes every candidate of each restricted comparator.
- Infeasible families record fallback; draft explicitly leaves its family for teacher, while no-direct-teacher retains draft + verification + teacher costs on reject-all.

The actual replay additionally checks all 75 fit/tune/evaluation partitions, all per-question executed-stage costs, forbidden routes, no-verification/P4 equivalence, and exact agreement of full/P4/VtE metrics with the reproduced prior run. It uses a Python audit hook to reject non-DEV run-file opens, saved-run writes and network connections during new-outcome computation. Metadata files config_C.json and timing.json are allowed; only DEV timing entries are used. Byte-preservation audits hash other splits without parsing or using their outcomes.

All **832** snapshotted pre-existing code, protocol, report, saved-result and frozen files retained their hashes; the tracked Git diff was unchanged. No API calls, GPU work, downloads, pushes or publication occurred. The renderer was subsequently clarified using only saved results, without fitting, threshold selection or held-out evaluation again; results.json retains the SHA-256 of the computation-time script.
