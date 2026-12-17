#!/usr/bin/env bash
# GPU work of Studies 1 and 2 in order (one RTX 3090, ~18.5 h in the reported runs): round 1 smoke + full, round 2
# smoke + full, Study 2 local stage smoke + full. Every stage is resumable: re-running continues where it stopped.
# Needs HF_TOKEN (gated Llama models) and the package installed (`vte` on the path).
#   nohup bash scripts/gpu_study1_study2.sh runs > gpu_nohup.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS="${1:-runs}"; export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TOKENIZERS_PARALLELISM=false
step() { echo; echo "===== $* ($(date '+%F %T'))"; }
[ -n "${HF_TOKEN:-}" ] || { echo "STOPPED: export HF_TOKEN=... first (read access to both meta-llama repositories)"; exit 1; }
for round in 1 2; do
  smoke="$RUNS/study1/round${round}_smoke"
  if [ ! -f "$smoke/SMOKE_PASS" ]; then
    step "Study 1 round $round smoke"; rm -rf "$smoke"; vte study1 gpu --round "$round" --smoke --out "$smoke"
    vte study1 analyze --round "$round" --run "$smoke" --smoke-check
  fi
  step "Study 1 round $round full (round 1 ~3.6 h, round 2 ~4.6 h)"; vte study1 gpu --round "$round" --out "$RUNS/study1/round$round"
done
if [ ! -f "$RUNS/study2_smoke/SMOKE_PASS" ]; then
  step "Study 2 local smoke"; rm -rf "$RUNS/study2_smoke"; vte study2 local --smoke --out "$RUNS/study2_smoke"
  vte study2 local --out "$RUNS/study2_smoke" --smoke-check
fi
step "Study 2 local full (~10.3 h)"; vte study2 local --out "$RUNS/study2"
echo "ALL GPU DONE $(date '+%F %T')"
