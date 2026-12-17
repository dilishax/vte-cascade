#!/usr/bin/env bash
# GPU work of Study 3 and the AutoMix comparison in order (one RTX 3090), resumable: re-running continues where it
# stopped. Study 3 smoke -> AutoMix smoke -> (SPEC registration check) -> Study 3 local full -> AutoMix full.
# Usage: nohup bash scripts/gpu_study3_automix.sh runs runs/study2 > gpu_study3_nohup.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS="${1:-runs}"; STUDY2="${2:?give the Study 2 run folder as the second argument}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation on long AutoMix prompts
step() { echo; echo "===== $* ($(date '+%F %T'))"; }
python - <<'PY'
import evalplus, torch, transformers
assert transformers.__version__ == "4.51.3", transformers.__version__
from importlib.metadata import version
assert version("evalplus") == "0.3.1", version("evalplus")
assert torch.cuda.is_available(), "no CUDA GPU visible"
print("environment OK:", torch.__version__, transformers.__version__, "evalplus", version("evalplus"), torch.cuda.get_device_name(0))
PY
[ -f "$STUDY2/small/gsm8k_dev.jsonl" ] || { echo "STOPPED: $STUDY2/small/gsm8k_dev.jsonl not found (Study 2 run folder)"; exit 1; }
mkdir -p "$RUNS"
if [ ! -f "$RUNS/study3_smoke/SMOKE_PASS" ]; then
  step "Study 3 smoke (6 tasks per set)"; rm -rf "$RUNS/study3_smoke"
  vte study3 local --smoke --out "$RUNS/study3_smoke"
  vte study3 local --out "$RUNS/study3_smoke" --smoke-check
fi
if [ ! -f "$RUNS/automix_smoke/SMOKE_PASS" ]; then
  step "AutoMix smoke (4 per set)"; rm -rf "$RUNS/automix_smoke"
  vte automix local --smoke --study2-run "$STUDY2" --out "$RUNS/automix_smoke"
  vte automix local --out "$RUNS/automix_smoke" --smoke-check
fi
mkdir -p "$RUNS/study3"
grep -q "^SPEC:" "$RUNS/study3/REGISTRATION.md" 2>/dev/null || {
  echo "SMOKES PASSED. STOPPED before the full run: register SPEC.md publicly, then write the line"
  echo "  SPEC: <registration reference>"
  echo "into $RUNS/study3/REGISTRATION.md and run this script again."; exit 2; }
step "Study 3 local full (541 tasks)"; vte study3 local --out "$RUNS/study3"
step "AutoMix full (4319 Study 2 questions)"; vte automix local --study2-run "$STUDY2" --out "$RUNS/automix"
echo "ALL GPU DONE $(date '+%F %T')"
