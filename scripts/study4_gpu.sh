#!/usr/bin/env bash
# Study 4 step B3 (Phase B, after "FREEZE AND GATE" and the frozen manifest): drafts, S1-S6, self-verify
# log-odds and prompt hidden means for PROBE, ROUTER-TRAIN, GATE, UNLABELED of both tasks. No API call.
# Resumes per batch: after an interruption run the same command again.
#   bash scripts/study4_gpu.sh /path/to/cuda/python runs/study4/gate            # full
#   bash scripts/study4_gpu.sh /path/to/cuda/python runs/study4/gate_smoke --smoke
set -euo pipefail
if [[ $# -lt 2 ]]; then
    printf 'Usage: bash scripts/study4_gpu.sh /path/to/cuda/python <run dir> [--smoke]\n' >&2
    exit 2
fi
py="$1"; shift
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$py" -c 'import torch, transformers; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0), torch.__version__, transformers.__version__)'
exec "$py" -m vte_cascade.study4.local "$@"
