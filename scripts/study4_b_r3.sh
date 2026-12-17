#!/usr/bin/env bash
# Optional B-R3 (retrospective): small-model forward passes on the saved R3 drafts (P3 features, P6 log-odds).
# Run only after the owner types "R3 RIVALS". No API call, no new generation. Resumes per batch.
set -euo pipefail
if [[ $# != 2 || ( "$2" != cal && "$2" != test ) ]]; then
    printf 'Usage: bash scripts/study4_b_r3.sh /path/to/cuda/python {cal|test}\n' >&2
    exit 2
fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$1" -c 'import torch, transformers; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0), torch.__version__, transformers.__version__)'
exec "$1" -m vte_cascade.study4.b_r3 forward --split "$2"
