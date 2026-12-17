#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ( "$2" != cal && "$2" != test ) ]]; then
    printf 'Usage: bash scripts/r3_gpu.sh /path/to/cuda/python {cal|test}\n' >&2
    exit 2
fi
r3_python="$1"
r3_split="$2"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$r3_python" -c 'import accelerate, torch, transformers; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0), torch.__version__, transformers.__version__)'
exec "$r3_python" -m vte_cascade.deployment_feasibility.r3 draft run --split "$r3_split"
