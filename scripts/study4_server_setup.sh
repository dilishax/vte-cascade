#!/usr/bin/env bash
# Study 4, rented RTX 3090 server: one-time setup + 4-question smoke test. No study data, no API call.
# Run ON THE SERVER, from the code folder that scripts/study4_sync.sh code put there:
#   cd ~/study4/repo && bash scripts/study4_server_setup.sh
# Optional: export HF_TOKEN first (type it with `read -rs HF_TOKEN; export HF_TOKEN`; never paste it into a
# file or a chat). Qwen2.5-7B-Instruct is public, so the download also works without it.
# SKIP_SMOKE=1 stops after step 4 (no GPU inference); run the script again without it for the smoke test.
# Re-runnable: every step is skipped or resumed when already done. Stops at the first failed check.
# Docs: docs/study4/SERVER_RUNBOOK.md.
set -euo pipefail

MODEL="Qwen/Qwen2.5-7B-Instruct"
REVISION="a09a35458c702b33eeacc393d103063234e8bc28" # pinned (SPEC Appendix A.4, R3, Study 2)
WORK="${STUDY4_HOME:-$HOME/study4}"
REPO="$WORK/repo"
VENV="$WORK/venv"
LOGS="$WORK/logs"
MIN_DRIVER=525  # CUDA 12.x minor-version compatibility (torch 2.11.0+cu126); R3 ran on driver 550.142
MIN_FREE_GB=45  # venv ~10 GB + model 15.2 GB + drafts and pip/HF temp space
mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/setup.log") 2>&1
say() { printf '\n== %s ==\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "0. secrets"
[[ -z "${OPENROUTER_API_KEY:-}" ]] || die "OPENROUTER_API_KEY is set on this server. Unset it: the API key must never be here."
[[ "$PWD" == "$REPO" ]] || die "run this from $REPO (cd $REPO)"
if grep -rIlq 'sk-or-v[1]' "$REPO" 2>/dev/null; then die "a file under $REPO contains an OpenRouter key pattern"; fi
echo "no API key in the environment or under $REPO; HF_TOKEN $([[ -n "${HF_TOKEN:-}" ]] && echo set || echo 'not set (public model, fine)')"

say "1. system"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: rent an image with the NVIDIA driver (CUDA 12)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
ngpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
[[ "$gpu" == *"RTX 3090"* ]] || die "GPU is '$gpu', not an RTX 3090 (the SPEC's local cost basis is the RTX 3090)"
echo "GPUs: $ngpu (B3 uses cuda:0 only)"
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[[ "${drv%%.*}" -ge $MIN_DRIVER ]] || die "driver $drv is older than $MIN_DRIVER (needed for CUDA 12.6 wheels)"
nvidia-smi | grep -o 'CUDA Version: [0-9.]*' || true
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[[ "$busy" -eq 0 ]] || die "another process uses the GPU ($busy); the GPU seconds must not be shared"
free_gb=$(df --output=avail -BG "$WORK" | tail -1 | tr -dc '0-9')
echo "free disk under $WORK: ${free_gb} GB"
[[ "$free_gb" -ge $MIN_FREE_GB ]] || die "need >= $MIN_FREE_GB GB free"
free -g | head -2
. /etc/os-release && echo "OS: $PRETTY_NAME"

say "2. system packages"
SUDO=""; [[ $(id -u) -eq 0 ]] || SUDO="sudo"
need=()
command -v python3.12 >/dev/null || need+=(python3.12)
python3.12 -m venv --help >/dev/null 2>&1 || need+=(python3.12-venv)
command -v tmux >/dev/null || need+=(tmux)
command -v rsync >/dev/null || need+=(rsync)
if ((${#need[@]})); then
    command -v apt-get >/dev/null || die "missing ${need[*]} and no apt-get: rent an Ubuntu 24.04 image"
    $SUDO apt-get update -q
    $SUDO apt-get install -y -q "${need[@]}" || die "could not install ${need[*]} (Ubuntu 22.04 has no python3.12: rent Ubuntu 24.04)"
fi
python3.12 --version

say "3. Python venv with the R3 GPU pins (requirements.txt: torch 2.11.0+cu126, transformers 4.51.3, ...)"
[[ -x "$VENV/bin/python" ]] || python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install --no-cache-dir -r "$REPO/requirements.txt"
"$VENV/bin/python" -m pip check
"$VENV/bin/python" -I - <<'PY'
from importlib.metadata import version
import sys, torch
r3 = {"torch": "2.11.0+cu126", "transformers": "4.51.3", "datasets": "5.0.1", "math-verify": "0.9.0",
      "scikit-learn": "1.7.2", "numpy": "2.2.6", "huggingface-hub": "0.36.2", "tokenizers": "0.21.4",
      "safetensors": "0.8.0", "accelerate": "1.15.0"}  # = R3 drafts/env_C1.json + requirements.txt
bad = {p: (version(p), v) for p, v in r3.items() if version(p) != v}
assert not bad, f"version differs from the R3 GPU environment: {bad}"
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.cuda.is_available(), "torch sees no CUDA device"
assert torch.version.cuda == "12.6", torch.version.cuda
name = torch.cuda.get_device_name(0)
assert "RTX 3090" in name, name
x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
torch.cuda.synchronize(); y = (x @ x).float().abs().mean().item()
print("OK python", sys.version.split()[0], "torch", torch.__version__, "CUDA", torch.version.cuda, name,
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB", "matmul ok", y > 0)
PY

say "4. model $MODEL @ $REVISION (HF cache; HF_TOKEN read from the environment if set)"
"$VENV/bin/python" -I - "$MODEL" "$REVISION" "$LOGS/model_sha256.txt" <<'PY'
import hashlib, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo, rev, out = sys.argv[1:4]
path = Path(snapshot_download(repo, revision=rev))  # token: HF_TOKEN from the environment, never printed
assert path.name == rev, f"snapshot {path.name} != pinned {rev}"
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
lines = []
for f in sorted(info.siblings, key=lambda s: s.rfilename):
    local = path / f.rfilename
    with open(local, "rb") as fh:
        h = hashlib.file_digest(fh, "sha256").hexdigest()
    if f.lfs is not None:
        assert h == f.lfs.sha256, f"{f.rfilename}: sha256 {h} != Hub {f.lfs.sha256}"
    lines.append(f"{h}  {f.rfilename}")
Path(out).write_text("\n".join(lines) + "\n")
print(f"OK {len(lines)} files, every LFS file equals the Hub sha256; list in {out}")
PY
unset HF_TOKEN

if [[ "${SKIP_SMOKE:-0}" == 1 ]]; then say "SETUP DONE without the smoke test (SKIP_SMOKE=1)"; exit 0; fi
say "5. smoke test: the real B3 code on 4 made-up questions per task and block (folder $WORK/selftest)"
rm -rf "$WORK/selftest"
bash "$REPO/scripts/study4_gpu.sh" "$VENV/bin/python" "$WORK/selftest" --selftest
PYTHONPATH="$REPO/src" "$VENV/bin/python" - "$WORK/selftest" <<'PY'
import json, sys
from pathlib import Path
from vte_cascade.study4 import local
run = Path(sys.argv[1])
expected = {"math": ["42", "4", "2", "42"], "mmlu_pro": ["C", "B", "C", "C"]}
right = total = 0
for task in ("math", "mmlu_pro"):
    for block in local.BLOCKS:
        d = local.load_drafts(run, task, block)  # receipt + hash checks
        right += sum(a == e for a, e in zip(d["answer"], expected[task]))
        total += len(d["answer"])
        print(task, block, "answers", d["answer"], "trunc", int(d["trunc"].sum()),
              "s/q", {k: round(v, 2) for k, v in d["seconds_per_q"].items()})
env = json.loads((run / "drafts" / "env_C1.json").read_text())
print("environment", {k: env.get(k) for k in ("python", "torch", "cuda", "transformers", "gpu", "driver", "revision")})
print(f"made-up answers right: {right}/{total} (sanity only, not a study number)")
assert right >= total // 2, "most made-up answers are wrong: check the model and the prompt before B3"
PY
say "SETUP DONE. Next: on the laptop, scripts/study4_sync.sh inputs (after B1 + B2), then B3 (runbook step 6)."
