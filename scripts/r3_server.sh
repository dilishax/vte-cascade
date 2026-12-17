#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$PWD"
umask 077
unset OPENROUTER_API_KEY
export PYTHONPATH="$root/src" PYTHONUNBUFFERED=1
export HF_HOME="$root/.hf" HF_HUB_CACHE="$root/.hf/hub"
export TMPDIR="$root/.tmp"
mkdir -p logs "$TMPDIR"

preflight() {
    for tool in python3.12 nvidia-smi flock nohup sha256sum; do
        command -v "$tool" >/dev/null || { printf 'Missing %s\n' "$tool" >&2; return 1; }
    done
    test "$(uname -m)" = x86_64
    python3.12 -VV
    getconf GNU_LIBC_VERSION
    nvidia-smi
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
    df -h "$root"
    python3.12 - <<'PY'
import os
import subprocess
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"], text=True
)
def eligible(row):
    name, driver, memory = (field.strip() for field in row.split(","))
    return ("RTX 3090" in name and tuple(map(int, driver.split("."))) >= (525, 60, 13)
            and int(memory) >= 22000)
if not any(map(eligible, gpu.splitlines())):
    raise SystemExit("Expected an RTX 3090 with at least 22,000 MiB and driver 525.60.13 or newer")
glibc = tuple(map(int, os.confstr("CS_GNU_LIBC_VERSION").split()[-1].split(".")))
if glibc < (2, 28):
    raise SystemExit("The pinned wheel requires glibc 2.28 or newer")
PY
}

setup() {
    preflight
    free_kib="$(df -Pk . | awk 'END {print $4}')"
    allocated_kib="$(du -sk .venv .hf .tools 2>/dev/null | awk '{sum += $1} END {print sum+0}' || true)"
    if (( free_kib + allocated_kib < 35 * 1024 * 1024 || free_kib < 4 * 1024 * 1024 )); then
        printf 'Use a volume with 35 GiB free before a fresh setup and at least 4 GiB free now.\n' >&2
        return 1
    fi
    python_bin="$root/.venv/bin/python"
    if ! "$python_bin" -m pip --version >/dev/null 2>&1; then
        if ! python3.12 -m venv .venv; then
            python3.12 -m venv --without-pip .venv
            mkdir -p .tools
            "$python_bin" -c 'from pathlib import Path; from urllib.request import urlopen; Path(".tools/get-pip.py").write_bytes(urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=45).read())'
            "$python_bin" .tools/get-pip.py
        fi
    fi
    "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix'
    "$python_bin" -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
    "$python_bin" -m pip check
    "$python_bin" scripts/r3_server.py env
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$python_bin" scripts/r3_server.py download
}

worker() {
    stage="$1"
    case "$stage" in
        setup) setup ;;
        smoke) HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/r3_server.py smoke ;;
        cal|test)
            for prerequisite in setup smoke; do
                [[ -f "logs/$prerequisite.exit" && "$(cat "logs/$prerequisite.exit")" == 0 ]] ||
                    { printf 'Complete %s first.\n' "$prerequisite" >&2; return 1; }
            done
            bash scripts/r3_gpu.sh "$root/.venv/bin/python" "$stage"
            ;;
    esac
}

case "${1:-}" in
    preflight) preflight; exit ;;
    start|status|worker) ;;
    *) echo 'Usage: bash scripts/r3_server.sh preflight | {start|status} {setup|smoke|cal|test}' >&2; exit 2 ;;
esac
case "${2:-}" in
    setup|smoke|cal|test) stage="$2" ;;
    *) echo 'Specify setup, smoke, cal, or test.' >&2; exit 2 ;;
esac
case "$1" in
    start)
        exec 9>logs/.worker.lock
        flock -n 9 || { echo 'An R3 server job is already running.' >&2; exit 1; }
        if [[ -f "logs/$stage.exit" && "$(cat "logs/$stage.exit")" == 0 ]]; then
            printf '%s already completed successfully.\n' "$stage"
            exit 0
        fi
        printf 'running\n' > "logs/$stage.exit"
        nohup bash scripts/r3_server.sh worker "$stage" >>"logs/$stage.log" 2>&1 </dev/null &
        printf 'Started %s, PID %s. Log is logs/%s.log.\n' "$stage" "$!" "$stage"
        ;;
    worker)
        trap 'code=$?; printf "%s\n" "$code" > "logs/$stage.exit.tmp"; mv "logs/$stage.exit.tmp" "logs/$stage.exit"' EXIT
        worker "$stage"
        ;;
    status)
        if [[ -f "logs/$stage.exit" ]]; then
            result="$(cat "logs/$stage.exit")"
            printf '%s status: %s\n' "$stage" "$result"
            if [[ "$result" == running ]] && flock -n logs/.worker.lock true; then
                echo 'The worker disappeared. Run the same start command to resume.'
            fi
        else
            echo "$stage has not started."
        fi
        if [[ -f "logs/$stage.log" ]]; then tail -n 10 "logs/$stage.log"; fi
        [[ -f "logs/$stage.exit" && "$(cat "logs/$stage.exit")" == 0 ]]
        ;;
esac
