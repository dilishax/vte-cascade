# R3 + P4 on a fresh RTX 3090

Advisor approval is pending for the [sampling amendment](R3_AMENDMENT_2026-11-27.md) and the [P4 comparison](R3_P4_PROPOSED.md). Record the owner and advisor decisions and the SHA-256 of both approved documents in a local text file before running step 1. The approved OpenRouter cap is USD 3.50. The key stays in the laptop environment. Each code block below is labelled with the machine where it runs.

## 1. LAPTOP · Freeze the sample after approval

Run these commands in Bash from the repository root. Set `R3_APPROVAL` to the actual approval record. Use the local Bash session for the remaining laptop commands.

```bash
# LAPTOP
export R3_APPROVAL=/absolute/path/to/r3-approval.txt
export R3_RUN=runs/advisor-revision/r3_20261127
export R3_UPLOAD=runs/advisor-revision/r3_upload
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
R3_ARROW="$HOME/.cache/huggingface/datasets/openai___gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866"
r3() { PYTHONPATH=src .venv/bin/python -m vte_cascade.deployment_feasibility.r3 "$@"; }
r3 prepare "$R3_RUN" --approval "$R3_APPROVAL" \
  --train-arrow "$R3_ARROW/gsm8k-train.arrow" --official-test-arrow "$R3_ARROW/gsm8k-test.arrow" \
  --p4-scorers "$R3_UPLOAD/r3_p4_dev_scorers.json" &&
cat "$R3_RUN/manifest-lock.json"
```

Rent the 3090 **after** this succeeds and you are ready to upload and start setup. Choose a Linux x86-64 image with Python 3.12, a working NVIDIA driver, and at least 35 GiB free on the volume you will use. The original Study 2 3090 used Python 3.12.3, driver 550.142, PyTorch 2.11.0+cu126, and Transformers 4.51.3.

## 2. LAPTOP · Upload and verify the archive

Use the provider’s SSH login, port and verified host key. The remote working directory below is `~/r3_20261127`.

```bash
# LAPTOP
R3_SSH='user@host'
R3_PORT=22
R3_REMOTE=r3_20261127
R3_SHA=$(awk '{print $1}' "$R3_UPLOAD/r3_gpu_bundle.sha256")
(cd "$R3_UPLOAD" && sha256sum -c r3_gpu_bundle.sha256 && sha256sum -c r3_p4_dev_scorers.sha256) &&
ssh -p "$R3_PORT" "$R3_SSH" "umask 077; mkdir -p '$R3_REMOTE/run/inputs'" &&
scp -P "$R3_PORT" "$R3_UPLOAD/r3_gpu_bundle.tar.gz" "$R3_SSH:$R3_REMOTE/" &&
ssh -p "$R3_PORT" "$R3_SSH" \
  "cd '$R3_REMOTE' && printf '%s  %s\n' '$R3_SHA' r3_gpu_bundle.tar.gz | sha256sum -c - && tar -xzf r3_gpu_bundle.tar.gz"
```

## 3. SERVER · Check the GPU, install, and run the synthetic check

The setup uses a private Python 3.12 virtual environment and the published package pins. If the system Python lacks `ensurepip`, it bootstraps pip inside that environment using PyPA’s `get-pip.py`. It downloads about 15.24 GB from `Qwen/Qwen2.5-7B-Instruct` at revision `a09a35458c702b33eeacc393d103063234e8bc28` and verifies each publisher file checksum. The synthetic check runs the real FP16 greedy draft and P4 feature capture on one made-up question with the R3 generation settings. [PyPA installation guide](https://pip.pypa.io/en/stable/installation/) · [Pinned Qwen snapshot](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) · [CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

```bash
# SERVER
cd ~/r3_20261127
bash scripts/r3_server.sh preflight && bash scripts/r3_server.sh start setup
```

Check status after reconnecting or while setup runs. Start the smoke only after setup has exit status 0.

```bash
# SERVER
cd ~/r3_20261127
bash scripts/r3_server.sh status setup && bash scripts/r3_server.sh start smoke
bash scripts/r3_server.sh status smoke
```

All `start` commands survive an SSH disconnect. Reconnect and use `status STAGE` for progress. If a worker stops, correct the error in `logs/STAGE.log` and rerun the same `start STAGE` command. The model download and completed draft and P4 checkpoints are reused.

## 4. CAL · Generate 200 drafts and features, then lock both methods

```bash
# LAPTOP
scp -P "$R3_PORT" "$R3_RUN/manifest.json" "$R3_RUN/manifest-lock.json" "$R3_SSH:$R3_REMOTE/run/" &&
scp -P "$R3_PORT" "$R3_RUN/inputs/cal.json" "$R3_SSH:$R3_REMOTE/run/inputs/"
```

```bash
# SERVER
cd ~/r3_20261127
bash scripts/r3_server.sh status smoke && bash scripts/r3_server.sh start cal
bash scripts/r3_server.sh status cal
```

Once CAL has exit status 0, copy back **`~/r3_20261127/run/drafts/cal/`** including its receipt and P4 files. Run API collection in the laptop shell with the existing OpenRouter key available privately in its environment.

```bash
# LAPTOP
mkdir -p "$R3_RUN/drafts" &&
scp -r -P "$R3_PORT" "$R3_SSH:$R3_REMOTE/run/drafts/cal" "$R3_RUN/drafts/" &&
r3 draft-check "$R3_RUN" --split cal &&
r3 collect "$R3_RUN" --split cal --cap 3.50 &&
r3 calibrate "$R3_RUN" &&
r3 lock-check "$R3_RUN"
```

The lock check must print a prediction SHA-256 and `"p4": true`. After an API interruption, rerun the same laptop `r3 collect` command for that split.

## 5. TEST · Generate 2,000 drafts and features after verifying the CAL lock

```bash
# LAPTOP
r3 lock-check "$R3_RUN" &&
scp -P "$R3_PORT" "$R3_RUN/predictions.json" "$R3_RUN/prediction-lock.json" "$R3_SSH:$R3_REMOTE/run/" &&
scp -P "$R3_PORT" "$R3_RUN/inputs/test.json" "$R3_SSH:$R3_REMOTE/run/inputs/"
```

```bash
# SERVER
cd ~/r3_20261127
bash scripts/r3_server.sh start test
bash scripts/r3_server.sh status test
```

After TEST has exit status 0, copy back **`~/r3_20261127/run/drafts/test/`** including its receipt and P4 files. Once the laptop verifies the transfer, end the GPU rental through the provider. The remaining work runs on the laptop.

```bash
# LAPTOP
scp -r -P "$R3_PORT" "$R3_SSH:$R3_REMOTE/run/drafts/test" "$R3_RUN/drafts/" &&
r3 draft-check "$R3_RUN" --split test
```

## 6. LAPTOP · Collect the TEST teacher replies and evaluate once

```bash
# LAPTOP
r3 collect "$R3_RUN" --split test --cap 3.50 &&
r3 evaluate "$R3_RUN" > "$R3_RUN/REPORT.md" &&
r3 verify "$R3_RUN" &&
cat "$R3_RUN/REPORT.md"
```

Keep the whole local `$R3_RUN` folder. `REPORT.md` contains one table for the registered direct-teacher comparison and the paired P4 comparison. The frozen primary decision rule and the proposed secondary reporting rule are applied separately.
