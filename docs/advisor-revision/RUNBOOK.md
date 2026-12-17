# Runbook: the stages that still need an approval

The R1 timed DEV smoke and feasibility pilot are verified. The R1 gate found no
economic case against direct teacher. R2 live latency still needs owner approval. R3 needs a protocol amendment and a revised budget before
collection. See `STATUS.md` for the verified state of each stage.

The offline stages of this revision are already done and are listed at the end.

## R0 - what the offline stages have already settled (no approval needed)

```
.venv/bin/vte deployment-feasibility audit
.venv/bin/vte deployment-feasibility economics
.venv/bin/vte deployment-feasibility regimes
.venv/bin/vte deployment-feasibility gate
.venv/bin/vte deployment-feasibility fidelity
.venv/bin/vte deployment-feasibility predict
.venv/bin/vte deployment-feasibility evaluate
```

They read only the saved run folders and write only inside this folder. No GPU, no
network, no API key.

---

## R1 - the independent cross-tokenizer pair

The timed 20-row DEV smoke is complete. Keep its outputs and the original upload
intact. On the **laptop**, verify the saved run from the repository root:

```bash
set -e
bundle="$PWD/r1-timed-dev-512-fresh-3090"
name=r1-timed-dev-512-fresh-3090.tar.gz
work=$(mktemp -d /tmp/r1-timed-verify.XXXXXXXX)
(cd "$bundle" && sha256sum -c "$name.sha256")
tar -xzf "$bundle/$name" -C "$work"
(cd "$work" && sha256sum -c bundle.sha256)
python3 -B "$work/verify_results.py" "$HOME/r1-timed-dev-512-results/timed-dev-512"
```

### R1 feasibility gate — owner-run RTX 3090

The pilot is complete. The verified result is in
`/home/dili/r1-pilot-dev50-results.nAvGAK2p/`. The gate found no economic case, so
the completed workflow ends here under the dated protocol. The commands below
record the launch and allow offline verification of the saved result.

The dated `R1_PILOT_CLARIFICATION_2026-11-26.md` records the owner's §3 decision.
The bundle uses registered DEV positions 31–80, counts the pilot separately from
the 100 planned CAL rows and uses direct teacher for the pilot gate. Offline
checks covered all known R1 diagnostics and the full registered CAL and TEST
pools. The upload has no gold labels or CAL/TEST inputs.

The **laptop** archive is `r1-feasibility-pilot-dev50-3090/r1-feasibility-pilot-dev50-3090.tar.gz`
with its adjacent `.sha256` file. Send both to a new private directory on the
**server**. Use an Ubuntu 24.04 x86-64 RTX 3090 image with Python 3.12 and venv,
tmux, and 50 GiB free disk. The preflight checks the GPU, driver and free VRAM.
Use a Hugging Face read token with access to the gated Llama revision. The same
snapshot manifest hash as the completed smoke is required.

On the **server**, from the directory containing the archive and sidecar:

```bash
umask 077
name=r1-feasibility-pilot-dev50-3090.tar.gz
sha256sum -c "$name.sha256" && mkdir bundle && tar -xzf "$name" -C bundle &&
  bash bundle/r1-server.sh install && bash bundle/r1-server.sh models &&
  bash bundle/r1-server.sh start
bash bundle/r1-server.sh status
```

Check that the status shows 50 rows and exit status 0. Copy the entire private
`results/pilot-dev50` directory back to the **laptop**. Estimated paired inference
is 11.3 minutes from the saved smoke plus worker startup and warm-up. Setup is
separate. A fresh cache must download both complete snapshots and pinned wheels.
Budget roughly 45–60 minutes for setup at 100 Mbps sustained or 20–30 minutes at
300 Mbps, assuming access is already granted. These are bandwidth estimates.

On the **laptop**, from the repository root, verify the returned run with the
original upload and compare the recomputed gate with the saved report:

```bash
bundle="$PWD/r1-feasibility-pilot-dev50-3090"
name=r1-feasibility-pilot-dev50-3090.tar.gz
work=$(mktemp -d /tmp/r1-pilot-verify.XXXXXXXX)
download="$HOME/r1-pilot-dev50-results.nAvGAK2p"
(cd "$bundle" && sha256sum -c "$name.sha256") &&
  tar -xzf "$bundle/$name" -C "$work" &&
  (cd "$work" && sha256sum -c --quiet bundle.sha256) &&
  .venv/bin/python -I -B "$work/scripts/verify_r1_pilot.py" "$download/pilot-dev50" \
    --gate-out "$work/gate.json" &&
  cmp "$download/gate.json" "$work/gate.json"
```

The gate passes only when the primary decision is `proceed to full calibration`
at risk 0.05 and the 10,000-request horizon. Review the report before any later
CAL collection. A reported pass is the economic gate result and requires a
separate CAL certificate.

### Historical DEV smoke commands

The first 20 registered GSM8K DEV rows are available locally at
`/home/dili/r1-longer-result/rows.jsonl` with `run.log`. These are retrospective DEV
rows. Study 1's registered train slices contain 300 DEV, 500 CAL and 500 TEST rows.
The former 100/200/240 plan would require separately specified subsets.

On the **laptop**, in the repository, review the archived run with:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/r1_diagnostic.py /home/dili/r1-longer-result/rows.jsonl
```

If the original server is available, check for the missing status on the **RTX 3090 server**:

```bash
cat /root/r1-smoke/results/longer_dev_512/exit_status
```

The old run measured `cascade_s` and `teacher_s`. The latter is a separate direct
teacher run. The timed DEV collector also records `draft_s`, `verify_s` and
`escalation_s`. The clocks are synchronized at phase boundaries. Escalation includes
the teacher reset, and is null on accepted rows. `cascade_s` still covers the entire
routing path, including routing and timing overhead. Warm-up is excluded. Existing
JSONL can still be read by the diagnostic. Its component times are unknown.

The commands below record the earlier **20-row timed DEV smoke** workflow. The
saved run above completes this step. The historical build command on the **laptop** was:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/build_r1_smoke_bundle.py --out /tmp/r1_timed_dev_512.tar.gz
```

Transfer the new archive privately to `/root/r1-smoke/r1_timed_dev_512.tar.gz` and
compare its SHA-256 with the builder's output. The run requires the existing pinned
server venv, both cached snapshots and the original snapshot manifest. On the **RTX 3090
server**, after approving GPU rental for this repeat and confirming the existing files:

```bash
set -euo pipefail
umask 077
root=/root/r1-smoke
work=$(mktemp -d "$root/results/timed-dev-512.XXXXXXXX")
mkdir "$work/bundle"
tar -xzf "$root/r1_timed_dev_512.tar.gz" -C "$work/bundle"
manifest="$root/results/snapshot_manifest.json"
draft="$root/cache/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
teacher="$root/cache/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
status=0
"$root/venv/bin/python" -I "$work/bundle/scripts/r1_live.py" \
  --rows "$work/bundle/smoke_rows.jsonl" --out "$work/rows.jsonl" \
  --draft-snapshot "$draft" --teacher-snapshot "$teacher" \
  --manifest "$manifest" --manifest-sha256 a07781b07f71f989bacb6a8114f2ade39c9819dea1ec8dbd3ac45273781d4fca \
  --max-new-tokens 512 --threshold 0 --warmup 1 --wall-seconds 1800 \
  > "$work/run.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$work/exit_status"
printf 'Results in %s\n' "$work"
test "$status" -eq 0
```

The 1,800-second worker limit excludes provisioning, transfer and idle billing.
The repeat used the same DEV questions to check instrumentation with the same
generation settings. Count them once as an exploratory sample. See the dated
clarification above for the owner-approved pilot.
CAL and TEST have no authorized run command. The older `collect_cross_tokenizer.py`
is superseded for live paired timing. An assisted-decoding comparison requires a
greedy output parity check against direct generation; it is still unmeasured.

---

## R2 - live teacher API latency (needs an API budget)

**Question.** The API regime is currently costed from the *logged* per-call latency of
Study 2. Is a live measurement consistent with the replay?

**Rows.** 50 prespecified rows: the first 50 rows of the GSM8K CAL split of one teacher
(`meta-llama/llama-3.3-70b-instruct`, the pinned endpoint AkashML, the tariff of
2026-11-12: 0.20 USD per 1M input tokens, 0.52 USD per 1M output tokens). The rows are
prespecified **before** the run (the first 50 of the CAL split, in the saved order).

On the **laptop**, run the offline check first:

```bash
.venv/bin/vte deployment-feasibility live-latency
```

It verifies the 50 IDs and all 150 request bodies against `runs/study2/config_C.json`,
`runs/study2/small/gsm8k_cal.jsonl` and the teacher's saved CAL G, V and S logs under
`runs/study2/api/meta-llama__llama-3.3-70b-instruct/`. The saved calls total $0.0130 at
the dated list price. These are historical CAL rows used solely for the latency check.

After separate approval for **up to 150 API attempts and a $0.10 spend ceiling**,
export `OPENROUTER_API_KEY` privately on the **laptop**. Use a key with the approved
provider-side credit limit if the ceiling must hold at billing. Then run:

```bash
.venv/bin/vte deployment-feasibility live-latency --out runs/advisor-revision/live_api_r2
```

The output directory must be new. Requests are serial and pinned to AkashML, with
one attempt each. On failure, the command stops and leaves partial records for
review. Before each request the client checks recorded spend plus its cost estimate.
Only the provider can enforce a billing limit if the actual charge exceeds that
estimate or a request fails after it is billed.

`summary.json` reports paired mean differences and 95% bootstrap intervals for G,
V, S and their sum. `paired.jsonl` also records the live serial wall time for each
group of three calls, including local client work and cache writes. Study 2 saved
individual request durations. The historical G+V+S sum is comparable to the live
sum, with live row wall time reported separately. This checks teacher API latency
using saved drafts and issues all three calls for every row.

---

## R3 - the prospective evaluation on untouched data (needs a GPU and an API budget)

On the **laptop**, check the frozen sample using saved IDs only:

```bash
.venv/bin/vte deployment-feasibility prospective-preflight
```

This command intentionally exits with status 1 for the frozen `PROSPECTIVE.md`
sample. Of its 200 CAL and 2,000 TEST IDs, respectively 20 and 222 were already
used by Study 1. Study 2 used 14 and 69 of those same IDs. The preflight checked
the saved Study 1 round-2 split IDs and Study 2 GSM8K DEV and CAL IDs. The union
has 1,300 rows. A remaining pool would have at most 6,173 train rows after these
exclusions, subject to checking any other prior exposure.

The owner and advisor must approve and freeze a dated amendment specifying the
eligible pool and the sampling rule before loading prospective inputs. Decide
whether to retain the frozen 200 CAL / 2,000 TEST size. The old quote covers 1,000
rows. The frozen size requires 22,000 teacher calls (G and V for five teachers),
about $1.98 using the old per-row estimate, above the $1.50 cap. Requote the pinned
API endpoints and approve a spend cap and GPU wall-time budget for the chosen size.
At the old throughput estimate, 2,200 local draft generations take about 24 minutes
before model load and other overhead, so the 30-minute cap needs confirmation.

With that amendment, the collection path must run only the Study 2 greedy small
generation and the frozen teachers' G and V calls on the new CAL data first, write
and hash new CAL-only predictions for all five teachers, then guard TEST with that
hash. The registered Study 2 entry points generate extra components and use the
registered Study 2 splits. The advisor `predict` and `evaluate` stages operate on
saved retrospective settings. The current R3 entry point is the offline preflight.

---

## What the offline stages already answer (no approval needed)

* the break-even model of the note, its sanity case and the phase diagrams;
* the API-dollar replay of all 15 Study 2 settings and of the code task;
* the feasibility gate and its false-go / false-no cases;
* the fidelity bound, the training-free score and the shift experiment;
* the predicted against observed saving on the three QA profiles and on code
  (retrospective).
