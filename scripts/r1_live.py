"""R1 development-only smoke or feasibility pilot.

Model snapshots must already exist locally; this command never fetches weights.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def measure_pair(question, threshold, draft, judge, reset_teacher, teacher, synchronize,
                 *, clock=time.perf_counter):
    """Measure a live cascade and direct teacher, in that order, for the same question.

    ``draft`` and ``teacher`` return (text, truncated); ``judge`` returns (score, case).
    A -inf judge score means neither answer was found and always escalates. The
    threshold and direction must be frozen externally; higher scores are accepted.
    Component clocks include prompt preparation and the synchronization at the
    end of each component. Escalation and the direct baseline include the reset.
    """
    if not isinstance(question, str) or not math.isfinite(threshold):
        raise ValueError("question and finite threshold required")
    synchronize()
    cascade_start = clock()
    draft_text, draft_truncated = draft(question)
    synchronize()
    draft_end = clock()
    score, case = judge(question, draft_text, draft_truncated)
    synchronize()
    verify_end = clock()
    if math.isnan(score) or score == math.inf:
        raise ValueError("invalid judge score")
    escalated = score == -math.inf or score < threshold
    escalation_s = None
    if escalated:
        escalation_start = clock()
        reset_teacher()
        cascade_text, cascade_truncated = teacher(question)
        synchronize()
        escalation_s = clock() - escalation_start
    else:
        cascade_text, cascade_truncated = draft_text, draft_truncated
    cascade_s = clock() - cascade_start

    synchronize()
    teacher_start = clock()
    reset_teacher()
    teacher_text, teacher_truncated = teacher(question)
    synchronize()
    teacher_s = clock() - teacher_start
    return {
        "draft_answer": draft_text,
        "draft_truncated": draft_truncated,
        "judge_score": None if score == -math.inf else score,
        "judge_case": case,
        "escalated": escalated,
        "cascade_answer": cascade_text,
        "cascade_truncated": cascade_truncated,
        "teacher_answer": teacher_text,
        "teacher_truncated": teacher_truncated,
        "draft_s": draft_end - cascade_start,
        "verify_s": verify_end - draft_end,
        "escalation_s": escalation_s,
        "cascade_s": cascade_s,
        "teacher_s": teacher_s,
    }


# Only the registered DEV split is eligible; no TEST file is opened by this CLI.
REPO = Path(__file__).resolve().parents[1]
DEV_IDS = REPO / "runs/study1/round2/raw_dev.npz"
DEV_SOURCE = REPO / "runs/study2/small/gsm8k_dev.jsonl"


def _hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _check_output_alias(out, snapshots):
    out = Path(out)
    if not out.exists():
        return
    for snapshot in snapshots:
        for path in Path(snapshot).rglob("*"):
            if path.is_file() and os.path.samefile(out, path):
                raise ValueError("output aliases snapshot file")


def _check_package_origin(path):
    if Path(path).resolve() != (REPO / "src/vte_cascade/__init__.py").resolve():
        raise ValueError("vte_cascade must be imported from bundled source")


def _check_pins():
    pins = {}
    for line in (REPO / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", line):
                raise ValueError("requirements must use exact versions")
            name, version = line.split("==", 1)
            pins[name] = version
    if not pins:
        raise ValueError("no pinned package versions")
    for name, expected in pins.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if actual != expected:
            raise ValueError(f"package version mismatch: {name} expected {expected}, got {actual}")


def _summary(fingerprint, records, stage="dev_smoke"):
    result = {"stage": stage, "fingerprint": fingerprint, "rows": len(records),
              "peak_scope": "max recorded per-worker peak at row completion",
              "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in records),
              "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in records),
              "escalated": sum(r["escalated"] for r in records),
              "accepted": sum(not r["escalated"] for r in records),
              "missing_judge_score": sum(r["judge_score"] is None for r in records)}
    for key in ("draft_truncated", "cascade_truncated", "teacher_truncated"):
        result[key] = sum(r[key] for r in records)
    timings = {key: [r[key] for r in records] for key in ("cascade_s", "teacher_s")}
    components = ("draft_s", "verify_s", "escalation_s")
    if any(key in r for r in records for key in components):
        timings.update({key: [r[key] for r in records] for key in components[:2]})
        if any((r["escalation_s"] is not None) != r["escalated"] for r in records):
            raise ValueError("escalation timing does not match routing")
        timings["escalation_s"] = [r["escalation_s"] for r in records if r["escalated"]]
    for key, values in timings.items():
        label = key.removesuffix("_s") + "_elapsed_s"
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("invalid timing")
        result[label] = sum(values)
        if not math.isfinite(result[label]):
            raise ValueError("invalid timing total")
    return result


def _device_fingerprint():
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return "CUDA_VISIBLE_DEVICES empty"
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _snapshot(path, name, expected):
    path = Path(path).absolute()
    if (not path.is_dir() or path.parent.name != "snapshots"
            or path.parent.parent.name != name or not re.fullmatch(r"[0-9a-f]{40}", path.name)):
        raise ValueError("expected an existing model-specific Hugging Face commit snapshot")
    if (not isinstance(expected, dict) or set(expected) != {"revision", "files"}
            or expected["revision"] != path.name or not isinstance(expected["files"], dict)
            or not expected["files"]):
        raise ValueError("snapshot manifest revision or files invalid")
    files = {str(p.relative_to(path)): _hash_file(p) for p in sorted(path.rglob("*")) if p.is_file()}
    if files != expected["files"]:
        raise ValueError("snapshot manifest files mismatch")
    return expected


def _fingerprint(settings):
    code = [Path(__file__), *sorted((REPO / "src/vte_cascade").rglob("*.py"))]
    versions = {}
    for package in ("numpy", "torch", "transformers", "accelerate", "vte-cascade"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    payload = {"settings": settings, "code": {str(p.relative_to(REPO)): _hash_file(p) for p in code},
               "python": sys.version, "platform": platform.platform(), "packages": versions,
               "gpu": _device_fingerprint(), "requirements_sha256": _hash_file(REPO / "requirements.txt"),
               "environment": {k: os.environ.get(k) for k in (
                   "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "HF_HUB_OFFLINE",
                   "TRANSFORMERS_OFFLINE", "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED")}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _run_with_timeout(command, seconds):
    proc = subprocess.Popen(command, start_new_session=True)
    previous = {}
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    try:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[sig] = signal.signal(sig, terminate)
        try:
            returncode = proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            raise TimeoutError("smoke wall-time limit exceeded") from None
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)



def load_backend(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from vte_cascade.deployment_feasibility.r1_judge import judge, separate_stop_ids
    from vte_cascade.providers.local.decoding import Runner, greedy
    from vte_cascade.providers.local.models import DecodeConfig, ensure_pad_token, maths_prompt_ids

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    def load(path):
        tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, padding_side="left"))
        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float16, device_map={"": str(device)}, attn_implementation="sdpa").eval()
        return tokenizer, model
    draft_pair = load(args.draft_snapshot)
    teacher_pair = load(args.teacher_snapshot)
    draft_stop, teacher_stop = separate_stop_ids(draft_pair, teacher_pair)
    if not draft_stop or not teacher_stop or any(not isinstance(x, int) or x < 0 for x in draft_stop | teacher_stop):
        raise ValueError("invalid stop IDs")
    class BoundedRunner(Runner):
        def forward(self, ids, keep=1):
            if self.n + len(ids) > 2048:
                raise ValueError("context exceeds 2048 tokens")
            return super().forward(ids, keep=keep)
    draft_runner = BoundedRunner(draft_pair[1], max_len=2048)
    teacher_runner = BoundedRunner(teacher_pair[1], max_len=2048)
    def answer(pair, runner, stops, question):
        ids = maths_prompt_ids(pair[0], question)
        if len(ids) + args.max_new_tokens > 2048:
            raise ValueError("prompt and answer exceed 2048 tokens")
        result, _, truncated = greedy(runner, ids, DecodeConfig(stops, args.max_new_tokens))
        return pair[0].decode(result, skip_special_tokens=True), truncated
    return (lambda q: answer(draft_pair, draft_runner, draft_stop, q),
            lambda q, a, t: judge(teacher_runner, teacher_pair[0], q, a, truncated=t),
            teacher_runner.reset,
            lambda q: answer(teacher_pair, teacher_runner, teacher_stop, q),
            lambda: torch.cuda.synchronize(device))


def main(argv=None):
    import numpy as np
    sys.path.insert(0, str(REPO / "src"))
    import vte_cascade
    _check_package_origin(vte_cascade.__file__)
    from vte_cascade.deployment_feasibility.r1_stages import StageWriter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev_smoke", "dev_pilot"), default="dev_smoke")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--draft-snapshot", type=Path, required=True)
    parser.add_argument("--teacher-snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--wall-seconds", type=float, default=3600)
    parser.add_argument("--threshold", type=float, required=True, help="routing threshold for live timing")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args(argv)
    is_dev_gate = args.stage == "dev_pilot"
    if is_dev_gate:
        from vte_cascade.deployment_feasibility.r1_plan import DEV_GATE_SIZE

        if (args.threshold, args.warmup, args.max_new_tokens, args.wall_seconds) != (0, 1, 512, 1800):
            raise ValueError("pilot requires threshold 0, one warm-up, 512 tokens and 1800 seconds")
    if not math.isfinite(args.wall_seconds) or not 0 < args.wall_seconds <= 7200:
        raise ValueError("wall time must be in (0, 7200] seconds")
    if not math.isfinite(args.threshold) or not 1 <= args.warmup <= 3 or not 1 <= args.max_new_tokens <= 512:
        raise ValueError("threshold, warmup or token limit out of range")
    out = args.out.resolve()
    protected = [args.rows, DEV_IDS, DEV_SOURCE, args.manifest]
    if (
        any(out == p.resolve() or (out.exists() and p.exists() and out.samefile(p)) for p in protected)
        or any(
            out.is_relative_to(p.resolve())
            for p in (REPO / "runs", args.draft_snapshot, args.teacher_snapshot)
        )
    ):
        raise ValueError("output cannot overwrite inputs or be inside runs or snapshots")
    _check_output_alias(out, (args.draft_snapshot, args.teacher_snapshot))
    data = args.rows.read_bytes()
    if len(data) > 100_000:
        raise ValueError("rows file too large")
    rows = [json.loads(line) for line in data.splitlines()]
    if is_dev_gate and len(rows) != DEV_GATE_SIZE:
        raise ValueError(f"pilot requires exactly {DEV_GATE_SIZE} DEV rows")
    if not is_dev_gate and not 10 <= len(rows) <= 20:
        raise ValueError("smoke requires 10 to 20 DEV rows")
    with np.load(DEV_IDS, allow_pickle=False) as raw:
        registered = [f"train:{int(i)}" for i in raw["ids"]]
    eligible = set(registered)
    source = {}
    for line in DEV_SOURCE.read_bytes().splitlines():
        row = json.loads(line)
        if row["id"] in source:
            raise ValueError("duplicate DEV source id")
        source[row["id"]] = row["question"]
    ids = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("question"), str):
            raise ValueError("invalid smoke row")
        q, row_id = row["question"], row["id"]
        if row_id not in eligible or source.get(row_id) != q or not q.strip() or len(q) > 4000:
            raise ValueError("row does not match registered DEV")
        if is_dev_gate and (set(row) != {"id", "question", "question_sha256"}
                            or row["question_sha256"] != hashlib.sha256(q.encode()).hexdigest()):
            raise ValueError(f"pilot row has unexpected fields or a wrong question hash: {row_id}")
        ids.append(row_id)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate smoke row")
    if is_dev_gate and ids != registered:
        raise ValueError("pilot IDs must match the bundled registered DEV selection in order")
    manifest_data = args.manifest.read_bytes()
    if (not re.fullmatch(r"[0-9a-f]{64}", args.manifest_sha256)
            or hashlib.sha256(manifest_data).hexdigest() != args.manifest_sha256):
        raise ValueError("manifest SHA-256 mismatch")
    manifest = json.loads(manifest_data)
    names = ("models--Qwen--Qwen2.5-0.5B-Instruct", "models--meta-llama--Llama-3.1-8B-Instruct")
    if not isinstance(manifest, dict) or set(manifest) != set(names):
        raise ValueError("manifest must contain exactly the two model entries")
    snapshots = [_snapshot(path, name, manifest[name]) for path, name in
                 zip((args.draft_snapshot, args.teacher_snapshot), names)]
    rows_hash = hashlib.sha256(data).hexdigest()
    settings = {"rows_sha256": rows_hash, "threshold": args.threshold, "warmup": args.warmup,
                "max_new_tokens": args.max_new_tokens, "manifest_sha256": args.manifest_sha256,
                "snapshots": snapshots, "wall_seconds": args.wall_seconds,
                "dev_ids_sha256": _hash_file(DEV_IDS), "dev_source_sha256": _hash_file(DEV_SOURCE)}
    if is_dev_gate:
        settings["stage"] = args.stage
    fingerprint = _fingerprint(settings)
    writer = StageWriter(args.out, fingerprint, args.stage, ids)
    if writer.completed == set(ids):
        records = [json.loads(line)["data"] for line in args.out.read_text().splitlines()]
        print(json.dumps(_summary(fingerprint, records, args.stage), sort_keys=True))
        return
    _check_pins()
    draft, judge, reset, teacher, sync = load_backend(args)
    for _ in range(args.warmup):
        measure_pair(rows[0]["question"], args.threshold, draft, judge, reset, teacher, sync)
    for row in rows:
        if row["id"] not in writer.completed:
            result = measure_pair(row["question"], args.threshold, draft, judge, reset, teacher, sync)
            result.update(settings)
            import torch
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            writer.append(row["id"], result)
    import torch
    sync()
    records = [json.loads(line)["data"] for line in args.out.read_text().splitlines()]
    summary = _summary(fingerprint, records, args.stage)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--wall-seconds", type=float, default=3600)
    opts, _ = parser.parse_known_args()
    if not math.isfinite(opts.wall_seconds) or not 0 < opts.wall_seconds <= 7200:
        raise SystemExit("wall time must be in (0, 7200] seconds")
    # The child loads this file without executing the __main__ supervisor branch.
    bootstrap = ("import runpy,sys; p=sys.argv.pop(1); "
                 "runpy.run_path(p, run_name='r1_smoke_worker')['main']()")
    try:
        _run_with_timeout([sys.executable, "-c", bootstrap, str(Path(__file__).resolve()), *sys.argv[1:]],
                          opts.wall_seconds)
    except (TimeoutError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
