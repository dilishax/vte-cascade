"""Output-folder helpers shared by the resumable GPU pipelines.

A run folder holds ``STATUS.txt`` (one line per stage event), ``logs/<stage>.log``, JSON state files
written atomically, ``<stage>.done`` markers, and per-question checkpoint files (``*_partial.jsonl``,
one fsynced JSON line per finished question).
"""

from __future__ import annotations

import json
import os
import subprocess
import time

from ...registration.prediction_files import to_json_value


class RunDir:
    """One output folder of a pipeline run.

    Parameters
    ----------
    path : str
        Folder (created with ``logs/``).
    """

    def __init__(self, path: str):
        self.path = path
        self.stage = "-"
        self.t0 = time.time()
        os.makedirs(f"{path}/logs", exist_ok=True)

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:.0f}s {self.stage}] {message}"
        print(line, flush=True)
        with open(f"{self.path}/logs/{self.stage}.log", "a") as f:
            f.write(line + "\n")

    def load_json(self, name: str, default=None):
        p = f"{self.path}/{name}"
        return json.load(open(p)) if os.path.exists(p) else default

    def dump_json(self, obj, name: str) -> None:
        """Atomic compact JSON write (arrays via ``tolist``)."""
        tmp = f"{self.path}/{name}.tmp"
        json.dump(obj, open(tmp, "w"), default=to_json_value)
        os.replace(tmp, f"{self.path}/{name}")

    def check(self, name: str, ok: bool, value="", hard: bool = False) -> None:
        """Record a validity check in ``checks.json``; ``hard`` failures stop the stage."""
        checks = self.load_json("checks.json", {})
        checks[name] = {"ok": bool(ok), "value": value, "stage": self.stage}
        self.dump_json(checks, "checks.json")
        self.log(f"CHECK {name} {'OK' if ok else 'FAIL'} {str(value)[:300]}")
        if hard and not ok:
            raise RuntimeError(f"check {name} failed: {str(value)[:200]}")

    def status(self, stage: str, state: str, reason: str = "") -> None:
        line = f"{stage} {state} {time.strftime('%Y-%m-%d %H:%M:%S')} {reason}".strip()
        with open(f"{self.path}/STATUS.txt", "a") as f:
            f.write(line + "\n")
        print("STATUS", line, flush=True)

    def record_peak_vram(self, key: str) -> None:
        """Peak allocated GPU memory (GB) since the last reset, saved in ``vram.json``."""
        import torch

        if torch.cuda.is_available():
            peaks = self.load_json("vram.json", {})
            peaks[key] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            self.dump_json(peaks, "vram.json")
            torch.cuda.reset_peak_memory_stats()

    def read_partial(self, name: str) -> list[dict]:
        p = f"{self.path}/{name}"
        return [json.loads(line) for line in open(p)] if os.path.exists(p) else []

    def append_partial(self, name: str, record: dict) -> None:
        with open(f"{self.path}/{name}", "a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def done(self, stage: str) -> bool:
        return os.path.exists(f"{self.path}/{stage}.done")

    def mark_done(self, stage: str, seconds: float) -> None:
        open(f"{self.path}/{stage}.done", "w").write(f"{seconds:.0f}s\n")
        self.status(stage, "DONE", f"{seconds:.0f}s")


def nvidia_smi(query: str) -> str:
    """One ``nvidia-smi --query-gpu`` value (or the error text)."""
    try:
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except Exception as e:
        return f"nvidia-smi failed: {e}"
