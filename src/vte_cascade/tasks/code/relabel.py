"""One execution environment for every label (SPEC_DEVIATIONS D4).

D compares exact output digests, so the canonical, small and large programs must run on one machine. After the GPU
stage, this step re-runs in the sandbox, on the machine of the API stages and the analysis:
- the canonical solutions of the pool (expected outputs and timings; the SPEC 3.1 exclusion rules again);
- the small greedy programs of DEV, CAL and TEST (Z and output digests).
D, Z and check V2a then use these results together with the large programs run on the same machine. The server
labels are kept; how many small-program digests and Z values differ between server and this machine is reported per
set (report only). Tasks whose canonical solution fails here are dropped from every set and listed.

Outputs in ``<out>/local/``: ``groundtruth.pkl``, ``canonical.json``, ``<set>_labels.jsonl``, ``relabel_report.json``.
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import sys
import time

from .labels import canonical_check, label_programs

LOCAL = "local"
SETS = ("dev", "cal", "test")


def local_path(out: str, name: str) -> str:
    return f"{out}/{LOCAL}/{name}"


def local_ready(out: str) -> bool:
    return os.path.exists(local_path(out, "relabel_report.json"))


def require_local(out: str) -> None:
    """Refuse (SystemExit) until the labels of this machine exist."""
    if not local_ready(out):
        raise SystemExit(
            f"REFUSED: {out}/{LOCAL}/relabel_report.json is missing. Run vte study3 relabel --out {out} "
            "on this machine first (canonical and small programs re-run here; SPEC_DEVIATIONS D4)."
        )


def local_labels(out: str, split: str) -> dict[str, dict] | None:
    path = local_path(out, f"{split}_labels.jsonl")
    if not os.path.exists(path):
        return None
    return {r["task_id"]: r for r in map(json.loads, open(path))}


def local_excluded(out: str) -> dict[str, str]:
    path = local_path(out, "canonical.json")
    return json.load(open(path))["excluded_here"] if os.path.exists(path) else {}


def relabel_local(out: str, workers: int | None = None) -> dict:
    """Re-run canonical and small greedy programs on this machine; write the files above. Resumable per step."""
    from ...code_transfer.local_stage import load_k0
    from ...code_transfer.setting import read_small

    os.makedirs(f"{out}/{LOCAL}", exist_ok=True)
    record, tasks, _ = load_k0(out, prefer_local=False)
    ids = [t for s in SETS for t in record["splits"][s]]
    if not os.path.exists(local_path(out, "canonical.json")):
        start = time.time()
        gts = canonical_check([tasks[t] for t in ids], workers)
        excluded = {t: g["reason"] for t, g in gts.items() if not g["ok"]}
        with open(local_path(out, "groundtruth.pkl.tmp"), "wb") as f:
            pickle.dump({t: {"expected": g["expected"], "seconds": g["seconds"]} for t, g in gts.items() if g["ok"]}, f)
        os.replace(local_path(out, "groundtruth.pkl.tmp"), local_path(out, "groundtruth.pkl"))
        info = {
            "machine": platform.node(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "n_tasks": len(ids),
            "excluded_here": excluded,
            "excluded_on_server_K0": record["excluded"],
            "seconds": time.time() - start,
        }
        json.dump(info, open(local_path(out, "canonical.json"), "w"), indent=1)
        print(f"canonical solutions re-run: {len(ids)} tasks, excluded here {sorted(excluded)}", flush=True)
    gts = pickle.load(open(local_path(out, "groundtruth.pkl"), "rb"))
    excluded = local_excluded(out)
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": platform.node(), "sets": {}}
    for split in SETS:
        rows, _ = read_small(out, split, "K-RELABEL", local=False)
        path = local_path(out, f"{split}_labels.jsonl")
        if not os.path.exists(path):
            keep = [r for r in rows if r["task_id"] not in excluded]
            labels = label_programs([r["program"] for r in keep], [tasks[r["task_id"]] for r in keep], gts, workers)
            with open(path + ".tmp", "w") as f:
                for r, label in zip(keep, labels):
                    f.write(json.dumps({"task_id": r["task_id"], "label": label, "Zs": bool(label["Z"])}) + "\n")
            os.replace(path + ".tmp", path)
        here = local_labels(out, split)
        both = [r for r in rows if r["task_id"] in here]
        digest_diff = [r["task_id"] for r in both if r["label"]["digest"] != here[r["task_id"]]["label"]["digest"]]
        z_diff = [r["task_id"] for r in both if bool(r["Zs"]) != here[r["task_id"]]["Zs"]]
        report["sets"][split] = {
            "n": len(rows),
            "n_relabelled": len(both),
            "dropped_canonical_fails_here": sorted(r["task_id"] for r in rows if r["task_id"] in excluded),
            "n_digest_differs": len(digest_diff),
            "n_Z_differs": len(z_diff),
            "digest_differs": digest_diff,
            "Z_differs": z_diff,
            "pass1_small_server": sum(bool(r["Zs"]) for r in both) / max(1, len(both)),
            "pass1_small_here": sum(here[r["task_id"]]["Zs"] for r in both) / max(1, len(both)),
        }
        s = report["sets"][split]
        print(
            f"  {split}: {s['n_relabelled']} small programs re-run; digests differ {s['n_digest_differs']},"
            f" Z differs {s['n_Z_differs']}, dropped {s['dropped_canonical_fails_here']}",
            flush=True,
        )
    json.dump(report, open(local_path(out, "relabel_report.json"), "w"), indent=1)
    with open(f"{out}/STATUS.txt", "a") as f:
        f.write(f"K-RELABEL DONE {report['time']} machine={report['machine']}\n")
    print("RELABEL DONE")
    return report
