"""Equivalence: every analysis re-run from the saved run outputs gives the saved results.

``vte_cascade.reproduce.reproduce_all`` re-runs the analyses of Study 1 (both rounds), Study 2, Study 3, AutoMix and
the market map, both decision files and the paper tables into a temporary folder (CPU, about 20 minutes). Every file
in ``results/`` (except the PNG / PDF images) is then compared with its reproduced version:

- JSON: every value exactly (NaN = NaN), except ``date`` and ``code_sha256``;
- Markdown, including both DECISION.md files: every line, after the date and the code hash (full or its first 16
  hex digits) of the saved and of the new file are replaced by placeholders; nothing else may differ;
- CSV and LaTeX tables: byte for byte.

Where a registered SPEC is withheld (anonymous copy), its SHA-256 cannot be recomputed and is masked as well. The
results/ copies of Study 3, AutoMix and the market map must also equal the files saved in the run folders.
Optional: ``VTE_ORIGINAL_DIR`` = folder with the original run folders compares Studies 1 and 2 with the files written
at run time by the research code.

Needs ``VTE_RUNS_DIR`` (default ``runs/``) with ``study3/local/groundtruth.pkl`` (``vte study3 rebuild-groundtruth``).
Run with: pytest -m data tests/test_equivalence.py
"""

import filecmp
import glob
import json
import math
import os

import pytest

from vte_cascade import labels
from vte_cascade.core.formatting import code_sha256
from vte_cascade.providers.api_client import cached_records, call_key, model_dirname, request_body
from vte_cascade.reproduce import reproduce_all
from vte_cascade.tasks.answers import DATASETS

pytestmark = pytest.mark.data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = f"{ROOT}/results"
IGNORED_KEYS = {"date", "code_sha256"}
FILES = sorted(
    os.path.relpath(p, RESULTS)
    for p in glob.glob(f"{RESULTS}/**/*", recursive=True)
    if os.path.isfile(p) and not p.endswith((".png", ".pdf"))
    # the advisor revision has its own command group and its own outputs; it is checked by
    # tests/test_deployment_feasibility.py, not by the equivalence of the three studies
    and not os.path.relpath(p, RESULTS).startswith("advisor-revision/")
)
SPECS = {f"{ROOT}/{labels.SPEC_STUDY2}", f"{ROOT}/{labels.SPEC_STUDY3}"}
SAVED_COPIES = {  # results/ file -> file in the run folder
    **{f"study3/{n}": f"study3/{n}" for n in ("results_code.json", "results_code.md", "DECISION.md")},
    **{
        f"study3/figures/{os.path.basename(p)}": f"study3/figures/{os.path.basename(p)}"
        for p in glob.glob(f"{RESULTS}/study3/figures/*.csv")
    },
    **{f"automix/{n}": f"automix/{n}" for n in ("results_automix.json", "results_automix.md")},
    **{
        f"market_map/{n}": f"market_map/{n}"
        for n in ("results_map.json", "results_map.md", "map.csv", "figures/map_ratio_vs_r.csv")
    },
}


def runs_dir() -> str:
    runs = os.environ.get("VTE_RUNS_DIR", f"{ROOT}/runs")
    if not os.path.exists(f"{runs}/study3/local/groundtruth.pkl"):
        pytest.skip("set VTE_RUNS_DIR to the saved run outputs and rebuild study3/local/groundtruth.pkl")
    return runs


@pytest.fixture(scope="module")
def reproduced(tmp_path_factory):
    runs = runs_dir()
    out = str(tmp_path_factory.mktemp("reproduced"))
    reproduce_all(runs, out, ROOT)
    return out


def differences(new, old, path: str = "") -> list[tuple[str, str]]:
    """All paths where two JSON values differ (keys, lengths, types, values; NaN equals NaN)."""
    if path in IGNORED_KEYS or path.rsplit(".", 1)[-1] in IGNORED_KEYS:
        return []
    if isinstance(new, dict) and isinstance(old, dict):
        out = []
        for k in sorted(set(new) | set(old), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in new or k not in old:
                out.append((p, "missing in " + ("new" if k not in new else "old")))
            else:
                out += differences(new[k], old[k], p)
        return out
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [(path, f"length {len(new)} vs {len(old)}")]
        return [d for i, (x, y) in enumerate(zip(new, old)) for d in differences(x, y, f"{path}[{i}]")]
    if isinstance(new, float) and isinstance(old, float) and math.isnan(new) and math.isnan(old):
        return []
    if type(new) is not type(old) or new != old:
        return [(path, f"{new!r} vs {old!r}")]
    return []


def masks(name: str, new_dir: str) -> list[tuple[str, str]]:
    """(text, placeholder) pairs: dates and code hashes of the saved and the new results of this folder; SPEC hashes
    when the SPEC file is withheld."""
    folder = os.path.dirname(name)
    out = [(code_sha256(), "<code>")]
    for root in (RESULTS, new_dir):
        for path in glob.glob(f"{root}/{folder}/*.json") + glob.glob(f"{root}/*/*.json"):
            data = json.load(open(path))
            if isinstance(data, dict):
                out += [
                    (data[k], tag)
                    for k, tag in (("date", "<date>"), ("code_sha256", "<code>"))
                    if isinstance(data.get(k), str)
                ]
                if not all(os.path.exists(s) for s in SPECS) and isinstance(data.get("spec_sha256"), str):
                    out += [(data["spec_sha256"], "<spec>"), ("n/a", "<spec>")]
    out += [(text[:16], tag) for text, tag in out if len(text) == 64]
    return sorted(set(out), key=lambda m: -len(m[0]))


def masked_lines(path: str, pairs: list[tuple[str, str]]) -> list[str]:
    lines = open(path).read().splitlines()
    for text, tag in pairs:
        lines = [line.replace(text, tag) for line in lines]
    return lines


@pytest.mark.parametrize("name", FILES)
def test_file_reproduced(reproduced, name):
    new, old = f"{reproduced}/{name}", f"{RESULTS}/{name}"
    assert os.path.exists(new), f"{name} not written by the reproduction"
    if name.endswith(".json"):
        diff = differences(json.load(open(new)), json.load(open(old)))
        assert not diff, f"{len(diff)} differences: {diff[:10]}"
    elif name.endswith(".md"):
        pairs = masks(name, reproduced)
        a, b = masked_lines(new, pairs), masked_lines(old, pairs)
        assert a == b, [(x, y) for x, y in zip(a, b) if x != y][:5] or (len(a), len(b))
    else:
        assert filecmp.cmp(new, old, shallow=False)


def test_verdicts(reproduced):
    assert "## Verdict: CONTINUE" in open(f"{reproduced}/study2/DECISION.md").read()
    assert "## Verdict: **ADOPT-8.2**" in open(f"{reproduced}/study3/DECISION.md").read()


@pytest.mark.parametrize("name", sorted(SAVED_COPIES))
def test_results_copies_equal_run_folder_files(name):
    runs = runs_dir()
    assert filecmp.cmp(f"{RESULTS}/{name}", f"{runs}/{SAVED_COPIES[name]}", shallow=False)


def test_study2_api_requests_rebuilt_from_saved_outputs():
    """Every saved API request of Study 2 equals the body the code builds today from the saved small-model outputs."""
    run = f"{runs_dir()}/study2"
    resolved = json.load(open(f"{run}/models_resolved.json"))
    no_think = {m["id"]: m.get("no_think", False) for m in resolved["models"].values()}
    config = json.load(open(f"{run}/config_C.json"))
    n_checked = 0
    for folder in sorted(glob.glob(f"{run}/api/*")):
        for path in sorted(glob.glob(f"{folder}/*.jsonl")):
            records = cached_records(path)
            sample = next(iter(records.values()))
            if "request" not in sample:
                pytest.skip("archive without request bodies")
            dataset, split, call = os.path.basename(path)[:-6].split("_")
            model = sample["model"]
            rows = {json.loads(line)["qid"]: json.loads(line) for line in open(f"{run}/small/{dataset}_{split}.jsonl")}
            tag = config["prices"][model]["provider_tag"]
            for record in records.values():
                body = request_body(model, call[0], dataset, rows[record["qid"]], no_think.get(model, False))
                body["provider"] = {"order": [tag], "allow_fallbacks": False, "require_parameters": True}
                assert record["key"] == call_key(model, dataset, split, call, record["qid"])
                assert record["request"] == body, (path, record["key"])
                n_checked += 1
            assert os.path.basename(folder) == model_dirname(model) and dataset in DATASETS
    assert n_checked > 60000, n_checked


@pytest.mark.parametrize("name", sorted(labels.ORIGINAL_FILES))
def test_studies1_2_equal_files_written_at_run_time(reproduced, name):
    original_dir = os.environ.get("VTE_ORIGINAL_DIR")
    if not original_dir:
        pytest.skip("set VTE_ORIGINAL_DIR to the folder with the original run folders")
    new, old = f"{reproduced}/{name}", f"{original_dir}/{labels.ORIGINAL_FILES[name]}"
    if name.endswith(".json"):
        ignored = {"A-X.qwen_v7_source"} if name.endswith("results_A.json") else set()  # an absolute path there
        diff = [d for d in differences(json.load(open(new)), json.load(open(old))) if d[0] not in ignored]
        assert not diff, diff[:10]
    elif name.endswith(".md"):
        keep = [
            line for line in open(old).read().splitlines() if "code sha256" not in line and "# DECISION" not in line
        ]
        assert keep == [
            line for line in open(new).read().splitlines() if "code sha256" not in line and "# DECISION" not in line
        ]
    else:
        assert filecmp.cmp(new, old, shallow=False)
