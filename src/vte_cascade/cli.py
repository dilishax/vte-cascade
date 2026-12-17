"""Command line: ``vte <study> <stage> [options]``, one sub-command per stage of each study.

Studies: ``study1`` (local-gpu: latency on one GPU, round 1 Qwen pair and round 2 Llama pair), ``study2`` (api-cost:
GSM8K, MATH-500 and TriviaQA with five API models), ``study3`` (code-transfer: the regime model on code generation),
``automix`` (AutoMix self-verification on the Study 2 answers), ``market-map`` (share of listed API models where
the regime model says the cascade pays), ``deployment-feasibility`` (break-even volume, feasibility gate, fidelity,
and R3), and ``study4`` (prospective thinking-LLM regime gate verification, offline closeout, Phase A, and evaluation).
Further: ``paper`` (figures and tables from the saved results), ``frozen`` (hashes of the code that produced the
results) and ``reproduce`` (every analysis from the saved run outputs).

Run ``vte <study> --help`` for the stages and ``vte <study> <stage> --help`` for the options. GPU stages need one
24 GB GPU; API stages need ``OPENROUTER_API_KEY``; every other stage runs on a CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .labels import DEVIATIONS_STUDY1_ROUND1, PREREGISTRATION, SPEC_STUDY2, SPEC_STUDY3
from .logging_utils import configure_logging, stage_timer

CONFIG_STUDY1_T4 = "configs/study1/t4_reference.json"
CONFIG_STUDY2_API = "configs/study2/api.json"
CONFIG_STUDY3_API = "configs/study3/api.json"
STUDY2_RESULTS = "results/study2/results_C.json"
DTYPES = ["float16", "bfloat16", "float32"]


# ---------------------------------------------------------------- study 1 (local-gpu)
def study1_gpu(a: argparse.Namespace) -> None:
    if a.round == 1:
        from .local_gpu.round1 import Round1Config as Config, main
    else:
        from .local_gpu.round2 import Round2Config as Config, main
    kwargs = {k: getattr(a, k) for k in ("small", "large", "max_new_tokens") if getattr(a, k) is not None}
    main(
        Config(
            out_dir=a.out,
            smoke=a.smoke,
            device=a.device,
            dtype=a.dtype,
            **{("small_model" if k == "small" else "large_model" if k == "large" else k): v for k, v in kwargs.items()},
        )
    )


def study1_analyze(a: argparse.Namespace) -> None:
    from .local_gpu.smoke import smoke_check

    if a.round == 1:
        from .local_gpu.analysis_round1 import analyze_round1

        result = analyze_round1(a.run, a.out, a.t4_reference, a.deviations)
        print(f"round 1 gate: {result['gate']['verdict']}")
        check = (f"{a.out or a.run}/results.json", ["S0", "S1", "S2", "S3", "S4"], ("C3", "C6"))
    else:
        from .core.stats import N_BOOTSTRAP
        from .local_gpu.analysis_round2 import analyze_round2

        result = analyze_round2(a.run, a.out, a.round1_results, a.spec, a.n_boot or N_BOOTSTRAP)
        print(f"H1-A {result['H1_A']['pass']}, H4-GPU {result['H4_GPU']['pass']}, INVALID {result['invalid_A']}")
        check = (f"{a.out or a.run}/results_A.json", ["A0", "A1", "A2", "A3", "A4", "A5"], ("C3", "C6", "C8"))
    if a.smoke_check:
        sys.exit(0 if smoke_check(a.run, *check) else 1)


# ---------------------------------------------------------------- study 2 (api-cost)
def study2_local(a: argparse.Namespace) -> None:
    from .api_cost.local_stage import SMALL_MODEL, ApiCostLocalConfig, main, smoke_check

    datasets = a.datasets.split(",")
    if a.smoke_check:
        sys.exit(0 if smoke_check(a.out, datasets) else 1)
    model = a.model or SMALL_MODEL
    main(
        ApiCostLocalConfig(out_dir=a.out, smoke=a.smoke, model=model, device=a.device, dtype=a.dtype, datasets=datasets)
    )


def study2_api(a: argparse.Namespace) -> None:
    from .api_cost import api_stages

    if a.stage == "api-smoke":
        os.makedirs(a.out, exist_ok=True)
        api_stages.smoke(a.out, a.smoke_out, a.config, a.models_only)
    elif a.stage == "api-devcal":
        api_stages.devcal(a.out, a.config, a.repeat_n)
    elif a.stage == "api-test":
        api_stages.test(a.out)
    else:
        api_stages.l5(a.out, a.repeat_n)


def study2_analyze(a: argparse.Namespace) -> None:
    from .api_cost.analysis import analyze_api_cost
    from .core.stats import N_BOOTSTRAP

    result = analyze_api_cost(a.run, a.out, a.round2_results, a.spec, a.n_boot or N_BOOTSTRAP)
    print(
        f"H1-C {result['H1_C']['pass']}, H3a {result['H3a']['pass']}, H3b {result['H3b']['pass']}, INVALID"
        f" {result['invalid_C']}"
    )


def study2_decide(a: argparse.Namespace) -> None:
    from .api_cost.verdict import write_decision

    results_a = json.load(open(f"{a.round2_results}/results_A.json"))
    results_c = json.load(open(f"{a.results}/results_C.json"))
    print("Verdict:", write_decision(a.out, results_a, results_c, a.round2_run, a.run))


# ---------------------------------------------------------------- study 3 (code-transfer)
def study3_local(a: argparse.Namespace) -> None:
    from .code_transfer.local_stage import SMALL_MODEL, CodeLocalConfig, main, smoke_check
    from .registration.freeze import freeze_spec

    if a.smoke_check:
        sys.exit(0 if smoke_check(a.out) else 1)
    if not a.smoke and a.tasks_per_set is None and a.automix_extra is None:
        os.makedirs(a.out, exist_ok=True)
        freeze_spec(a.out, a.spec)
    main(
        CodeLocalConfig(
            out_dir=a.out,
            data_dir=a.data_dir,
            smoke=a.smoke,
            model=a.model or SMALL_MODEL,
            device=a.device,
            dtype=a.dtype,
            tasks_per_set=a.tasks_per_set,
            workers=a.workers,
            **({"automix_k_extra": a.automix_extra} if a.automix_extra is not None else {}),
        )
    )


def study3_relabel(a: argparse.Namespace) -> None:
    from .tasks.code.relabel import relabel_local

    relabel_local(a.out, a.workers)


def study3_rebuild_groundtruth(a: argparse.Namespace) -> None:
    import pickle

    from .tasks.code.data import load_tasks
    from .tasks.code.labels import canonical_check

    path = f"{a.run}/local/groundtruth.pkl"
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; nothing to do")
    record = json.load(open(f"{a.run}/k0/k0.json"))
    tasks = {t["task_id"]: t for t in load_tasks(f"{a.run}/k0")}
    ids = [t for s in ("dev", "cal", "test") for t in record["splits"][s]]
    gts = canonical_check([tasks[t] for t in ids], a.workers)
    failed = sorted(t for t, g in gts.items() if not g["ok"])
    with open(path, "wb") as f:
        pickle.dump({t: {"expected": g["expected"], "seconds": g["seconds"]} for t, g in gts.items() if g["ok"]}, f)
    print(f"wrote {path}: {len(ids) - len(failed)} tasks; canonical solutions failing on this machine: {failed}")


def study3_api(a: argparse.Namespace) -> None:
    from .code_transfer import api_stages

    if a.stage == "api-smoke":
        api_stages.smoke(a.out, a.smoke_out, a.config, a.study2_results, a.models_only)
    elif a.stage == "apriori":
        api_stages.write_apriori(a.out, a.study2_results, config_path=a.config)
    elif a.stage == "api-devcal":
        api_stages.devcal(a.out, a.config, a.repeat_n)
    else:
        api_stages.test(a.out, a.registration)


def study3_separation(a: argparse.Namespace) -> None:
    from .registration.separation import check_separation

    sys.exit(
        0 if check_separation(a.manifest, a.base, a.folders.split(","), a.runs_dir, a.out, a.skip_equivalence) else 1
    )


def study3_analyze(a: argparse.Namespace) -> None:
    from .code_transfer.analysis import analyze_code
    from .core.stats import N_BOOTSTRAP

    res = analyze_code(a.run, a.out, a.spec, a.separation, a.n_boot or N_BOOTSTRAP, a.workers)
    print(f"K-R {res['K-R']['status']}  K-G {'PASS' if res['K-G']['pass'] else 'FAIL'}  INVALID {res['invalid']}")


def study3_decide(a: argparse.Namespace) -> None:
    from .code_transfer.decision import write_decision

    print("VERDICT", write_decision(a.out, a.code, a.automix))


# ---------------------------------------------------------------- automix, market map
def automix_local(a: argparse.Namespace) -> None:
    from .automix.local_stage import SMALL_MODEL, AutomixLocalConfig, main, smoke_check

    datasets = a.datasets.split(",")
    if a.smoke_check:
        sys.exit(0 if smoke_check(a.out, datasets) else 1)
    if not a.study2_run:
        raise SystemExit("--study2-run is required (except with --smoke-check)")
    main(
        AutomixLocalConfig(
            out_dir=a.out,
            study2_dir=a.study2_run,
            smoke=a.smoke,
            model=a.model or SMALL_MODEL,
            device=a.device,
            dtype=a.dtype,
            datasets=datasets,
            questions_per_set=a.questions_per_set,
        )
    )


def automix_analyze(a: argparse.Namespace) -> None:
    from .automix.analysis import analyze_automix
    from .core.stats import N_BOOTSTRAP

    res = analyze_automix(a.study2_run, a.study2_results, a.samples, a.out, a.spec, a.n_boot or N_BOOTSTRAP)
    print(f"K-A {'PASS' if res['K-A']['pass'] else 'FAIL'}: V5 > P10 in {res['K-A']['V5_wins']} of {res['K-A']['n']}")


def market_map_snapshot(a: argparse.Namespace) -> None:
    from .market_map.analysis import take_snapshot

    print("snapshot saved:", take_snapshot(a.out))


def market_map_analyze(a: argparse.Namespace) -> None:
    from .market_map.analysis import build_map, task_profiles

    study2 = a.study2_run
    profiles = task_profiles([f"{study2}/predictions_C.json", f"{study2}/predictions_C_L5.json"], a.code_predictions)
    res = build_map(a.snapshot, profiles, a.study2_results, f"{study2}/config_C.json", a.out)
    print(
        f"kept {res['n_kept']} models; share pays (L1): "
        + ", ".join(f"{t} {v['share_pays_L1']:.3f}" for t, v in res["tasks"].items() if v["share_pays_L1"] is not None)
    )


# ---------------------------------------------------------------- paper, frozen code, reproduce
def paper_figures(a: argparse.Namespace) -> None:
    from .paper.figures import make_figures

    results_a = json.load(open(f"{a.results}/study1/round2/results_A.json"))
    results_c = json.load(open(f"{a.results}/study2/results_C.json"))
    print("figures:", make_figures(results_a, results_c, f"{a.out}/study2/figures", f"{a.out}/study1/figures"))


def paper_tables(a: argparse.Namespace) -> None:
    from .paper.tables import export_tables

    print("tables:", export_tables(a.results, a.out))


def frozen_verify(a: argparse.Namespace) -> None:
    from .registration.frozen import verify_all

    sys.exit(0 if verify_all(a.frozen, a.preregistration, a.results) else 1)


def reproduce(a: argparse.Namespace) -> None:
    from .reproduce import reproduce_all

    reproduce_all(a.runs, a.out)


# ---------------------------------------------------------------- parser
def gpu_options(p: argparse.ArgumentParser, smoke_help: str) -> None:
    p.add_argument("--out", required=True, help="run folder (created; resumed if it exists)")
    p.add_argument("--smoke", action="store_true", help=smoke_help)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=DTYPES)


# ---------------------------------------------------------------- advisor revision
ADVISOR_SETTINGS = "configs/advisor-revision/settings.json"


def advisor_common(a: argparse.Namespace) -> tuple[dict, str]:
    from .deployment_feasibility.settings import load_settings

    settings = load_settings(getattr(a, "settings", None) or ADVISOR_SETTINGS)
    return settings, a.out


def advisor_audit(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_audit

    settings, out = advisor_common(a)
    res = stage_audit(a.runs, out, settings)
    print(f"audit: {len(res['artifacts'])} artifacts, cost unit {res['cost_unit']}")


def advisor_economics(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_economics

    settings, out = advisor_common(a)
    res = stage_economics(a.runs, out, settings)
    print(
        f"economics: {len(res['local'])} local settings, {len(res['api'])} API settings; "
        f"PDF example N* = {res['pdf_example']['break_even_volume']:.4f} "
        f"(first positive volume {res['pdf_example']['first_positive_volume']})"
    )


def advisor_regimes(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_regimes

    settings, out = advisor_common(a)
    res = stage_regimes(a.runs, out, settings)
    print(
        f"regimes: {len(res['api_dollar_regime'])} API settings, "
        f"{len(res['cross_tokenizer'])} cross-tokenizer settings"
    )


def advisor_gate(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_gate

    settings, out = advisor_common(a)
    res = stage_gate(a.runs, out, settings)
    print(f"gate: {len(res['rows'])} pilots of {res['n0']} questions")


def advisor_fidelity(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_fidelity

    settings, out = advisor_common(a)
    res = stage_fidelity(a.runs, out, settings)
    print(f"fidelity: {len(res['rows'])} settings, {len(res['shifts'])} shift cells")


def advisor_predict(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_predict

    settings, out = advisor_common(a)
    res = stage_predict(a.runs, out, settings, a.run_dir)
    print(f"prediction file {res['path']} sha256 {res['sha256']}")


def advisor_evaluate(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_evaluate

    settings, out = advisor_common(a)
    res = stage_evaluate(a.runs, out, settings, a.run_dir)
    print(f"evaluation: {len(res['rows'])} profiles, MAE {res['mae_percentage_points']:.3f} pp")


def advisor_report(a: argparse.Namespace) -> None:
    from .deployment_feasibility.analysis import stage_report

    settings, out = advisor_common(a)
    parts = stage_report(a.runs, out, settings)
    print(f"report: {sorted(k for k, v in parts.items() if v)}")


def advisor_live_latency(a: argparse.Namespace) -> None:
    from .deployment_feasibility.live_latency import run

    print(json.dumps(run(a.study2_run, a.out), indent=2, allow_nan=False))


def advisor_prospective_preflight(a: argparse.Namespace) -> None:
    from .deployment_feasibility.prospective import preflight

    result = preflight(a.runs)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["ready"]:
        raise SystemExit("R3 blocked: the frozen sample includes previously used questions.")


# ---------------------------------------------------------------- study 4 (prospective thinking-LLM gate)
def study4_verify_locks(a: argparse.Namespace) -> None:
    from .study4.cli_ops import format_lock_table, verify_locks

    ok, rows = verify_locks(Path(a.run), Path(a.results), Path(a.spec), Path(a.teachers))
    print(format_lock_table(rows))
    if not ok:
        sys.exit(1)


def study4_closeout(a: argparse.Namespace) -> None:
    from .study4.cli_ops import run_closeout

    res = run_closeout(
        run=Path(a.run),
        out=Path(a.out),
        frozen_eval=Path(a.frozen_eval),
        compare_frozen=Path(a.compare_frozen) if a.compare_frozen else None,
    )
    print(json.dumps(res, indent=2))


def study4_phase_a(a: argparse.Namespace) -> None:
    from .study4.cli_ops import run_phase_a

    res = run_phase_a(out=Path(a.out), a1_only=a.a1_only)
    print(json.dumps(res, indent=2))


def study4_evaluate(a: argparse.Namespace) -> None:
    from .study4.cli_ops import run_evaluate

    res = run_evaluate(
        run=Path(a.run),
        out=Path(a.out),
        compare_frozen=Path(a.compare_frozen) if a.compare_frozen else None,
    )
    print(json.dumps(res, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vte", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="enable debug-level terminal logging on stderr")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="suppress info-level terminal logging on stderr")
    studies = parser.add_subparsers(dest="study", required=True)

    def stage(group, name: str, handler, help_text: str) -> argparse.ArgumentParser:
        p = group.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(handler=handler, stage=name)
        return p

    # study 1
    s1 = studies.add_parser("study1", help="local-gpu: latency on one GPU (rounds 1 and 2)").add_subparsers(
        dest="stage", required=True
    )
    p = stage(s1, "gpu", study1_gpu, "GPU stages of one round (round 1: S0-S4; round 2: A0-A5). Resumable.")
    p.add_argument("--round", type=int, choices=[1, 2], required=True)
    gpu_options(p, "DEV/CAL/TEST 8/8/8, TIME 4")
    p.add_argument("--small", default=None, help="small model (default: the registered one)")
    p.add_argument("--large", default=None, help="large model (default: the registered one)")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p = stage(s1, "analyze", study1_analyze, "Analysis of one round from its run folder; --smoke-check after a smoke.")
    p.add_argument("--round", type=int, choices=[1, 2], required=True)
    p.add_argument("--run", required=True, help="run folder of the round")
    p.add_argument("--out", help="output folder (default: the run folder)")
    p.add_argument("--smoke-check", action="store_true", help="after the analysis, print SMOKE PASS / SMOKE FAIL")
    p.add_argument("--t4-reference", default=CONFIG_STUDY1_T4, help="round 1: earlier T4 gate values")
    p.add_argument("--deviations", default=DEVIATIONS_STUDY1_ROUND1, help="round 1: deviation log")
    p.add_argument("--round1-results", help="round 2: round-1 results.json for the cross-family table")
    p.add_argument("--spec", default=SPEC_STUDY2, help="round 2: registered SPEC (hash recorded)")
    p.add_argument("--n-boot", type=int, default=None, help="tests only")

    # study 2
    s2 = studies.add_parser("study2", help="api-cost: three tasks x five API models").add_subparsers(
        dest="stage", required=True
    )
    p = stage(s2, "local", study2_local, "Small model on GSM8K, MATH, TriviaQA (C1, GPU); the only TEST-loading stage.")
    gpu_options(p, "8 questions per set")
    p.add_argument("--smoke-check", action="store_true", help="check a finished smoke run")
    p.add_argument("--model", default=None)
    p.add_argument("--datasets", default="gsm8k,math,triviaqa")
    p = stage(s2, "api-smoke", study2_api, "Probe L1-L4 and the L5 candidates; writes models_resolved.json.")
    p.add_argument("--out", required=True)
    p.add_argument("--smoke-out", help="C1 smoke run folder (pipeline part)")
    p.add_argument("--config", default=CONFIG_STUDY2_API)
    p.add_argument("--models-only", action="store_true")
    p = stage(s2, "api-devcal", study2_api, "DEV/CAL calls of L1-L4, then predictions_C.json (written and hashed).")
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=CONFIG_STUDY2_API)
    p.add_argument("--repeat-n", type=int, default=100, help="DEV questions whose G call is repeated (check C9)")
    p = stage(s2, "api-test", study2_api, "TEST calls of L1-L4; refused without the hashed predictions_C.json.")
    p.add_argument("--out", required=True)
    p = stage(s2, "api-l5", study2_api, "L5 by the hash rule, its DEV/CAL, predictions_C_L5.json, then its TEST.")
    p.add_argument("--out", required=True)
    p.add_argument("--repeat-n", type=int, default=100)
    p = stage(s2, "analyze", study2_analyze, "Analysis of the Study 2 run folder (results_C.json / .md).")
    p.add_argument("--run", required=True)
    p.add_argument("--out", help="output folder (default: the run folder)")
    p.add_argument("--round2-results", help="folder with the Study 1 round-2 results_A.json (GPU point)")
    p.add_argument("--spec", default=SPEC_STUDY2)
    p.add_argument("--n-boot", type=int, default=None, help="tests only")
    p = stage(s2, "decide", study2_decide, "DECISION.md from the round-2 and Study 2 results (registered rules).")
    p.add_argument("--round2-results", required=True, help="folder with results_A.json")
    p.add_argument("--results", required=True, help="folder with results_C.json")
    p.add_argument("--round2-run", required=True, help="round-2 run folder (GPU hours)")
    p.add_argument("--run", required=True, help="Study 2 run folder (GPU hours)")
    p.add_argument("--out", default="DECISION.md")

    # study 3
    s3 = studies.add_parser("study3", help="code-transfer: the regime model on code generation").add_subparsers(
        dest="stage", required=True
    )
    p = stage(s3, "local", study3_local, "K0 + K1 (GPU): data, splits, small model, local scores. Resumable.")
    gpu_options(p, "6 tasks per set")
    p.add_argument("--smoke-check", action="store_true")
    p.add_argument("--data-dir", default="data/evalplus", help="EvalPlus release files (downloaded if missing)")
    p.add_argument("--spec", default=SPEC_STUDY3)
    p.add_argument("--model", default=None)
    p.add_argument("--tasks-per-set", type=int, default=None, help="tests only")
    p.add_argument("--automix-extra", type=int, default=None, help="tests only: extra AutoMix samples (default 24)")
    p.add_argument("--workers", type=int, default=None, help="sandbox processes (default: half the cores)")
    p = stage(s3, "relabel", study3_relabel, "Re-run canonical and small programs on the analysis machine (CPU).")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=None)
    p = stage(s3, "rebuild-groundtruth", study3_rebuild_groundtruth, "Rebuild <run>/local/groundtruth.pkl (CPU).")
    p.add_argument("--run", required=True, help="Study 3 run folder (contains k0/ and local/)")
    p.add_argument("--workers", type=int, default=None)
    for name, text in (
        ("api-smoke", "Probe L1, L2, L5; with GPU smoke outputs also a tiny pipeline (<= 60 calls)."),
        ("apriori", "Write and hash predictions_code_apriori.json (before any large-model call)."),
        ("api-devcal", "DEV/CAL calls, programs executed, predictions_code.json; then pauses for registration."),
        ("api-test", "TEST calls; refused unless both prediction files match and a registration is recorded."),
    ):
        p = stage(s3, name, study3_api, text)
        p.add_argument("--out", required=True)
        if name == "api-smoke":
            p.add_argument("--smoke-out", default=None, help="GPU smoke run folder (pipeline smoke)")
            p.add_argument("--models-only", action="store_true")
        if name in ("api-smoke", "apriori", "api-devcal"):
            p.add_argument("--config", default=CONFIG_STUDY3_API)
        if name in ("api-smoke", "apriori"):
            p.add_argument("--study2-results", default=STUDY2_RESULTS)
        if name == "api-devcal":
            p.add_argument("--repeat-n", type=int, default=50)
        if name == "api-test":
            p.add_argument("--registration", default=None, help="public registration reference of both files")
    p = stage(s3, "separation", study3_separation, "Check V7: read-only folders unchanged + earlier equivalence test.")
    p.add_argument("--manifest", required=True, help="SHA-256 manifest taken before the first change")
    p.add_argument("--base", required=True, help="folder that contains the read-only folders")
    p.add_argument("--folders", required=True, help="comma-separated read-only folders")
    p.add_argument("--runs-dir", required=True, help="saved run outputs (VTE_RUNS_DIR)")
    p.add_argument("--out", required=True)
    p.add_argument("--skip-equivalence", action="store_true", help="tests only")
    p = stage(s3, "analyze", study3_analyze, "Analysis of the Study 3 run folder (results_code.json / .md).")
    p.add_argument("--run", required=True)
    p.add_argument("--out", default=None, help="output folder (default: the run folder)")
    p.add_argument("--spec", default=SPEC_STUDY3)
    p.add_argument("--separation", default=None, help="JSON written by the separation stage (check V7)")
    p.add_argument("--n-boot", type=int, default=None, help="tests only")
    p.add_argument("--workers", type=int, default=None)
    p = stage(s3, "decide", study3_decide, "DECISION.md from results_code.json and results_automix.json.")
    p.add_argument("--code", required=True)
    p.add_argument("--automix", default=None)
    p.add_argument("--out", required=True)

    # automix
    am = studies.add_parser("automix", help="AutoMix self-verification on the Study 2 answers").add_subparsers(
        dest="stage", required=True
    )
    p = stage(am, "local", automix_local, "AM1 (GPU): AutoMix samples on the saved Study 2 answers. Resumable.")
    gpu_options(p, "4 questions per set")
    p.add_argument("--study2-run", default=None, help="Study 2 run folder (small/ with the saved answers)")
    p.add_argument("--smoke-check", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--datasets", default="gsm8k,math,triviaqa")
    p.add_argument("--questions-per-set", type=int, default=None, help="tests only")
    p = stage(am, "analyze", automix_analyze, "AutoMix (P10) against V5 on the 15 Study 2 settings (K-A).")
    p.add_argument("--study2-run", required=True, help="Study 2 run folder (read only)")
    p.add_argument("--study2-results", default=STUDY2_RESULTS)
    p.add_argument("--samples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--spec", default=SPEC_STUDY3)
    p.add_argument("--n-boot", type=int, default=None, help="tests only")

    # market map
    mm = studies.add_parser("market-map", help="regime model over the listed API models").add_subparsers(
        dest="stage", required=True
    )
    p = stage(mm, "snapshot", market_map_snapshot, "Save the public OpenRouter model list (prices) with its date.")
    p.add_argument("--out", required=True)
    p = stage(mm, "analyze", market_map_analyze, "Map from a saved snapshot and the task profiles.")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--study2-run", required=True, help="Study 2 run folder (prediction files, config)")
    p.add_argument("--study2-results", default=STUDY2_RESULTS)
    p.add_argument("--code-predictions", default=None)
    p.add_argument("--out", required=True)

    # deployment feasibility / R3 (break-even volume, feasibility gate, fidelity, shift, prediction)
    df = studies.add_parser(
        "deployment-feasibility",
        help="deployment feasibility / R3: break-even volume and phase diagram, pre-deployment feasibility gate, "
        "teacher fidelity and distribution shift, predicted versus observed saving",
    ).add_subparsers(dest="stage", required=True)

    def advisor_stage(name, handler, help_text):
        p = stage(df, name, handler, help_text)
        p.add_argument("--runs", default="runs", help="saved run outputs (read only)")
        p.add_argument("--out", default="results/advisor-revision", help="results folder for deployment feasibility")
        p.add_argument("--settings", default=ADVISOR_SETTINGS, help="settings JSON for deployment feasibility")
        return p

    advisor_stage("audit", advisor_audit, "Inventory of the reused artifacts and the missing inputs.")
    advisor_stage("economics", advisor_economics, "Break-even volume and the phase diagram (local and API).")
    advisor_stage("regimes", advisor_regimes, "API-dollar replay and the cross-tokenizer regime.")
    advisor_stage("gate", advisor_gate, "Pre-deployment feasibility gate on an n0-question pilot.")
    advisor_stage("fidelity", advisor_fidelity, "Teacher fidelity, training-free verifier and shift.")
    p = advisor_stage("predict", advisor_predict, "Write the prediction file from DEV and CAL only.")
    p.add_argument("--run-dir", default="runs/advisor-revision", help="run folder for deployment feasibility")
    p = advisor_stage("evaluate", advisor_evaluate, "Measure on TEST, guarded by the prediction file hash.")
    p.add_argument("--run-dir", default="runs/advisor-revision", help="run folder for deployment feasibility")
    advisor_stage("report", advisor_report, "Collect the stage outputs into results/advisor-revision/all.json.")
    p = stage(df, "live-latency", advisor_live_latency, "R2: validate or run the paired Study 2 GSM8K latency check.")
    p.add_argument("--study2-run", default="runs/study2", help="saved Study 2 data (read only)")
    p.add_argument("--out", help="new private output folder for a live run; omit for an offline dry run")
    p = stage(df, "prospective-preflight", advisor_prospective_preflight, "R3: check prior exposure using saved IDs.")
    p.add_argument("--runs", default="runs", help="saved Study 1 and 2 outputs (read only)")

    # study 4
    s4 = studies.add_parser(
        "study4",
        help="prospective thinking-LLM gate: lock verification, offline closeout, Phase A, and evaluation",
    ).add_subparsers(dest="stage", required=True)
    p = stage(s4, "verify-locks", study4_verify_locks, "Verify Study 4 SHA-256 locks, hash chains, and .ots proofs.")
    p.add_argument("--run", default="runs/study4/gate", help="Study 4 gate run directory (read only)")
    p.add_argument("--results", default="results/study4/gate", help="frozen Study 4 gate results directory (read only)")
    p.add_argument("--spec", default="docs/study4/SPEC.md", help="frozen Study 4 SPEC path")
    p.add_argument("--teachers", default="configs/study4/teachers.json", help="frozen Study 4 teachers config")
    p = stage(s4, "closeout", study4_closeout, "Run Study 4 offline CPU closeout into a non-frozen --out directory.")
    p.add_argument("--run", default="runs/study4/gate", help="Study 4 gate run directory (read only)")
    p.add_argument(
        "--out",
        default="results_reproduced/study4/gate",
        help="output directory (default: results_reproduced/study4/gate; frozen results/study4/gate is refused)",
    )
    p.add_argument(
        "--frozen-eval",
        default="results/study4/gate/evaluation.json",
        help="frozen evaluation.json read by closeout (read only)",
    )
    p.add_argument(
        "--compare-frozen",
        default=None,
        help="optional frozen results/study4/gate directory to assert exact numeric equivalence",
    )
    p = stage(s4, "phase-a", study4_phase_a, "Run Study 4 offline Phase A diagnostics into --out.")
    p.add_argument(
        "--out",
        default="results_reproduced/study4/phaseA",
        help="output directory (default: results_reproduced/study4/phaseA; frozen results/study4/phaseA is refused)",
    )
    p.add_argument("--a1-only", action="store_true", help="re-run only A1 (LTT correlation) diagnostics")
    p = stage(s4, "evaluate", study4_evaluate, "Read-only offline gate evaluation into a separate --out directory.")
    p.add_argument("--run", default="runs/study4/gate", help="Study 4 gate run directory (read only)")
    p.add_argument(
        "--out",
        default="results_reproduced/study4/gate_eval",
        help="output directory (default: results_reproduced/study4/gate_eval; frozen results/study4/gate is refused)",
    )
    p.add_argument(
        "--compare-frozen",
        default=None,
        help="optional frozen results/study4/gate directory or evaluation.json to assert exact match",
    )

    # paper, frozen, reproduce
    pa = studies.add_parser("paper", help="figures and tables from the saved results").add_subparsers(
        dest="stage", required=True
    )
    p = stage(pa, "figures", paper_figures, "PNG/PDF figures of Studies 1 and 2.")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results")
    p = stage(pa, "tables", paper_tables, "Paper tables (CSV full precision + LaTeX) of every study.")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results")
    fr = studies.add_parser("frozen", help="code that produced the results").add_subparsers(dest="stage", required=True)
    p = stage(fr, "verify", frozen_verify, "Check every archive in frozen/ against its recorded hashes.")
    p.add_argument("--frozen", default="frozen")
    p.add_argument("--preregistration", default=PREREGISTRATION)
    p.add_argument("--results", default="results")
    p = studies.add_parser("reproduce", help="every analysis from the saved run outputs (CPU)")
    p.set_defaults(handler=reproduce, stage="all")
    p.add_argument("--runs", required=True, help="saved run outputs (folder with study1/, study2/, ...)")
    p.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # Emit INFO stage banners on interactive terminals, for all `study4` commands, or when `-v` is passed;
    # non-TTY legacy Study 1-3 invocations stay silent on stderr unless `-v` is requested.
    quiet = args.quiet or (not args.verbose and args.study != "study4" and not sys.stderr.isatty())
    configure_logging(verbose=args.verbose, quiet=quiet)
    stage_name = f"{args.study}.{args.stage}"
    fields = {k: getattr(args, k, None) for k in ("run", "runs", "out", "compare_frozen") if hasattr(args, k)}
    with stage_timer(stage_name, **fields):
        args.handler(args)


if __name__ == "__main__":
    main()
