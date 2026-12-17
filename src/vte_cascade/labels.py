"""Fixed strings that are part of the saved results and registration records.

The three studies were registered and run under working labels; ``docs/HISTORY.md`` maps them to the study names.
Some of these labels are inside the saved files: JSON keys, Markdown headings, verdict names, paths of inputs as they
were given, and run-folder names. The code writes and reads such strings unchanged, so that every saved file is
reproduced byte for byte. The ones that are paths or folder names are collected here.
"""

PREREGISTRATION = "preregistration"
SPEC_STUDY2 = f"{PREREGISTRATION}/v8_1/SPEC.md"  # one SPEC registered Study 1 round 2 and Study 2
SPEC_STUDY3 = f"{PREREGISTRATION}/v8_2/SPEC.md"
SPEC_STUDY1_ROUND1 = f"{PREREGISTRATION}/v7/SPEC.md"
DEVIATIONS_STUDY1_ROUND1 = f"{PREREGISTRATION}/v7/SPEC_DEVIATIONS.md"

# run folders as the saved files name them (relative layout of the original runs) -> folder in runs/
RUN_FOLDERS = {
    "v7/out": "study1/round1",
    "v8_1/out_A": "study1/round2",
    "v8_1/out_C": "study2",
    "v8_2/out_code": "study3",
    "v8_2/out_automix": "automix",
    "v8_2/out_map": "market_map",
}
RUN_FOLDERS_INVERSE = {new: old for old, new in RUN_FOLDERS.items()}

# input paths recorded, as given, in saved results and prediction files
RECORDED_INPUTS = {
    "round1_results": "results/v7/results.json",  # results_A.json -> A-X
    "study2_results": "results/part_c/results_C.json",  # results_automix.json, predictions_code_apriori.json
}

# time zone of the analysis machine of Study 3 (STATUS.txt wall-clock times are compared with Unix times)
ANALYSIS_TZ = "<+0330>-3:30"

# documentation key of the Study 3 API config: name in configs/ -> name in the frozen run copy
FROZEN_CONFIG_KEYS = {"prices_study2": "prices_v8_1"}

# files written at run time by the research code (relative to the folder that holds the original run folders),
# compared with the reproduced results when VTE_ORIGINAL_DIR is set: reproduced path -> original path
_A, _C = "pilot_v8_1/run_3090/out_A", "pilot_v8_1/run_3090/out_C"
ORIGINAL_FILES = {
    "study1/round1/results.json": "pilot_v7/out/results.json",
    "study1/round2/results_A.json": f"{_A}/results_A.json",
    "study1/round2/figures/latency_accuracy_A.csv": f"{_A}/figures/latency_accuracy_A.csv",
    "study2/results_C.json": f"{_C}/results_C.json",
    "study2/DECISION.md": "pilot_v8_1/DECISION.md",
    "study2/figures/price_sweep.csv": f"{_C}/figures/price_sweep.csv",
    "study2/figures/regime_map.csv": f"{_C}/figures/regime_map.csv",
    **{
        f"study2/figures/pareto_L{i}_{d}.csv": f"{_C}/figures/pareto_L{i}_{d}.csv"
        for i in range(1, 6)
        for d in ("gsm8k", "math", "triviaqa")
    },
}
