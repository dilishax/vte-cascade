"""Markdown of the code-task results (``results_code.md``, layout of the Study 3 results template)."""

from __future__ import annotations

from ..automix.self_verify import K_CODE_SENSITIVITY, K_PRIMARY, MAX_NEW_TOKENS, STOP, TEMPERATURE
from ..core.formatting import ci, f3
from ..tasks.code.sandbox import GROUP_CAP_S, MEMORY_BYTES
from .methods import METHODS

AUTOMIX_SOURCE = (
    "https://github.com/automix-llm/automix commit 531af3ee3c4e4f4a53da1ffbc91dec4d6bb73781, "
    "colabs/Step2_SelfVerify.ipynb; arXiv 2310.12963v5 Appendix B"
)


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows
    ]


def header_lines(res: dict) -> list[str]:
    reg = res.get("registration") or {}
    pred = reg.get("predictions") or {}
    return [
        f"Date {res['date']} · code SHA-256 `{res['code_sha256']}` · SPEC.md SHA-256 `{res['spec_sha256']}`",
        "",
        f"SPEC registration: {(reg.get('spec') or 'missing').strip().replace(chr(10), '; ')}",
        f"Prediction-file registration: {pred.get('reference')} recorded {pred.get('recorded_at')}",
        "",
    ]


def render_code_markdown(res: dict, config: dict, k0: dict) -> str:
    """Markdown of the Study 3 results (results_code.md) from the results dictionary."""
    by = res["models"]
    L = ["# Results: code task (SPEC v8.2 Part CODE)", ""] + header_lines(res)
    kr, kg, ks = res["K-R"], res["K-G"], res["K-S"]
    L += ["## 1. Hypotheses", ""]
    L += table(
        ["hypothesis", "result", "numbers"],
        [
            [
                "K-R regime (verdict)",
                kr["status"],
                f"scorable {kr['scorable']}, sign correct {kr['signs_correct']},"
                f" |pred-obs| <= 0.10 in {kr['n_close']} of 3",
            ],
            [
                "K-G guarantee (verdict)",
                "PASS" if kg["pass"] else "FAIL",
                f"{kg['n_ok']} of {kg['n_expected']} cells <= 0.13 (cells present {kg['n_cells']}),"
                f" max {f3(kg['max'])}",
            ],
            ["K-R0 a-priori (report)", "-", ", ".join(f"{k}: {v}" for k, v in res["K-R0"].items())],
            [
                "K-S signal (report)",
                "PASS" if ks["pass"] else "FAIL",
                f"point > 0 in {ks['point_gt0']} of 3, CI > 0 in {ks['ci_gt0']} of 3",
            ],
        ],
    )
    L += ["", "## 2. Setup and checks", ""]
    files = k0["files"]
    L += [
        "- Data: "
        + "; ".join(f"{s} {f['version']} sha256 `{f['sha256']}`" for s, f in files.items())
        + f"; evalplus {k0.get('evalplus')}",
        f"- Pool {k0.get('n_tasks')} tasks; excluded {len(k0['excluded'])}: "
        + (", ".join(f"{t} ({r})" for t, r in k0["excluded"].items()) or "none"),
        f"- Splits {k0['check_V1_data']['sizes']}",
        f"- Prices verified on {config.get('prices_verified_on')}; RENT_USD_PER_HOUR {config.get('RENT_USD_PER_HOUR')};"
        f" MAX_USD {config.get('MAX_USD')}",
    ]
    rows = []
    for role, v in by.items():
        p = config["prices"][v["model"]]
        rows.append(
            [role, v["model"], p.get("provider_tag"), p.get("quantization"), p["in"], p["out"], f3(p["out"] / p["in"])]
        )
    L += [""] + table(["model", "id", "endpoint", "quantisation", "USD/1M in", "USD/1M out", "r"], rows)
    net = res["checks"]["V2 execution"]["value"].get("network_block")
    L += [
        "",
        f"- Sandbox: separate process per (program, input group), own temporary folder, address space "
        f"{MEMORY_BYTES // 2**30} GB, EvalPlus reliability guard, per-input limit max(1, 4 x canonical seconds), "
        f"group cap min({GROUP_CAP_S:.0f}, sum) + 2 s (SPEC_DEVIATIONS D3); network: {net}",
        f"- AutoMix (P10): {AUTOMIX_SOURCE}; k = {K_PRIMARY} (sensitivity k = {K_CODE_SENSITIVITY}), temperature "
        f"{TEMPERATURE}, stop {STOP!r}, max {MAX_NEW_TOKENS} new tokens (SPEC_DEVIATIONS D1, D2)",
        "",
    ]
    L += table(
        ["check", "ok", "value"],
        [[k, "yes" if c["ok"] else "**FAIL**", _short(c["value"])] for k, c in res["checks"].items()],
    )
    d4 = res["checks"].get("D4 server vs this machine, small programs (report)", {}).get("value")
    if isinstance(d4, dict):
        L += ["", "Small programs re-run on the analysis machine (SPEC_DEVIATIONS D4, report only):", ""]
        L += table(
            ["set", "re-run", "digest differs from server", "Z differs from server", "dropped (canonical fails here)"],
            [
                [
                    s,
                    v["n_relabelled"],
                    v["n_digest_differs"],
                    v["n_Z_differs"],
                    ", ".join(v["dropped_canonical_fails_here"]) or "none",
                ]
                for s, v in d4.items()
            ],
        )
    L += ["", f"INVALID: {res['invalid']} {res['failed_checks']}", "", "## 3. Descriptives (K-D)", ""]
    rows = []
    for role, v in by.items():
        for split, d in v["K-D"].items():
            rows.append(
                [
                    role,
                    split,
                    d["n"],
                    f3(d["pass1_small"]),
                    f3(d["pass1_large"]),
                    f3(d["P(D=0)"]),
                    f"{f3(d['trunc_small'])}/{f3(d['trunc_large'])}",
                    f"{f3(d['none_small'])}/{f3(d['none_large'])}",
                    f"{d['tokens']['G_in']:.0f}/{d['tokens']['G_out']:.0f}/{d['tokens']['V_in']:.0f}",
                    " ".join(f"{k} {x:.2f}" for k, x in d["local_s_per_task"].items()),
                    f"G {d['latency_s']['G']['median']:.1f}/{d['latency_s']['G']['p90']:.1f} V "
                    f"{d['latency_s']['V']['median']:.1f}/{d['latency_s']['V']['p90']:.1f}",
                    f3(d["v4_share"]),
                    f3(d["visible_coverage"]),
                    f"{d['cap_hit_small']}/{d['cap_hit_large']}",
                ]
            )
    L += table(
        [
            "model",
            "set",
            "n",
            "pass@1 s",
            "pass@1 l",
            "P(D=0)",
            "trunc s/l",
            "None s/l",
            "tokens G in/out, V in",
            "local s/task",
            "latency median/p90 (s)",
            "V4",
            "visible cov.",
            "cap hits s/l",
        ],
        rows,
    )
    L += ["", "## 4. Signal (K-S), TEST", ""]
    scores = list(next(iter(by.values()))["K-S"]["auroc"])
    L += table(
        ["model"] + [f"AUROC {m}" for m in scores],
        [[role] + [ci(v["K-S"]["auroc"][m]) for m in scores] for role, v in by.items()],
    )
    L += [""] + table(
        ["model", "V5 - best small-only", "V5 - P9", "V5 - P10", "P11 - P9", "P8 - P5"],
        [
            [role] + [ci(v["K-S"][k]) for k in ("V5-best_small_only", "V5-P9", "V5-P10", "P11-P9", "P8-P5")]
            for role, v in by.items()
        ],
    )
    L += [""] + table(
        ["model", "oracle accept"] + [f"{m} accept (ratio)" for m in scores],
        [
            [role, f3(v["K-S"]["oracle_accept"])]
            + [f"{f3(v['K-S']['accept'][m])} ({f3(v['K-S']['ratio_to_oracle'][m])})" for m in scores]
            for role, v in by.items()
        ],
    )
    L += ["", "## 5. Guarantee (K-G)", ""]
    rows = [
        [
            role,
            m,
            e,
            f3(x["t_hat"]) if x["t_hat"] is not None else "none",
            f3(x["accept"]),
            f3(x["risk"]),
            f3(x["acc"]),
            f"{x['drop_pt']:.1f}",
        ]
        for role, v in by.items()
        for m, per in v["K-G"]["at_t_hat"].items()
        for e, x in per.items()
    ]
    L += table(["model", "method", "eps", "t_hat", "TEST accept", "risk", "accuracy", "drop vs P1 (pt)"], rows)
    rows = [
        [role, m, c["eps"], c["n_cal"], c["n_cal_used"], f3(c["violation"]), f3(c["risk"]), f3(c["accept"])]
        for role, v in by.items()
        for m, cells in v["K-G"]["resplit"].items()
        for c in cells
    ]
    L += ["", "Re-split (1000 splits, rng 5000 + j):", ""]
    L += table(["model", "method", "eps", "n_cal", "used", "violation", "mean risk", "mean accept"], rows)
    L += ["", "## 6. Cost (K-$), TEST, eps = 0.05", ""]
    for role, v in by.items():
        L += [f"**{role}** ({v['model']})", ""]
        L += table(
            ["method", "USD/task", "ratio vs P1 [CI]", "ratio no local", "accuracy", "Pareto", "total USD"],
            [
                [
                    m,
                    f"{x['usd_per_task']:.6f}",
                    ci(x["ratio_vs_P1"]),
                    f3(x["ratio_vs_P1_no_local"]),
                    f3(x["acc"]),
                    "yes" if x["pareto"] else "",
                    f"{x['total_usd']:.4f}",
                ]
                for m, x in v["K-$"].items()
            ],
        )
        L += ["", "(P10_k32 = AutoMix with 32 samples, sensitivity row, not on the frontier.)", ""]
    L += ["## 7. Regime (K-R)", ""]
    rows = []
    for role, v in by.items():
        k = v["K-R"]
        rows.append(
            [
                role,
                f3(k["r"]),
                f3(k["apriori"]["pred_ratio_P2"]),
                k["apriori"]["pred_sign"],
                f3(k["a_cal_P2"]),
                f3(k["a_star_P2"]),
                f"{f3(k['methods']['P2']['kappa_pred'])}/{f3(k['methods']['P2']['kappa_obs'])}",
                f3(k["methods"]["P2"]["pred_ratio"]),
                f3(k["methods"]["P2"]["obs_ratio"]),
                f3(k["m"]),
                "yes" if k["sign_correct"] else "no",
                f"{k['pred_winner']}/{k['obs_winner']}",
                f3(k["break_even_r"]),
            ]
        )
    L += table(
        [
            "model",
            "r",
            "a-priori P2 ratio",
            "a-priori sign",
            "CAL a",
            "a*(r)",
            "kappa pred/obs",
            "pred P2 ratio",
            "obs P2 ratio",
            "m",
            "sign correct",
            "winner pred/obs",
            "break-even r",
        ],
        rows,
    )
    L += [""] + table(
        ["model", "method", "pred ratio", "obs ratio", "abs err", "a CAL", "a TEST"],
        [
            [role, m, f3(x["pred_ratio"]), f3(x["obs_ratio"]), f3(x["abs_err"]), f3(x["a_cal"]), f3(x["a_test"])]
            for role, v in by.items()
            for m, x in v["K-R"]["methods"].items()
        ],
    )
    L += ["", "A-priori inputs vs CAL values:", ""]
    L += table(
        ["model", "a0", "a TEST P2", "P", "P CAL", "L_l", "L_l CAL", "V_in", "V_in CAL"],
        [[role] + [f3(x) for x in v["K-R"]["apriori"]["inputs_vs_observed"].values()] for role, v in by.items()],
    )
    L += ["", "## 8. Rent sensitivity (report only)", ""]
    for rent in next(iter(by.values()))["K-$_rent_sens"]:
        L += table(
            [f"rent {rent} USD/h: model"] + [f"{m} ratio" for m in METHODS],
            [[role] + [f3(v["K-$_rent_sens"][rent][m]["ratio_vs_P1"][0]) for m in METHODS] for role, v in by.items()],
        )
        L += [""]
    spend = res["checks"]["V6 spend"]["value"]
    L += [
        "## 9. Spend and GPU time",
        "",
        f"- Spend: total {spend['total_usd']:.4f} USD of MAX_USD {spend['MAX_USD']}; per model "
        + ", ".join(f"{m} {x:.4f}" for m, x in spend["per_model_usd"].items()),
        f"- GPU hours (K1): {res['gpu_hours']['gpu_hours_total']:.2f}; per set "
        + ", ".join(f"{s} {h:.2f}" for s, h in res["gpu_hours"]["gpu_hours_per_set"].items()),
        "- Deviations: see SPEC_DEVIATIONS.md",
        "",
    ]
    return "\n".join(L)


def _short(value) -> str:
    text = str(value).replace("|", "/").replace("\n", " ")
    return text if len(text) <= 400 else text[:400] + " …"
