"""Study 1 round 1 GPU stages S0-S4 (round-1 SPEC Section 8): Qwen2.5-0.5B -> Qwen2.5-7B, GSM8K-train splits.

Same primitives and stage structure as round 2 (:mod:`.round2`), with the round 1 rules: no V5 log-odds
(V5 = P(Yes) / (P(Yes) + P(No)) from a softmax by token id), only the VtE and small-only scorers,
the fixed 101-point LTT grid, 512 new tokens, no regime prediction file and no micro-benchmark.

Stages: S0 environment + Stage-0 benchmark, S1 checks on DEV, S2 DEV + CAL generation, features,
scorers, K*, S3 TEST batch-1 pipeline, S4 TIME latency of every method.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass

import numpy as np
import torch
import transformers

from ..core.ltt import EPSILONS, PRIMARY_EPSILON, ltt_threshold_fixed_grid
from ..core.scorers import fit_logistic_scorer, score_one
from ..core.verifier import small_features
from ..providers.local import models
from ..providers.local.decoding import greedy, rollback
from ..providers.local.generation import generate_batched
from ..providers.local.gpu_timing import timed
from ..providers.local.run_dir import nvidia_smi
from ..tasks import loaders as data
from ..tasks.gsm8k import extract_number, numbers_equal
from .round2 import (
    ALPHAS_DIFF,
    ALPHAS_V3,
    POOL_IDS_PATH,
    SD_BLOCK_SIZES,
    Round2Config,
    Round2Pipeline,
    all_finite,
    answers_match,
    first_difference,
    none_to_nan,
)

SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = 512
FULL_SIZES = dict(dev=300, cal=500, test=500, time=200, s0=20, s0_sd=10, s1=10, kdev=50, warm=3)
SMOKE_SIZES = dict(dev=8, cal=8, test=8, time=4, s0=4, s0_sd=3, s1=4, kdev=8, warm=3)


@dataclass
class Round1Config(Round2Config):
    """Settings of one round 1 run (defaults = the pre-registered round 1 full run)."""

    small_model: str = SMALL_MODEL
    large_model: str = LARGE_MODEL
    max_new_tokens: int = MAX_NEW_TOKENS

    def __post_init__(self):
        self.sizes = dict(SMOKE_SIZES if self.smoke else FULL_SIZES) | self.sizes


class Round1Pipeline(Round2Pipeline):
    """Round 1 run; reuses the round 2 pipeline with the round 1 prompts, features and stages."""

    title = "pilot v7"
    judge_top_k = None
    small_label = "0.5B"

    def load_models(self, dtype: str) -> None:
        self.dtype = dtype
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        self.run.log(f"loading {self.cfg.small_model} and {self.cfg.large_model} ({dtype}) on {self.cfg.device}")
        self.tok_small, self.mod_small = models.load_model(self.cfg.small_model, self.cfg.device, torch_dtype)
        self.tok_large, self.mod_large = models.load_model(
            self.cfg.large_model, self.cfg.device, torch_dtype, self.cfg.pad_vocab
        )
        self.decode.stop_ids = models.stop_ids_for((self.tok_small, self.mod_small), (self.tok_large, self.mod_large))
        self.tok = self.tok_small
        self.prompts = {k: [models.maths_prompt_ids(self.tok_small, q) for q in qs] for k, qs in self.questions.items()}
        self.judge = models.judge_suffix_ids(self.tok_large)
        self.yes = self.tok_large("Yes", add_special_tokens=False).input_ids[0]
        self.no = self.tok_large("No", add_special_tokens=False).input_ids[0]
        self.max_len = (
            max(len(p) for v in self.prompts.values() for p in v)
            + self.cfg.max_new_tokens
            + len(self.judge)
            + max(SD_BLOCK_SIZES)
            + 8
        )
        self.run.log(
            f"STOP ids {sorted(self.decode.stop_ids)}; judge ids {self.judge[:4]}..; Yes/No {self.yes}/{self.no}; "
            f"vocab S/L {self.mod_small.config.vocab_size}/{self.mod_large.config.vocab_size}; cache len {self.max_len}"
        )

    def environment(self) -> dict:
        cfg = self.cfg
        env = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "device": cfg.device,
            "small": cfg.small_model,
            "large": cfg.large_model,
            "maxnew": cfg.max_new_tokens,
            "smoke": cfg.smoke,
            "sizes": self.n,
            "attention": "sdpa",
            "pad_vocab_standin": cfg.pad_vocab,
        }
        if torch.cuda.is_available():
            env.update(
                gpu=torch.cuda.get_device_name(0),
                driver=nvidia_smi("driver_version"),
                clocks_start=nvidia_smi("clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.limit"),
                gpu_mem=nvidia_smi("memory.total,memory.used"),
                other_gpu_processes=nvidia_smi("count"),
            )
        try:
            from importlib.metadata import version

            for p in ("datasets", "scikit-learn", "scipy", "accelerate", "tokenizers", "huggingface_hub"):
                env[p] = version(p)
        except Exception as e:
            env["versions_error"] = str(e)
        return env

    # ------------------------------------------------------------ S1
    def stage_s1(self) -> None:
        """Checks before any CAL/TEST run: C6a data, C3 verifier alignment, C1/C2/C4 gross-bug guard."""
        splits = self.full_splits
        reference = json.load(open(POOL_IDS_PATH))
        c6 = {
            "train_rows": self.n_train,
            "dev_eq_reference_pool": splits["dev"] == reference,
            "disjoint": not (
                set(splits["dev"]) & set(splits["cal"])
                or set(splits["dev"]) & set(splits["test"])
                or set(splits["cal"]) & set(splits["test"])
            ),
            "sizes": [len(splits["dev"]), len(splits["cal"]), len(splits["test"])],
            "gold_parse_fail": sum(g is None for g in self.gold_all),
            "test_split_loaded": False,
            "loader": "vte.load_split asserts split != 'test'; the only call is split='train'",
        }
        self.run.dump_json(
            {
                "note": (
                    "GSM8K split 'test' is RESERVED for the final paper and was never loaded (vte.load_split asserts"
                    " split != 'test'). DEV/CAL/TEST are disjoint slices of default_rng(0).permutation(7473) of split"
                    " 'train'."
                ),
                "dev": [0, 300],
                "cal": [300, 800],
                "test": [800, 1300],
            },
            "reserved_note.json",
        )
        self.run.check(
            "C6a data (split, DEV==ref pool, disjoint, gold parse 100%)",
            c6["train_rows"] == data.GSM8K_TRAIN_ROWS
            and c6["dev_eq_reference_pool"]
            and c6["disjoint"]
            and c6["gold_parse_fail"] == 0,
            c6,
            hard=True,
        )
        records = []
        for i in range(self.n["s1"]):
            prompt = self.dev_prompt(i)
            m1, _, t1 = greedy(self.large_runner, prompt, self.decode)
            f_self = self.verify(prompt, m1, [0.0] * len(m1), t1)
            (m3, _), _ = self.spec(prompt, 5)
            (rb, _), info = self.vte(prompt, self.scorer_placeholder, None, 5, "R")  # forced reject
            small, _, _ = greedy(self.small_runner, prompt, self.decode)
            r = {
                "q": i,
                "v3_self": f_self["V"][2],
                "m3_eq": answers_match(self.answer(m3), self.answer(m1)),
                "rb_eq": answers_match(self.answer(rb), self.answer(m1)),
                "rb_tok_eq": rb == m1,
                "m": info["m"],
                "first_diff_small_M1": first_difference(small, m1),
                "len_M1": len(m1),
            }
            if i < 2:  # M4 / M5 forced reject and M7 / M8 smoke: must not crash
                (m4, _), _ = self.vte(prompt, self.scorer_placeholder, None, 5, "restart")
                (m5, _), _ = self.vte(prompt, self.scorer_placeholder, None, 5, "restart_sd")
                self.spec(prompt, 5, "v3", 0.3)
                self.spec(prompt, 5, "diff", 0.1)
                r.update(m4_eq_M1=m4 == m1, m5_eq_M3=m5 == m3)
            records.append(r)
            self.run.log(f"  S1 q{i}: {r}")
        v3 = float(np.mean([r["v3_self"] for r in records[:8]]))
        self.run.check(
            "C3 V3 on 7B own greedy answers >= 0.98",
            v3 >= 0.98,
            {"mean": v3, "values": [round(r["v3_self"], 4) for r in records[:8]]},
            hard=True,
        )
        c1, c2 = np.mean([r["m3_eq"] for r in records]), np.mean([r["rb_eq"] for r in records])
        c4 = np.mean([r["m"] == r["first_diff_small_M1"] for r in records])
        self.run.dump_json(records, "s1_checks.json")
        self.run.check(
            "S1 mini C1/C2/C4 (DEV, gross-bug guard >= 0.7)",
            c1 >= 0.7 and c2 >= 0.7 and c4 >= 0.7,
            {"C1": c1, "C2": c2, "C4": c4, "n": self.n["s1"]},
            hard=True,
        )

    # ------------------------------------------------------------ S2
    def feature_rows(self, split, small_out, large_out):
        rows = []
        for i, prompt in enumerate(self.prompts[split]):
            (answer, logprobs, trunc_s), (large_answer, _, trunc_l) = small_out[i], large_out[i]
            f = self.verify(prompt, answer, logprobs, trunc_s)
            s_feats, tf_logprobs, nobox_s = small_features(self.mod_small, self.tok, prompt, answer)
            v_tf = f["V"].copy()
            v_tf[3] = float((f["tl"] - tf_logprobs).mean()) if len(answer) else 0.0
            rows.append(
                dict(
                    ia=answer,
                    al=large_answer,
                    trunc_s=trunc_s,
                    trunc_l=trunc_l,
                    V=f["V"],
                    V_tf=v_tf,
                    S=s_feats,
                    m=f["m"],
                    nobox_v=f["nobox"],
                    nobox_s=nobox_s,
                )
            )
        return rows

    def save_split(self, split: str, rows: list[dict], extra: dict | None = None) -> dict:
        out = self.run.path
        gold = self.gold[split]
        small_texts = [self.text(r["ia"]) for r in rows]
        large_texts = [self.text(r["al"]) for r in rows]
        a_s = [extract_number(t) for t in small_texts]
        a_l = [extract_number(t) for t in large_texts]
        z_small = np.array([numbers_equal(a, g) for a, g in zip(a_s, gold)], float)
        z_large = np.array([numbers_equal(a, g) for a, g in zip(a_l, gold)], float)
        disagree = np.array([not numbers_equal(x, y) for x, y in zip(a_s, a_l)], float)
        y01 = ((z_small == 0) & (z_large == 1)).astype(float)
        v, s, v_tf = (np.array([r[k] for r in rows]) for k in ("V", "S", "V_tf"))
        if not (all_finite(v) and all_finite(s)):
            raise RuntimeError(
                f"non-finite features in {split} (fp16 NaN?) -> rerun with --dtype bfloat16 in a fresh out folder"
            )
        arrays = dict(
            ids=np.array(self.splits[split]),
            gold=np.array(gold, float),
            a_s=none_to_nan(a_s),
            a_l=none_to_nan(a_l),
            Zs=z_small,
            Zl=z_large,
            D=disagree,
            y01=y01,
            V=v,
            V_tf=v_tf,
            S=s,
            m=np.array([-1 if r["m"] is None else r["m"] for r in rows]),
            len_s=np.array([len(r["ia"]) for r in rows]),
            len_l=np.array([len(r["al"]) for r in rows]),
            trunc_s=np.array([r["trunc_s"] for r in rows]),
            trunc_l=np.array([r["trunc_l"] for r in rows]),
            nobox_v=np.array([r["nobox_v"] for r in rows]),
            nobox_s=np.array([r["nobox_s"] for r in rows]),
            **(extra or {}),
        )
        np.savez_compressed(f"{out}/raw_{split}.npz", **arrays)
        with open(f"{out}/texts_{split}.jsonl", "w") as f:
            for i, r in enumerate(rows):
                f.write(
                    json.dumps(
                        {
                            "id": self.splits[split][i],
                            "question": self.questions[split][i],
                            "gold": gold[i],
                            "small": small_texts[i],
                            "large": large_texts[i],
                            "a_s": a_s[i],
                            "a_l": a_l[i],
                            "small_ids": r["ia"],
                            "large_ids": r["al"],
                        }
                    )
                    + "\n"
                )
        self.run.log(
            f"{split}: acc small {z_small.mean():.3f} large {z_large.mean():.3f} P(D=0) {1 - disagree.mean():.3f}"
        )
        return arrays

    def stage_s2(self) -> None:
        """DEV + CAL generation and features, scorers on DEV, t_hat on CAL (fixed grid), K*."""
        prompts = self.prompts["dev"] + self.prompts["cal"]
        n_dev = len(self.prompts["dev"])
        bs = self.run.load_json("batch.json", {"small": 32, "large": 16})
        small_out, bs["small"] = generate_batched(
            self.tok_small, self.mod_small, prompts, bs["small"], self.decode, self.run.log
        )
        self.run.record_peak_vram("S2_gen_small")
        large_out, bs["large"] = generate_batched(
            self.tok_large, self.mod_large, prompts, bs["large"], self.decode, self.run.log
        )
        self.run.record_peak_vram("S2_gen_large")
        self.run.dump_json(bs, "batch.json")
        dev = self.save_split("dev", self.feature_rows("dev", small_out[:n_dev], large_out[:n_dev]))
        cal = self.save_split("cal", self.feature_rows("cal", small_out[n_dev:], large_out[n_dev:]))
        scorers = {
            "VtE": fit_logistic_scorer(dev["V"], 1 - dev["D"]),
            "Small": fit_logistic_scorer(dev["S"], 1 - dev["D"]),
        }
        scores_cal = np.array([score_one(v, scorers["VtE"]) for v in cal["V"]])
        thresholds = {str(e): ltt_threshold_fixed_grid(scores_cal, cal["D"], e) for e in EPSILONS}
        self.run.dump_json(
            {
                "scorers": scorers,
                "t_hat_cal_full": thresholds,
                "t_hat_deploy": thresholds[str(PRIMARY_EPSILON)],
                "n_cal": len(scores_cal),
            },
            "scorer.json",
        )
        self.run.log(f"scorer trained on DEV (n={n_dev}); t_hat on CAL (n={len(scores_cal)}): {thresholds}")
        dev_idx = list(range(min(self.n["kdev"], n_dev)))
        res = {"K": {}, "dev_idx": dev_idx}
        for k in SD_BLOCK_SIZES:
            for w in range(self.n["warm"]):
                self.spec(self.dev_prompt(w), k)
            runs = []
            for i in dev_idx:
                ((ids, tr), _), ms = timed(lambda: self.spec(self.dev_prompt(i), k), self.large_runner.dev)
                runs.append({"ms": ms, "ids": ids, "trunc": tr})
            res["K"][str(k)] = {"mean_ms": float(np.mean([r["ms"] for r in runs])), "runs": runs}
            self.run.log(f"  K={k}: mean {res['K'][str(k)]['mean_ms']:.0f} ms")
        res["K_star"] = int(min(SD_BLOCK_SIZES, key=lambda k: res["K"][str(k)]["mean_ms"]))
        for w in range(self.n["warm"]):
            greedy(self.large_runner, self.dev_prompt(w), self.decode)
        m1 = []
        for i in dev_idx:
            (ids, _, tr), ms = timed(
                lambda: greedy(self.large_runner, self.dev_prompt(i), self.decode), self.large_runner.dev
            )
            m1.append({"ms": ms, "ids": ids, "trunc": tr})
        res["M1"] = m1
        res["batched_7B"] = [large_out[i][0] for i in dev_idx]
        res["answers"] = {
            "M1": [self.answer(r["ids"]) for r in m1],
            "M3": [self.answer(r["ids"]) for r in res["K"][str(res["K_star"])]["runs"]],
            "batched_7B": [self.answer(large_out[i][0]) for i in dev_idx],
        }
        self.run.dump_json(res, "kstar.json")
        self.run.log(f"K* = {res['K_star']}")

    # ------------------------------------------------------------ S3
    def stage_s3(self) -> None:
        """TEST batch-1 pipeline: T_s, T_v, T_l, labels, features (small-only features untimed)."""
        scorers = self.run.load_json("scorer.json")["scorers"]
        part = "s3_partial.jsonl"
        done = {r["i"] for r in self.run.read_partial(part)}
        todo = [i for i in range(len(self.prompts["test"])) if i not in done]
        self.run.log(f"TEST: {len(done)} done, {len(todo)} to do")
        small_r, large_r = self.small_runner, self.large_runner
        if todo:
            for w in range(self.n["warm"]):
                answer, logprobs, tr = greedy(small_r, self.dev_prompt(w), self.decode)
                self.verify(self.dev_prompt(w), answer, logprobs, tr)
                greedy(large_r, self.dev_prompt(w), self.decode)
        for c, i in enumerate(todo):
            prompt = self.prompts["test"][i]
            c0 = small_r.counters()
            (answer, logprobs, trunc_s), t_small = timed(lambda: greedy(small_r, prompt, self.decode), small_r.dev)
            c_small = small_r.counters()
            l0 = large_r.counters()
            f, t_verify = timed(lambda: self.verify(prompt, answer, logprobs, trunc_s), large_r.dev)
            l1 = large_r.counters()
            (large_answer, _, trunc_l), t_large = timed(lambda: greedy(large_r, prompt, self.decode), large_r.dev)
            l2 = large_r.counters()
            s_feats, tf_logprobs, nobox_s = small_features(self.mod_small, self.tok, prompt, answer)  # untimed
            v_tf = f["V"].copy()
            v_tf[3] = float((f["tl"] - tf_logprobs).mean()) if len(answer) else 0.0
            self.run.append_partial(
                part,
                dict(
                    i=i,
                    ia=answer,
                    al=large_answer,
                    trunc_s=trunc_s,
                    trunc_l=trunc_l,
                    V=f["V"].tolist(),
                    V_tf=v_tf.tolist(),
                    S=s_feats.tolist(),
                    m=f["m"],
                    g_m=f["g_m"],
                    nobox_v=f["nobox"],
                    nobox_s=nobox_s,
                    T_s=t_small,
                    T_v=t_verify,
                    T_l=t_large,
                    s=score_one(f["V"], scorers["VtE"]),
                    cnt={
                        "s_fwd": c_small[0] - c0[0],
                        "s_tok": c_small[1] - c0[1],
                        "v_fwd": l1[0] - l0[0],
                        "v_tok": l1[1] - l0[1],
                        "l_fwd": l2[0] - l1[0],
                        "l_tok": l2[1] - l1[1],
                    },
                ),
            )
            if c % 10 == 0 or c == len(todo) - 1:
                self.run.log(
                    f"  TEST {i}: T_s {t_small:.0f} T_v {t_verify:.0f} T_l {t_large:.0f} ms, "
                    f"len {len(answer)}/{len(large_answer)}, m {f['m']}"
                )
        rows = sorted(self.run.read_partial(part), key=lambda r: r["i"])
        assert [r["i"] for r in rows] == list(range(len(self.prompts["test"])))
        for r in rows:
            r["V"], r["V_tf"], r["S"] = np.array(r["V"]), np.array(r["V_tf"]), np.array(r["S"])
        self.save_split(
            "test",
            rows,
            extra=dict(
                scores=np.array([r["s"] for r in rows]),
                g_m=np.array([-1 if r["g_m"] is None else r["g_m"] for r in rows]),
            ),
        )
        self.run.dump_json(
            {k: [r[k] for r in rows] for k in ("T_s", "T_v", "T_l", "cnt")}
            | {"note": "batch-1, shared primitives; T_v = 7B verifier forward + features + m; S-features untimed"},
            "timing_test.json",
        )

    # ------------------------------------------------------------ S4
    def stage_s4(self) -> None:
        """TIME (first N of TEST): M3, rollback path, M7 x4, M8 x4, end-to-end M6."""
        scorer_file = self.run.load_json("scorer.json")
        scorer, t_hat = scorer_file["scorers"]["VtE"], scorer_file["t_hat_deploy"]
        k = self.run.load_json("kstar.json")["K_star"]
        s3_rows = {r["i"]: r for r in self.run.read_partial("s3_partial.jsonl")}
        methods = (
            [("M3", None), ("RB", None)]
            + [("M7", a) for a in ALPHAS_V3]
            + [("M8", a) for a in ALPHAS_DIFF]
            + [("M6", None)]
        )
        part = "s4_partial.jsonl"
        n_time = self.n["time"]
        small_r, large_r = self.small_runner, self.large_runner

        def run_method(method, alpha, prompt):
            if method == "M3":
                return self.spec(prompt, k)
            if method == "M7":
                return self.spec(prompt, k, "v3", alpha)
            if method == "M8":
                return self.spec(prompt, k, "diff", alpha)
            return self.vte(prompt, scorer, t_hat, k, "R")  # M6

        for method, alpha in methods:
            key = method + (f"@{alpha}" if alpha is not None else "")
            done = {r["i"] for r in self.run.read_partial(part) if r["key"] == key}
            todo = [i for i in range(n_time) if i not in done]
            if not todo:
                continue
            self.run.log(f"{key}: {len(done)} done, {len(todo)} to do")
            for w in range(self.n["warm"]):
                if method == "RB":
                    answer, _, tr, f = self.front(self.dev_prompt(w))
                    rollback(large_r, small_r, self.dev_prompt(w), answer, tr, f, k, self.decode)
                else:
                    run_method(method, alpha, self.dev_prompt(w))
            for c, i in enumerate(todo):
                prompt = self.prompts["test"][i]
                rec = {"key": key, "i": i}
                if method == "RB":
                    f0 = small_r.counters(), large_r.counters()
                    answer, _, tr, f = self.front(prompt)
                    c0 = small_r.counters(), large_r.counters()
                    ((ids, ids_trunc), emitted), ms = timed(
                        lambda: rollback(large_r, small_r, prompt, answer, tr, f, k, self.decode), large_r.dev
                    )
                    rec.update(
                        m=f["m"],
                        m_s3=s3_rows[i]["m"],
                        ia_eq_s3=answer == s3_rows[i]["ia"],
                        len_ia=len(answer),
                        trunc_ia=tr,
                        front_cnt=[c0[0][0] - f0[0][0], c0[0][1] - f0[0][1], c0[1][0] - f0[1][0], c0[1][1] - f0[1][1]],
                    )
                else:
                    c0 = small_r.counters(), large_r.counters()
                    ((ids, ids_trunc), info), ms = timed(lambda: run_method(method, alpha, prompt), large_r.dev)
                    if method == "M6":
                        rec.update(accept=info["accept"], s=info["s"], m=info["m"])
                        emitted = info["emit"]
                    else:
                        emitted = info
                c1 = small_r.counters(), large_r.counters()
                rec.update(
                    ms=ms,
                    ids=ids,
                    trunc=ids_trunc,
                    answer=self.answer(ids),
                    emit=emitted,
                    cnt=[c1[0][0] - c0[0][0], c1[0][1] - c0[0][1], c1[1][0] - c0[1][0], c1[1][1] - c0[1][1]],
                )
                self.run.append_partial(part, rec)
                if c % 20 == 0 or c == len(todo) - 1:
                    self.run.log(f"  {key} q{i}: {ms:.0f} ms, {len(ids)} tok")
            self.run.record_peak_vram(f"S4_{key}")
        rows = self.run.read_partial(part)
        by_method = {}
        for method, alpha in methods:
            key = method + (f"@{alpha}" if alpha is not None else "")
            selected = sorted([r for r in rows if r["key"] == key], key=lambda r: r["i"])
            assert [r["i"] for r in selected] == list(range(n_time)), key
            by_method[key] = selected
        self.run.dump_json(
            {
                "K_star": k,
                "t_hat": t_hat,
                "n_time": n_time,
                "n_warmup": self.n["warm"],
                "methods": by_method,
                "note": (
                    "per question: ms, output ids, answer, cnt=[0.5B fwd, 0.5B tok, 7B fwd, 7B tok], emit=7B-emitted"
                    " tokens. RB = VtE-R rollback continuation from crop to end (front untimed, front_cnt). M4/M5"
                    " reject paths reuse T_l / T_sd from S3/M3 (+ cache crop)."
                ),
            },
            "timing_time.json",
        )

    def stages(self) -> list:
        return [
            ("S0", self.stage_a0),
            ("S1", self.stage_s1),
            ("S2", self.stage_s2),
            ("S3", self.stage_s3),
            ("S4", self.stage_s4),
        ]
