"""Round 2 GPU stages A0-A5 (Study 2 SPEC 4.8): Llama-3.2-1B -> Llama-3.1-8B on the GSM8K-train splits.

Resumable: a finished stage (``<stage>.done``) is skipped; A2 resumes per sub-step and A3/A4 per
question. A3 and A4 refuse to start unless ``predictions_A.json`` was written and hashed in A2.

Stages
------
A0  environment, Stage-0 benchmark, acceleration choice (StaticCache + CUDA graph if check C5 passes
    and it is faster)
A1  checks C3, C6a, C8 and a gross-bug guard for C1/C2/C4 on DEV
A2  DEV + CAL answers and all scores, DEV scorers, CAL thresholds, K*, regime prediction file
A3  TEST batch-1 pipeline (answers, features, all scores, per-component timings)
A4  TIME (first 200 TEST): M3, rollback path, M7 x4, M8 x4, end-to-end M6, SC-5 cost
A5  micro-benchmark
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import torch
import transformers

from ..core.ltt import EPSILONS, PRIMARY_EPSILON, ltt_threshold
from ..core.regime import gpu_regime_prediction
from ..core.scorers import (
    apply_pca_logistic_scorer,
    fit_logistic_scorer,
    fit_pca_logistic_scorer,
    round2_scores,
    score_one,
)
from ..core.verifier import prompt_hidden_mean, self_verify, small_features, verify
from ..providers.local import models
from ..providers.local.decoding import Runner, greedy, rollback, speculative, verify_small_answer, verify_then_escalate
from ..providers.local.generation import SC_SAMPLES, generate_batched, sample_seed
from ..providers.local.gpu_timing import MICRO_BLOCK_LENGTHS, MICRO_REPEATS, microbenchmark, ms_per_decode_step, timed
from ..providers.local.run_dir import RunDir, nvidia_smi
from ..registration.prediction_files import prediction_record, require_prediction_file, write_prediction_file
from ..tasks import loaders as data
from ..tasks.answers import short_answer_prompt
from ..tasks.gsm8k import extract_number, gsm8k_gold, numbers_equal

SMALL_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
LARGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MAX_NEW_TOKENS = 1024  # SPEC 4.2
FULL_SIZES = dict(dev=300, cal=500, test=500, time=200, s0=20, s0_sd=10, s1=10, kdev=50, warm=3, c8=20)
SMOKE_SIZES = dict(dev=8, cal=8, test=8, time=4, s0=4, s0_sd=3, s1=4, kdev=8, warm=3, c8=8)
SD_BLOCK_SIZES = [3, 5, 8]
ALPHAS_V3 = [0.1, 0.2, 0.3, 0.5]
ALPHAS_DIFF = [0.05, 0.1, 0.2, 0.3]
SHORT_MAX_NEW_TOKENS = 32  # SPEC 4.5: large short answer
INITIAL_BATCH = {"small": 32, "large": 16, "sc": 64, "short": 32}
POOL_IDS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tasks", "gsm8k_dev_pool_ids.json"
)
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
ACCELERATION_NAME = "StaticCache + CUDA graph single-token step (both models)"


@dataclass
class Round2Config:
    """Settings of one round 2 run (defaults = the pre-registered full run).

    ``sizes`` keys: dev, cal, test (questions), time (TIME questions), s0 / s0_sd (Stage-0 greedy /
    SD questions), s1 (A1 questions), kdev (DEV questions for K* and the regime timing), warm
    (warm-up questions), c8 (C8 questions).
    """

    out_dir: str
    smoke: bool = False
    small_model: str = SMALL_MODEL
    large_model: str = LARGE_MODEL
    device: str = "cuda:0"
    dtype: str = "float16"
    max_new_tokens: int = MAX_NEW_TOKENS
    sizes: dict = field(default_factory=dict)
    micro_repeats: int = MICRO_REPEATS
    micro_block_lengths: list = field(default_factory=lambda: list(MICRO_BLOCK_LENGTHS))
    pad_vocab: int = 0  # stand-in tests only: pad the large vocabulary to this size

    def __post_init__(self):
        self.sizes = dict(SMOKE_SIZES if self.smoke else FULL_SIZES) | self.sizes


class Round2Pipeline:
    """Holds models, prompts and runners across the stages of one round 2 run."""

    title = "pilot v8.1 Part A"
    judge_top_k: int | None = 20  # V5 log-odds from the top-20 judge tokens (None in round 1)
    small_label = "small"

    def __init__(self, cfg: Round2Config):
        self.cfg = cfg
        self.run = RunDir(cfg.out_dir)
        self.n = cfg.sizes
        self.decode = models.DecodeConfig(max_new_tokens=cfg.max_new_tokens)
        self.small_runner = None
        self.scorer_placeholder = {"mean": np.zeros(6), "scale": np.ones(6), "coef": np.zeros(6), "intercept": 0.0}

    # ------------------------------------------------------------ context
    def prepare_data(self) -> None:
        train = data.load_gsm8k_split("train")
        splits = data.gsm8k_train_splits()
        self.splits = {k: v[: self.n[k]] for k, v in splits.items()}
        self.full_splits = splits
        self.questions = {k: [train[i]["question"] for i in ids] for k, ids in self.splits.items()}
        self.gold = {k: [gsm8k_gold(train[i]["answer"]) for i in ids] for k, ids in self.splits.items()}
        self.gold_all = [gsm8k_gold(train[i]["answer"]) for k in ("dev", "cal", "test") for i in splits[k]]
        self.questions_100 = [train[i]["question"] for i in splits["dev"][:100]]
        self.n_train = len(train)

    def load_models(self, dtype: str) -> None:
        self.dtype = dtype
        torch_dtype = DTYPES[dtype]
        self.run.log(f"loading {self.cfg.small_model} and {self.cfg.large_model} ({dtype}) on {self.cfg.device}")
        self.tok_small, self.mod_small = models.load_model(self.cfg.small_model, self.cfg.device, torch_dtype)
        self.tok_large, self.mod_large = models.load_model(
            self.cfg.large_model, self.cfg.device, torch_dtype, self.cfg.pad_vocab
        )
        self.decode.stop_ids = models.stop_ids_for((self.tok_small, self.mod_small), (self.tok_large, self.mod_large))
        self.tok = self.tok_small
        # SPEC 4.1: equal vocabularies and identical encodings on 100 DEV prompts (rendered with the large template)
        assert (
            self.mod_small.config.vocab_size == self.mod_large.config.vocab_size or self.cfg.pad_vocab
        ), f"vocab sizes differ: {self.mod_small.config.vocab_size} vs {self.mod_large.config.vocab_size}"
        texts = [
            models.render_chat(self.tok_large, [{"role": "user", "content": q + models.MATH_SUFFIX}])
            for q in self.questions_100
        ]
        assert all(
            self.tok_small(t, add_special_tokens=False).input_ids
            == self.tok_large(t, add_special_tokens=False).input_ids
            for t in texts
        ), "small/large tokenizers encode DEV prompts differently"
        self.prompts = {k: [models.maths_prompt_ids(self.tok_large, q) for q in qs] for k, qs in self.questions.items()}
        self.short_prompts = {
            k: [models.user_prompt_ids(self.tok_large, short_answer_prompt("gsm8k", q)) for q in qs]
            for k, qs in self.questions.items()
        }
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
            f"STOP ids {sorted(self.decode.stop_ids)}; judge ids {self.judge[:6]}.. ({len(self.judge)}); Yes/No"
            f" {self.yes}/{self.no}; vocab S/L {self.mod_small.config.vocab_size}/{self.mod_large.config.vocab_size};"
            f" cache len {self.max_len}"
        )
        self.run.log("rendered prompt DEV[0]: " + repr(self.tok_large.decode(self.prompts["dev"][0])))
        self.run.log("judge suffix: " + repr(self.tok_large.decode(self.judge)))

    def make_runners(self, accelerated: bool) -> None:
        self.small_runner = Runner(self.mod_small, self.max_len, static=accelerated)
        self.large_runner = Runner(self.mod_large, self.max_len, static=accelerated)

    def dev_prompt(self, i: int) -> list[int]:
        return self.prompts["dev"][i]

    def text(self, ids) -> str:
        return self.tok.decode(ids)

    def answer(self, ids) -> float | None:
        return extract_number(self.text(ids))

    def sample_keys(self, split: str) -> list[str]:
        return [f"A:{split}:{i}" for i in self.splits[split]]

    def front(self, prompt):
        return verify_small_answer(
            self.small_runner,
            self.large_runner,
            self.tok,
            prompt,
            self.judge,
            self.yes,
            self.no,
            self.decode,
            self.judge_top_k,
        )

    def verify(self, prompt, answer, logprobs, truncated):
        return verify(
            self.large_runner,
            self.tok,
            prompt,
            answer,
            logprobs,
            truncated,
            self.judge,
            self.yes,
            self.no,
            self.judge_top_k,
        )

    def vte(self, prompt, scorer, t_hat, k, mode):
        return verify_then_escalate(
            self.small_runner,
            self.large_runner,
            self.tok,
            prompt,
            self.judge,
            self.yes,
            self.no,
            scorer,
            t_hat,
            k,
            self.decode,
            mode,
            self.judge_top_k,
        )

    def spec(self, prompt, k, rule="sd", alpha=0.0):
        return speculative(self.large_runner, self.small_runner, prompt, k, self.decode, rule, alpha)

    # ------------------------------------------------------------ A0
    def environment(self) -> dict:
        """Software / hardware description saved as env.json."""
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
            "hf_token_present": bool(os.environ.get("HF_TOKEN")),
            "date_string": models.LLAMA_DATE_STRING,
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

            for p in (
                "datasets",
                "scikit-learn",
                "scipy",
                "accelerate",
                "tokenizers",
                "huggingface_hub",
                "math-verify",
            ):
                env[p] = version(p)
        except Exception as e:
            env["versions_error"] = str(e)
        return env

    def stage_a0(self) -> None:
        """Environment, Stage-0 benchmark (eager vs accelerated) and the acceleration choice (C5)."""
        cfg = self.cfg
        env = self.environment()
        self.run.dump_json(env, "env.json")
        self.run.log(f"env {env}")
        dtype, nan_note = cfg.dtype, None
        while True:
            self.load_models(dtype)
            self.make_runners(False)
            st = {"dtype": dtype}
            ok = True
            for name, runner in (("small", self.small_runner), ("large", self.large_runner)):
                st[f"eager_ms_per_token_{name}"] = ms_per_decode_step(runner, self.dev_prompt(0))
            eager = {"M2": [], "M1": []}
            for i in range(self.n["s0"]):
                for method, runner in (("M2", self.small_runner), ("M1", self.large_runner)):
                    (ids, lp, tr), ms = timed(lambda: greedy(runner, self.dev_prompt(i), self.decode), runner.dev)
                    eager[method].append({"ids": ids, "ms": ms, "trunc": tr})
                    ok &= all_finite(lp)
                small = eager["M2"][i]
                f = self.verify(self.dev_prompt(i), small["ids"], [0.0] * len(small["ids"]), small["trunc"])
                ok &= all_finite(f["V"])
                self.run.log(
                    f"  {self.run.stage} eager q{i}: M2 {small['ms']:.0f} ms / {len(small['ids'])} tok, "
                    f"M1 {eager['M1'][i]['ms']:.0f} ms / {len(eager['M1'][i]['ids'])} tok"
                )
            if ok or dtype != "float16":
                break
            nan_note = "NaN/inf logits in float16 -> switched BOTH models to bfloat16 for ALL methods (SPEC 3)"
            self.run.log(nan_note)
            del self.mod_small, self.mod_large, self.small_runner, self.large_runner
            torch.cuda.empty_cache()
            dtype = "bfloat16"
        if not ok:
            raise RuntimeError(f"non-finite logits also in {dtype}")
        st.update(
            nan_note=nan_note,
            eager_outputs=eager,
            Ts_Tl_eager=float(np.mean([r["ms"] for r in eager["M2"]]) / np.mean([r["ms"] for r in eager["M1"]])),
        )
        accelerated, c5 = False, {}
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA: CUDA graphs not available")
            eager_small, eager_large = self.small_runner, self.large_runner
            self.make_runners(True)
            fast_small, fast_large = self.small_runner, self.large_runner
            for name, runner in (("small", fast_small), ("large", fast_large)):
                st[f"accel_ms_per_token_{name}"] = ms_per_decode_step(runner, self.dev_prompt(0))
            fast = {"M2": [], "M1": []}
            comparisons = []
            for i in range(self.n["s0"]):
                for method, runner in (("M2", fast_small), ("M1", fast_large)):
                    (ids, _, tr), ms = timed(lambda: greedy(runner, self.dev_prompt(i), self.decode), runner.dev)
                    fast[method].append({"ids": ids, "ms": ms, "trunc": tr})
                    ref = eager[method][i]["ids"]
                    comparisons.append(
                        {
                            "q": i,
                            "m": method,
                            "answer_eq": answers_match(self.answer(ids), self.answer(ref)),
                            "token_eq": ids == ref,
                            "first_diff": first_difference(ids, ref),
                        }
                    )
            for i in range(self.n["s0_sd"]):  # static-cache rewind: SD crops the cache every block
                (ids_eager, _), _ = speculative(eager_large, eager_small, self.dev_prompt(i), 5, self.decode)
                (ids_fast, _), _ = speculative(fast_large, fast_small, self.dev_prompt(i), 5, self.decode)
                comparisons.append(
                    {
                        "q": i,
                        "m": "M3(K=5)",
                        "answer_eq": answers_match(self.answer(ids_fast), self.answer(ids_eager)),
                        "token_eq": ids_fast == ids_eager,
                        "first_diff": first_difference(ids_fast, ids_eager),
                    }
                )
            rate = float(np.mean([e["answer_eq"] for e in comparisons]))
            c5 = {
                "answer_eq_rate": rate,
                "n": len(comparisons),
                "token_eq_rate": float(np.mean([e["token_eq"] for e in comparisons])),
                "details": comparisons,
            }
            st["accel_outputs"] = fast
            st["Ts_Tl_accel"] = float(np.mean([r["ms"] for r in fast["M2"]]) / np.mean([r["ms"] for r in fast["M1"]]))
            faster = st["accel_ms_per_token_small"] < st["eager_ms_per_token_small"]
            accelerated = rate >= 0.95 and faster
            st["accel_reason"] = (
                f"C5 answer equality {rate:.3f} (need >= 0.95), {self.small_label} accel"
                f" {st['accel_ms_per_token_small']:.2f} vs eager {st['eager_ms_per_token_small']:.2f} ms/token"
            )
        except Exception as e:
            st["accel_reason"] = f"acceleration failed: {type(e).__name__}: {str(e)[:300]}"
            self.run.log(traceback.format_exc())
        st["accel"] = accelerated
        st["acceleration"] = ACCELERATION_NAME if accelerated else "eager (DynamicCache)"
        st["Ts_Tl_final"] = st.get("Ts_Tl_accel") if accelerated else st["Ts_Tl_eager"]
        st["implementation_limited"] = (not accelerated) and st["Ts_Tl_eager"] > 0.30
        for name in ("small", "large"):
            st[f"final_ms_per_token_{name}"] = st[
                f"accel_ms_per_token_{name}" if accelerated else f"eager_ms_per_token_{name}"
            ]
        self.run.check(  # SPEC C5 applies only if acceleration is used; it is used only when it passed
            "C5 acceleration correctness",
            True,
            {k: v for k, v in c5.items() if k != "details"} | {"used": accelerated, "reason": st["accel_reason"]},
        )
        st["c5"] = c5
        st["params"] = {"small": self.mod_small.num_parameters(), "large": self.mod_large.num_parameters()}
        self.run.dump_json(st, "stage0.json")
        self.run.log(
            f"{self.run.stage} choice: {st['acceleration']} ({st['accel_reason']}); T_s/T_l final"
            f" {st['Ts_Tl_final']:.3f}"
        )
        self.make_runners(accelerated)

    # ------------------------------------------------------------ A1
    def stage_a1(self) -> None:
        """Checks before any CAL/TEST run: C6a data, C3 verifier alignment, C8 template, C1/C2/C4 guard."""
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
                    "GSM8K split 'test' is not loaded in Part A (vte.load_split asserts split != 'test'). DEV/CAL/TEST"
                    " are disjoint slices of default_rng(0).permutation(7473) of split 'train' (v7 splits)."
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
            self.run.log(f"  A1 q{i}: {r}")
        v3 = float(np.mean([r["v3_self"] for r in records[:8]]))
        self.run.check(
            "C3 V3 on large own greedy answers >= 0.98",
            v3 >= 0.98,
            {"mean": v3, "values": [round(r["v3_self"], 4) for r in records[:8]]},
            hard=True,
        )
        c1, c2 = np.mean([r["m3_eq"] for r in records]), np.mean([r["rb_eq"] for r in records])
        c4 = np.mean([r["m"] == r["first_diff_small_M1"] for r in records])
        # C8 (SPEC 4.3): rendered conversation vs prompt + answer + judge suffix on DEV (small greedy answers)
        c8 = []
        for i in range(min(self.n["c8"], len(self.prompts["dev"]))):
            small, _, _ = greedy(self.small_runner, self.dev_prompt(i), self.decode)
            c8.append(
                {
                    "q": i,
                    **models.template_prefix_check(
                        self.tok_large,
                        self.questions["dev"][i] + models.MATH_SUFFIX,
                        self.dev_prompt(i),
                        small,
                        self.judge,
                    ),
                }
            )
        c8_summary = {
            "n": len(c8),
            "string_prefix": float(np.mean([r["string_prefix"] for r in c8])),
            "suffix_ids_equal": float(np.mean([r["suffix_ids_equal"] for r in c8])),
            "token_equal": float(np.mean([r["token_equal"] for r in c8])),
            "token_mismatch_q": [r["q"] for r in c8 if not r["token_equal"]],
            "answer_trimmed_by_template": float(np.mean([r["answer_trimmed_by_template"] for r in c8])),
        }
        self.run.dump_json({"s1": records, "c8": c8}, "s1_checks.json")
        self.run.check(
            "C8 template prefix property (DEV, string prefix up to the template trim + judge-suffix ids; token equality"
            " reported)",
            c8_summary["string_prefix"] == 1 and c8_summary["suffix_ids_equal"] == 1,
            c8_summary,
        )
        self.run.check(
            "A1 mini C1/C2/C4 (DEV, gross-bug guard >= 0.7)",
            c1 >= 0.7 and c2 >= 0.7 and c4 >= 0.7,
            {"C1": c1, "C2": c2, "C4": c4, "n": self.n["s1"]},
            hard=True,
        )

    # ------------------------------------------------------------ A2
    def feature_rows(self, split, small_out, large_out, samples, short):
        """Verifier, small-only, self-verify and router inputs for every question of a split."""
        rows = []
        for i, prompt in enumerate(self.prompts[split]):
            (answer, logprobs, trunc_s), (large_answer, _, trunc_l) = small_out[i], large_out[i]
            f = self.verify(prompt, answer, logprobs, trunc_s)
            s_feats, tf_logprobs, nobox_s = small_features(self.mod_small, self.tok, prompt, answer)
            v_tf = f["V"].copy()  # V4 with teacher-forced small log-probs (check C7)
            v_tf[3] = float((f["tl"] - tf_logprobs).mean()) if len(answer) else 0.0
            self_lo, self_case = self_verify(self.small_runner, self.tok, prompt, answer, self.judge)
            hidden = prompt_hidden_mean(self.mod_large, prompt)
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
                    lo=f["lo"],
                    lo_case=f["lo_case"],
                    self_lo=self_lo,
                    self_case=self_case,
                    H=hidden,
                    sc=samples[i],
                    short=short[i],
                )
            )
        return rows

    def save_split(self, split: str, rows: list[dict], extra: dict | None = None) -> dict:
        """Labels, features and scores of a split -> raw_<split>.npz, hidden_<split>.npy, texts_<split>.jsonl."""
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
        sample_answers = [[extract_number(self.text(o)) for o in r["sc"]] for r in rows]
        sc_share = np.array([np.mean([numbers_equal(x, a) for x in sa]) for sa, a in zip(sample_answers, a_s)])
        short_answers = [extract_number(self.text(r["short"])) for r in rows]
        short_eq = np.array([numbers_equal(x, a) for x, a in zip(short_answers, a_s)], float)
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
            lo=np.array([r["lo"] for r in rows], float),
            lo_case=np.array([r["lo_case"] for r in rows]),
            self_lo=np.array([r["self_lo"] for r in rows], float),
            self_case=np.array([r["self_case"] for r in rows]),
            sc_share=sc_share,
            short_eq=short_eq,
            a_short=none_to_nan(short_answers),
            **(extra or {}),
        )
        np.savez_compressed(f"{out}/raw_{split}.npz", **arrays)
        np.save(f"{out}/hidden_{split}.npy", np.array([r["H"] for r in rows], np.float32))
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
                            "sc_answers": sample_answers[i],
                            "short": self.text(r["short"]),
                            "a_short": short_answers[i],
                        }
                    )
                    + "\n"
                )
        self.run.log(
            f"{split}: acc small {z_small.mean():.3f} large {z_large.mean():.3f} P(D=0) {1 - disagree.mean():.3f}; "
            f"SC share mean {sc_share.mean():.3f}; short==small {short_eq.mean():.3f}"
        )
        return arrays

    def generate_all(self, split_names: list[str]) -> dict:
        """Batched generation: small greedy, large greedy, small SC-5 (seeded), large short answer."""
        prompts = sum((self.prompts[s] for s in split_names), [])
        short_prompts = sum((self.short_prompts[s] for s in split_names), [])
        keys = sum((self.sample_keys(s) for s in split_names), [])
        bs = self.run.load_json("batch.json", dict(INITIAL_BATCH))
        log = self.run.log
        out = {}
        out["gs"], bs["small"] = generate_batched(
            self.tok_small, self.mod_small, prompts, bs["small"], self.decode, log
        )
        self.run.record_peak_vram(f"{self.run.stage}_gen_small")
        out["gl"], bs["large"] = generate_batched(
            self.tok_large, self.mod_large, prompts, bs["large"], self.decode, log
        )
        self.run.record_peak_vram(f"{self.run.stage}_gen_large")
        start = time.time()
        seeds = [sample_seed(k, j) for k in keys for j in range(SC_SAMPLES)]
        results, bs["sc"] = generate_batched(
            self.tok_small,
            self.mod_small,
            [p for p in prompts for _ in range(SC_SAMPLES)],
            bs["sc"],
            self.decode,
            log,
            seeds=seeds,
        )
        out["sc"] = [[results[i * SC_SAMPLES + j][0] for j in range(SC_SAMPLES)] for i in range(len(prompts))]
        out["sc_s"] = time.time() - start
        start = time.time()
        results, bs["short"] = generate_batched(
            self.tok_large,
            self.mod_large,
            short_prompts,
            bs["short"],
            self.decode,
            log,
            max_new_tokens=SHORT_MAX_NEW_TOKENS,
        )
        out["short"] = [x[0] for x in results]
        out["short_s"] = time.time() - start
        self.run.dump_json(bs, "batch.json")
        return out

    def stage_a2(self) -> None:
        """DEV + CAL answers and scores, DEV scorers, CAL thresholds, K*, DEV timings, prediction file."""
        out = self.run.path
        n_dev = len(self.prompts["dev"])
        gen = self.run.load_json("a2_gen.json")
        if gen is None:
            gen = self.generate_all(["dev", "cal"])
            self.run.dump_json(gen, "a2_gen.json")
        else:
            self.run.log("A2 generation already saved (a2_gen.json), reused")
        if not os.path.exists(f"{out}/raw_cal.npz"):
            self.save_split(
                "dev",
                self.feature_rows("dev", gen["gs"][:n_dev], gen["gl"][:n_dev], gen["sc"][:n_dev], gen["short"][:n_dev]),
            )
            self.save_split(
                "cal",
                self.feature_rows("cal", gen["gs"][n_dev:], gen["gl"][n_dev:], gen["sc"][n_dev:], gen["short"][n_dev:]),
            )
        dev, cal = (dict(np.load(f"{out}/raw_{k}.npz")) for k in ("dev", "cal"))
        hidden_dev, hidden_cal = np.load(f"{out}/hidden_dev.npy"), np.load(f"{out}/hidden_cal.npy")
        scorers = {
            "VtE": fit_logistic_scorer(dev["V"], 1 - dev["D"]),
            "Small": fit_logistic_scorer(dev["S"], 1 - dev["D"]),
            "Router": fit_pca_logistic_scorer(hidden_dev, 1 - dev["D"]),
        }
        cal_scores = round2_scores(cal, hidden_cal, scorers)
        thresholds = {name: {str(e): ltt_threshold(s, cal["D"], e) for e in EPSILONS} for name, s in cal_scores.items()}
        self.run.dump_json(
            {
                "scorers": scorers,
                "t_hat_cal_full": thresholds["VtE"],
                "t_hat_deploy": thresholds["VtE"][str(PRIMARY_EPSILON)],
                "t_hat_all_scores": thresholds,
                "n_cal": len(cal["D"]),
            },
            "scorer.json",
        )
        self.run.log(f"scorers trained on DEV (n={n_dev}); VtE t_hat on CAL (n={len(cal['D'])}): {thresholds['VtE']}")
        dev_idx = list(range(min(self.n["kdev"], n_dev)))
        if (
            self.run.load_json("kstar.json") is None
        ):  # K* (M3) on DEV[0:kdev] + M1 batch-1 on the same questions (C1, noise floor)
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
            res["batched_large"] = [gen["gl"][i][0] for i in dev_idx]
            res["answers"] = {
                "M1": [self.answer(r["ids"]) for r in m1],
                "M3": [self.answer(r["ids"]) for r in res["K"][str(res["K_star"])]["runs"]],
                "batched_large": [self.answer(gen["gl"][i][0]) for i in dev_idx],
            }
            self.run.dump_json(res, "kstar.json")
            self.run.log(f"K* = {res['K_star']}")
        kstar = self.run.load_json("kstar.json")
        k = kstar["K_star"]
        # SPEC 4.6 step 1: batch-1 T_s, T_v, T_rb on DEV[0:kdev] with the final primitives
        if self.run.load_json("regime_dev.json") is None:
            for w in range(self.n["warm"]):
                answer, _, tr, f = self.front(self.dev_prompt(w))
                rollback(self.large_runner, self.small_runner, self.dev_prompt(w), answer, tr, f, k, self.decode)
            timings = []
            for i in dev_idx:
                prompt = self.dev_prompt(i)
                (answer, logprobs, trunc_s), t_small = timed(
                    lambda: greedy(self.small_runner, prompt, self.decode), self.small_runner.dev
                )
                f, t_verify = timed(lambda: self.verify(prompt, answer, logprobs, trunc_s), self.large_runner.dev)
                _, t_rollback = timed(
                    lambda: rollback(self.large_runner, self.small_runner, prompt, answer, trunc_s, f, k, self.decode),
                    self.large_runner.dev,
                )
                timings.append(
                    {
                        "i": i,
                        "T_s": t_small,
                        "T_v": t_verify,
                        "T_rb": t_rollback,
                        "s": score_one(f["V"], scorers["VtE"]),
                    }
                )
            self.run.dump_json(timings, "regime_dev.json")
        self.write_prediction(dev, cal, scorers, thresholds, kstar, self.run.load_json("regime_dev.json"))

    def write_prediction(self, dev, cal, scorers, thresholds, kstar, dev_timing) -> None:
        """SPEC 4.6: regime prediction written and hashed before any TEST timing."""
        out = self.run.path
        if os.path.exists(f"{out}/predictions_A.json") and prediction_record(f"{out}/STATUS.txt", "predictions_A")[0]:
            self.run.log("predictions_A.json already written and hashed")
            return
        payload = gpu_regime_prediction(dev, cal, scorers, thresholds, kstar, dev_timing)
        digest = write_prediction_file(f"{out}/predictions_A.json", payload, f"{out}/STATUS.txt", "predictions_A")
        self.run.log(
            f"predictions_A.json written, sha256 {digest}: predicted ratios {payload['predicted_ratio']}; "
            f"winner M5 vs M3: {payload['predicted_winner_M5_vs_M3']}"
        )

    # ------------------------------------------------------------ A3
    def stage_a3(self) -> None:
        """TEST batch-1 pipeline; refuses without the hashed prediction file."""
        out = self.run.path
        digest, when = require_prediction_file(f"{out}/predictions_A.json", f"{out}/STATUS.txt", "predictions_A")
        self.run.log(f"prediction file OK (sha256 {digest[:16]}.., hashed {when})")
        scorers = self.run.load_json("scorer.json")["scorers"]
        part = "s3_partial.jsonl"
        if self.run.load_json("a3_sc.json") is None:  # SC-5 samples for TEST (batched; cost timed on TIME in A4)
            bs = self.run.load_json("batch.json", {}).get("sc", 64)
            keys = self.sample_keys("test")
            seeds = [sample_seed(k, j) for k in keys for j in range(SC_SAMPLES)]
            results, _ = generate_batched(
                self.tok_small,
                self.mod_small,
                [p for p in self.prompts["test"] for _ in range(SC_SAMPLES)],
                bs,
                self.decode,
                self.run.log,
                seeds=seeds,
            )
            self.run.dump_json(
                [[results[i * SC_SAMPLES + j][0] for j in range(SC_SAMPLES)] for i in range(len(self.prompts["test"]))],
                "a3_sc.json",
            )
        samples = self.run.load_json("a3_sc.json")
        done = {r["i"] for r in self.run.read_partial(part)}
        todo = [i for i in range(len(self.prompts["test"])) if i not in done]
        self.run.log(f"TEST: {len(done)} done, {len(todo)} to do")
        if todo:
            if not done:
                self.run.status("A3", "FIRST_TEST_TIMING")
            for w in range(self.n["warm"]):
                answer, logprobs, tr = greedy(self.small_runner, self.dev_prompt(w), self.decode)
                self.verify(self.dev_prompt(w), answer, logprobs, tr)
                greedy(self.large_runner, self.dev_prompt(w), self.decode)
                self_verify(self.small_runner, self.tok, self.dev_prompt(w), answer, self.judge)
                greedy(
                    self.large_runner, self.short_prompts["dev"][w], self.decode, max_new_tokens=SHORT_MAX_NEW_TOKENS
                )
        small_r, large_r = self.small_runner, self.large_runner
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
            (s_feats, tf_logprobs, nobox_s), t_small_feats = timed(
                lambda: small_features(self.mod_small, self.tok, prompt, answer), small_r.dev
            )  # Small-combined cost
            (self_lo, self_case), t_self = timed(
                lambda: self_verify(small_r, self.tok, prompt, answer, self.judge), small_r.dev
            )

            def router():
                hidden = prompt_hidden_mean(self.mod_large, prompt)
                return hidden, float(apply_pca_logistic_scorer(hidden[None], scorers["Router"])[0])

            (hidden, router_score), t_router = timed(router, large_r.dev)
            (short, _, _), t_short = timed(
                lambda: greedy(
                    large_r, self.short_prompts["test"][i], self.decode, max_new_tokens=SHORT_MAX_NEW_TOKENS
                ),
                large_r.dev,
            )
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
                    T_sf=t_small_feats,
                    T_self=t_self,
                    T_router=t_router,
                    T_short=t_short,
                    s=score_one(f["V"], scorers["VtE"]),
                    lo=f["lo"],
                    lo_case=f["lo_case"],
                    self_lo=self_lo,
                    self_case=self_case,
                    H=hidden.tolist(),
                    short=short,
                    router_s=router_score,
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
            r["V"], r["V_tf"], r["S"], r["H"] = (
                np.array(r["V"]),
                np.array(r["V_tf"]),
                np.array(r["S"]),
                np.array(r["H"]),
            )
            r["sc"] = samples[r["i"]]
        self.save_split(
            "test",
            rows,
            extra=dict(
                scores=np.array([r["s"] for r in rows]),
                router_s=np.array([r["router_s"] for r in rows]),
                g_m=np.array([-1 if r["g_m"] is None else r["g_m"] for r in rows]),
            ),
        )
        self.run.dump_json(
            {k: [r[k] for r in rows] for k in ("T_s", "T_v", "T_l", "T_sf", "T_self", "T_router", "T_short", "cnt")}
            | {
                "note": (
                    "batch-1, shared primitives; T_v = large verifier forward + features + m (also gives V5); T_sf ="
                    " small teacher-forced S1-S6; T_self = small self-verify prefill; T_router = large prompt prefill +"
                    " PCA/LR; T_short = large greedy short answer (max 32)"
                )
            },
            "timing_test.json",
        )

    # ------------------------------------------------------------ A4
    def stage_a4(self) -> None:
        """TIME (first N of TEST): every latency method timed per question."""
        out = self.run.path
        require_prediction_file(f"{out}/predictions_A.json", f"{out}/STATUS.txt", "predictions_A")
        scorer_file = self.run.load_json("scorer.json")
        scorer, t_hat = scorer_file["scorers"]["VtE"], scorer_file["t_hat_deploy"]
        k = self.run.load_json("kstar.json")["K_star"]
        a3_rows = {r["i"]: r for r in self.run.read_partial("s3_partial.jsonl")}
        methods = (
            [("M3", None), ("RB", None)]
            + [("M7", a) for a in ALPHAS_V3]
            + [("M8", a) for a in ALPHAS_DIFF]
            + [("M6", None), ("SC5", None)]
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

        def sc5(prompt, key):  # SC-5 batch-1 cost: 5 seeded samples of ONE question in one batched generate call
            results, _ = generate_batched(
                self.tok_small,
                self.mod_small,
                [prompt] * SC_SAMPLES,
                SC_SAMPLES,
                self.decode,
                lambda s: None,
                seeds=[sample_seed(key, j) for j in range(SC_SAMPLES)],
            )
            return [x[0] for x in results]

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
                elif method == "SC5":
                    sc5(self.dev_prompt(w), f"warm:{w}")
                else:
                    run_method(method, alpha, self.dev_prompt(w))
            for c, i in enumerate(todo):
                prompt = self.prompts["test"][i]
                rec = {"key": key, "i": i}
                if method == "SC5":
                    outs, ms = timed(lambda: sc5(prompt, self.sample_keys("test")[i]), small_r.dev)
                    rec.update(ms=ms, answers=[self.answer(o) for o in outs])
                    self.run.append_partial(part, rec)
                    continue
                if method == "RB":
                    f0 = small_r.counters(), large_r.counters()
                    answer, _, tr, f = self.front(prompt)
                    c0 = small_r.counters(), large_r.counters()
                    ((ids, ids_trunc), emitted), ms = timed(
                        lambda: rollback(large_r, small_r, prompt, answer, tr, f, k, self.decode), large_r.dev
                    )
                    rec.update(
                        m=f["m"],
                        m_s3=a3_rows[i]["m"],
                        ia_eq_s3=answer == a3_rows[i]["ia"],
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
            self.run.record_peak_vram(f"A4_{key}")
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
                    "per question: ms, output ids, answer, cnt=[small fwd, small tok, large fwd, large tok],"
                    " emit=large-emitted tokens. RB = VtE-R rollback continuation from crop to end (front untimed,"
                    " front_cnt). M4/M5 reject paths reuse T_l / T_sd from A3/M3 (+ cache crop). SC5 = 5 seeded samples"
                    " of the small model for one question in one batched HF generate call (eager)."
                ),
            },
            "timing_time.json",
        )

    # ------------------------------------------------------------ A5
    def stage_a5(self) -> None:
        """Micro-benchmark (report only); frees the static caches first."""
        if self.small_runner.static or self.large_runner.static:
            self.small_runner = self.large_runner = None
            torch.cuda.empty_cache()
        result = microbenchmark(
            {"small": self.mod_small, "large": self.mod_large},
            self.cfg.micro_repeats,
            self.cfg.micro_block_lengths,
            self.run.log,
        )
        self.run.dump_json(result, "microbench.json")

    # ------------------------------------------------------------ driver
    def stages(self) -> list:
        return [
            ("A0", self.stage_a0),
            ("A1", self.stage_a1),
            ("A2", self.stage_a2),
            ("A3", self.stage_a3),
            ("A4", self.stage_a4),
            ("A5", self.stage_a5),
        ]

    def run_all(self) -> int:
        """Run every unfinished stage; returns 0 on success, 1 after a failure (recorded in STATUS.txt)."""
        torch.set_grad_enabled(False)
        torch.manual_seed(0)
        self.run.stage = "setup"
        self.run.log(
            f"{self.title} start, out={self.cfg.out_dir}, smoke={self.cfg.smoke}, sizes={self.n}, "
            f"small={self.cfg.small_model}, large={self.cfg.large_model}, maxnew={self.cfg.max_new_tokens}"
        )
        self.prepare_data()
        for name, fn in self.stages():
            self.run.stage = name
            if self.run.done(name):
                self.run.log(f"{name} already DONE, skipped")
                continue
            try:
                if self.small_runner is None and name != self.stages()[0][0]:
                    stage0 = self.run.load_json("stage0.json")
                    self.load_models(stage0["dtype"])
                    self.make_runners(stage0["accel"])
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                start = time.time()
                fn()
                self.run.record_peak_vram(name)
                self.run.mark_done(name, time.time() - start)
            except BaseException as e:
                self.run.log(traceback.format_exc())
                reason = f"{type(e).__name__}: {str(e)[:200]}".replace("\n", " ")
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    reason = "CUDA out of memory: " + reason
                self.run.status(name, "FAILED", reason)
                return 1
        self.run.stage = "end"
        self.run.log(f"all {self.title} GPU stages done")
        return 0


def answers_match(a, b) -> bool:
    """Final answers equal; both unparseable counts as equal."""
    return numbers_equal(a, b) or (a is None and b is None)


def first_difference(a, b) -> int | None:
    """First index where two id lists differ (the shorter length if one is a prefix); None if equal."""
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def all_finite(x) -> bool:
    return bool(np.all(np.isfinite(np.asarray(x, np.float64))))


def none_to_nan(values) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], float)


def main(cfg: Round2Config) -> None:
    sys.exit(Round2Pipeline(cfg).run_all())
