"""Decoding methods and scores with small stand-in models that share the real Llama-3 tokenizer and chat template.

Stand-ins: small = trl-internal-testing/tiny-LlamaForCausalLM-3.2 (random weights), large =
unsloth/Llama-3.2-1B-Instruct. Default device CPU float32 (exact equalities); TEST_DEVICE=cuda runs
fp16 and also the StaticCache + CUDA-graph runners (near-ties may then differ: compared loosely).
Run with: pytest -m models
"""

# ruff: noqa: E402  (the package imports torch: they follow the importorskip check)

import os

import numpy as np
import pytest

pytestmark = pytest.mark.models

torch = pytest.importorskip("torch")

from vte_cascade.core.verifier import (
    boxed_mask,
    boxed_mask_reference,
    hidden_mean_batch,
    prompt_hidden_mean,
    self_verify,
    small_features,
    teacher_forced_batch,
    top_log_odds,
    verify,
)
from vte_cascade.providers.local import models
from vte_cascade.providers.local.decoding import (
    Runner,
    greedy,
    rollback,
    speculative,
    top_token,
    verify_small_answer,
    verify_then_escalate,
)
from vte_cascade.providers.local.generation import SeededSampler, generate_batched, sample_seed
from vte_cascade.tasks import answers, loaders as data

SMALL = os.environ.get("SMALL", "trl-internal-testing/tiny-LlamaForCausalLM-3.2")
LARGE = os.environ.get("LARGE", "unsloth/Llama-3.2-1B-Instruct")
DEVICE = os.environ.get("TEST_DEVICE", "cpu")
EXACT = DEVICE == "cpu"
SCORER0 = {"mean": np.zeros(6), "scale": np.ones(6), "coef": np.zeros(6), "intercept": 0.0}


def first_difference(a, b):
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def close(a, b, frac=0.8):
    """Exact on CPU; on fp16 GPU the first difference must come late (near-ties)."""
    if EXACT or a == b:
        return a == b
    k = first_difference(a, b)
    return k is None or k >= frac * min(len(a), len(b))


class Env:
    pass


@pytest.fixture(scope="module")
def env():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    torch.set_grad_enabled(False)
    e = Env()
    dtype = torch.float32 if EXACT else torch.float16
    e.tok_s, e.mod_s = models.load_model(SMALL, DEVICE, dtype)
    e.tok_l, e.mod_l = models.load_model(LARGE, DEVICE, dtype)
    e.tok = e.tok_s
    e.cfg = models.DecodeConfig(models.stop_ids_for((e.tok_s, e.mod_s), (e.tok_l, e.mod_l)), 48)
    train = data.load_gsm8k_split("train")
    e.ids = data.gsm8k_train_splits()["dev"][:6]
    e.questions = [train[i]["question"] for i in e.ids]
    e.prompts = [models.maths_prompt_ids(e.tok_l, q) for q in e.questions]
    e.judge = models.judge_suffix_ids(e.tok_l)
    e.yes, e.no = (
        e.tok_l("Yes", add_special_tokens=False).input_ids[0],
        e.tok_l("No", add_special_tokens=False).input_ids[0],
    )
    e.max_len = max(map(len, e.prompts)) + 512 + len(e.judge) + 16
    e.runs = [("eager", Runner(e.mod_s, e.max_len), Runner(e.mod_l, e.max_len))]
    if DEVICE == "cuda":
        e.runs.append(
            ("static+graph", Runner(e.mod_s, e.max_len, static=True), Runner(e.mod_l, e.max_len, static=True))
        )
    e.m1 = {name: [greedy(large, p, e.cfg) for p in e.prompts] for name, _, large in e.runs}
    return e


def test_template_judge_stop(env):
    tok_l, tok_s = env.tok_l, env.tok_s
    assert sorted(env.cfg.stop_ids) == sorted(tok_l.convert_tokens_to_ids(["<|eot_id|>", "<|end_of_text|>"]))
    judge_text = tok_l.decode(env.judge)
    assert judge_text.startswith("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nCheck the solution above.")
    assert judge_text.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert env.judge[0] == tok_l.convert_tokens_to_ids("<|eot_id|>") and models.judge_suffix_ids(tok_s) == env.judge
    assert [
        models.maths_prompt_ids(tok_s, q) for q in env.questions
    ] == env.prompts, "prompt ids differ between tokenizers"
    assert (
        "Today Date: 26 Jul 2024" in tok_l.decode(env.prompts[0])
        and env.mod_s.config.vocab_size == env.mod_l.config.vocab_size
    )
    answer, _, _ = greedy(env.runs[0][2], env.prompts[0], env.cfg)
    c = models.template_prefix_check(tok_l, env.questions[0] + answers.MATH_SUFFIX, env.prompts[0], answer, env.judge)
    assert c["string_prefix"] and c["suffix_ids_equal"], c


def test_qwen_template_matches_round1():
    """Round 1 used apply_chat_template without date_string and a fixed judge string; the same ids result here."""
    import transformers

    tq = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    round1_judge = (
        "<|im_end|>\n<|im_start|>user\nCheck the solution above. Is its final answer correct? Reply with only Yes or"
        " No.<|im_end|>\n<|im_start|>assistant\n"
    )
    assert models.judge_suffix_ids(tq) == tq(round1_judge, add_special_tokens=False).input_ids
    q = "Tom has 3 apples and buys 4 more. How many?"
    round1_prompt = tq(
        tq.apply_chat_template(
            [{"role": "user", "content": q + answers.MATH_SUFFIX}], tokenize=False, add_generation_prompt=True
        ),
        add_special_tokens=False,
    ).input_ids
    assert models.maths_prompt_ids(tq, q) == round1_prompt


def test_greedy_equals_generate(env):
    for model, runner, tok in ((env.mod_s, env.runs[0][1], env.tok_s), (env.mod_l, env.runs[0][2], env.tok_l)):
        for p in env.prompts[:3]:
            x = torch.tensor([p], device=model.device)
            out = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                **models.greedy_generate_kwargs(tok, env.cfg.max_new_tokens),
            )
            reference = models.cut_at_stop(out[0, len(p) :].tolist(), env.cfg.stop_ids)[0]
            ids, _, _ = greedy(runner, p, env.cfg)
            assert close(ids, reference), (first_difference(ids, reference), len(ids), len(reference))
    ids, _, _ = greedy(env.runs[0][2], env.prompts[0], env.cfg, max_new_tokens=5)
    assert len(ids) <= 5


def test_crop_rewind(env):
    for name, small, large in env.runs:
        for runner in (small, large):
            p = env.prompts[0]
            runner.reset()
            t, _ = top_token(runner.forward(p)[-1])
            seq = []
            for _ in range(20):
                seq.append(t)
                t, _ = runner.step(t)
            runner.crop(len(p) + 5)
            for x in [11, 22, 33, 44, 55, 66, 77]:
                runner.step(x)
            runner.crop(len(p) + 5)
            t, _ = runner.step(seq[5])
            again = [seq[5]]
            for _ in range(14):
                again.append(t)
                t, _ = runner.step(t)
            assert close(again, seq[5:20], 0.5), name


def test_sd_lossless(env):
    for name, small, large in env.runs:
        for k in (3, 5, 8):
            for i, p in enumerate(env.prompts):
                (ids, trunc), _ = speculative(large, small, p, k, env.cfg)
                m1, _, t1 = env.m1[name][i]
                assert close(ids, m1) and (trunc == t1 or not EXACT), (name, k, i, first_difference(ids, m1))


def test_cascade_limits(env):
    for _name, small, large in env.runs:
        for _i, p in enumerate(env.prompts[:3]):
            (m3, _), _ = speculative(large, small, p, 5, env.cfg)
            assert speculative(large, small, p, 5, env.cfg, "v3", 0.0)[0][0] == m3, "M7 alpha=0 must equal M3"
            assert speculative(large, small, p, 5, env.cfg, "diff", -1.0)[0][0] == m3, "M8 always-defer must equal M3"
            never_reject = speculative(large, small, p, 5, env.cfg, "v3", 1.0)[0][0]
            assert (
                never_reject == speculative(large, small, p, 5, env.cfg, "diff", 2.0)[0][0]
            ), "both accept every draft"


def test_vte_paths(env):
    for name, small, large in env.runs:
        for i, p in enumerate(env.prompts):
            m1 = env.m1[name][i][0]
            (ids, _), info = verify_then_escalate(
                small, large, env.tok, p, env.judge, env.yes, env.no, SCORER0, None, 5, env.cfg, "R"
            )
            assert close(ids, m1), (name, i, "rollback != M1", info["m"])
            small_answer, _, _ = greedy(small, p, env.cfg)
            fd = first_difference(small_answer, m1)
            assert info["m"] == fd or not EXACT or (info["m"] == len(small_answer) and fd == len(small_answer))
            (ids, _), info = verify_then_escalate(
                small, large, env.tok, p, env.judge, env.yes, env.no, SCORER0, -1.0, 5, env.cfg, "R"
            )
            assert ids == small_answer and info["accept"]
            (m4, _), _ = verify_then_escalate(
                small, large, env.tok, p, env.judge, env.yes, env.no, SCORER0, None, 5, env.cfg, "restart"
            )
            assert close(m4, m1), "M4 != M1"
            (m5, _), _ = verify_then_escalate(
                small, large, env.tok, p, env.judge, env.yes, env.no, SCORER0, None, 5, env.cfg, "restart_sd"
            )
            assert close(m5, speculative(large, small, p, 5, env.cfg)[0][0]), "M5 != M3"


def test_same_model_no_mismatch(env):
    for _name, small, large in env.runs:
        large2, drafter = Runner(env.mod_l, env.max_len, static=large.static), Runner(
            env.mod_l, env.max_len, static=small.static
        )
        for p in env.prompts[:3]:
            answer, _, trunc, f = verify_small_answer(drafter, large2, env.tok, p, env.judge, env.yes, env.no, env.cfg)
            assert f["m"] is None or not EXACT
            if f["m"] is None:
                before = large2.counters()
                (ids, _), _ = rollback(large2, drafter, p, answer, trunc, f, 5, env.cfg)
                assert (
                    ids == answer and large2.counters() == before
                ), "m = None: rollback returns the answer without large work"


def test_truncation(env):
    cfg = models.DecodeConfig(env.cfg.stop_ids, 12)
    for _name, small, large in env.runs:
        for p in env.prompts[:3]:
            m1, _, t1 = greedy(large, p, cfg)
            assert len(m1) == 12 and t1
            (ids, trunc), _ = speculative(large, small, p, 8, cfg)
            assert close(ids, m1) and (trunc or not EXACT)
            (ids, trunc), _ = verify_then_escalate(
                small, large, env.tok, p, env.judge, env.yes, env.no, SCORER0, None, 5, cfg, "R"
            )
            assert close(ids, m1) and (trunc or not EXACT)


def test_mismatch_at_end(env):
    for name, small, large in env.runs:
        m1 = env.m1[name][0][0]
        if len(m1) < 6:
            continue
        f = verify(large, env.tok, env.prompts[0], m1[:5], [0.0] * 5, False, env.judge, env.yes, env.no)
        assert f["m"] in (5, None) or not EXACT
        if f["m"] == 5:
            assert f["g_m"] == m1[5] or not EXACT
            (ids, _), _ = rollback(large, small, env.prompts[0], m1[:5], False, f, 5, env.cfg)
            assert close(ids, m1)


def test_features_and_log_odds(env):
    for name, small, large in env.runs:
        for i, p in enumerate(env.prompts[:4]):
            m1, _, t1 = env.m1[name][i]
            f = verify(large, env.tok, p, m1, [0.0] * len(m1), t1, env.judge, env.yes, env.no)
            assert f["V"][2] >= (1.0 if EXACT else 0.95) and (f["m"] is None or not EXACT)
            lp = torch.log_softmax(
                env.mod_l(torch.tensor([p + m1 + env.judge], device=env.mod_l.device)).logits[0, -1].float(), -1
            )
            values, ids = torch.topk(lp, 20)
            reference = answers.yes_no_log_odds([(env.tok.decode([int(a)]), float(b)) for a, b in zip(ids, values)])
            assert reference[1] == f["lo_case"] and (
                abs(reference[0] - f["lo"]) < (1e-4 if EXACT else 0.05) or reference[0] == f["lo"]
            )
            round1 = verify(large, env.tok, p, m1, [0.0] * len(m1), t1, env.judge, env.yes, env.no, judge_top_k=None)
            assert (
                "lo" not in round1 and abs(round1["V"][4] - f["V"][4]) < 1e-5
            ), "v7 V5 (softmax) equals v8.1 V5 (exp log-softmax)"
            small_answer, logprobs, _ = greedy(small, p, env.cfg)
            s, tf_logprobs, _ = small_features(env.mod_s, env.tok, p, small_answer)
            assert np.max(np.abs(np.array(logprobs) - tf_logprobs)) < (1e-3 if EXACT else 0.15)
            assert np.all(np.isfinite(s)) and np.all(np.isfinite(f["V"])) and 0 <= f["V"][4] <= 1


def test_self_verify_and_hidden(env):
    for _name, small, _large in env.runs:
        answer, _, _ = greedy(small, env.prompts[1], env.cfg)
        lo, case = self_verify(small, env.tok, env.prompts[1], answer, env.judge)
        reference = top_log_odds(
            env.tok,
            env.mod_s(torch.tensor([env.prompts[1] + answer + env.judge], device=env.mod_s.device)).logits[0, -1],
        )
        assert reference[1] == case and (abs(reference[0] - lo) < (1e-4 if EXACT else 0.05) or reference[0] == lo)
    h = prompt_hidden_mean(env.mod_l, env.prompts[0])
    assert h.shape == (env.mod_l.config.hidden_size,) and np.all(np.isfinite(h))
    batched, _ = hidden_mean_batch(env.mod_l, env.prompts[:4], 3, log=lambda s: None)
    for p, x in zip(env.prompts[:4], batched):
        assert np.allclose(prompt_hidden_mean(env.mod_l, p), x, atol=1e-4 if EXACT else 2e-2)


def test_teacher_forced_batch_equals_batch1(env):
    items = [(p, greedy(env.runs[0][2], p, env.cfg)[0]) for p in env.prompts[:4]] + [(env.prompts[4], [])]
    results, _ = teacher_forced_batch(env.mod_l, env.tok, items, env.judge, 3, log=lambda s: None)
    for (p, a), (s_batch, _, nobox_batch, lo_batch, case_batch) in zip(items, results):
        s, _, nobox = small_features(env.mod_l, env.tok, p, a)
        assert np.allclose(s_batch, s, atol=1e-4 if EXACT else 3e-2) and nobox_batch == nobox
        lo, case = self_verify(Runner(env.mod_l, env.max_len), env.tok, p, a, env.judge)
        assert case == case_batch and (abs(lo - lo_batch) < (1e-4 if EXACT else 0.1) or lo == lo_batch)


def test_seeded_sampling(env):
    seeds = [sample_seed("q7", k) for k in range(5)]
    r1, _ = generate_batched(
        env.tok_l, env.mod_l, [env.prompts[0]] * 5, 5, env.cfg, log=lambda s: None, max_new_tokens=24, seeds=seeds
    )
    r2, _ = generate_batched(
        env.tok_l,
        env.mod_l,
        [env.prompts[1]] * 3 + [env.prompts[0]] * 5,
        8,
        env.cfg,
        log=lambda s: None,
        max_new_tokens=24,
        seeds=[1, 2, 3] + seeds,
    )
    assert np.mean([close(a[0], b[0], 0.5) for a, b in zip(r1, r2[3:])]) >= 0.6, "samples must not depend on the batch"
    assert len({tuple(x[0]) for x in r1}) >= 2, "5 samples at T=0.7 should not all be identical"
    r3, _ = generate_batched(
        env.tok_l, env.mod_l, [env.prompts[0]] * 5, 5, env.cfg, log=lambda s: None, max_new_tokens=24, seeds=seeds
    )
    assert [x[0] for x in r3] == [x[0] for x in r1] or not EXACT
    scores = torch.tensor([[5.0, 4.9, 1.0, -9.0, -9.0]])
    probs = torch.softmax(scores / 0.7, -1)[0].sort(descending=True).values
    n_keep = int(((probs.cumsum(0) - probs) < 0.95).sum())
    for seed in range(200):  # top-p 0.95: only the first tokens can be drawn
        out = SeededSampler([seed])(None, scores)
        assert torch.isfinite(out[0]).sum() == 1 and int(out[0].argmax()) < n_keep


def test_boxed_mask(env):
    texts = [env.tok.decode(env.m1["eager"][i][0]) for i in range(len(env.prompts))]
    texts += [
        "Cost is €5 so \\boxed{1,234} dollars",
        "naïve \\boxed{\\frac{1}{2}} ok",
        "x\\boxed{7}",
        "no box here",
        "\\boxed{} empty",
    ]
    for t in texts:
        ids = env.tok(t, add_special_tokens=False).input_ids
        a, b = boxed_mask(env.tok, ids), boxed_mask_reference(env.tok, ids)
        assert (a is None and b is None) or (a is not None and b is not None and (a == b).all()), t


def test_batched_generation_logprobs(env):
    results, _ = generate_batched(env.tok_l, env.mod_l, env.prompts[:3], 3, env.cfg, log=lambda s: None)
    for p, (ids, lp, _) in zip(env.prompts[:3], results):
        g, glp, _ = greedy(env.runs[0][2], p, env.cfg)
        k = first_difference(ids, g)
        assert k is None or k >= 0.5 * min(len(ids), len(g)) or not EXACT
        n = min(k or len(ids), 10)
        assert np.max(np.abs(np.array(lp[:n]) - np.array(glp[:n]))) < (1e-3 if EXACT else 0.15)
