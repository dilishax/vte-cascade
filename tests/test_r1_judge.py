import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vte_cascade.deployment_feasibility.r1_judge import judge, separate_stop_ids  # noqa: E402
from vte_cascade.tasks.answers import JUDGE_TEXT, MATH_SUFFIX  # noqa: E402


class FakeTokenizer:
    def __init__(self):
        self.messages = None
        self.rendered = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        assert kwargs["tokenize"] is False
        assert kwargs["add_generation_prompt"] is True
        self.rendered = "full conversation"
        return self.rendered

    def __call__(self, text, **kwargs):
        assert text == self.rendered
        assert kwargs == {"add_special_tokens": False}
        return SimpleNamespace(input_ids=[101, 102, 103])

    def decode(self, ids):
        return {0: " Yes", 1: "no", 2: "other", 3: "YES"}[ids[0]]


class FakeRunner:
    def __init__(self, logits):
        self.logits = torch.tensor([logits], dtype=torch.float32)
        self.seen = None
        self.resets = 0

    def reset(self):
        self.resets += 1

    def forward(self, ids):
        self.seen = ids
        return self.logits


@pytest.mark.parametrize("draft,truncated", [("", False), ("partial", True), ("answer", False)])
def test_complete_teacher_chat_for_every_draft(draft, truncated):
    tokenizer = FakeTokenizer()
    runner = FakeRunner([2.0, 1.0, 0.0, -1.0])
    score, case = judge(runner, tokenizer, "question", draft, truncated=truncated, top_k=4)
    assert tokenizer.messages == [
        {"role": "user", "content": "question" + MATH_SUFFIX},
        {"role": "assistant", "content": draft},
        {"role": "user", "content": JUDGE_TEXT},
    ]
    assert runner.seen == [101, 102, 103]
    assert runner.resets == 1
    assert score == pytest.approx(math.log(math.exp(2) + math.exp(-1)) - 1)
    assert case == "yes+no"


@pytest.mark.parametrize(
    "logits,k,score,case",
    [([3, 2, 0, -1], 2, 1, "yes+no"), ([3, 1, 2, 0], 2, 1, "yes"),
     ([1, 3, 2, 0], 2, -1, "no"), ([0, 1, 3, 2], 1, -math.inf, "neither")],
)
def test_top_k_missing_policy(logits, k, score, case):
    actual_score, actual_case = judge(FakeRunner(logits), FakeTokenizer(), "q", "a", top_k=k)
    assert actual_score == pytest.approx(score)
    assert actual_case == case


def test_tied_top_logits_break_by_token_id():
    score, case = judge(FakeRunner([2, 2, 0, 0]), FakeTokenizer(), "q", "a", top_k=1)
    assert (score, case) == (0.0, "yes")


def test_invalid_logits_and_top_k_are_rejected():
    for k in (0, 5):
        with pytest.raises(ValueError):
            judge(FakeRunner([1, 2, 3, 4]), FakeTokenizer(), "q", "a", top_k=k)
    with pytest.raises(ValueError):
        judge(FakeRunner([1, float("nan"), 3, 4]), FakeTokenizer(), "q", "a")


def test_stop_ids_are_never_unioned_across_tokenizers():
    class Tok:
        def __init__(self, eos, pad):
            self.pad_token_id = pad
            self.eos = eos

        def get_vocab(self):
            return {}

    draft = (Tok(10, 11), SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=10)))
    teacher = (Tok(20, 21), SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[20, 22])))
    assert separate_stop_ids(draft, teacher) == ({10, 11}, {20, 21, 22})


def test_stop_ids_follow_llama_tokenizer_rules():
    class LlamaTok:
        pad_token_id = 99

        def get_vocab(self):
            return {"<|eot_id|>": 8, "<|end_of_text|>": 9}

        def convert_tokens_to_ids(self, tokens):
            return [self.get_vocab()[token] for token in tokens]

    llama = (LlamaTok(), SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=7)))
    assert separate_stop_ids(llama, llama) == ({8, 9}, {8, 9})
