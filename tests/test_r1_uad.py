import pytest

torch = pytest.importorskip("torch")

from vte_cascade.deployment_feasibility.r1_uad import eligibility, paired_generate, parity  # noqa: E402


def config(**changes):
    values = dict(version="4.51.3", target_vocab=100, assistant_vocab=101,
                  target_tokenizer=True, assistant_tokenizer=True, batch_size=1,
                  num_beams=1, num_return_sequences=1, use_cache=True,
                  cache_implementation=None, stateful=False)
    values.update(changes)
    return values


def test_static_eligibility_is_not_runtime_support():
    result = eligibility(**config())
    assert result == ("eligible", "static checks only; runtime support unverified")


@pytest.mark.parametrize("change,reason", [
    ({"version": "4.52.0"}, "version"),
    ({"target_tokenizer": False}, "tokenizer"),
    ({"assistant_tokenizer": False}, "tokenizer"),
    ({"assistant_vocab": 100}, "assistant_tokenizer"),
    ({"batch_size": 2}, "batch"),
    ({"num_beams": 2}, "beam"),
    ({"num_return_sequences": 2}, "return"),
    ({"use_cache": False}, "cache"),
    ({"cache_implementation": "static"}, "cache"),
    ({"cache_implementation": "hybrid"}, "cache"),
    ({"cache_implementation": "sliding_window"}, "cache"),
    ({"stateful": True}, "stateful"),
])
def test_static_constraints(change, reason):
    status, message = eligibility(**config(**change))
    assert status == "N/A"
    assert reason in message


def test_equal_vocab_without_assistant_tokenizer_is_not_cross_tokenizer_uad():
    status, reason = eligibility(**config(assistant_vocab=100, assistant_tokenizer=False))
    assert status == "N/A"
    assert "vocab" in reason


def test_parity_checks_exact_ids_length_and_eos():
    assert parity([4, 5, 2], [4, 5, 2], eos_ids={2})[0] == "pass"
    assert parity([4, 5, 2], [4, 6, 2], eos_ids={2})[0] == "N/A"
    assert parity([4, 5, 2], [4, 5], eos_ids={2})[0] == "N/A"
    assert parity([], [], eos_ids={2})[0] == "N/A"
    assert parity([4, 5], [4, 5], eos_ids={2})[0] == "pass"
    assert parity(None, [4], eos_ids={2}, error="OOM")[0:2] == ("N/A", "OOM")


class FakeTarget:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail and "assistant_model" in kwargs:
            raise RuntimeError("out of memory")
        return torch.tensor([[10, 11, 7, 2]])


def test_paired_generate_uses_target_prompt_and_same_greedy_settings():
    model = FakeTarget()
    assistant, target_tokenizer, assistant_tokenizer = object(), object(), object()
    result = paired_generate(model, assistant, target_tokenizer, assistant_tokenizer,
                             torch.tensor([[10, 11]]), eos_ids={2}, max_new_tokens=4)
    assert result[0] == "pass"
    a, b = model.calls
    assert "assistant_model" not in a
    assert b["assistant_model"] is assistant
    assert b["tokenizer"] is target_tokenizer
    assert b["assistant_tokenizer"] is assistant_tokenizer
    assert torch.equal(a["input_ids"], b["input_ids"])
    assert a["do_sample"] is b["do_sample"] is False
    assert a["num_beams"] == b["num_beams"] == 1
    assert a["max_new_tokens"] == b["max_new_tokens"] == 4


def test_paired_generate_returns_na_on_failure():
    status, reason = paired_generate(FakeTarget(fail=True), object(), object(), object(),
                                     torch.tensor([[10, 11]]), eos_ids={2}, max_new_tokens=4)
    assert status == "N/A"
    assert "out of memory" in reason
