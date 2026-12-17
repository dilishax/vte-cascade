"""AutoMix self-verification (P10): prompt, few-shot rule, score, and batched sampling with a shared prefix cache."""

import pytest

from vte_cascade.automix import self_verify as automix


def test_few_shot_rule_and_prompt():
    rows = [{"Zs": z} for z in (False, True, False, True, True, False)]
    assert automix.choose_few_shot(rows) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        automix.choose_few_shot([{"Zs": True}] * 5)
    prefix = automix.few_shot_prefix(
        [{"question": "Q1", "answer": " A1 ", "correct": True}, {"question": "Q2", "answer": "A2", "correct": False}]
    )
    prompt = automix.verifier_prompt(prefix, "Q3", "A3")
    assert prompt.count("---") == 2 and prompt.endswith("Choose between Correct or Incorrect.\n\nEvaluation:")
    assert "AI Generated Answer: A1\n" in prompt and "The AI generated answer is Incorrect.\n\n---" in prompt
    assert "Context" not in prompt


def test_fraction_correct_matches_official_rule():
    samples = [
        " ok.\n\nVerification Decision: The AI generated answer is Correct.",
        " The AI generated answer is incorrect.",
        "rambling",
        "The AI generated answer is Correct",
    ]
    assert automix.fraction_correct(samples) == 2 / 3
    assert automix.fraction_correct(["nothing"]) == 0.0
    assert automix.cut_at_stop("a\n---\nb") == "a\n"


@pytest.mark.models
def test_prefix_cache_batch_equals_plain_generation(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers

    from vte_cascade.providers.local.generation import SeededSampler

    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = transformers.AutoTokenizer.from_pretrained(name, padding_side="left")
    model = transformers.AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    monkeypatch.setattr(automix, "TEMPERATURE", 1e-4)  # effectively greedy: the two paths must agree exactly
    prefix = automix.few_shot_prefix(
        [
            {"question": "What is 2+2?", "answer": "4", "correct": True},
            {"question": "Capital of France?", "answer": "Rome", "correct": False},
        ]
    )
    suffixes = [
        automix._block("What is 3+5?", "8"),
        automix._block("Name a primary colour, in one long sentence please.", "Green"),
    ]
    seeds = [[1, 2], [3, 4]]
    batched = automix.generate_samples(tok, model, prefix, suffixes, seeds, questions_per_batch=2, max_new_tokens=24)
    for q, suffix in enumerate(suffixes):
        ids = torch.tensor(
            [tok(prefix, add_special_tokens=False).input_ids + tok(suffix, add_special_tokens=False).input_ids]
        )
        plain = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=24,
            do_sample=False,
            repetition_penalty=1.0,
            top_k=None,
            top_p=None,
            temperature=None,
            pad_token_id=tok.pad_token_id,
            stop_strings=["---"],
            tokenizer=tok,
            logits_processor=transformers.LogitsProcessorList([SeededSampler([1], 1e-4, 1.0)]),
        )
        text = automix.cut_at_stop(tok.decode(plain[0, ids.shape[1] :], skip_special_tokens=True))
        assert batched[q] == [text, text], (q, batched[q], text)
    real_generate = model.generate

    def generate_one_row_only(**kwargs):
        if kwargs["input_ids"].shape[0] > 1:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real_generate(**kwargs)

    monkeypatch.setattr(model, "generate", generate_one_row_only)
    logs = []
    split = automix.generate_samples(
        tok, model, prefix, suffixes, seeds, questions_per_batch=2, max_new_tokens=24, log=logs.append
    )
    assert split == batched
    assert "OOM: AutoMix samples per call lowered to 1" in logs
