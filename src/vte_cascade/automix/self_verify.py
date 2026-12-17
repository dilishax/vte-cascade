"""AutoMix-style few-shot self-verification of the small model (method P10, Study 3 SPEC Sections 3.6 and 4).

Source: AutoMix (Aggarwal et al., NeurIPS 2024), https://github.com/automix-llm/automix, commit
531af3ee3c4e4f4a53da1ffbc91dec4d6bb73781, ``colabs/Step2_SelfVerify.ipynb``: ``verifier_prompt``,
``run_verification(temperature=1.0, n=8, stop='---', max_tokens=250)`` and ``compute_fraction_correct``; paper
arXiv 2310.12963v5, Appendix B ("we generate eight samples per question (temperature = 1)").
Adaptation (SPEC_DEVIATIONS D1, D2): no context; four DEV examples chosen by the SPEC 3.6 rule with a fixed neutral
evaluation sentence; raw text completion; the score is the share of samples that say "correct". AutoMix's own
meta-verifier routing is not used: the score goes through the same LTT as every other method.
"""

from __future__ import annotations

import copy

import numpy as np

K_PRIMARY = 8
K_CODE_SENSITIVITY = 32
TEMPERATURE = 1.0
TOP_P = 1.0
MAX_NEW_TOKENS = 250
STOP = "---"
INSTRUCTION = (
    "Instruction: Your task is to evaluate if the AI Generated Answer is correct, based on the question. "
    "Provide the judgement and reasoning for each case. Choose between Correct or Incorrect."
)
EVALUATION_TEXT = {
    True: "The answer solves the question as asked.",
    False: "The answer does not solve the question as asked.",
}


def _block(question: str, answer: str) -> str:
    return f"Question: {question}\n\nAI Generated Answer: {answer.strip()}\n\n{INSTRUCTION}\n\nEvaluation:"


def few_shot_prefix(examples: list[dict]) -> str:
    """Few-shot part of the prompt: each example = ``question``, ``answer`` (full small reply), ``correct``."""
    parts = []
    for ex in examples:
        decision = "Correct" if ex["correct"] else "Incorrect"
        parts.append(
            f"{_block(ex['question'], ex['answer'])} {EVALUATION_TEXT[bool(ex['correct'])]}\n\n"
            f"Verification Decision: The AI generated answer is {decision}.\n\n---\n\n"
        )
    return "".join(parts)


def verifier_prompt(prefix: str, question: str, answer: str) -> str:
    """Full prompt of one question: few-shot prefix + the question and the small reply, ending at "Evaluation:"."""
    return prefix + _block(question, answer)


def choose_few_shot(dev_rows: list[dict], correct_key: str = "Zs", n_each: int = 2) -> list[int]:
    """SPEC 3.6: indices of the first two DEV items with a correct small answer and the first two with a wrong
    one (by Z), returned in DEV order."""
    right = [i for i, r in enumerate(dev_rows) if r[correct_key]][:n_each]
    wrong = [i for i, r in enumerate(dev_rows) if not r[correct_key]][:n_each]
    if len(right) < n_each or len(wrong) < n_each:
        raise ValueError(f"DEV has too few correct ({len(right)}) or wrong ({len(wrong)}) small answers for few-shot")
    return sorted(right + wrong)


def cut_at_stop(text: str) -> str:
    return text.split(STOP)[0]


def fraction_correct(samples: list[str]) -> float:
    """Official ``compute_fraction_correct``: correct / valid, valid = contains "the ai generated answer is";
    0 if no sample is valid."""
    valid = [s for s in samples if "the ai generated answer is" in s.lower()]
    if not valid:
        return 0.0
    return sum("the ai generated answer is correct" in s.lower() for s in valid) / len(valid)


def generate_samples(
    tokenizer,
    model,
    prefix: str,
    suffixes: list[str],
    seeds: list[list[int]],
    questions_per_batch: int = 4,
    max_new_tokens: int = MAX_NEW_TOKENS,
    log=print,
) -> list[list[str]]:
    """Sampled verification texts (temperature 1, cut at "---") for each suffix, one seed per sample.

    The few-shot prefix is prefilled once; its KV cache is copied for every row of a batch of
    ``questions_per_batch`` questions x k samples. Suffixes are left-padded *after* the prefix; positions skip the
    padding through the attention mask. Out-of-memory halves the number of questions per batch; at one question it
    halves the number of that question's samples per ``generate`` call. Each sample keeps its own seed; as with any
    change of batch size, half-precision rounding can still change a sampled token.
    """
    import torch
    import transformers

    from ..providers.local.generation import SeededSampler

    device = model.device
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    with torch.no_grad():
        prefix_cache = (
            model(torch.tensor([prefix_ids], device=device), use_cache=True).past_key_values if prefix_ids else None
        )
    suffix_ids = [tokenizer(s, add_special_tokens=False).input_ids for s in suffixes]
    order = list(np.argsort([-len(s) for s in suffix_ids], kind="stable"))
    out: list[list[str] | None] = [None] * len(suffixes)
    rows_per_call = None  # set only after out-of-memory at one question per batch
    i = 0
    while i < len(order):
        batch = order[i : i + questions_per_batch]
        rows = [(q, s) for q in batch for s in seeds[q]]
        width = max(len(suffix_ids[q]) for q in batch)
        ids = torch.full((len(rows), len(prefix_ids) + width), tokenizer.pad_token_id, device=device)
        mask = torch.zeros_like(ids)
        for b, (q, _) in enumerate(rows):
            ids[b, : len(prefix_ids)] = torch.tensor(prefix_ids)
            ids[b, ids.shape[1] - len(suffix_ids[q]) :] = torch.tensor(suffix_ids[q])
            mask[b, : len(prefix_ids)] = 1
            mask[b, ids.shape[1] - len(suffix_ids[q]) :] = 1
        step = rows_per_call or len(rows)
        texts = []
        try:
            for c in range(0, len(rows), step):
                part = rows[c : c + step]
                cache = None
                if prefix_cache is not None:
                    cache = copy.deepcopy(prefix_cache)
                    cache.batch_repeat_interleave(len(part))
                generated = model.generate(
                    input_ids=ids[c : c + step],
                    attention_mask=mask[c : c + step],
                    past_key_values=cache,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.0,
                    top_k=None,
                    top_p=None,
                    temperature=None,
                    pad_token_id=tokenizer.pad_token_id,
                    stop_strings=[STOP],
                    tokenizer=tokenizer,
                    logits_processor=transformers.LogitsProcessorList(
                        [SeededSampler([s for _, s in part], TEMPERATURE, TOP_P)]
                    ),
                )
                texts += tokenizer.batch_decode(generated[:, ids.shape[1] :], skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            cache = generated = None
            torch.cuda.empty_cache()
            if questions_per_batch > 1:
                questions_per_batch //= 2
                log(f"OOM: AutoMix questions per batch lowered to {questions_per_batch}")
            else:
                assert step > 1, "OOM at one sample per call"
                rows_per_call = step // 2
                log(f"OOM: AutoMix samples per call lowered to {rows_per_call}")
            continue
        for q in batch:
            out[q] = [cut_at_stop(texts[b]) for b, (q2, _) in enumerate(rows) if q2 == q]
        i += len(batch)
        log(f"  automix {i}/{len(order)} (questions per batch {questions_per_batch})")
    return out
