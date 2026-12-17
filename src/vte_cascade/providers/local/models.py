"""Model and tokenizer loading, chat-template prompts, the judge suffix and stop tokens.

Prompts use each model's default chat template with ``add_generation_prompt=True`` and no system
prompt added by us. The Llama-3 templates write a date into their default system block; a fixed
``date_string`` keeps it identical for both models and every run day (Qwen templates ignore it).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...tasks.answers import JUDGE_TEXT, MATH_SUFFIX

LLAMA_DATE_STRING = "26 Jul 2024"
LLAMA_STOP_TOKENS = ["<|eot_id|>", "<|end_of_text|>"]
LLAMA_PAD_TOKEN = "<|finetune_right_pad_id|>"
# The Llama-3 template applies `| trim` to message content; the C8 string comparison allows that.
TEMPLATE_TRIMS_CONTENT = True


@dataclass
class DecodeConfig:
    """Stop ids and the answer-length limit shared by every decoding method.

    Attributes
    ----------
    stop_ids : set of int
        Generation ends at the first of these ids (the id itself is not part of the answer).
    max_new_tokens : int
        Answer-length limit; an answer that reaches it is marked truncated.
    """

    stop_ids: set[int] = field(default_factory=set)
    max_new_tokens: int = 1024


def load_model(model_id: str, device: str, dtype, pad_vocab: int = 0, *, revision: str | None = None):
    """Tokenizer (left padding, pad token set) and causal LM in eval mode with SDPA attention.

    ``pad_vocab`` > 0 resizes the embedding matrix (stand-in tests only: emulate a larger vocabulary).
    """
    import transformers

    pinned = {"revision": revision, "local_files_only": True} if revision else {}
    tokenizer = ensure_pad_token(transformers.AutoTokenizer.from_pretrained(model_id, padding_side="left", **pinned))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map={"": device}, attn_implementation="sdpa", **pinned
    ).eval()
    if pad_vocab and model.config.vocab_size < pad_vocab:
        model.resize_token_embeddings(pad_vocab, mean_resizing=False)
    return tokenizer, model


def stop_ids_for(*pairs) -> set[int]:
    """Stop ids for (tokenizer, model) pairs.

    Llama-3: exactly ``<|eot_id|>`` and ``<|end_of_text|>``. Other models (Qwen): the
    generation-config EOS ids plus the pad id.
    """
    stop: set[int] = set()
    for tokenizer, model in pairs:
        if "<|eot_id|>" in tokenizer.get_vocab():
            stop.update(tokenizer.convert_tokens_to_ids(LLAMA_STOP_TOKENS))
        else:
            stop.update(set(np.atleast_1d(model.generation_config.eos_token_id).tolist()) | {tokenizer.pad_token_id})
    return stop


def ensure_pad_token(tokenizer):
    """Llama has no pad token: use the reserved ``<|finetune_right_pad_id|>`` (else EOS) for left padding."""
    if tokenizer.pad_token_id is None:
        vocab = tokenizer.get_vocab()
        tokenizer.pad_token = LLAMA_PAD_TOKEN if LLAMA_PAD_TOKEN in vocab else tokenizer.eos_token
    return tokenizer


def render_chat(tokenizer, messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Chat-template string with the fixed Llama date."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, date_string=LLAMA_DATE_STRING
    )


def user_prompt_ids(tokenizer, text: str) -> list[int]:
    """Prompt ids of one user turn (template default system block kept, generation prompt added)."""
    return tokenizer(render_chat(tokenizer, [{"role": "user", "content": text}]), add_special_tokens=False).input_ids


def maths_prompt_ids(tokenizer, question: str) -> list[int]:
    """Prompt ids of a maths question with the step-by-step suffix."""
    return user_prompt_ids(tokenizer, question + MATH_SUFFIX)


def judge_suffix_ids(tokenizer, judge: str = JUDGE_TEXT) -> list[int]:
    """Ids that follow the assistant answer in [user, assistant, user: judge] + generation prompt.

    Constant per template; derived with a placeholder answer (Study 2 SPEC 4.3). The verifier input is
    prompt ids + answer ids + these ids (the answer is never re-tokenised).
    """
    placeholder = "ANSWERPLACEHOLDER"
    full = render_chat(
        tokenizer,
        [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": placeholder},
            {"role": "user", "content": judge},
        ],
    )
    prefix = render_chat(tokenizer, [{"role": "user", "content": "Q"}])
    assert full.startswith(
        prefix + placeholder
    ), "chat template does not keep the prompt as a prefix of the judged conversation"
    return tokenizer(full[len(prefix) + len(placeholder) :], add_special_tokens=False).input_ids


def template_prefix_check(tokenizer, user_text: str, prompt_ids, answer_ids, judge_ids) -> dict:
    """Check C8: does [user, assistant: decoded answer, user: judge] tokenise to prompt + answer + judge?

    Returns
    -------
    dict
        ``string_prefix`` (string-level prefix property, after the template trim), ``suffix_ids_equal``
        (judge-suffix ids at the end), ``token_equal`` (full token equality, reported only),
        ``answer_trimmed_by_template``, ``len_full``, ``len_concat``.
    """
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
    full = render_chat(
        tokenizer,
        [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": JUDGE_TEXT},
        ],
    )
    prefix = render_chat(tokenizer, [{"role": "user", "content": user_text}])
    ids = tokenizer(full, add_special_tokens=False).input_ids
    answer_in_template = answer.strip() if TEMPLATE_TRIMS_CONTENT else answer
    return {
        "string_prefix": full == prefix + answer_in_template + tokenizer.decode(judge_ids),
        "answer_trimmed_by_template": TEMPLATE_TRIMS_CONTENT and answer != answer.strip(),
        "suffix_ids_equal": ids[-len(judge_ids) :] == list(judge_ids),
        "token_equal": ids == list(prompt_ids) + list(answer_ids) + list(judge_ids),
        "len_full": len(ids),
        "len_concat": len(prompt_ids) + len(answer_ids) + len(judge_ids),
    }


def greedy_generate_kwargs(tokenizer, max_new_tokens: int) -> dict:
    """HF ``generate`` kwargs for greedy decoding that override every model default
    (Qwen repetition_penalty / top_k, Llama temperature / top_p)."""
    return dict(
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.0,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,
        temperature=None,
        top_p=None,
    )


def cut_at_stop(ids, stop_ids: set[int]) -> tuple[list[int], bool]:
    """(ids before the first stop id, truncated flag = no stop id found)."""
    end = next((k for k, x in enumerate(ids) if x in stop_ids), None)
    return (list(ids), True) if end is None else (list(ids[:end]), False)
