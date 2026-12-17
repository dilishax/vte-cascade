"""Conservative, isolated UAD checks for Transformers 4.51.3.

Eligibility checks only the named configuration constraints, not whether a model
pair actually runs. Parity is an observation, not a speed or support guarantee.
"""


def eligibility(*, version, target_vocab, assistant_vocab, target_tokenizer,
                assistant_tokenizer, batch_size, num_beams, num_return_sequences,
                use_cache, cache_implementation, stateful):
    if version != "4.51.3":
        return "N/A", "version must be 4.51.3"
    if (
        not isinstance(target_vocab, int)
        or not isinstance(assistant_vocab, int)
        or min(target_vocab, assistant_vocab) <= 0
    ):
        return "N/A", "valid model vocab sizes required"
    if target_vocab == assistant_vocab:
        if assistant_tokenizer:
            return "N/A", "assistant_tokenizer is rejected for equal vocab sizes in 4.51.3"
        return "N/A", "equal vocab sizes select the non-UAD path in 4.51.3"
    if not target_tokenizer or not assistant_tokenizer:
        return "N/A", "both tokenizer objects are required for unequal vocab sizes"
    if batch_size != 1:
        return "N/A", "batch size must be 1"
    if num_beams != 1:
        return "N/A", "beam search is not assisted generation"
    if num_return_sequences != 1:
        return "N/A", "return sequence count must be 1"
    if use_cache is not True:
        return "N/A", "use_cache must be true"
    if cache_implementation in {"static", "hybrid", "sliding_window"}:
        return "N/A", "cache implementation is unsupported for assisted generation"
    if stateful:
        return "N/A", "stateful target models are unsupported"
    return "eligible", "static checks only; runtime support unverified"


def parity(target_ids, assisted_ids, *, eos_ids, error=None):
    """Compare generated target-token IDs, including EOS and sequence length."""
    if error is not None:
        return "N/A", str(error)
    if target_ids is None or assisted_ids is None:
        return "N/A", "missing generation output"
    target_ids, assisted_ids = list(target_ids), list(assisted_ids)
    if not target_ids or not assisted_ids or not eos_ids:
        return "N/A", "empty generation output or EOS ids"
    for ids in (target_ids, assisted_ids):
        if any(token in eos_ids for token in ids[:-1]):
            return "N/A", "tokens follow EOS in generation output"
    if len(target_ids) != len(assisted_ids):
        return "N/A", "generated lengths differ"
    if target_ids != assisted_ids:
        return "N/A", "generated target token IDs differ (including EOS)"
    return "pass", "target token IDs, EOS and length match"


def paired_generate(target, assistant, tokenizer, assistant_tokenizer, input_ids, *, eos_ids, max_new_tokens):
    """Run a batch-one greedy pair; callers must supply the same target prompt.

    Does not inspect eligibility or infer support. Returns N/A on generation or
    malformed-output failures. The caller is responsible for model eval mode,
    compatible device placement, and any other model-specific configuration.
    """
    try:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain one nonempty target prompt")
        if not eos_ids or max_new_tokens < 1:
            raise ValueError("EOS ids and positive max_new_tokens are required")
        prompt = input_ids[0].tolist()
        common = dict(do_sample=False, num_beams=1, num_return_sequences=1,
                      penalty_alpha=None, use_cache=True, return_dict_in_generate=False,
                      eos_token_id=sorted(eos_ids), max_new_tokens=max_new_tokens)
        target_output = target.generate(input_ids=input_ids.clone(), **common)
        assisted_output = target.generate(input_ids=input_ids.clone(), assistant_model=assistant,
                                          tokenizer=tokenizer, assistant_tokenizer=assistant_tokenizer,
                                          **common)
        outputs = []
        for output in (target_output, assisted_output):
            if output.ndim != 2 or output.shape[0] != 1:
                raise ValueError("generate must return one token sequence")
            ids = output[0].tolist()
            if ids[:len(prompt)] != prompt or len(ids) <= len(prompt):
                raise ValueError("generation output lacks the target prompt or generated tokens")
            outputs.append(ids[len(prompt):])
        return parity(*outputs, eos_ids=eos_ids)
    except Exception as exc:
        return "N/A", f"{type(exc).__name__}: {exc}"
