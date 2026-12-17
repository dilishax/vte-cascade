"""MATH: the last boxed answer, parsed and compared with ``math_verify``."""

from __future__ import annotations

import functools


def last_boxed_span(text: str) -> tuple[int, int] | None:
    """Character span (start, end) of the content of the last balanced ``\\boxed{...}``, or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    start = end = i + 7
    depth = 1
    while end < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        end += 1
    return (start, end - 1) if depth == 0 else None


def boxed_content(text: str | None) -> str | None:
    """Stripped content of the last ``\\boxed{}``; None if there is none or it is empty."""
    span = last_boxed_span(text or "")
    if span is None:
        return None
    content = text[span[0] : span[1]].strip()
    return content or None


@functools.lru_cache(maxsize=None)
def math_parse(content: str | None) -> tuple | None:
    """``math_verify.parse`` of one boxed content (cached). None if nothing parses."""
    if content is None:
        return None
    from math_verify import parse

    try:
        parsed = parse("\\boxed{" + content + "}")
    except Exception:
        parsed = []
    return tuple(parsed) if parsed else None


@functools.lru_cache(maxsize=None)
def math_equal(reference: str | None, prediction: str | None) -> bool:
    """``math_verify.verify(reference, prediction)``; equal strings are equal without parsing.

    ``reference`` is the gold answer (correctness) or the large model's answer (label D).
    """
    if reference is None or prediction is None:
        return False
    if reference == prediction:
        return True
    parsed_ref, parsed_pred = math_parse(reference), math_parse(prediction)
    if parsed_ref is None or parsed_pred is None:
        return False
    from math_verify import verify

    try:
        return bool(verify(list(parsed_ref), list(parsed_pred)))
    except Exception:
        return False
