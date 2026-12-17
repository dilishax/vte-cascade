"""GSM8K: numeric answers and the gold number."""

from __future__ import annotations

import math
import re

from .math import last_boxed_span

NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_number(text: str) -> float | None:
    """Parse a number after removing commas, dollar signs, spaces and a trailing period.

    Returns None for text that is not a finite number.
    """
    text = text.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def extract_number(text: str) -> float | None:
    """GSM8K answer: the last boxed number, else the last number in the text.

    If the boxed content is not a number, the last number inside the box is used.
    """
    span = last_boxed_span(text)
    if span:
        content = text[span[0] : span[1]]
        value = to_number(content)
        if value is None:
            numbers = NUMBER_PATTERN.findall(content)
            value = to_number(numbers[-1]) if numbers else None
        return value
    numbers = NUMBER_PATTERN.findall(text)
    return to_number(numbers[-1]) if numbers else None


def numbers_equal(a: float | None, b: float | None) -> bool:
    """True iff both answers parsed and differ by less than 1e-6."""
    return a is not None and b is not None and abs(a - b) < 1e-6


def gsm8k_gold(answer_field: str) -> float | None:
    """Gold number of a GSM8K ``answer`` field (text after ``####``)."""
    return to_number(answer_field.split("####")[-1].strip())
