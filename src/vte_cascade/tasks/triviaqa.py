"""TriviaQA: normalised short answers (official SQuAD-style normalisation)."""

from __future__ import annotations

import re
import string

from .math import boxed_content

_TEXT_WRAPPER = re.compile(r"\\(?:text|textbf|textit|mathrm|mbox)\{([^{}]*)\}")


def triviaqa_normalize(text: str) -> str:
    """Official TriviaQA/SQuAD normalisation after removing LaTeX text wrappers.

    Lower case, punctuation (and curly quotes) to spaces, articles removed, spaces collapsed.
    """
    text = _TEXT_WRAPPER.sub(r"\1", text).replace("_", " ").lower()
    text = "".join(" " if ch in set(string.punctuation + "‘’´`") else ch for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def triviaqa_answer(text: str | None) -> str | None:
    """Normalised last boxed content, else the normalised first line of the reply."""
    content = boxed_content(text)
    if content is None:
        content = (text or "").strip().split("\n")[0]
    normalized = triviaqa_normalize(content)
    return normalized or None
