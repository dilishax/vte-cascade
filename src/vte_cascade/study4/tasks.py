"""Study 4 task rules (SPEC 3 and Appendix A): prompts, answer parsing, equality, the P9 score.

MATH-H reuses the Study 2 MATH prompts and parser verbatim (``tasks.answers``). MMLU-PRO is a
zero-shot chain-of-thought prompt in the MMLU-Pro "The answer is (X)" format.
"""

from __future__ import annotations

import math
import re

from ..tasks.answers import JUDGE_TEXT, answers_equal, parse_answer, short_answer_prompt, task_prompt

TASKS = ["math", "mmlu_pro"]
LETTERS = "ABCDEFGHIJ"
MMLU_PRO_COT = (
    'Think step by step, and then finish your answer with "The answer is (X)" '
    "where X is the letter of the correct option."
)
MMLU_PRO_SHORT = 'Give only the letter of the correct option, in the form "The answer is (X)", with no explanation.'
# Frozen: the LAST "answer is (X)" / "answer is X" in the reply; a letter outside the options = missing.
MMLU_PRO_REGEX = re.compile(r"answer is:?\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])", re.IGNORECASE)
MAX_NEW_TOKENS = {"math": 1024, "mmlu_pro": 768}  # draft (SPEC 3)


def mmlu_pro_question(row: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row["options"]))
    return f"{row['question']}\n\nOptions:\n{options}"


def prompt(task: str, row: dict) -> str:
    """Prompt of the draft and of the teacher's generate call G."""
    if task == "math":
        return task_prompt("math", row["question"])
    return f"{mmlu_pro_question(row)}\n\n{MMLU_PRO_COT}"


def short_prompt(task: str, row: dict) -> str:
    """Prompt of the teacher's short-answer call S (P7 and P9)."""
    if task == "math":
        return short_answer_prompt("math", row["question"])
    return f"{mmlu_pro_question(row)}\n\n{MMLU_PRO_SHORT}"


def parse(task: str, text: str | None, n_options: int = 10) -> str | None:
    if task == "math":
        return parse_answer("math", text)
    found = MMLU_PRO_REGEX.findall(text or "")
    letter = found[-1].upper() if found else None
    return letter if letter is not None and LETTERS.index(letter) < n_options else None


def equal(task: str, reference: str | None, answer: str | None) -> bool:
    """Equality of two parsed answers; a missing answer is never equal (so it counts as D = 1)."""
    if task == "math":
        return answers_equal("math", reference, answer)
    return reference is not None and reference == answer


def mean_logprob(record: dict) -> float:
    """P9 score: mean log-probability of the generated content tokens of the S call; -inf (always
    reject) when the reply has no content logprobs."""
    try:
        values = [t["logprob"] for t in record["response"]["choices"][0]["logprobs"]["content"]]
    except (KeyError, IndexError, TypeError):
        values = []
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return sum(values) / len(values) if values else -math.inf


__all__ = ["JUDGE_TEXT", "TASKS", "prompt", "short_prompt", "parse", "equal", "mean_logprob"]
