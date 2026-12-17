"""Prompts, answer parsing, answer equality and the disagreement label (Study 2 SPEC Sections 2.2-2.4)."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .gsm8k import extract_number, numbers_equal
from .math import boxed_content, math_equal
from .triviaqa import triviaqa_answer

MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
JUDGE_TEXT = "Check the solution above. Is its final answer correct? Reply with only Yes or No."
DATASETS = ["gsm8k", "math", "triviaqa"]


def task_prompt(dataset: str, question: str) -> str:
    """User-turn prompt that asks for a full answer (SPEC 2.2).

    Parameters
    ----------
    dataset : {"gsm8k", "math", "triviaqa"}
    question : str
        Question text from the dataset.

    Returns
    -------
    str
        Maths: question + step-by-step suffix. TriviaQA: short-phrase instruction + question.
    """
    if dataset == "triviaqa":
        return (
            "Answer the following question with a short phrase only, and put it within \\boxed{}."
            f"\nQuestion: {question}"
        )
    return question + MATH_SUFFIX


def short_answer_prompt(dataset: str, question: str) -> str:
    """User-turn prompt of the large short-answer rival (method P7, SPEC 2.2)."""
    if dataset == "triviaqa":
        return task_prompt(dataset, question)
    return f"{question}\nGive only the final answer within \\boxed{{}}, with no explanation."


# ---------------------------------------------------------------- dataset-generic interface
def parse_answer(dataset: str, text: str | None) -> Any:
    """Final answer of a reply.

    Returns
    -------
    float, str or None
        GSM8K: float. MATH: boxed content string. TriviaQA: normalised string. None if no answer.
    """
    if dataset == "gsm8k":
        return extract_number(text or "")
    if dataset == "math":
        return boxed_content(text)
    return triviaqa_answer(text)


def answers_equal(dataset: str, reference: Any, answer: Any) -> bool:
    """Equality of two parsed answers; ``reference`` is the large-model (or gold) side."""
    if dataset == "gsm8k":
        return numbers_equal(reference, answer)
    if dataset == "math":
        return math_equal(reference, answer)
    return reference is not None and answer is not None and reference == answer


def is_correct(dataset: str, answer: Any, gold: Any) -> bool:
    """Correctness against gold: GSM8K float, MATH boxed string, TriviaQA list of normalised aliases."""
    if dataset == "triviaqa":
        return answer is not None and answer in set(gold)
    return answers_equal(dataset, gold, answer)


def disagreement_label(dataset: str, small_answer: Any, large_answer: Any) -> int:
    """Label-free loss label D = 1{small answer != large answer or either is None} (SPEC 2.3)."""
    return 0 if answers_equal(dataset, large_answer, small_answer) else 1


# ---------------------------------------------------------------- V5 log-odds (SPEC 2.4)
def yes_no_log_odds(top_tokens: Sequence[tuple[str, float]]) -> tuple[float, str]:
    """Log P("yes") - log P("no") from a list of top tokens.

    Parameters
    ----------
    top_tokens : sequence of (token_text, logprob)
        The returned top tokens of one judge reply (API ``top_logprobs`` or the local top-20).

    Returns
    -------
    log_odds : float
        Probabilities of all tokens whose stripped, lower-cased text is "yes" (or "no") are summed.
        If only one side appears, the smallest returned log-probability stands in for the other
        side (conservative). If neither appears, -inf ("always reject").
    case : {"yes+no", "yes", "no", "neither"}
    """
    yes = [lp for tok, lp in top_tokens if tok.strip().lower() == "yes"]
    no = [lp for tok, lp in top_tokens if tok.strip().lower() == "no"]
    if not yes and not no:
        return -math.inf, "neither"
    floor = min(lp for _, lp in top_tokens)

    def logsumexp(values: list[float]) -> float:
        return max(values) + math.log(sum(math.exp(x - max(values)) for x in values))

    log_odds = (logsumexp(yes) if yes else floor) - (logsumexp(no) if no else floor)
    return log_odds, ("yes+no" if yes and no else "yes" if yes else "no")
