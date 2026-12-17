import copy
import hashlib

import pytest

from vte_cascade.deployment_feasibility.r1_cache import validate_cached_text


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def inputs():
    provenance = {
        "model_revision": "model-commit",
        "tokenizer_revision": "tokenizer-commit",
        "prompt_template_sha256": sha("template"),
        "dtype": "float16",
        "generation_settings": {"do_sample": False, "temperature": 0.0},
        "stop_ids": [1, 2],
        "decode_cap": 128,
    }
    questions = [
        {"id": f"train:{i}", "question": f"question {i}", "question_sha256": sha(f"question {i}")} for i in range(2)
    ]
    cache = [
        {"id": row["id"], "question_sha256": row["question_sha256"], "text": f"answer {i}", "latency_s": 99}
        for i, row in enumerate(questions)
    ]
    return questions, cache, provenance


def test_joins_by_id_and_returns_only_cached_text_not_timing(inputs):
    questions, cache, provenance = inputs
    result = validate_cached_text(questions, list(reversed(cache)), provenance, copy.deepcopy(provenance))
    assert result == [{"id": "train:0", "text": "answer 0"}, {"id": "train:1", "text": "answer 1"}]


@pytest.mark.parametrize(
    "field",
    [
        "model_revision",
        "tokenizer_revision",
        "prompt_template_sha256",
        "dtype",
        "generation_settings",
        "stop_ids",
        "decode_cap",
    ],
)
@pytest.mark.parametrize("side", ["expected", "cached"])
def test_missing_provenance_fails_closed(inputs, field, side):
    questions, cache, provenance = inputs
    expected, actual = copy.deepcopy(provenance), copy.deepcopy(provenance)
    del (expected if side == "expected" else actual)[field]
    with pytest.raises(ValueError):
        validate_cached_text(questions, cache, expected, actual)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_revision", "other"),
        ("tokenizer_revision", "other"),
        ("prompt_template_sha256", sha("other")),
        ("dtype", "float32"),
        ("generation_settings", {"do_sample": True, "temperature": 0.0}),
        ("stop_ids", [1, 3]),
        ("decode_cap", 129),
    ],
)
def test_mismatched_provenance_fails(inputs, field, value):
    questions, cache, provenance = inputs
    actual = copy.deepcopy(provenance)
    actual[field] = value
    with pytest.raises(ValueError):
        validate_cached_text(questions, cache, provenance, actual)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_question",
        "duplicate_cache",
        "missing_cache",
        "extra_cache",
        "wrong_hash",
        "wrong_question",
        "missing_text",
        "empty_provenance",
    ],
)
def test_bad_pairs_fail(inputs, fault):
    questions, cache, provenance = inputs
    if fault == "duplicate_question":
        questions.append(copy.deepcopy(questions[0]))
    elif fault == "duplicate_cache":
        cache.append(copy.deepcopy(cache[0]))
    elif fault == "missing_cache":
        cache.pop()
    elif fault == "extra_cache":
        cache[0]["id"] = "train:999"
    elif fault == "wrong_hash":
        cache[0]["question_sha256"] = sha("other")
    elif fault == "wrong_question":
        questions[0]["question"] = "changed"
    elif fault == "missing_text":
        del cache[0]["text"]
    else:
        provenance["model_revision"] = ""
    with pytest.raises(ValueError):
        validate_cached_text(questions, cache, provenance, copy.deepcopy(provenance))
