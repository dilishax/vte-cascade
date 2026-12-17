"""Validate cached text against explicit provenance; this does not measure timing.

``validate_cached_text(questions, cached_rows, expected, recorded)`` joins by exact
ID and SHA-256 of the UTF-8 question. Both provenance mappings must contain
model_revision, tokenizer_revision, prompt_template_sha256, dtype,
generation_settings, stop_ids, and decode_cap. The returned rows contain only
ID and cached text in question order; cached timing fields are never returned.
Matching metadata is not independent proof that it was recorded truthfully.
"""

import hashlib
import json
import math
import re
from collections.abc import Mapping

_FIELDS = (
    "model_revision",
    "tokenizer_revision",
    "prompt_template_sha256",
    "dtype",
    "generation_settings",
    "stop_ids",
    "decode_cap",
)


def _valid_json(value):
    if value is None:
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (str, bool, int)):
        return not isinstance(value, str) or bool(value.strip())
    if isinstance(value, list):
        return bool(value) and all(_valid_json(item) for item in value)
    if isinstance(value, dict):
        return bool(value) and all(isinstance(k, str) and k.strip() and _valid_json(v) for k, v in value.items())
    return False


def _check_provenance(provenance):
    if not isinstance(provenance, Mapping) or any(field not in provenance for field in _FIELDS):
        raise ValueError("missing provenance")
    for field in ("model_revision", "tokenizer_revision", "dtype"):
        if not isinstance(provenance[field], str) or not provenance[field].strip():
            raise ValueError(f"invalid {field}")
    digest = provenance["prompt_template_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid prompt_template_sha256")
    settings = provenance["generation_settings"]
    if not isinstance(settings, dict) or not _valid_json(settings):
        raise ValueError("invalid generation_settings")
    stops = provenance["stop_ids"]
    if not isinstance(stops, list) or not stops or any(type(i) is not int or i < 0 for i in stops):
        raise ValueError("invalid stop_ids")
    if type(provenance["decode_cap"]) is not int or provenance["decode_cap"] <= 0:
        raise ValueError("invalid decode_cap")
    return json.dumps({key: provenance[key] for key in _FIELDS}, sort_keys=True, allow_nan=False)


def _index(rows, name):
    result = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"invalid {name} id")
        if row["id"] in result:
            raise ValueError(f"duplicate {name} id: {row['id']}")
        result[row["id"]] = row
    if not result:
        raise ValueError(f"empty {name}")
    return result


def validate_cached_text(questions, cached_rows, expected, recorded):
    """Return strictly paired cached text; raise ValueError on any missing or mismatched evidence."""
    if _check_provenance(expected) != _check_provenance(recorded):
        raise ValueError("provenance mismatch")
    source = _index(questions, "question")
    cache = _index(cached_rows, "cache")
    if source.keys() != cache.keys():
        raise ValueError("missing or extra paired IDs")
    result = []
    for qid, question in source.items():
        text = question.get("question")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"invalid question: {qid}")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = cache[qid]
        if question.get("question_sha256") != digest or row.get("question_sha256") != digest:
            raise ValueError(f"question SHA-256 mismatch: {qid}")
        if not isinstance(row.get("text"), str):
            raise ValueError(f"missing cached text: {qid}")
        result.append({"id": qid, "text": row["text"]})
    return result
