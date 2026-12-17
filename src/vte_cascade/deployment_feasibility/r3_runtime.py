"""Pinned local draft identity for R3."""

import json
from pathlib import Path

MODEL_SPEC = Path("configs/advisor-revision/r3_draft_snapshot.json")


def model_spec():
    return json.loads(MODEL_SPEC.read_text())
