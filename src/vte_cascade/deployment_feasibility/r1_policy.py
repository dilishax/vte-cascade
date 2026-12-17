"""Standalone draft R1 policy, fixed before CAL; no integration or gold labels.

Certification uses per-request loss ``accept and D`` over all 100 CAL requests.
Its statistical interpretation requires exchangeable CAL and future requests, and
that this single candidate was fixed before examining CAL. Neither is enforced here.
"""

import math
from dataclasses import dataclass
from numbers import Real

from ..core.ltt import PRIMARY_EPSILON, clopper_pearson_upper
from .r1_plan import CAL_SIZE


@dataclass(frozen=True)
class Policy:
    enabled: bool
    losses: int
    upper_bound: float


def _candidate(log_odds, case):
    if case not in ("yes+no", "yes", "no", "neither"):
        raise ValueError("invalid judge case")
    if isinstance(log_odds, bool) or not isinstance(log_odds, Real):
        raise ValueError("missing or invalid judge score")
    if case == "neither":
        if log_odds != -math.inf:
            raise ValueError("neither requires the -inf judge sentinel")
        return False
    if not math.isfinite(log_odds):
        raise ValueError("judge score must be finite")
    return log_odds >= 0


def calibrate(rows):
    """Certify the fixed score >= 0 policy or return a reject-all policy.

    Each CAL row has a unique nonempty string ``id``, ``log_odds``, judge
    ``case``, and binary integer disagreement ``D``. Other fields are ignored.
    """
    if not isinstance(rows, (list, tuple)) or len(rows) != CAL_SIZE:
        raise ValueError(f"CAL must contain exactly {CAL_SIZE} rows")
    ids = set()
    losses = 0
    for row in rows:
        if not isinstance(row, dict) or not {"id", "log_odds", "case", "D"} <= row.keys():
            raise ValueError("malformed CAL row")
        row_id = row["id"]
        if not isinstance(row_id, str) or not row_id.strip() or row_id in ids:
            raise ValueError("CAL ids must be nonempty and unique")
        ids.add(row_id)
        disagreement = row["D"]
        if type(disagreement) is not int or disagreement not in (0, 1):
            raise ValueError("D must be integer 0 or 1")
        losses += _candidate(row["log_odds"], row["case"]) and disagreement == 1
    upper = float(clopper_pearson_upper(losses, CAL_SIZE))
    return Policy(enabled=upper <= PRIMARY_EPSILON, losses=losses, upper_bound=upper)


def route(policy, log_odds, case):
    """Return whether to accept the draft; otherwise route to the teacher."""
    if not isinstance(policy, Policy) or type(policy.enabled) is not bool:
        raise ValueError("invalid policy")
    candidate = _candidate(log_odds, case)
    return policy.enabled and candidate
