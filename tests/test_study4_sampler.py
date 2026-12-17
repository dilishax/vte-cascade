"""Study 4 sampler: exposure by ID and normalized text, dedup, seeded blocks, overlap audit."""

import pytest

from vte_cascade.study4 import sampler


def rows(texts, prefix="q"):
    return [{"id": f"{prefix}:{i}", "question": t, "level": "Level 4"} for i, t in enumerate(texts)]


def test_eligible_excludes_by_id_text_and_duplicates():
    src = rows(["A b", "c", "d", "  A   B ", "e"]) + [{"id": "q:9", "question": "f", "level": "Level 1"}]
    exposed = [{"id": "q:1", "question": "zzz"}, {"id": "other", "question": "D"}]
    pool, counts = sampler.eligible(src, exposed, sampler.LEVELS)
    assert [r["id"] for r in pool] == ["q:0", "q:4"]  # q:1 by id, q:2 by text, q:3 duplicate of q:0 (casefold, spaces)
    assert counts == {
        "source": 6,
        "in_levels": 5,
        "excluded_by_id": 1,
        "excluded_by_text": 1,
        "duplicates_dropped": 1,
        "eligible": 2,
    }


def test_nfkc_normalization():
    pool, counts = sampler.eligible(rows(["ﬁve", "five"]), [])  # the ligature is NFKC-equal to "fi"
    assert counts["duplicates_dropped"] == 1


def test_blocks_are_seeded_and_disjoint():
    pool, _ = sampler.eligible(rows([f"question {i}" for i in range(4000)]), [])
    a = sampler.cut(pool, sampler.DEV_BLOCKS + sampler.confirm_blocks("b1"))
    assert a == sampler.cut(pool, sampler.DEV_BLOCKS + sampler.confirm_blocks("b1"))
    ids = [r["id"] for b in a.values() for r in b]
    assert len(ids) == len(set(ids)) == 2710
    with pytest.raises(ValueError):
        sampler.cut(pool[:100], sampler.DEV_BLOCKS)


def test_b1_sizes():
    assert sampler.b1_sizes(2691) == [("b1_cal", 300), ("b1_test", 2000)]
    assert sampler.b1_sizes(2000) == [("b1_cal", 300), ("b1_test", 1700)]
    with pytest.raises(ValueError):
        sampler.b1_sizes(1700)


def test_overlap_audit():
    pool, _ = sampler.eligible(rows([f"x{i}" for i in range(50)]), [])
    blocks = {"t": sampler.cut(pool, [("a", 10), ("b", 10)])}
    assert sampler.overlap_audit(blocks, [])["ok"]
    exposed = [
        {"id": "elsewhere", "question": next(r["question"] for r in pool if r["id"] == blocks["t"]["a"][0]["id"])}
    ]
    assert sampler.overlap_audit(blocks, exposed)["exposed_text"] == 1
    blocks["u"] = {"c": blocks["t"]["a"][:1]}
    audit = sampler.overlap_audit(blocks, [])
    assert not audit["ok"] and audit["repeated_id"] == 1 and audit["repeated_text"] == 1
