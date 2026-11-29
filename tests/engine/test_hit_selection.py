"""`linc/engine/hit_selection.py` 单元测试(代码深度检查问题9, 2026-11-29)。"""
import itertools

from linc.core.entities import AlignmentResult
from linc.engine.hit_selection import best_hit_by_pair, hit_rank_key


def _hit(
    q: str, s: str, identity: float = 0.9, coverage: float = 0.9, bitscore: float = 100.0,
) -> AlignmentResult:
    return AlignmentResult(
        query_id=q, subject_id=s, identity=identity,
        query_cover=coverage, subject_cover=coverage,
        evalue=0.0, bitscore=bitscore, alignment_length=100,
    )


def test_empty_input_returns_empty_dict():
    assert best_hit_by_pair([]) == {}


def test_single_direction_hit_is_kept():
    hit = _hit("a", "b")
    assert best_hit_by_pair([hit]) == {frozenset(("a", "b")): hit}


def test_higher_identity_wins_regardless_of_direction_and_order():
    forward = _hit("a", "b", identity=0.6)
    backward = _hit("b", "a", identity=0.9)
    key = frozenset(("a", "b"))
    assert best_hit_by_pair([forward, backward])[key] is backward
    assert best_hit_by_pair([backward, forward])[key] is backward


def test_identity_tie_broken_by_coverage():
    low_cov = _hit("a", "b", identity=0.8, coverage=0.5, bitscore=999.0)
    high_cov = _hit("b", "a", identity=0.8, coverage=0.7, bitscore=1.0)
    key = frozenset(("a", "b"))
    assert best_hit_by_pair([low_cov, high_cov])[key] is high_cov
    assert best_hit_by_pair([high_cov, low_cov])[key] is high_cov


def test_identity_and_coverage_tie_broken_by_bitscore():
    low = _hit("a", "b", identity=0.8, coverage=0.7, bitscore=50.0)
    high = _hit("b", "a", identity=0.8, coverage=0.7, bitscore=80.0)
    key = frozenset(("a", "b"))
    assert best_hit_by_pair([low, high])[key] is high
    assert best_hit_by_pair([high, low])[key] is high


def test_full_tie_broken_by_lexicographic_query_subject():
    forward = _hit("a", "b")
    backward = _hit("b", "a")
    key = frozenset(("a", "b"))
    assert best_hit_by_pair([forward, backward])[key] is forward
    assert best_hit_by_pair([backward, forward])[key] is forward


def test_different_pairs_are_selected_independently():
    ab1, ab2 = _hit("a", "b", identity=0.6), _hit("b", "a", identity=0.7)
    ac = _hit("a", "c", identity=0.5)
    best = best_hit_by_pair([ab1, ac, ab2])
    assert best[frozenset(("a", "b"))] is ab2
    assert best[frozenset(("a", "c"))] is ac
    assert len(best) == 2


def test_result_is_independent_of_input_permutation():
    hits = [
        _hit("a", "b", identity=0.8, coverage=0.6, bitscore=70.0),
        _hit("b", "a", identity=0.8, coverage=0.6, bitscore=70.0),
        _hit("a", "b", identity=0.8, coverage=0.6, bitscore=60.0),
        _hit("b", "a", identity=0.7, coverage=0.9, bitscore=90.0),
    ]
    key = frozenset(("a", "b"))
    expected = best_hit_by_pair(hits)[key]
    assert hit_rank_key(expected) == min(hit_rank_key(h) for h in hits)
    for perm in itertools.permutations(hits):
        assert best_hit_by_pair(perm)[key] is expected
