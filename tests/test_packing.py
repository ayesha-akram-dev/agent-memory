from __future__ import annotations

import pytest

from agent_memory import (
    MemoryItem,
    pack,
    pack_by_density,
    pack_by_score,
    pack_optimal,
    total_tokens,
    total_value,
)


def sized(id_: str, tokens: int, value: float, **kwargs) -> tuple[MemoryItem, float]:
    return (MemoryItem(id=id_, text="x" * (tokens * 4), **kwargs), value)


def test_everything_fits_when_the_budget_is_large():
    scored = [sized("a", 10, 1.0), sized("b", 10, 2.0)]
    assert len(pack_by_score(scored, 100)) == 2


def test_nothing_fits_in_a_zero_budget():
    assert pack_by_score([sized("a", 10, 1.0)], 0) == []


def test_score_packing_takes_the_best_item_first():
    scored = [sized("cheap", 5, 1.0), sized("best", 20, 9.0)]
    assert [i.id for i in pack_by_score(scored, 20)] == ["best"]


def test_density_packing_prefers_value_per_token():
    # "best" is worth more; three "cheap" items are worth more per token.
    scored = [sized("c1", 5, 3.5), sized("c2", 5, 3.5), sized("c3", 5, 3.5), sized("best", 20, 9.0)]
    chosen = {i.id for i in pack_by_density(scored, 20)}
    assert chosen == {"c1", "c2", "c3"}
    assert total_value(pack_by_density(scored, 20), scored) > total_value(
        pack_by_score(scored, 20), scored
    )


def test_density_never_exceeds_the_budget():
    scored = [sized(str(i), 7, float(i)) for i in range(20)]
    assert total_tokens(pack_by_density(scored, 50)) <= 50


def test_score_packing_keeps_filling_after_a_skip():
    scored = [sized("big", 30, 9.0), sized("small", 5, 1.0)]
    assert [i.id for i in pack_by_score(scored, 10)] == ["small"]


def test_optimal_finds_what_greedy_misses():
    # Budget 10: greedy-by-score takes the 6-token item worth 7 and then cannot
    # fit the second; the optimal pair is the two 5-token items worth 6 each.
    scored = [sized("a", 6, 7.0), sized("b", 5, 6.0), sized("c", 5, 6.0)]
    best = pack_optimal(scored, 10)
    assert {i.id for i in best} == {"b", "c"}
    assert total_value(best, scored) > total_value(pack_by_score(scored, 10), scored)


def test_optimal_is_at_least_as_good_as_both_heuristics():
    scored = [sized(str(i), 3 + (i % 7), float(1 + (i * 37) % 11)) for i in range(25)]
    for budget in (10, 25, 40, 60):
        best = total_value(pack_optimal(scored, budget), scored)
        assert best >= total_value(pack_by_density(scored, budget), scored) - 1e-9
        assert best >= total_value(pack_by_score(scored, budget), scored) - 1e-9


def test_optimal_respects_the_budget():
    scored = [sized(str(i), 4, float(i)) for i in range(12)]
    assert total_tokens(pack_optimal(scored, 17)) <= 17


def test_optimal_respects_the_budget_when_buckets_are_coarse():
    # Rounding bucketed costs down understates every item and overruns the
    # budget by the accumulated difference.
    scored = [sized(str(i), 14, float(1 + i % 5)) for i in range(40)]
    for budget in (50, 120, 300):
        chosen = pack_optimal(scored, budget, resolution=5)
        assert total_tokens(chosen) <= budget


def test_coarse_buckets_are_never_better_than_exact():
    scored = [sized(str(i), 7 + (i % 9), float(1 + (i * 13) % 7)) for i in range(30)]
    exact = total_value(pack_optimal(scored, 100, resolution=1), scored)
    coarse = total_value(pack_optimal(scored, 100, resolution=5), scored)
    assert coarse <= exact + 1e-9


def test_optimal_of_a_zero_budget_is_empty():
    assert pack_optimal([sized("a", 1, 1.0)], 0) == []


def test_optimal_skips_items_that_cannot_ever_fit():
    scored = [sized("huge", 100, 50.0), sized("small", 4, 1.0)]
    assert [i.id for i in pack_optimal(scored, 10)] == ["small"]


def test_pinned_items_come_first():
    scored = [sized("loose", 10, 9.0), sized("pin", 10, 0.1, pinned=True)]
    assert [i.id for i in pack(scored, 10, chronological=False)] == ["pin"]


def test_pinning_can_be_switched_off():
    scored = [sized("loose", 10, 9.0), sized("pin", 10, 0.1, pinned=True)]
    chosen = pack(scored, 10, pinned_first=False, chronological=False)
    assert [i.id for i in chosen] == ["loose"]


def test_pinned_items_beyond_the_budget_are_dropped_oldest_first():
    scored = [
        sized("old", 10, 1.0, pinned=True, created_at=0),
        sized("new", 10, 1.0, pinned=True, created_at=100),
    ]
    assert [i.id for i in pack(scored, 10)] == ["old"]


def test_the_result_is_chronological_by_default():
    scored = [sized("late", 4, 9.0, created_at=100), sized("early", 4, 1.0, created_at=0)]
    assert [i.id for i in pack(scored, 100)] == ["early", "late"]


def test_chronology_can_be_switched_off():
    scored = [sized("late", 4, 9.0, created_at=100), sized("early", 4, 1.0, created_at=0)]
    assert [i.id for i in pack(scored, 100, chronological=False)] == ["late", "early"]


def test_a_negative_budget_is_refused():
    with pytest.raises(ValueError, match="negative"):
        pack([], -1)


def test_an_unknown_strategy_lists_the_known_ones():
    with pytest.raises(ValueError, match="density"):
        pack([], 10, strategy="vibes")


def test_total_value_ignores_items_that_were_not_scored():
    scored = [sized("a", 4, 2.0)]
    stray = MemoryItem(id="zzz", text="unscored")
    assert total_value([stray], scored) == 0.0


def test_total_tokens_of_nothing_is_zero():
    assert total_tokens([]) == 0
