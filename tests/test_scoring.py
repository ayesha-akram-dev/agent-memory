from __future__ import annotations

import pytest

from agent_memory import (
    DEFAULT_HALF_LIFE,
    composite_score,
    inverse_document_frequency,
    rank,
    recency_score,
    relevance_score,
)
from conftest import item


def test_something_that_just_happened_scores_one():
    assert recency_score(item("a", "x", created_at=100), now=100) == 1.0


def test_one_half_life_halves_the_score():
    scored = recency_score(item("a", "x", created_at=0), now=DEFAULT_HALF_LIFE)
    assert scored == pytest.approx(0.5)


def test_two_half_lives_quarter_it():
    scored = recency_score(item("a", "x", created_at=0), now=2 * DEFAULT_HALF_LIFE)
    assert scored == pytest.approx(0.25)


def test_a_future_timestamp_does_not_exceed_one():
    assert recency_score(item("a", "x", created_at=200), now=100) == 1.0


def test_half_life_must_be_positive():
    with pytest.raises(ValueError, match="half_life"):
        recency_score(item("a", "x"), now=1, half_life=0)


def test_an_empty_query_is_never_relevant():
    assert relevance_score(item("a", "anything"), "") == 0.0


def test_full_overlap_scores_one():
    assert relevance_score(item("a", "the users table"), "users table") == 1.0


def test_partial_overlap_scores_in_between():
    score = relevance_score(item("a", "the users table"), "users index")
    assert 0.0 < score < 1.0


def test_no_overlap_scores_zero():
    assert relevance_score(item("a", "weather"), "database migration") == 0.0


def test_idf_makes_a_rare_term_count_for_more():
    pool = [item(str(i), "common word here") for i in range(9)]
    pool.append(item("rare", "common word unicorn"))
    idf = inverse_document_frequency(pool)
    assert idf["unicorn"] > idf["common"]


def test_idf_of_an_empty_pool_is_empty():
    assert inverse_document_frequency([]) == {}


def test_matching_the_rare_half_of_a_query_beats_matching_the_common_half():
    pool = [item(str(i), "deploy failed again") for i in range(9)]
    rare = item("rare", "unicorn sighting")
    pool.append(rare)
    idf = inverse_document_frequency(pool)
    common_match = relevance_score(pool[0], "deploy unicorn", idf)
    rare_match = relevance_score(rare, "deploy unicorn", idf)
    assert rare_match > common_match


def test_a_one_term_query_is_all_or_nothing():
    # Relevance measures how much of the query an item covers, so a single
    # matched term covers all of it however common that term is.
    pool = [item("a", "deploy failed")]
    idf = inverse_document_frequency(pool)
    assert relevance_score(pool[0], "deploy", idf) == 1.0


def test_relevance_against_a_query_of_unknown_terms_is_zero():
    pool = [item("a", "deploy failed")]
    idf = inverse_document_frequency(pool)
    assert relevance_score(pool[0], "zebra", idf) == 0.0


def test_composite_blends_all_three_signals():
    fresh_irrelevant = item("a", "weather", created_at=100, importance=0.1)
    stale_relevant = item("b", "users table lock", created_at=0, importance=0.1)
    now = 100.0
    assert composite_score(fresh_irrelevant, now=now, query="users table") < composite_score(
        stale_relevant, now=now, query="users table"
    )


def test_a_decision_outweighs_a_tool_result_all_else_equal():
    decision = item("a", "same text here", kind="decision", created_at=0)
    tool = item("b", "same text here", kind="tool_result", created_at=0)
    assert composite_score(decision, now=0) > composite_score(tool, now=0)


def test_weights_change_the_answer():
    recent = item("a", "nothing in common", created_at=100)
    relevant = item("b", "users table", created_at=0)
    pool = [recent, relevant]
    by_recency = rank(pool, now=100, query="users table", weights=(1.0, 0.0, 0.0))
    by_relevance = rank(pool, now=100, query="users table", weights=(0.0, 1.0, 0.0))
    assert by_recency[0][0].id == "a"
    assert by_relevance[0][0].id == "b"


def test_rank_is_sorted_high_to_low():
    pool = [item(str(i), f"text {i}", created_at=i) for i in range(5)]
    scores = [score for _, score in rank(pool, now=5)]
    assert scores == sorted(scores, reverse=True)


def test_rank_breaks_ties_deterministically():
    pool = [item("b", "same", created_at=0), item("a", "same", created_at=0)]
    assert [i.id for i, _ in rank(pool, now=0)] == ["a", "b"]


def test_rank_covers_every_item():
    pool = [item(str(i), f"text {i}") for i in range(7)]
    assert len(rank(pool, now=0)) == 7
