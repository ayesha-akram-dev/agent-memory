from __future__ import annotations

import pytest

from agent_memory import MemoryItem, estimate_tokens, terms


def test_tokens_are_computed_from_the_text():
    assert MemoryItem(id="a", text="x" * 400).tokens == 100


def test_an_explicit_token_count_is_respected():
    assert MemoryItem(id="a", text="short", tokens=99).tokens == 99


def test_empty_text_costs_nothing():
    assert estimate_tokens("") == 0


@pytest.mark.parametrize(("text", "expected"), [("a", 1), ("abcd", 1), ("abcde", 2)])
def test_token_estimate_rounds_up(text, expected):
    assert estimate_tokens(text) == expected


def test_importance_is_bounded():
    with pytest.raises(ValueError, match="importance"):
        MemoryItem(id="a", text="x", importance=1.5)


def test_negative_importance_is_refused():
    with pytest.raises(ValueError, match="importance"):
        MemoryItem(id="a", text="x", importance=-0.1)


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown kind"):
        MemoryItem(id="a", text="x", kind="gossip")


def test_terms_are_lowercased_words():
    assert terms("The Users Table, locked!") == ["the", "users", "table", "locked"]


def test_terms_keep_digits():
    assert terms("deploy 14 failed") == ["deploy", "14", "failed"]


def test_term_set_is_deduplicated():
    assert MemoryItem(id="a", text="deploy deploy deploy").term_set == frozenset({"deploy"})


def test_an_item_round_trips():
    original = MemoryItem(id="a", text="hello", kind="fact", created_at=5.0,
                          importance=0.7, pinned=True, meta={"source": "user"})
    assert MemoryItem.from_dict(original.to_dict()) == original


def test_round_trip_preserves_the_token_count():
    original = MemoryItem(id="a", text="x" * 400)
    assert MemoryItem.from_dict(original.to_dict()).tokens == 100
