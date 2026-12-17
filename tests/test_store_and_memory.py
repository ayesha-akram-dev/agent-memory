from __future__ import annotations

import pytest

from agent_memory import AgentMemory, EpisodicStore, MemoryItem, extractive_summary


def test_adding_assigns_sequential_ids(store):
    assert [i.id for i in store][:2] == ["m0001", "m0002"]


def test_an_explicit_id_is_kept():
    store = EpisodicStore()
    assert store.add("x", item_id="custom").id == "custom"


def test_metadata_is_carried_through():
    store = EpisodicStore()
    assert store.add("x", source="user").meta == {"source": "user"}


def test_the_store_knows_its_length_and_token_cost(store):
    assert len(store) == 4
    assert store.tokens == sum(i.tokens for i in store)


def test_items_can_be_filtered_by_kind(store):
    assert len(store.by_kind("observation")) == 2
    assert len(store.by_kind("decision")) == 1


def test_since_returns_the_tail(store):
    assert [i.id for i in store.since(200)] == ["m0003", "m0004"]


def test_indexing_reaches_one_item(store):
    assert store[0].id == "m0001"


def test_extend_appends_items():
    store = EpisodicStore()
    store.extend([MemoryItem(id="a", text="x"), MemoryItem(id="b", text="y")])
    assert len(store) == 2


def test_search_puts_the_relevant_item_first(store):
    assert store.search("migration users table", now=400, k=1)[0].id == "m0001"


def test_search_honours_k(store):
    assert len(store.search("deploy", now=400, k=2)) == 2


def test_search_on_an_empty_store_is_empty():
    assert EpisodicStore().search("anything", now=0) == []


def test_a_checkpoint_folds_old_items(store):
    summary = store.checkpoint(before=200, force=True)
    assert summary is not None
    assert summary.kind == "summary"
    assert summary.meta["folded"] == 2
    assert len(store) == 3


def test_a_checkpoint_shrinks_the_store():
    store = EpisodicStore()
    for i in range(20):
        store.add(f"Step {i}: a reasonably long observation about what happened "
                  f"during the deploy and why it mattered at the time.", created_at=i)
    before = store.tokens
    assert store.checkpoint(before=100) is not None
    assert store.tokens < before


def test_a_checkpoint_that_would_not_save_tokens_does_nothing():
    store = EpisodicStore()
    store.add("Short.", created_at=0)
    store.add("Also short.", created_at=1)
    before = store.items
    assert store.checkpoint(before=100) is None
    assert store.items == before


def test_an_unprofitable_checkpoint_can_be_forced():
    store = EpisodicStore()
    store.add("Short.", created_at=0)
    store.add("Also short.", created_at=1)
    assert store.checkpoint(before=100, force=True) is not None
    assert len(store) == 1


def test_a_checkpoint_with_nothing_old_enough_returns_none(store):
    assert store.checkpoint(before=0) is None


def test_a_checkpoint_leaves_pinned_items_alone():
    store = EpisodicStore()
    store.add("pinned fact", created_at=0, pinned=True)
    store.add("ordinary note", created_at=0)
    store.checkpoint(before=100, force=True)
    assert any(i.pinned for i in store)


def test_a_checkpoint_can_fold_pinned_items_if_told_to():
    store = EpisodicStore()
    store.add("pinned fact", created_at=0, pinned=True)
    store.checkpoint(before=100, keep_pinned=False, force=True)
    assert not any(i.pinned for i in store)


def test_checkpoints_do_not_fold_each_other(store):
    store.checkpoint(before=400, force=True)
    assert store.checkpoint(before=400, force=True) is None


def test_a_custom_summariser_is_used(store):
    store.checkpoint(before=400, summarise=lambda items: f"{len(items)} things happened")
    assert store.by_kind("summary")[0].text == "4 things happened"


def test_the_store_stays_in_time_order_after_a_checkpoint(store):
    store.checkpoint(before=200, force=True)
    stamps = [i.created_at for i in store]
    assert stamps == sorted(stamps)


def test_the_default_summary_lists_the_important_items():
    items = [
        MemoryItem(id="a", text="Critical thing. More detail.", importance=1.0),
        MemoryItem(id="b", text="Minor thing.", importance=0.1),
    ]
    text = extractive_summary(items)
    assert "Critical thing" in text
    assert "More detail" not in text


def test_the_default_summary_says_what_it_left_out():
    items = [MemoryItem(id=str(i), text=f"Thing {i}.") for i in range(9)]
    assert "4 not listed" in extractive_summary(items)


def test_a_store_round_trips_through_json(store):
    restored = EpisodicStore.from_json(store.to_json())
    assert [i.id for i in restored] == [i.id for i in store]
    assert restored.tokens == store.tokens


def test_pretty_json_parses(store):
    assert len(EpisodicStore.from_json(store.to_json(indent=2))) == 4


def test_context_fits_the_budget(store):
    memory = AgentMemory(store=store)
    assembled = memory.context(budget=20, now=400, query="deploy")
    assert assembled.used <= 20


def test_context_reports_what_it_dropped(store):
    memory = AgentMemory(store=store)
    assembled = memory.context(budget=12, now=400, query="deploy")
    assert assembled.dropped
    assert len(assembled) + len(assembled.dropped) == assembled.considered


def test_context_reports_utilisation(store):
    memory = AgentMemory(store=store)
    assembled = memory.context(budget=200, now=400)
    assert 0.0 < assembled.utilisation <= 1.0


def test_utilisation_of_a_zero_budget_is_zero(store):
    assert AgentMemory(store=store).context(budget=0, now=400).utilisation == 0.0


def test_context_text_joins_the_items(store):
    assembled = AgentMemory(store=store).context(budget=500, now=400)
    assert assembled.text.count("\n\n") == len(assembled) - 1


def test_context_is_iterable(store):
    assembled = AgentMemory(store=store).context(budget=500, now=400)
    assert [i.id for i in assembled] == [i.id for i in assembled.items]


def test_a_tighter_budget_never_holds_more(store):
    memory = AgentMemory(store=store)
    wide = memory.context(budget=500, now=400)
    narrow = memory.context(budget=20, now=400)
    assert len(narrow) <= len(wide)


def test_remember_adds_to_the_store():
    memory = AgentMemory()
    memory.remember("something happened", kind="observation")
    assert len(memory) == 1


def test_forget_before_checkpoints():
    memory = AgentMemory()
    for i in range(20):
        memory.remember(f"Old thing {i}, described at some length so that folding "
                        f"it into a summary is actually worth the tokens.", created_at=i)
    memory.remember("new thing", created_at=500)
    assert memory.forget_before(100) is not None


def test_recall_returns_items(store):
    assert AgentMemory(store=store).recall("migration", now=400, k=2)


def test_the_strategy_can_be_chosen_per_call(store):
    memory = AgentMemory(store=store)
    assert memory.context(budget=20, now=400, strategy="score").used <= 20
    assert memory.context(budget=20, now=400, strategy="optimal").used <= 20


def test_an_unknown_strategy_is_refused(store):
    with pytest.raises(ValueError, match="unknown strategy"):
        AgentMemory(store=store).context(budget=20, now=400, strategy="vibes")
