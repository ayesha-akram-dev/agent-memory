from __future__ import annotations

import pytest

from agent_memory import EpisodicStore, MemoryItem


def item(id_: str, text: str, **kwargs) -> MemoryItem:
    return MemoryItem(id=id_, text=text, **kwargs)


@pytest.fixture
def store() -> EpisodicStore:
    store = EpisodicStore()
    store.add("The migration locked the users table during deploy.",
              kind="observation", created_at=0, importance=0.9)
    store.add("We decided to run migrations in a maintenance window.",
              kind="decision", created_at=100, importance=1.0)
    store.add("The weather in Lahore is fine today.", created_at=200, importance=0.1)
    store.add("Deploy 14 finished without incident.", kind="observation",
              created_at=300, importance=0.4)
    return store
