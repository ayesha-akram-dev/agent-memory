"""How a memory earns its place in the context window.

Three signals, each useful alone and misleading alone:

recency
    What happened last usually matters most, and only usually.
relevance
    Term overlap with the question in front of the agent. Blind to anything
    the question does not name.
importance
    What the writer said at the time. Survives both of the above.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from agent_memory.items import MemoryItem, terms

#: Seconds after which a memory has lost half its recency weight.
DEFAULT_HALF_LIFE = 1800.0

KIND_WEIGHT = {
    "decision": 1.3,
    "fact": 1.2,
    "summary": 1.1,
    "note": 1.0,
    "observation": 1.0,
    "tool_result": 0.8,
}


def recency_score(item: MemoryItem, now: float, half_life: float = DEFAULT_HALF_LIFE) -> float:
    """1.0 for something that just happened, decaying by half every half-life."""
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    age = max(0.0, now - item.created_at)
    return 0.5 ** (age / half_life)


def inverse_document_frequency(items: Sequence[MemoryItem]) -> dict[str, float]:
    """Rare terms carry more signal than common ones."""
    total = len(items)
    if not total:
        return {}
    seen: Counter[str] = Counter()
    for item in items:
        seen.update(item.term_set)
    return {term: math.log(1 + total / count) for term, count in seen.items()}


def relevance_score(
    item: MemoryItem,
    query: str,
    idf: dict[str, float] | None = None,
) -> float:
    """Weighted overlap between the query's terms and the item's, in [0, 1]."""
    wanted = set(terms(query))
    if not wanted:
        return 0.0
    have = item.term_set
    if idf is None:
        return len(wanted & have) / len(wanted)
    total = sum(idf.get(term, 1.0) for term in wanted)
    if total == 0:
        return 0.0
    matched = sum(idf.get(term, 1.0) for term in wanted & have)
    return matched / total


def composite_score(
    item: MemoryItem,
    *,
    now: float,
    query: str = "",
    idf: dict[str, float] | None = None,
    half_life: float = DEFAULT_HALF_LIFE,
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
) -> float:
    """Recency, relevance and importance, blended and weighted by kind."""
    w_recency, w_relevance, w_importance = weights
    score = (
        w_recency * recency_score(item, now, half_life)
        + w_relevance * relevance_score(item, query, idf)
        + w_importance * item.importance
    )
    return score * KIND_WEIGHT.get(item.kind, 1.0)


def rank(
    items: Iterable[MemoryItem],
    *,
    now: float,
    query: str = "",
    half_life: float = DEFAULT_HALF_LIFE,
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
    use_idf: bool = True,
) -> list[tuple[MemoryItem, float]]:
    """Every item with its score, highest first. Ties break on id, for determinism."""
    pool = list(items)
    idf = inverse_document_frequency(pool) if use_idf else None
    scored = [
        (
            item,
            composite_score(
                item, now=now, query=query, idf=idf, half_life=half_life, weights=weights
            ),
        )
        for item in pool
    ]
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    return scored
