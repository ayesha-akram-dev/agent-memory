"""Choosing what fits.

Assembling a context under a token budget is a knapsack problem, and the
obvious answer to it is the wrong one. Sorting by score and taking from the
top spends the budget on whatever is most valuable *per item*; what a budget
rewards is whatever is most valuable *per token*.

Three strategies are implemented. ``optimal`` is exact dynamic programming -
too slow for a hot path, exactly right as a yardstick, and the only honest way
to say how much the cheap strategies leave behind.
"""

from __future__ import annotations

from collections.abc import Sequence

from agent_memory.items import MemoryItem


def _split_pinned(
    scored: Sequence[tuple[MemoryItem, float]],
) -> tuple[list[tuple[MemoryItem, float]], list[tuple[MemoryItem, float]]]:
    pinned = [pair for pair in scored if pair[0].pinned]
    rest = [pair for pair in scored if not pair[0].pinned]
    return pinned, rest


def pack_by_score(
    scored: Sequence[tuple[MemoryItem, float]], budget: int
) -> list[MemoryItem]:
    """Highest score first, skipping anything that no longer fits."""
    chosen: list[MemoryItem] = []
    spent = 0
    for item, _ in sorted(scored, key=lambda pair: (-pair[1], pair[0].id)):
        if spent + item.tokens <= budget:
            chosen.append(item)
            spent += item.tokens
    return chosen


def pack_by_density(
    scored: Sequence[tuple[MemoryItem, float]], budget: int
) -> list[MemoryItem]:
    """Highest score *per token* first. The cheap strategy that works."""
    ordered = sorted(
        scored,
        key=lambda pair: (-(pair[1] / max(pair[0].tokens, 1)), pair[0].id),
    )
    chosen: list[MemoryItem] = []
    spent = 0
    for item, _ in ordered:
        if spent + item.tokens <= budget:
            chosen.append(item)
            spent += item.tokens
    return chosen


def pack_optimal(
    scored: Sequence[tuple[MemoryItem, float]], budget: int, *, resolution: int = 1
) -> list[MemoryItem]:
    """Exact 0/1 knapsack by dynamic programming.

    ``resolution`` buckets the budget to keep the table small; 1 is exact.
    O(n * budget / resolution), so this is a yardstick, not a hot path.

    Bucketed costs are rounded *up*. Rounding down is the obvious thing and
    it silently overspends the budget - an item of 14 tokens at resolution 5
    then costs 2 buckets, or 10 tokens, and a full knapsack overruns by the
    accumulated difference.
    """
    if budget <= 0:
        return []
    items = list(scored)
    cells = budget // resolution  # rounded down: never promise space that is not there
    # table[w] = (value, chosen indices) for a budget of w buckets
    table: list[tuple[float, tuple[int, ...]]] = [(0.0, ())] * (cells + 1)
    for index, (item, value) in enumerate(items):
        cost = max(1, -(-item.tokens // resolution))
        if cost > cells:
            continue
        for capacity in range(cells, cost - 1, -1):
            candidate_value = table[capacity - cost][0] + value
            if candidate_value > table[capacity][0]:
                table[capacity] = (
                    candidate_value,
                    table[capacity - cost][1] + (index,),
                )
    best = table[cells][1]
    return [items[i][0] for i in sorted(best)]


STRATEGIES = {
    "score": pack_by_score,
    "density": pack_by_density,
    "optimal": pack_optimal,
}


def pack(
    scored: Sequence[tuple[MemoryItem, float]],
    budget: int,
    *,
    strategy: str = "density",
    pinned_first: bool = True,
    chronological: bool = True,
) -> list[MemoryItem]:
    """Select items that fit ``budget``, pinned ones first.

    A pinned item is never dropped to make room for a better-scoring one; if
    the pinned set alone exceeds the budget, the oldest pinned items are what
    goes, and that is reported by the caller comparing lengths.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    try:
        select = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(
            f"unknown strategy {strategy!r}; expected one of {', '.join(sorted(STRATEGIES))}"
        ) from None

    chosen: list[MemoryItem] = []
    remaining = budget
    pool = list(scored)

    if pinned_first:
        pinned, pool = _split_pinned(pool)
        pinned.sort(key=lambda pair: (pair[0].created_at, pair[0].id))
        for item, _ in pinned:
            if item.tokens <= remaining:
                chosen.append(item)
                remaining -= item.tokens

    chosen.extend(select(pool, remaining))
    if chronological:
        chosen.sort(key=lambda item: (item.created_at, item.id))
    return chosen


def total_tokens(items: Sequence[MemoryItem]) -> int:
    return sum(item.tokens for item in items)


def total_value(items: Sequence[MemoryItem], scored: Sequence[tuple[MemoryItem, float]]) -> float:
    lookup = {item.id: value for item, value in scored}
    return sum(lookup.get(item.id, 0.0) for item in items)
