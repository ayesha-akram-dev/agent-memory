"""What ordering by score costs when the budget is tokens.

Assembling a context is a knapsack problem. Sorting by score and taking from
the top is the obvious answer and the wrong one: it spends the budget on
whatever is most valuable per *item*, when what a token budget rewards is
whatever is most valuable per *token*.

Exact dynamic programming gives the ceiling, so the gap is a number rather
than an argument.
"""

from __future__ import annotations

import random
import time

from _common import row, rule
from agent_memory import (
    MemoryItem,
    pack_by_density,
    pack_by_score,
    pack_optimal,
    total_tokens,
    total_value,
)

SEED = 20261217
POOL_SIZE = 120
BUDGETS = (200, 400, 800, 1600, 3200)


def corpus(seed: int = SEED) -> list[tuple[MemoryItem, float]]:
    """A pool with the length spread a real transcript has.

    Short decisions and facts, long tool results, and a score that is only
    loosely correlated with length - which is exactly when the two greedy
    strategies disagree.
    """
    rng = random.Random(seed)
    out = []
    for i in range(POOL_SIZE):
        if i % 5 == 0:
            tokens = rng.randint(200, 600)      # a tool result
            value = rng.uniform(0.2, 1.0)
        elif i % 3 == 0:
            tokens = rng.randint(60, 150)       # an observation
            value = rng.uniform(0.3, 1.2)
        else:
            tokens = rng.randint(10, 40)        # a note or a decision
            value = rng.uniform(0.2, 1.4)
        out.append((MemoryItem(id=f"m{i:03d}", text="x" * (tokens * 4)), value))
    return out


def main() -> None:
    pool = corpus()
    sizes = sorted(item.tokens for item, _ in pool)
    rule(f"Pool: {len(pool)} memories, {sum(sizes):,} tokens in total")
    row("shortest / median / longest", sizes[0], sizes[len(sizes) // 2], sizes[-1])

    rule("Value recovered, as a share of the optimal packing")
    row("budget", "by score", "by density", "optimal", "items kept")
    for budget in BUDGETS:
        best = pack_optimal(pool, budget)
        by_score = pack_by_score(pool, budget)
        by_density = pack_by_density(pool, budget)
        best_value = total_value(best, pool)
        row(
            f"{budget:,} tokens",
            f"{total_value(by_score, pool) / best_value * 100:.1f}%",
            f"{total_value(by_density, pool) / best_value * 100:.1f}%",
            "100.0%",
            f"{len(by_score)} / {len(by_density)} / {len(best)}",
        )

    rule("Budget actually used")
    row("budget", "by score", "by density", "optimal")
    for budget in BUDGETS:
        row(
            f"{budget:,} tokens",
            f"{total_tokens(pack_by_score(pool, budget)) / budget * 100:.1f}%",
            f"{total_tokens(pack_by_density(pool, budget)) / budget * 100:.1f}%",
            f"{total_tokens(pack_optimal(pool, budget)) / budget * 100:.1f}%",
        )

    rule("Where the gap is widest")
    worst_budget, worst_gap = None, 0.0
    for budget in BUDGETS:
        best_value = total_value(pack_optimal(pool, budget), pool)
        gap = 1 - total_value(pack_by_score(pool, budget), pool) / best_value
        if gap > worst_gap:
            worst_budget, worst_gap = budget, gap
    row("tightest budget tested", f"{BUDGETS[0]:,} tokens")
    row("score packing leaves behind", f"{worst_gap * 100:.1f}%", f"at {worst_budget:,} tokens")
    print()
    rule("What exactness costs")
    start = time.perf_counter()
    pack_optimal(pool, BUDGETS[-1])
    exact_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    for _ in range(100):
        pack_by_density(pool, BUDGETS[-1])
    density_ms = (time.perf_counter() - start) * 1000 / 100
    row("exact knapsack, 3,200 tokens", f"{exact_ms:.1f} ms")
    row("density ordering, same budget", f"{density_ms:.3f} ms", f"{exact_ms / density_ms:,.0f}x faster")
    print()
    print("  Density ordering costs one division per item and recovers almost")
    print("  all of the value. Exact packing is O(n x budget) and is here as a")
    print("  bound, not as a recommendation.")


if __name__ == "__main__":
    main()
