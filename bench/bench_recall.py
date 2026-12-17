"""Whether the right memories survive a tight budget.

Packing well is only half the problem: the scores being packed have to be
worth something. This builds a session with a known answer - an incident where
six specific memories are needed to explain what happened - fills the rest
with plausible noise, and measures how many of the six survive a budget that
only fits about a tenth of the session.

The six are deliberately mixed: two are old and name the query's terms, two
are recent and do not, two are neither and were flagged important when they
were written. No single signal finds all of them, which is the point.

Importance is not a free oracle here. The four memories that are not flagged
carry the same low importance as the noise, and eight *noise* memories are
flagged as important - because people over-flag, and a benchmark where only
the needed memories are marked important is measuring its own construction.
"""

from __future__ import annotations

from _common import row, rule
from agent_memory import AgentMemory, EpisodicStore

QUERY = "users table migration lock"
BUDGET = 260
NOW = 3600.0

# (text, created_at, importance, kind, needed)
SESSION: list[tuple[str, float, float, str, bool]] = [
    # Old, and names the query terms. Only relevance finds these.
    ("The migration added an index to the users table and took a lock.", 120, 0.2, "observation", True),
    ("Lock wait timeout exceeded on the users table during migration.", 180, 0.2, "observation", True),
    # Recent, and names none of them. Only recency finds these.
    ("Rolling back now; traffic is being drained from the primary.", 3480, 0.2, "decision", True),
    ("Error rate is back under one percent after the rollback.", 3540, 0.2, "observation", True),
    # Mid-session, unremarkable wording, marked important at the time.
    ("Whatever we do next, do not run DDL during peak hours again.", 1800, 1.0, "decision", True),
    ("The on-call runbook is wrong about which replica is promoted.", 2100, 1.0, "fact", True),
]

NOISE_TEMPLATES = [
    ("Checked dashboard {i}; nothing unusual.", "observation", 0.2),
    ("Asked {i} in the channel whether anyone was deploying.", "note", 0.2),
    ("Tool call returned {i} rows of metrics, mostly flat.", "tool_result", 0.1),
    ("The users table has about {i} million rows in total.", "fact", 0.3),
    ("Restarted worker {i} to clear its connection pool.", "observation", 0.3),
    ("Migration {i} in the backlog is unrelated to this incident.", "note", 0.2),
]


def build() -> tuple[AgentMemory, set[str]]:
    store = EpisodicStore()
    needed: set[str] = set()
    for text, created_at, importance, kind, is_needed in SESSION:
        item = store.add(text, kind=kind, created_at=created_at, importance=importance)
        if is_needed:
            needed.add(item.id)
    for i in range(74):
        template, kind, importance = NOISE_TEMPLATES[i % len(NOISE_TEMPLATES)]
        # Eight noise memories are flagged important, the way real sessions
        # accumulate flags on whatever looked alarming at the time.
        if i % 9 == 0:
            importance = 0.95
        store.add(
            template.format(i=i),
            kind=kind,
            created_at=60 + i * 47,
            importance=importance,
        )
    return AgentMemory(store=store), needed


def recall(memory: AgentMemory, needed: set[str], weights) -> tuple[int, int, int]:
    memory.weights = weights
    assembled = memory.context(budget=BUDGET, now=NOW, query=QUERY)
    kept = {item.id for item in assembled}
    return len(kept & needed), len(assembled), assembled.used


def main() -> None:
    memory, needed = build()
    rule(f"Session: {len(memory)} memories, {memory.store.tokens:,} tokens")
    row("budget", f"{BUDGET} tokens", f"{BUDGET / memory.store.tokens * 100:.0f}% of the session")
    row("memories needed to explain it", len(needed))

    rule(f"Needed memories recovered, query: {QUERY!r}")
    row("weighting (recency, relevance, importance)", "found", "of", "items kept")
    schemes = [
        ("recency only", (1.0, 0.0, 0.0)),
        ("relevance only", (0.0, 1.0, 0.0)),
        ("importance only", (0.0, 0.0, 1.0)),
        ("recency + relevance", (0.5, 0.5, 0.0)),
        ("all three, balanced", (0.4, 0.4, 0.2)),
    ]
    results = []
    for label, weights in schemes:
        found, kept, used = recall(memory, needed, weights)
        results.append((label, found))
        row(label, found, len(needed), f"{kept} ({used} tokens)")

    best = max(results[3:], key=lambda pair: pair[1])
    single = max(results[:3], key=lambda pair: pair[1])
    rule("Blending against the best single signal")
    row("best single signal", f"{single[0]}: {single[1]}/{len(needed)}")
    row("best blend", f"{best[0]}: {best[1]}/{len(needed)}")
    if single[1]:
        row("improvement", f"{(best[1] / single[1] - 1) * 100:.0f}%")

    print()
    print("  Each single signal is blind in a way the session was built to")
    print("  expose: recency loses the root cause, relevance loses the fix,")
    print("  importance loses both unless somebody flagged them at the time.")


if __name__ == "__main__":
    main()
