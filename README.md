# agent-memory

Deciding what an agent carries forward, under a token budget.

An agent's context window is a budget, and filling it is a knapsack problem
that most code solves by sorting on a score and taking from the top. That
spends the budget on whatever is most valuable per *item*, when a token budget
rewards whatever is most valuable per *token*. The difference is measured
below: up to **32% of the available value**, left behind.

```python
from agent_memory import AgentMemory

memory = AgentMemory()
memory.remember("The migration took a lock on the users table.",
                kind="observation", created_at=t, importance=0.8)

window = memory.context(budget=2000, now=now, query="why did the deploy stall")
window.text          # the assembled context, in chronological order
window.utilisation   # 0.98 - how much of the budget was actually used
window.dropped       # what did not fit, highest-scoring first
```

Python 3.10+. No dependencies.

---

## Two measurements

Both run in CI on every push.

### 1. Sorting by score leaves up to a third of the value on the table

`python bench/bench_packing.py`

120 memories with the length spread a real transcript has - short decisions,
long tool results - packed into budgets from 200 to 3,200 tokens. Exact
dynamic programming gives the ceiling.

| budget | by score | by density | optimal |
| -----: | -------: | ---------: | ------: |
|    200 |   83.8% |    100.0% |  100.0% |
|    400 |   80.3% |     99.4% |  100.0% |
|    800 |   68.7% |     99.9% |  100.0% |
|  1,600 |   67.6% |     99.9% |  100.0% |
|  3,200 |   77.5% |     99.4% |  100.0% |

Score ordering gives up **32.4%** of the available value at its worst.
Dividing each score by its token cost first recovers **99.4-100%** - and does
it **1,705x faster** than the exact table (0.043 ms against 74.1 ms at the
3,200-token budget).

Exact packing is in the library as a yardstick, not a recommendation. It is
what makes the gap a number.

### 2. No single ranking signal is enough

`python bench/bench_recall.py`

An 80-memory incident session where six specific memories are needed to
explain what happened. Two are old and name the query's terms; two are recent
and name none of them; two are neither and were flagged important at the time.
The budget fits about a quarter of the session.

| weighting                  | needed memories found |
| -------------------------- | --------------------: |
| recency only               |                 2 / 6 |
| relevance only             |                 2 / 6 |
| importance only            |                 2 / 6 |
| recency + relevance        |             **4 / 6** |
| all three, balanced        |             **4 / 6** |

Blending **doubles** what the best single signal recovers.

The scenario is built not to flatter the result. The four unflagged memories
carry the same low importance as the noise, and eight *noise* memories are
flagged important, because real sessions accumulate flags on whatever looked
alarming at the time. That is why nothing reaches 6/6 - and an earlier version
of this benchmark, which gave every needed memory high importance, reported a
perfect score for importance alone. It was measuring its own construction.

---

## What it does

**Three signals.** Exponential recency decay with a configurable half-life,
IDF-weighted term relevance against the current query, and author-assigned
importance. Weighted per kind, so a `decision` outranks a `tool_result` of
equal score.

**Three packing strategies.** `density` (the default), `score`, and `optimal`.
Pinned items are placed first and never evicted for a better-scoring
competitor.

**Checkpointing that refuses to lose.** Folding old memories into a summary is
supposed to save tokens. The default summariser is extractive, so it never
invents anything, and a checkpoint that would not actually save tokens does
nothing and says so - a handful of short memories costs less to carry verbatim
than to describe.

**An account of what was dropped.** `Assembled` carries the budget, what was
used, how many items were considered, and everything that did not fit.

**Persistence.** The store round-trips through JSON, token counts included.

## Install

```bash
git clone https://github.com/ayesha-akram-dev/agent-memory
cd agent-memory
pip install -e ".[dev]"
pytest -q
```

## Tests

93 tests, on Python 3.10, 3.11, 3.12 and 3.13 in CI.

```bash
pytest -q
ruff check .
python bench/bench_packing.py
python bench/bench_recall.py
```

## Two things the benchmarks caught

The exact knapsack bucketed item costs with integer division, rounding each
one *down*. At a resolution of 5, a 14-token item was charged for 10, and the
packer reported using **115% of the budget** it had been given. Costs round up
now, and a test packs coarse buckets specifically to check the total.

Checkpointing four short memories produced a summary *larger* than the
memories it replaced. Checkpoints now measure the saving before committing to
it.

## License

MIT
