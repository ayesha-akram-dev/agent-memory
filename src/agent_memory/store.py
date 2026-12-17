"""An append-only episodic store with search and checkpointing."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterable, Iterator, Sequence

from agent_memory.items import MemoryItem, estimate_tokens
from agent_memory.scoring import DEFAULT_HALF_LIFE, rank


class EpisodicStore:
    """Everything the agent has seen, in the order it saw it."""

    def __init__(self, items: Iterable[MemoryItem] = ()) -> None:
        self._items: list[MemoryItem] = list(items)
        self._counter = itertools.count(len(self._items) + 1)

    # -------------------------------------------------------------- writing

    def add(
        self,
        text: str,
        *,
        kind: str = "note",
        created_at: float = 0.0,
        importance: float = 0.5,
        pinned: bool = False,
        item_id: str | None = None,
        **meta: object,
    ) -> MemoryItem:
        item = MemoryItem(
            id=item_id or f"m{next(self._counter):04d}",
            text=text,
            kind=kind,
            created_at=created_at,
            importance=importance,
            pinned=pinned,
            meta=dict(meta),
        )
        self._items.append(item)
        return item

    def extend(self, items: Iterable[MemoryItem]) -> None:
        self._items.extend(items)

    # -------------------------------------------------------------- reading

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[MemoryItem]:
        return iter(self._items)

    def __getitem__(self, index: int) -> MemoryItem:
        return self._items[index]

    @property
    def items(self) -> tuple[MemoryItem, ...]:
        return tuple(self._items)

    @property
    def tokens(self) -> int:
        return sum(item.tokens for item in self._items)

    def by_kind(self, kind: str) -> tuple[MemoryItem, ...]:
        return tuple(item for item in self._items if item.kind == kind)

    def since(self, timestamp: float) -> tuple[MemoryItem, ...]:
        return tuple(item for item in self._items if item.created_at >= timestamp)

    def search(
        self,
        query: str,
        *,
        now: float,
        k: int = 5,
        half_life: float = DEFAULT_HALF_LIFE,
        weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
    ) -> list[MemoryItem]:
        ranked = rank(self._items, now=now, query=query, half_life=half_life, weights=weights)
        return [item for item, _ in ranked[:k]]

    # --------------------------------------------------------- checkpointing

    def checkpoint(
        self,
        *,
        before: float,
        summarise: Callable[[Sequence[MemoryItem]], str] | None = None,
        keep_pinned: bool = True,
        importance: float = 0.6,
        force: bool = False,
    ) -> MemoryItem | None:
        """Fold everything older than ``before`` into one summary item.

        Returns the summary, or ``None`` when there was nothing old enough -
        or when summarising would not have saved any tokens. A handful of
        short memories costs less to carry verbatim than to describe, and a
        checkpoint that grows the store is worse than no checkpoint at all.
        Pass ``force=True`` to fold regardless, which is occasionally what you
        want: a summary of ten short notes reads better than the ten notes.

        Pinned items are left in place by default: pinning is a statement that
        the exact wording matters.
        """
        old = [
            item
            for item in self._items
            if item.created_at < before
            and item.kind != "summary"
            and not (keep_pinned and item.pinned)
        ]
        if not old:
            return None
        text = (summarise or extractive_summary)(old)
        before_tokens = sum(item.tokens for item in old)
        if not force and estimate_tokens(text) >= before_tokens:
            return None
        summary = MemoryItem(
            id=f"s{next(self._counter):04d}",
            text=text,
            kind="summary",
            created_at=max(item.created_at for item in old),
            importance=importance,
            meta={"folded": len(old), "tokens_before": before_tokens},
        )
        folded = {item.id for item in old}
        self._items = [item for item in self._items if item.id not in folded]
        self._items.append(summary)
        self._items.sort(key=lambda item: (item.created_at, item.id))
        return summary

    # ----------------------------------------------------------- persistence

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps([item.to_dict() for item in self._items], indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> EpisodicStore:
        return cls(MemoryItem.from_dict(raw) for raw in json.loads(text))


def extractive_summary(items: Sequence[MemoryItem], *, max_lines: int = 5) -> str:
    """A default summariser that invents nothing.

    Takes the first sentence of the most important items, newest first. No
    model call, so a checkpoint never fails and never hallucinates - it only
    ever loses detail, which is what a checkpoint is for.
    """
    ordered = sorted(items, key=lambda item: (-item.importance, -item.created_at, item.id))
    lines = []
    for item in ordered[:max_lines]:
        sentence = item.text.strip().split(". ")[0].strip()
        if sentence:
            lines.append(f"- {sentence}")
    dropped = len(items) - len(lines)
    head = f"Summary of {len(items)} earlier memories"
    if dropped > 0:
        head += f" ({dropped} not listed)"
    return "\n".join([head + ":", *lines])


def summary_tokens(items: Sequence[MemoryItem]) -> int:
    return estimate_tokens(extractive_summary(items))
