"""The facade an agent actually holds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from agent_memory.items import MemoryItem
from agent_memory.packing import pack, total_tokens, total_value
from agent_memory.scoring import DEFAULT_HALF_LIFE, rank
from agent_memory.store import EpisodicStore


@dataclass(frozen=True)
class Assembled:
    """A context window, and an account of what it cost and what it dropped."""

    items: tuple[MemoryItem, ...]
    budget: int
    used: int
    considered: int
    dropped: tuple[MemoryItem, ...] = ()
    value: float = 0.0

    @property
    def utilisation(self) -> float:
        return self.used / self.budget if self.budget else 0.0

    @property
    def text(self) -> str:
        return "\n\n".join(item.text for item in self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)


@dataclass
class AgentMemory:
    """Episodic store plus a budgeted view of it."""

    store: EpisodicStore = field(default_factory=EpisodicStore)
    half_life: float = DEFAULT_HALF_LIFE
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2)
    strategy: str = "density"

    def remember(self, text: str, **kwargs: object) -> MemoryItem:
        return self.store.add(text, **kwargs)  # type: ignore[arg-type]

    def forget_before(self, timestamp: float, **kwargs: object) -> MemoryItem | None:
        return self.store.checkpoint(before=timestamp, **kwargs)  # type: ignore[arg-type]

    def context(
        self,
        *,
        budget: int,
        now: float,
        query: str = "",
        strategy: str | None = None,
    ) -> Assembled:
        """Assemble the best context that fits ``budget`` tokens."""
        scored = rank(
            self.store.items,
            now=now,
            query=query,
            half_life=self.half_life,
            weights=self.weights,
        )
        chosen = pack(scored, budget, strategy=strategy or self.strategy)
        kept = {item.id for item in chosen}
        return Assembled(
            items=tuple(chosen),
            budget=budget,
            used=total_tokens(chosen),
            considered=len(scored),
            dropped=tuple(item for item, _ in scored if item.id not in kept),
            value=total_value(chosen, scored),
        )

    def recall(self, query: str, *, now: float, k: int = 5) -> Sequence[MemoryItem]:
        return self.store.search(
            query, now=now, k=k, half_life=self.half_life, weights=self.weights
        )

    def __len__(self) -> int:
        return len(self.store)
