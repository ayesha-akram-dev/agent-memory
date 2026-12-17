"""What a memory is made of."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

CHARS_PER_TOKEN = 4

#: Kinds carry different default weight when a context has to be trimmed.
KINDS = ("note", "observation", "decision", "tool_result", "summary", "fact")

_WORD = re.compile(r"[a-z0-9]+")


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate. Not a tokenizer; a stable yardstick."""
    if not text:
        return 0
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def terms(text: str) -> list[str]:
    """Lowercased alphanumeric words, in order."""
    return _WORD.findall(text.lower())


@dataclass(frozen=True)
class MemoryItem:
    """One thing the agent knows, and what it costs to say it."""

    id: str
    text: str
    kind: str = "note"
    created_at: float = 0.0
    importance: float = 0.5
    pinned: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    tokens: int = field(default=0)

    def __post_init__(self) -> None:
        if not 0.0 <= self.importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}; expected one of {', '.join(KINDS)}")
        if not self.tokens:
            object.__setattr__(self, "tokens", estimate_tokens(self.text))

    @property
    def term_set(self) -> frozenset[str]:
        return frozenset(terms(self.text))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "kind": self.kind,
            "created_at": self.created_at,
            "importance": self.importance,
            "pinned": self.pinned,
            "meta": dict(self.meta),
            "tokens": self.tokens,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MemoryItem:
        return cls(
            id=raw["id"],
            text=raw["text"],
            kind=raw.get("kind", "note"),
            created_at=float(raw.get("created_at", 0.0)),
            importance=float(raw.get("importance", 0.5)),
            pinned=bool(raw.get("pinned", False)),
            meta=dict(raw.get("meta", {})),
            tokens=int(raw.get("tokens", 0)),
        )
