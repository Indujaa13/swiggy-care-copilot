"""Part E: conversation memory with a buffer, key facts and a vector memory."""
from __future__ import annotations

import re

import numpy as np

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

_NAME = re.compile(r"\b(?:[Ii] am|[Ii]'m|[Mm]y name is)\s+([A-Z][a-z]+)\b")
_CITY = re.compile(r"\bfrom\s+([A-Z][a-z]+)\b")
_ORDER = re.compile(r"\bORD\d{6}\b", re.I)
_NOT_NAMES = {"Not", "So", "Very", "Still", "Waiting", "Also"}


def n_tokens(text: str) -> int:
    return len(str(text).split())


class Memory:
    """Three memory parts for one customer session.

    * ``buffer``: every turn as {"role": "user" | "AI", "text": ...}
    * ``key_facts``: name, city and last order ID, always read with ``.get`` and a default
    * vector memory: each user turn embedded with its turn number; ``recall`` finds similar past turns
    """

    def __init__(self) -> None:
        self.buffer: list[dict] = []
        self.key_facts: dict = {}
        self.vectors: list[dict] = []  # {"turn", "text", "vector"}
        self.turn = 0

    # ------------------------------------------------------------- facts
    def update_facts(self, text: str) -> None:
        m = _NAME.search(text)
        if m and m.group(1) not in _NOT_NAMES:
            self.key_facts["name"] = m.group(1)
        m = _CITY.search(text)
        if m:
            self.key_facts["city"] = m.group(1)
        ids = _ORDER.findall(text)
        if ids:
            self.key_facts["last_order_id"] = ids[-1].upper()

    def fact(self, key: str, default=None):
        return self.key_facts.get(key, default)

    def facts_text(self) -> str:
        return (f"Customer name: {self.key_facts.get('name', 'unknown')}; city: {self.key_facts.get('city', 'unknown')}; "
                f"last order ID mentioned: {self.key_facts.get('last_order_id', 'none')}.")

    # ------------------------------------------------------------ buffer
    def add_user(self, text: str) -> int:
        """Store a user turn in the buffer, key facts and vector memory; return its turn number."""
        self.turn += 1
        self.buffer.append({"role": "user", "text": text, "turn": self.turn})
        self.update_facts(text)
        if text.strip():
            self.vectors.append({"turn": self.turn, "text": text, "vector": embed([text])[0]})
        return self.turn

    def add_ai(self, text: str) -> None:
        self.buffer.append({"role": "AI", "text": text, "turn": self.turn})

    def history_for_prompt(self) -> list[dict]:
        """Most recent turns whose total approximated tokens fit within MAX_CONTEXT_TOKENS."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = n_tokens(t["text"])
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append({"role": t["role"], "text": t["text"]})
            used += n
        return list(reversed(view))

    def buffer_stats(self) -> dict:
        view = self.history_for_prompt()
        return {"buffer_turns": len(self.buffer), "view_turns": len(view),
                "view_tokens": sum(n_tokens(t["text"]) for t in view), "dropped_turns": len(self.buffer) - len(view)}

    # ------------------------------------------------------------ vector
    def recall(self, query: str, k: int = 2, before_turn: int | None = None) -> list[dict]:
        """k most similar earlier user turns by cosine similarity: [{"turn", "text", "score"}]."""
        pool = [v for v in self.vectors if before_turn is None or v["turn"] < before_turn]
        if not pool or not query.strip():
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in pool]
        return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]
