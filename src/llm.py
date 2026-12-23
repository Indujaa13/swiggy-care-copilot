"""Part D: prompt builder, deterministic mock LLM and the grounded ``answer`` function.

``mock_llm`` never calls a network service: it parses the Context section of the
prompt it is given and builds its answer from the first context chunk only.
"""
from __future__ import annotations

import os
import re

from src.rag import retrieve
from src.text import STOP_WORDS, _STEMMER

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
NO_ANSWER = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT: no policy in the handbook matches this question."
MAX_WORDS = 80
# Minimum top-1 cosine score for the context to count as sufficient. Chosen from the evidence in
# docs/rag_report.md: the 12 in-scope questions score 0.276 to 0.662 at top-1 and the three
# out-of-scope questions score 0.021 to 0.138, so 0.20 sits in the gap with margin on both sides.
MIN_SCORE = 0.20


def _static_sections(path: str = SYSTEM_PROMPT_PATH) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^## (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def format_chunk(chunk: dict) -> str:
    """One context line: ``[SOURCE] (kind) text`` with newlines flattened."""
    source = chunk.get("source") or chunk.get("policy_id") or chunk.get("id")
    kind = chunk.get("kind", "policy")
    text = str(chunk["text"]).strip()
    if kind == "policy" and text.startswith("#") and "\n" in text:   # keep the heading apart from the body
        head, body = text.split("\n", 1)
        text = head.lstrip("# ").strip() + " :: " + body
    return f"[{source}] ({kind}) " + " ".join(text.split())


def build_prompt(query: str, chunks: list[dict], history: list[dict] | None = None,
                 sufficient: bool | None = None) -> str:
    """Return the full prompt with Goal, Context, Constraint, Format and Example sections.

    ``chunks`` are dicts with ``text`` and a source tag (``source`` / ``policy_id`` / ``id``; ``MEMORY``
    for remembered facts) and optional ``kind`` (policy, tool, memory). An empty list marks the context
    as INSUFFICIENT; ``sufficient=False`` does too while still listing the (memory) chunks after the marker.
    ``history`` is a list of {role, text} turns (the memory buffer view).
    """
    s = _static_sections()
    sufficient = bool(chunks) if sufficient is None else sufficient
    lines = [format_chunk(c) for c in chunks]
    context = "\n".join(lines if sufficient else [INSUFFICIENT] + lines)
    hist = "\n".join(f"{h['role']}: {h['text']}" for h in (history or [])) or "(none)"
    return "\n\n".join([
        "## Goal\n" + s["Goal"],
        "## Context\n" + context,
        "## Constraint\n" + s["Constraint"],
        "## Format\n" + s["Format"],
        "## Example\n" + s["Example"],
        "## History\n" + hist,
        "## Question\n" + query.strip(),
    ])


def _section(prompt: str, name: str) -> str:
    m = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", prompt, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def _words(s: str) -> set[str]:
    return {_STEMMER.stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP_WORDS and len(w) > 2}


def _limit(text: str, n: int = MAX_WORDS - 2) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]).rstrip(",;") + " ..."


def mock_llm(prompt: str) -> str:
    """Deterministic stand-in for an LLM.

    * Context marked INSUFFICIENT (or empty) -> exactly ``No policy found for this question.``
    * Otherwise uses only the FIRST context chunk. Tool and memory chunks are restated as they are;
      for a policy chunk the (at most two) sentences sharing the most words with the question are
      kept in handbook order. The answer ends with the chunk's source tag, e.g. ``[P05]`` or ``[MEMORY]``.
    """
    context = _section(prompt, "Context")
    if not context or context.startswith("INSUFFICIENT"):
        return NO_ANSWER
    first = context.splitlines()[0]
    m = re.match(r"^\[([^\]]+)\]\s*(?:\((\w+)\)\s*)?(.*)$", first)
    if not m:
        return NO_ANSWER
    source, kind, text = m.group(1), (m.group(2) or "policy"), m.group(3).strip()
    if kind == "policy":
        head, _, body = text.partition(" :: ") if " :: " in text else ("", "", text)
        title = re.sub(r"^P\d{2}\s*-\s*", "", head).strip()
        sentences = [x.strip() for x in re.split(r"(?<=\.)\s+", body) if x.strip()]
        q = _words(_section(prompt, "Question"))
        q_num = bool(re.search(r"\d", _section(prompt, "Question")))
        overlap = [len(q & _words(x)) + (q_num and bool(re.search(r"\d", x))) for x in sentences]
        scored = sorted(range(len(sentences)), key=lambda i: (-overlap[i], i))
        keep = sorted(scored[:2])
        lead = f"Per the {title} policy: " if title else ""
        answer = lead + " ".join(sentences[i] for i in keep)
    else:
        answer = text
    return f"{_limit(answer)} [{source}]"


def answer(query: str, k: int = 3, history: list[dict] | None = None) -> dict:
    """Retrieve, check sufficiency against MIN_SCORE, build the prompt and call mock_llm."""
    hits = retrieve(query, k=k)
    top = hits[0]["score"] if hits else 0.0
    chunks = [{"source": h["id"], "kind": "policy", "text": h["text"]} for h in hits] if top >= MIN_SCORE else []
    prompt = build_prompt(query, chunks, history)
    return {"answer": mock_llm(prompt), "top_id": hits[0]["id"] if hits else None, "top_score": top,
            "sufficient": bool(chunks), "retrieved": [(h["id"], round(h["score"], 4)) for h in hits], "prompt": prompt}
