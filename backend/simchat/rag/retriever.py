"""Course-material retrieval seam.

Ethel's RAG needs Postgres, pgvector, an embedding service and ingested course
material. None of that is needed to develop or evaluate simulation generation,
so the default implementation returns nothing and the pipeline runs on a
laptop.

What matters is that the *seam* exists and the flow already calls through it.
When this moves into Ethel, `EthelRetriever` wraps the existing
retrieve_chunks/search_vectors agents and nothing else in the flow changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class Chunk:
    text: str
    source: str = ""
    score: float = 0.0


@runtime_checkable
class Retriever(Protocol):
    async def retrieve(self, query: str, *, limit: int = 5) -> list[Chunk]:
        ...


class NullRetriever:
    """Retrieves nothing. The default."""

    async def retrieve(self, query: str, *, limit: int = 5) -> list[Chunk]:
        return []


class StaticRetriever:
    """Serves a fixed corpus, matched by keyword overlap.

    Not a production retriever — it exists so the context-assembly path can be
    exercised in tests without standing up a vector database.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    async def retrieve(self, query: str, *, limit: int = 5) -> list[Chunk]:
        terms = {w.lower() for w in query.split() if len(w) > 3}
        scored = []
        for chunk in self._chunks:
            words = {w.lower().strip(".,;:()") for w in chunk.text.split()}
            overlap = len(terms & words)
            if overlap:
                scored.append(Chunk(chunk.text, chunk.source, float(overlap)))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:limit]


def format_context(chunks: list[Chunk]) -> str:
    """Render retrieved chunks for the generation prompt."""
    if not chunks:
        return ""
    return "\n\n".join(
        f"[{c.source}]\n{c.text}" if c.source else c.text for c in chunks
    )


_default: Retriever = NullRetriever()


def get_retriever() -> Retriever:
    return _default


def set_retriever(retriever: Retriever) -> None:
    """Swap the retriever — used by tests and by the Ethel integration."""
    global _default
    _default = retriever
