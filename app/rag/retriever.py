"""Retriever — orchestrates query rewriting + embedding + Qdrant search.

This is the boundary between the chat service and the RAG internals.
The chat service only calls `retrieve()` or `retrieve_with_rewrite()`.

Design:
- `retrieve(query)` — plain retrieval
- `retrieve_with_rewrite(query, conversation, rewriter)` — rewrites query
  using conversation history, then retrieves.

The query rewriter is injected (not constructed here) so this module has
no dependency on the LLM client.
"""

from __future__ import annotations

from typing import Protocol

from app.domain.models import Conversation
from app.rag.embedder import BGEEmbedder
from app.rag.faq_item import FAQItem
from app.rag.qdrant_store import QdrantStore
from app.text_utils import normalize_query


class QueryRewriter(Protocol):
    """Minimal protocol — implemented by services.query_rewriter."""

    def rewrite(self, conversation: Conversation, message: str) -> str: ...


class Retriever:
    def __init__(
        self,
        store: QdrantStore,
        embedder: BGEEmbedder,
        top_k: int = 3,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[FAQItem]:
        """Embed `query` and search Qdrant for top_k relevant FAQs."""
        if not query or not query.strip():
            return []
        normalized = normalize_query(query)
        vectors = self._embedder.encode_query(normalized)
        return self._store.search(
            dense=vectors["dense"],
            sparse=vectors["sparse"],
            limit=top_k or self._top_k,
        )

    def retrieve_with_rewrite(
        self,
        *,
        query: str,
        conversation: Conversation,
        rewriter: QueryRewriter,
        top_k: int | None = None,
    ) -> tuple[list[FAQItem], str]:
        """Rewrite query using conversation history, then retrieve.

        Returns:
            (items, rewritten_query) — callers may log the rewritten query.
        """
        rewritten = rewriter.rewrite(conversation, query) or query
        return self.retrieve(rewritten, top_k=top_k), rewritten

    def format_context(self, items: list[FAQItem]) -> str:
        """Render retrieved FAQs as the <knowledge> body.

        Matches search_engine.py's format:
            Q: <question>
            A: <answer>
        separated by ---
        """
        if not items:
            return "(nothing found)"
        return "\n\n---\n\n".join(
            f"Q: {it.question}\nA: {it.answer}" for it in items
        )
