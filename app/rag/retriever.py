"""Retriever — orchestrates query rewriting + embedding + Qdrant search.

Async at the outer layer (search is async).
BGE-M3 encode is sync (CPU-bound) — offloaded via asyncio.to_thread
so the event loop stays free.
"""

from __future__ import annotations

import asyncio
from typing import Protocol

from app.domain.models import Conversation
from app.rag.embedder import BGEEmbedder
from app.rag.faq_item import FAQItem
from app.rag.qdrant_store import QdrantStore
from app.text_utils import normalize_query


class QueryRewriter(Protocol):
    async def rewrite(self, conversation: Conversation, message: str) -> str: ...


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

    async def retrieve(self, query: str, top_k: int | None = None) -> list[FAQItem]:
        if not query or not query.strip():
            return []
        normalized = normalize_query(query)
        # BGE-M3 is CPU-bound; offload to thread so event loop stays free.
        vectors = await asyncio.to_thread(self._embedder.encode_query, normalized)
        return await self._store.search(
            dense=vectors["dense"],
            sparse=vectors["sparse"],
            limit=top_k or self._top_k,
        )

    async def retrieve_with_rewrite(
        self,
        *,
        query: str,
        conversation: Conversation,
        rewriter: QueryRewriter,
        top_k: int | None = None,
    ) -> tuple[list[FAQItem], str]:
        rewritten = await rewriter.rewrite(conversation, query) or query
        return await self.retrieve(rewritten, top_k=top_k), rewritten

    def format_context(self, items: list[FAQItem]) -> str:
        if not items:
            return "(nothing found)"
        return "\n\n---\n\n".join(
            f"Q: {it.question}\nA: {it.answer}" for it in items
        )
