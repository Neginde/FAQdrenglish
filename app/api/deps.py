"""FastAPI dependencies — lazy singletons wired from settings.

Provides:
- get_conversation_repo()
- get_retriever()
- get_llm()
- get_query_rewriter()
- get_chat_service()
- get_tts()
- get_rate_limiter()
"""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.core.rate_limit import get_rate_limiter
from app.rag.embedder import get_embedder
from app.rag.qdrant_store import QdrantStore
from app.rag.retriever import Retriever
from app.repositories import build_conversation_repository
from app.repositories.base import ConversationRepository
from app.services.chat_service import ChatService
from app.services.llm_client import get_llm_client
from app.services.query_rewriter import LLMQueryRewriter
from app.services.tts_service import get_tts_service


@lru_cache
def _repo() -> ConversationRepository:
    return build_conversation_repository()


@lru_cache
def _qdrant() -> QdrantStore:
    s = get_settings()
    return QdrantStore(
        url=s.qdrant_url,
        collection_name=s.collection_name,
        dense_threshold=s.dense_threshold,
        relative_gap=s.relative_gap,
    )


@lru_cache
def _retriever() -> Retriever:
    s = get_settings()
    return Retriever(
        store=_qdrant(),
        embedder=get_embedder(),
        top_k=s.retrieval_top_k,
    )


@lru_cache
def _rewriter() -> LLMQueryRewriter | None:
    s = get_settings()
    if not s.enable_query_rewrite:
        return None
    return LLMQueryRewriter(get_llm_client())


@lru_cache
def _chat_service() -> ChatService:
    s = get_settings()
    return ChatService(
        repo=_repo(),
        retriever=_retriever(),
        llm=get_llm_client(),
        rewriter=_rewriter(),
        history_limit=s.history_max_messages,
        enable_query_rewrite=s.enable_query_rewrite,
        stream_buffer_size=s.stream_buffer_size,
        min_first_emit_chars=s.min_first_emit_chars,
        min_first_emit_wait=s.min_first_emit_wait,
    )


# ── Public getters (used in routers) ─────────────────
def get_conversation_repo() -> ConversationRepository:
    return _repo()


def get_qdrant() -> QdrantStore:
    return _qdrant()


def get_retriever_dep() -> Retriever:
    return _retriever()


def get_chat_service() -> ChatService:
    return _chat_service()


def get_tts():
    return get_tts_service()


def get_limiter():
    return get_rate_limiter()


def get_app_settings():
    return get_settings()
