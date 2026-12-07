"""Shared pytest fixtures."""

from __future__ import annotations

from typing import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.domain.models import Message
from app.services.chat_service import ChatService


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Ensure get_settings() is re-evaluated per test (env may change)."""
    from app.core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_llm():
    """Fake LLMClient that streams a canned response."""

    class FakeLLM:
        def __init__(self, tokens: list[str] | None = None):
            self.tokens = tokens or [
                "قیمت ", "دوره ", "از ", "۲ ", "میلیون ", "تومان ", "شروع ", "می‌شه."
            ]

        async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
            for t in self.tokens:
                yield t

        async def generate(self, messages: list[Message]) -> str:
            return "بازنویسی‌شده: قیمت دوره کودکان؟"

        async def warm_up(self, timeout: float = 180.0) -> bool:
            return True

    return FakeLLM()


@pytest.fixture
def fake_retriever():
    """Fake Retriever that returns two FAQ items."""

    class FakeRetriever:
        async def retrieve(self, query: str, top_k=None):
            from app.rag.faq_item import FAQItem

            return [
                FAQItem(id="1", question="قیمت دوره چنده؟", answer="۲ میلیون تومان", score=0.9),
                FAQItem(id="2", question="دوره برای چه سنی است؟", answer="۳.۵ تا ۱۴ سال", score=0.8),
            ]

        def format_context(self, items):
            if not items:
                return "(nothing found)"
            return "\n\n---\n\n".join(f"Q: {i.question}\nA: {i.answer}" for i in items)

    return FakeRetriever()


@pytest.fixture
def inmemory_repo():
    from app.repositories.inmemory import InMemoryConversationRepository

    return InMemoryConversationRepository()


@pytest.fixture
def fake_chat_service(inmemory_repo, fake_retriever, fake_llm):
    return ChatService(
        repo=inmemory_repo,
        retriever=fake_retriever,
        llm=fake_llm,
        rewriter=None,
        enable_query_rewrite=False,
        stream_buffer_size=5,
        min_first_emit_chars=10,
        min_first_emit_wait=0.01,
    )


@pytest.fixture
def test_client(fake_chat_service, inmemory_repo):
    """FastAPI TestClient with overridden ChatService and ConversationRepository."""
    from app.api.deps import get_chat_service, get_conversation_repo
    from app.main import create_app

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: fake_chat_service
    app.dependency_overrides[get_conversation_repo] = lambda: inmemory_repo
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
