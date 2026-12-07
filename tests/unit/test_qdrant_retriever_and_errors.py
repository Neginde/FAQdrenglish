"""Tests for QdrantStore filtering/resiliency, Retriever, and ChatService error paths."""

from types import SimpleNamespace
import pytest

from app.domain.models import Conversation, Message, Role
from app.rag.faq_item import FAQItem
from app.rag.qdrant_store import QdrantStore
from app.rag.retriever import Retriever
from app.services.chat_service import ChatService


class DummyAsyncQdrantClient:
    """Fake AsyncQdrantClient supporting hybrid query_points and dense-only query_points."""

    def __init__(self, hybrid_points, dense_points, should_fail: bool = False):
        self.hybrid_points = hybrid_points
        self.dense_points = dense_points
        self.should_fail = should_fail
        self.calls = 0

    async def query_points(self, **kwargs):
        self.calls += 1
        if self.should_fail:
            raise ConnectionError("Qdrant unreachable")
        if "prefetch" in kwargs:
            return SimpleNamespace(points=self.hybrid_points)
        return SimpleNamespace(points=self.dense_points)

    async def close(self):
        return None


class DummyEmbedder:
    def encode_query(self, text: str):
        return {"dense": [0.1, 0.2, 0.3], "sparse": {"10": 0.8, "25": 0.4}}


@pytest.mark.asyncio
async def test_qdrant_store_filters_by_threshold_and_relative_gap():
    store = QdrantStore(
        url="http://localhost:6333",
        collection_name="test_col",
        dense_threshold=0.55,
        relative_gap=0.10,
    )

    hybrid_pts = [
        SimpleNamespace(
            id="p1",
            score=0.95,
            payload={"faq_id": "faq-1", "question": "سوال ۱", "answer": "پاسخ ۱"},
        ),
        SimpleNamespace(
            id="p2",
            score=0.80,
            payload={"faq_id": "faq-2", "question": "سوال ۲ (فاصله زیاد)", "answer": "پاسخ ۲"},
        ),
        SimpleNamespace(
            id="p3",
            score=0.70,
            payload={"faq_id": "faq-3", "question": "سوال ۳ (زیر آستانه)", "answer": "پاسخ ۳"},
        ),
    ]
    # Top score = 0.88 -> cutoff by relative_gap (0.10) is 0.78; threshold is 0.55
    dense_pts = [
        SimpleNamespace(id="p1", score=0.88),
        SimpleNamespace(id="p2", score=0.72),  # < 0.78 (filtered by relative_gap)
        SimpleNamespace(id="p3", score=0.40),  # < 0.55 (filtered by dense_threshold)
    ]

    store._client = DummyAsyncQdrantClient(hybrid_pts, dense_pts)
    items = await store.search(dense=[0.1, 0.2], sparse={"10": 0.5}, limit=3)

    assert len(items) == 1
    assert items[0].id == "faq-1"
    assert items[0].score == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_qdrant_store_degrades_gracefully_on_error():
    store = QdrantStore(url="http://localhost:6333", collection_name="test_col")
    store._client = DummyAsyncQdrantClient([], [], should_fail=True)

    items = await store.search(dense=[0.1], sparse={"1": 0.2}, limit=3)
    assert items == []


@pytest.mark.asyncio
async def test_retriever_empty_query_and_format_context():
    store = QdrantStore(url="http://localhost:6333", collection_name="test_col")
    retriever = Retriever(store=store, embedder=DummyEmbedder(), top_k=2)

    assert await retriever.retrieve("   ") == []
    assert retriever.format_context([]) == "(nothing found)"

    sample = [FAQItem(id="1", question="شهریه؟", answer="۲ میلیون", score=0.9)]
    formatted = retriever.format_context(sample)
    assert "Q: شهریه؟" in formatted
    assert "A: ۲ میلیون" in formatted


@pytest.mark.asyncio
async def test_chat_service_survives_rewriter_exception_and_saves_history(inmemory_repo):
    class ExplodingRewriter:
        async def rewrite(self, conversation: Conversation, message: str) -> str:
            raise TimeoutError("rewrite timed out")

    class StaticRetriever:
        async def retrieve(self, query: str, top_k=None):
            return [FAQItem(id="1", question="ساعت کلاس", answer="عصرها", score=0.85)]

        def format_context(self, items):
            return "Q: ساعت کلاس\nA: عصرها"

    class StaticLLM:
        async def stream(self, messages):
            yield "کلاس‌ها عصرها برگزار می‌شوند."

        async def generate(self, messages):
            return ""

    svc = ChatService(
        repo=inmemory_repo,
        retriever=StaticRetriever(),
        llm=StaticLLM(),
        rewriter=ExplodingRewriter(),
        enable_query_rewrite=True,
    )

    conv = Conversation()
    conv.add(Message(role=Role.USER, content="سلام"))
    conv.add(Message(role=Role.ASSISTANT, content="سلام"))
    inmemory_repo.save(conv)

    cid, ans = await svc.handle(conversation_id=conv.id, user_message="ساعت کلاس کیه؟")
    assert cid == conv.id
    assert "عصرها" in ans
    assert len(inmemory_repo.get(conv.id).messages) == 4
