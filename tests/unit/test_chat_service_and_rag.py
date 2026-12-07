"""Unit & conversational logic tests for ChatService, prompts, sanitizer, and no_answer."""

import asyncio
import pytest

from app.domain.models import Conversation, Message, Role
from app.domain.prompts import build_messages
from app.domain.sanitizer import sanitize
from app.rag.faq_item import FAQItem
from app.rag.no_answer import build_no_answer_message
from app.services.chat_service import ChatService


class ScriptedLLM:
    """LLM that returns different responses based on the latest user message."""

    def __init__(
        self,
        responses_by_substr: dict[str, list[str]],
        default_tokens: list[str] | None = None,
    ):
        self.responses_by_substr = responses_by_substr
        self.default_tokens = (
            ["پاسخ پیش‌فرض."] if default_tokens is None else default_tokens
        )
        self.seen_messages: list[list[Message]] = []

    async def stream(self, messages: list[Message]):
        self.seen_messages.append(messages)
        last_user = messages[-1].content
        for key, tokens in self.responses_by_substr.items():
            if key in last_user:
                for t in tokens:
                    yield t
                return
        for t in self.default_tokens:
            yield t

    async def generate(self, messages: list[Message]) -> str:
        last_user = messages[-1].content
        if "شهریه‌اش" in last_user or "شهریه" in last_user:
            return "شهریه دوره کودکان"
        return last_user


class FakeRewriter:
    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping
        self.queries_seen: list[str] = []

    async def rewrite(self, conversation: Conversation, message: str) -> str:
        self.queries_seen.append(message)
        return self.mapping.get(message, message)


class KnowledgeAwareRetriever:
    """Retriever that records queries and returns matching FAQ items."""

    def __init__(self, kb: list[FAQItem]):
        self.kb = kb
        self.queries: list[str] = []

    async def retrieve(self, query: str, top_k=None) -> list[FAQItem]:
        self.queries.append(query)
        q = query.lower()
        matched = [
            item for item in self.kb
            if any(word in q for word in item.question.lower().split() if len(word) > 2)
            or any(word in q for word in item.answer.lower().split() if len(word) > 2)
        ]
        return matched[: (top_k or 3)]

    def format_context(self, items: list[FAQItem]) -> str:
        if not items:
            return "(nothing found)"
        return "\n\n---\n\n".join(f"Q: {i.question}\nA: {i.answer}" for i in items)


def test_sanitizer_strips_leaks_and_markdown():
    raw = "## عنوان\n**بولد** و <knowledge>لو رفته</knowledge> و <child_message>تگ</child_message>\n* مورد اول"
    cleaned = sanitize(raw)
    assert "##" not in cleaned
    assert "**" not in cleaned
    assert "<knowledge>" not in cleaned
    assert "<child_message>" not in cleaned
    assert "• مورد اول" in cleaned


def test_build_messages_respects_history_limit_and_wraps_context():
    conv = Conversation()
    for i in range(10):
        conv.add(Message(role=Role.USER if i % 2 == 0 else Role.ASSISTANT, content=f"msg-{i}"))

    msgs = build_messages(
        conversation=conv,
        context_text="Q: ساعت کاری؟\nA: ۹ تا ۱۸",
        user_message="الان بازید؟",
        support_whatsapp_fa="۰۹۱۹۵۳۰۶۳۶۵",
        history_limit=4,
    )
    assert msgs[0].role == Role.SYSTEM
    history_contents = [m.content for m in msgs[1:-1]]
    assert history_contents == ["msg-6", "msg-7", "msg-8", "msg-9"]
    assert "<knowledge>\nQ: ساعت کاری؟\nA: ۹ تا ۱۸\n</knowledge>" in msgs[-1].content
    assert "<child_message>\nالان بازید؟\n</child_message>" in msgs[-1].content


@pytest.mark.asyncio
async def test_multi_turn_conversation_rewrites_follow_up_and_persists_turns(inmemory_repo):
    kb = [
        FAQItem(id="1", question="شهریه دوره کودکان چقدر است؟", answer="شهریه دوره کودکان ۲ میلیون تومان است.", score=0.92),
        FAQItem(id="2", question="شرایط ثبت‌نام چیست؟", answer="ثبت‌نام از طریق واتساپ انجام می‌شود.", score=0.88),
    ]
    retriever = KnowledgeAwareRetriever(kb)
    rewriter = FakeRewriter({"شهریه‌اش چقدره؟": "شهریه دوره کودکان چقدر است؟"})
    llm = ScriptedLLM(
        responses_by_substr={
            "دوره برای بچه‌های ۵ ساله چطوره؟": ["دوره کودکان برای سنین ۳.۵ تا ۱۴ سال است."],
            "شهریه‌اش چقدره؟": ["شهریه دوره کودکان ۲ میلیون تومان است."],
        }
    )
    svc = ChatService(
        repo=inmemory_repo,
        retriever=retriever,
        llm=llm,
        rewriter=rewriter,
        enable_query_rewrite=True,
        stream_buffer_size=5,
        min_first_emit_chars=5,
        min_first_emit_wait=0.01,
    )

    # Turn 1: initial question (no rewrite yet)
    cid1, ans1 = await svc.handle(conversation_id=None, user_message="دوره برای بچه‌های ۵ ساله چطوره؟")
    assert cid1
    assert "۳.۵ تا ۱۴" in ans1
    assert rewriter.queries_seen == []

    # Turn 2: follow-up with pronoun ("شهریه‌اش") -> rewritten before retrieval
    cid2, ans2 = await svc.handle(conversation_id=cid1, user_message="شهریه‌اش چقدره؟")
    assert cid2 == cid1
    assert "۲ میلیون تومان" in ans2
    assert retriever.queries[-1] == "شهریه دوره کودکان چقدر است؟"

    stored = inmemory_repo.get(cid1)
    assert stored is not None
    assert [m.role for m in stored.messages] == [
        Role.USER, Role.ASSISTANT, Role.USER, Role.ASSISTANT
    ]


@pytest.mark.asyncio
async def test_empty_llm_stream_triggers_fallback_message(inmemory_repo):
    retriever = KnowledgeAwareRetriever([])
    llm = ScriptedLLM(responses_by_substr={}, default_tokens=[])
    svc = ChatService(repo=inmemory_repo, retriever=retriever, llm=llm, rewriter=None)

    _, ans = await svc.handle(conversation_id=None, user_message="برنامه هفتگی چیست؟")
    assert ans == build_no_answer_message("Persian")


@pytest.mark.asyncio
async def test_concurrent_turns_in_different_conversations(inmemory_repo):
    retriever = KnowledgeAwareRetriever([
        FAQItem(id="1", question="پشتیبانی واتساپ", answer="شماره پشتیبانی فعال است.", score=0.9)
    ])
    llm = ScriptedLLM(responses_by_substr={}, default_tokens=["پاسخ همزمان آماده شد."])
    svc = ChatService(repo=inmemory_repo, retriever=retriever, llm=llm, rewriter=None)

    results = await asyncio.gather(
        svc.handle(conversation_id=None, user_message="سوال اول"),
        svc.handle(conversation_id=None, user_message="سوال دوم"),
        svc.handle(conversation_id=None, user_message="سوال سوم"),
    )
    conv_ids = [r[0] for r in results]
    assert len(set(conv_ids)) == 3
    assert all(r[1] == "پاسخ همزمان آماده شد." for r in results)
