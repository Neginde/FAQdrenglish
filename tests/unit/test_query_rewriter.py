"""Unit tests for LLMQueryRewriter."""

import pytest

from app.domain.models import Conversation, Message, Role
from app.services.query_rewriter import LLMQueryRewriter


class StubLLM:
    def __init__(self, reply: str = "", should_raise: bool = False):
        self.reply = reply
        self.should_raise = should_raise
        self.calls: list[list[Message]] = []

    async def generate(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        if self.should_raise:
            raise RuntimeError("Ollama unavailable")
        return self.reply

    async def stream(self, messages: list[Message]):
        if False:
            yield ""


@pytest.mark.asyncio
async def test_rewrite_skips_when_no_history():
    llm = StubLLM(reply="should not be called")
    rewriter = LLMQueryRewriter(llm)
    conv = Conversation()

    result = await rewriter.rewrite(conv, "شهریه چقدره؟")
    assert result == "شهریه چقدره؟"
    assert len(llm.calls) == 0


@pytest.mark.asyncio
async def test_rewrite_uses_recent_history_and_strips_quotes():
    llm = StubLLM(reply='  "شهریه دوره انگلیسی کودکان چند تومان است؟"  ')
    rewriter = LLMQueryRewriter(llm, max_history_turns=2)
    conv = Conversation()
    conv.add(Message(role=Role.USER, content="دوره برای پسر ۶ سالم چطوره؟"))
    conv.add(Message(role=Role.ASSISTANT, content="دوره پایه مخصوص سن ۳.۵ تا ۱۴ سال است."))

    result = await rewriter.rewrite(conv, "شهریه‌اش چقدره؟")
    assert result == "شهریه دوره انگلیسی کودکان چند تومان است؟"
    assert len(llm.calls) == 1
    assert "شهریه‌اش چقدره؟" in llm.calls[0][0].content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_reply",
    ["", "   ", '""', "x" * 405],
)
async def test_rewrite_fallback_on_empty_or_too_long_output(bad_reply):
    llm = StubLLM(reply=bad_reply)
    rewriter = LLMQueryRewriter(llm)
    conv = Conversation()
    conv.add(Message(role=Role.USER, content="سلام"))
    conv.add(Message(role=Role.ASSISTANT, content="سلام"))

    msg = "ساعت کلاس‌ها؟"
    assert await rewriter.rewrite(conv, msg) == msg


@pytest.mark.asyncio
async def test_rewrite_fail_open_on_llm_exception():
    llm = StubLLM(should_raise=True)
    rewriter = LLMQueryRewriter(llm)
    conv = Conversation()
    conv.add(Message(role=Role.USER, content="ثبت‌نام چطوریه؟"))
    conv.add(Message(role=Role.ASSISTANT, content="از طریق واتساپ انجام می‌شود."))

    msg = "مدارکش چیه؟"
    assert await rewriter.rewrite(conv, msg) == msg
