"""Query rewriting — async."""

from __future__ import annotations

from app.core.logging import get_logger
from app.domain.models import Conversation, Message, Role
from app.domain.prompts import QUERY_REWRITE_PROMPT, _script_label
from app.services.llm_client import LLMClient

log = get_logger("query_rewriter")


class LLMQueryRewriter:
    def __init__(self, llm: LLMClient, max_history_turns: int = 3) -> None:
        self._llm = llm
        self._max_history_turns = max_history_turns

    async def rewrite(self, conversation: Conversation, message: str) -> str:
        history = self._format_history(conversation)
        if not history:
            return message

        prompt = QUERY_REWRITE_PROMPT.format(history=history, message=message)
        try:
            rewritten = await self._llm.generate(
                [Message(role=Role.USER, content=prompt)]
            )
        except Exception as e:
            log.warning("query_rewrite_failed", extra={"err": str(e)[:200]})
            return message

        rewritten = (rewritten or "").strip().strip('"').strip("'").strip()
        if not rewritten or len(rewritten) > 400:
            return message
        if rewritten.lower() == message.lower():
            return message

        # Language mismatch guard: if rewrite changed the language, fall back
        if _script_label(rewritten) != _script_label(message):
            log.warning(
                "query_rewrite_lang_mismatch",
                extra={
                    "expected": _script_label(message),
                    "actual": _script_label(rewritten),
                },
            )
            return message

        return rewritten

    def _format_history(self, conversation: Conversation) -> str:
        if not conversation.messages:
            return ""
        recent = conversation.messages[-self._max_history_turns * 2 :]
        lines = []
        for m in recent:
            if m.role == Role.USER:
                lines.append(f"User: {m.content}")
            elif m.role == Role.ASSISTANT:
                lines.append(f"Assistant: {m.content}")
        return "\n".join(lines)
