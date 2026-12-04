"""Query rewriting — turn a follow-up message into a standalone search query.

Runs BEFORE retrieval when conversation history exists and
settings.enable_query_rewrite is True.

Failure mode: any exception returns the original message unchanged, so
retrieval still works with the raw query (fail-open).
"""

from __future__ import annotations

from app.core.logging import get_logger
from app.domain.models import Conversation, Message, Role
from app.domain.prompts import QUERY_REWRITE_PROMPT
from app.services.llm_client import LLMClient

log = get_logger("query_rewriter")


class LLMQueryRewriter:
    def __init__(self, llm: LLMClient, max_history_turns: int = 3) -> None:
        self._llm = llm
        self._max_history_turns = max_history_turns

    def rewrite(self, conversation: Conversation, message: str) -> str:
        """Return a standalone query. Falls back to `message` on any error."""
        history = self._format_history(conversation)
        if not history:
            # No history → already standalone
            return message

        prompt = QUERY_REWRITE_PROMPT.format(history=history, message=message)
        try:
            rewritten = self._llm.generate(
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
        return rewritten

    def _format_history(self, conversation: Conversation) -> str:
        if not conversation.messages:
            return ""
        # Last N turns (user+assistant pairs)
        recent = conversation.messages[-self._max_history_turns * 2 :]
        lines = []
        for m in recent:
            if m.role == Role.USER:
                lines.append(f"User: {m.content}")
            elif m.role == Role.ASSISTANT:
                lines.append(f"Assistant: {m.content}")
        return "\n".join(lines)
