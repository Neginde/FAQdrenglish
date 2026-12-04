"""Chat orchestration — async streaming pipeline.

Flow (per request):
  1. load/create conversation         (asyncio.to_thread — SQLite sync)
  2. query rewrite (if history)       (async — OllamaClient.generate)
  3. retrieve FAQs                    (async — Retriever.retrieve)
  4. build messages (cache-friendly)  (sync — prompts.build_messages)
  5. stream LLM tokens                (async — OllamaClient.stream)
     → buffer + sanitize via StreamBuffer
  6. save conversation                (asyncio.to_thread)
  7. log interaction                  (sync, non-blocking enough)

Yields sanitized chunks only. The frontend accumulates them into the final
answer. Sources (retrieved FAQs) are logged server-side, NOT returned to the
client.
"""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from app.core.config import get_settings
from app.core.logging import get_logger, log_interaction
from app.domain.language import detect_language
from app.domain.models import Conversation, Message, Role
from app.domain.prompts import build_messages
from app.domain.streaming import StreamBuffer, StreamBufferConfig
from app.rag.faq_item import FAQItem
from app.rag.retriever import Retriever
from app.repositories.base import ConversationRepository
from app.services.llm_client import LLMClient
from app.services.query_rewriter import LLMQueryRewriter

log = get_logger("chat")


class ChatService:
    def __init__(
        self,
        repo: ConversationRepository,
        retriever: Retriever,
        llm: LLMClient,
        rewriter: LLMQueryRewriter | None = None,
        *,
        history_limit: int = 6,
        enable_query_rewrite: bool = True,
        stream_buffer_size: int = 30,
        min_first_emit_chars: int = 80,
        min_first_emit_wait: float = 0.35,
    ) -> None:
        self._repo = repo
        self._retriever = retriever
        self._llm = llm
        self._rewriter = rewriter
        self._history_limit = history_limit
        self._enable_rewrite = enable_query_rewrite and rewriter is not None
        self._buffer_cfg = StreamBufferConfig(
            buffer_size=stream_buffer_size,
            min_first_emit_chars=min_first_emit_chars,
            min_first_emit_wait=min_first_emit_wait,
        )

    # ─────────────────────────────────────────────────────
    async def handle_stream(
        self,
        *,
        conversation_id: str | None,
        user_message: str,
    ) -> AsyncIterator[str]:
        """Yield sanitized answer chunks. Saves conversation + logs after."""
        settings = get_settings()
        started = time.perf_counter()

        # ── 1. load/create conversation ─────────────────
        conv = None
        if conversation_id:
            conv = await asyncio.to_thread(self._repo.get, conversation_id)
        if conv is None:
            conv = Conversation()

        had_history = bool(conv.messages)
        rewritten_query: str | None = None
        items: list[FAQItem] = []
        full_answer = ""
        error: Exception | None = None

        try:
            # ── 2. query rewrite (history only) ─────────
            query = user_message
            if had_history and self._enable_rewrite:
                try:
                    query = await self._rewriter.rewrite(conv, user_message)
                    rewritten_query = query
                except Exception as e:
                    log.warning("rewrite_failed", extra={"err": str(e)[:200]})
                    query = user_message

            # ── 3. retrieve ─────────────────────────────
            items = await self._retriever.retrieve(query)
            context_text = self._retriever.format_context(items)

            # ── 4. build messages ───────────────────────
            msgs = build_messages(
                conversation=conv,
                context_text=context_text,
                user_message=user_message,
                support_whatsapp_fa=settings.support_whatsapp_fa,
                history_limit=self._history_limit,
            )

            # ── 5. stream LLM tokens → buffer → yield ───
            buffer = StreamBuffer(self._buffer_cfg)
            async for token in self._llm.stream(msgs):
                for chunk in buffer.feed(token):
                    full_answer += chunk
                    yield chunk
            for chunk in buffer.flush():
                full_answer += chunk
                yield chunk

            # If model produced nothing at all, emit the fallback
            if not buffer.produced and not full_answer:
                from app.rag.no_answer import build_no_answer_message

                fallback = build_no_answer_message(detect_language(user_message))
                full_answer = fallback
                yield fallback

        except Exception as e:
            error = e
            log.exception("chat_stream_error")
            from app.rag.no_answer import build_no_answer_message

            fallback = build_no_answer_message(detect_language(user_message))
            if not full_answer:
                full_answer = fallback
                yield fallback
        finally:
            # ── 6. persist conversation ─────────────────
            latency_ms = int((time.perf_counter() - started) * 1000)
            try:
                conv.add(Message(role=Role.USER, content=user_message))
                conv.add(Message(role=Role.ASSISTANT, content=full_answer))
                await asyncio.to_thread(self._repo.save, conv)
            except Exception as save_err:
                log.error("save_failed", extra={"err": str(save_err)[:200]})

            # ── 7. log interaction ──────────────────────
            try:
                log_interaction(
                    question=user_message,
                    context_chunks=[
                        {"id": it.id, "question": it.question, "score": it.score}
                        for it in items
                    ],
                    response_text=full_answer,
                    timings={
                        "total_ms": latency_ms,
                        "first_emit_ms": int(
                            (buffer.first_emit_latency or 0) * 1000
                        )
                        if "buffer" in locals()
                        else None,
                    },
                    language=detect_language(user_message),
                    conversation_id=conv.id,
                )
            except Exception as log_err:
                log.warning("log_failed", extra={"err": str(log_err)[:200]})

            if rewritten_query:
                log.info(
                    "rewritten_query",
                    extra={"original": user_message[:80], "rewritten": rewritten_query[:80]},
                )
