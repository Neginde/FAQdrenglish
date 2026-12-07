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

Yields:
  - First item: ("__conversation_id__", conversation_id)
  - Then: sanitized text chunks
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
from app.services.response_postprocessor import detect_social, social_response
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
    ) -> AsyncIterator[str | tuple]:
        """
        Yields:
          1. ("__conversation_id__", conversation_id)   ← first item
          2. text chunks (str)
        """
        settings = get_settings()
        started = time.perf_counter()

        # ── 1. load / create conversation ─────────────────
        conv = None
        if conversation_id:
            conv = await asyncio.to_thread(self._repo.get, conversation_id)
        if conv is None:
            conv = Conversation()

        # First yield: conversation_id
        yield ("__conversation_id__", conv.id)

        had_history = bool(conv.messages)
        rewritten_query: str | None = None
        items: list[FAQItem] = []
        full_answer = ""
        buffer = StreamBuffer(self._buffer_cfg)

        # ── 1.5. social bypass (before LLM) ──────────
        social_kind = detect_social(user_message)
        if social_kind is not None:
            from app.domain.prompts import _script_label as _lang
            lang = _lang(user_message)
            answer = social_response(social_kind, lang)
            log.info("social_bypass", extra={"kind": social_kind, "lang": lang})

            # Persist to conversation history
            conv.add(Message(role=Role.USER, content=user_message))
            conv.add(Message(role=Role.ASSISTANT, content=answer))
            try:
                await asyncio.to_thread(self._repo.save, conv)
            except Exception as e:
                log.warning("save_failed", extra={"err": str(e)[:200]})

            yield answer
            return

        try:
            # ── 2. query rewrite (history only) ─────────
            query = user_message
            if had_history and self._enable_rewrite and self._rewriter is not None:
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
                retrieved_count=len(items),
            )

            # ── 5. stream LLM tokens → buffer → yield ───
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

        except Exception:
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
                        if buffer.first_emit_latency is not None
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
                    extra={
                        "original": user_message[:80],
                        "rewritten": rewritten_query[:80],
                    },
                )

    # ─────────────────────────────────────────────────────
    async def handle(
        self,
        *,
        conversation_id: str | None,
        user_message: str,
    ) -> tuple[str, str]:
        """Non-streaming version.

        Returns:
            (conversation_id, full_answer)
        """
        full_answer = ""
        conv_id: str | None = None

        async for item in self.handle_stream(
            conversation_id=conversation_id,
            user_message=user_message,
        ):
            if isinstance(item, tuple) and item[0] == "__conversation_id__":
                conv_id = item[1]
                continue
            full_answer += item

        return conv_id or "", full_answer
