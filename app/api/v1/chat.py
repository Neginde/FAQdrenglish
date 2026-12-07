"""Chat endpoints — streaming + non-streaming."""

from __future__ import annotations

import json
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import get_app_settings, get_chat_service, get_limiter
from app.core.exceptions import RateLimitError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["chat"])


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _sse_text(text: str) -> str:
    """SSE frame with JSON-encoded string."""
    return f"data: {json.dumps(text, ensure_ascii=False)}\n\n"


def _sse_meta(conversation_id: str) -> str:
    """First SSE event containing conversation_id."""
    payload = {"type": "conversation_id", "conversation_id": conversation_id}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    svc: ChatService = Depends(get_chat_service),
    limiter=Depends(get_limiter),
    settings=Depends(get_app_settings),
) -> StreamingResponse:
    ip = _client_ip(request)
    if not limiter.allow(ip):
        raise RateLimitError(
            "Too many requests", retry_after=int(settings.rate_limit_window)
        )

    async def event_gen() -> AsyncIterator[str]:
        conversation_id: str | None = None
        try:
            async for item in svc.handle_stream(
                conversation_id=body.conversation_id,
                user_message=body.message,
            ):
                # First item is the conversation_id (special marker)
                if isinstance(item, tuple) and item[0] == "__conversation_id__":
                    conversation_id = item[1]
                    yield _sse_meta(conversation_id)
                    continue

                # Normal text chunk
                yield _sse_text(item)

        except Exception:
            yield _sse_text("متأسفانه خطایی رخ داد. لطفاً دوباره تلاش کن.")
        finally:
            yield "data: [DONE]\n\n"

    response = StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

    # We cannot set the header easily after streaming starts,
    # so the main way is the first SSE event.
    # (Header will be set in non-streaming endpoint)
    return response


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    svc: ChatService = Depends(get_chat_service),
    limiter=Depends(get_limiter),
    settings=Depends(get_app_settings),
):
    """Non-streaming chat endpoint."""
    ip = _client_ip(request)
    if not limiter.allow(ip):
        raise RateLimitError(
            "Too many requests", retry_after=int(settings.rate_limit_window)
        )

    conversation_id, answer = await svc.handle(
        conversation_id=body.conversation_id,
        user_message=body.message,
    )

    return ChatResponse(
        conversation_id=conversation_id,
        answer=answer,
    )
