"""Chat streaming endpoint."""

from __future__ import annotations

import html
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import get_app_settings, get_chat_service, get_limiter
from app.core.exceptions import RateLimitError
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["chat"])


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _sse_text(text: str) -> str:
    safe = html.escape(text, quote=False).replace("\n", "<br>")
    return f"data: {safe}\n\n"


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    svc: ChatService = Depends(get_chat_service),
    limiter=Depends(get_limiter),
    settings=Depends(get_app_settings),
) -> StreamingResponse:
    """SSE streaming chat. Yields sanitized text chunks."""
    ip = _client_ip(request)
    if not limiter.allow(ip):
        raise RateLimitError(
            "Too many requests", retry_after=int(settings.rate_limit_window)
        )

    async def event_gen() -> AsyncIterator[str]:
        try:
            async for chunk in svc.handle_stream(
                conversation_id=body.conversation_id,
                user_message=body.message,
            ):
                yield _sse_text(chunk)
        except Exception:
            yield _sse_text("متأسفانه خطایی رخ داد. لطفاً دوباره تلاش کن.")
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
