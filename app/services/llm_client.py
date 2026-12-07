"""Ollama LLM client — async streaming + non-streaming generate.

Uses httpx.AsyncClient (native async, no event-loop blocking).
Concurrency to the GPU is controlled by an internal asyncio.Semaphore
sized to settings.max_concurrent_llm. When the GPU is saturated,
extra requests wait *non-blockingly* inside the semaphore — the event
loop stays free to accept new connections and serve other endpoints.

Yields RAW tokens; buffering/sanitizing is done by the caller
(chat_service via domain.streaming.StreamBuffer).
"""

from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator, Protocol

import httpx

from app.core.config import get_settings
from app.core.exceptions import LLMError
from app.domain.models import Message


class LLMClient(Protocol):
    def stream(self, messages: list[Message]) -> AsyncIterator[str]: ...
    async def generate(self, messages: list[Message]) -> str: ...


def _to_ollama_messages(messages: list[Message]) -> list[dict]:
    return [{"role": m.role.value, "content": m.content} for m in messages]


class OllamaClient:
    """Async Ollama chat client with GPU concurrency control.

    - `stream()` is an async generator: `async for chunk in client.stream(msgs)`
    - `generate()` is a coroutine: `await client.generate(msgs)`
    - Both acquire `self._semaphore` to cap concurrent GPU work.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        keep_alive: str = "24h",
        timeout: float = 120.0,
        connect_timeout: float = 10.0,
        max_concurrent: int = 2,
        max_tokens: int = 200,
        options: dict | None = None,
    ) -> None:
        self._chat_url = f"{base_url.rstrip('/')}/api/chat"
        self._generate_url = f"{base_url.rstrip('/')}/api/generate"
        self._model = model
        self._keep_alive = keep_alive
        self._timeout = httpx.Timeout(timeout, connect=connect_timeout)
        self._max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_tokens = max_tokens
        self._options = options or {
            "temperature": 0.3,
            "top_p": 0.9,
            "num_ctx": 4096,
            "num_predict": max_tokens,   # ← پاسخ اصلی (stream)
        }

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    # ── health / warm-up ─────────────────────────────
    async def warm_up(self, timeout: float = 180.0) -> bool:
        """Load the model into memory. Returns True on success."""
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                await client.post(
                    self._generate_url,
                    json={"model": self._model, "keep_alive": self._keep_alive},
                )
            return True
        except Exception:
            return False

    # ── streaming ────────────────────────────────────
    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield raw text chunks from Ollama, holding the GPU semaphore."""
        payload = {
            "model": self._model,
            "messages": _to_ollama_messages(messages),
            "stream": True,
            "keep_alive": self._keep_alive,
            "options": self._options,
        }
        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    async with client.stream(
                        "POST", self._chat_url, json=payload
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except json.JSONDecodeError as e:
                                raise LLMError(
                                    f"Invalid JSON from Ollama: {e}"
                                ) from e
                            if "error" in chunk:
                                raise LLMError(chunk["error"])
                            text = chunk.get("message", {}).get("content", "")
                            if text:
                                yield text
            except httpx.HTTPError as e:
                raise LLMError(f"Ollama request failed: {e}") from e

    # ── non-streaming ────────────────────────────────
    async def generate(self, messages: list[Message]) -> str:
        """Non-streaming generation (used by query rewriting)."""
        payload = {
            "model": self._model,
            "messages": _to_ollama_messages(messages),
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {**self._options, "num_predict": 128},
        }
        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(self._chat_url, json=payload)
                    response.raise_for_status()
                    data = response.json()
            except httpx.HTTPError as e:
                raise LLMError(f"Ollama request failed: {e}") from e
        if "error" in data:
            raise LLMError(data["error"])
        return data.get("message", {}).get("content", "").strip()


_llm: OllamaClient | None = None


def get_llm_client() -> OllamaClient:
    global _llm
    if _llm is None:
        s = get_settings()
        _llm = OllamaClient(
            base_url=s.ollama_url,
            model=s.ollama_model,
            keep_alive=s.keep_alive,
            max_concurrent=s.max_concurrent_llm,
            max_tokens=getattr(s, "llm_max_tokens", 200),
        )
    return _llm
