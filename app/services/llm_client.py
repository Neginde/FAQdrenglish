"""Ollama LLM client — sync streaming + non-streaming generate.

Extracted from search_engine.py call_ollama_stream (but SIMPLIFIED):
- This module yields RAW tokens. Buffer/sanitize is done by the caller
  (chat_service uses domain.streaming.StreamBuffer).
- Streaming is sync (requests). Callers in async context should wrap with
  asyncio.to_thread() and pass an async generator adapter.
"""

from __future__ import annotations

import json
from typing import Iterator, Protocol

import requests

from app.core.config import get_settings
from app.core.exceptions import LLMError
from app.domain.models import Message


class LLMClient(Protocol):
    def stream(self, messages: list[Message]) -> Iterator[str]: ...
    def generate(self, messages: list[Message]) -> str: ...


def _to_ollama_messages(messages: list[Message]) -> list[dict]:
    return [{"role": m.role.value, "content": m.content} for m in messages]


class OllamaClient:
    """Ollama chat client.

    Note: `stream()` is a sync generator. In async code, wrap it with
    `asyncio.to_thread` + a bridge, or iterate from a worker thread.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        keep_alive: str = "24h",
        timeout: tuple[float, float] = (10.0, 120.0),
        options: dict | None = None,
    ) -> None:
        self._chat_url = f"{base_url.rstrip('/')}/api/chat"
        self._generate_url = f"{base_url.rstrip('/')}/api/generate"
        self._model = model
        self._keep_alive = keep_alive
        self._timeout = timeout
        self._options = options or {
            "temperature": 0.3,
            "top_p": 0.9,
            "num_ctx": 4096,
        }

    # ── health / warm-up ─────────────────────────────
    def warm_up(self, timeout: float = 180.0) -> bool:
        """Load the model into memory. Returns True on success."""
        try:
            requests.post(
                self._generate_url,
                json={"model": self._model, "keep_alive": self._keep_alive},
                timeout=timeout,
            )
            return True
        except Exception:
            return False

    # ── streaming ────────────────────────────────────
    def stream(self, messages: list[Message]) -> Iterator[str]:
        """Yield raw text chunks from Ollama. No buffering/sanitizing here."""
        payload = {
            "model": self._model,
            "messages": _to_ollama_messages(messages),
            "stream": True,
            "keep_alive": self._keep_alive,
            "options": self._options,
        }
        try:
            response = requests.post(
                self._chat_url, json=payload, stream=True, timeout=self._timeout
            )
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode("utf-8"))
                if "error" in chunk:
                    raise LLMError(chunk["error"])
                text = chunk.get("message", {}).get("content", "")
                if text:
                    yield text
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        except json.JSONDecodeError as e:
            raise LLMError(f"Invalid JSON from Ollama: {e}") from e

    # ── non-streaming ────────────────────────────────
    def generate(self, messages: list[Message]) -> str:
        """Non-streaming generation (used by query rewriting)."""
        payload = {
            "model": self._model,
            "messages": _to_ollama_messages(messages),
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {**self._options, "num_predict": 128},
        }
        try:
            response = requests.post(
                self._chat_url, json=payload, timeout=self._timeout
            )
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise LLMError(data["error"])
            return data.get("message", {}).get("content", "").strip()
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed: {e}") from e


_llm: OllamaClient | None = None


def get_llm_client() -> OllamaClient:
    global _llm
    if _llm is None:
        s = get_settings()
        _llm = OllamaClient(
            base_url=s.ollama_url,
            model=s.ollama_model,
            keep_alive=s.keep_alive,
        )
    return _llm 
