"""Streaming buffer — extracted from search_engine.py call_ollama_stream.

Encapsulates:
- safe word-boundary splitting (never cut mid-word)
- minimum-before-first-emit logic (MIN_FIRST_EMIT_CHARS / MIN_FIRST_EMIT_WAIT)
- buffer size threshold for subsequent emits (STREAM_BUFFER_SIZE)
- trailing punctuation hold (avoid emitting dangling `**` / `_` / tags)

Usage:
    buf = StreamBuffer(config)
    for token in llm_tokens:
        for chunk in buf.feed(token):
            yield chunk
    for chunk in buf.flush():
        yield chunk
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from app.domain.sanitizer import sanitize

# Safe boundary for word/sentence splitting
_BOUNDARY = re.compile(r"[ \t\n\.\,\;\:\!\?\|»«\)\(\[\]\{\}\u060C\u061B\u061F\u06D4]")

# Trailing punctuation runs we hold back (to avoid splitting `**bold**`)
_TAIL = re.compile(r"(\*+|_+|</?[A-Za-z_]*)$")


def find_safe_split(buffer: str) -> int:
    """Return index just after the last safe boundary, or -1.

    Preference: last punctuation/sentence boundary, then last space.
    Never splits mid-word.
    """
    last_punct = -1
    for m in _BOUNDARY.finditer(buffer):
        last_punct = m.end()
    if last_punct > 0:
        return last_punct
    last_space = buffer.rfind(" ")
    if last_space > 0:
        return last_space
    return -1


@dataclass
class StreamBufferConfig:
    buffer_size: int = 30
    min_first_emit_chars: int = 80
    min_first_emit_wait: float = 0.35


@dataclass
class StreamBuffer:
    """Stateful buffer that emits sanitized chunks at safe boundaries."""

    config: StreamBufferConfig = field(default_factory=StreamBufferConfig)
    _buffer: str = ""
    _emitted_once: bool = False
    _produced: bool = False
    _started_at: float = field(default_factory=time.time)
    _first_emit_at: float | None = None

    @property
    def produced(self) -> bool:
        return self._produced

    @property
    def first_emit_latency(self) -> float | None:
        if self._first_emit_at is None:
            return None
        return round(self._first_emit_at - self._started_at, 3)

    def feed(self, chunk: str) -> list[str]:
        """Append a token; return zero or more chunks ready to emit."""
        if not chunk:
            return []
        self._buffer += chunk
        now = time.time()

        enough_chars = len(self._buffer) >= self.config.buffer_size
        first_ready = (not self._emitted_once) and (
            len(self._buffer) >= self.config.min_first_emit_chars
            or (now - self._started_at) >= self.config.min_first_emit_wait
        )
        should_try = first_ready if not self._emitted_once else enough_chars

        if not should_try:
            return []

        split = find_safe_split(self._buffer)

        if split <= 0:
            if enough_chars and len(self._buffer) > self.config.buffer_size * 3:
                split = self._buffer.rfind(" ")
                if split <= 0:
                    split = len(self._buffer)
            else:
                return []

        head, self._buffer = self._buffer[:split], self._buffer[split:]

        hold = ""
        m = _TAIL.search(head)
        if m:
            hold, head = head[m.start():], head[:m.start()]
        if head:
            if self._first_emit_at is None:
                self._first_emit_at = now
            self._emitted_once = True
            self._produced = True
            self._buffer = hold + self._buffer
            return [sanitize(head)]
        self._buffer = hold + self._buffer
        return []

    def flush(self) -> list[str]:
        """Emit remaining buffer as final chunk(s)."""
        tail = sanitize(self._buffer).rstrip()
        self._buffer = ""
        if tail:
            if self._first_emit_at is None:
                self._first_emit_at = time.time()
            self._produced = True
            return [tail]
        return []
