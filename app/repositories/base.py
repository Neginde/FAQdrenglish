"""Repository protocol for Conversation persistence (sync)."""

from __future__ import annotations

from typing import Protocol

from app.domain.models import Conversation


class ConversationRepository(Protocol):
    def get(self, conversation_id: str) -> Conversation | None: ...
    def save(self, conv: Conversation) -> None: ...
    def delete(self, conversation_id: str) -> bool: ...
    def list_recent(self, limit: int = 20) -> list[Conversation]: ...
