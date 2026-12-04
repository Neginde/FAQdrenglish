"""In-memory ConversationRepository — for tests and dev. Sync."""

from __future__ import annotations

from app.domain.models import Conversation


class InMemoryConversationRepository:
    def __init__(self) -> None:
        self._store: dict[str, Conversation] = {}

    def get(self, conversation_id: str) -> Conversation | None:
        return self._store.get(conversation_id)

    def save(self, conv: Conversation) -> None:
        self._store[conv.id] = conv

    def delete(self, conversation_id: str) -> bool:
        return self._store.pop(conversation_id, None) is not None

    def list_recent(self, limit: int = 20) -> list[Conversation]:
        items = sorted(self._store.values(), key=lambda c: c.updated_at, reverse=True)
        return items[:limit]
