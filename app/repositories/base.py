"""Repository protocol for Conversation persistence.

Concrete implementations:
- SQLiteConversationRepository (production)
- InMemoryConversationRepository (tests)

The service layer depends only on this protocol, not on a specific backend.
"""

from __future__ import annotations

from typing import Protocol

from app.domain.models import Conversation


class ConversationRepository(Protocol):
    async def get(self, conversation_id: str) -> Conversation | None: ...
    async def save(self, conv: Conversation) -> None: ...
    async def delete(self, conversation_id: str) -> bool: ...
    async def list_recent(self, limit: int = 20) -> list[Conversation]: ...
