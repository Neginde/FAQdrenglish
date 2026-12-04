"""Repository factory based on settings.memory_backend."""

from __future__ import annotations

from app.core.config import get_settings
from app.repositories.inmemory import InMemoryConversationRepository
from app.repositories.sqlite import SQLiteConversationRepository


def build_conversation_repository():
    s = get_settings()
    if s.memory_backend == "memory":
        return InMemoryConversationRepository()
    return SQLiteConversationRepository(s.sqlite_abs_path)
