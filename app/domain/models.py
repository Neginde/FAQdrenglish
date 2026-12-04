"""Domain models for chat: Message and Conversation.

Pure dataclasses (no framework dependency). Repositories persist these.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    role: Role
    content: str
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: str(uuid4()))
    messages: list[Message] = field(default_factory=list)
    summary: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def add(self, msg: Message) -> None:
        self.messages.append(msg)
        self.updated_at = datetime.now(timezone.utc)

    def recent(self, limit: int = 6) -> list[Message]:
        """Last `limit` messages (for prompt history)."""
        return self.messages[-limit:]

    def last_user(self) -> Message | None:
        for m in reversed(self.messages):
            if m.role == Role.USER:
                return m
        return None
