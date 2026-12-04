"""SQLite ConversationRepository — production implementation.

Schema:
  conversations(id, summary, created_at, updated_at)
  messages(id, conversation_id, role, content, created_at)

Foreign key with ON DELETE CASCADE ensures messages are cleaned up when
a conversation is deleted.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from app.domain.models import Conversation, Message, Role


class SQLiteConversationRepository:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    summary TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                )
                """
            )
            c.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conv "
                "ON messages(conversation_id, created_at)"
            )
            c.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_updated "
                "ON conversations(updated_at DESC)"
            )

    async def get(self, conversation_id: str) -> Conversation | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not row:
                return None
            msg_rows = c.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at",
                (conversation_id,),
            ).fetchall()

        conv = Conversation(
            id=row["id"],
            summary=row["summary"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
        for m in msg_rows:
            conv.messages.append(
                Message(
                    id=m["id"],
                    role=Role(m["role"]),
                    content=m["content"],
                    created_at=datetime.fromisoformat(m["created_at"]),
                )
            )
        return conv

    async def save(self, conv: Conversation) -> None:
        with self._conn() as c:
            c.execute(
                """
                INSERT INTO conversations(id, summary, created_at, updated_at)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (
                    conv.id,
                    conv.summary,
                    conv.created_at.isoformat(),
                    conv.updated_at.isoformat(),
                ),
            )
            for m in conv.messages:
                c.execute(
                    """
                    INSERT OR REPLACE INTO messages
                        (id, conversation_id, role, content, created_at)
                    VALUES(?, ?, ?, ?, ?)
                    """,
                    (
                        m.id,
                        conv.id,
                        m.role.value,
                        m.content,
                        m.created_at.isoformat(),
                    ),
                )

    async def delete(self, conversation_id: str) -> bool:
        with self._conn() as c:
            cur = c.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
            return cur.rowcount > 0

    async def list_recent(self, limit: int = 20) -> list[Conversation]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id FROM conversations ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[Conversation] = []
        for r in rows:
            conv = await self.get(r["id"])
            if conv:
                out.append(conv)
        return out
