"""Repository tests (in-memory + SQLite)."""

import pytest

from app.domain.models import Conversation, Message, Role
from app.repositories.inmemory import InMemoryConversationRepository
from app.repositories.sqlite import SQLiteConversationRepository


@pytest.fixture(params=["inmemory", "sqlite"])
def repo(request, tmp_path):
    if request.param == "inmemory":
        return InMemoryConversationRepository()
    return SQLiteConversationRepository(tmp_path / "test.db")


def test_save_and_get(repo):
    c = Conversation()
    c.add(Message(role=Role.USER, content="سلام"))
    c.add(Message(role=Role.ASSISTANT, content="سلام! چطور کمکت کنم؟"))
    repo.save(c)

    got = repo.get(c.id)
    assert got is not None
    assert len(got.messages) == 2
    assert got.messages[0].content == "سلام"
    assert got.messages[1].role == Role.ASSISTANT


def test_delete(repo):
    c = Conversation()
    repo.save(c)
    assert repo.delete(c.id) is True
    assert repo.get(c.id) is None
    assert repo.delete(c.id) is False


def test_list_recent(repo):
    for i in range(3):
        c = Conversation()
        c.add(Message(role=Role.USER, content=f"msg {i}"))
        repo.save(c)
    items = repo.list_recent(limit=2)
    assert len(items) == 2
