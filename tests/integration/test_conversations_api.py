"""Integration test for conversation history endpoints."""

from app.api.deps import get_conversation_repo
from app.domain.models import Conversation, Message, Role
from app.repositories.inmemory import InMemoryConversationRepository


def test_get_conversation(test_client):
    repo = InMemoryConversationRepository()
    c = Conversation()
    c.add(Message(role=Role.USER, content="سلام"))
    c.add(Message(role=Role.ASSISTANT, content="سلام!"))
    repo.save(c)

    app = test_client.app
    app.dependency_overrides[get_conversation_repo] = lambda: repo

    resp = test_client.get(f"/v1/conversations/{c.id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == c.id
    assert len(data["messages"]) == 2
    assert data["messages"][0]["content"] == "سلام"

    app.dependency_overrides.pop(get_conversation_repo, None)


def test_get_conversation_not_found(test_client):
    resp = test_client.get("/v1/conversations/does-not-exist")
    assert resp.status_code == 404
