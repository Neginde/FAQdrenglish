"""Integration test for /v1/chat/stream via TestClient."""

import json


def test_chat_stream_returns_sse_chunks(test_client):
    resp = test_client.post(
        "/v1/chat/stream",
        json={"message": "قیمت دوره؟", "conversation_id": None},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "data: " in body
    assert "data: [DONE]" in body
    # Full answer reconstructs from chunks
    assert "قیمت" in body and "می‌شه" in body


def test_chat_stream_rejects_empty_message(test_client):
    resp = test_client.post(
        "/v1/chat/stream",
        json={"message": "", "conversation_id": None},
    )
    assert resp.status_code == 422  # Pydantic min_length


def test_health(test_client):
    resp = test_client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
