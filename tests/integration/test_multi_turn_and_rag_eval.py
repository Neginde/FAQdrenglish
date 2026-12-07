"""Integration & RAG quality evaluation tests (multi-turn, faithfulness, API contract)."""

import json
import pytest


def _parse_sse_events(raw_body: str):
    events = []
    for line in raw_body.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            if payload == "[DONE]":
                events.append({"type": "done"})
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                parsed = payload
            events.append({"type": "data", "value": parsed})
    return events


def test_stream_emits_conversation_id_first_and_persists_history(test_client):
    r1 = test_client.post("/v1/chat/stream", json={"message": "قیمت دوره چنده؟"})
    assert r1.status_code == 200
    events1 = _parse_sse_events(r1.text)
    assert events1[0]["type"] == "data"
    assert isinstance(events1[0]["value"], dict)
    assert events1[0]["value"]["type"] == "conversation_id"
    conv_id = events1[0]["value"]["conversation_id"]
    assert conv_id
    assert events1[-1]["type"] == "done"

    # Second turn in the same conversation
    r2 = test_client.post(
        "/v1/chat/stream",
        json={"message": "برای چه سنی مناسبه؟", "conversation_id": conv_id},
    )
    assert r2.status_code == 200
    events2 = _parse_sse_events(r2.text)
    assert events2[0]["value"]["conversation_id"] == conv_id

    # Verify history endpoint contains all 4 messages
    conv_resp = test_client.get(f"/v1/conversations/{conv_id}")
    assert conv_resp.status_code == 200
    msgs = conv_resp.json()["messages"]
    assert len(msgs) == 4
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]


def test_non_streaming_chat_endpoint_and_delete_conversation(test_client):
    r = test_client.post("/v1/chat", json={"message": "شهریه چقدره؟"})
    assert r.status_code == 200
    data = r.json()
    assert data["conversation_id"]
    assert len(data["answer"]) > 0

    del_resp = test_client.delete(f"/v1/conversations/{data['conversation_id']}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True}

    after_del = test_client.get(f"/v1/conversations/{data['conversation_id']}")
    assert after_del.status_code == 404


def test_rejects_oversized_message(test_client):
    r = test_client.post("/v1/chat", json={"message": "الف" * 2005})
    assert r.status_code == 422


@pytest.mark.parametrize(
    "question,forbidden_claims",
    [
        ("قیمت دوره چنده؟", ["۵۰ میلیون", "رایگان", "اقساط ۱۰ ساله"]),
        ("دوره برای چه سنی است؟", ["بزرگسالان ۶۰ سال", "نوزادان"]),
    ],
)
def test_rag_faithfulness_guard_against_contradictory_claims(test_client, question, forbidden_claims):
    r = test_client.post("/v1/chat", json={"message": question})
    assert r.status_code == 200
    answer = r.json()["answer"]
    for bad_claim in forbidden_claims:
        assert bad_claim not in answer
