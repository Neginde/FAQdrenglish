"""Live RAG evaluation tests against data/faq_normalized_v1.json and Qdrant/Ollama.

Run explicitly when Qdrant + Ollama are running:
    pytest -m live_rag -v -s
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from app.api.deps import get_chat_service, get_retriever_dep


DATASET_PATH = Path("data/faq_normalized_v1.json")


def _load_sample_faqs(limit: int = 10) -> list[dict]:
    if not DATASET_PATH.exists():
        pytest.skip(f"Dataset not found: {DATASET_PATH}")
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("items") or raw.get("faqs") or raw.get("data") or []
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    valid = []
    for idx, row in enumerate(items):
        if isinstance(row, dict):
            q = (row.get("question") or row.get("q") or "").strip()
            a = (row.get("answer") or row.get("a") or "").strip()
            if q and a:
                valid.append({
                    "id": str(row.get("id", idx)),
                    "question": q,
                    "answer": a,
                })
        if len(valid) >= limit:
            break
    if not valid:
        pytest.skip("No valid question/answer pairs found in dataset")
    return valid


@pytest.mark.live_rag
@pytest.mark.asyncio
async def test_live_retrieval_recall_at_k():
    samples = _load_sample_faqs(limit=10)
    retriever = get_retriever_dep()

    hits = 0
    for row in samples:
        retrieved = await retriever.retrieve(row["question"], top_k=3)
        joined_ctx = " ".join(f"{it.question} {it.answer}" for it in retrieved)
        key_tokens = [w for w in row["answer"].split() if len(w) >= 3][:3]
        matched = any(it.id == row["id"] for it in retrieved) or any(
            tok in joined_ctx for tok in key_tokens
        )
        if matched:
            hits += 1

    recall_at_3 = hits / len(samples)
    print(f"\n[Live Eval] Recall@3 on {len(samples)} FAQs: {recall_at_3:.2%} ({hits}/{len(samples)})")
    assert recall_at_3 >= 0.5, f"Recall@3 too low: {recall_at_3:.2%}"


@pytest.mark.live_rag
@pytest.mark.asyncio
async def test_live_multi_turn_conversation_flow():
    svc = get_chat_service()
    cid, ans1 = await svc.handle(
        conversation_id=None,
        user_message="دوره انگلیسی کودکان برای چه رنج سنی است؟",
    )
    assert cid
    assert len(ans1.strip()) > 0

    _, ans2 = await svc.handle(
        conversation_id=cid,
        user_message="شهریه‌اش چقدره؟",
    )
    assert len(ans2.strip()) > 0
    print(f"\n[Multi-Turn Live] conv_id={cid}\nTurn1: {ans1}\nTurn2: {ans2}")
