"""Conversation history endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_conversation_repo
from app.core.exceptions import NotFoundError
from app.repositories.base import ConversationRepository
from app.schemas.chat import ConversationOut, MessageOut

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
):
    conv = await asyncio.to_thread(repo.get, conversation_id)
    if conv is None:
        raise NotFoundError("Conversation not found")
    return ConversationOut(
        id=conv.id,
        messages=[
            MessageOut(
                id=m.id, role=m.role.value, content=m.content, created_at=m.created_at
            )
            for m in conv.messages
        ],
        summary=conv.summary,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
):
    ok = await asyncio.to_thread(repo.delete, conversation_id)
    if not ok:
        raise NotFoundError("Conversation not found")
    return {"deleted": True}
