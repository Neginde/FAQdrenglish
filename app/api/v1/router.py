"""API v1 router — aggregates all sub-routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import chat, conversations, health, tts

router = APIRouter()
router.include_router(health.router)
router.include_router(chat.router)
router.include_router(conversations.router)
router.include_router(tts.router)
