"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings, get_qdrant
from app.services.llm_client import get_llm_client

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(settings=Depends(get_app_settings)):
    return {"status": "ok", "version": "0.2.0", "env": settings.app_env}


@router.get("/ready")
async def ready(
    settings=Depends(get_app_settings),
    qdrant=Depends(get_qdrant),
):
    collection_ok = await qdrant.collection_exists()
    llm = get_llm_client()
    return {
        "status": "ok" if collection_ok else "degraded",
        "collection_ready": collection_ok,
        "llm_model": settings.ollama_model,
    }
