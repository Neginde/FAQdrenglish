"""FastAPI application factory + lifespan."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.api.v1.router import router as v1_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.middleware import install_middlewares
from app.services.llm_client import get_llm_client

templates = Jinja2Templates(directory="templates")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    log = logging.getLogger("startup")
    log.info("starting", extra={"env": settings.app_env, "version": "0.2.0"})

    # Warm up Ollama in background (don't block startup)
    async def _warm():
        llm = get_llm_client()
        ok = await llm.warm_up()
        log.info("llm_warm_up", extra={"ok": ok})

    asyncio.create_task(_warm())
    yield

    # Shutdown: close Qdrant store
    from app.api.deps import get_qdrant
    try:
        await get_qdrant().close()
    except Exception:
        pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.2.0",
        lifespan=lifespan,
    )

    install_middlewares(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(v1_router, prefix=settings.api_v1_prefix)

    # Legacy UI (kept during transition)
    if Path("templates/index.html").exists():
        @app.get("/", response_class=HTMLResponse)
        @app.get("/ui", response_class=HTMLResponse)
        async def index(request: Request):
            return templates.TemplateResponse("index.html", {"request": request})

    return app


app = create_app()
