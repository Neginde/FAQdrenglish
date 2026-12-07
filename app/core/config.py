from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, loaded from env / .env file.

    Field names map to ENV vars case-insensitively (e.g. `OLLAMA_URL` -> `ollama_url`).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── App ─────────────────────────────────────────────
    app_name: str = "FAQdrenglish"
    app_env: Literal["dev", "staging", "prod"] = "dev"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # ── API ─────────────────────────────────────────────
    api_v1_prefix: str = "/v1"
    allowed_origins: str = "*"
    rate_limit_max: int = 30
    rate_limit_window: float = 60.0

    # ── LLM (Ollama) ────────────────────────────────────
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:12b"
    ollama_num_parallel: int = 4
    max_concurrent_llm: int = 2
    llm_max_tokens: int = 200
    queue_timeout: float = 10.0
    keep_alive: str = "24h"

    # ── Embedding (BGE-M3) ─────────────────────────────
    bge_model_path: str = "./bge-m3"
    bge_device: Literal["cpu", "cuda"] = "cpu"

    # ── Qdrant ──────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "faq_collection_v2_hybrid"
    dense_threshold: float = 0.55
    relative_gap: float = 0.10

    # ── Retrieval / Streaming ──────────────────────────
    retrieval_top_k: int = 3
    stream_buffer_size: int = 30
    min_first_emit_chars: int = 80
    min_first_emit_wait: float = 0.35
    max_question_chars: int = 500

    # ── Memory / History ────────────────────────────────
    memory_backend: Literal["sqlite", "memory"] = "sqlite"
    sqlite_path: str = "./data/app.db"
    history_max_messages: int = 6
    enable_query_rewrite: bool = True

    # ── TTS (AvalAI) ────────────────────────────────────
    avalai_api_key: str = ""
    avalai_base_url: str = "https://api.avalai.ir/v1"
    avalai_model: str = "gemini-3.8-flash-tts"
    tts_default_voice: str = "marin"

    # ── Cache ───────────────────────────────────────────
    static_cache_ttl: float = 300.0

    # ── Support contact (used in fallback messages) ─────
    support_whatsapp: str = "09195306365"

    # ── Derived helpers ────────────────────────────────
    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def support_whatsapp_fa(self) -> str:
        return self.support_whatsapp.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))

    @property
    def sqlite_abs_path(self) -> Path:
        p = Path(self.sqlite_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
