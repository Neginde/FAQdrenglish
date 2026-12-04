"""Structured JSON logging + request-id propagation via ContextVar.

We keep the original `log_interaction` JSONL format (logs/chat_logs.jsonl)
so the existing `export_logs.py` continues to work.
"""

import json
import logging
import sys
from contextvars import ContextVar
from pathlib import Path

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "msg": record.getMessage(),
        }
        # merge extra fields (but skip logging internals)
        for k, v in record.__dict__.items():
            if k in (
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
                "asctime", "request_id",
            ):
                continue
            payload[k] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # silence noisy third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "qdrant_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ── Interaction log (JSONL) ─────────────────────────────

_LOG_DIR = Path("logs")
_INTERACTION_LOG = _LOG_DIR / "chat_logs.jsonl"


def log_interaction(
    *,
    question: str,
    context_chunks: list[dict] | None,
    response_text: str,
    timings: dict | None = None,
    language: str | None = None,
    conversation_id: str | None = None,
) -> None:
    """Append one line to logs/chat_logs.jsonl.

    Kept compatible with the original `log_interaction` in search_engine.py,
    with an extra optional `conversation_id` field.
    """
    import datetime as _dt

    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": str(_dt.datetime.now()),
        "conversation_id": conversation_id,
        "question": question,
        "language": language,
        "retrieved_count": len(context_chunks or []),
        "response": response_text,
        "timings": timings or {},
    }
    with open(_INTERACTION_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
