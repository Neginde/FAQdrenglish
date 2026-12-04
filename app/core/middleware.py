"""Request-id propagation + global exception handling + timing headers."""

import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.exceptions import AppError, RateLimitError
from app.core.logging import get_logger, request_id_ctx

log = get_logger("http")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        request_id_ctx.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except AppError as e:
            headers = {}
            if isinstance(e, RateLimitError):
                headers["Retry-After"] = str(e.retry_after)
            log.warning(
                "app_error",
                extra={
                    "error_code": e.code,
                    "status": e.status_code,
                    "error_message": e.message,
                },
            )
            return JSONResponse(
                status_code=e.status_code,
                headers=headers,
                content={
                    "error": {
                        "code": e.code,
                        "message": e.message,
                        "details": e.details,
                    },
                    "request_id": rid,
                },
            )
        except Exception:
            log.exception("unhandled_error")
            return JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "code": "internal_error",
                        "message": "Internal error",
                    },
                    "request_id": rid,
                },
            )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        response.headers["x-request-id"] = rid
        response.headers["x-latency-ms"] = str(elapsed_ms)
        log.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": elapsed_ms,
            },
        )
        return response


def install_middlewares(app: FastAPI) -> None:
    app.add_middleware(RequestContextMiddleware)
