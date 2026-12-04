"""Typed exceptions for the application layer.

Each error has a `status_code` (HTTP) and a `code` (machine-readable string).
The global exception handler in `middleware.py` converts these to JSON responses.
"""


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str = "Internal error", *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"


class UnauthorizedError(AppError):
    status_code = 401
    code = "unauthorized"


class RateLimitError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str = "Too many requests", *, retry_after: int = 10):
        super().__init__(message, details={"retry_after": retry_after})
        self.retry_after = retry_after


class BusyError(AppError):
    status_code = 503
    code = "busy"

    def __init__(self, message: str = "Service is busy", *, retry_after: int = 3):
        super().__init__(message, details={"retry_after": retry_after})
        self.retry_after = retry_after


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class RetrievalError(AppError):
    status_code = 502
    code = "retrieval_error"


class TTSError(AppError):
    status_code = 502
    code = "tts_error"
