"""Simple in-memory per-IP token bucket.

Kept from the original `app.py` behavior (deque of timestamps).
For multi-worker deploys, swap for a Redis-backed implementation later.
"""

import threading
import time
from collections import defaultdict, deque

from app.core.config import get_settings


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        self._max = max_requests
        self._window = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            q = self._buckets[key]
            while q and now - q[0] > self._window:
                q.popleft()
            if len(q) >= self._max:
                return False
            q.append(now)
            return True


_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    global _limiter
    if _limiter is None:
        s = get_settings()
        _limiter = RateLimiter(s.rate_limit_max, s.rate_limit_window)
    return _limiter
