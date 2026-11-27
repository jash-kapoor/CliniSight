"""Simple thread-safe in-memory per-IP sliding-window rate limiter."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import HTTPException, Request, status


def get_client_ip(request: Request) -> str:
    """Extract client IP, respecting X-Forwarded-For when behind a proxy."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """Per-key sliding window rate limiter."""

    def __init__(self, window_seconds: int = 3600) -> None:
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, now: float | None = None) -> bool:
        """Record a request if under limit; return True if allowed, False otherwise."""
        if limit <= 0:
            return True
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(ts)
            return True

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets (useful in tests)."""
        with self._lock:
            self._hits.clear()


upload_rate_limiter = SlidingWindowRateLimiter(window_seconds=3600)
question_rate_limiter = SlidingWindowRateLimiter(window_seconds=3600)


def check_rate_limit(limiter: SlidingWindowRateLimiter, request: Request, limit: int) -> None:
    """Raise HTTP 429 if the caller IP exceeds the configured hourly limit."""
    client_ip = get_client_ip(request)
    if not limiter.allow(client_ip, limit):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again later.",
        )
