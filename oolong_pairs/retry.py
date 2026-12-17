"""Retry with exponential backoff for TRANSIENT API errors only.

Transient: rate limits, timeouts, connection errors, HTTP 408/409/429/5xx.
Everything else (bad key, unknown model, invalid request) is raised immediately.
A schema-invalid model reply is not an API error and is handled by the caller.
"""
from __future__ import annotations
import random
import time

_TRANSIENT_STATUS = {408, 409, 429}
_TRANSIENT_NAMES = ("ratelimit", "timeout", "connection", "internalserver", "overloaded", "serviceunavailable")


class TransientRetriesExhausted(RuntimeError):
    pass


def is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in _TRANSIENT_STATUS or status >= 500
    name = type(exc).__name__.lower()
    return any(k in name for k in _TRANSIENT_NAMES)


def with_retry(fn, max_retries: int = 6, base_delay: float = 2.0, max_delay: float = 60.0,
               sleep=time.sleep, rng=random.random, log=print):
    """Call fn(); on a transient error wait base*2^k (capped, with jitter) and try again.
    Returns (result, number_of_transient_retries)."""
    for k in range(max_retries + 1):
        try:
            return fn(), k
        except Exception as e:
            if not is_transient(e):
                raise
            if k == max_retries:
                raise TransientRetriesExhausted(f"{max_retries} retries exhausted; last error: {e!r}") from e
            delay = min(max_delay, base_delay * 2 ** k) * (0.5 + rng())
            log(f"  transient API error ({type(e).__name__}); retry {k + 1}/{max_retries} in {delay:.1f}s")
            sleep(delay)
