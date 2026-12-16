"""Production decorators with full ParamSpec and TypeVar typing."""

import asyncio
import functools
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar

import httpx

from orderpulse.core.logging import get_logger

P = ParamSpec("P")
R = TypeVar("R")

logger = get_logger("orderpulse.decorators")


def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] = (httpx.HTTPError, asyncio.TimeoutError),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on:
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    await asyncio.sleep(delay + (random.random() * delay if jitter else 0.0))
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def log_execution_latency(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return await fn(*args, **kwargs)
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.info(
                f"{fn.__qualname__} completed",
                extra={"extra_fields": {"latency_ms": elapsed_ms}},
            )

    return wrapper


def ttl_cache(ttl_seconds: int = 300) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        cache: dict[tuple[Any, ...], tuple[float, R]] = {}

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()
            if key in cache and now < cache[key][0]:
                return cache[key][1]
            result = fn(*args, **kwargs)
            cache[key] = (now + ttl_seconds, result)
            return result

        return wrapper

    return decorator
