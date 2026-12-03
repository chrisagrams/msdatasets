"""Run the async API from the sync wrappers."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def run_sync(coro: Coroutine[Any, Any, T], async_name: str) -> T:
    """Run *coro* to completion with `asyncio.run`.

    `asyncio.run` can't start inside a running event loop (a Jupyter
    notebook always has one), so in that case *coro* is closed unrun and
    the error names *async_name*, the coroutine function to await instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        "An event loop is already running (as in a Jupyter notebook), so "
        f"this function can't start one: use `await {async_name}(...)` instead."
    )
