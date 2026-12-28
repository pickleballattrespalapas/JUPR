"""Share overlapping public result reads without retaining completed results.

Slow public statistics must not fill FastAPI's entire synchronous worker pool.
Only explicitly decorated, unauthenticated read endpoints use these budgets;
staff requests, score writes, and publication/alias middleware remain separate.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from functools import wraps
from inspect import signature
from typing import Any, Callable

import anyio
from fastapi import HTTPException


class PublicResultsReads:
    def __init__(
        self, *, max_active: int, max_waiters: int = 64,
        dedicated_workers: bool = False, queue_size: int = 0,
    ):
        self.max_active = max_active
        self.max_waiters = max_waiters
        self._queue_size = queue_size
        self._limiter = anyio.CapacityLimiter(max_active) if dedicated_workers or queue_size else None
        self._pending: dict[Any, asyncio.Task] = {}
        self._waiters = 0

    @staticmethod
    def _busy() -> HTTPException:
        return HTTPException(
            status_code=503,
            detail="Results are busy. Please try again in a few seconds.",
            headers={"Retry-After": "5", "Cache-Control": "no-store"},
        )

    def _finished(self, key: Any, task: asyncio.Task) -> None:
        if self._pending.get(key) is task:
            self._pending.pop(key, None)
        # A disconnected caller must not leave an unobserved exception behind.
        if not task.cancelled():
            task.exception()

    async def _load(self, loader: Callable[[], Any]) -> Any:
        if not self._queue_size:
            return await anyio.to_thread.run_sync(loader, limiter=self._limiter)
        # Absorb short bursts without starting unbounded work. Only time out
        # acquisition, never a calculation already running in a worker.
        with anyio.move_on_after(2):
            return await anyio.to_thread.run_sync(loader, limiter=self._limiter)
        raise self._busy()

    async def run(self, key: Any, loader: Callable[[], Any]) -> Any:
        task = self._pending.get(key)
        if task is not None and task.done():
            self._finished(key, task)
            task = None
        if self._waiters >= self.max_waiters:
            raise self._busy()
        if task is None:
            if len(self._pending) >= self.max_active + self._queue_size:
                raise self._busy()
            # Admission happens before entering the thread pool. Waiting
            # for the same read is asynchronous and consumes no worker thread.
            task = asyncio.create_task(self._load(loader))
            self._pending[key] = task
            task.add_done_callback(lambda finished: self._finished(key, finished))
        self._waiters += 1
        try:
            # Cancelling one HTTP request cannot cancel another visitor's read
            # or free a slot while its synchronous calculation still runs.
            result = await asyncio.shield(task)
            return deepcopy(result)
        finally:
            self._waiters -= 1


def coordinate_public_read(app, *, operation: str, lane: str = "statistics"):
    """Decorate a synchronous public GET, preserving FastAPI's typed signature."""
    if lane not in {"statistics", "tournaments", "profiles", "registration"}:
        raise ValueError("Unknown public results lane")
    if not hasattr(app.state, "public_results_reads"):
        app.state.public_results_reads = {
            "statistics": PublicResultsReads(max_active=4),
            "tournaments": PublicResultsReads(max_active=2),
            # A burst of distinct profiles used to occupy all 40 sync workers,
            # including the ones needed for health checks and registration.
            "profiles": PublicResultsReads(max_active=4, queue_size=12),
            "registration": PublicResultsReads(max_active=3, dedicated_workers=True),
        }
    reads = app.state.public_results_reads[lane]

    def decorate(loader):
        typed_signature = signature(loader, eval_str=True)

        @wraps(loader)
        async def coordinated(*args, **kwargs):
            bound = typed_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            key = (operation, tuple(bound.arguments.items()))
            return await reads.run(key, lambda: loader(*args, **kwargs))

        coordinated.__signature__ = typed_signature
        return coordinated

    return decorate
