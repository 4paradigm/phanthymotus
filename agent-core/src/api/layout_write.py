"""Serialize canvas commits with editor changes and project startup."""
import asyncio
from collections.abc import Callable, Coroutine

_pending: tuple[str, asyncio.Task] | None = None


def writer() -> str | None:
    pending = _pending
    return pending[0] if pending else None


async def wait() -> None:
    while _pending:
        await asyncio.wait((_pending[1],))


def start(session: str, commit: Callable[[], Coroutine]) -> asyncio.Task:
    """Reserve the writer synchronously, before the commit can yield."""
    global _pending
    if _pending:
        raise RuntimeError('Canvas write already in progress')

    async def run():
        global _pending
        try:
            return await commit()
        finally:
            _pending = None

    task = asyncio.create_task(run())
    _pending = session, task
    return task
