"""One inference at a time; task changes invalidate tokens, not running threads."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock, Thread


class SingleFlight:
    """A slot stays occupied until its thread exits and poll takes its result."""

    def __init__(self):
        self._lock = Lock()
        self._thread: Thread | None = None
        self._result: tuple[object, object, Exception | None] | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._thread is not None

    def submit(self, token, func: Callable[[], object]) -> bool:
        with self._lock:
            if self._thread is not None:
                return False
            thread = Thread(target=self._run, args=(token, func),
                            name="vla-inference", daemon=True)
            try:
                thread.start()
            except RuntimeError:  # the OS could not start this thread; no slot was taken
                return False
            self._thread = thread
            return True

    def _run(self, token, func):
        try:
            result = (token, func(), None)
        except BaseException as exc:
            # Even a provider exiting its daemon must leave a consumable failure.
            error = exc if isinstance(exc, Exception) else RuntimeError(type(exc).__name__)
            result = (token, None, error)
        with self._lock:
            self._result = result

    def poll(self) -> tuple[object, object, Exception | None] | None:
        with self._lock:
            if self._thread is None or self._thread.is_alive():
                return None
            result, self._result = self._result, None
            self._thread = None
            return result
