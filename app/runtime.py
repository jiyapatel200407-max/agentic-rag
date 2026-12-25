"""Run async code from sync code (CLI, Streamlit, evals) on ONE long-lived event loop.

Why: asyncio.run() closes its loop after every call. HTTP clients (e.g. the Gemini client)
get cleaned up later and then try to use the closed loop, which on Windows prints noisy
"Event loop is closed" tracebacks. A single background loop avoids that and is also
faster (connections are reused between questions).
"""
from __future__ import annotations

import asyncio
import threading

_loop: asyncio.AbstractEventLoop | None = None
_lock = threading.Lock()


def _get_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()  # Proactor on Windows: supports subprocesses (MCP stdio)
            threading.Thread(target=_loop.run_forever, daemon=True, name="agent-loop").start()
        return _loop


def run_sync(coro):
    """Run a coroutine on the shared loop and return its result (re-raising errors)."""
    return asyncio.run_coroutine_threadsafe(coro, _get_loop()).result()


def root_cause(exc: BaseException) -> BaseException:
    """Unwrap ExceptionGroups (raised by the MCP client's task groups) to the real error."""
    while hasattr(exc, "exceptions") and getattr(exc, "exceptions"):
        exc = exc.exceptions[0]
    return exc
