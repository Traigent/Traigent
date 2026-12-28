"""Run one blocking call on its own daemon thread.

A dedicated thread, not the loop's executor: the executor is joined when the
loop closes, which would undo the caller's time limit.
"""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable
from concurrent.futures import Future


def start_detached[T](
    call: Callable[[], T], *, name: str, on_error: Callable[[], T]
) -> Future[T]:
    """Start ``call`` in the caller's context; ``on_error`` answers if it raises."""
    future: Future[T] = Future()
    future.set_running_or_notify_cancel()  # the waiting side cannot cancel it
    context = contextvars.copy_context()

    def _run() -> None:
        try:
            value = context.run(call)
        except BaseException:  # the waiting side reports it
            value = on_error()
        future.set_result(value)

    threading.Thread(target=_run, name=name, daemon=True).start()
    return future
