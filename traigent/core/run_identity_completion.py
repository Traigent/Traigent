"""Ask the backend to complete a finished run's identity record.

Sent once, after the session finalize was acknowledged, for a run that declared
content identity at session create. The request has no body: the server
evaluates its own records, and repeating it returns the stored result. Nothing
here fails or changes a run, and no server text or id is logged.

Each request runs on its own thread; the whole sequence, waits included, ends
within ``IDENTITY_COMPLETION_TOTAL_SECONDS``. A request that has not answered in
its time may still be running, so it ends the sequence: two requests never
overlap. Cancelling the waiting task stops the wait at once.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from traigent.core.detached_call import start_detached

logger = logging.getLogger(__name__)

__all__ = ["complete_identity_record"]

IDENTITY_COMPLETION_REQUEST_SECONDS = 10.0
IDENTITY_COMPLETION_TOTAL_SECONDS = 45.0
#: Waits between attempts; a 409 (not finalized, scoring in progress) may use all.
_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0, 12.0)
_TRANSIENT_STATUSES = frozenset({500, 502, 503, 504})
_TRANSIENT_RETRIES = 2

#: Run stop reasons after which the record is asked for (``None``: ran out).
COMPLETION_STOP_REASONS: frozenset[str | None] = frozenset(
    {
        None,
        "max_trials_reached",
        "max_samples_reached",
        "cost_limit",
        "execution_budget",
        "metric_limit",
        "optimizer",
        "plateau",
        "convergence",
        "semantic_saturation",
        "condition",
    }
)

#: (a request left, HTTP status or ``None`` on a transport error, record state)
_Answer = tuple[bool, int | None, str | None]

_now = time.monotonic
_sleep = asyncio.sleep


async def _attempt(manager: Any, session_id: str, seconds: float) -> _Answer | None:
    """One request; ``None`` when this run has nothing to send."""
    future = start_detached(
        lambda: manager.send_identity_completion(session_id, seconds),
        name="traigent-identity-completion",
        on_error=lambda: (False, None, None),
    )
    done, _ = await asyncio.wait({asyncio.wrap_future(future)}, timeout=seconds)
    # No answer in time: the thread may still send, so this is never retried.
    return done.pop().result() if done else (True, 0, None)


async def complete_identity_record(
    manager: Any, session_id: str, note: Callable[[str | None], None]
) -> None:
    """Run the completion sequence, reporting the record state through ``note``.

    ``note`` is given ``"complete"``, ``"draft"`` or ``"unknown"``, and ``None``
    when it turns out nothing was sent.
    """
    deadline = _now() + IDENTITY_COMPLETION_TOTAL_SECONDS
    note("unknown")  # stays if the wait is cancelled
    sent = False
    status: int | None = None
    conflicts = transients = 0
    try:
        while (remaining := deadline - _now()) > 0:
            answer = await _attempt(
                manager, session_id, min(IDENTITY_COMPLETION_REQUEST_SECONDS, remaining)
            )
            if answer is None:
                if not sent:
                    note(None)
                    return
                break
            left, status, record_state = answer
            sent = sent or left
            if record_state is not None:
                note(record_state)
                if record_state == "draft":
                    logger.warning(
                        "Identity record: the server reports it is still a draft; "
                        "the run is unaffected."
                    )
                return
            if left and status == 409 and conflicts < len(_BACKOFF_SECONDS):
                delay = _BACKOFF_SECONDS[conflicts]
                conflicts += 1
            elif (
                left
                and (status is None or status in _TRANSIENT_STATUSES)
                and transients < _TRANSIENT_RETRIES
            ):
                delay = _BACKOFF_SECONDS[transients]
                transients += 1
            else:
                break
            if delay >= deadline - _now():
                break
            await _sleep(delay)
    except Exception:
        # Content-free on purpose: the record never fails a run.
        logger.debug("Requesting the identity record failed")
    if not sent:
        note(None)
    if status:
        logger.warning(  # no-echo-ok: the integer HTTP status only
            "Identity record not confirmed (HTTP %d); the run is unaffected.",
            int(status),
        )
    else:
        logger.warning(
            "Identity record not confirmed (request failed); the run is unaffected."
        )
