"""Tell Traigent which snapshot IDs belong to a connected run.

The snapshots stay in the user's own storage. A link holds the phase, the
snapshot ID, a completeness status with closed reason codes and, on the start of
a run restored from another one, that run's reference. Both links are sent
before the session is finalized. Nothing here fails or changes a run.

Each request runs on its own thread and is waited for at most
``SNAPSHOT_LINK_TOTAL_SECONDS``, so the event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
import stat
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from traigent.utils.snapshot_link_limits import SNAPSHOT_LINK_TOTAL_SECONDS

logger = logging.getLogger(__name__)

__all__ = ["CHECKOUT_FILE", "link_run_end", "link_run_start", "read_parent_run_ref"]

#: Written into a restored working directory; names the run it came from.
CHECKOUT_FILE = "traigent-checkout.json"
_CHECKOUT_MAX_BYTES = 1024
_RUN_REF = re.compile(r"experiment_run_[0-9a-f]{32}")
_SNAPSHOT_ID = re.compile(r"sha256:[0-9a-f]{64}")

RECORDED = "recorded"
CONFLICT = "conflict"
UNKNOWN = "unknown"
NOT_RECORDED = "not_recorded"

#: What became of a link: the outcome and the HTTP status of the last answer.
_Settled = tuple[str | None, int | None]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate member")
    return dict(pairs)


def read_parent_run_ref(directory: Path | None = None) -> str | None:
    """``parent_run_ref`` of the checkout file in ``directory`` only, else ``None``.

    Only a small regular file (never a symlink) of exactly the expected shape is
    used. Anything else is ignored and its content is never reported.
    """
    try:
        path = (directory or Path.cwd()) / CHECKOUT_FILE
        if path.is_symlink():
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            data = handle.read(_CHECKOUT_MAX_BYTES + 1)
        if len(data) > _CHECKOUT_MAX_BYTES:
            return None
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
    except (OSError, ValueError, RecursionError):
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"format", "snapshot_id", "parent_run_ref"}
        or value["format"] != "tco1"
        or not isinstance(value["snapshot_id"], str)
        or not _SNAPSHOT_ID.fullmatch(value["snapshot_id"])
    ):
        return None
    parent = value["parent_run_ref"]
    if not isinstance(parent, str) or not _RUN_REF.fullmatch(parent):
        return None
    return parent


def _body(phase: str, link: tuple[str, str, tuple[str, ...]]) -> dict[str, Any]:
    snapshot_id, status, reasons = link
    body: dict[str, Any] = {
        "phase": phase,
        "snapshot_id": snapshot_id,
        "status": status,
        "reasons": list(reasons),
    }
    if phase == "start":
        parent = read_parent_run_ref()
        if parent is not None:
            body["parent_run_ref"] = parent
            logger.info(
                "Parent run reference attached from traigent-checkout.json; "
                "delete the file to stop this."
            )
    return body


def _deliver(
    manager: Any, session_id: str | None, body: dict[str, Any]
) -> tuple[Future[_Settled], float]:
    """Start one delivery off the event loop; returns it with its deadline.

    A dedicated daemon thread, not the loop's executor: the executor is joined
    when the loop closes, which would undo the limit.
    """
    future: Future[_Settled] = Future()
    future.set_running_or_notify_cancel()  # the waiting side cannot cancel it
    context = contextvars.copy_context()

    def _run() -> None:
        answers: list[int] = []
        outcome: str | None
        try:
            outcome = context.run(
                manager.send_snapshot_link, session_id, body, answers.append
            )
        except BaseException:  # the waiting side reports it
            outcome = UNKNOWN
        future.set_result((outcome, answers[-1] if answers else None))

    deadline = time.monotonic() + SNAPSHOT_LINK_TOTAL_SECONDS
    threading.Thread(target=_run, name="traigent-snapshot-link", daemon=True).start()
    return future, deadline


async def _outcome(delivery: tuple[Future[_Settled], float]) -> _Settled:
    """The delivery's outcome, or ``"unknown"`` once its limit has passed.

    Cancelling the waiting task raises here at once; the request is left alone.
    """
    future, deadline = delivery
    done, _ = await asyncio.wait(
        {asyncio.wrap_future(future)},
        timeout=max(0.0, deadline - time.monotonic()),
    )
    return done.pop().result() if done else (UNKNOWN, None)


def _warn(settled: _Settled, already: _Settled | None = None) -> None:
    """One content-free warning for a link that is not known to be recorded.

    ``already`` is how the run's other link ended: the same failure is said once
    per run, another one (also with the same text) is said again.
    """
    outcome = settled[0]
    if settled == already:
        return
    if outcome == CONFLICT:
        logger.warning(
            "Snapshot link conflict: a different link is already recorded or the "
            "run is closed; the run continues."
        )
    elif outcome == UNKNOWN:
        logger.warning("Snapshot link outcome unknown; the run continues.")
    elif outcome == NOT_RECORDED:
        logger.warning("Snapshot link not recorded; the run continues.")


async def link_run_start(
    snapshot_run: Any, manager: Any, session_id: str | None
) -> None:
    """Send the start link; the outcome is kept on ``snapshot_run``."""
    answer: int | None = None
    snapshot_run.start_link_settled = None
    try:
        snapshot_run.start_link_status = None
        snapshot_run.reset_end()
        if not manager.snapshot_links_apply(session_id):
            return
        snapshot_run.start_link_status = NOT_RECORDED  # nothing sent yet
        link = snapshot_run.start_link()
        if link is not None:
            delivery = _deliver(manager, session_id, _body("start", link))
            snapshot_run.start_link_status = UNKNOWN  # may be on its way
            snapshot_run.start_link_status, answer = await _outcome(delivery)
    except Exception:
        # Content-free on purpose: a link never fails a run.
        logger.debug("Preparing the start snapshot link failed")
    snapshot_run.start_link_settled = (snapshot_run.start_link_status, answer)
    _warn(snapshot_run.start_link_settled)


async def link_run_end(
    snapshot_run: Any, manager: Any, session_id: str | None, result: Any
) -> None:
    """Capture the end snapshot, send its link and record both outcomes on ``result``."""
    answer: int | None = None
    try:
        result.snapshot_start_link_status = snapshot_run.start_link_status
        applies = snapshot_run.sends_end_link and manager.snapshot_links_apply(
            session_id
        )
        if applies:
            result.snapshot_end_link_status = NOT_RECORDED  # nothing sent yet
        link = snapshot_run.end_link(result)
        if applies and link is not None:
            body = _body("end", link)
            # A run cancelled while waiting finalizes again: wait for the same
            # request (within its own limit) instead of sending a second one.
            pending = snapshot_run.end_delivery
            if pending is None or pending[0] != body:
                pending = (body, _deliver(manager, session_id, body))
                snapshot_run.end_delivery = pending
            result.snapshot_end_link_status = UNKNOWN  # may be on its way
            result.snapshot_end_link_status, answer = await _outcome(pending[1])
    except Exception:
        logger.debug("Preparing the end snapshot link failed")
    _warn((result.snapshot_end_link_status, answer), snapshot_run.start_link_settled)
