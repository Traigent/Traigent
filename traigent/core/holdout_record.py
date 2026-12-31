"""The local record of which holdouts were opened (scored), and how often.

One JSON file per holdout content digest under
``<TRAIGENT_RESULTS_FOLDER or ~/.traigent>/holdout_openings/``. An opening is
claimed under an exclusive inter-process lock and written atomically before the
first agent call, so of two concurrent first openings exactly one wins. The file
holds the digest, and per opening a number, time, row count, configuration
fingerprint and the (length-limited) reason: no row content.

Anything that prevents reading or writing the record refuses the opening.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from traigent.storage.local_storage import resolve_local_storage_path
from traigent.utils.exceptions import HoldoutAlreadyOpenedError, HoldoutRecordError
from traigent.utils.file_lock import FileLockUnsupportedError, exclusive_lock
from traigent.utils.private_files import mkdir_private, open_private

RECORD_DIRECTORY = "holdout_openings"
MAX_REASON_LENGTH = 200
_DIGEST = re.compile(r"holdout-v1:([0-9a-f]{64})")


def record_path(digest: str) -> Path:
    """Where the openings of the holdout with ``digest`` are recorded."""
    match = _DIGEST.fullmatch(digest)
    if match is None:
        raise HoldoutRecordError("Not a holdout content digest.")
    return resolve_local_storage_path() / RECORD_DIRECTORY / f"{match[1]}.json"


def _read_openings(path: Path, digest: str) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    record = json.loads(text)
    openings = record.get("openings") if isinstance(record, dict) else None
    if (
        not isinstance(openings, list)
        or not openings
        or record.get("digest") != digest
        or not all(isinstance(entry, dict) for entry in openings)
    ):
        raise ValueError("unrecognized holdout record")
    return openings


def _write_openings(path: Path, digest: str, openings: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with open_private(temporary, "w", encoding="utf-8") as handle:
            json.dump({"digest": digest, "openings": openings}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    if os.name == "posix":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def claim_opening(
    digest: str, *, rows: int, config_fingerprint: str, reason: str | None
) -> int:
    """Record one more opening of ``digest`` and return its number (from 1).

    Raises:
        HoldoutAlreadyOpenedError: It was opened before and ``reason`` is None.
        HoldoutRecordError: The record could not be read or written.
    """
    path = record_path(digest)
    try:
        mkdir_private(path.parent)
        with exclusive_lock(path):
            openings = _read_openings(path, digest)
            if openings and reason is None:
                raise HoldoutAlreadyOpenedError(  # no-echo-ok: a count
                    f"This holdout was already scored {len(openings)} time(s). A "
                    "holdout scored again is no longer an unseen test. To reopen "
                    "it anyway, pass reopen_reason='why'."
                )
            number = len(openings) + 1
            openings.append(
                {
                    "number": number,
                    "opened_at": datetime.now(UTC).isoformat(),
                    "rows": rows,
                    "config_fingerprint": config_fingerprint,
                    "reason": None if reason is None else reason[:MAX_REASON_LENGTH],
                }
            )
            _write_openings(path, digest, openings)
    except (OSError, ValueError, FileLockUnsupportedError) as exc:
        raise HoldoutRecordError(  # no-echo-ok: local record path, exception type
            f"Cannot read or write the holdout record {path} "
            f"({type(exc).__name__}); refusing to score the holdout."
        ) from exc
    return number
