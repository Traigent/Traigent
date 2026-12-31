"""The local run index: from a run ID and your store to that run's snapshots.

When a run publishes a snapshot it writes one small record per phase to the same
store, at ``runs/<sha256 of the run ID>/<phase>.json``, holding only the format,
the phase, the snapshot ID, the status, the reason codes and, for a connected
run, the ID the server knows the run by (``None`` otherwise) with whether that ID
is the one the record is under. Stores never
overwrite, so the first record of a phase stays. :func:`lookup_run` needs no
network beyond the store. It reads the records and the manifests they name, not
the parts: it reports what was recorded, and a restore or
:func:`~traigent.snapshot.verify_snapshot` checks integrity.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from traigent.snapshot.completeness import (
    REASON_CODES,
    snapshot_reasons,
    status_of,
)
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.manifest import (
    MAX_MANIFEST_BYTES,
    digest_of,
    is_valid_digest,
    parse_manifest,
)
from traigent.snapshot.store import (
    Reader,
    SnapshotStore,
    default_deadline,
    manifest_key,
    resolve_store,
    store_create,
    store_read,
)
from traigent.utils.bounded_read import loads_json_depth_safe

__all__ = [
    "RUN_ID_RE",
    "SERVER_RUN_RE",
    "RunEntries",
    "RunEntry",
    "lookup_run",
    "record_run_snapshot",
]

#: The run IDs Traigent can be asked about.
SERVER_RUN_RE = re.compile(
    r"experiment_run_[0-9a-f]{32}"
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)

#: A run ID as a user may give it; only hashed for the index, never printed.
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}")

_FORMAT = "tri1"
_PHASES = ("start", "end")
_FIELDS = {
    "format",
    "phase",
    "snapshot_id",
    "status",
    "reasons",
    "server_run_id",
    "under_server_id",
}
_MAX_RECORD_BYTES = 4096
_TRIALS = "trials/trials.jsonl"


@dataclass(frozen=True)
class RunEntry:
    """What is recorded for one phase of a run. Integrity is not checked.

    ``status``/``reasons`` are those of the record, plus what the snapshot's
    manifest itself lists as missing.
    """

    snapshot_id: str
    status: str
    reasons: tuple[str, ...]
    #: What the server knows the run by; ``None`` for a run that was not connected.
    server_run_id: str | None = None
    #: The record was written under the server ID. A ``run_id`` alone does not say:
    #: ``result.optimization_id`` can have the same form.
    under_server_id: bool = False


@dataclass(frozen=True)
class RunEntries:
    """``None`` for a phase the store holds no record of."""

    start: RunEntry | None
    end: RunEntry | None


def _key(run_id: str, phase: str) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    return f"runs/{run_folder(run_id)}/{phase}.json"


def _encode(record: Mapping[str, object]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def record_run_snapshot(
    store: SnapshotStore,
    run_id: str,
    phase: str,
    *,
    snapshot_id: str,
    status: str,
    reasons: tuple[str, ...],
    server_run_id: str | None = None,
    deadline: float,
) -> None:
    """Write the index record of one published snapshot."""
    if phase not in _PHASES:
        raise ValueError("phase must be 'start' or 'end'")
    if server_run_id is not None and not SERVER_RUN_RE.fullmatch(server_run_id):
        raise ValueError("server_run_id is not a server run ID")
    record = {
        "format": _FORMAT,
        "phase": phase,
        "snapshot_id": snapshot_id,
        "status": status,
        "reasons": list(reasons),
        "server_run_id": server_run_id,
        "under_server_id": server_run_id == run_id,
    }
    store_create(store, _key(run_id, phase), _encode(record), deadline=deadline)


def _parse(data: bytes, phase: str) -> tuple[str, tuple[str, ...], str | None, bool]:
    """``(snapshot_id, reasons, server_run_id, under_server_id)`` of a record that is exactly as written."""
    try:
        record = loads_json_depth_safe(data.decode("utf-8"))
        # Canonical bytes only: a duplicated or reordered member cannot pass.
        if set(record) != _FIELDS or _encode(record) != data:
            raise ValueError("shape")
        reasons = record["reasons"]
        server = record["server_run_id"]
        under = record["under_server_id"]
        if (
            record["format"] != _FORMAT
            or record["phase"] != phase
            or not is_valid_digest(record["snapshot_id"])
            or not REASON_CODES.issuperset(reasons)
            or reasons != sorted(set(reasons))
            or record["status"] != status_of(tuple(reasons))
            or (server is not None and not SERVER_RUN_RE.fullmatch(server))
            or type(under) is not bool
        ):
            raise ValueError("value")
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise SnapshotStoreError(  # no-echo-ok: closed code and fixed part name
            SnapshotErrorCode.CORRUPT, part="run_record"
        ) from None
    return record["snapshot_id"], tuple(reasons), server, under


def manifest_phase(manifest: Mapping[str, Any]) -> str:
    """The phase a snapshot was taken in: before the trials, or after them."""
    trials = manifest["parts"].get(_TRIALS, {})
    return "start" if trials.get("reason") == "NOT_REQUESTED" else "end"


def run_folder(run_id: str) -> str:
    """The folder of the records of ``run_id``, below ``runs/``."""
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()


def record_belongs(folder: str, server_run_id: str | None, under: bool) -> bool:
    """Whether a record says truly whether it is stored under its server run ID."""
    held = server_run_id is not None and run_folder(server_run_id) == folder
    return under == held


def _damaged(code: SnapshotErrorCode, part: str) -> SnapshotStoreError:
    return SnapshotStoreError(code, part=part)


def _bounded(read: Reader, key: str, most: int, part: str) -> tuple[bytes | None, bool]:
    """``(bytes, over)``: an object larger than ``most`` is damaged, not an outage."""
    try:
        return read(key, most), False
    except SnapshotStoreError as error:
        if error.code is not SnapshotErrorCode.TOO_LARGE:
            raise
        return None, True


def _phase(
    read: Reader, run_id: str, phase: str
) -> tuple[RunEntry | None, SnapshotStoreError | None]:
    """``(entry, damage)`` of one phase. A failing store raises."""
    record = _damaged(SnapshotErrorCode.CORRUPT, "run_record")
    data, over = _bounded(read, _key(run_id, phase), _MAX_RECORD_BYTES, "run_record")
    if over:
        return None, record
    if data is None:
        return None, None
    try:
        snapshot_id, recorded, server, under = _parse(data, phase)
    except SnapshotStoreError as error:
        return None, error
    corrupt = _damaged(SnapshotErrorCode.CORRUPT, "manifest")
    data, over = _bounded(
        read, manifest_key(snapshot_id), MAX_MANIFEST_BYTES, "manifest"
    )
    if over:
        return None, corrupt
    if data is None:
        return None, _damaged(SnapshotErrorCode.NOT_FOUND, "manifest")
    if digest_of(data) != snapshot_id:
        return None, corrupt
    try:
        manifest = parse_manifest(data)
    except SnapshotStoreError as error:
        return None, error
    if manifest_phase(manifest) != phase:
        return None, record
    # The union: a record can never hide what the manifest lists as missing.
    reasons = tuple(sorted({*recorded, *snapshot_reasons(manifest, {})}))
    return RunEntry(snapshot_id, status_of(reasons), reasons, server, under), None


def read_phases(
    read: Reader, run_id: str
) -> tuple[RunEntries, dict[str, SnapshotStoreError]]:
    """Like :func:`lookup_run`, but a damaged phase does not hide the other.

    A phase whose record or manifest is damaged or missing is ``None`` here,
    with its error under its name.
    """
    found: dict[str, RunEntry | None] = {}
    damaged: dict[str, SnapshotStoreError] = {}
    for phase in _PHASES:
        found[phase], error = _phase(read, run_id, phase)
        if error is not None:
            damaged[phase] = error
    return RunEntries(found["start"], found["end"]), damaged


def lookup_run(
    store: SnapshotStore | str | None,
    run_id: str,
    *,
    deadline: float | None = None,
) -> RunEntries:
    """The entries ``store`` records for ``run_id``. Integrity is not checked.

    ``store`` is a store object, a built-in address or ``None`` for the default
    folder. ``run_id`` is ``result.optimization_id`` (or, for a connected run,
    ``result.experiment_run_id``). A malformed record raises ``CORRUPT`` and a
    record naming a snapshot the store does not hold raises ``NOT_FOUND``.

    The index is only as trustworthy as whoever can write to the store: records
    are unsigned and a snapshot does not name its run. If you need more, keep
    the snapshot ID (``result.snapshot_ref``) yourself.
    """
    opened, until = resolve_store(store), default_deadline(deadline)

    def read(key: str, max_bytes: int) -> bytes | None:
        return store_read(opened, key, max_bytes=max_bytes, deadline=until)

    found, damaged = read_phases(read, run_id)
    for error in damaged.values():
        raise error
    return found
