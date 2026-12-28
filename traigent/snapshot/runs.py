"""The local run index: from a run ID and your store to that run's snapshots.

When a run publishes a snapshot it writes one small record per phase to the same
store, at ``runs/<sha256 of the run ID>/<phase>.json``, holding only the format,
the phase, the snapshot ID, the status, the reason codes and, for a connected
run, the ID the server knows the run by (``None`` otherwise) with whether that ID
is the one the record is under. Stores never
overwrite, so the first record of a phase stays. :func:`lookup_run` needs no
network beyond the store and never trusts a record over the snapshot it names.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from traigent.snapshot.completeness import REASON_CODES, status_of
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.manifest import is_valid_digest
from traigent.snapshot.store import SnapshotStore, read_capped, verify_snapshot
from traigent.utils.bounded_read import loads_json_depth_safe

__all__ = [
    "SERVER_RUN_RE",
    "RunSnapshot",
    "RunSnapshots",
    "lookup_run",
    "record_run_snapshot",
]

#: The run IDs Traigent can be asked about.
SERVER_RUN_RE = re.compile(
    r"experiment_run_[0-9a-f]{32}"
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)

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
class RunSnapshot:
    """One phase of a run: ``status``/``reasons`` of its record and snapshot.

    ``integrity`` is the separate answer of ``verify_snapshot``.
    """

    snapshot_id: str
    status: str
    reasons: tuple[str, ...]
    integrity: str
    #: What the server knows the run by; ``None`` for a run that was not connected.
    server_run_id: str | None = None
    #: The record was written under the server ID. A ``run_id`` alone does not say:
    #: ``result.optimization_id`` can have the same form.
    under_server_id: bool = False


@dataclass(frozen=True)
class RunSnapshots:
    """``None`` for a phase the store holds no record of."""

    start: RunSnapshot | None
    end: RunSnapshot | None


def _key(run_id: str, phase: str) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    return f"runs/{hashlib.sha256(run_id.encode('utf-8')).hexdigest()}/{phase}.json"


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
    store.create_if_absent(_key(run_id, phase), _encode(record))


def _parse(data: bytes, phase: str) -> tuple[str, tuple[str, ...], str | None, bool]:
    """``(snapshot_id, reasons, server_run_id, under_server_id)`` of a record that is exactly as written."""
    try:
        if len(data) > _MAX_RECORD_BYTES:
            raise ValueError("too large")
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


def _phase(store: SnapshotStore, run_id: str, phase: str) -> RunSnapshot | None:
    try:
        data = read_capped(store, _key(run_id, phase), _MAX_RECORD_BYTES)
    except SnapshotStoreError as error:
        if error.code is SnapshotErrorCode.TOO_LARGE:
            raise SnapshotStoreError(  # no-echo-ok: closed code and fixed part name
                SnapshotErrorCode.CORRUPT, part="run_record"
            ) from None
        raise
    if data is None:
        return None
    snapshot_id, recorded, server, under = _parse(data, phase)
    checked = verify_snapshot(store, snapshot_id)
    before_run = (_TRIALS, "NOT_REQUESTED") in checked.unavailable
    if checked.integrity != "manifest_mismatch" and before_run != (phase == "start"):
        raise SnapshotStoreError(  # no-echo-ok: closed code and fixed part name
            SnapshotErrorCode.CORRUPT, part="run_record"
        )
    # The union: a record can never make a snapshot look more complete.
    reasons = tuple(sorted({*recorded, *checked.reasons}))
    status = "partial" if checked.completeness == "partial" else status_of(reasons)
    return RunSnapshot(snapshot_id, status, reasons, checked.integrity, server, under)


def read_phases(
    store: SnapshotStore, run_id: str
) -> tuple[RunSnapshots, dict[str, SnapshotStoreError]]:
    """Like :func:`lookup_run`, but a damaged phase does not hide the other.

    A phase whose record or snapshot is damaged or missing is ``None`` here,
    with its error under its name.
    """
    found: dict[str, RunSnapshot | None] = {}
    damaged: dict[str, SnapshotStoreError] = {}
    for phase in _PHASES:
        try:
            found[phase] = _phase(store, run_id, phase)
        except SnapshotStoreError as exc:
            if exc.code not in (SnapshotErrorCode.CORRUPT, SnapshotErrorCode.NOT_FOUND):
                raise
            found[phase] = None
            damaged[phase] = exc
    return RunSnapshots(found["start"], found["end"]), damaged


def lookup_run(store: SnapshotStore, run_id: str) -> RunSnapshots:
    """The snapshots ``store`` indexes for ``run_id``.

    ``run_id`` is ``result.optimization_id`` (or, for a connected run,
    ``result.experiment_run_id``). A malformed record raises ``CORRUPT`` and a
    record naming a snapshot the store does not hold raises ``NOT_FOUND``.

    The index is only as trustworthy as whoever can write to the store: records
    are unsigned and a snapshot does not name its run. If you need more, keep
    the snapshot ID (``result.snapshot_ref``) yourself.
    """
    found, damaged = read_phases(store, run_id)
    for error in damaged.values():
        raise error
    return found
