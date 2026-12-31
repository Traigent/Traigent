"""Find stored snapshots again: the history of one, and the runs of a folder.

:func:`snapshot_history` follows the parents a snapshot records and reads any
store by key only. :func:`list_runs` needs a local folder, since a store cannot
be asked what it holds. Both only read, and create nothing. Neither checks that
the stored content is intact: ``traigent checkout`` and
:func:`~traigent.snapshot.verify_snapshot` do.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from traigent.snapshot.backends.local import open_object, resolve_object
from traigent.snapshot.completeness import REASON_PARTS, snapshot_reasons, status_of
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.locator import local_store_path
from traigent.snapshot.manifest import (
    MAX_MANIFEST_BYTES,
    digest_of,
    is_valid_digest,
    parse_manifest,
)
from traigent.snapshot.runs import (
    RUN_ID_RE,
    _parse,
    manifest_phase,
    read_phases,
    record_belongs,
)
from traigent.snapshot.store import (
    Reader,
    SnapshotStore,
    _check_total_size,
    default_deadline,
    manifest_key,
    read_part,
    resolve_store,
    store_read,
)
from traigent.utils.snapshot_default import default_snapshot_folder

__all__ = [
    "RunListing",
    "RunSummary",
    "SnapshotHistory",
    "SnapshotInfo",
    "list_runs",
    "snapshot_history",
]

_PHASES = ("start", "end")
_HEX_RE = re.compile(r"[0-9a-f]{64}")
_MAX_RECORD_BYTES = 4096
_STRAY = "entry that is not a folder of an ID"
#: Listed as damage, but it cannot be a run record: no copy depends on it.
STRAY_RUN_ENTRY = f"runs/{_STRAY}"
COMPLETE, PARTIAL, UNKNOWN = "complete", "partial", "unknown"


@dataclass(frozen=True)
class SnapshotInfo:
    """One snapshot of a history. ``completeness`` may be ``"unknown"``."""

    snapshot_id: str
    created_at: str
    phase: str
    completeness: str
    server_run_id: str | None = None


@dataclass(frozen=True)
class SnapshotHistory:
    """A snapshot and its parents, newest first, and why the list ends.

    ``ending``: ``no_parent`` (started without one), ``not_recorded``,
    ``missing`` or ``unreadable`` (``parent_id`` could not be had), ``loop`` or
    ``limit``. ``unread`` names what could not be read, and ``notes`` says why
    a completeness is not what the snapshot alone would give.
    """

    entries: tuple[SnapshotInfo, ...]
    ending: str
    parent_id: str | None = None
    unread: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunSummary:
    """One run of a local folder, or one snapshot no run record names.

    ``indexed`` is false for the latter. ``size`` is the manifests and distinct
    parts of its snapshots, as declared.
    """

    created_at: str
    status: str
    start_id: str | None
    end_id: str | None
    server_run_id: str | None
    indexed: bool
    size: int

    @property
    def snapshot_id(self) -> str:
        """The end snapshot, or the start one when there is no end."""
        return cast(str, self.end_id or self.start_id)

    @property
    def phase(self) -> str:
        if self.start_id and self.end_id:
            return "start and end"
        return "start only" if self.start_id else "end only"


@dataclass(frozen=True)
class RunListing:
    """The runs of a local folder, newest first.

    ``damaged`` names the entries that could not be used, ``conflicting`` counts
    the entries whose records disagree, ``disk_bytes`` is what the folder holds and ``shared_bytes`` what storing equal content once saves.
    """

    runs: tuple[RunSummary, ...]
    total: int
    damaged: tuple[str, ...]
    disk_bytes: int
    shared_bytes: int
    conflicting: int = 0


@dataclass(frozen=True)
class _Manifest:
    created_at: str
    phase: str
    #: What the manifest alone shows is missing.
    reasons: tuple[str, ...]
    size: int
    blobs: Mapping[str, int]


@dataclass(frozen=True)
class _Record:
    folder: str
    phase: str
    snapshot_id: str
    reasons: tuple[str, ...]
    server_run_id: str | None
    #: Stored under the server run ID.
    under_server_id: bool
    #: The bytes that were checked; a copy writes exactly these.
    data: bytes


@dataclass
class _Run:
    """The records and snapshots that belong to one run."""

    records: list[_Record] = field(default_factory=list)
    folders: set[str] = field(default_factory=set)
    #: One of its records is damaged.
    damaged: bool = False
    #: Its records disagree with each other or with another run's.
    conflicting: bool = False

    def snapshots(self) -> list[str]:
        """Distinct snapshot IDs, start ones first."""
        ordered = sorted(self.records, key=lambda r: _PHASES.index(r.phase))
        return list(dict.fromkeys(r.snapshot_id for r in ordered))


@dataclass
class _Folder:
    """What a local snapshot folder holds, from its manifests and run records."""

    manifests: dict[str, _Manifest]
    runs: list[_Run]
    damaged: list[str]
    #: The record folders (hashed run IDs) with a damaged record.
    damaged_folders: set[str]
    #: Snapshots whose manifest cannot be read, so their phase is not known, and
    #: those of them with no manifest at all. No record that parses names them.
    unknown: frozenset[str] = frozenset()
    empty: frozenset[str] = frozenset()

    def run_of(self, snapshot_id: str) -> _Run | None:
        for run in self.runs:
            if any(r.snapshot_id == snapshot_id for r in run.records):
                return run
        return None

    def unindexed(self) -> list[str]:
        named = {r.snapshot_id for run in self.runs for r in run.records}
        return sorted(set(self.manifests) - named)


def _read_file(root: Path, key: str, most: int) -> bytes | None:
    """A small object, opened as the local store does; ``None`` when there is none.

    Raises ``OSError``, ``ValueError`` or ``SnapshotStoreError`` for anything else.
    """
    try:
        with open_object(resolve_object(root, key)) as handle:
            data = handle.read(most + 1)
    except FileNotFoundError:
        if (root / key).is_symlink():  # a link to nothing is not an absent object
            raise ValueError("link") from None
        return None
    if len(data) > most:
        raise ValueError("too large")
    return data


def _entries(folder: Path, damaged: list[str]) -> list[str]:
    """The hex-named folders in ``folder``; anything else there is damaged."""
    try:
        if folder.is_symlink():
            damaged.append(folder.name)
            return []
        with os.scandir(folder) as found:
            names = sorted(found, key=lambda entry: entry.name)
    except FileNotFoundError:
        return []
    except OSError:
        damaged.append(folder.name)
        return []
    good = []
    for entry in names:
        if _HEX_RE.fullmatch(entry.name):
            if entry.is_dir(follow_symlinks=False):
                good.append(entry.name)
            else:
                damaged.append(f"{folder.name}/{entry.name}")
        elif not entry.name.startswith("."):
            damaged.append(f"{folder.name}/{_STRAY}")
    return good


def _scan_manifests(
    root: Path, damaged: list[str], empty: set[str]
) -> dict[str, _Manifest]:
    found = {}
    for name in _entries(root / "snapshots", damaged):
        snapshot_id = f"sha256:{name}"
        try:
            data = _read_file(
                root, f"snapshots/{name}/manifest.json", MAX_MANIFEST_BYTES
            )
            if data is None:  # a manifest is written last: nothing is stored yet
                empty.add(snapshot_id)
                continue
            if digest_of(data) != snapshot_id:
                raise ValueError("digest")
            manifest = parse_manifest(data)
        except (OSError, ValueError, SnapshotStoreError):
            damaged.append(f"snapshots/{name}")
            continue
        blobs = {
            entry["sha256"]: entry["size"]
            for entry in manifest["parts"].values()
            if entry.get("status") != "unavailable"
        }
        found[snapshot_id] = _Manifest(
            manifest["created_at"],
            manifest_phase(manifest),
            snapshot_reasons(manifest, {}),
            len(data),
            blobs,
        )
    return found


def _scan_records(
    root: Path,
    manifests: Mapping[str, _Manifest],
    damaged: list[str],
    named: set[str],
) -> tuple[list[_Record], set[str]]:
    records: list[_Record] = []
    bad: set[str] = set()
    for name in _entries(root / "runs", damaged):
        for phase in _PHASES:
            label = f"runs/{name}/{phase}.json"
            try:
                data = _read_file(root, label, _MAX_RECORD_BYTES)
                if data is None:
                    continue
                snapshot_id, reasons, server, under = _parse(data, phase)
                named.add(snapshot_id)
                manifest = manifests.get(snapshot_id)
                if manifest is None or manifest.phase != phase:
                    raise ValueError("snapshot")
                if not record_belongs(name, server, under):
                    raise ValueError("server ID")
            except (OSError, ValueError, SnapshotStoreError):
                damaged.append(label)
                bad.add(name)
                continue
            records.append(
                _Record(name, phase, snapshot_id, reasons, server, under, data)
            )
    return records, bad


def _disagree(records: list[_Record]) -> bool:
    """Two snapshots for one phase, two server IDs, or two runs claiming one."""
    phases = {(r.phase, r.snapshot_id) for r in records}
    servers = {r.server_run_id for r in records if r.server_run_id is not None}
    claimers = {
        r.folder
        for r in records
        if r.server_run_id is not None and not r.under_server_id
    }
    return (
        len(phases) > len({phase for phase, _ in phases})
        or len(servers) > 1
        or len(claimers) > 1
    )


def _split(run: _Run) -> list[_Run]:
    """A run whose records disagree, never merged: one entry for each version.

    Folders that name the same snapshots stay together.
    """
    folders: dict[str, list[_Record]] = {}
    for record in run.records:
        folders.setdefault(record.folder, []).append(record)
    parts: list[tuple[set[tuple[str, str]], _Run]] = []
    for folder, records in sorted(folders.items(), key=lambda i: (-len(i[1]), i[0])):
        named = {(r.phase, r.snapshot_id) for r in records}
        part = next((p for held, p in parts if named <= held), None)
        if part is None:
            part = _Run(conflicting=True)
            parts.append((named, part))
        part.records += records
        part.folders.add(folder)
    return [part for _, part in parts]


def _group(records: list[_Record], damaged_folders: set[str]) -> list[_Run]:
    """Records of one folder, one server run ID or one snapshot are one run."""
    owner: dict[tuple[str, str], _Run] = {}
    runs: list[_Run] = []
    for record in records:
        keys = [("folder", record.folder), ("snapshot", record.snapshot_id)]
        if record.server_run_id is not None:
            keys.append(("server", record.server_run_id))
        joined = list({id(owner[k]): owner[k] for k in keys if k in owner}.values())
        run = joined[0] if joined else _Run()
        if not joined:
            runs.append(run)
        for other in joined[1:]:
            run.records += other.records
            run.folders |= other.folders
            runs.remove(other)
            owner.update({k: run for k, v in owner.items() if v is other})
        run.records.append(record)
        run.folders.add(record.folder)
        owner.update(dict.fromkeys(keys, run))
    runs = [
        part
        for run in runs
        for part in (_split(run) if _disagree(run.records) else [run])
    ]
    for run in runs:
        run.damaged = bool(run.folders & damaged_folders)
    return runs


def scan_folder(root: Path) -> _Folder:
    """Read the manifests and run records below ``root``; no part is read."""
    root = root.resolve()
    damaged: list[str] = []
    empty: set[str] = set()
    named: set[str] = set()
    manifests = _scan_manifests(root, damaged, empty)
    records, bad = _scan_records(root, manifests, damaged, named)
    unreadable = {
        f"sha256:{label.removeprefix('snapshots/')}"
        for label in damaged
        if label.startswith("snapshots/")
        and _HEX_RE.fullmatch(label.removeprefix("snapshots/"))
    }
    return _Folder(
        manifests,
        _group(records, bad),
        damaged,
        bad,
        frozenset(unreadable | empty) - named,
        frozenset(empty - named),
    )


def local_folder(store: SnapshotStore | str | None) -> Path | None:
    """The folder of a local store; ``None`` for any other store.

    ``None`` as ``store`` is the default folder. Nothing is created.
    """
    from traigent.snapshot.backends import LocalDirStore

    if store is None:
        return default_snapshot_folder()
    if isinstance(store, str):
        folder = local_store_path(store)
    elif isinstance(store, LocalDirStore):
        folder = local_store_path(store.locator())
    else:
        return None
    return None if folder is None else Path(folder)


def _disk_bytes(root: Path) -> int:
    seen: dict[tuple[int, int], int] = {}
    for folder, _, names in os.walk(root):  # links are not followed
        for name in names:
            try:
                info = os.lstat(os.path.join(folder, name))
            except OSError:  # silent-ok: gone meanwhile; the total is a measure
                continue
            if stat.S_ISREG(info.st_mode):
                seen[(info.st_dev, info.st_ino)] = info.st_size
    return sum(seen.values())


def _summary(folder: _Folder, run: _Run) -> RunSummary:
    ids = run.snapshots()
    held = [folder.manifests[i] for i in ids]
    by_phase = {r.phase: r.snapshot_id for r in run.records}
    reasons = {reason for r in run.records for reason in r.reasons}
    reasons.update(reason for m in held for reason in m.reasons)
    status = status_of(tuple(sorted(reasons)))
    # What a run with no start, or a damaged record, lacked is not known.
    if run.damaged or run.conflicting or "start" not in by_phase:
        status = PARTIAL
    blobs = {d: s for m in held for d, s in m.blobs.items()}
    servers = sorted(r.server_run_id for r in run.records if r.server_run_id)
    return RunSummary(
        created_at=min(m.created_at for m in held),
        status=status,
        start_id=by_phase.get("start"),
        end_id=by_phase.get("end"),
        server_run_id=servers[0] if servers else None,
        indexed=True,
        size=sum(m.size for m in held) + sum(blobs.values()),
    )


def _unindexed(snapshot_id: str, manifest: _Manifest) -> RunSummary:
    is_start = manifest.phase == "start"
    return RunSummary(
        created_at=manifest.created_at,
        # Without its parts, only a gap the manifest shows can be told.
        status=PARTIAL if manifest.reasons else UNKNOWN,
        start_id=snapshot_id if is_start else None,
        end_id=None if is_start else snapshot_id,
        server_run_id=None,
        indexed=False,
        size=manifest.size + sum(manifest.blobs.values()),
    )


def list_runs(
    store: SnapshotStore | str | None = None, *, limit: int | None = None
) -> RunListing:
    """The most recent runs of a local snapshot folder. Integrity is not checked.

    ``store`` is a ``LocalDirStore``, a folder or ``file://`` address, or
    ``None`` for the default folder.

    Raises:
        ValueError: the store is not a local folder.
        SnapshotStoreError: ``NOT_FOUND`` when the folder does not exist.
    """
    root = local_folder(store)
    if root is None:
        raise ValueError(
            "listing needs a local folder store; pass a run ID or snapshot ID"
        )
    if not root.is_dir():
        raise SnapshotStoreError(
            SnapshotErrorCode.NOT_FOUND, backend="local"
        )  # no-echo-ok: closed code and fixed backend name
    folder = scan_folder(root)
    runs = [_summary(folder, run) for run in folder.runs]
    runs += [_unindexed(i, folder.manifests[i]) for i in folder.unindexed()]
    runs.sort(key=lambda r: (r.created_at, r.snapshot_id), reverse=True)
    declared = [s for m in folder.manifests.values() for s in m.blobs.values()]
    distinct = {d: s for m in folder.manifests.values() for d, s in m.blobs.items()}
    return RunListing(
        runs=tuple(runs if limit is None else runs[:limit]),
        total=len(runs),
        damaged=tuple(folder.damaged),
        disk_bytes=_disk_bytes(root),
        shared_bytes=sum(declared) - sum(distinct.values()),
        conflicting=sum(run.conflicting for run in folder.runs),
    )


def _checked_manifest(read: Reader, snapshot_id: str) -> dict[str, Any] | None:
    """The manifest of ``snapshot_id``; ``None`` when the store has none."""
    data = read(manifest_key(snapshot_id), MAX_MANIFEST_BYTES)
    if data is None:
        return None
    if digest_of(data) != snapshot_id:
        raise SnapshotStoreError(
            SnapshotErrorCode.CORRUPT, part="manifest"
        )  # no-echo-ok: closed code and fixed part name
    return parse_manifest(data)


#: The most bytes of settings, Git and trials parts that one history reads.
_HISTORY_READ_BYTES = 32 * 1024 * 1024
_OVER_BUDGET = (
    "some completeness is unknown: the parts that would tell it are over the size "
    "a history reads"
)


class _Parts:
    """Reads what snapshots say is missing, within one budget."""

    def __init__(self, read: Reader) -> None:
        self.read, self.left = read, _HISTORY_READ_BYTES
        self.over = False

    def reasons(self, manifest: Mapping[str, Any]) -> set[str] | None:
        """The gaps the snapshot shows; ``None`` over the budget.

        Raises when a part that would tell could not be read.
        """
        _check_total_size(manifest["parts"].values())
        wanted = {
            path: entry
            for path, entry in manifest["parts"].items()
            if path in REASON_PARTS and entry.get("status") != "unavailable"
        }
        size = sum(entry["size"] for entry in wanted.values())
        if size > self.left:
            self.over = True
            return None
        self.left -= size
        held: dict[str, bytes] = {}
        for path, entry in wanted.items():
            blob, problem = read_part(self.read, entry)
            if problem:
                raise SnapshotStoreError(
                    SnapshotErrorCode.CORRUPT, part=path
                )  # no-echo-ok: closed code and fixed part name
            held[path] = cast(bytes, blob)
        return set(snapshot_reasons(manifest, held))


_UNREADABLE = (SnapshotStoreError, ValueError, KeyError, TypeError, AttributeError)


def _completeness(found: set[str] | None, recorded: set[str]) -> str:
    if recorded or found:
        return PARTIAL
    return UNKNOWN if found is None else COMPLETE


def snapshot_history(
    target: str,
    *,
    store: SnapshotStore | str | None = None,
    limit: int = 100,
    deadline: float | None = None,
) -> SnapshotHistory:
    """``target`` and the snapshots it was started from, newest first.

    ``target`` is a snapshot ID or a run ID found in the run index of the store
    (its end snapshot, or its start one). For a run ID the run's start counts
    too, as at checkout: without it the end snapshot is not ``complete``. The
    settings, Git and trials parts are read to tell completeness, up to a size
    limit; above it the completeness is ``unknown``. Traigent is not asked.

    Raises:
        ValueError: ``target`` is neither.
        SnapshotStoreError: the first snapshot could not be read.
    """
    by_id = is_valid_digest(target)
    if not by_id and (
        target.startswith("sha256:") or RUN_ID_RE.fullmatch(target) is None
    ):
        raise ValueError("give a snapshot ID, a run reference or a run id")
    opened, until = resolve_store(store), default_deadline(deadline)

    def read(key: str, max_bytes: int) -> bytes | None:
        return store_read(opened, key, max_bytes=max_bytes, deadline=until)

    #: What run records say of a snapshot: its gaps and its server run IDs.
    known: dict[str, tuple[set[str], set[str]]] = {}

    def note(snapshot_id: str, reasons: tuple[str, ...], server: str | None) -> None:
        gaps, servers = known.get(snapshot_id, (set(), set()))
        known[snapshot_id] = (
            gaps | set(reasons),
            servers | ({server} if server else set()),
        )

    root = local_folder(store)
    if root is not None:
        for run in scan_folder(root).runs:
            for record in run.records:
                note(record.snapshot_id, record.reasons, record.server_run_id)
    snapshot_id = target
    parts = _Parts(read)
    unread: list[str] = []
    notes: list[str] = []
    #: The run's start, when its end snapshot is shown first.
    start = None
    short = False
    if not by_id:
        index, damaged = read_phases(read, target)
        entry = index.end or index.start
        if "end" in damaged or (entry is None and damaged):
            raise damaged.get("end") or damaged["start"]
        if entry is None:
            raise SnapshotStoreError(
                SnapshotErrorCode.NOT_FOUND, part="run_record"
            )  # no-echo-ok: closed code and fixed part name
        snapshot_id = entry.snapshot_id
        note(snapshot_id, entry.reasons, entry.server_run_id)
        if index.end is not None:
            start = index.start
            if start is None:
                short = True
                if "start" in damaged:
                    unread.append("the run's start record or snapshot")
                else:
                    notes.append(
                        "no start snapshot is recorded for this run: what it "
                        "lacked is not known"
                    )

    def end(ending: str, parent: str | None = None) -> SnapshotHistory:
        if parts.over:
            notes.append(_OVER_BUDGET)
        return SnapshotHistory(
            tuple(entries), ending, parent, tuple(unread), tuple(notes)
        )

    entries: list[SnapshotInfo] = []
    seen: set[str] = set()
    claimed: str | None = None  # the parent's server run ID, as the child says
    while True:
        try:
            manifest = _checked_manifest(read, snapshot_id)
        except SnapshotStoreError:
            if not entries:
                raise
            return end("unreadable", snapshot_id)
        if manifest is None:
            if not entries:
                raise SnapshotStoreError(
                    SnapshotErrorCode.NOT_FOUND, part="manifest"
                )  # no-echo-ok: closed code and fixed part name
            return end("missing", snapshot_id)
        seen.add(snapshot_id)
        gaps, servers = known.get(snapshot_id, (set(), set()))
        # What the child recorded stands; two local records are not chosen from.
        run_ref = claimed or (min(servers) if len(servers) == 1 else None)
        if len(servers | ({claimed} if claimed else set())) > 1:
            notes.append(
                "the run references recorded for snapshot "
                f"{snapshot_id} disagree; "
                + (
                    "the one recorded by the run started from it is shown"
                    if claimed
                    else "none is shown"
                )
            )
        try:
            found = parts.reasons(manifest)
        except _UNREADABLE:
            found = None
            unread.append(f"parts of snapshot {snapshot_id}")
        status_gaps = set(gaps)
        if not entries and start is not None:
            status_gaps |= set(start.reasons)
            try:
                first = _checked_manifest(read, start.snapshot_id)
                if first is None:
                    raise SnapshotStoreError(
                        SnapshotErrorCode.NOT_FOUND, part="manifest"
                    )  # no-echo-ok: closed code and fixed part name
                at_start = parts.reasons(first)
            except _UNREADABLE:
                short = True
                unread.append("the run's start snapshot")
            else:
                if at_start is None:  # over the budget: not known
                    status_gaps |= found or set()
                    found = None
                else:
                    status_gaps |= at_start
            # The start has no trials by nature.
            status_gaps.discard("TRIALS_NOT_CAPTURED")
            status_gaps |= gaps
        completeness = _completeness(found, status_gaps)
        if not entries and short:
            completeness = PARTIAL
        entries.append(
            SnapshotInfo(
                snapshot_id,
                manifest["created_at"],
                manifest_phase(manifest),
                completeness,
                run_ref,
            )
        )
        lineage = manifest.get("lineage")
        if lineage is None:
            return end("not_recorded")
        parent, claimed = lineage["parent_snapshot_id"], lineage["parent_run_ref"]
        if parent is None:
            return end("no_parent")
        if parent in seen:
            return end("loop", parent)
        if len(entries) >= limit:
            return end("limit", parent)
        snapshot_id = parent
