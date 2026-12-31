"""Copy whole runs from one snapshot store into another.

:func:`copy_snapshots` only reads the old store. Every part is checked against
its digest and written first, then the manifest, then the run records, so an
interrupted copy never leaves a record without its snapshot and can simply be
run again. All of it is then read back from the new store: only what was read
back counts as copied.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.history import (
    STRAY_RUN_ENTRY,
    _Folder,
    _Run,
    local_folder,
    scan_folder,
)
from traigent.snapshot.locator import stores_overlap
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
    record_belongs,
    run_folder,
)
from traigent.snapshot.store import (
    SnapshotStore,
    _check_total_size,
    blob_key,
    default_deadline,
    manifest_key,
    read_part,
    resolve_store,
    store_create,
    store_read,
)

__all__ = ["CopyResult", "copy_snapshots"]

_NO_RECORD = "no run record names it; only this snapshot was copied"
_MAY_BE_HALF = (
    "no run record names it, and the old store has damaged run records: the rest "
    "of its run may not have been copied"
)
_DISAGREE = (
    "its run records disagree with each other or with another run's; they were "
    "not merged"
)
_COULD_BE_ITS = (
    "the old store has damaged run records that could belong to this run: part of "
    "it may not have been copied"
)
_BY_SERVER_ID_ONLY = (
    "A run was found in the new store by its server run ID and snapshot IDs only; "
    "copying by the local run ID (or from a local folder) copies both."
)

_PHASES = ("start", "end")
_MAX_RECORD_BYTES = 4096
#: The most snapshot IDs a problem names.
_NAMED = 5


@dataclass(frozen=True)
class CopyResult:
    """What was copied and then read back from the new store.

    ``complete`` means all that was asked for is there; otherwise ``problems``
    says what is not.
    """

    snapshot_ids: tuple[str, ...]
    records: int
    problems: tuple[str, ...]
    notes: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.problems


@dataclass(frozen=True)
class _Job:
    """One run to copy: its snapshots, then ``(key, snapshot ID, bytes)`` records."""

    name: str
    snapshot_ids: tuple[str, ...]
    records: tuple[tuple[str, str, bytes], ...] = ()
    #: Asked by server run ID where records cannot be searched: the one under
    #: the local run ID is not found. Its record keys under the server ID.
    server_only: tuple[str, ...] = ()
    #: Said when its snapshot is copied.
    note: str | None = None
    #: Snapshots that may be the rest of its run, and what to say of those that
    #: are not copied too.
    other_half: tuple[str, ...] = ()
    if_left: str = ""


def _address(store: Any) -> str | None:
    """The address of a store, when it has one; nothing is opened."""
    if isinstance(store, str):
        return store
    locator = getattr(store, "locator", None)
    address = locator() if callable(locator) else None
    return address if isinstance(address, str) else None


def _inside(path: Path, other: Path) -> bool:
    """Whether ``path`` is ``other`` or below it."""
    if path == other or other in path.parents:
        return True
    # A file system may spell one folder in two ways.
    return other.exists() and any(
        p.exists() and os.path.samefile(p, other) for p in (path, *path.parents)
    )


def _record_key(folder: str, phase: str) -> str:
    return f"runs/{folder}/{phase}.json"


class _Copy:
    def __init__(
        self, old: SnapshotStore, new: SnapshotStore, deadline: float | None
    ) -> None:
        self.old, self.new, self.given = old, new, deadline
        self.deadline = default_deadline(deadline)
        #: Snapshot ID to ``(phase, parent)``; only of snapshots read back.
        self.copied: dict[str, tuple[str, str | None]] = {}
        self.failed: set[str] = set()
        self.records: set[str] = set()
        #: Jobs with a snapshot that may be left behind.
        self.halves: list[_Job] = []
        self.problems: list[str] = []
        self.notes: list[str] = []

    def read(self, key: str, max_bytes: int) -> bytes | None:
        return store_read(self.old, key, max_bytes=max_bytes, deadline=self.deadline)

    def read_back(self, key: str, max_bytes: int) -> bytes | None:
        return store_read(self.new, key, max_bytes=max_bytes, deadline=self.deadline)

    def write(self, key: str, data: bytes) -> None:
        store_create(self.new, key, data, deadline=self.deadline)

    def problem(self, what: str, error: SnapshotStoreError | str) -> None:
        if isinstance(error, SnapshotStoreError):
            error = error.code.value
        self.problems.append(f"{what}: {error}")

    @staticmethod
    def _part(
        read: Any, path: str, entry: Mapping[str, Any]
    ) -> bytes:  # one part, whole and matching its digest
        blob, problem = read_part(read, entry)
        if blob is None:
            code = SnapshotErrorCode.CORRUPT
            if problem == "part_missing":
                code = SnapshotErrorCode.NOT_FOUND
            raise SnapshotStoreError(code, part=path)  # no-echo-ok: closed code
        return blob

    def snapshot(self, snapshot_id: str) -> None:
        data = self.read(manifest_key(snapshot_id), MAX_MANIFEST_BYTES)
        if data is None:
            raise SnapshotStoreError(
                SnapshotErrorCode.NOT_FOUND, part="manifest"
            )  # no-echo-ok: closed code and fixed part name
        if digest_of(data) != snapshot_id:
            raise SnapshotStoreError(
                SnapshotErrorCode.CORRUPT, part="manifest"
            )  # no-echo-ok: closed code and fixed part name
        manifest = parse_manifest(data)
        # What could not be loaded again is not a copy of a snapshot.
        _check_total_size(manifest["parts"].values())
        parts = [
            (path, entry)
            for path, entry in sorted(manifest["parts"].items())
            if entry.get("status") != "unavailable"
        ]
        for path, entry in parts:
            self.write(blob_key(entry["sha256"]), self._part(self.read, path, entry))
        self.write(manifest_key(snapshot_id), data)
        if self.read_back(manifest_key(snapshot_id), MAX_MANIFEST_BYTES) != data:
            raise SnapshotStoreError(
                SnapshotErrorCode.CORRUPT, part="manifest"
            )  # no-echo-ok: closed code and fixed part name
        for path, entry in parts:
            self._part(self.read_back, path, entry)
        lineage = manifest.get("lineage")
        parent = lineage and lineage["parent_snapshot_id"]
        self.copied[snapshot_id] = (manifest_phase(manifest), parent)

    def record(self, job: _Job, key: str, snapshot_id: str, data: bytes) -> None:
        what = f"a run record of {job.name}"
        if not key.endswith(f"/{self.copied[snapshot_id][0]}.json"):
            self.problem(what, "it names a snapshot of the other phase; not copied")
            return
        try:
            self.write(key, data)
            if self.read_back(key, _MAX_RECORD_BYTES) != data:
                raise SnapshotStoreError(
                    SnapshotErrorCode.CORRUPT, part="run_record"
                )  # no-echo-ok: closed code and fixed part name
        except SnapshotStoreError as error:
            self.problem(what, error)
        else:
            self.records.add(key)

    def run(self, job: _Job) -> None:
        self.deadline = default_deadline(self.given)
        for snapshot_id in job.snapshot_ids:
            if snapshot_id in self.copied or snapshot_id in self.failed:
                continue
            try:
                self.snapshot(snapshot_id)
            except SnapshotStoreError as error:
                self.failed.add(snapshot_id)
                self.problem(
                    f"snapshot {snapshot_id} was not copied and checked", error
                )
        for key, snapshot_id, data in job.records:
            if snapshot_id in self.copied and key not in self.records:
                self.record(job, key, snapshot_id, data)
        if job.other_half:
            self.halves.append(job)
        elif job.note and all(i in self.copied for i in job.snapshot_ids):
            self.notes.append(f"{job.name}: {job.note}")

    def judge_halves(self) -> None:
        """A possible other half left behind is a problem; else the note stands."""
        for job in self.halves:
            left = [i for i in job.other_half if i not in self.copied]
            if left and any(i in self.copied for i in job.snapshot_ids):
                ids = ", ".join(left[:_NAMED])
                if len(left) > _NAMED:
                    ids += f" and {len(left) - _NAMED} more"
                self.problem(
                    job.name,
                    f"{job.if_left}: {ids}. Copying them too, or --all, settles it; "
                    "a damaged or unfinished one cannot be copied",
                )
            elif job.note and all(i in self.copied for i in job.snapshot_ids):
                self.notes.append(f"{job.name}: {job.note}")


def _one_phase(phases: set[str], unindexed: bool = False) -> str | None:
    """The note for a run whose records know only one of its phases."""
    if len(phases) != 1:
        return None
    note = f"only its {min(phases)} snapshot has a run record"
    if unindexed:
        note += "; `traigent snapshot-log` lists snapshots no run record names"
    return note


def _other_half(
    folder: _Folder, phases: set[str], snapshot_id: str | None = None
) -> tuple[tuple[str, ...], str]:
    """The snapshots that may be the rest of what is copied, and what to say.

    For a run with a record for one of ``phases`` only: the unnamed snapshots of
    the other phase and those whose phase cannot be read. For ``snapshot_id``,
    which no record names: the runs recorded for the other phase only.
    """
    if len(phases) == 1:
        found = [
            i for i in folder.unindexed() if folder.manifests[i].phase not in phases
        ]
        has = min(phases)
        lacks = _PHASES[1 - _PHASES.index(has)]
        return tuple(sorted([*found, *folder.unknown])), (
            f"only its {has} snapshot has a run record, and its {lacks} snapshot "
            "may be one of these, which were not copied"
        )
    if phases or snapshot_id not in folder.manifests:
        return (), ""
    has = folder.manifests[snapshot_id].phase
    lacks = _PHASES[1 - _PHASES.index(has)]
    found = [
        i
        for run in folder.runs
        if {r.phase for r in run.records} == {lacks}
        for i in run.snapshots()
    ]
    return tuple(sorted(found)), (
        f"no run record names it, and it may be the {has} snapshot of a run "
        f"recorded for its {lacks} snapshot only, which was not copied"
    )


def _job_of_run(copy: _Copy, name: str, run: _Run, folder: _Folder) -> _Job:
    if run.conflicting:
        copy.problem(name, _DISAGREE)
    records = tuple(
        (_record_key(r.folder, r.phase), r.snapshot_id, r.data) for r in run.records
    )
    phases = {r.phase for r in run.records}
    other_half, if_left = _other_half(folder, phases)
    note = _one_phase(phases, bool(other_half))
    return _Job(
        name,
        tuple(run.snapshots()),
        records,
        note=note,
        other_half=other_half,
        if_left=if_left,
    )


def _job_of_snapshot(
    folder: _Folder, name: str, snapshot_id: str, note: str | None
) -> _Job:
    """A snapshot that no run record names, copied alone."""
    other_half, if_left = _other_half(folder, set(), snapshot_id)
    return _Job(name, (snapshot_id,), note=note, other_half=other_half, if_left=if_left)


def _index_damaged(folder: _Folder) -> bool:
    return any(
        d == "runs" or (d.startswith("runs/") and d != STRAY_RUN_ENTRY)
        for d in folder.damaged
    )


def _may_miss_records(run: _Run) -> bool:
    """Whether a record of ``run`` could be one that cannot be read."""
    named = {r.server_run_id for r in run.records if r.server_run_id is not None}
    return len({r.phase for r in run.records}) < 2 or any(
        run_folder(server) not in run.folders for server in named
    )


def _local_job(folder: _Folder, copy: _Copy, name: str, target: str) -> _Job | None:
    """The whole run that ``target`` belongs to, from a scanned folder."""
    if is_valid_digest(target):
        run = folder.run_of(target)
        if run is None:
            if _index_damaged(folder):
                copy.problem(name, _MAY_BE_HALF)
                return _job_of_snapshot(folder, name, target, None)
            return _job_of_snapshot(folder, name, target, _NO_RECORD)
    else:
        wanted = run_folder(target)
        run = next((r for r in folder.runs if wanted in r.folders), None)
        if run is None:
            damaged = wanted in folder.damaged_folders
            copy.problem(name, "damaged run records" if damaged else "not found")
            return None
    if run.folders & folder.damaged_folders:
        copy.problem(name, "a run record is damaged and was not copied")
    elif _index_damaged(folder) and _may_miss_records(run):
        copy.problem(name, _COULD_BE_ITS)
    return _job_of_run(copy, name, run, folder)


@dataclass(frozen=True)
class _Found:
    """A run record read by key and checked."""

    key: str
    snapshot_id: str
    data: bytes
    server_run_id: str | None
    under_server_id: bool

    @property
    def phase(self) -> str:
        return "start" if self.key.endswith("/start.json") else "end"


def _records_of(copy: _Copy, name: str, run_id: str) -> list[_Found]:
    found = []
    folder = run_folder(run_id)
    for phase in _PHASES:
        key = _record_key(folder, phase)
        try:
            data = copy.read(key, _MAX_RECORD_BYTES)
            if data is None:
                continue
            snapshot_id, _, server, under = _parse(data, phase)
        except SnapshotStoreError as error:
            copy.problem(f"a run record of {name}", error)
            continue
        if not record_belongs(folder, server, under):
            copy.problem(f"a run record of {name}", "it belongs to another run ID")
            continue
        found.append(_Found(key, snapshot_id, data, server, under))
    return found


def _remote_job(copy: _Copy, name: str, target: str) -> _Job | None:
    """What a store that cannot be listed gives for ``target``: by key only."""
    if is_valid_digest(target):
        return _Job(name, (target,))
    records = _records_of(copy, name, target)
    if not records:
        copy.problem(name, "not found")
        return None
    # At most one server run ID is followed, and only when all records agree.
    servers = {r.server_run_id for r in records if r.server_run_id} - {target}
    if len(servers) > 1:
        copy.problem(name, _DISAGREE)
    elif servers:
        server = servers.pop()
        others = _records_of(copy, name, server)
        named = {(r.phase, r.snapshot_id) for r in records}
        agreeing = [
            r
            for r in others
            if r.under_server_id
            and r.server_run_id == server
            and all(r.snapshot_id == i for phase, i in named if phase == r.phase)
        ]
        if len(agreeing) != len(others):
            copy.problem(name, _DISAGREE)
        records += agreeing
    return _Job(
        name,
        tuple(dict.fromkeys(r.snapshot_id for r in records)),
        tuple((r.key, r.snapshot_id, r.data) for r in records),
        tuple(
            r.key for r in records if r.under_server_id and r.server_run_id == target
        ),
        _one_phase({r.phase for r in records}),
    )


def copy_snapshots(
    targets: Sequence[str] = (),
    *,
    to: SnapshotStore | str | os.PathLike[str],
    store: SnapshotStore | str | None = None,
    with_parents: bool = False,
    all_runs: bool = False,
    deadline: float | None = None,
) -> CopyResult:
    """Copy whole runs from ``store`` to ``to``. Nothing in ``store`` changes.

    For a run ID: both phases and its index records. For a snapshot ID: that
    snapshot and, when ``store`` is a local folder, the rest of its run.
    ``with_parents`` adds the snapshots it was started from, and ``all_runs``
    (a local folder only) takes every run that can be read.

    Raises:
        ValueError: wrong usage; nothing was copied.
        SnapshotStoreError: a store could not be opened.
    """
    if bool(targets) == all_runs:
        raise ValueError("give the runs or snapshots to copy, or all of them")
    for target in targets:
        if not is_valid_digest(target) and (
            target.startswith("sha256:") or RUN_ID_RE.fullmatch(target) is None
        ):
            raise ValueError("give a snapshot ID, a run reference or a run id")
    destination: Any = os.fspath(to) if isinstance(to, os.PathLike) else to
    old_root, new_root = local_folder(store), local_folder(destination)
    if old_root is not None and new_root is not None:
        a, b = old_root.resolve(), new_root.resolve()
        if _inside(a, b) or _inside(b, a):
            raise ValueError(
                "the new store must be another folder, and neither folder may "
                "contain the other"
            )
    source, target_address = _address(store), _address(destination)
    if source and target_address and stores_overlap(source, target_address):
        raise ValueError(
            "the new store must not overlap the old one: in one bucket, container "
            "or branch, neither prefix may contain the other"
        )
    if all_runs and old_root is None:
        raise ValueError("copying all runs needs a local folder store to copy from")
    old = resolve_store(store)
    new = resolve_store(destination, writing=True)
    copy = _Copy(old, new, deadline)
    folder = None if old_root is None else scan_folder(old_root)
    jobs: list[_Job] = []
    notes: list[str] = []
    for number, target in enumerate(targets, start=1):
        name = target if is_valid_digest(target) else f"target {number}"
        if folder is None:
            job = _remote_job(copy, name, target)
        else:
            job = _local_job(folder, copy, name, target)
        if job is not None:
            jobs.append(job)
    if folder is not None and all_runs:
        loose = folder.unindexed()
        jobs += [_job_of_run(copy, "a run", run, folder) for run in folder.runs]
        jobs += [_Job("a snapshot", (i,)) for i in loose]
        for label in folder.damaged:
            if label != STRAY_RUN_ENTRY:
                copy.problem(label, "damaged, not copied")
        for snapshot_id in sorted(folder.empty):
            copy.problem(
                f"snapshots/{snapshot_id.removeprefix('sha256:')}",
                "a snapshot folder with no manifest, not copied (an interrupted "
                "write can leave one)",
            )
    if folder is None and any(is_valid_digest(t) for t in targets):
        notes.append(
            "Only the snapshot itself is copied for a snapshot ID: run records "
            "cannot be searched in this kind of storage. Give the run ID to copy "
            "them too."
        )
    followed: set[str] = set()
    server_only: set[str] = set()
    #: Record keys under a server ID that another target reached from a local ID.
    both: set[str] = set()
    while jobs:
        job = jobs.pop(0)
        copy.run(job)
        server_only.update(k for k in job.server_only if k in copy.records)
        if not job.server_only:
            both.update(k for k, _, _ in job.records)
        if not with_parents:
            continue
        for snapshot_id in job.snapshot_ids:
            parent = copy.copied.get(snapshot_id, ("", None))[1]
            if parent is None or parent in followed or parent in copy.copied:
                continue
            followed.add(parent)
            name = f"parent {parent}"
            if folder is None:
                jobs.append(_Job(name, (parent,)))
            else:
                jobs.append(_local_job(folder, copy, name, parent) or _Job(name, ()))
    copy.judge_halves()
    if server_only - both:
        copy.problems.append(_BY_SERVER_ID_ONLY)
    return CopyResult(
        tuple(copy.copied),
        len(copy.records),
        tuple(copy.problems),
        (*notes, *copy.notes),
    )
