"""Restore a run's execution snapshot from your own storage into an empty folder.

:func:`checkout_snapshot` is what ``traigent checkout`` calls. A snapshot ID
needs no call to Traigent (your storage may itself use the network). A run is
found in the run index of your storage; when Traigent is configured it is asked
too (only the run reference is sent) and the two answers must agree.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from traigent.snapshot.completeness import (
    INPUT_CHANGED,
    REASON_PARTS,
    snapshot_reasons,
)
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.locator import (
    SnapshotLocatorError,
    local_store_path,
    open_store_from_locator,
)
from traigent.snapshot.manifest import (
    DIGEST_PREFIX,
    MAX_MANIFEST_BYTES,
    ExecutionSnapshot,
    digest_of,
    is_valid_digest,
    parse_manifest,
)
from traigent.snapshot.restore import (
    CHECKOUT_FILE,
    CHECKOUT_FORMAT,
    MANIFEST_FILE,
    README_FILE,
    RECORDS_FILE,
    RECORDS_FORMAT,
    CheckoutError,
    CommittedFiles,
    check_part_paths,
    check_target,
    committed_not_stored,
    escape_text,
    filesystem_merges,
    render_readme,
    write_folder,
)
from traigent.snapshot.run_capture import snapshot_status
from traigent.snapshot.runs import SERVER_RUN_RE, RunEntry, read_phases
from traigent.snapshot.store import (
    Reader,
    SnapshotStore,
    default_deadline,
    load_checked_snapshot,
    manifest_key,
    read_manifest,
    read_part,
    require_store,
    store_read,
)
from traigent.utils.snapshot_default import default_snapshot_folder

__all__ = [
    "DEFAULT_MAX_PARTS",
    "DEFAULT_MAX_TOTAL_BYTES",
    "CheckoutError",
    "CheckoutResult",
    "ResolvedSnapshot",
    "checkout_snapshot",
    "read_snapshot",
    "resolved_reasons",
]

DEFAULT_MAX_PARTS = 1000
DEFAULT_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_PHASES = ("start", "end")
_RUN_REF_RE = re.compile(r"experiment_run_[0-9a-f]{32}")
#: ``result.optimization_id`` or ``result.experiment_run_id``. It is only hashed
#: for the index, and never printed.
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}")

_INDEX_CAN_CHANGE = "Anyone who can write to the storage can change that index."


@dataclass(frozen=True)
class CheckoutResult:
    """What was restored. ``status`` is ``"complete"`` or ``"partial"``."""

    snapshot_id: str
    parent_run_ref: str | None
    path: Path
    status: str
    reasons: tuple[str, ...]
    #: The server's link, when Traigent answered.
    link_status: str | None = None
    link_reasons: tuple[str, ...] = ()
    link_disagrees: bool = False
    #: Where the snapshot ID came from; fixed text.
    notes: tuple[str, ...] = ()
    #: Committed files to take from the commit. File names: not for logs.
    committed: CommittedFiles | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ResolvedSnapshot:
    """A verified snapshot and what the run's records say about it."""

    snapshot: ExecutionSnapshot
    #: The run's reference at Traigent, when it is known.
    run_ref: str | None = None
    #: The run this run was restored from, as Traigent's link records it.
    parent_run_ref: str | None = None
    link: dict[str, Any] | None = None
    #: Reasons of the local index record.
    recorded_reasons: tuple[str, ...] = ()
    #: What the run's start was recorded as lacking; an end link carries it too.
    start_reasons: tuple[str, ...] = ()
    input_changed: bool = False
    #: The run's other snapshot is damaged, or its start is recorded nowhere:
    #: what it lacked is unknown.
    companion_unread: bool = False
    notes: tuple[str, ...] = ()


def resolved_reasons(
    found: ResolvedSnapshot,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(own, all)`` reasons of a resolved snapshot.

    ``all`` adds what the run index, the link and the start snapshot know. The
    records can only add to what is missing, never take away.
    """
    _, own = snapshot_status(found.snapshot)
    added = set(found.recorded_reasons)
    if found.link is not None:
        added.update(found.link["reasons"])
    if found.input_changed:
        added.add(INPUT_CHANGED)
    # A gap at the start stays one; the start has no trials by nature.
    added.update(set(found.start_reasons) - {"TRIALS_NOT_CAPTURED"})
    return own, tuple(sorted({*own, *added}))


def _ask_traigent(run: str, project_id: str | None) -> tuple[Any, str, str]:
    """``(links, kind, message)``; links is ``None`` when there is no answer."""
    from traigent.cloud.run_snapshot_links import (
        RunLookupError,
        fetch_run_snapshot_links,
    )

    if SERVER_RUN_RE.fullmatch(run) is None:
        return None, "not_configured", "this is not a run reference Traigent knows"
    try:
        return fetch_run_snapshot_links(run, project_id=project_id), "", ""
    except RunLookupError as exc:
        return None, exc.kind, str(exc)


def _server_note(kind: str, message: str, claimed: bool) -> str:
    if kind == "not_found" and claimed:
        return (
            "WARNING: the run index names a connected run that Traigent does not "
            "know, or does not show to you; only the run index of your storage was "
            f"used. {_INDEX_CAN_CHANGE}"
        )
    if kind == "not_found":
        return (
            "Traigent does not know this run; the run index of your storage was "
            f"used. {_INDEX_CAN_CHANGE}"
        )
    if kind == "not_configured":
        return (
            "Traigent was not asked (it needs online mode, credentials, a project "
            "and a run reference it knows); the run index of your storage was "
            f"used. {_INDEX_CAN_CHANGE}"
        )
    return (
        f"WARNING: Traigent could not be asked ({message}); only the run index of "
        f"your storage was used. {_INDEX_CAN_CHANGE}"
    )


def _companion(read: Reader, entry: RunEntry) -> RunEntry:
    """``entry`` with what its snapshot's own records say is missing.

    Only the parts the completeness rule reads are fetched. One that is not
    intact raises.
    """
    data = read_manifest(read, entry.snapshot_id)
    manifest = parse_manifest(data)
    held: dict[str, bytes] = {}
    for path, part in manifest["parts"].items():
        if path not in REASON_PARTS or part.get("status") == "unavailable":
            continue
        blob, problem = read_part(read, part)
        if problem:
            raise SnapshotStoreError(
                SnapshotErrorCode.CORRUPT, part=path
            )  # no-echo-ok: closed code and fixed part name
        held[path] = cast(bytes, blob)
    reasons = {*entry.reasons, *snapshot_reasons(manifest, held)}
    return replace(entry, reasons=tuple(sorted(reasons)))


def _resolve_run(
    read: Reader, run: str, phase: str, project_id: str | None
) -> tuple[str, dict[str, Any]]:
    """The snapshot ID of a run's phase, from the local index and from Traigent."""
    index, damaged = read_phases(read, run)
    if phase in damaged:
        raise damaged[phase]
    local = getattr(index, phase)
    companion = "start" if phase == "end" else "end"
    other = getattr(index, companion)
    unread = companion in damaged
    if other is not None:
        try:
            index = replace(index, **{companion: _companion(read, other)})
        except SnapshotStoreError as exc:
            if exc.code not in (SnapshotErrorCode.CORRUPT, SnapshotErrorCode.NOT_FOUND):
                raise
            unread = True
    records = [r for r in (index.start, index.end) if r is not None]
    claims = {r.server_run_id for r in records}
    # A server ID is asked about only as itself. Its form tells a run reference;
    # a UUID may also be a run ID, so the record says which it was written under.
    by_server_id = _RUN_REF_RE.fullmatch(run) is not None or any(
        r.under_server_id for r in records
    )
    if by_server_id and records and claims != {run}:
        raise CheckoutError(
            "the run index of the --store storage records another server ID than "
            "the one you gave. Nothing was written; pass the snapshot ID you trust."
        )
    claims.discard(None)
    if len(claims) > 1:
        raise CheckoutError(
            "the run index of the --store storage names two different connected "
            "runs for this run. Nothing was written; pass the snapshot ID you trust."
        )
    claim = next(iter(claims), None)
    # What the caller named is asked first, so a record cannot redirect it.
    links, kind, message = _ask_traigent(run, project_id)
    by_claim = False
    if links is None and claim not in (None, run) and kind != "failed":
        links, kind, message = _ask_traigent(cast(str, claim), project_id)
        by_claim = links is not None
    link = None if links is None else links[phase]
    if link is not None and local is not None:
        if link["snapshot_id"] != local.snapshot_id:
            raise CheckoutError(  # no-echo-ok: two checked digests and the phase
                f"the sources disagree about the {phase} snapshot: Traigent names "
                f"{link['snapshot_id']}; the run index of the --store storage names "
                f"{local.snapshot_id}. Nothing was written; pass the snapshot ID "
                "you trust."
            )
        note = "Traigent and the run index of your storage name the same snapshot."
    elif link is not None:
        note = "Named by Traigent; the run index of your storage has no record."
    elif local is not None:
        note = (
            "Named by the run index of your storage; Traigent records no "
            f"{phase} snapshot for this run. {_INDEX_CAN_CHANGE}"
            if links is not None
            else _server_note(kind, message, claim is not None)
        )
    else:
        raise CheckoutError(  # no-echo-ok: fixed messages and the phase
            _nothing_found(phase, index, links, message)
        )
    if by_claim:
        note += (
            " Traigent does not know the ID you gave; it was asked about the server "
            "ID the run index records."
        )
    notes: tuple[str, ...] = (note,)
    if unread:
        notes += (
            f"WARNING: the {companion} snapshot of this run is missing or damaged "
            "in this storage. What it lacked is not known, so this is not complete.",
        )
    # Every run has a start; a run need not have reached its end.
    elif phase == "end" and other is None and (links is None or not links["start"]):
        unread = True
        notes += (
            "WARNING: no start snapshot is recorded for this run. What it lacked "
            "is not known, so this is not complete.",
        )
    records_links = (
        [] if links is None else [links[n] for n in _PHASES if links[n] is not None]
    )
    run_ref = None
    if links is not None:
        run_ref = links["experiment_run_ref"]
    elif _RUN_REF_RE.fullmatch(run) is not None:
        run_ref = run
    start_link = None if links is None else links["start"]
    snapshot_id = local.snapshot_id if link is None else link["snapshot_id"]
    return snapshot_id, {
        "run_ref": run_ref,
        "parent_run_ref": None if start_link is None else start_link["parent_run_ref"],
        "link": link,
        "recorded_reasons": () if local is None else local.reasons,
        "start_reasons": (() if index.start is None else index.start.reasons)
        + (() if start_link is None else tuple(start_link["reasons"])),
        "input_changed": any(INPUT_CHANGED in r.reasons for r in records)
        or any(INPUT_CHANGED in r["reasons"] for r in records_links),
        "companion_unread": unread,
        "notes": notes,
    }


def _nothing_found(phase: str, index: Any, links: Any, message: str) -> str:
    has_start = index.start is not None or (
        links is not None and links["start"] is not None
    )
    text = f"no {phase} snapshot is recorded for this run."
    if phase == "end" and has_start:
        text += " A start snapshot is recorded; pass --phase start to restore it."
    if links is None:
        # Why Traigent did not answer, then what the storage says.
        text = f"{message}. The run index of the --store storage has none: {text}"
    return text


class _Reads:
    """One restore's reads of its store: each object is fetched once."""

    def __init__(self, store: SnapshotStore, deadline: float) -> None:
        self._store = store
        self._deadline = deadline
        self._seen: dict[str, bytes | None] = {}

    def __call__(self, key: str, max_bytes: int) -> bytes | None:
        if key not in self._seen:
            self._seen[key] = store_read(
                self._store, key, max_bytes=max_bytes, deadline=self._deadline
            )
        data = self._seen[key]
        if data is not None and len(data) > max_bytes:
            raise SnapshotStoreError(
                SnapshotErrorCode.TOO_LARGE
            )  # no-echo-ok: closed code
        return data


def _load(
    read: Reader,
    snapshot_id: str,
    max_parts: int,
    max_total_bytes: int,
    folder: Path | None,
) -> ExecutionSnapshot:
    """Check names and limits from the manifest, then read and verify every part."""
    data = read(manifest_key(snapshot_id), MAX_MANIFEST_BYTES)
    if data is None:
        raise CheckoutError("the snapshot was not found in this storage")
    if digest_of(data) != snapshot_id:
        raise CheckoutError(
            "the stored manifest does not match the snapshot ID; nothing was written"
        )
    parts = {
        path: entry
        for path, entry in parse_manifest(data)["parts"].items()
        if entry.get("status") != "unavailable"
    }
    # Before the names are looked at: each may cost a question to the filesystem.
    if len(parts) > max_parts:
        raise CheckoutError(  # no-echo-ok: the caller's own integer limit
            f"the snapshot has more than {max_parts} parts; raise --max-parts"
        )
    # Only a folder that will be written to can merge two names.
    merges = (lambda *_: False) if folder is None else filesystem_merges(folder)
    check_part_paths(parts, merges)
    if sum(entry["size"] for entry in parts.values()) > max_total_bytes:
        raise CheckoutError(  # no-echo-ok: the caller's own integer limit
            f"the snapshot is larger than {max_total_bytes} bytes; "
            "raise --max-total-bytes"
        )
    return load_checked_snapshot(
        read, snapshot_id, data, oversized=SnapshotErrorCode.TOO_LARGE
    )


def _check_target_name(target: str, phase: str | None) -> bool:
    """Whether ``target`` is a snapshot ID; refuse what is neither that nor a run."""
    by_id = target.startswith(DIGEST_PREFIX)
    if by_id and not is_valid_digest(target):
        raise CheckoutError("a snapshot ID is sha256: and 64 lowercase hex characters")
    if by_id and phase is not None:
        raise CheckoutError("a phase applies to a run, not to a snapshot ID")
    if not by_id and _RUN_ID_RE.fullmatch(target) is None:
        raise CheckoutError("give a snapshot ID, a run reference or a run id")
    if phase not in (None, *_PHASES):
        raise CheckoutError("the phase is 'start' or 'end'")
    return by_id


def _default_store() -> str:
    try:
        return str(default_snapshot_folder())
    except Exception:
        raise CheckoutError(
            "the default snapshot folder cannot be resolved; pass --store"
        ) from None


def read_snapshot(
    target: str,
    *,
    store: SnapshotStore | str | None = None,
    phase: str | None = None,
    project_id: str | None = None,
    max_parts: int = DEFAULT_MAX_PARTS,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    write_folder_parent: Path | None = None,
    deadline: float | None = None,
) -> ResolvedSnapshot:
    """The verified snapshot that a snapshot ID or a run names.

    ``store`` is a store object or a built-in address; ``None`` is the default
    snapshot folder. ``deadline`` is a ``time.monotonic()`` value.
    ``write_folder_parent`` is the folder the files will be written below, when
    they will be: names its filesystem merges are then refused.

    Raises:
        CheckoutError: it could not be read and verified.
    """
    by_id = _check_target_name(target, phase)
    if store is None:
        searched = _default_store()
        try:
            return read_snapshot(
                target,
                store=searched,
                phase=phase,
                project_id=project_id,
                max_parts=max_parts,
                max_total_bytes=max_total_bytes,
                write_folder_parent=write_folder_parent,
                deadline=deadline,
            )
        except CheckoutError as exc:
            raise CheckoutError(  # no-echo-ok: fixed text and the user's own folder
                f"{exc}. Searched the default snapshot folder "
                f"{escape_text(searched, limit=4096)}; pass --store if the run was "
                "stored elsewhere."
            ) from None
    if not isinstance(store, str):
        require_store(store)
    try:
        if isinstance(store, str):
            folder = local_store_path(store)
            if folder is not None and not os.path.isdir(folder):
                raise CheckoutError("the --store folder does not exist")
            opened = open_store_from_locator(store)
        else:
            opened = store
        read = _Reads(opened, default_deadline(deadline))
        snapshot_id: str = target
        records: dict[str, Any] = {}
        if not by_id:
            snapshot_id, records = _resolve_run(
                read, target, phase or "end", project_id
            )
        snapshot = _load(
            read, snapshot_id, max_parts, max_total_bytes, write_folder_parent
        )
    except (SnapshotLocatorError, SnapshotStoreError) as exc:
        if getattr(exc, "code", None) is SnapshotErrorCode.TOO_LARGE:
            raise CheckoutError(
                "a stored object is larger than it may be; nothing was written"
            ) from None
        # Both carry closed codes only.
        raise CheckoutError(
            f"{exc}; nothing was written"
        ) from None  # no-echo-ok: closed codes and a checked part path
    except CheckoutError:
        raise
    except Exception:
        raise CheckoutError(
            "the snapshot storage could not be read; nothing was written"
        ) from None
    return ResolvedSnapshot(snapshot, **records)


def checkout_snapshot(
    target: str,
    *,
    store: SnapshotStore | str | None = None,
    to: str | os.PathLike[str],
    phase: str | None = None,
    project_id: str | None = None,
    max_parts: int = DEFAULT_MAX_PARTS,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    deadline: float | None = None,
) -> CheckoutResult:
    """Restore a snapshot into ``to``. Same inputs, not identical outputs.

    Args:
        target: A snapshot ID (``sha256:<64 hex>``, no call to Traigent; the storage
            itself may use the network), or a
            run reference (``experiment_run_...``) or run id
            (``result.optimization_id``).
        store: Your snapshot storage: a store object or a built-in address;
            ``None`` is the default snapshot folder.
        to: A folder that does not exist yet or is empty.
        phase: Which snapshot of a run: ``"end"`` (default) or ``"start"``.
        project_id: Project of the run at Traigent; default
            ``TRAIGENT_PROJECT_ID``. The local run index needs none.
        max_parts: Refuse a snapshot with more parts than this.
        max_total_bytes: Refuse a snapshot whose parts add up to more than this.
        deadline: A ``time.monotonic()`` value for all reads of the storage.

    Raises:
        CheckoutError: nothing was written.
    """
    _check_target_name(target, phase)
    destination = check_target(to)
    found = read_snapshot(
        target,
        store=store,
        phase=phase,
        project_id=project_id,
        max_parts=max_parts,
        max_total_bytes=max_total_bytes,
        write_folder_parent=destination.parent,
        deadline=deadline,
    )
    snapshot, link, run_ref = found.snapshot, found.link, found.run_ref
    snapshot_id = snapshot.manifest_digest

    try:
        own_reasons, reasons = resolved_reasons(found)
        status = "partial" if reasons or found.companion_unread else "complete"
        # An end link may also carry what the start lacked, never less than
        # the snapshot itself shows.
        carried = {*found.start_reasons, INPUT_CHANGED}
        disagrees = link is not None and not (
            set(own_reasons) - {INPUT_CHANGED}
            <= set(link["reasons"])
            <= {*own_reasons, *carried}
        )
        files = dict(snapshot.parts)
        files[README_FILE] = render_readme(
            snapshot,
            status=status,
            reasons=reasons,
            own_reasons=own_reasons,
            link=link,
            link_disagrees=disagrees,
            notes=found.notes,
        ).encode("utf-8")
        files[MANIFEST_FILE] = snapshot.manifest_bytes
        files[RECORDS_FILE] = json.dumps(
            {
                "format": RECORDS_FORMAT,
                "snapshot_id": snapshot_id,
                "reasons": list(reasons),
                "companion_unread": found.companion_unread,
            }
        ).encode("ascii")
    except Exception:
        raise CheckoutError(
            "the snapshot's own records are not readable; nothing was written"
        ) from None
    files[CHECKOUT_FILE] = (
        json.dumps(
            {
                "format": CHECKOUT_FORMAT,
                "snapshot_id": snapshot_id,
                "parent_run_ref": run_ref,
            }
        )
        + "\n"
    ).encode("ascii")
    write_folder(destination, files)
    return CheckoutResult(
        snapshot_id=snapshot_id,
        parent_run_ref=run_ref,
        path=destination,
        status=status,
        reasons=reasons,
        link_status=None if link is None else link["status"],
        link_reasons=() if link is None else tuple(link["reasons"]),
        link_disagrees=disagrees,
        notes=found.notes,
        committed=committed_not_stored(snapshot),
    )
