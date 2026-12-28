"""The snapshot store contract, publish, verify and load.

A store is a dumb, atomic, create-if-absent key/value surface. It verifies
nothing about digests: the caller passes bytes and the store only guarantees
"first writer wins; a second writer with different bytes gets CONFLICT".
Everything else (digests, layout, order, the time budget) is done here, and
every call into a store goes through :func:`store_create` or :func:`store_read`.
A ``deadline`` is a ``time.monotonic()`` value shared by all calls of one phase.
Layout (relative to the store's own prefix)::

    blobs/sha256/<hex>              one object per distinct part
    snapshots/<hex>/manifest.json   written last, after every blob
"""

from __future__ import annotations

import contextvars
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, cast, runtime_checkable
from urllib.parse import urlsplit

from traigent.snapshot.completeness import REASON_PARTS, snapshot_reasons, status_of
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.manifest import (
    DIGEST_PREFIX,
    MAX_MANIFEST_BYTES,
    ExecutionSnapshot,
    LoadedSnapshot,
    digest_of,
    is_valid_digest,
    parse_manifest,
)

__all__ = [
    "CAPTURE_PHASE_SECONDS",
    "RESTORE_PHASE_SECONDS",
    "CreateResult",
    "SnapshotRef",
    "SnapshotStore",
    "SnapshotVerification",
    "load_snapshot",
    "publish_snapshot",
    "require_secure_endpoint",
    "require_store",
    "validate_key",
    "verify_snapshot",
]

#: The time one capture phase (start or end of a run) may spend on its store.
CAPTURE_PHASE_SECONDS = 300.0
#: The default time for reading a snapshot back (verify, load, lookup, checkout),
#: which may move far more data than a capture.
RESTORE_PHASE_SECONDS = 3600.0
_BUILTIN_BACKENDS = frozenset({"local", "s3", "gcs", "azure_blob", "github"})
_CHUNK = 1024 * 1024

_KEY_RE = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_MAX_KEY = 512
#: The most one read may return, whatever a manifest declares (S3's single-PutObject
#: limit). Every read of a store goes through :func:`store_read`, which applies it.
MAX_STORE_READ_BYTES = 5 * 1024**3
#: The most all parts of one snapshot may declare: a loaded snapshot is held in
#: memory whole. Checked on publish, and before any part is read.
MAX_SNAPSHOT_TOTAL_BYTES = MAX_STORE_READ_BYTES
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_HTTPS = "https"
_HTTP = "http"


class CreateResult(StrEnum):
    CREATED = "created"
    EXISTED_IDENTICAL = "existed_identical"


@runtime_checkable
class SnapshotStore(Protocol):
    """Your storage: bytes under names. Safe to call from several threads.

    Errors are :class:`~traigent.snapshot.SnapshotStoreError` with a closed
    code. ``deadline`` is a ``time.monotonic()`` value; a call made or still
    running after it raises ``DEADLINE_EXCEEDED``. An eventually consistent
    backend does not qualify. Implementations never log bytes.

    A ``locator()`` method (an address that reopens the store) is optional.
    """

    @property
    def max_object_bytes(self) -> int | None:
        """Largest object the backend accepts, or ``None`` for no limit. Fixed."""

    def create_if_absent(
        self, key: str, data: bytes, *, deadline: float
    ) -> CreateResult:
        """Store ``data`` at ``key`` atomically unless ``key`` exists.

        If the key exists with identical bytes return ``EXISTED_IDENTICAL``;
        with different bytes raise ``CONFLICT``. Nothing is ever replaced, and
        on return every client can read the object. The comparison with an
        existing object is bounded by ``len(data)`` and the deadline.
        """

    def read(self, key: str, *, max_bytes: int, deadline: float) -> bytes | None:
        """The bytes at ``key``.

        ``None`` ONLY when the name is surely absent in a reachable store: a
        missing bucket or an unclear "not found" raises. An object larger than
        ``max_bytes`` raises ``TOO_LARGE`` before it is all in memory.
        """


def require_store(store: Any) -> SnapshotStore:
    """``store`` if it has the three members of a snapshot store.

    Raises:
        ValueError: naming what is missing or wrong.
    """
    missing = [
        f"{name}()"
        for name in ("create_if_absent", "read")
        if not callable(getattr(store, name, None))
    ]
    absent = object()
    limit = getattr(store, "max_object_bytes", absent)
    if limit is absent:
        missing.append("max_object_bytes")
    if missing:
        raise ValueError(  # no-echo-ok: fixed member names
            f"snapshot_store must be a SnapshotStore; it lacks: {', '.join(missing)}"
        )
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError(
            "snapshot_store.max_object_bytes must be None or a positive integer"
        )
    return cast(SnapshotStore, store)


def seconds_left(deadline: float) -> float:
    """The time left until ``deadline``; ``DEADLINE_EXCEEDED`` when there is none."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise SnapshotStoreError(
            SnapshotErrorCode.DEADLINE_EXCEEDED
        )  # no-echo-ok: closed code
    return left


def call_within[T](call: Callable[[], T], deadline: float) -> T:
    """``call()``, waited for until ``deadline`` and no longer.

    It runs on a thread of its own, with the caller's context variables, because
    a file system, a client library or a store may not stop when the time is up.
    A call that is given up raises ``DEADLINE_EXCEEDED`` here and may still
    finish in the background; a write it then makes holds the bytes the caller
    sent, under the same name. The deadline has passed by then, so every later
    call under it is refused before it starts: a phase leaves at most one such
    thread behind.
    """
    seconds_left(deadline)
    done: list[tuple[bool, Any]] = []
    context = contextvars.copy_context()

    def run() -> None:
        try:
            done.append((True, context.run(call)))
        except BaseException as error:  # handed to the waiting thread
            done.append((False, error))

    worker = threading.Thread(target=run, name="traigent-snapshot-store", daemon=True)
    worker.start()
    while not done and (left := deadline - time.monotonic()) > 0:
        worker.join(min(left, threading.TIMEOUT_MAX))
    if not done:
        raise SnapshotStoreError(
            SnapshotErrorCode.DEADLINE_EXCEEDED
        )  # no-echo-ok: closed code
    succeeded, value = done[0]
    if succeeded:
        return value  # type: ignore[no-any-return]
    raise value


def read_stream(stream: Any, max_bytes: int, deadline: float) -> bytes:
    """Read ``stream`` in pieces, stopping as soon as it is over ``max_bytes``."""
    data = bytearray()
    while True:
        seconds_left(deadline)
        chunk = stream.read(min(_CHUNK, max_bytes + 1 - len(data)))
        if not chunk:
            return bytes(data)
        data += chunk
        if len(data) > max_bytes:
            raise SnapshotStoreError(
                SnapshotErrorCode.TOO_LARGE
            )  # no-echo-ok: closed code


def _closed(error: Exception) -> SnapshotStoreError:
    """``error`` of a store, with nothing of the store's own text."""
    if not isinstance(error, SnapshotStoreError) or not isinstance(
        error.code, SnapshotErrorCode
    ):
        return SnapshotStoreError(SnapshotErrorCode.BACKEND_UNAVAILABLE)
    backend = error.backend if error.backend in _BUILTIN_BACKENDS else None
    return SnapshotStoreError(error.code, backend=backend)


def store_create(
    store: SnapshotStore, key: str, data: bytes, *, deadline: float
) -> None:
    """``store.create_if_absent``, bounded by ``deadline``; its error is closed."""
    try:
        call_within(
            lambda: store.create_if_absent(key, data, deadline=deadline), deadline
        )
    except Exception as error:
        raise _closed(
            error
        ) from None  # no-echo-ok: closed code and built-in backend name


def store_read(
    store: SnapshotStore, key: str, *, max_bytes: int, deadline: float
) -> bytes | None:
    """``store.read``, bounded by ``deadline``; its error is closed."""
    max_bytes = min(max_bytes, MAX_STORE_READ_BYTES)
    try:
        data = call_within(
            lambda: store.read(key, max_bytes=max_bytes, deadline=deadline), deadline
        )
        if data is not None and len(data) > max_bytes:
            raise SnapshotStoreError(
                SnapshotErrorCode.TOO_LARGE
            )  # no-echo-ok: closed code
    except Exception as error:
        raise _closed(
            error
        ) from None  # no-echo-ok: closed code and built-in backend name
    return data


def default_deadline(deadline: float | None) -> float:
    """``deadline``, or the default one of a reading phase."""
    if deadline is not None:
        return deadline
    return time.monotonic() + RESTORE_PHASE_SECONDS


def resolve_store(store: object, *, writing: bool = False) -> SnapshotStore:
    """The store that ``store`` names: an object, a built-in address or ``None``.

    ``None`` is the default snapshot folder. Only a writer creates a folder: a
    reader of one that does not exist gets ``NOT_FOUND``.
    """
    # Imported late: the built-in stores import this module.
    from traigent.snapshot.locator import local_store_path, open_store_from_locator

    if store is None:
        from traigent.utils.snapshot_default import default_snapshot_folder

        if writing:
            from traigent.snapshot.run_capture import open_default_store

            return open_default_store(None)
        store = str(default_snapshot_folder())
    if not isinstance(store, str):
        return require_store(store)
    folder = local_store_path(store)
    if not writing and folder is not None and not os.path.isdir(folder):
        raise SnapshotStoreError(
            SnapshotErrorCode.NOT_FOUND, backend="local"
        )  # no-echo-ok: closed code and fixed backend name
    return require_store(open_store_from_locator(store))


def validate_key(key: object) -> str:
    """Store keys are relative, ``..``-free, slash-separated names."""
    if (
        not isinstance(key, str)
        or len(key) > _MAX_KEY
        or _KEY_RE.fullmatch(key) is None
        or any(segment in (".", "..") for segment in key.split("/"))
    ):
        raise ValueError("invalid snapshot store key")
    return key


def require_secure_endpoint(
    url: str, *, allow_insecure_local: bool, backend: str
) -> None:
    """HTTPS for every remote endpoint; plain HTTP only for explicit loopback."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        raise SnapshotStoreError(
            SnapshotErrorCode.UNSAFE_DESTINATION, backend=backend
        ) from None
    if parts.scheme == _HTTPS and host:
        return
    if parts.scheme == _HTTP and allow_insecure_local and host in _LOCAL_HOSTS:
        return
    raise SnapshotStoreError(SnapshotErrorCode.UNSAFE_DESTINATION, backend=backend)


@dataclass(frozen=True)
class SnapshotRef:
    """A published snapshot: its ID, and the store's address if it has one."""

    manifest_digest: str
    locator: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class SnapshotVerification:
    """Two independent answers: is it intact, and is it complete.

    ``integrity``: ``ok | manifest_mismatch | part_missing | part_corrupt``.
    ``completeness``: ``complete | partial``, by the same rule as
    ``result.snapshot_status``; ``reasons`` holds its codes and ``unavailable``
    every unavailable part. ``problems`` lists ``(path, kind)`` for each missing
    or corrupt part.
    """

    manifest_digest: str
    integrity: str
    completeness: str
    unavailable: tuple[tuple[str, str], ...] = ()
    problems: tuple[tuple[str, str], ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.integrity == "ok"


def _hex(digest: str) -> str:
    return digest[len(DIGEST_PREFIX) :]


def blob_key(digest: str) -> str:
    return f"blobs/sha256/{_hex(digest)}"


def manifest_key(manifest_digest: str) -> str:
    return f"snapshots/{_hex(manifest_digest)}/manifest.json"


def _require_digest(value: str) -> str:
    if not is_valid_digest(value):
        raise ValueError("manifest digest must be sha256:<64 lowercase hex>")
    return value


def _locator_of(store: SnapshotStore, deadline: float) -> str | None:
    locator = getattr(store, "locator", None)
    if not callable(locator):
        return None
    try:
        # The snapshot is stored by now: a moment is left to ask for its address.
        address = call_within(locator, max(deadline, time.monotonic() + 1.0))
    except Exception:  # silent-ok: an address is optional
        return None
    return address if isinstance(address, str) else None


def publish_snapshot(
    store: SnapshotStore | str | None,
    snapshot: ExecutionSnapshot,
    *,
    deadline: float,
) -> SnapshotRef:
    """Write every part, then the manifest last. Republishing writes nothing new.

    ``store`` is a store object, a built-in address, or ``None`` for the default
    folder. ``deadline`` is a ``time.monotonic()`` value, for example
    ``time.monotonic() + CAPTURE_PHASE_SECONDS``.
    """
    store = resolve_store(store, writing=True)
    blobs: dict[str, tuple[str, bytes]] = {}
    for path, entry in snapshot.present_parts():
        data = snapshot.parts.get(path)
        if (
            data is None
            or len(data) != entry["size"]
            or digest_of(data) != entry["sha256"]
        ):
            raise SnapshotStoreError(SnapshotErrorCode.CORRUPT, part=path)
        blobs[entry["sha256"]] = (path, data)
    if len(snapshot.parts) != sum(1 for _ in snapshot.present_parts()):
        raise SnapshotStoreError(SnapshotErrorCode.CORRUPT, part="manifest")
    # What a restore would refuse is not stored in the first place.
    if len(snapshot.manifest_bytes) > MAX_MANIFEST_BYTES:
        raise SnapshotStoreError(
            SnapshotErrorCode.TOO_LARGE, part="manifest"
        )  # no-echo-ok: closed code and fixed part name
    _check_total_size(entry for _, entry in snapshot.present_parts())
    limit = store.max_object_bytes
    if limit is not None:
        for path, data in [*blobs.values(), ("manifest", snapshot.manifest_bytes)]:
            if len(data) > limit:
                raise SnapshotStoreError(SnapshotErrorCode.TOO_LARGE, part=path)
    for digest, (_, data) in sorted(blobs.items()):
        store_create(store, blob_key(digest), data, deadline=deadline)
    store_create(
        store,
        manifest_key(snapshot.manifest_digest),
        snapshot.manifest_bytes,
        deadline=deadline,
    )
    return SnapshotRef(snapshot.manifest_digest, _locator_of(store, deadline))


#: ``(key, max_bytes) -> bytes | None``: one store's reads under one deadline.
Reader = Callable[[str, int], "bytes | None"]


def _reader(store: SnapshotStore | str | None, deadline: float | None) -> Reader:
    opened, until = resolve_store(store), default_deadline(deadline)

    def read(key: str, max_bytes: int) -> bytes | None:
        return store_read(opened, key, max_bytes=max_bytes, deadline=until)

    return read


def _check_total_size(entries: Iterable[Mapping[str, Any]]) -> None:
    """Refuse a snapshot whose present parts declare more than may be held."""
    total = sum(e["size"] for e in entries if e.get("status") != "unavailable")
    if total > MAX_SNAPSHOT_TOTAL_BYTES:
        raise SnapshotStoreError(
            SnapshotErrorCode.TOO_LARGE, part="manifest"
        )  # no-echo-ok: closed code and fixed part name


def read_manifest(read: Reader, manifest_digest: str) -> bytes:
    """The stored manifest, not yet checked; ``NOT_FOUND`` when there is none."""
    data = read(manifest_key(_require_digest(manifest_digest)), MAX_MANIFEST_BYTES)
    if data is None:
        raise SnapshotStoreError(
            SnapshotErrorCode.NOT_FOUND, part="manifest"
        )  # no-echo-ok: closed code and fixed part name
    return data


def read_part(read: Reader, entry: Mapping[str, Any]) -> tuple[bytes | None, str]:
    """``(bytes, problem)`` of one present part; the problem is empty when intact."""
    try:
        blob = read(blob_key(entry["sha256"]), entry["size"])
    except SnapshotStoreError as error:
        if error.code is not SnapshotErrorCode.TOO_LARGE:
            raise
        return None, "part_corrupt"
    if blob is None:
        return None, "part_missing"
    if len(blob) != entry["size"] or digest_of(blob) != entry["sha256"]:
        return None, "part_corrupt"
    return blob, ""


def verify_snapshot(
    store: SnapshotStore | str | None,
    manifest_digest: str,
    *,
    deadline: float | None = None,
) -> SnapshotVerification:
    """Check the stored snapshot against ``manifest_digest``.

    A missing manifest raises ``NOT_FOUND`` and a malformed or unsupported one
    ``CORRUPT``; transport and auth failures raise, they never become
    "missing".
    """
    read = _reader(store, deadline)
    data = read_manifest(read, manifest_digest)
    if digest_of(data) != manifest_digest:
        return SnapshotVerification(manifest_digest, "manifest_mismatch", "partial")
    manifest = parse_manifest(data)
    _check_total_size(manifest["parts"].values())
    unavailable = tuple(
        (path, entry["reason"])
        for path, entry in sorted(manifest["parts"].items())
        if entry.get("status") == "unavailable"
    )
    problems: list[tuple[str, str]] = []
    held: dict[str, bytes] = {}
    # Parts may share one object: it is read once, and kept only for the rule.
    wanted = {
        (entry["sha256"], entry["size"])
        for path, entry in manifest["parts"].items()
        if path in REASON_PARTS and entry.get("status") != "unavailable"
    }
    seen: dict[tuple[str, int], tuple[bytes | None, str]] = {}
    for path, entry in sorted(manifest["parts"].items()):
        if entry.get("status") == "unavailable":
            continue
        key = (entry["sha256"], entry["size"])
        if key not in seen:
            blob, problem = read_part(read, entry)
            seen[key] = (blob if key in wanted else None, problem)
        blob, problem = seen[key]
        if problem:
            problems.append((path, problem))
        elif path in REASON_PARTS:
            held[path] = cast(bytes, blob)
    reasons = snapshot_reasons(manifest, held)
    # A part the rule reads that is not intact leaves completeness unproven.
    unread = any(path in REASON_PARTS for path, _ in problems)
    kinds = {kind for _, kind in problems}
    integrity = (
        "part_missing" if "part_missing" in kinds else "part_corrupt" if kinds else "ok"
    )
    return SnapshotVerification(
        manifest_digest,
        integrity,
        "partial" if unread else status_of(reasons),
        unavailable,
        tuple(problems),
        reasons,
    )


def load_checked_snapshot(
    read: Reader,
    manifest_digest: str,
    data: bytes,
    *,
    oversized: SnapshotErrorCode = SnapshotErrorCode.CORRUPT,
) -> LoadedSnapshot:
    """The snapshot of the manifest ``data``, every byte string validated.

    A stored part longer than its manifest says raises ``oversized``.
    """
    if digest_of(data) != manifest_digest:
        raise SnapshotStoreError(SnapshotErrorCode.CORRUPT, part="manifest")
    manifest = parse_manifest(data)
    parts: dict[str, bytes] = {}
    _check_total_size(manifest["parts"].values())
    for path, entry in sorted(manifest["parts"].items()):
        if entry.get("status") == "unavailable":
            continue
        try:
            blob = read(blob_key(entry["sha256"]), entry["size"])
        except SnapshotStoreError as error:
            if error.code is not SnapshotErrorCode.TOO_LARGE:
                raise
            raise SnapshotStoreError(
                oversized, part=path
            ) from None  # no-echo-ok: closed code and a checked part path
        if blob is None:
            raise SnapshotStoreError(SnapshotErrorCode.NOT_FOUND, part=path)
        if len(blob) != entry["size"] or digest_of(blob) != entry["sha256"]:
            raise SnapshotStoreError(SnapshotErrorCode.CORRUPT, part=path)
        parts[path] = blob
    return ExecutionSnapshot(data, parts)


def load_snapshot(
    store: SnapshotStore | str | None,
    manifest_digest: str,
    *,
    deadline: float | None = None,
) -> LoadedSnapshot:
    """Read a snapshot, validating every byte string before returning it."""
    read = _reader(store, deadline)
    data = read_manifest(read, manifest_digest)
    return load_checked_snapshot(read, manifest_digest, data)
