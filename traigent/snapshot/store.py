"""The snapshot store contract, publish/verify/load, and the ArtifactStore adapter.

A store is a dumb, atomic, create-if-absent key/value surface. It verifies
nothing about digests: the caller passes bytes and the store only guarantees
"first writer wins; a second writer with different bytes gets CONFLICT".
Layout (relative to the store's own prefix)::

    blobs/sha256/<hex>              one object per distinct part
    snapshots/<hex>/manifest.json   written last, after every blob
    idem/<sha256(idempotency key)>  key -> manifest digest record
"""

from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, cast, runtime_checkable
from urllib.parse import urlsplit

from traigent.snapshot.completeness import REASON_PARTS, snapshot_reasons, status_of
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.manifest import (
    DIGEST_PREFIX,
    ExecutionSnapshot,
    LoadedSnapshot,
    digest_of,
    is_valid_digest,
    parse_manifest,
)

__all__ = [
    "CreateResult",
    "CappedReadStore",
    "SnapshotArtifactStore",
    "SnapshotRef",
    "SnapshotStore",
    "SnapshotVerification",
    "load_snapshot",
    "publish_snapshot",
    "require_secure_endpoint",
    "validate_key",
    "verify_snapshot",
]

_KEY_RE = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_MAX_KEY = 512
# Reads are capped by the store's own size policy, not the generic response cap:
# a part the store accepted on write must stay readable. ``MAX_STORE_READ_BYTES``
# is the ceiling (S3's single-PutObject limit); a manifest or idempotency record
# is small by construction and gets a fixed cap.
MAX_STORE_READ_BYTES = 5 * 1024**3
MAX_MANIFEST_READ_BYTES = 16 * 1024**2
# Total declared part size one snapshot may carry. ``load_snapshot`` returns every
# part in memory, so each part being individually bounded is not enough: this
# bounds the sum (checked from the manifest before any blob is read, and on publish).
MAX_SNAPSHOT_TOTAL_BYTES = MAX_STORE_READ_BYTES
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_HTTPS = "https"
_HTTP = "http"


class CreateResult(StrEnum):
    CREATED = "created"
    EXISTED_IDENTICAL = "existed_identical"


@runtime_checkable
class SnapshotStore(Protocol):
    """Atomic create-if-absent byte store. Implementations never log bytes."""

    @property
    def max_object_bytes(self) -> int | None:
        """Largest object the backend accepts, or ``None`` for no policy cap."""

    def create_if_absent(self, key: str, data: bytes) -> CreateResult:
        """Store ``data`` at ``key`` atomically unless ``key`` exists.

        If the key exists with identical bytes return ``EXISTED_IDENTICAL``;
        with different bytes raise ``SnapshotStoreError(CONFLICT)``.
        """

    def read(self, key: str) -> bytes | None:
        """The bytes at ``key``; ``None`` ONLY for a definite not-found.

        Authentication and transport failures raise ``SnapshotStoreError``. A
        store that also accepts ``max_bytes`` (see :class:`CappedReadStore`)
        is read within each part's declared size.
        """

    def locator(self) -> str:
        """A credential-free, query-free destination string."""


class CappedReadStore(SnapshotStore, Protocol):
    """A store whose ``read`` accepts a keyword ``max_bytes`` cap (optional extension).

    An object larger than ``max_bytes`` (default: the store's own ceiling)
    raises ``SnapshotStoreError(TOO_LARGE)``. ``verify_snapshot`` and
    ``load_snapshot`` pass each part's declared size; a store without this
    keyword keeps its own policy and is called as ``read(key)``.
    """

    def read(self, key: str, *, max_bytes: int | None = None) -> bytes | None: ...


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
    manifest_digest: str
    locator: str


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


def publish_snapshot(store: SnapshotStore, snapshot: ExecutionSnapshot) -> SnapshotRef:
    """Write every part, then the manifest last. Republishing writes nothing new."""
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
    if len(snapshot.manifest_bytes) > MAX_MANIFEST_READ_BYTES:
        # a manifest this size could never be read back
        raise SnapshotStoreError(
            SnapshotErrorCode.TOO_LARGE, part="manifest"
        )  # no-echo-ok: closed error code and fixed part name
    _check_total_size(
        sum(entry["size"] for _, entry in snapshot.present_parts()), "manifest"
    )
    limit = store.max_object_bytes
    if limit is not None:
        for path, data in [*blobs.values(), ("manifest", snapshot.manifest_bytes)]:
            if len(data) > limit:
                raise SnapshotStoreError(SnapshotErrorCode.TOO_LARGE, part=path)
    for digest, (_, data) in sorted(blobs.items()):
        store.create_if_absent(blob_key(digest), data)
    store.create_if_absent(
        manifest_key(snapshot.manifest_digest), snapshot.manifest_bytes
    )
    return SnapshotRef(snapshot.manifest_digest, store.locator())


def _check_total_size(total: int, part: str) -> None:
    if total > MAX_SNAPSHOT_TOTAL_BYTES:
        raise SnapshotStoreError(
            SnapshotErrorCode.TOO_LARGE, part=part
        )  # no-echo-ok: closed error code and fixed part name


def _accepts_max_bytes(read: Callable[..., Any]) -> bool:
    """True only when ``read`` explicitly names a ``max_bytes`` parameter.

    ``**kwargs`` readers and ``functools.wraps``/``(*a, **k)`` decorated reads
    (retry, logging, tracing wrappers) are called as ``read(key)``: forwarding
    an unknown keyword would break a legacy ``read(key)`` behind them.
    """
    try:
        params = inspect.signature(read, follow_wrapped=False).parameters
    except (TypeError, ValueError):
        return False
    param = params.get("max_bytes")
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def read_capped(store: SnapshotStore, key: str, max_bytes: int) -> bytes | None:
    """``store.read`` bounded to ``max_bytes`` (a store without the keyword keeps its own)."""
    if _accepts_max_bytes(store.read):
        return cast(CappedReadStore, store).read(key, max_bytes=max_bytes)
    return store.read(key)


def _read_part(store: SnapshotStore, path: str, entry: dict[str, Any]) -> bytes | None:
    """Read one part within its declared size.

    A stored blob longer than its declared size is a corrupt part (the same
    answer every backend gives for a tampered blob), not a transport failure.
    """
    try:
        return read_capped(store, blob_key(entry["sha256"]), entry["size"])
    except SnapshotStoreError as error:
        if error.code is SnapshotErrorCode.TOO_LARGE:
            raise SnapshotStoreError(
                SnapshotErrorCode.CORRUPT, part=path
            ) from None  # no-echo-ok: closed error code and snapshot part path, no content
        raise


def _read_manifest(store: SnapshotStore, manifest_digest: str) -> bytes | None:
    return read_capped(
        store,
        manifest_key(_require_digest(manifest_digest)),
        MAX_MANIFEST_READ_BYTES,
    )


def verify_snapshot(store: SnapshotStore, manifest_digest: str) -> SnapshotVerification:
    """Check the stored snapshot against ``manifest_digest``.

    A missing manifest raises ``NOT_FOUND`` and a malformed or unsupported one
    ``CORRUPT``; transport and auth failures raise, they never become
    "missing".
    """
    data = _read_manifest(store, manifest_digest)
    if data is None:
        raise SnapshotStoreError(SnapshotErrorCode.NOT_FOUND, part="manifest")
    if digest_of(data) != manifest_digest:
        return SnapshotVerification(manifest_digest, "manifest_mismatch", "partial")
    manifest = parse_manifest(data)
    _check_total_size(
        sum(
            entry["size"]
            for entry in manifest["parts"].values()
            if entry.get("status") != "unavailable"
        ),
        "manifest",
    )
    unavailable = tuple(
        (path, entry["reason"])
        for path, entry in sorted(manifest["parts"].items())
        if entry.get("status") == "unavailable"
    )
    problems: list[tuple[str, str]] = []
    outcome: dict[tuple[str, int], str | None] = {}  # one read per (sha, size)
    read: dict[str, bytes] = {}
    reason_keys = {
        (entry["sha256"], entry["size"])
        for path, entry in manifest["parts"].items()
        if path in REASON_PARTS and entry.get("status") != "unavailable"
    }
    reason_blobs: dict[tuple[str, int], bytes] = {}
    for path, entry in sorted(manifest["parts"].items()):
        if entry.get("status") == "unavailable":
            continue
        sha = entry["sha256"]
        key = (sha, entry["size"])
        if key not in outcome:
            try:
                blob = _read_part(store, path, entry)
            except SnapshotStoreError as error:
                if error.code is not SnapshotErrorCode.CORRUPT:
                    raise
                outcome[key] = "part_corrupt"
            else:
                if blob is None:
                    outcome[key] = "part_missing"
                elif len(blob) != entry["size"] or digest_of(blob) != sha:
                    outcome[key] = "part_corrupt"
                else:
                    outcome[key] = None
                    if key in reason_keys:
                        reason_blobs[key] = blob
        kind = outcome[key]
        if kind is not None:
            problems.append((path, kind))
        elif path in REASON_PARTS:
            read[path] = reason_blobs[key]
    reasons = snapshot_reasons(manifest, read)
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


def load_snapshot(store: SnapshotStore, manifest_digest: str) -> LoadedSnapshot:
    """Read a snapshot, validating every byte string before returning it."""
    data = _read_manifest(store, manifest_digest)
    if data is None:
        raise SnapshotStoreError(SnapshotErrorCode.NOT_FOUND, part="manifest")
    if digest_of(data) != manifest_digest:
        raise SnapshotStoreError(SnapshotErrorCode.CORRUPT, part="manifest")
    manifest = parse_manifest(data)
    parts: dict[str, bytes] = {}
    _check_total_size(
        sum(
            entry["size"]
            for entry in manifest["parts"].values()
            if entry.get("status") != "unavailable"
        ),
        "manifest",
    )
    for path, entry in sorted(manifest["parts"].items()):
        if entry.get("status") == "unavailable":
            continue
        blob = _read_part(store, path, entry)
        if blob is None:
            raise SnapshotStoreError(SnapshotErrorCode.NOT_FOUND, part=path)
        if len(blob) != entry["size"] or digest_of(blob) != entry["sha256"]:
            raise SnapshotStoreError(SnapshotErrorCode.CORRUPT, part=path)
        parts[path] = blob
    return ExecutionSnapshot(data, parts)


class SnapshotArtifactStore:
    """Adapts a :class:`SnapshotStore` to ``connectors.ports.ArtifactStore``.

    ``put(snapshot, idem_key)`` is idempotent per key: the same key with the
    same snapshot returns the same ref; the same key with a different snapshot
    raises ``CONFLICT``. The key -> digest record is itself create-if-absent.
    """

    def __init__(self, store: SnapshotStore) -> None:
        self._store = store

    def __repr__(self) -> str:
        return f"SnapshotArtifactStore({self._store.locator()})"

    @staticmethod
    def _idem_key(idem_key: str) -> str:
        if not isinstance(idem_key, str) or not idem_key:
            raise ValueError("idem_key must be a non-empty string")
        return "idem/" + hashlib.sha256(idem_key.encode("utf-8")).hexdigest()

    def put(self, artifact: ExecutionSnapshot, idem_key: str) -> SnapshotRef:
        record_key = self._idem_key(idem_key)
        record = artifact.manifest_digest.encode("ascii")
        existing = read_capped(self._store, record_key, MAX_MANIFEST_READ_BYTES)
        if existing is not None and existing != record:
            raise SnapshotStoreError(SnapshotErrorCode.CONFLICT, part="idem")
        ref = publish_snapshot(self._store, artifact)
        self._store.create_if_absent(record_key, record)
        return ref

    def get(self, version_ref: SnapshotRef) -> LoadedSnapshot:
        return load_snapshot(self._store, version_ref.manifest_digest)
