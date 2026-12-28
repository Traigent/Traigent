"""Local-directory snapshot store (atomic, no-clobber)."""

from __future__ import annotations

import errno
import os
import uuid
from pathlib import Path

from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.store import MAX_STORE_READ_BYTES, CreateResult, validate_key

__all__ = ["LocalDirStore"]

_BACKEND = "local"
_UNSUPPORTED_LINK_ERRNOS = frozenset(
    {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV}
)


def _error(code: SnapshotErrorCode) -> SnapshotStoreError:
    return SnapshotStoreError(code, backend=_BACKEND)


def _private_mkdir(directory: Path) -> None:
    """Create ``directory`` and any missing parents, each private to the user."""
    if directory.is_dir():
        return
    _private_mkdir(directory.parent)
    directory.mkdir(exist_ok=True, mode=0o700)


def _fsync_dir(directory: Path) -> None:
    if os.name == "nt":  # Windows cannot open a directory to flush it
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class LocalDirStore:
    """Stores objects as files under ``root``.

    Each object is written to ``<dir>/.tmp-<uuid>``, fsynced, then hard-linked
    to its final name (``os.link`` never replaces an existing file), the temp
    name is unlinked and the directory fsynced. The final name therefore only
    ever holds complete bytes, and a concurrent writer cannot clobber it.
    """

    max_object_bytes: int | None = None

    def __init__(self, root: str | os.PathLike[str]) -> None:
        try:
            Path(root).mkdir(parents=True, exist_ok=True, mode=0o700)
            self._root = Path(root).resolve()
        except OSError:
            raise _error(SnapshotErrorCode.BACKEND_UNAVAILABLE) from None

    def __repr__(self) -> str:
        return self.locator()

    def locator(self) -> str:
        # A name with "?" or "#" cannot be a URL-form locator, so it is emitted as the
        # plain absolute path, which the opener takes literally (no decoding).
        root = str(self._root)
        if "?" in root or "#" in root:
            return root
        return f"file://{root}"

    def _path(self, key: str) -> Path:
        validate_key(key)
        path = (self._root / key).resolve()
        if not path.is_relative_to(self._root):
            raise _error(SnapshotErrorCode.UNSAFE_DESTINATION)
        return path

    def read(self, key: str, *, max_bytes: int | None = None) -> bytes | None:
        path = self._path(key)
        limit = (
            MAX_STORE_READ_BYTES
            if max_bytes is None
            else min(max_bytes, MAX_STORE_READ_BYTES)
        )
        data = bytearray()
        try:
            with path.open("rb") as handle:
                # In chunks: ``read(n)`` allocates ``n`` bytes before reading.
                while len(data) <= limit:
                    chunk = handle.read(min(1024**2, limit + 1 - len(data)))
                    if not chunk:
                        break
                    data += chunk
            if len(data) > limit:
                raise _error(
                    SnapshotErrorCode.TOO_LARGE
                )  # no-echo-ok: closed error code only
            return bytes(data)
        except SnapshotStoreError:
            raise
        except (FileNotFoundError, NotADirectoryError):
            return None
        except PermissionError:
            raise _error(SnapshotErrorCode.AUTH) from None
        except OSError:
            raise _error(SnapshotErrorCode.BACKEND_UNAVAILABLE) from None

    def create_if_absent(self, key: str, data: bytes) -> CreateResult:
        dest = self._path(key)
        try:
            # mkdir(parents=True) would give the parents the umask's mode.
            _private_mkdir(dest.parent)
            return self._create(dest, bytes(data))
        except SnapshotStoreError:
            raise
        except PermissionError:
            raise _error(SnapshotErrorCode.AUTH) from None
        except OSError:
            raise _error(SnapshotErrorCode.BACKEND_UNAVAILABLE) from None

    def _compare(self, dest: Path, data: bytes) -> CreateResult:
        if dest.read_bytes() == data:
            return CreateResult.EXISTED_IDENTICAL
        raise _error(SnapshotErrorCode.CONFLICT) from None  # no-echo-ok: fixed code

    def _create(self, dest: Path, data: bytes) -> CreateResult:
        try:
            # An object already there needs no write, so no flush to disk.
            return self._compare(dest, data)
        except FileNotFoundError:
            pass
        tmp = dest.parent / f".tmp-{uuid.uuid4().hex}"
        # O_BINARY: the bytes must never get Windows newline translation.
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp, dest)
            except FileExistsError:  # another writer was first
                return self._compare(dest, data)
            except OSError as error:
                if error.errno in _UNSUPPORTED_LINK_ERRNOS:
                    raise _error(SnapshotErrorCode.UNSUPPORTED_BACKEND) from None
                raise
            return CreateResult.CREATED
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            _fsync_dir(dest.parent)
