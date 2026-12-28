"""Owner-only file and directory creation for private run data.

Saved results, run logs and sessions hold raw dataset rows, prompts and model
outputs. Files created with the process umask are world-readable (0644) under
a common ``umask 022``; these helpers create them owner-only instead.

Modes are best effort on platforms that do not honour POSIX permissions
(Windows): a failure to apply a mode there never fails the write.
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from typing import IO, Any

logger = logging.getLogger(__name__)

PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_BINARY = getattr(os, "O_BINARY", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _flags_for(mode: str) -> int:
    # No O_TRUNC here: truncation happens only after the opened object has been
    # checked (a hard-linked outside file must not be emptied by the open).
    kind = mode.replace("b", "").replace("t", "")
    if kind == "w":
        return os.O_WRONLY | os.O_CREAT
    if kind == "x":
        return os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if kind == "a":
        return os.O_WRONLY | os.O_CREAT | os.O_APPEND
    raise ValueError(
        f"open_private supports modes w, x and a only, got {mode!r}"
    )  # no-echo-ok: file open mode written by our own callers


def open_private(path: str | Path, mode: str = "w", **kwargs: Any) -> IO[Any]:
    """Open ``path`` for writing, creating it ``0600`` (never via the umask).

    The opened object must be a regular file with a single link: a FIFO or
    device, or a file hard-linked from elsewhere, is refused (``OSError``)
    before anything is truncated, blocked on, or chmod-ed. An existing regular
    file is tightened to ``0600`` too: callers only pass files the SDK itself
    owns (run logs, staged temp files), never a user-chosen path. The final
    path component is not followed if it is a symlink where the platform
    supports it (best effort on Windows, as is the mode).

    ``path`` must already be validated by the caller immediately before this
    call. A symlink swapped into a *parent* directory between that validation
    and the open is not defended here (a directory-fd walk is a follow-up).
    """
    flags = _flags_for(mode) | _NOFOLLOW | _BINARY | _NONBLOCK
    truncate = mode.replace("b", "").replace("t", "") == "w"

    def _opener(opener_path: str, _open_flags: int) -> int:
        fd = os.open(opener_path, flags, PRIVATE_FILE_MODE)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OSError(
                    f"Refusing to write to a non-regular file: {path}"
                )  # no-echo-ok: local path of the file that could not be written
            if info.st_nlink > 1:
                raise OSError(  # no-echo-ok: local path of the file the user needs to repair
                    f"Refusing to write to a hard-linked file: {path} "
                    "(copy the file to break the hard link, or remove it)"
                )
            if _NONBLOCK:  # only undo what we set; set_blocking fails on Windows files
                os.set_blocking(fd, True)
            if hasattr(os, "fchmod"):
                try:
                    os.fchmod(fd, PRIVATE_FILE_MODE)  # defeat a lax umask
                except OSError as exc:  # not our file, or the filesystem refuses chmod
                    logger.debug(
                        "Could not set mode 0600 on %s: %s", path, exc
                    )  # no-echo-ok: local path of an SDK file and OS chmod error only
            if truncate:
                os.ftruncate(fd, 0)
        except BaseException:
            os.close(fd)
            raise
        return fd

    # The builtin open rejects a bad mode string or unknown keyword before the
    # opener runs; an invalid encoding or newline fails after the file has been
    # opened (as with builtin open), and open then closes the raw file itself,
    # so no descriptor leaks and the original error is kept.
    return open(os.fspath(path), mode, opener=_opener, **kwargs)  # noqa: SIM115


def mkdir_private(path: str | Path, *, parents: bool = True) -> Path:
    """Create ``path`` (and parents) with the leaf ``0700`` when it is new.

    An already-existing directory keeps its mode: it may be user-chosen or
    shared on purpose, and tightening it could lock the user out.
    """
    target = Path(path)
    existed = target.is_dir()
    target.mkdir(mode=PRIVATE_DIR_MODE, parents=parents, exist_ok=True)
    if not existed and hasattr(os, "chmod"):
        try:
            # mkdir(mode) is masked by umask: only an unusual one leaves a wrong mode.
            if stat.S_IMODE(target.stat().st_mode) != PRIVATE_DIR_MODE:
                os.chmod(target, PRIVATE_DIR_MODE)
        except OSError:
            pass
    return target
