"""Secure path validation utilities for Traigent SDK.

This module provides utilities to prevent path traversal attacks and ensure
file operations stay within allowed directories.

Usage:
    from traigent.utils.secure_path import safe_open, validate_path, SafePath

    # Validate a path stays within allowed directory
    safe_path = validate_path(user_input, allowed_base="/app/data")

    # Use context manager for safe file operations
    with safe_open(filename, base_dir="/app/data", mode="r") as f:
        content = f.read()

    # Or use SafePath for path operations
    sp = SafePath("/app/data")
    resolved = sp.resolve(user_input)  # Raises if path escapes base_dir
"""

# Traceability: CONC-Security CONC-Quality-Security FUNC-SECURITY REQ-SEC-010

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from collections.abc import Sequence
from pathlib import Path, PureWindowsPath
from typing import IO, Any


class PathTraversalError(Exception):
    """Raised when a path traversal attack is detected."""


class SafePath:
    """Secure path resolver that prevents directory traversal attacks.

    This class ensures that resolved paths stay within a specified base directory,
    preventing path traversal attacks via sequences like '../' or symbolic links.

    Example:
        sp = SafePath("/app/data")
        safe = sp.resolve("../etc/passwd")  # Raises PathTraversalError
        safe = sp.resolve("subdir/file.txt")  # Returns /app/data/subdir/file.txt
    """

    def __init__(self, base_dir: str | Path) -> None:
        """Initialize SafePath with a base directory.

        Args:
            base_dir: The base directory that all paths must stay within.
                      Will be resolved to an absolute path.
        """
        self.base_dir = Path(base_dir).resolve()
        if self.base_dir.exists() and not self.base_dir.is_dir():
            raise ValueError(f"Base path is not a directory: {self.base_dir}")

    def resolve(self, path: str | Path) -> Path:
        """Safely resolve a path within the base directory.

        Args:
            path: The path to resolve (can be relative or absolute)

        Returns:
            Resolved absolute path that is guaranteed to be within base_dir

        Raises:
            PathTraversalError: If the resolved path escapes base_dir
        """
        return _resolve_path_in_base(path, self.base_dir)

    def is_safe(self, path: str | Path) -> bool:
        """Check if a path is safe (within base_dir) without raising.

        Args:
            path: The path to check

        Returns:
            True if path is safe, False otherwise
        """
        try:
            self.resolve(path)
            return True
        except PathTraversalError:
            return False


def _resolve_base_dir(base_dir: str | Path, must_exist: bool = True) -> Path:
    """Resolve and validate the base directory for safe file operations."""
    resolved = Path(base_dir).expanduser().resolve()
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"Base path is not a directory: {resolved}")
    elif must_exist:
        raise FileNotFoundError(f"Base directory does not exist: {resolved}")
    return resolved


def _resolve_path_in_base(
    path: str | Path,
    base_dir: Path,
    must_exist: bool = False,
) -> Path:
    """Resolve a target path and ensure it stays within the base directory."""
    target = Path(path)
    if not target.is_absolute():
        target = base_dir / target
    resolved = target.resolve()
    try:
        resolved.relative_to(base_dir)
    except ValueError as e:
        raise PathTraversalError(
            f"Path traversal detected: '{path}' resolves outside base directory"
        ) from e
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved}")
    return resolved


def validate_path(
    path: str | Path,
    allowed_base: str | Path,
    must_exist: bool = False,
) -> Path:
    """Validate that a path stays within an allowed base directory.

    Args:
        path: The path to validate
        allowed_base: The base directory the path must stay within
        must_exist: If True, also check that the path exists

    Returns:
        The resolved, validated path

    Raises:
        PathTraversalError: If path escapes allowed_base
        FileNotFoundError: If must_exist=True and path doesn't exist
    """
    sp = SafePath(allowed_base)
    resolved = sp.resolve(path)

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved}")

    return resolved


def resolve_path_components(
    allowed_base: str | Path,
    *components: str,
) -> Path:
    """Resolve single-name components beneath a non-symlinked directory root.

    Each component must be a single name, not a path. This
    rejects POSIX/Windows separators, traversal markers, absolute paths, and
    Windows drive-relative values such as ``C:outside`` before containment is
    checked against ``allowed_base``.
    """
    lexical_base = Path(allowed_base).expanduser()
    if lexical_base.is_symlink():
        raise PathTraversalError(f"Allowed base directory is a symlink: {allowed_base}")

    validated_components: list[str] = []
    for component in components:
        component_path = Path(component)
        windows_path = PureWindowsPath(component)
        if (
            not component
            or component in {".", ".."}
            or component_path.is_absolute()
            or windows_path.is_absolute()
            or bool(windows_path.drive)
            or "/" in component
            or "\\" in component
            or any(part in {".", ".."} for part in component_path.parts)
        ):
            raise PathTraversalError(
                f"Invalid path component: {component!r} is not an accepted name"
            )
        validated_components.append(component)

    resolved_base = lexical_base.resolve()
    return _resolve_path_in_base(
        resolved_base.joinpath(*validated_components),
        resolved_base,
    )


def safe_open(
    path: str | Path,
    base_dir: str | Path,
    mode: str = "r",
    **kwargs: Any,
) -> IO[Any]:
    """Safely open a file, ensuring it's within the allowed base directory.

    This is a drop-in replacement for open() that validates the path first.

    Args:
        path: Path to the file (relative to base_dir or absolute)
        base_dir: The base directory the file must be within
        mode: File open mode (same as builtin open())
        **kwargs: Additional arguments passed to open()

    Returns:
        File handle

    Raises:
        PathTraversalError: If path escapes base_dir
        Other exceptions from open() as normal
    """
    resolved_base = _resolve_base_dir(base_dir, must_exist=False)
    validated_path = _resolve_path_in_base(path, resolved_base)
    return open(validated_path, mode, **kwargs)  # nosec - path resolved within base_dir


def safe_read_text(
    path: str | Path,
    base_dir: str | Path,
    encoding: str = "utf-8",
) -> str:
    """Safely read text from a file within allowed base directory.

    Args:
        path: Path to the file
        base_dir: The base directory the file must be within
        encoding: Text encoding

    Returns:
        File contents as string

    Raises:
        PathTraversalError: If path escapes base_dir
    """
    resolved_base = _resolve_base_dir(base_dir, must_exist=False)
    validated_path = _resolve_path_in_base(path, resolved_base, must_exist=True)
    return validated_path.read_text(encoding=encoding)


def safe_read_bytes(
    path: str | Path,
    base_dir: str | Path,
) -> bytes:
    """Safely read bytes from a file within allowed base directory.

    Args:
        path: Path to the file
        base_dir: The base directory the file must be within

    Returns:
        File contents as bytes

    Raises:
        PathTraversalError: If path escapes base_dir
    """
    resolved_base = _resolve_base_dir(base_dir)
    validated_path = _resolve_path_in_base(path, resolved_base, must_exist=True)
    return validated_path.read_bytes()


def safe_write_text(
    path: str | Path,
    content: str,
    base_dir: str | Path,
    encoding: str = "utf-8",
) -> None:
    """Safely write text to a file within allowed base directory.

    Args:
        path: Path to the file
        content: Text content to write
        base_dir: The base directory the file must be within
        encoding: Text encoding

    Raises:
        PathTraversalError: If path escapes base_dir
    """
    safe_write_bytes(path, content.encode(encoding), base_dir)


def safe_write_bytes(
    path: str | Path,
    content: bytes,
    base_dir: str | Path,
) -> None:
    """Safely write bytes to a file within allowed base directory.

    Args:
        path: Path to the file
        content: Bytes content to write
        base_dir: The base directory the file must be within

    Raises:
        PathTraversalError: If path escapes base_dir
        OSError: If a symlink (or a hard-linked/non-regular target) is met
            while writing; the write never follows one.
    """
    resolved_base = _resolve_base_dir(base_dir)
    validated_path = _resolve_path_in_base(path, resolved_base)
    # ``resolved_base`` was resolved above; the write below walks every
    # component from it without following symlinks and creates missing parent
    # directories inside that same walk (``ensure_parents``), so a link swapped
    # in after the resolve step is refused and nothing is created outside.
    write_bytes_nofollow(
        validated_path,
        content,
        overwrite=True,
        root=resolved_base,
        mode=None,
        ensure_parents=True,
    )


# Owner-only: files written through the no-follow helpers can hold customer
# examples or evidence (CodeQL py/overly-permissive-file, confidentiality).
PRIVATE_FILE_MODE = 0o600


class ConfinementError(OSError):
    """A no-follow write was refused by the helper's own confinement checks."""


_CONFINEMENT_ERRNOS = frozenset(
    code
    for code in (
        errno.ELOOP,
        errno.ENOTDIR,
        errno.EEXIST,
        errno.ENXIO,
        errno.EMLINK,  # O_NOFOLLOW on a symlink (FreeBSD/macOS report EMLINK)
        getattr(errno, "EFTYPE", None),  # O_NOFOLLOW on a symlink (some BSDs)
    )
    if code is not None
)


def is_confinement_refusal(exc: OSError) -> bool:
    """True when ``exc`` is a symlink/escape/hardlink refusal, not an I/O fault."""
    return isinstance(exc, ConfinementError) or exc.errno in _CONFINEMENT_ERRNOS


def _open_after_lstat_checks(
    path: Path,
    root: Path,
    rel_parts: tuple[str, ...],
    flags: int,
    mode: int,
    ensure_parents: bool = False,
) -> int:
    """Reduced-guarantee open: refuse symlinked components, then a plain open.

    With ``ensure_parents`` a missing directory is created one level at a time
    right after its parent passed the ``lstat`` check. Without ``dir_fd`` this
    cannot close the check-then-create race; it is the documented fallback.
    """
    current = root
    for part in rel_parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ConfinementError(
                f"refusing to write through symlink: {current}"
            )  # no-echo-ok: path in the caller's local file system only
        if ensure_parents and not current.exists():
            current.mkdir()
            if current.is_symlink():
                raise ConfinementError(
                    f"refusing to write through symlink: {current}"
                )  # no-echo-ok: path in the caller's local file system only
    if path.is_symlink():
        raise ConfinementError(
            f"refusing to write through symlink: {path}"
        )  # no-echo-ok: path in the caller's local file system only
    return os.open(path, flags, mode)


def _nofollow_dir_walk_supported() -> bool:
    """True when the dir-fd walk can run: POSIX flags plus ``dir_fd`` for open, unlink AND mkdir."""
    return bool(
        getattr(os, "O_NOFOLLOW", 0)
        and getattr(os, "O_DIRECTORY", 0)
        and os.open in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.mkdir in os.supports_dir_fd
    )


def _verify_root_identity(info: os.stat_result, expected: tuple[int, int]) -> None:
    """Raise unless ``info`` is the directory identified by ``expected``.

    ``(st_dev, st_ino)`` alone can be satisfied by a replacement directory
    (inode numbers are reused after ``rmdir``), so the pinned root must also be
    owned by the current user (``st_uid == geteuid()``) and not group/world-
    writable - the same predicate the callers applied when they validated it.
    A mismatching identity is reported as "replaced after the check"; a root
    that is the right directory but fails the owner/mode requirement is
    reported as such, without claiming it was replaced.
    """
    if (info.st_dev, info.st_ino) != tuple(expected):
        raise ConfinementError(
            "the root directory is not the one that was validated "
            "(replaced after the check)"
        )
    geteuid = getattr(os, "geteuid", None)
    if geteuid is not None and (info.st_uid != geteuid() or info.st_mode & 0o022):
        raise ConfinementError(
            "the validated root directory is not owned by this user or is "
            "group/world-writable"
        )


def _open_parent_dir_nofollow(
    root: Path,
    rel_parts: tuple[str, ...],
    ensure_parents: bool = False,
    expected_root_id: tuple[int, int] | None = None,
) -> int:
    """Open the directory holding ``rel_parts[-1]`` without following a symlink.

    Walks from ``root`` one component at a time, each opened with
    ``O_NOFOLLOW | O_DIRECTORY`` relative to its parent's fd, and returns the
    last directory's fd (the caller closes it). A symlink at any level raises
    ``OSError``. With ``ensure_parents`` a missing directory is created with
    ``mkdir(name, dir_fd=<parent fd>)`` and then opened with the same flags, so
    creation is relative to the directory already held open and can never land
    outside ``root``.

    ``root`` itself is opened with ``O_NOFOLLOW`` too (callers pass a resolved
    path, so a link there means it was swapped in after the resolve). With
    ``expected_root_id`` (``(st_dev, st_ino)`` of the directory the caller
    validated) the opened root must be that very directory, else
    :class:`ConfinementError`.
    """
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, dir_flags)
    try:
        if expected_root_id is not None:
            _verify_root_identity(os.fstat(fd), expected_root_id)
        for part in rel_parts[:-1]:
            if ensure_parents:
                try:
                    os.mkdir(part, 0o777, dir_fd=fd)
                except FileExistsError:
                    pass
            next_fd = os.open(part, dir_flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
    except BaseException:
        os.close(fd)
        raise
    return fd


def write_bytes_nofollow(
    path: Path,
    data: bytes,
    *,
    overwrite: bool,
    root: Path | None = None,
    mode: int | None = PRIVATE_FILE_MODE,
    ensure_parents: bool = False,
    expected_root_id: tuple[int, int] | None = None,
) -> None:
    """Write ``data`` without ever following a symlink.

    ``root`` is the trusted workspace root (default: the resolved cwd) and
    ``path`` must lie under it. Where the platform has ``O_NOFOLLOW``,
    ``O_DIRECTORY`` and ``dir_fd`` support (POSIX), the path is walked from
    ``root`` one component at a time, each directory opened with
    ``O_NOFOLLOW`` relative to its parent's fd, and the final file opened
    relative to the last directory fd, so a symlink at ANY level (including
    one swapped in after an earlier check) is refused with ``OSError``.
    Without ``overwrite`` the final open is also ``O_EXCL``.

    Reduced guarantee (e.g. Windows, no ``O_NOFOLLOW``/``dir_fd``): ``lstat``
    checks of every component under ``root`` followed by a plain ``os.open``.
    That narrows but cannot close the check-then-open race.

    Parent directories must already exist (fails closed with ``OSError``)
    unless ``ensure_parents`` is set, which creates the missing ones inside the
    same walk (default permissions, umask applied).

    ``expected_root_id`` is the optional ``(st_dev, st_ino)`` of the root the
    caller already validated; when given, a root that is a different directory
    (swapped after that check) is refused with :class:`ConfinementError`. A
    pinned root must also be owned by the current user (``geteuid``) and not
    group/world-writable, else it is refused too (POSIX; not checked where
    ``geteuid`` is unavailable).
    """
    # mode=None: not a secret file; new files get the umask default (0o666 &
    # ~umask) and an existing file's permission bits are left alone.
    create_mode = 0o666 if mode is None else mode
    root = (root or Path.cwd()).resolve()
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError as exc:
        raise ConfinementError(
            f"path escapes the workspace root: {path}"
        ) from exc  # no-echo-ok: path in the caller's local file system only
    if not rel_parts:
        raise ConfinementError("refusing to write to the workspace root itself")
    if any(part in {"", ".", ".."} for part in rel_parts):
        # `relative_to` is lexical: `root/../x` would pass it and escape.
        raise ConfinementError(
            f"unsafe path components under the root: {path}"
        )  # no-echo-ok: path in the caller's local file system only

    no_follow = getattr(os, "O_NOFOLLOW", 0)
    # No O_TRUNC at open: truncating before the hardlink check below would
    # already have destroyed an outside file linked into the root.
    # O_NONBLOCK so a planted FIFO cannot hang the open; cleared below once the
    # target is known to be a regular file.
    non_block = getattr(os, "O_NONBLOCK", 0)
    flags = os.O_WRONLY | os.O_CREAT | no_follow | non_block
    flags |= getattr(os, "O_BINARY", 0)
    if not overwrite:
        flags |= os.O_EXCL

    if _nofollow_dir_walk_supported():
        fd = _open_parent_dir_nofollow(
            root, rel_parts, ensure_parents, expected_root_id
        )
        try:
            file_fd = os.open(rel_parts[-1], flags, create_mode, dir_fd=fd)
        finally:
            os.close(fd)
    else:
        if expected_root_id is not None:
            _verify_root_identity(os.stat(root), expected_root_id)
        file_fd = _open_after_lstat_checks(
            path, root, rel_parts, flags, create_mode, ensure_parents
        )
    try:
        info = os.fstat(file_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise ConfinementError(  # no-echo-ok: path in the caller's local file system only
                f"refusing to write to a non-regular or hard-linked file: {path}"
            )
        if non_block:
            os.set_blocking(file_fd, True)
        if mode is not None and hasattr(os, "fchmod"):
            # Tighten a pre-existing file too (os.open's mode applies on create).
            try:
                os.fchmod(file_fd, mode)
            except OSError:
                # Some mounts refuse chmod. Go on only if the file already
                # grants nothing beyond ``mode``.
                if stat.S_IMODE(info.st_mode) & ~mode:
                    raise
        os.ftruncate(file_fd, 0)
        handle = os.fdopen(file_fd, "wb")
    except BaseException:
        os.close(file_fd)
        raise
    with handle:
        handle.write(data)


def unlink_nofollow(path: Path, *, root: Path | None = None) -> None:
    """Remove ``path`` (a file) without following a symlink at any level.

    Same confinement and directory-fd walk as :func:`write_bytes_nofollow`;
    the final component is removed with ``unlink(name, dir_fd=...)`` so a
    directory swapped for a symlink after an earlier check cannot redirect the
    delete. A missing file is not an error. ``OSError`` means refused/failed.
    Reduced guarantee without ``dir_fd`` support: ``lstat`` checks, then a
    plain ``os.unlink``.
    """
    root = (root or Path.cwd()).resolve()
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError as exc:
        raise ConfinementError(
            f"path escapes the workspace root: {path}"
        ) from exc  # no-echo-ok: path in the caller's local file system only
    if not rel_parts or any(part in {"", ".", ".."} for part in rel_parts):
        raise ConfinementError(
            f"unsafe path components under the root: {path}"
        )  # no-echo-ok: path in the caller's local file system only

    try:
        if _nofollow_dir_walk_supported():
            fd = _open_parent_dir_nofollow(root, rel_parts)
            try:
                os.unlink(rel_parts[-1], dir_fd=fd)
            finally:
                os.close(fd)
        else:
            current = root
            for part in rel_parts[:-1]:
                current = current / part
                if current.is_symlink():
                    raise ConfinementError(  # no-echo-ok: path in the caller's local file system only
                        f"refusing to delete through symlink: {current}"
                    )
            os.unlink(path)
    except FileNotFoundError:
        return


def write_text_nofollow(
    path: Path,
    text: str,
    *,
    overwrite: bool,
    root: Path | None = None,
    mode: int | None = PRIVATE_FILE_MODE,
    ensure_parents: bool = False,
    expected_root_id: tuple[int, int] | None = None,
) -> None:
    """UTF-8 text variant of :func:`write_bytes_nofollow` (same guarantees)."""
    write_bytes_nofollow(
        path,
        text.encode("utf-8"),
        overwrite=overwrite,
        root=root,
        mode=mode,
        ensure_parents=ensure_parents,
        expected_root_id=expected_root_id,
    )


def replace_texts_nofollow(
    files: Sequence[tuple[Path, str]], *, root: Path | None = None
) -> None:
    """Write several owner-only text files of one directory, all or none.

    Every text is staged next to its target first, and a target that
    :func:`write_text_nofollow` would refuse (symlink, hard link, not a regular
    file, not readable and writable) is refused before anything is replaced, and
    a copy of its bytes is kept. The staged files are then renamed straight over
    the targets in the order given, so an existing target is never absent. A
    failure renames the copies back, last first, and stops at the first one it
    cannot restore, leaving that ``.old`` copy. A killed process can still leave
    the change half done.
    """
    root = (root or Path.cwd()).resolve()
    token = secrets.token_hex(8)
    staged = [p.parent / f".traigent-{token}-{i}.tmp" for i, (p, _) in enumerate(files)]
    saved = [temp.with_suffix(".old") for temp in staged]
    try:
        for temp, (_, text) in zip(staged, files, strict=True):
            write_text_nofollow(
                temp, text, overwrite=False, root=root, ensure_parents=True
            )
        parent = files[0][0].parent
        if any(path.parent != parent for path, _ in files):
            raise ValueError("the files must share one directory")
        fd = (
            _open_parent_dir_nofollow(root, files[0][0].relative_to(root).parts)
            if _nofollow_dir_walk_supported()
            else None
        )
        try:
            _swap_in(files, staged, saved, fd, root)
        finally:
            if fd is not None:
                os.close(fd)
    finally:
        for temp in staged:
            with contextlib.suppress(OSError):
                unlink_nofollow(temp, root=root)


def _swap_in(
    files: Sequence[tuple[Path, str]],
    staged: list[Path],
    saved: list[Path],
    fd: int | None,
    root: Path,
) -> None:
    """Rename ``staged`` over the targets of ``files``, undoing it on failure."""

    def name(path: Path) -> str:
        return str(path) if fd is None else path.name

    def move(source: Path, target: Path) -> None:
        os.replace(name(source), name(target), src_dir_fd=fd, dst_dir_fd=fd)

    present: list[bool] = []
    done: list[int] = []
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    try:
        for index, (path, _) in enumerate(files):
            if fd is None and path.is_symlink():
                raise ConfinementError(
                    f"refusing to write through symlink: {path}"
                )  # no-echo-ok: path in the caller's local file system only
            try:
                handle = os.open(name(path), flags, dir_fd=fd)
            except FileNotFoundError:
                present.append(False)
                continue
            with os.fdopen(handle, "rb") as current:
                info = os.fstat(current.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                    raise ConfinementError(  # no-echo-ok: path in the caller's local file system only
                        f"refusing to write to a non-regular or hard-linked file: {path}"
                    )
                data = current.read()
            present.append(True)
            write_bytes_nofollow(saved[index], data, overwrite=False, root=root)

        for index, (path, _) in enumerate(files):
            move(staged[index], path)
            done.append(index)
    except BaseException:
        with contextlib.suppress(OSError):
            while done:
                index = done[-1]
                if present[index]:
                    move(saved[index], files[index][0])
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(name(files[index][0]), dir_fd=fd)
                done.pop()
        # A target that could not be restored keeps its copy.
        for index, temp in enumerate(saved):
            if index not in done:
                with contextlib.suppress(OSError):
                    os.unlink(name(temp), dir_fd=fd)
        raise
    for temp in saved:
        with contextlib.suppress(OSError):
            os.unlink(name(temp), dir_fd=fd)


def sanitize_filename(filename: str, max_length: int = 255) -> str:
    """Sanitize a filename to remove dangerous characters.

    Removes or replaces characters that could be used for path traversal
    or cause issues on different filesystems.

    Args:
        filename: The filename to sanitize
        max_length: Maximum allowed length

    Returns:
        Sanitized filename safe for use in file operations
    """
    # Remove null bytes
    sanitized = filename.replace("\x00", "")

    # Remove path separators
    sanitized = sanitized.replace("/", "_").replace("\\", "_")

    # Remove other dangerous characters
    dangerous_chars = ["<", ">", ":", '"', "|", "?", "*"]
    for char in dangerous_chars:
        sanitized = sanitized.replace(char, "_")

    # Remove leading/trailing dots and spaces (Windows issues)
    sanitized = sanitized.strip(". ")

    # Handle empty result
    if not sanitized:
        sanitized = "unnamed"

    # Truncate to max length
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]

    return sanitized


# Sensitive system paths that should not be accessed via user-provided paths
_SENSITIVE_PATHS = frozenset(
    [
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/boot",
        "/root",
        "/var/log",
        "/var/run",
    ]
)


def validate_user_path(path: str | Path, for_write: bool = False) -> Path:
    """Validate a user-provided path for safe file operations.

    This function validates paths that come from user input (API parameters,
    config files, etc.) to prevent file inclusion attacks while still allowing
    users to specify legitimate paths.

    Args:
        path: The user-provided path to validate
        for_write: If True, also validates the path is suitable for writing

    Returns:
        Resolved, validated path

    Raises:
        PathTraversalError: If path contains null bytes or points to sensitive locations
        ValueError: If path is empty or invalid
    """
    if not path:
        raise ValueError("Path cannot be empty")

    path_str = str(path)

    # Check for null bytes (could be used to bypass checks)
    if "\x00" in path_str:
        raise PathTraversalError("Path contains null bytes")

    # Resolve to absolute path (handles .., symlinks, etc.)
    resolved = Path(path).expanduser().resolve()

    # Check if path starts with any sensitive system directory
    resolved_str = str(resolved)
    for sensitive in _SENSITIVE_PATHS:
        if resolved_str == sensitive or resolved_str.startswith(sensitive + "/"):
            raise PathTraversalError(
                f"Access to sensitive system path denied: {sensitive}"
            )

    # For write operations, ensure parent directory is writable
    if for_write:
        parent = resolved.parent
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"Parent path is not a directory: {parent}")

    return resolved
