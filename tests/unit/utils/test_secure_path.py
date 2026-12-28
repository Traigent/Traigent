from __future__ import annotations

import errno
from pathlib import Path

import pytest

from traigent.utils.secure_path import (
    PathTraversalError,
    SafePath,
    is_confinement_refusal,
    resolve_path_components,
    safe_write_bytes,
    safe_write_text,
    unlink_nofollow,
    validate_path,
    write_bytes_nofollow,
)


def test_safe_path_resolves_relative_path_inside_base(tmp_path: Path) -> None:
    resolver = SafePath(tmp_path)

    assert resolver.resolve("nested/file.txt") == tmp_path / "nested" / "file.txt"


def test_safe_path_rejects_relative_escape(tmp_path: Path) -> None:
    resolver = SafePath(tmp_path)

    with pytest.raises(PathTraversalError):
        resolver.resolve("../outside.txt")


def test_safe_path_allows_absolute_path_inside_base(tmp_path: Path) -> None:
    child = tmp_path / "child.txt"

    assert SafePath(tmp_path).resolve(child) == child


def test_validate_path_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir()
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathTraversalError):
        validate_path(link / "secret.txt", tmp_path)


def test_resolve_path_components_builds_contained_path(tmp_path: Path) -> None:
    assert resolve_path_components(tmp_path, "experiment", "runs", "run_001") == (
        tmp_path / "experiment" / "runs" / "run_001"
    )


@pytest.mark.parametrize(
    "component",
    ["", ".", "..", "../outside", "/tmp/outside", "C:outside", "nested/name"],
)
def test_resolve_path_components_rejects_nonportable_names(
    tmp_path: Path, component: str
) -> None:
    with pytest.raises(PathTraversalError):
        resolve_path_components(tmp_path, component)


def test_resolve_path_components_rejects_symlinked_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real-root"
    real_root.mkdir()
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(PathTraversalError):
        resolve_path_components(linked_root, "child")


def test_is_confinement_refusal_covers_bsd_nofollow_errnos() -> None:
    assert is_confinement_refusal(OSError(errno.EMLINK, "too many links"))
    assert is_confinement_refusal(OSError(errno.ELOOP, "loop"))
    assert not is_confinement_refusal(OSError(errno.ENOSPC, "no space"))


def test_safe_write_text_and_bytes_roundtrip_with_umask_mode(tmp_path: Path) -> None:
    import os

    old = os.umask(0o022)
    try:
        safe_write_text("sub/a.txt", "hi", tmp_path)
        safe_write_bytes("sub/b.bin", b"\x00\x01", tmp_path)
    finally:
        os.umask(old)

    assert (tmp_path / "sub" / "a.txt").read_text(encoding="utf-8") == "hi"
    assert (tmp_path / "sub" / "b.bin").read_bytes() == b"\x00\x01"
    assert (tmp_path / "sub" / "a.txt").stat().st_mode & 0o777 == 0o644


def test_safe_write_follows_in_base_symlink_but_not_a_swapped_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve-then-write race: a link planted after validation is refused."""
    from traigent.utils import secure_path

    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir()
    real = secure_path._resolve_path_in_base

    def _resolve_then_plant(path, base_dir, must_exist=False):
        resolved = real(path, base_dir, must_exist)
        resolved.symlink_to(outside)
        return resolved

    monkeypatch.setattr(secure_path, "_resolve_path_in_base", _resolve_then_plant)

    with pytest.raises(OSError):
        safe_write_text("f.txt", "pwned", base)

    assert outside.read_text(encoding="utf-8") == "keep"


def test_dir_fd_fast_path_requires_both_open_and_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from traigent.utils import secure_path

    assert secure_path._nofollow_dir_walk_supported() is True
    monkeypatch.setattr(os, "supports_dir_fd", {os.open})
    assert secure_path._nofollow_dir_walk_supported() is False
    monkeypatch.setattr(os, "supports_dir_fd", {os.unlink})
    assert secure_path._nofollow_dir_walk_supported() is False

    # Reduced path still refuses a symlinked component and still writes.
    monkeypatch.setattr(os, "supports_dir_fd", set())
    write_bytes_nofollow(tmp_path / "f", b"x", overwrite=True, root=tmp_path)
    assert (tmp_path / "f").read_bytes() == b"x"
    unlink_nofollow(tmp_path / "f", root=tmp_path)
    assert not (tmp_path / "f").exists()


def test_safe_write_creates_missing_parents_inside_base(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()

    safe_write_text("a/b/f.txt", "hi", base)

    assert (base / "a" / "b" / "f.txt").read_text(encoding="utf-8") == "hi"


def test_safe_write_swapped_parent_creates_no_directory_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent swapped to a symlink after validation must not make mkdir run outside."""
    from traigent.utils import secure_path

    outside = tmp_path / "outside"
    outside.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    real = secure_path._resolve_path_in_base

    def _resolve_then_swap(path, base_dir, must_exist=False):
        resolved = real(path, base_dir, must_exist)
        (base_dir / "x").symlink_to(outside)
        return resolved

    monkeypatch.setattr(secure_path, "_resolve_path_in_base", _resolve_then_swap)

    with pytest.raises(OSError):
        safe_write_text("x/y/f.txt", "pwned", base)

    assert list(outside.iterdir()) == []


def test_write_bytes_nofollow_ensure_parents_reduced_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.setattr(os, "supports_dir_fd", set())
    write_bytes_nofollow(
        tmp_path / "p" / "q" / "f",
        b"x",
        overwrite=True,
        root=tmp_path,
        ensure_parents=True,
    )
    assert (tmp_path / "p" / "q" / "f").read_bytes() == b"x"
    with pytest.raises(OSError):
        write_bytes_nofollow(tmp_path / "r" / "f", b"x", overwrite=True, root=tmp_path)


def test_write_bytes_nofollow_expected_root_id(tmp_path: Path) -> None:
    import os

    from traigent.utils.secure_path import write_bytes_nofollow

    root = (tmp_path / "root").resolve()
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    info = os.stat(root)
    write_bytes_nofollow(
        root / "ok.bin",
        b"x",
        overwrite=True,
        root=root,
        expected_root_id=(info.st_dev, info.st_ino),
    )
    assert (root / "ok.bin").read_bytes() == b"x"
    with pytest.raises(OSError):
        write_bytes_nofollow(
            root / "bad.bin",
            b"x",
            overwrite=True,
            root=root,
            expected_root_id=(info.st_dev, info.st_ino + 1),
        )
    assert not (root / "bad.bin").exists()


def test_write_bytes_nofollow_refuses_symlinked_root(tmp_path: Path) -> None:
    from traigent.utils.secure_path import write_bytes_nofollow

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    # root is normally resolved by the caller; a link swapped in after that
    # must not be followed by the no-follow walk.
    from unittest import mock

    with mock.patch.object(Path, "resolve", lambda self, *a, **k: self):
        with pytest.raises(OSError):
            write_bytes_nofollow(link / "f.bin", b"x", overwrite=True, root=link)
    assert list(real.iterdir()) == []


@pytest.mark.parametrize("dir_fd_walk", [True, False])
@pytest.mark.parametrize("variant", ["group_writable", "world_writable", "other_owner"])
def test_pinned_root_must_stay_private_to_this_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str, dir_fd_walk: bool
) -> None:
    """An rmdir+mkdir replacement can reuse the pinned inode; it must still be
    owner-only and ours to be accepted."""
    import os
    from types import SimpleNamespace

    from traigent.utils import secure_path
    from traigent.utils.secure_path import ConfinementError, write_bytes_nofollow

    if not hasattr(os, "geteuid"):
        pytest.skip("POSIX ownership checks only")
    root = (tmp_path / "root").resolve()
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    real = os.stat(root)
    pin = (real.st_dev, real.st_ino)
    if variant == "group_writable":
        root.chmod(0o770)
    elif variant == "world_writable":
        root.chmod(0o707)
    else:
        real_fstat, real_stat = os.fstat, os.stat

        def other(info):
            return SimpleNamespace(
                st_dev=info.st_dev,
                st_ino=info.st_ino,
                st_mode=info.st_mode,
                st_uid=os.geteuid() + 1,
                st_nlink=info.st_nlink,
                st_size=info.st_size,
            )

        monkeypatch.setattr(os, "fstat", lambda fd: other(real_fstat(fd)))
        monkeypatch.setattr(os, "stat", lambda p, *a, **k: other(real_stat(p, *a, **k)))
    if not dir_fd_walk:
        monkeypatch.setattr(secure_path, "_nofollow_dir_walk_supported", lambda: False)
    with pytest.raises(ConfinementError) as excinfo:
        write_bytes_nofollow(
            root / "f.bin", b"x", overwrite=True, root=root, expected_root_id=pin
        )
    message = str(excinfo.value)
    assert "not owned by this user or is group/world-writable" in message
    assert "replaced" not in message
    root.chmod(0o700)
    assert not (root / "f.bin").exists()


@pytest.mark.parametrize("dir_fd_walk", [True, False])
def test_pinned_root_identity_mismatch_says_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dir_fd_walk: bool
) -> None:
    import os

    from traigent.utils import secure_path
    from traigent.utils.secure_path import ConfinementError, write_bytes_nofollow

    root = (tmp_path / "root").resolve()
    root.mkdir(mode=0o700)
    info = os.stat(root)
    if not dir_fd_walk:
        monkeypatch.setattr(secure_path, "_nofollow_dir_walk_supported", lambda: False)
    with pytest.raises(ConfinementError, match="replaced after the check") as excinfo:
        write_bytes_nofollow(
            root / "f.bin",
            b"x",
            overwrite=True,
            root=root,
            expected_root_id=(info.st_dev, info.st_ino + 1),
        )
    assert "owned by this user" not in str(excinfo.value)


def test_dir_walk_requires_mkdir_dir_fd(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from traigent.utils import secure_path

    if os.mkdir not in os.supports_dir_fd:
        pytest.skip("mkdir(dir_fd=) unsupported")
    assert secure_path._nofollow_dir_walk_supported()
    monkeypatch.setattr(
        os, "supports_dir_fd", {f for f in os.supports_dir_fd if f is not os.mkdir}
    )
    assert not secure_path._nofollow_dir_walk_supported()
