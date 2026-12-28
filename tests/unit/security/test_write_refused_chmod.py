"""A refused chmod is tolerated only when the file is already private enough."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from traigent.utils.secure_path import write_bytes_nofollow

pytestmark = pytest.mark.skipif(not hasattr(os, "fchmod"), reason="needs fchmod")


@pytest.mark.parametrize(("existing", "allowed"), [(0o600, True), (0o644, False)])
def test_refused_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: int, allowed: bool
) -> None:
    target = tmp_path / "out.json"
    target.write_bytes(b"old")
    target.chmod(existing)

    def refuse(*_args: object) -> None:
        raise PermissionError("chmod refused")

    monkeypatch.setattr(os, "fchmod", refuse)
    if allowed:
        write_bytes_nofollow(target, b"new", root=tmp_path, mode=0o600, overwrite=True)
        assert target.read_bytes() == b"new"
    else:
        with pytest.raises(PermissionError):
            write_bytes_nofollow(
                target, b"new", root=tmp_path, mode=0o600, overwrite=True
            )
        assert target.read_bytes() == b"old"
