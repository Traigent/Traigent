"""Install directories named only by ``sys.path`` count; the project never does."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from traigent import _site_imports


def test_outside_install_directories_are_import_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    target = tmp_path / "target"
    named = tmp_path / "other" / "site-packages"
    plain = tmp_path / "plain"
    inside = project / "vendor" / "site-packages"
    for directory in (project, target / "x-1.0.dist-info", named, plain, inside):
        directory.mkdir(parents=True)
    (project / "y-1.0.dist-info").mkdir()
    monkeypatch.chdir(project)
    for directory in (target, named, plain, inside, project):
        monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setattr(sys, "path", [*sys.path, ""])

    roots = _site_imports._site_roots()

    assert target.resolve() in roots and named.resolve() in roots
    assert not {plain.resolve(), inside.resolve(), project.resolve()} & set(roots)
