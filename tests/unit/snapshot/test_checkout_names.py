"""Names that differ by case or Unicode form, on a filesystem that keeps them.

A manifest holds ASCII names only, so the Unicode pair is checked on the path
rule itself.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.unit.snapshot.helpers import WRITE
from traigent.snapshot import (
    build_execution_snapshot,
    checkout,
    publish_snapshot,
    restore,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import CheckoutError, checkout_snapshot, read_snapshot
from traigent.snapshot.manifest import (
    ExecutionSnapshot,
    canonical_manifest_bytes,
    digest_of,
)

_PAIRS = [
    ("agent/source/File.py", "agent/source/file.py"),
    ("agent/source/Src/x.py", "agent/source/src/y.py"),
]


def _keeps_apart(folder: Path) -> bool:
    (folder / "A").touch()
    (folder / "caf\u00e9").touch()
    return not (folder / "a").exists() and not (folder / "cafe\u0301").exists()


def _stored(tmp_path: Path, paths: tuple[str, ...]) -> tuple[str, str]:
    base = build_execution_snapshot()
    manifest = dict(base.manifest)
    parts = dict(base.parts)
    for index, path in enumerate(paths):
        data = f"A = {index}\n".encode()
        parts[path] = data
        manifest["parts"][path] = {
            "sha256": digest_of(data),
            "size": len(data),
            "media_type": "text/x-python",
        }
    snapshot = ExecutionSnapshot(canonical_manifest_bytes(manifest), parts)
    store = LocalDirStore(tmp_path / "store")
    publish_snapshot(store, snapshot, **WRITE)
    return snapshot.manifest_digest, store.locator()


@pytest.mark.parametrize("paths", _PAIRS)
def test_names_the_filesystem_keeps_apart_are_restored(
    tmp_path: Path, paths: tuple[str, str]
) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    if not _keeps_apart(probe):
        pytest.skip("this filesystem merges such names")
    snapshot_id, store = _stored(tmp_path, paths)
    out = tmp_path / "out"
    checkout_snapshot(snapshot_id, store=store, to=out)
    assert [(out / path).read_text() for path in paths] == ["A = 0\n", "A = 1\n"]
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".traigent-")]


@pytest.mark.parametrize("paths", _PAIRS)
def test_names_the_filesystem_merges_are_refused(
    tmp_path: Path, paths: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id, store = _stored(tmp_path, paths)
    monkeypatch.setattr(checkout, "filesystem_merges", lambda _folder: lambda *_: True)
    with pytest.raises(CheckoutError, match="colliding"):
        checkout_snapshot(snapshot_id, store=store, to=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reading_without_writing_accepts_such_names(tmp_path: Path) -> None:
    snapshot_id, store = _stored(tmp_path, _PAIRS[0])
    found = read_snapshot(snapshot_id, store=store)
    assert set(_PAIRS[0]) <= set(found.snapshot.parts)


def test_unicode_forms_the_filesystem_keeps_apart_are_accepted(
    tmp_path: Path,
) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    if not _keeps_apart(probe):
        pytest.skip("this filesystem merges such names")
    merges = restore.filesystem_merges(tmp_path)
    restore.check_part_paths(["a/caf\u00e9", "a/cafe\u0301"], merges)
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".traigent-")]


def test_a_probe_that_fails_counts_as_merging(tmp_path: Path) -> None:
    assert restore.filesystem_merges(tmp_path / "missing")("a", "A")


@pytest.mark.parametrize(
    "paths",
    [["a/x", "a/x"], ["a", "a/b"], ["a/b", "a"], ["README.md"], ["README.md/x"]],
)
def test_true_conflicts_are_refused_on_any_filesystem(paths: list[str]) -> None:
    with pytest.raises(CheckoutError, match="colliding"):
        restore.check_part_paths(paths, merges=lambda *_: False)


def test_each_pair_of_spellings_is_asked_about_once() -> None:
    asked: list[tuple[str, str]] = []

    def merges(first: str, second: str) -> bool:
        asked.append((first, second))
        return False

    restore.check_part_paths(
        [f"{folder}/f{number}" for folder in ("Docs", "docs") for number in range(50)],
        merges,
    )
    assert asked == [("Docs", "docs")]


def test_too_many_parts_are_refused_before_any_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id, store = _stored(tmp_path, _PAIRS[0])
    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(
        checkout, "filesystem_merges", lambda _folder: lambda *p: asked.append(p)
    )
    with pytest.raises(CheckoutError, match="more than 1 parts"):
        checkout_snapshot(snapshot_id, store=store, to=tmp_path / "out", max_parts=1)
    assert not asked
