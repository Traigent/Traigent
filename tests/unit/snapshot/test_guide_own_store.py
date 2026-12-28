"""The "Bring your own storage" example of the guide, run as written."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tests.unit.snapshot.helpers import WRITE
from traigent.snapshot import build_execution_snapshot, publish_snapshot
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.conformance import SnapshotStoreConformance

_GUIDE = Path(__file__).parents[3] / "docs/user-guide/execution-snapshot.md"


def _blocks() -> list[str]:
    section = _GUIDE.read_text(encoding="utf-8").split("## Bring your own storage")[1]
    return re.findall(r"```python\n(.*?)```", section.split("\n## ")[0], re.DOTALL)


def _example() -> dict[str, Any]:
    """The names the store and test blocks of the guide define."""
    store_block, _usage, test_block = _blocks()
    names: dict[str, Any] = {}
    exec(store_block + test_block, names)  # noqa: S102 - our own documentation
    return names


_NAMES = _example()


class TestGuideStore(_NAMES["TestSqliteStore"]):  # type: ignore[misc]
    pass


def test_the_guide_store_runs_the_shipped_suite() -> None:
    assert issubclass(TestGuideStore, SnapshotStoreConformance)


def test_a_snapshot_is_stored_and_restored(tmp_path: Path) -> None:
    store = _NAMES["SqliteStore"](tmp_path / "snapshots.db")
    snapshot = build_execution_snapshot(config={"t": 1}, capture_git_metadata=False)
    ref = publish_snapshot(store, snapshot, **WRITE)
    restored = checkout_snapshot(ref.manifest_digest, store=store, to=tmp_path / "out")
    assert restored.path == tmp_path / "out"


def test_the_usage_block_is_valid_python() -> None:
    compile(_blocks()[1], "guide", "exec")


def test_the_guide_names_the_permissions_an_absent_name_needs() -> None:
    guide = _GUIDE.read_text(encoding="utf-8")
    for permission in (
        "storage.objects.get",
        "storage.objects.create",
        "storage.objects.list",
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket",
    ):
        assert f"`{permission}`" in guide
