"""The parent a run records: the ``lineage`` member of its snapshot manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot.test_run_links import (  # noqa: F401 - _env is autouse
    _CHECKOUT_CANARY,
    _DIGEST,
    _PARENT_REF,
    _agent,
    _Backend,
    _checkout,
    _env,
    _run,
)
from traigent.snapshot import (
    build_execution_snapshot,
    load_snapshot,
    rebuild_settings,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.completeness import snapshot_reasons
from traigent.snapshot.diff import compare_snapshots
from traigent.snapshot.errors import SnapshotStoreError
from traigent.snapshot.inputs import load_inputs
from traigent.snapshot.lineage import CHECKOUT_FILE
from traigent.snapshot.manifest import canonical_manifest_bytes, parse_manifest
from traigent.snapshot.run_capture import input_states

_NONE = {"parent_snapshot_id": None, "parent_run_ref": None}


def _lineages(store: LocalDirStore, result: Any) -> list[Any]:
    return [
        load_snapshot(store, ref.manifest_digest).manifest.get("lineage")
        for ref in (result.snapshot_start_ref, result.snapshot_ref)
    ]


@pytest.fixture
def store(tmp_path: Path) -> LocalDirStore:
    return LocalDirStore(tmp_path / "store")


def test_a_run_outside_a_checkout_records_no_parent(store: LocalDirStore) -> None:
    result = _run(_agent(store, offline=True))
    assert _lineages(store, result) == [_NONE, _NONE]


@pytest.mark.parametrize("parent", [None, _PARENT_REF])
def test_an_offline_run_records_the_parent_in_both_phases(
    tmp_path: Path, store: LocalDirStore, parent: str | None
) -> None:
    _checkout(tmp_path, parent=parent)
    result = _run(_agent(store, offline=True))
    expected = {"parent_snapshot_id": _DIGEST, "parent_run_ref": parent}
    assert _lineages(store, result) == [expected, expected]


@pytest.mark.parametrize("parent", [None, _PARENT_REF])
def test_a_connected_run_sends_what_it_sent_before(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    store: LocalDirStore,
    parent: str | None,
) -> None:
    backend = _Backend(monkeypatch)
    _checkout(tmp_path, parent=parent)
    # The file is read before the start capture: a later change does not count.
    result = _run(
        _agent(store, during=lambda: (tmp_path / CHECKOUT_FILE).unlink(missing_ok=True))
    )

    expected = {"parent_snapshot_id": _DIGEST, "parent_run_ref": parent}
    assert _lineages(store, result) == [expected, expected]
    start, end = backend.bodies
    assert start.get("parent_run_ref") == parent
    assert ("parent_run_ref" in start) is (parent is not None)
    assert "parent_run_ref" not in end
    assert _DIGEST not in json.dumps(backend.bodies)


def test_a_certificate_run_records_it_too(tmp_path: Path, store: LocalDirStore) -> None:
    _checkout(tmp_path)
    result = _run(_agent(store, offline=True, snapshot_certificate=True))
    expected = {"parent_snapshot_id": _DIGEST, "parent_run_ref": _PARENT_REF}
    assert _lineages(store, result) == [expected, expected]


def test_an_unusable_checkout_file_records_nothing_and_says_nothing(
    tmp_path: Path, store: LocalDirStore
) -> None:
    (tmp_path / CHECKOUT_FILE).write_text("not json " + _CHECKOUT_CANARY)
    result = _run(_agent(store, offline=True))
    assert _lineages(store, result) == [None, None]


def test_the_dataset_name_is_neither_stored_nor_restored(
    tmp_path: Path, store: LocalDirStore
) -> None:
    result = _run(_agent(store, offline=True))  # its dataset is named "links"
    ref = result.snapshot_ref.manifest_digest

    assert "dataset_name" not in rebuild_settings(load_snapshot(store, ref))
    checkout_snapshot(ref, store=store, to=tmp_path / "restored")
    assert load_inputs(tmp_path / "restored").dataset.name == "restored"


def _manifest(**extra: Any) -> bytes:
    plain = build_execution_snapshot(capture_git_metadata=False)
    return canonical_manifest_bytes({**plain.manifest, **extra})


def test_a_manifest_without_the_member_is_read() -> None:
    assert "lineage" not in parse_manifest(_manifest())


@pytest.mark.parametrize(
    "lineage",
    [
        None,
        {},
        {"parent_snapshot_id": _DIGEST},
        {**_NONE, "extra": None},
        {"parent_snapshot_id": "sha256:abc", "parent_run_ref": None},
        {"parent_snapshot_id": _DIGEST, "parent_run_ref": "Alice"},
        {"parent_snapshot_id": _DIGEST, "parent_run_ref": 1},
        {"parent_snapshot_id": None, "parent_run_ref": _PARENT_REF},
    ],
)
def test_the_member_has_one_closed_shape(lineage: Any) -> None:
    with pytest.raises(SnapshotStoreError):
        parse_manifest(_manifest(lineage=lineage))


def test_the_parent_changes_no_answer_about_inputs() -> None:
    args: dict[str, Any] = {
        "dataset": [{"input": {"q": "a"}, "expected": "b"}],
        "capture_git_metadata": False,
    }
    old = build_execution_snapshot(**args)
    new = build_execution_snapshot(
        **args, lineage={"parent_snapshot_id": _DIGEST, "parent_run_ref": None}
    )
    assert input_states(old) == input_states(new)
    reasons = snapshot_reasons(old.manifest, old.parts)
    assert snapshot_reasons(new.manifest, new.parts) == reasons

    def statuses(other: Any) -> list[tuple[str, str]]:
        groups = compare_snapshots(
            old, other, reasons=((), ()), unread_companions=False
        )
        return [(group.group, group.status) for group in groups]

    # The same answers as against another capture without the member.
    assert statuses(new) == statuses(build_execution_snapshot(**args))
