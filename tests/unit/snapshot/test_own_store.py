"""A store that is not built in: the smallest one, and what a caller can do."""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot.fakes import FakeAzureContainer, FakeGCSClient, FakeS3Client
from tests.unit.snapshot.fakes_github import FakeGitHubSession
from tests.unit.snapshot.helpers import WRITE
from traigent.api.decorators import ExecutionOptions
from traigent.snapshot import (
    CreateResult,
    SnapshotErrorCode,
    SnapshotStoreError,
    build_execution_snapshot,
    checkout,
    load_snapshot,
    lookup_run,
    publish_snapshot,
    verify_snapshot,
)
from traigent.snapshot.backends import (
    AzureBlobStore,
    GCSStore,
    GitHubStore,
    LocalDirStore,
    S3Store,
)
from traigent.snapshot.conformance import SnapshotStoreConformance
from traigent.snapshot.runs import record_run_snapshot


class DictStore:
    """Only the three members: no ``locator``."""

    max_object_bytes = None

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.reads: list[str] = []
        self.reachable = True
        self._lock = threading.Lock()

    def create_if_absent(
        self, key: str, data: bytes, *, deadline: float
    ) -> CreateResult:
        self._check(deadline)
        with self._lock:
            held = self.objects.setdefault(key, data)
        if held is data:
            return CreateResult.CREATED
        if held == data:
            return CreateResult.EXISTED_IDENTICAL
        raise SnapshotStoreError(SnapshotErrorCode.CONFLICT)

    def read(self, key: str, *, max_bytes: int, deadline: float) -> bytes | None:
        self._check(deadline)
        self.reads.append(key)
        data = self.objects.get(key)
        if data is not None and len(data) > max_bytes:
            raise SnapshotStoreError(SnapshotErrorCode.TOO_LARGE)
        return data

    def _check(self, deadline: float) -> None:
        if time.monotonic() >= deadline:
            raise SnapshotStoreError(SnapshotErrorCode.DEADLINE_EXCEEDED)
        if not self.reachable:
            raise SnapshotStoreError(SnapshotErrorCode.BACKEND_UNAVAILABLE)


class _Copied(DictStore):
    """Compares by value: two equal byte strings need not be one object."""

    def create_if_absent(
        self, key: str, data: bytes, *, deadline: float
    ) -> CreateResult:
        return super().create_if_absent(key, bytes(bytearray(data)), deadline=deadline)


class TestDictStoreConformance(SnapshotStoreConformance):
    def make_store(self, tmp_path: Any) -> DictStore:
        return _Copied()

    def make_absence_unclear(self, store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        store.reachable = False


def _snapshot() -> Any:
    return build_execution_snapshot(
        dataset=[{"input": {"q": "a"}, "expected": "b"}],
        config={"t": 1},
        capture_git_metadata=False,
    )


def test_a_store_object_is_enough_to_restore_and_compare(tmp_path: Path) -> None:
    store = _Copied()
    ref = publish_snapshot(store, _snapshot(), **WRITE)
    assert ref.locator is None
    assert verify_snapshot(store, ref.manifest_digest).integrity == "ok"
    found = checkout.read_snapshot(ref.manifest_digest, store=store)
    assert found.snapshot.manifest_digest == ref.manifest_digest
    restored = checkout.checkout_snapshot(
        ref.manifest_digest, store=store, to=tmp_path / "out"
    )
    assert restored.path == tmp_path / "out"


def test_a_built_in_address_names_a_store(tmp_path: Path) -> None:
    address = f"file://{tmp_path / 'store'}"
    ref = publish_snapshot(address, _snapshot(), **WRITE)
    assert load_snapshot(address, ref.manifest_digest).manifest_digest == (
        ref.manifest_digest
    )
    record_run_snapshot(
        _Copied(),
        "run",
        "end",
        snapshot_id=ref.manifest_digest,
        status="complete",
        reasons=(),
        **WRITE,
    )
    assert lookup_run(address, "run").end is None


def test_none_names_the_default_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    with pytest.raises(SnapshotStoreError) as caught:
        lookup_run(None, "run")  # a reader creates no folder
    assert caught.value.code is SnapshotErrorCode.NOT_FOUND
    ref = publish_snapshot(None, _snapshot(), **WRITE)
    assert load_snapshot(None, ref.manifest_digest).manifest_digest == (
        ref.manifest_digest
    )
    assert list((tmp_path / "results").rglob(".gitignore"))


class _NoLimit:
    def create_if_absent(self, key: str, data: bytes) -> None: ...

    def read(self, key: str) -> None: ...


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({}, "max_object_bytes"),
        ({"max_object_bytes": 0}, "positive integer"),
        ({"max_object_bytes": True}, "positive integer"),
        ({"max_object_bytes": None, "read": None}, r"read\(\)"),
    ],
)
def test_the_option_refuses_a_store_that_is_not_one(
    changes: dict[str, Any], message: str
) -> None:
    store = type("Store", (_NoLimit,), changes)()
    with pytest.raises(ValueError, match=message):
        ExecutionOptions(snapshot_store=store)


def test_an_expired_deadline_writes_nothing() -> None:
    store = _Copied()
    with pytest.raises(SnapshotStoreError) as caught:
        publish_snapshot(store, _snapshot(), deadline=time.monotonic() - 1)
    assert caught.value.code is SnapshotErrorCode.DEADLINE_EXCEEDED
    assert not store.objects


def test_what_a_store_raises_is_closed() -> None:
    class Leaking(DictStore):
        def create_if_absent(self, key: str, data: bytes, **kwargs: Any) -> Any:
            raise RuntimeError("STORE-DETAIL-CANARY")

        def read(self, key: str, **kwargs: Any) -> Any:
            raise SnapshotStoreError(
                SnapshotErrorCode.AUTH, part="STORE-PART-CANARY", backend="CANARY-HOST"
            )

    for call in (
        lambda: publish_snapshot(Leaking(), _snapshot(), deadline=math.inf),
        lambda: verify_snapshot(Leaking(), "sha256:" + "0" * 64),
    ):
        with pytest.raises(SnapshotStoreError) as caught:
            call()
        assert "CANARY" not in str(caught.value) + repr(vars(caught.value))
        assert caught.value.__suppress_context__


def test_a_store_that_returns_too_much_is_refused() -> None:
    class Generous(DictStore):
        def read(self, key: str, **kwargs: Any) -> bytes:
            return b"x" * (9 * 1024 * 1024)

    with pytest.raises(SnapshotStoreError) as caught:
        verify_snapshot(Generous(), "sha256:" + "0" * 64)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE


def test_a_capture_that_runs_out_of_time_does_not_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.snapshot import run_capture
    from traigent.snapshot.capture import EvaluatorInputs

    monkeypatch.setattr(run_capture, "CAPTURE_PHASE_SECONDS", -1.0)
    store = _Copied()
    run = run_capture.PlainSnapshotRun(store)
    run.capture_s0(
        dataset=None,
        configuration_space={},
        agent=_snapshot,
        evaluator=EvaluatorInputs(),
        offline=True,
    )
    assert run.start_link() is None
    assert not store.objects
    assert store.reads == []


def _two_phase_run(store: DictStore) -> str:
    """A run with a start and an end snapshot, found by its ID."""
    for phase, temperature in (("start", 1), ("end", 2)):
        snapshot = build_execution_snapshot(
            dataset=[{"input": {"q": "a"}, "expected": "b"}],
            config={"t": temperature},
            capture_git_metadata=False,
            trials=None if phase == "start" else [],
            trials_pending=phase == "start",
        )
        ref = publish_snapshot(store, snapshot, **WRITE)
        record_run_snapshot(
            store,
            "my-run",
            phase,
            snapshot_id=ref.manifest_digest,
            status="complete",
            reasons=(),
            **WRITE,
        )
    store.reads.clear()
    return "my-run"


def test_looking_up_a_run_reads_no_part() -> None:
    store = _Copied()
    run_id = _two_phase_run(store)
    found = lookup_run(store, run_id)
    assert found.start is not None and found.end is not None
    assert store.reads
    assert all(
        key.startswith("runs/") or key.endswith("/manifest.json") for key in store.reads
    )
    assert len(store.reads) == len(set(store.reads))


def test_a_checkout_reads_each_object_once(tmp_path: Path) -> None:
    store = _Copied()
    run_id = _two_phase_run(store)
    checkout.checkout_snapshot(run_id, store=store, to=tmp_path / "out")
    assert any(key.startswith("blobs/") for key in store.reads)
    assert len(store.reads) == len(set(store.reads))


def test_nothing_automatic_says_where_a_store_is(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A canary in the folder, bucket, account and repository names."""
    pytest.importorskip("azure.storage.blob")
    pytest.importorskip("google.cloud.storage")
    canary = "canary0name"
    container = FakeAzureContainer()
    container.url = f"https://{canary}.blob.core.windows.net/{canary}"
    local = LocalDirStore(tmp_path / canary)
    stores = [
        local,
        S3Store(canary, canary, client=FakeS3Client()),
        GCSStore(canary, canary, client=FakeGCSClient()),
        AzureBlobStore(container, canary),
        GitHubStore(f"{canary}/{canary}", canary, canary, session=FakeGitHubSession()),
    ]
    shown = [repr(store) for store in stores] + [str(store) for store in stores]
    shown += [repr(ExecutionOptions(snapshot_store=store)) for store in stores]
    with caplog.at_level(logging.DEBUG):
        ref = publish_snapshot(local, _snapshot(), **WRITE)
        shown.append(repr(ref))
        (tmp_path / canary / "snapshots").rename(tmp_path / canary / "gone")
        with pytest.raises(SnapshotStoreError) as caught:
            verify_snapshot(local, ref.manifest_digest)
        shown.append(str(caught.value))
    assert canary in local.locator()  # asked for, so shown
    assert canary not in "".join([*shown, caplog.text])


def test_the_default_folder_is_not_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from traigent.snapshot import run_capture

    monkeypatch.setattr(run_capture, "_announced", False)
    with caplog.at_level(logging.DEBUG):
        run_capture._announce(str(tmp_path / "canary0name"))
    assert "TRAIGENT_SNAPSHOTS=off" in caplog.text
    assert "canary0name" not in caplog.text
