"""Size limits are applied while reading and serialising, not afterwards."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot import fakes, helpers
from tests.unit.snapshot.helpers import WRITE
from traigent.identity import agent_build
from traigent.snapshot import (
    SnapshotErrorCode,
    SnapshotStoreError,
    build_execution_snapshot,
    capture,
    publish_snapshot,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import CheckoutError, checkout_snapshot
from traigent.snapshot.manifest import UnavailableReason

_KEY = "blobs/x"


def _local(tmp_path: Path) -> Any:
    return LocalDirStore(tmp_path / "store")


def _s3(tmp_path: Path) -> Any:
    from traigent.snapshot.backends.s3 import S3Store

    return S3Store("bucket", client=fakes.FakeS3Client())


def _gcs(tmp_path: Path) -> Any:
    from traigent.snapshot.backends.gcs import GCSStore

    return GCSStore("bucket", client=fakes.FakeGCSClient())


def _azure(tmp_path: Path) -> Any:
    from traigent.snapshot.backends.azure_blob import AzureBlobStore

    return AzureBlobStore(fakes.FakeAzureContainer())


@pytest.mark.parametrize(
    ("make", "needs"),
    [
        (_local, "json"),
        (_s3, "botocore"),
        (_gcs, "google.cloud.storage"),
        (_azure, "azure.storage.blob"),
    ],
)
def test_a_bounded_read_stops_soon_after_the_limit(
    tmp_path: Path, make: Any, needs: str
) -> None:
    pytest.importorskip(needs)
    store = make(tmp_path)
    store.create_if_absent(_KEY, b"a" * 100_000, **WRITE)
    assert store.read(_KEY, max_bytes=100_000, deadline=math.inf) == b"a" * 100_000
    with pytest.raises(SnapshotStoreError) as caught:
        store.read(_KEY, max_bytes=10, deadline=math.inf)
    assert caught.value.code is SnapshotErrorCode.TOO_LARGE
    assert store.read("blobs/none", max_bytes=10, deadline=math.inf) is None


def test_checkout_does_not_read_an_oversized_object_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalDirStore(tmp_path / "store")
    snapshot = build_execution_snapshot(config={"a": 1}, capture_git_metadata=False)
    ref = publish_snapshot(store, snapshot, **WRITE)
    data = next(iter(snapshot.parts.values()))
    blob = tmp_path / "store" / "blobs" / hashlib.sha256(data).hexdigest()
    if not blob.exists():
        (blob,) = (tmp_path / "store").rglob(blob.name)
    blob.chmod(0o600)
    blob.write_bytes(data + b" " * 1_000_000)

    limits: list[int] = []
    bounded = LocalDirStore.read

    def read(self: Any, key: str, *, max_bytes: int, deadline: float) -> bytes | None:
        limits.append(max_bytes)
        return bounded(self, key, max_bytes=max_bytes, deadline=deadline)

    monkeypatch.setattr(LocalDirStore, "read", read)
    with pytest.raises(CheckoutError, match="larger than it may be"):
        checkout_snapshot(
            ref.manifest_digest, store=store.locator(), to=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()
    assert limits[-1] == len(data)


def test_trials_are_not_serialised_past_the_part_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read: list[int] = []

    class Trial:
        status = "completed"
        metrics: dict[str, Any] = {}
        metadata: dict[str, Any] = {}

        def __init__(self, number: int) -> None:
            self.trial_id = f"t{number}"
            self.number = number

        @property
        def config(self) -> dict[str, Any]:
            read.append(self.number)
            return {"k": "v" * 100}

    monkeypatch.setattr(capture, "MAX_PART_BYTES", 1000)
    snapshot = build_execution_snapshot(
        trials=[Trial(number) for number in range(100)], capture_git_metadata=False
    )
    assert dict(snapshot.unavailable())[capture.TRIALS_PATH] == (
        UnavailableReason.TOO_LARGE
    )
    assert len(read) < 10


def test_digests_do_not_read_whole_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "uv.lock").write_bytes(b"version = 1\n")
    (tmp_path / "digest_helper.py").write_bytes(b"X = 1\n")
    helpers.load_module(tmp_path, "digest_helper")
    # Left loaded, it would be outside code to every later capture.
    try:
        _check_digests(tmp_path, monkeypatch)
    finally:
        sys.modules.pop("digest_helper", None)


def _check_digests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    def whole(self: Path) -> bytes:
        raise AssertionError("a digest read a whole file into memory")

    monkeypatch.setattr(Path, "read_bytes", whole)
    lock = agent_build._dependency_lock_digest(tmp_path)
    digests, _, gaps = agent_build._enumerate_helper_modules(tmp_path)

    assert lock == "sha256:" + hashlib.sha256(b"version = 1\n").hexdigest()
    assert digests == {
        "digest_helper.py": "sha256:" + hashlib.sha256(b"X = 1\n").hexdigest()
    }
    assert not gaps
