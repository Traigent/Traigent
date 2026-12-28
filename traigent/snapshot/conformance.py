"""The tests a snapshot store of your own has to pass.

Nothing in the SDK imports this module; it needs pytest. Subclass the suite in a
test module of yours and give it the two methods::

    from traigent.snapshot.conformance import SnapshotStoreConformance

    class TestMyStore(SnapshotStoreConformance):
        def make_store(self, tmp_path):
            return MyStore(...)

        def make_absence_unclear(self, store, monkeypatch):
            ...  # for example, point the store at a bucket that does not exist

The tests write a few small objects under new names; they delete nothing.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from traigent.snapshot.capture import build_execution_snapshot
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.store import (
    CreateResult,
    SnapshotStore,
    load_snapshot,
    publish_snapshot,
    require_store,
    verify_snapshot,
)

if TYPE_CHECKING:
    import pytest

__all__ = ["SnapshotStoreConformance"]

_WRITERS = 8


def _name() -> str:
    return f"blobs/sha256/{uuid.uuid4().hex}{uuid.uuid4().hex}"


def _soon() -> float:
    return time.monotonic() + 120


def _put(store: SnapshotStore, key: str, data: bytes) -> CreateResult:
    return store.create_if_absent(key, data, deadline=_soon())


def _get(store: SnapshotStore, key: str, max_bytes: int = 1 << 20) -> bytes | None:
    return store.read(key, max_bytes=max_bytes, deadline=_soon())


def _refusal(call: Callable[[], Any]) -> SnapshotErrorCode | None:
    """The code ``call`` was refused with; ``None`` when it was not refused."""
    try:
        call()
    except SnapshotStoreError as error:
        return error.code
    return None


def _refused(call: Callable[[], Any], code: SnapshotErrorCode) -> None:
    assert _refusal(call) is code


def _race(store: SnapshotStore, key: str, payloads: list[bytes]) -> list[Any]:
    """What each of several threads got when all wrote ``key`` at once."""
    barrier = threading.Barrier(len(payloads))
    outcomes: list[Any] = [None] * len(payloads)

    def write(index: int) -> None:
        barrier.wait(timeout=60)
        try:
            outcomes[index] = _put(store, key, payloads[index])
        except Exception as error:  # reported by the test
            outcomes[index] = error

    threads = [
        threading.Thread(target=write, args=(index,)) for index in range(len(payloads))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=180)
    return outcomes


class _LosesTheFirstReply:
    """The store writes, then the answer is lost on the way back."""

    def __init__(self, store: SnapshotStore) -> None:
        self._store = store
        self.max_object_bytes = store.max_object_bytes
        self._lost = False

    def create_if_absent(
        self, key: str, data: bytes, *, deadline: float
    ) -> CreateResult:
        result = self._store.create_if_absent(key, data, deadline=deadline)
        if not self._lost:
            self._lost = True
            raise SnapshotStoreError(
                SnapshotErrorCode.BACKEND_UNAVAILABLE
            )  # no-echo-ok: closed code
        return result

    def read(self, key: str, *, max_bytes: int, deadline: float) -> bytes | None:
        return self._store.read(key, max_bytes=max_bytes, deadline=deadline)


class SnapshotStoreConformance:
    """Subclass with a ``Test`` name; see the module's text."""

    def make_store(self, tmp_path: Any) -> Any:
        """A new store object."""
        raise NotImplementedError

    def make_absence_unclear(self, store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the destination of ``store`` impossible to look into.

        A missing bucket, container, repository or folder, or a "not found" that
        does not say what is missing. Reading must then raise.
        """
        raise NotImplementedError

    def test_has_the_three_members(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        require_store(store)

    def test_first_writer_wins(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        key = _name()
        assert _put(store, key, b"one") is CreateResult.CREATED
        assert _put(store, key, b"one") is CreateResult.EXISTED_IDENTICAL
        for other in (b"two", b"on", b"one and more"):
            _refused(partial(_put, store, key, other), SnapshotErrorCode.CONFLICT)
        assert _get(store, key) == b"one"

    def test_an_absent_name_reads_as_none(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        assert _get(store, _name()) is None

    def test_an_empty_object(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        key = _name()
        _put(store, key, b"")
        assert _get(store, key, max_bytes=0) == b""

    def test_a_snapshot_round_trip(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        snapshot = build_execution_snapshot(
            dataset=[{"input": {"q": uuid.uuid4().hex}, "expected": "b"}],
            config={"t": 0.5},
        )
        ref = publish_snapshot(store, snapshot, deadline=_soon())
        assert publish_snapshot(store, snapshot, deadline=_soon()) == ref
        assert verify_snapshot(store, ref.manifest_digest).integrity == "ok"
        assert load_snapshot(store, ref.manifest_digest).parts == snapshot.parts

    def test_a_retry_after_a_lost_reply(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        losing, key = _LosesTheFirstReply(store), _name()
        _refused(
            lambda: _put(losing, key, b"kept"), SnapshotErrorCode.BACKEND_UNAVAILABLE
        )
        assert _put(losing, key, b"kept") is CreateResult.EXISTED_IDENTICAL
        assert _get(store, key) == b"kept"

    def test_threads_writing_the_same_bytes(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        key = _name()
        outcomes = _race(store, key, [b"same"] * _WRITERS)
        assert outcomes.count(CreateResult.CREATED) == 1
        assert outcomes.count(CreateResult.EXISTED_IDENTICAL) == _WRITERS - 1

    def test_threads_writing_different_bytes(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        key = _name()
        payloads = [f"writer {index}".encode() for index in range(_WRITERS)]
        outcomes = _race(store, key, payloads)
        assert outcomes.count(CreateResult.CREATED) == 1
        refused = [o for o in outcomes if o is not CreateResult.CREATED]
        assert all(
            isinstance(o, SnapshotStoreError) and o.code is SnapshotErrorCode.CONFLICT
            for o in refused
        )
        assert _get(store, key) == payloads[outcomes.index(CreateResult.CREATED)]

    def test_a_read_over_max_bytes_is_refused(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        key, data = _name(), b"x" * 200_000
        _put(store, key, data)
        _refused(
            lambda: _get(store, key, max_bytes=len(data) - 1),
            SnapshotErrorCode.TOO_LARGE,
        )
        _refused(lambda: _get(store, key, max_bytes=10), SnapshotErrorCode.TOO_LARGE)
        assert _get(store, key, max_bytes=len(data)) == data
        assert _get(store, key, max_bytes=math.floor(1.5 * len(data))) == data

    def test_an_expired_deadline(self, tmp_path: Any) -> None:
        store = self.make_store(tmp_path)
        key, past = _name(), time.monotonic() - 1
        _refused(
            lambda: store.create_if_absent(key, b"late", deadline=past),
            SnapshotErrorCode.DEADLINE_EXCEEDED,
        )
        assert _get(store, key) is None
        _put(store, key, b"there")
        _refused(
            lambda: store.read(key, max_bytes=100, deadline=past),
            SnapshotErrorCode.DEADLINE_EXCEEDED,
        )

    def test_unclear_absence_raises(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self.make_store(tmp_path)
        self.make_absence_unclear(store, monkeypatch)
        assert _refusal(lambda: _get(store, _name())) is not None
