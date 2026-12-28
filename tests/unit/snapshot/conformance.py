"""The shipped conformance suite, plus what the built-in stores also promise.

Subclass :class:`StoreConformance`, implement ``make_store``,
``make_absence_unclear`` and ``break_backend``.
"""

from __future__ import annotations

import logging
import math
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from tests.unit.snapshot.helpers import READ, WRITE
from traigent.snapshot import (
    SnapshotErrorCode,
    SnapshotStoreError,
    build_execution_snapshot,
    publish_snapshot,
    verify_snapshot,
)
from traigent.snapshot.conformance import SnapshotStoreConformance

CANARY = "CANARY-SECRET-7f3a9"


class StoreConformance(SnapshotStoreConformance):
    @pytest.fixture
    def store(self, tmp_path: Path) -> Any:
        return self.make_store(tmp_path)

    def break_backend(self, store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make every later backend call fail with a provider error carrying CANARY."""
        raise NotImplementedError

    @pytest.mark.parametrize(
        "key", ["", "../x", "a//b", "/abs", "a/./b", "a\\b", "a b"]
    )
    def test_invalid_keys_refused(self, store: Any, key: str) -> None:
        with pytest.raises(ValueError):
            store.read(key, **READ)
        with pytest.raises(ValueError):
            store.create_if_absent(key, b"x", **WRITE)

    def test_publish_verify_roundtrip(self, store: Any) -> None:
        snapshot = build_execution_snapshot(
            dataset=[{"input": {"q": "a"}, "expected": "b"}], config={"t": 0.5}
        )
        ref = publish_snapshot(store, snapshot, **WRITE)
        assert ref.locator == store.locator()
        report = verify_snapshot(store, ref.manifest_digest)
        assert report.integrity == "ok"

    def test_size_preflight_writes_nothing(self, store: Any) -> None:
        snapshot = build_execution_snapshot(
            dataset=[{"input": "x" * 200, "expected": "y"}], config={"a": 1}
        )
        store.max_object_bytes = 100
        with pytest.raises(SnapshotStoreError) as caught:
            publish_snapshot(store, snapshot, **WRITE)
        assert caught.value.code is SnapshotErrorCode.TOO_LARGE
        assert caught.value.part == "dataset/examples.jsonl"
        store.max_object_bytes = None
        for _, entry in snapshot.present_parts():
            assert store.read(f"blobs/sha256/{entry['sha256'][7:]}", **READ) is None

    def test_repr_and_locator_carry_no_secret(self, store: Any) -> None:
        assert repr(store) == str(store) == f"<{type(store).__name__}>"
        locator = urlsplit(store.locator())
        assert "?" not in store.locator() and locator.username is None
        assert locator.password is None

    def test_error_hygiene(
        self,
        store: Any,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        self.break_backend(store, monkeypatch)
        operations: list[Callable[[], Any]] = [
            lambda: store.read("blobs/x", max_bytes=100, deadline=math.inf),
            lambda: store.create_if_absent("blobs/y", b"data", **WRITE),
        ]
        for operation in operations:
            with caplog.at_level(logging.DEBUG):
                with pytest.raises(SnapshotStoreError) as caught:
                    operation()
            error = caught.value
            assert error.code in {
                SnapshotErrorCode.BACKEND_UNAVAILABLE,
                SnapshotErrorCode.AUTH,
            }
            assert error.__cause__ is None
            assert error.__suppress_context__ is True
            text = "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            )
            assert CANARY not in text and CANARY not in repr(error)
            assert CANARY not in str(vars(error))
        assert CANARY not in caplog.text
