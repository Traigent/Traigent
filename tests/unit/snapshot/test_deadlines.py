"""No store, built in or the caller's own, holds a capture or a read too long."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import traigent
from tests.unit.snapshot.fakes_github import OWNER_REPO, FakeGitHubSession
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.snapshot import (
    CreateResult,
    SnapshotErrorCode,
    SnapshotStoreError,
    build_execution_snapshot,
    publish_snapshot,
    run_capture,
    verify_snapshot,
)
from traigent.snapshot.backends import GitHubStore, LocalDirStore
from traigent.snapshot.runs import lookup_run

_SHORT = 0.3
#: How long a blocked call waits before it gives up by itself.
_STUCK = 5.0
_DIGEST = "sha256:" + "0" * 64


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """Lets the calls left behind end."""
    event = threading.Event()
    yield event
    event.set()


class _Stuck:
    """A store whose calls never look at their deadline."""

    max_object_bytes = None

    def __init__(self, release: threading.Event, wait: float = _STUCK) -> None:
        self.release = release
        self.wait = wait
        self.calls = 0
        self.finished = 0

    def create_if_absent(
        self, key: str, data: bytes, *, deadline: float
    ) -> CreateResult:
        self.calls += 1
        self.release.wait(self.wait)
        self.finished += 1
        return CreateResult.CREATED

    def read(self, key: str, *, max_bytes: int, deadline: float) -> bytes | None:
        self.calls += 1
        self.release.wait(_STUCK)
        return None


def _refused_in_time(call: Any) -> None:
    started = time.monotonic()
    with pytest.raises(SnapshotStoreError) as caught:
        call()
    assert caught.value.code is SnapshotErrorCode.DEADLINE_EXCEEDED
    assert time.monotonic() - started < _STUCK / 2


def _snapshot() -> Any:
    return build_execution_snapshot(config={"t": 1}, capture_git_metadata=False)


def test_a_stuck_create_is_given_up_and_no_call_follows(
    release: threading.Event,
) -> None:
    store = _Stuck(release)
    snapshot = _snapshot()  # built first: its time is not the store's
    before = set(threading.enumerate())
    deadline = time.monotonic() + _SHORT

    _refused_in_time(lambda: publish_snapshot(store, snapshot, deadline=deadline))
    _refused_in_time(lambda: publish_snapshot(store, snapshot, deadline=deadline))

    assert store.calls == 1
    assert len(set(threading.enumerate()) - before) == 1


def test_a_stuck_read_is_given_up(release: threading.Event) -> None:
    store = _Stuck(release)
    deadline = time.monotonic() + _SHORT
    _refused_in_time(lambda: lookup_run(store, "run", deadline=deadline))
    assert store.calls == 1


def test_a_run_goes_on_when_the_store_is_stuck(
    release: threading.Event, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot()
    # Only the store is slow here: capturing takes none of the phase's time.
    monkeypatch.setattr(run_capture.RunInputs, "build", lambda *_a, **_k: snapshot)
    monkeypatch.setattr(run_capture, "CAPTURE_PHASE_SECONDS", _SHORT)
    store = _Stuck(release, wait=120.0)

    def agent(question: str) -> str:
        return question

    result = traigent.optimize(
        eval_dataset=Dataset([EvaluationExample({"question": "a"}, "a")], name="d"),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        execution={"offline": True, "snapshot_store": store},
    )(agent).optimize_sync(algorithm="grid", max_trials=2)

    assert store.finished == 0  # the run did not wait for the store
    assert len(result.trials) == 2
    assert result.snapshot_status == "unavailable"
    assert store.calls == 2  # one a phase, and none after its time was up


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_local_name_that_blocks_on_open_is_refused_at_once(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path)
    pipe = tmp_path / "snapshots" / _DIGEST[7:] / "manifest.json"
    pipe.parent.mkdir(parents=True)
    os.mkfifo(pipe)
    # A writer that opens the pipe lets a blocked reader go.
    unblock = threading.Timer(_STUCK, lambda: pipe.write_bytes(b""))
    unblock.start()
    started = time.monotonic()
    try:
        with pytest.raises(SnapshotStoreError) as caught:
            verify_snapshot(store, _DIGEST, deadline=time.monotonic() + _STUCK)
        assert caught.value.code is SnapshotErrorCode.UNSAFE_DESTINATION
        assert time.monotonic() - started < _STUCK / 2
    finally:
        unblock.cancel()
        os.close(os.open(pipe, os.O_RDWR | os.O_NONBLOCK))


def test_an_abandoned_github_write_does_not_hold_the_next_one(
    release: threading.Event, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_" + "DEADLINE" + "0123456789abcdefghij")

    class Dripping(FakeGitHubSession):
        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            if method == "PUT":
                release.wait(_STUCK)
            return super().request(method, url, **kwargs)

    store = GitHubStore(OWNER_REPO, "main", session=Dripping())
    for _attempt in ("holds the write lock", "waits for it"):
        _refused_in_time(
            lambda: publish_snapshot(
                store, _snapshot(), deadline=time.monotonic() + _SHORT
            )
        )


def test_a_stalled_default_folder_is_given_up(
    release: threading.Event, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_capture, "CAPTURE_PHASE_SECONDS", _SHORT)
    monkeypatch.setattr(
        LocalDirStore,
        "create_if_absent",
        lambda *_args, **_kwargs: release.wait(_STUCK),
    )
    _refused_in_time(lambda: run_capture.open_default_store(str(tmp_path)))
