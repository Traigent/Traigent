"""A process forked while observability is busy does not hang or send twice."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import pytest

from tests.unit.observability.fork_helpers import in_forked_child
from traigent.observability import ObservabilityClient, ObservabilityConfig, decorators
from traigent.utils import optimization_only_egress as oo_egress

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


@pytest.fixture(autouse=True)
def _online(monkeypatch):
    for name in ("TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE", "TRAIGENT_MOCK_LLM"):
        monkeypatch.setenv(name, "false")
    monkeypatch.delenv("TRAIGENT_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("TRAIGENT_OPTIMIZATION_ONLY", raising=False)
    oo_egress.reset_trace_gate()
    yield
    oo_egress.reset_trace_gate()


class _Sink:
    """Records sent trace ids; the parent's sends wait for ``release``."""

    def __init__(self, *, block_parent: bool = False) -> None:
        self.parent = os.getpid()
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block_parent:
            self.release.set()
        self.sent: list[tuple[int, str]] = []

    def __call__(self, traces: list[dict[str, Any]]) -> None:
        if os.getpid() == self.parent:
            self.entered.set()
            self.release.wait(30)
        self.sent.extend((os.getpid(), trace["id"]) for trace in traces)

    def mine(self) -> list[str]:
        return sorted({trace for pid, trace in self.sent if pid == os.getpid()})


def _client(sink: _Sink, **options: Any) -> ObservabilityClient:
    config = ObservabilityConfig(
        backend_origin="https://backend.example",
        api_key="test-key",  # pragma: allowlist secret
        project_id="project_a",
        max_buffer_age=60.0,
        enable_atexit_flush=False,
        **options,
    )
    return ObservabilityClient(config, sender=sink)


def _trace(client: ObservabilityClient, trace_id: str) -> None:
    client.start_trace("t", trace_id=trace_id)
    client.end_trace(trace_id)


@pytest.mark.parametrize("bounded_flush", [False, True])
def test_a_child_forked_during_a_send_flushes_only_its_own_traces(bounded_flush):
    sink = _Sink(block_parent=True)
    client = _client(sink, batch_size=1)
    _trace(client, "parent_1")
    assert sink.entered.wait(5)
    if bounded_flush:
        assert client.flush(timeout=0.1).success is False
    _trace(client, "parent_queued")

    def child():
        _trace(client, "child_1")
        result = client.flush()
        closed = client.close()
        return [sink.mine(), result.success, result.items_pending, closed.success]

    try:
        assert in_forked_child(child) == [["child_1"], True, 0, True]
    finally:
        sink.release.set()
    client.flush()
    assert sink.mine() == ["parent_1", "parent_queued"]


def test_a_child_does_not_resend_a_trace_its_parent_has_open(caplog):
    sink = _Sink()
    client = _client(sink)
    client.start_trace("t", trace_id="parent_open")

    def child():
        caplog.clear()
        client.record_observation("parent_open", name="step")
        client.end_trace("parent_open")
        _trace(client, "child_1")
        client.flush()
        stats = client.get_stats()
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        return [
            sink.mine(),
            stats["dropped_items"],
            stats["dropped_by_reason"],
            len(errors),
        ]

    assert in_forked_child(child) == [
        ["child_1"],
        1,
        {"trace_of_parent_process": 1},
        1,
    ]
    client.end_trace("parent_open")
    client.flush()
    assert sink.mine() == ["parent_open"]


def test_a_child_forked_while_the_client_is_locked_does_not_hang():
    sink = _Sink()
    client = _client(sink)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with client._lock, client._transport._lock:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)

    def child():
        _trace(client, "child_1")
        client.flush()
        return sink.mine()

    try:
        assert in_forked_child(child) == ["child_1"]
    finally:
        release.set()
        holder.join(5)


def test_a_child_still_reports_dropped_traces_to_the_health_callback():
    events: list[tuple[int, str]] = []
    sink = _Sink()
    client = _client(
        sink, health_callback=lambda kind, data: events.append((os.getpid(), kind))
    )
    client.start_trace("t", trace_id="parent_open")

    def child():
        client.end_trace("parent_open")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            mine = [kind for pid, kind in events if pid == os.getpid()]
            if mine:
                return mine
            time.sleep(0.01)
        return []

    assert in_forked_child(child) == ["trace_of_parent_process"]


def test_a_child_forked_while_the_default_client_is_built_does_not_hang(monkeypatch):
    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
    monkeypatch.setattr(decorators, "_default_client", None)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with decorators._default_client_lock:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)
    try:
        assert (
            in_forked_child(
                lambda: type(decorators.get_default_observability_client()).__name__
            )
            == "_DefaultObservabilityClient"
        )
    finally:
        release.set()
        holder.join(5)
