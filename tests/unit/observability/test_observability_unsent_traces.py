"""A trace that was not sent is never counted as sent."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import pytest

from traigent.cloud.key_project import reset_answers
from traigent.observability import ObservabilityClient, ObservabilityConfig
from traigent.observability import client as client_mod
from traigent.utils import optimization_only_egress as oo

ORIGIN = "https://backend.example"
SECRET = "key-that-must-not-appear"  # pragma: allowlist secret
TOKEN = "login-token-that-must-not-appear"  # pragma: allowlist secret
UNREACHABLE = "transport error: ClientConnectorError"
REFUSED = "invalid API key (HTTP 401)"


@pytest.fixture(autouse=True)
def _connected(monkeypatch):
    for name in ("TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE", "TRAIGENT_MOCK_LLM"):
        monkeypatch.setenv(name, "false")
    for name in (
        "TRAIGENT_DISABLE_TELEMETRY",
        "TRAIGENT_OPTIMIZATION_ONLY",
        "TRAIGENT_PROJECT_ID",
        "TRAIGENT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", ORIGIN)
    monkeypatch.setattr(
        client_mod,
        "CLOUD_API_RETRY_CONFIG",
        replace(client_mod.CLOUD_API_RETRY_CONFIG, max_attempts=1),
    )
    oo.reset_trace_gate()
    reset_answers()
    yield
    oo.reset_trace_gate()
    reset_answers()


class _KeyCheck:
    """Stands in for the key check's network call; the gate itself is real."""

    def __init__(self, monkeypatch) -> None:
        self.error: str | None = None
        self.restricted = False

        def run(key, entry, api_key, base):
            entry.box.update(
                error=self.error,
                restricted=self.restricted,
                unrestricted=self.error is None and not self.restricted,
            )
            with oo._trace_gate_lock:
                oo._trace_validators.pop(key, None)
                entry.done.set()

        monkeypatch.setattr(oo, "_run_validator", run)
        # A failed check is not remembered, so the next send checks again.
        monkeypatch.setattr(oo, "_TRACE_PREFLIGHT_FAILURE_TTL_S", 0.0)


class _Ingest:
    status = 200
    headers: dict = {}

    def __init__(self, monkeypatch) -> None:
        self.batches: list[list[str]] = []
        ingest = self

        def open_request(client, http_request, timeout=None):
            traces = json.loads(http_request.data)["traces"]
            ingest.batches.append([trace["id"] for trace in traces])
            return ingest

        monkeypatch.setattr(ObservabilityClient, "_open_http_request", open_request)

    def __enter__(self):
        self._unread = b"{}"
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount: int = -1) -> bytes:
        if amount < 0:
            amount = len(self._unread)
        chunk, self._unread = self._unread[:amount], self._unread[amount:]
        return chunk


@pytest.fixture
def key_check(monkeypatch):
    return _KeyCheck(monkeypatch)


@pytest.fixture
def ingest(monkeypatch):
    return _Ingest(monkeypatch)


def _client(**options) -> ObservabilityClient:
    options.setdefault("api_key", SECRET)
    config = ObservabilityConfig(
        backend_origin=ORIGIN,
        project_id="configured",
        max_buffer_age=60.0,
        enable_atexit_flush=False,
        **options,
    )
    return ObservabilityClient(config)


def _trace(client: ObservabilityClient, trace_id: str) -> None:
    client.start_trace("t", trace_id=trace_id)
    client.end_trace(trace_id)


def _no_secret(caplog, client) -> None:
    seen = caplog.text + json.dumps(client.get_stats(), default=str)
    assert SECRET not in seen and TOKEN not in seen


def test_unreachable_key_check_keeps_the_traces(key_check, ingest, caplog):
    caplog.set_level(logging.DEBUG, logger="traigent")
    key_check.error = UNREACHABLE
    client = _client(max_queue_size=2)
    for index in range(3):
        _trace(client, f"trace_{index}")
    result = client.flush()
    assert (result.items_sent, result.items_pending) == (0, 2)
    assert result.items_dropped >= 1 and result.success is False
    assert ingest.batches == []
    _no_secret(caplog, client)


def test_waiting_traces_are_sent_once_when_the_key_check_is_back(
    key_check, ingest, caplog
):
    caplog.set_level(logging.DEBUG, logger="traigent")
    key_check.error = UNREACHABLE
    client = _client()
    _trace(client, "trace_1")
    _trace(client, "trace_2")
    assert client.flush().items_pending == 2
    key_check.error = None
    result = client.flush()
    client.flush()
    assert (result.items_sent, result.items_pending, result.items_dropped) == (2, 0, 0)
    assert ingest.batches == [["trace_1", "trace_2"]]
    _no_secret(caplog, client)


@pytest.mark.parametrize(
    ("options", "error", "reason", "message"),
    [
        (
            {"api_key": None, "jwt_token": TOKEN},
            None,
            "credential_not_cleared",
            "user-login",
        ),
        ({}, REFUSED, "credential_refused", "refused this credential"),
    ],
    ids=["user-login-token", "refused-key"],
)
def test_a_credential_that_is_never_cleared_is_counted_as_dropped(
    key_check, ingest, caplog, options, error, reason, message
):
    caplog.set_level(logging.DEBUG, logger="traigent")
    key_check.error = error
    client = _client(**options)
    _trace(client, "trace_1")
    client.flush()
    _trace(client, "trace_2")
    result = client.flush()
    assert (result.items_sent, result.items_pending, result.items_dropped) == (0, 0, 2)
    assert client.get_stats()["dropped_by_reason"] == {reason: 2}
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1 and message in errors[0]
    assert ingest.batches == []
    _no_secret(caplog, client)


def test_direct_creation_raises_when_the_key_check_refuses(key_check, ingest):
    key_check.error = REFUSED
    config = ObservabilityConfig(
        backend_origin=ORIGIN, api_key=SECRET, enable_atexit_flush=False
    )
    with pytest.raises(client_mod.AuthenticationError, match="refused this credential"):
        ObservabilityClient(config)


@pytest.mark.parametrize(
    ("switch", "value"),
    [("offline_mode", True), ("_credential_egress_disabled", True)],
)
def test_a_batch_switched_off_after_queueing_is_suppressed_not_sent(
    key_check, ingest, switch, value
):
    client = _client()
    _trace(client, "trace_1")
    setattr(client.config if switch == "offline_mode" else client, switch, value)
    result = client._transport.flush()
    assert (result.items_sent, result.items_suppressed) == (0, 1)
    assert ingest.batches == []


def test_optimization_only_latched_after_queueing_is_suppressed_not_sent(
    key_check, ingest, monkeypatch
):
    client = _client()
    _trace(client, "trace_1")
    monkeypatch.setattr(client_mod.oo_egress, "is_active", lambda *a, **k: True)
    result = client._transport.flush()
    assert (result.items_sent, result.items_suppressed) == (0, 1)
    assert ingest.batches == []


def test_a_key_restricted_to_optimization_only_is_suppressed(key_check, ingest):
    key_check.restricted = True
    client = _client()
    _trace(client, "trace_1")
    result = client._transport.flush()
    assert (result.items_sent, result.items_suppressed, result.items_pending) == (
        0,
        1,
        0,
    )
    assert ingest.batches == []
