"""Without a configured project id the client uses the project of its API key."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
import time
from dataclasses import replace
from urllib import error

import pytest

from traigent.cloud.key_project import reset_answers
from traigent.observability import (
    ObservabilityClient,
    ObservabilityConfig,
)
from traigent.observability import client as client_mod
from traigent.observability import decorators, observe
from traigent.utils.exceptions import AuthenticationError, ProjectRequiredError

ORIGIN = "https://backend.example"
QUESTION = f"{ORIGIN}/api/v1/auth/context"
ROOT = f"{ORIGIN}/api/v1beta/observability"
PROJECT = f"{ORIGIN}/api/v1beta/projects/project_of_key/observability"


@pytest.fixture(autouse=True)
def _connected(monkeypatch):
    for name in ("TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE", "TRAIGENT_MOCK_LLM"):
        monkeypatch.setenv(name, "false")
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.delenv("TRAIGENT_DISABLE_TELEMETRY", raising=False)
    monkeypatch.setattr(
        client_mod.oo_egress, "_trace_egress_decision", lambda *a, **k: True
    )
    monkeypatch.setattr(
        client_mod,
        "CLOUD_API_RETRY_CONFIG",
        replace(client_mod.CLOUD_API_RETRY_CONFIG, max_attempts=1),
    )
    reset_answers()
    yield
    reset_answers()


class _Response:
    status = 200
    headers: dict = {}

    def __init__(self, body: dict) -> None:
        self._body = json.dumps(body).encode()

    def __enter__(self):
        self._unread = self._body
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount: int = -1) -> bytes:
        if amount < 0:
            amount = len(self._unread)
        chunk, self._unread = self._unread[:amount], self._unread[amount:]
        return chunk


class _Backend:
    """Records every request; answers the question per API key."""

    def __init__(self, monkeypatch) -> None:
        self.requests: list = []
        self.projects = {"key-a": "project_of_key"}
        self.failures: list = []  # status codes or exceptions for the question
        self.release = threading.Event()
        self.release.set()
        backend = self

        def open_request(client, http_request, timeout=None):
            return backend.answer(http_request)

        monkeypatch.setattr(ObservabilityClient, "_open_http_request", open_request)

    def answer(self, http_request):
        self.requests.append(http_request)
        if http_request.full_url != QUESTION:
            return _Response({"data": {"id": "trace_1", "name": "t"}})
        assert self.release.wait(5)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            raise error.HTTPError(QUESTION, failure, "no", {}, io.BytesIO(b""))
        bound = self.projects.get(http_request.get_header("X-api-key"))
        return _Response({"data": {"credential": {"bound_project_id": bound}}})

    @property
    def urls(self) -> list[str]:
        return [item.full_url for item in self.requests]

    @property
    def questions(self) -> int:
        return self.urls.count(QUESTION)


@pytest.fixture
def backend(monkeypatch):
    fake = _Backend(monkeypatch)
    yield fake
    fake.release.set()
    assert not [url for url in fake.urls if url.startswith(ROOT)]


def _client(api_key: str = "key-a", **options) -> ObservabilityClient:
    options.setdefault("tenant_id", "tenant_1")
    config = ObservabilityConfig(
        backend_origin=ORIGIN,
        api_key=api_key,
        max_buffer_age=60.0,
        enable_atexit_flush=False,
        **options,
    )
    return ObservabilityClient(config)


def _trace(client: ObservabilityClient, trace_id: str) -> None:
    client.start_trace("t", trace_id=trace_id)
    client.end_trace(trace_id)


def test_configured_project_is_used_without_asking(backend):
    client = _client(project_id="configured")
    _trace(client, "trace_1")
    assert client.flush().items_sent == 1
    assert backend.urls == [
        f"{ORIGIN}/api/v1beta/projects/configured/observability/ingest"
    ]


def test_project_of_the_key_is_used_for_ingest_and_reads(backend):
    client = _client()
    _trace(client, "trace_1")
    assert client.flush().items_sent == 1
    client._request_json("GET", "/traces/trace_1")
    assert backend.urls == [
        QUESTION,
        f"{PROJECT}/ingest",
        f"{PROJECT}/traces/trace_1",
    ]
    question = backend.requests[0]
    assert question.get_method() == "GET"
    assert question.get_header("X-api-key") == "key-a"
    assert "tenant_1" in question.headers.values()


def test_key_without_a_project_stops_the_client_with_one_message(backend, caplog):
    with pytest.raises(
        ProjectRequiredError, match="TRAIGENT_PROJECT_ID or pass project_id="
    ):
        _client("key-tenant-wide")
    with pytest.raises(ProjectRequiredError, match="project id is required") as raised:
        _client("key-tenant-wide")
    assert backend.urls == [QUESTION]
    assert "key-tenant-wide" not in str(raised.value) + caplog.text


def _observed_default_client(monkeypatch, api_key: str):
    """``observe`` with the client the SDK creates for itself."""
    monkeypatch.setenv("TRAIGENT_API_KEY", api_key)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", ORIGIN)
    monkeypatch.setattr(decorators, "_default_client", None)

    @observe()
    def users_function(value: int) -> int:
        return value * 2

    return users_function


def _one_error(caplog) -> str:
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1, [r.getMessage() for r in errors]
    return errors[0].getMessage()


@pytest.mark.parametrize(
    ("status", "reason", "message"),
    [
        (None, "project_id_required", "project id is required"),
        (401, "credential_refused", "refused this credential"),
        (403, "credential_refused", "refused this credential"),
    ],
)
def test_decorated_function_still_returns_with_an_unusable_key(
    backend, monkeypatch, caplog, status, reason, message
):
    if status:
        backend.failures = [status]
    users_function = _observed_default_client(monkeypatch, "key-tenant-wide")

    assert [users_function(1), users_function(2)] == [2, 4]
    client = decorators.get_default_observability_client()
    result = client.flush()

    assert (result.items_dropped, result.items_pending, result.items_sent) == (2, 0, 0)
    assert client.get_stats()["dropped_by_reason"] == {reason: 2}
    assert message in _one_error(caplog)
    assert backend.urls == [QUESTION]


def test_decorated_function_still_returns_with_a_late_answer(
    backend, monkeypatch, caplog
):
    monkeypatch.setattr(client_mod, "_PROJECT_ASK_WAIT_SECONDS", 0.01)
    backend.release.clear()
    users_function = _observed_default_client(monkeypatch, "key-tenant-wide")

    assert users_function(1) == 2
    client = decorators.get_default_observability_client()
    backend.release.set()
    first = client.flush()
    assert users_function(2) == 4
    second = client.flush()

    assert (first.items_dropped, second.items_dropped) == (1, 2)
    assert second.items_pending == 0 and second.success is False
    assert "project id is required" in _one_error(caplog)
    assert backend.urls == [QUESTION]


def test_direct_client_with_a_late_answer_does_not_raise_afterwards(
    backend, monkeypatch, caplog
):
    monkeypatch.setattr(client_mod, "_PROJECT_ASK_WAIT_SECONDS", 0.01)
    backend.release.clear()
    client = _client("key-tenant-wide")
    _trace(client, "trace_1")
    backend.release.set()
    assert client.flush().items_dropped == 1
    _trace(client, "trace_2")
    assert client.flush().items_dropped == 2
    assert client.get_stats()["dropped_by_reason"] == {"project_id_required": 2}
    assert "project id is required" in _one_error(caplog)


@pytest.mark.parametrize("status", [401, 403])
def test_direct_creation_raises_for_a_refused_key(backend, status):
    backend.failures = [status]
    for _ in range(2):
        with pytest.raises(AuthenticationError, match="refused this credential"):
            _client()
    assert backend.urls == [QUESTION]


@pytest.mark.parametrize("failure", [OSError("down"), 503, 429])
def test_failed_question_keeps_the_traces_and_is_asked_again(backend, failure):
    backend.failures = [failure, failure]
    client = _client()
    _trace(client, "trace_1")
    first = client.flush()
    assert (first.items_pending, first.items_dropped, first.items_sent) == (1, 0, 0)
    second = client.flush()
    assert (second.items_pending, second.items_sent) == (0, 1)
    assert backend.urls == [QUESTION, QUESTION, QUESTION, f"{PROJECT}/ingest"]


@pytest.mark.parametrize("status", [401, 403])
def test_refused_key_is_not_asked_again_and_its_traces_are_counted(
    backend, monkeypatch, status, caplog
):
    monkeypatch.setattr(client_mod, "_PROJECT_ASK_WAIT_SECONDS", 0.01)
    backend.release.clear()
    backend.failures = [status]
    client = _client()
    _trace(client, "trace_1")
    _trace(client, "trace_2")
    backend.release.set()
    client.flush()
    _trace(client, "trace_3")
    result = client.flush()
    assert (result.items_dropped, result.items_pending, result.items_sent) == (3, 0, 0)
    assert client.get_stats()["dropped_by_reason"] == {"credential_refused": 3}
    message = _one_error(caplog)
    assert "refused this credential" in message
    assert "project id is required" not in message
    assert "key-a" not in caplog.text
    assert backend.urls == [QUESTION]


def test_queue_limit_holds_while_the_question_fails(backend):
    backend.failures = [503] * 20
    client = _client(max_queue_size=2)
    for index in range(4):
        _trace(client, f"trace_{index}")
    result = client.flush()
    assert result.items_pending == 2
    assert result.items_dropped >= 2
    assert client.get_stats()["queue_depth"] == 2
    assert set(backend.urls) == {QUESTION}


@pytest.mark.parametrize(
    "variable",
    ["TRAIGENT_OFFLINE_MODE", "TRAIGENT_DISABLE_TELEMETRY", "TRAIGENT_MOCK_LLM"],
)
def test_nothing_is_asked_when_sending_is_off(backend, monkeypatch, variable):
    monkeypatch.setenv(variable, "true")
    client = _client()
    _trace(client, "trace_1")
    result = client.flush()
    assert (result.items_sent, result.items_dropped) == (0, 0)
    assert backend.urls == []


def test_nothing_is_asked_in_optimization_only_mode(backend, monkeypatch):
    monkeypatch.setattr(client_mod.oo_egress, "is_active", lambda *a, **k: True)
    client = _client("key-tenant-wide")
    _trace(client, "trace_1")
    client.flush()
    assert backend.urls == []


def test_nothing_is_asked_with_a_key_the_trace_gate_has_not_cleared(
    backend, monkeypatch
):
    monkeypatch.setattr(
        client_mod.oo_egress, "_trace_egress_decision", lambda *a, **k: False
    )
    client = _client()
    _trace(client, "trace_1")
    result = client.flush()
    assert (result.items_pending, result.items_sent) == (1, 0)
    assert backend.urls == []


def test_two_keys_never_share_a_project(backend):
    backend.projects["key-b"] = "project_b"
    first, second = _client("key-a"), _client("key-b")
    _trace(first, "trace_1")
    _trace(second, "trace_2")
    first.flush()
    second.flush()
    assert backend.urls == [
        QUESTION,
        QUESTION,
        f"{PROJECT}/ingest",
        f"{ORIGIN}/api/v1beta/projects/project_b/observability/ingest",
    ]


def test_a_changed_key_is_asked_again_and_never_sends_to_the_old_project(backend):
    backend.projects["key-b"] = "project_b"
    client = _client()
    _trace(client, "trace_1")
    client.config.api_key = "key-b"  # pragma: allowlist secret
    result = client.flush()
    assert result.items_sent == 0
    assert backend.urls == [QUESTION, QUESTION]


def test_traces_sent_at_the_same_time_ask_once(backend, monkeypatch):
    monkeypatch.setattr(client_mod, "_PROJECT_ASK_WAIT_SECONDS", 0.01)
    backend.release.clear()
    clients = [_client(), _client()]
    for index, client in enumerate(clients):
        _trace(client, f"trace_{index}")
    senders = [threading.Thread(target=client.flush) for client in clients]
    for sender in senders:
        sender.start()
    time.sleep(0.1)
    backend.release.set()
    for sender in senders:
        sender.join(5)
    assert backend.urls == [QUESTION, f"{PROJECT}/ingest", f"{PROJECT}/ingest"]


@pytest.mark.parametrize("answer", ["..", "", 7])
def test_an_unusable_project_answer_is_not_used(backend, answer):
    backend.projects["key-a"] = answer
    client = _client()
    _trace(client, "trace_1")
    result = client.flush()
    assert (result.items_pending, result.items_sent) == (1, 0)
    assert set(backend.urls) == {QUESTION}


def test_exit_warning_counts_traces_dropped_for_lack_of_a_project(
    backend, monkeypatch, capsys
):
    monkeypatch.setattr(client_mod, "_PROJECT_ASK_WAIT_SECONDS", 0.01)
    backend.release.clear()
    client = _client("key-tenant-wide")
    _trace(client, "trace_1")
    backend.release.set()
    client._atexit_close()
    assert "1 observability trace(s) were not delivered" in capsys.readouterr().err


def _hold_the_question(backend, monkeypatch) -> tuple[threading.Event, threading.Event]:
    """Block the question; return the events "it was asked" and "it ended"."""
    asked, ended = threading.Event(), threading.Event()
    answer = backend.answer

    def held(http_request):
        if http_request.full_url != QUESTION:
            return answer(http_request)
        asked.set()
        try:
            return answer(http_request)
        finally:
            ended.set()

    monkeypatch.setattr(backend, "answer", held)
    # A client that waited would now outlast the blocked question.
    monkeypatch.setattr(client_mod, "_PROJECT_ASK_WAIT_SECONDS", 60.0)
    backend.release.clear()
    return asked, ended


def _release_and_deliver(backend) -> None:
    backend.release.set()
    client = decorators.get_default_observability_client()
    assert client.flush().items_sent == 1
    assert backend.urls == [QUESTION, f"{PROJECT}/ingest"]


def test_decorated_function_does_not_wait_for_the_project(backend, monkeypatch):
    asked, ended = _hold_the_question(backend, monkeypatch)
    users_function = _observed_default_client(monkeypatch, "key-a")

    assert users_function(1) == 2
    assert asked.wait(5)
    assert not ended.is_set()
    _release_and_deliver(backend)


def test_decorated_async_function_does_not_wait_for_the_project(backend, monkeypatch):
    asked, ended = _hold_the_question(backend, monkeypatch)
    monkeypatch.setenv("TRAIGENT_API_KEY", "key-a")
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", ORIGIN)
    monkeypatch.setattr(decorators, "_default_client", None)

    @observe()
    async def users_function(value: int) -> int:
        return value * 2

    assert asyncio.run(users_function(1)) == 2
    assert asked.wait(5)
    assert not ended.is_set()
    _release_and_deliver(backend)


def test_direct_creation_waits_for_the_answer_and_raises(backend):
    backend.failures = [401]
    backend.release.clear()
    later = threading.Timer(0.2, backend.release.set)
    later.start()
    try:
        with pytest.raises(AuthenticationError, match="refused this credential"):
            _client()
    finally:
        later.cancel()
