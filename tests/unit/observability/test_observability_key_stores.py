"""The stores kept per credential are bounded and survive a fork."""

from __future__ import annotations

import io
import json
import os
import select
import signal
import threading

import pytest

from traigent.cloud import key_project
from traigent.utils import optimization_only_egress as oo

ORIGIN = "https://backend.example"
MANY = 300
LIMIT = 256


@pytest.fixture(autouse=True)
def _connected(monkeypatch):
    for name in ("TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE", "TRAIGENT_MOCK_LLM"):
        monkeypatch.setenv(name, "false")
    for name in ("TRAIGENT_DISABLE_TELEMETRY", "TRAIGENT_OPTIMIZATION_ONLY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", ORIGIN)
    oo.reset_trace_gate()
    key_project.reset_answers()
    yield
    oo.reset_trace_gate()
    key_project.reset_answers()


def _headers(number: int) -> dict[str, str]:
    return {"X-API-Key": f"key-{number}"}


def _answer(http_request) -> io.BytesIO:
    body = {"data": {"credential": {"bound_project_id": "project_1"}}}
    return io.BytesIO(json.dumps(body).encode())


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_child_forked_while_the_question_is_open_can_ask():
    asked, release = threading.Event(), threading.Event()

    def slow(http_request):
        asked.set()
        release.wait(30)
        return _answer(http_request)

    parent = threading.Thread(
        target=key_project.ask_key_project,
        args=(ORIGIN, _headers(1), slow),
        daemon=True,
    )
    parent.start()
    assert asked.wait(5)
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:  # pragma: no cover - runs in the child process
        try:
            answer = key_project.ask_key_project(ORIGIN, _headers(1), _answer)
            os.write(writer, str(answer.project_id).encode())
        finally:
            os._exit(0)
    try:
        os.close(writer)
        ready, _, _ = select.select([reader], [], [], 5)
        got = os.read(reader, 100) if ready else b"no answer in 5 seconds"
    finally:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        os.close(reader)
        release.set()
        parent.join(5)
    assert got == b"project_1"


def test_answers_and_locks_stay_within_the_limit():
    for number in range(MANY):
        key_project.ask_key_project(ORIGIN, _headers(number), _answer)
    assert len(key_project._answers) == LIMIT
    assert len(key_project._locks) <= LIMIT
    assert key_project.known_answer(ORIGIN, _headers(0)) is None
    assert key_project.known_answer(ORIGIN, _headers(MANY - 1)) is not None
    # A forgotten credential just asks again.
    again = key_project.ask_key_project(ORIGIN, _headers(0), _answer)
    assert again.project_id == "project_1"


def test_a_lock_in_use_is_kept_while_other_credentials_push_past_the_limit():
    asked, release = threading.Event(), threading.Event()
    requests: list[str] = []

    def slow(http_request):
        requests.append("asked")
        asked.set()
        release.wait(30)
        return _answer(http_request)

    callers = [
        threading.Thread(
            target=key_project.ask_key_project,
            args=(ORIGIN, _headers(-1), slow),
            daemon=True,
        )
        for _ in range(2)
    ]
    callers[0].start()
    assert asked.wait(5)
    for number in range(MANY):
        key_project.ask_key_project(ORIGIN, _headers(number), _answer)
    callers[1].start()
    release.set()
    for caller in callers:
        caller.join(5)
    assert requests == ["asked"]
    assert key_project._locks == {}


@pytest.fixture
def refusing_key_check(monkeypatch):
    checked: list[str] = []

    def run(key, entry, api_key, base):
        checked.append(api_key)
        entry.box.update(error="invalid API key (HTTP 401)")
        with oo._trace_gate_lock:
            oo._trace_validators.pop(key, None)
            entry.done.set()

    monkeypatch.setattr(oo, "_run_validator", run)
    monkeypatch.setattr(oo, "_TRACE_PREFLIGHT_FAILURE_TTL_S", 0.0)
    return checked


def _decide(number: int) -> bool | None:
    return oo._trace_egress_decision(None, ORIGIN, headers=_headers(number))


def test_refused_keys_stay_within_the_limit_and_an_evicted_one_sends_nothing(
    refusing_key_check,
):
    for number in range(MANY):
        assert _decide(number) is False
    assert len(oo._trace_refused) == LIMIT
    assert oo.trace_key_verdict(None, ORIGIN, headers=_headers(0)) is None
    before = len(refusing_key_check)
    # Forgetting it leads to a new check, never to a cleared key.
    assert _decide(0) is False
    assert len(refusing_key_check) == before + 1
    assert oo.trace_key_verdict(None, ORIGIN, headers=_headers(0)) == "refused"
