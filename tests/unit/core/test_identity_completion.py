"""Run identity completion: when a run asks for it, how it retries, how it never hurts.

The run tests use the real decorator, orchestrator, session manager and request
method; only the session calls and ``requests.Session.post`` are fakes. No socket is opened.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import signal
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import requests

import traigent
from traigent.api.functions import with_usage
from traigent.api.types import OptimizationStatus
from traigent.cloud.auth import AuthManager
from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.cloud.session_types import SessionCreationResult
from traigent.core import run_identity_completion as completion
from traigent.core.backend_session_manager import BackendSessionManager
from traigent.core.orchestrator import OptimizationOrchestrator
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.identity.keys import (
    ContentIdentityKeys,
    clear_content_identity_keys,
    set_content_identity_keys,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.utils.callbacks import OptimizationCallback
from traigent.utils.example_manifest import SPLIT_TEST, declare_split

_KEY = "tg_" + "z" * 61  # pragma: allowlist secret
_RUN_REF = "experiment_run_" + "a1" * 16
_SESSION = "session-IDCANARY"
_SERVER_CANARY = "SERVERTEXTCANARY"
_VECTORS = json.loads(
    (
        Path(__file__).parents[1]
        / "identity"
        / "fixtures"
        / "content_identity_v1_vectors.json"
    ).read_text(encoding="utf-8")
)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "100.0")
    for name in (
        "TRAIGENT_API_KEY",
        "TRAIGENT_PROJECT_ID",
        "TRAIGENT_REQUIRE_CLOUD",
        "TRAIGENT_REQUIRE_RUN_ID",
        "TRAIGENT_OFFLINE",
        "TRAIGENT_OFFLINE_MODE",
        "TRAIGENT_OPTIMIZATION_ONLY",
        "TRAIGENT_CONTENT_IDENTITY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def _no_socket(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("real network access")

    monkeypatch.setattr(socket.socket, "connect", _no_socket)
    yield
    clear_content_identity_keys()


@pytest.fixture
def grant() -> None:
    row = _VECTORS["key_derivation"][0]
    set_content_identity_keys(
        ContentIdentityKeys.from_grant(
            {
                "tenant_id": row["tenant_id"],
                "kid": row["key_id"],
                "example_id_key": row["example_id_key_hex"],
                "example_version_key": row["example_version_key_hex"],
                "encoding": "hex",
            }
        )
    )


class _Response:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status_code = status
        self.headers: dict[str, str] = {}
        self.text = _SERVER_CANARY
        self._body = body

    def json(self) -> Any:
        if self._body is None:
            raise ValueError(_SERVER_CANARY)
        return self._body


def _state(state: str) -> _Response:
    data = {"record_state": state, "reasons": [_SERVER_CANARY]}
    return _Response(200, {"success": True, "message": _SERVER_CANARY, "data": data})


class _Backend:
    """Records, in one list, the session calls and every POST of the run."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        answer: _Response | None = None,
        finalizes: bool = True,
        on_complete: Any = None,
    ) -> None:
        self.events: list[str] = []
        self.completions: list[tuple[str, dict[str, Any]]] = []
        self.create_kwargs: dict[str, Any] = {}

        async def _accept(_self: Any, _api_key: str) -> None:
            return None

        monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept)
        real = BackendIntegratedClient(api_key=_KEY)
        client = Mock(spec=BackendIntegratedClient)
        client.project_id = None
        client.auth_manager = Mock(has_api_key=Mock(return_value=True))
        client.auth = None
        self.client = client

        def _create(*_args: Any, **kwargs: Any) -> SessionCreationResult:
            self.events.append("create")
            self.create_kwargs = kwargs
            return SessionCreationResult.connected(
                session_id=_SESSION, project_id="proj-1"
            )

        def _finalize(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            self.events.append("finalize")
            if not finalizes:
                raise requests.ConnectionError("gone")
            return {"success": True}

        def _post(url: str, **kwargs: Any) -> _Response:
            if url.endswith("/identity-binding/complete"):
                self.events.append("complete")
                self.completions.append((url, kwargs))
                if on_complete is not None:
                    on_complete()
                return answer or _state("complete")
            link = kwargs["json"]
            self.events.append(f"link:{link['phase']}")
            data = {link["phase"]: {"snapshot_id": link["snapshot_id"]}}
            return _Response(
                200, {"success": True, "message": "Run snapshot links", "data": data}
            )

        slots = itertools.count()
        client.request_trial_slot.side_effect = lambda _session: f"trial-{next(slots)}"
        client.register_trial_start.return_value = True
        client.submit_result.return_value = True
        client.create_session.side_effect = _create
        client.finalize_session_sync.side_effect = _finalize
        client.get_session_mapping.return_value = Mock(
            experiment_run_id=_RUN_REF, experiment_id="experiment-1"
        )
        client.record_run_snapshot_link.side_effect = real.record_run_snapshot_link
        client.request_identity_completion.side_effect = (
            real.request_identity_completion
        )
        monkeypatch.setattr(
            BackendSessionManager,
            "create_backend_client",
            staticmethod(lambda _config: client),
        )
        monkeypatch.setattr(requests.Session, "post", staticmethod(_post))


def _agent(
    tmp_path: Path, *, agent: Any = None, dataset: Any = None, **execution: Any
) -> Any:
    def _answer(text: str) -> Any:
        if agent is not None:
            agent()
        return with_usage("yes", total_cost=0.0)

    decorate = traigent.optimize(
        eval_dataset=dataset
        or Dataset([EvaluationExample({"text": "q"}, "yes")], name="identity"),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=lambda prediction, expected: float(prediction == expected),
        execution=execution,
    )
    return decorate(_answer)


def _run(
    tmp_path: Path, *, agent: Any = None, dataset: Any = None, **execution: Any
) -> Any:
    decorated = _agent(tmp_path, agent=agent, dataset=dataset, **execution)
    return decorated.optimize_sync(algorithm="grid", max_trials=2)


@pytest.mark.usefixtures("grant")
def test_completion_follows_the_end_link_and_the_finalize(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    result = _run(tmp_path, snapshot_store=LocalDirStore(tmp_path / "store"))

    assert "content_identity" in backend.create_kwargs
    assert backend.events == [
        "create",
        "link:start",
        "link:end",
        "finalize",
        "complete",
    ]
    assert result.metadata["identity_record_state"] == "complete"
    url, kwargs = backend.completions[0]
    assert url.endswith(f"/sessions/{_SESSION}/identity-binding/complete")
    assert "json" not in kwargs and "data" not in kwargs
    assert kwargs["allow_redirects"] is False


def test_a_run_without_a_grant_sends_nothing_new(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _Backend(monkeypatch)
    result = _run(tmp_path, snapshot_store=None)

    assert "content_identity" not in backend.create_kwargs
    assert backend.events == ["create", "finalize"]
    assert "identity_record_state" not in result.metadata


@pytest.mark.usefixtures("grant")
def test_a_failed_run_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom() -> None:
        raise ValueError("agent failed")

    backend = _Backend(monkeypatch)
    result = _run(tmp_path, agent=_boom, snapshot_store=None)

    assert result.status == OptimizationStatus.FAILED
    assert "complete" not in backend.events
    assert "identity_record_state" not in result.metadata


@pytest.mark.usefixtures("grant")
def test_an_unacknowledged_finalize_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    backend = _Backend(monkeypatch, finalizes=False)
    result = _run(tmp_path, snapshot_store=None)

    assert "finalize" in backend.events and "complete" not in backend.events
    assert "identity_record_state" not in result.metadata


@pytest.mark.usefixtures("grant")
def test_a_draft_record_is_said_once_and_leaves_the_run_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    backend = _Backend(monkeypatch, answer=_state("draft"))
    with caplog.at_level(logging.DEBUG, logger=completion.__name__):
        result = _run(tmp_path, snapshot_store=None)

    assert backend.events.count("complete") == 1
    assert result.status == OptimizationStatus.COMPLETED
    assert result.metadata["identity_record_state"] == "draft"
    ours = [r for r in caplog.records if r.name == completion.__name__]
    assert [r.levelno for r in ours] == [logging.WARNING]
    assert "still a draft" in ours[0].getMessage()


def _orchestrator(**overrides: Any) -> Any:
    fake = SimpleNamespace(
        _identity_completion_started=False,
        _content_identity_declared=True,
        _finalize_acknowledged=True,
        _identity_record_state=None,
        _status=OptimizationStatus.COMPLETED,
        _stop_reason=None,
        traigent_config=SimpleNamespace(privacy_enabled=False),
        backend_session_manager=Mock(),
    )
    fake.backend_session_manager.send_identity_completion.return_value = (
        True,
        200,
        "complete",
    )
    fake._note_identity_record_state = lambda state: setattr(
        fake, "_identity_record_state", state
    )
    for name, value in overrides.items():
        setattr(fake, name, value)
    return fake


def _complete(fake: Any) -> dict[str, Any]:
    result = SimpleNamespace(metadata={})
    asyncio.run(
        OptimizationOrchestrator._complete_identity_record(fake, result, _SESSION)
    )
    return result.metadata


@pytest.mark.parametrize(
    "overrides",
    [
        {"_content_identity_declared": False},
        {"_finalize_acknowledged": False},
        {"traigent_config": SimpleNamespace(privacy_enabled=True)},
        {"_status": OptimizationStatus.FAILED},
        {"_status": OptimizationStatus.CANCELLED},
        {"_stop_reason": "timeout"},
        {"_stop_reason": "user_cancelled"},
        {"_stop_reason": "error"},
        {"_stop_reason": "vendor_error"},
        {"_stop_reason": "network_error"},
        {"_stop_reason": "no_usage_captured"},
        {"_stop_reason": "safety_constraint"},
        {"_stop_reason": "safety_constraint_insufficient_evidence"},
    ],
)
def test_an_ineligible_run_asks_for_nothing(overrides: dict[str, Any]) -> None:
    fake = _orchestrator(**overrides)
    assert _complete(fake) == {}
    fake.backend_session_manager.send_identity_completion.assert_not_called()


@pytest.mark.parametrize("reason", sorted(map(str, completion.COMPLETION_STOP_REASONS)))
def test_a_normal_stop_asks_once(reason: str) -> None:
    fake = _orchestrator(_stop_reason=None if reason == "None" else reason)
    assert _complete(fake) == {"identity_record_state": "complete"}
    # A second finalization of the same run keeps the answer and sends nothing.
    assert _complete(fake) == {"identity_record_state": "complete"}
    fake.backend_session_manager.send_identity_completion.assert_called_once()


@pytest.mark.parametrize(
    "guard",
    ["offline", "untracked", "closed_by_backend", "no_client", "no_session"],
)
def test_the_manager_keeps_the_finalize_guards(guard: str) -> None:
    manager = BackendSessionManager.__new__(BackendSessionManager)
    manager._backend_client = None if guard == "no_client" else Mock()
    manager._backend_tracking_enabled = guard != "untracked"
    manager._no_egress = guard == "offline"
    manager._traigent_config = None
    manager._remote_completed_sessions = (
        {_SESSION} if guard == "closed_by_backend" else set()
    )
    session_id = None if guard == "no_session" else _SESSION

    assert manager.send_identity_completion(session_id, 1.0) is None


# ---- the sequence: retries, limits, logs


class _Clock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 0.0
        self.delays: list[float] = []

        async def _sleep(seconds: float) -> None:
            self.delays.append(seconds)
            self.now += seconds

        monkeypatch.setattr(completion, "_now", lambda: self.now)
        monkeypatch.setattr(completion, "_sleep", _sleep)


def _sequence(
    answers: list[Any], *, clock: _Clock | None = None, takes: float = 0.0
) -> tuple[list[str | None], list[float]]:
    """States noted and the per-request limits handed out."""
    states: list[str | None] = []
    limits: list[float] = []
    remaining = iter(answers)

    def _send(_session: str, seconds: float) -> Any:
        limits.append(seconds)
        if clock is not None:
            clock.now += min(takes, seconds)
        return next(remaining)

    manager = SimpleNamespace(send_identity_completion=_send)
    asyncio.run(completion.complete_identity_record(manager, _SESSION, states.append))
    return states, limits


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


_DONE = (True, 200, "complete")


@pytest.mark.parametrize("first", [409, 500, 502, 503, 504, None])
def test_a_passing_failure_is_retried(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    first: int | None,
) -> None:
    clock = _Clock(monkeypatch)
    states, limits = _sequence([(True, first, None), _DONE])

    assert states == ["unknown", "complete"]
    assert len(limits) == 2 and clock.delays == [1.0]
    assert _warnings(caplog) == []


@pytest.mark.parametrize("status", [0, 200, 302, 400, 401, 403, 404, 422, 501])
def test_another_answer_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    clock = _Clock(monkeypatch)
    states, limits = _sequence([(True, status, None), _DONE])

    assert states == ["unknown"]
    assert len(limits) == 1 and clock.delays == []
    assert len(_warnings(caplog)) == 1 and "not confirmed" in _warnings(caplog)[0]


def test_a_conflict_follows_the_schedule_and_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _Clock(monkeypatch)
    states, limits = _sequence([(True, 409, None)] * 10)

    assert clock.delays == [1.0, 2.0, 4.0, 8.0, 12.0] and len(limits) == 6
    assert states == ["unknown"] and len(_warnings(caplog)) == 1


@pytest.mark.parametrize("status", [503, None])
def test_server_and_transport_errors_are_retried_twice_only(
    monkeypatch: pytest.MonkeyPatch, status: int | None
) -> None:
    clock = _Clock(monkeypatch)
    _states, limits = _sequence([(True, status, None)] * 10)

    assert len(limits) == 3 and clock.delays == [1.0, 2.0]


def test_the_overall_limit_bounds_requests_and_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock(monkeypatch)
    _states, limits = _sequence([(True, 409, None)] * 10, clock=clock, takes=10.5)

    assert clock.now <= completion.IDENTITY_COMPLETION_TOTAL_SECONDS
    assert max(limits) == 10.0 and limits[-1] < 10.0
    assert len(limits) < 6


def test_a_run_with_nothing_to_send_leaves_no_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    states, _limits = _sequence([None])
    assert states == ["unknown", None] and _warnings(caplog) == []


def test_a_refusal_before_sending_leaves_no_state_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    states, limits = _sequence([(False, None, None), _DONE])
    assert states == ["unknown", None] and len(limits) == 1
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "answer",
    [
        _Response(403, {"error": _SERVER_CANARY}),
        _Response(200, {"success": True, "data": {"record_state": _SERVER_CANARY}}),
        _Response(200),
        _state("draft"),
    ],
)
@pytest.mark.usefixtures("grant")
def test_no_server_text_or_session_id_is_logged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    answer: _Response,
) -> None:
    _Backend(monkeypatch, answer=answer)
    with caplog.at_level(logging.DEBUG):
        _run(tmp_path, snapshot_store=None)

    ours = [
        r
        for r in caplog.records
        if r.name == completion.__name__ or "identity record" in r.getMessage().lower()
    ]
    assert len(ours) == 1
    leaked = any(
        canary in r.getMessage() for r in ours for canary in (_SERVER_CANARY, _SESSION)
    )
    assert not leaked, "server text or a session id reached the log"


# ---- a stalled request


class _Stall:
    def __init__(self) -> None:
        self.release = threading.Event()

    def send_identity_completion(self, _session: str, _seconds: float) -> Any:
        self.release.wait(10)
        return _DONE


async def _ticks_until(task: asyncio.Task[None]) -> int:
    ticks = 0
    while not task.done():
        await asyncio.sleep(0.01)
        ticks += 1
    return ticks


def test_a_hanging_request_blocks_neither_the_loop_nor_past_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(completion, "IDENTITY_COMPLETION_REQUEST_SECONDS", 0.2)
    monkeypatch.setattr(completion, "IDENTITY_COMPLETION_TOTAL_SECONDS", 0.3)
    stall = _Stall()
    states: list[str | None] = []

    async def _main() -> int:
        task = asyncio.create_task(
            completion.complete_identity_record(stall, _SESSION, states.append)
        )
        return await asyncio.wait_for(_ticks_until(task), 5)

    try:
        assert asyncio.run(_main()) >= 5
    finally:
        stall.release.set()
    assert states == ["unknown"]


def test_cancelling_stops_the_wait_at_once() -> None:
    stall = _Stall()
    states: list[str | None] = []

    async def _main() -> None:
        task = asyncio.create_task(
            completion.complete_identity_record(stall, _SESSION, states.append)
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)

    try:
        asyncio.run(_main())
    finally:
        stall.release.set()
    assert states == ["unknown"]


# ---- an interrupt after the run is finalized


class _Interrupted:
    """A run whose completion request stays open while ``interrupt`` happens."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.interrupt: Any = None
        self.loop: Any = None
        self.release = threading.Event()
        self.waited_out = False
        # Longer than ``_open`` stays open: only an interrupt ends the wait early.
        monkeypatch.setattr(completion, "IDENTITY_COMPLETION_REQUEST_SECONDS", 40.0)
        self.backend = _Backend(monkeypatch, on_complete=self._open)
        self.local_finalizes: list[Any] = []
        self.traces: list[Any] = []
        self.completed: list[Any] = []
        finalize_local = BackendSessionManager.finalize_local_session
        submit_traces = OptimizationOrchestrator._submit_workflow_traces

        def _finalize_local(manager: Any, *args: Any, **kwargs: Any) -> Any:
            self.local_finalizes.append(args)
            return finalize_local(manager, *args, **kwargs)

        async def _submit_traces(orchestrator: Any, session_id: Any) -> Any:
            self.traces.append(session_id)
            self.loop = asyncio.get_running_loop()
            return await submit_traces(orchestrator, session_id)

        monkeypatch.setattr(
            BackendSessionManager, "finalize_local_session", _finalize_local
        )
        monkeypatch.setattr(
            OptimizationOrchestrator, "_submit_workflow_traces", _submit_traces
        )
        completed = self.completed

        class _Completed(OptimizationCallback):
            def on_optimization_start(self, *_args: Any) -> None:
                pass

            def on_trial_start(self, *_args: Any) -> None:
                pass

            def on_trial_complete(self, *_args: Any) -> None:
                pass

            def on_optimization_complete(self, result: Any) -> None:
                completed.append(result)

        self.options: dict[str, Any] = {
            "algorithm": "grid",
            "max_trials": 2,
            "callbacks": [_Completed()],
        }
        self.func = _agent(tmp_path, snapshot_store=LocalDirStore(tmp_path / "store"))

    def _open(self) -> None:
        self.interrupt()
        self.waited_out = not self.release.wait(30)

    def assert_finalized_once(self) -> None:
        assert self.backend.events == [
            "create",
            "link:start",
            "link:end",
            "finalize",
            "complete",
        ]
        assert len(self.local_finalizes) == 1
        assert len(self.traces) == 1
        assert [r.status for r in self.completed] == [OptimizationStatus.COMPLETED]

    def assert_completed(self, result: Any) -> None:
        assert not self.waited_out
        assert result.status == OptimizationStatus.COMPLETED
        assert result.stop_reason != "user_cancelled"
        assert result.metadata["identity_record_state"] == "unknown"
        notified = self.completed[0]
        assert result.optimization_id == notified.optimization_id
        assert [t.trial_id for t in result.trials] == [
            t.trial_id for t in notified.trials
        ]
        self.assert_finalized_once()


def _sigint() -> None:
    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)


@pytest.fixture
def sigint_handler() -> Any:
    previous = signal.getsignal(signal.SIGINT)

    def _install(handler: Any) -> None:
        assert threading.current_thread() is threading.main_thread()
        signal.signal(signal.SIGINT, handler)

    yield _install
    signal.signal(signal.SIGINT, previous)


@pytest.mark.usefixtures("grant")
def test_cancelling_the_wait_leaves_an_async_run_completed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _Interrupted(monkeypatch, tmp_path)

    async def _main() -> Any:
        loop = asyncio.get_running_loop()
        task = loop.create_task(run.func.optimize(**run.options))
        run.interrupt = lambda: loop.call_soon_threadsafe(task.cancel)
        return await task

    try:
        run.assert_completed(asyncio.run(_main()))
    finally:
        run.release.set()


@pytest.mark.usefixtures("grant")
def test_ctrl_c_during_the_wait_leaves_a_sync_run_completed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sigint_handler: Any
) -> None:
    run = _Interrupted(monkeypatch, tmp_path)
    run.interrupt = _sigint
    sigint_handler(signal.default_int_handler)

    try:
        run.assert_completed(run.func.optimize_sync(**run.options))
    finally:
        run.release.set()


@pytest.mark.usefixtures("grant")
def test_a_keyboard_interrupt_of_the_event_loop_is_still_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _raise() -> None:
        raise KeyboardInterrupt

    run = _Interrupted(monkeypatch, tmp_path)
    # From a loop callback, so it is always raised while the run is waiting.
    run.interrupt = lambda: run.loop.call_soon_threadsafe(_raise)

    try:
        with pytest.raises(KeyboardInterrupt):
            run.func.optimize_sync(**run.options)
    finally:
        run.release.set()
    run.assert_finalized_once()


# ---- never two requests at once


def test_an_unanswered_request_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Clock(monkeypatch)  # no real waits between attempts
    monkeypatch.setattr(completion, "IDENTITY_COMPLETION_REQUEST_SECONDS", 0.1)
    stall = _Stall()
    calls: list[float] = []
    send = stall.send_identity_completion

    def _counted(session_id: str, seconds: float) -> Any:
        calls.append(seconds)
        return send(session_id, seconds)

    manager = SimpleNamespace(send_identity_completion=_counted)
    states: list[str | None] = []
    try:
        asyncio.run(
            completion.complete_identity_record(manager, _SESSION, states.append)
        )
        assert len(calls) == 1
    finally:
        stall.release.set()
    assert states == ["unknown"]


# ---- held-out data declares no content identity


@pytest.mark.usefixtures("grant")
def test_a_held_out_run_carries_no_content_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = Dataset([EvaluationExample({"text": "q"}, "yes")], name="identity")
    declare_split(dataset, SPLIT_TEST)
    backend = _Backend(monkeypatch)

    decorated = _agent(tmp_path, dataset=dataset, snapshot_store=None)
    # What the skill trainer does to score its own test split.
    decorated._skill_rollout_dataset = dataset
    result = decorated.optimize_sync(algorithm="grid", max_trials=2)

    assert "content_identity" not in backend.create_kwargs
    assert result.trials
    assert all("content_identity" not in trial.metadata for trial in result.trials)
    calls = backend.client._submit_trial_result_via_session.call_args_list
    assert len(calls) == len(result.trials)
    assert all("content_identity" not in c.kwargs["metadata"] for c in calls)
    assert "complete" not in backend.events
