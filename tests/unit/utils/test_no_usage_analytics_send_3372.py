"""#3372: no SDK path sends usage analytics, and a run never waits on analytics.

Each former send path is exercised on its own against a transport spy, then
checked without sleeping: no thread ever started (even a short-lived one that has
exited by assertion time), nothing queued on the event loop (``call_soon`` /
``call_later`` / ``call_at``), no new asyncio task, zero sends:

* the orchestrator finalizer (``_finalize_optimization``),
* the run-end hint (``show_upgrade_hint`` / ``IncentiveManager.update_usage_stats``),
* ``traigent local show`` and ``traigent local list``.

Static checks pin that the removed local-analytics code, its anonymous id and the
``enable_usage_analytics`` setting no longer exist anywhere in the package.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import traigent
from traigent.config.types import ExecutionMode, TraigentConfig

KEY = "tg_" + "k" * 61  # synthetic


class _Spy:
    """Transport spy: records every analytics-shaped backend call."""

    calls: list[str] = []

    def __init__(self, *a: Any, **k: Any) -> None:
        _Spy.calls.append("client_built")

    async def __aenter__(self):
        _Spy.calls.append("aenter")
        return self

    async def __aexit__(self, *a: Any) -> None:
        return None

    async def create_hybrid_session(self, **kwargs: Any):
        _Spy.calls.append("create_hybrid_session")
        return "sid", "tok", "http://127.0.0.1:1"

    async def submit_privacy_trial_results(self, **kwargs: Any) -> bool:
        _Spy.calls.append("submit_privacy_trial_results")
        return True


@pytest.fixture(autouse=True)
def transport(monkeypatch, tmp_path):
    import importlib

    _Spy.calls = []
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "TRAIGENT_DISABLE_TELEMETRY",
        "TRAIGENT_OFFLINE_MODE",
        "TRAIGENT_OFFLINE",
        "TRAIGENT_MOCK_LLM",
        "TRAIGENT_DISABLE_HINTS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("traigent.utils.env_config.is_mock_llm", lambda: False)
    monkeypatch.setattr(
        importlib.import_module("traigent.cloud.backend_client"),
        "get_backend_client",
        lambda **k: _Spy(),
    )
    monkeypatch.setattr(
        "traigent.config.backend_config.BackendConfig.get_api_key",
        staticmethod(lambda: KEY),
    )
    return tmp_path


def _config(tmp_path) -> TraigentConfig:
    return TraigentConfig(
        execution_mode=ExecutionMode.LOCAL.value,
        local_storage_path=str(tmp_path / "store"),
    )


_REAL_THREAD_START = threading.Thread.start


class _Baseline:
    """Tasks alive before a former send path runs, plus start/queue recorders.

    ``Thread.start`` and the running loop's ``call_soon`` / ``call_later`` /
    ``call_at`` are wrapped so a thread that starts and finishes inside the path,
    or a callback queued for later, is still seen at assertion time.
    """

    def __init__(self, monkeypatch) -> None:
        self.tasks = set(asyncio.all_tasks())
        self.thread_starts: list[str] = []
        self.loop_calls: list[str] = []
        starts = self.thread_starts

        def recording_start(thread: threading.Thread) -> None:
            if not getattr(thread, "_3372_helper", False):
                starts.append(thread.name)
            _REAL_THREAD_START(thread)

        monkeypatch.setattr(threading.Thread, "start", recording_start)
        loop = asyncio.get_running_loop()
        calls = self.loop_calls
        for name in ("call_soon", "call_later", "call_at"):
            real = getattr(loop, name)

            def recording(*a: Any, _real=real, _name=name, **k: Any):
                calls.append(_name)
                return _real(*a, **k)

            monkeypatch.setattr(loop, name, recording)


def _assert_no_send(baseline: _Baseline, caplog) -> None:
    """Deterministic zero-send check: nothing may be scheduled or spawned.

    No sleeps: a send that would only reach the spy later has to be carried by a
    new asyncio task, a queued loop callback or a thread start, and each one is
    recorded and fails here immediately, even if it has already finished.
    """
    leftover_tasks = set(asyncio.all_tasks()) - baseline.tasks
    assert leftover_tasks == set(), f"pending tasks left behind: {leftover_tasks}"
    assert baseline.thread_starts == [], f"threads started: {baseline.thread_starts}"
    assert baseline.loop_calls == [], f"loop callbacks queued: {baseline.loop_calls}"
    assert _Spy.calls == []
    text = "\n".join(r.getMessage().lower() for r in caplog.records)
    assert "analytics submitted" not in text
    assert "analytics submission" not in text


def _call_in_joined_thread(fn, *args):
    """Run a sync callable (which may use its own event loop) and join it."""
    out: dict[str, Any] = {}

    def target() -> None:
        out["value"] = fn(*args)

    thread = threading.Thread(target=target)
    thread._3372_helper = True  # type: ignore[attr-defined]
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive()
    return out.get("value")


@pytest.mark.asyncio
async def test_finalizer_sends_nothing_and_schedules_nothing(
    transport, monkeypatch, caplog
):
    from tests.unit.core.test_example_consistency_egress import (
        _SCRIPT,
        _egress_orchestrator,
        _RecordingBackend,
        _run,
        _TraceTracker,
    )

    caplog.set_level(logging.DEBUG)
    result = await _run(5, _SCRIPT)
    orchestrator = _egress_orchestrator(
        _RecordingBackend(), _TraceTracker(), [], execution_mode="local"
    )
    baseline = _Baseline(monkeypatch)
    started = asyncio.get_running_loop().time()
    # No timeout wrapper: asyncio.timeout/wait_for would queue loop callbacks of their own.
    await orchestrator._finalize_optimization(result, "session-3372", None)
    assert asyncio.get_running_loop().time() - started < 5
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_run_end_hint_update_usage_stats_sends_nothing(
    transport, monkeypatch, caplog
):
    from traigent.utils.incentives import IncentiveManager

    caplog.set_level(logging.DEBUG)
    manager = IncentiveManager(_config(transport))
    baseline = _Baseline(monkeypatch)
    manager.update_usage_stats()
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_run_end_show_upgrade_hint_sends_nothing(transport, monkeypatch, caplog):
    from traigent.utils.incentives import show_upgrade_hint

    caplog.set_level(logging.DEBUG)
    baseline = _Baseline(monkeypatch)
    show_upgrade_hint(
        "session_complete", config=_config(transport), trial_count=3, best_score=0.5
    )
    _assert_no_send(baseline, caplog)


def _completed_session(storage_root: Path) -> str:
    """A real, completed, due session: the old collector would have sent for it."""
    from traigent.storage.local_storage import LocalStorageManager

    storage = LocalStorageManager(str(storage_root))
    session_id = storage.create_session(
        "fn_3372", optimization_config={"max_trials": 2}, metadata={}
    )
    storage.add_trial_result(session_id, {"m": "a"}, 0.4)
    storage.add_trial_result(session_id, {"m": "b"}, 0.5)
    storage.finalize_session(session_id, "completed")
    assert not (storage_root / ".last_analytics").exists()  # submission is due
    return session_id


@pytest.mark.asyncio
async def test_local_show_sends_nothing(transport, monkeypatch, caplog):
    from traigent.cli import local_commands

    config = _config(transport)
    session_id = _completed_session(transport / "store")
    monkeypatch.setattr(
        local_commands.TraigentConfig, "from_environment", staticmethod(lambda: config)
    )
    caplog.set_level(logging.DEBUG)
    baseline = _Baseline(monkeypatch)
    result = _call_in_joined_thread(
        CliRunner().invoke, local_commands.show_session, [session_id]
    )
    assert result.exit_code == 0, result.output
    assert "Status: completed" in result.output
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_local_list_sends_nothing(transport, monkeypatch, caplog):
    from traigent.cli import local_commands

    config = _config(transport)
    session_id = _completed_session(transport / "store")
    monkeypatch.setattr(
        local_commands.TraigentConfig, "from_environment", staticmethod(lambda: config)
    )
    caplog.set_level(logging.DEBUG)
    baseline = _Baseline(monkeypatch)
    result = _call_in_joined_thread(
        CliRunner().invoke, local_commands.list_sessions, []
    )
    assert result.exit_code == 0, result.output
    assert session_id in result.output
    _assert_no_send(baseline, caplog)


# ---- static pins -----------------------------------------------------------

_PACKAGE = Path(traigent.__file__).resolve().parent
_FORBIDDEN_NAMES = {
    "submit_usage_stats",
    "collect_and_submit_analytics",
    "_submit_usage_analytics",
    "LocalAnalytics",
    "get_enhanced_cloud_incentives",
    "collect_usage_stats",
    "get_cloud_incentive_data",
}


def _names_in(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            found.append((node.lineno, name or ""))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((node.lineno, node.name))
        elif isinstance(node, ast.ImportFrom):
            found.append((node.lineno, node.module or ""))
            found.extend((node.lineno, a.name) for a in node.names)
        elif isinstance(node, ast.Import):
            found.extend((node.lineno, a.name) for a in node.names)
    return found


def test_no_module_references_a_removed_usage_analytics_name():
    offenders = []
    for path in _PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, name in _names_in(tree):
            if name in _FORBIDDEN_NAMES or name.endswith("local_analytics"):
                offenders.append(f"{path.relative_to(_PACKAGE)}:{lineno}:{name}")
    assert offenders == []


def test_local_analytics_module_and_ids_are_gone():
    assert not (_PACKAGE / "utils" / "local_analytics.py").exists()
    offenders = []
    for path in _PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in ("anonymous_user_id", ".analytics_id", "enable_usage_analytics"):
            if token in text:
                offenders.append(f"{path.relative_to(_PACKAGE)}:{token}")
    assert offenders == []
    assert not hasattr(TraigentConfig(), "enable_usage_analytics")
    assert not hasattr(TraigentConfig(), "anonymous_user_id")
