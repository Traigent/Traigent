"""#3372: no SDK path sends usage analytics, and a run never waits on analytics.

Each former send path is exercised on its own against a transport spy, then
checked without sleeping: no new asyncio task, no new thread, zero sends:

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
from types import SimpleNamespace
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


class _Baseline:
    """Tasks and threads alive before a former send path runs."""

    def __init__(self) -> None:
        self.tasks = set(asyncio.all_tasks())
        self.threads = set(threading.enumerate())


def _assert_no_send(baseline: _Baseline, caplog) -> None:
    """Deterministic zero-send check: nothing may be scheduled or spawned.

    No sleeps: a send that would only reach the spy later has to be carried by a
    new asyncio task or a new thread, and either one fails here immediately.
    """
    leftover_tasks = set(asyncio.all_tasks()) - baseline.tasks
    assert leftover_tasks == set(), f"pending tasks left behind: {leftover_tasks}"
    extra_threads = set(threading.enumerate()) - baseline.threads
    assert extra_threads == set(), f"threads started: {extra_threads}"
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
    baseline = _Baseline()
    started = asyncio.get_running_loop().time()
    await asyncio.wait_for(
        orchestrator._finalize_optimization(result, "session-3372", None), timeout=5
    )
    assert asyncio.get_running_loop().time() - started < 5
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_run_end_hint_update_usage_stats_sends_nothing(transport, caplog):
    from traigent.utils.incentives import IncentiveManager

    caplog.set_level(logging.DEBUG)
    manager = IncentiveManager(_config(transport))
    baseline = _Baseline()
    manager.update_usage_stats()
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_run_end_show_upgrade_hint_sends_nothing(transport, caplog):
    from traigent.utils.incentives import show_upgrade_hint

    caplog.set_level(logging.DEBUG)
    baseline = _Baseline()
    show_upgrade_hint(
        "session_complete", config=_config(transport), trial_count=3, best_score=0.5
    )
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_local_show_sends_nothing(transport, monkeypatch, caplog):
    from traigent.cli import local_commands

    config = _config(transport)
    session = SimpleNamespace(
        function_name="fn",
        status="completed",
        completed_trials=3,
        best_score=0.5,
        best_config={"m": "a"},
    )
    monkeypatch.setattr(
        local_commands.TraigentConfig, "from_environment", staticmethod(lambda: config)
    )
    monkeypatch.setattr(
        local_commands.LocalStorageManager, "load_session", lambda self, sid: session
    )
    caplog.set_level(logging.DEBUG)
    baseline = _Baseline()
    result = _call_in_joined_thread(
        CliRunner().invoke, local_commands.show_session, ["s0"]
    )
    assert result.exit_code == 0, result.output
    _assert_no_send(baseline, caplog)


@pytest.mark.asyncio
async def test_local_list_sends_nothing(transport, monkeypatch, caplog):
    from traigent.cli import local_commands

    config = _config(transport)
    monkeypatch.setattr(
        local_commands.TraigentConfig, "from_environment", staticmethod(lambda: config)
    )
    monkeypatch.setattr(
        local_commands.LocalStorageManager,
        "list_sessions",
        lambda self, status=None: [SimpleNamespace(completed_trials=1)],
    )
    monkeypatch.setattr(local_commands, "_echo_sessions_table", lambda *a: None)
    caplog.set_level(logging.DEBUG)
    baseline = _Baseline()
    _call_in_joined_thread(local_commands.list_sessions.callback, None, 10, "table")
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
