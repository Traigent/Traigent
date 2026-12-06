"""#3372: no SDK path sends usage analytics, and a run never waits on analytics.

Each former send path is exercised on its own, with usage analytics enabled, due
stats seeded and scheduled work drained, against a transport spy:

* the orchestrator finalizer (``_finalize_optimization``),
* the run-end hint (``show_upgrade_hint`` / ``IncentiveManager.update_usage_stats``),
* ``traigent local show`` and ``traigent local list``.

A static check pins that nothing in the package calls a usage-analytics submit
function and that ``LocalAnalytics`` has no network-capable code left.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import traigent
from traigent.config.types import ExecutionMode, TraigentConfig
from traigent.utils import local_analytics
from traigent.utils.local_analytics import LocalAnalytics

KEY = "tg_" + "k" * 61  # synthetic
SEEDED_STATS = {"total_sessions": 3, "total_trials": 9, "sdk_version": "x"}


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
    # Due, non-empty stats: the old send would have fired.
    monkeypatch.setattr(
        LocalAnalytics, "collect_usage_stats", lambda self: dict(SEEDED_STATS)
    )
    return tmp_path


def _config(tmp_path) -> TraigentConfig:
    config = TraigentConfig(
        execution_mode=ExecutionMode.LOCAL.value,
        local_storage_path=str(tmp_path / "store"),
        enable_usage_analytics=True,
    )
    assert config.enable_usage_analytics is True
    return config


async def _drain() -> None:
    """Let scheduled tasks and daemon threads finish before asserting zero sends."""
    for _ in range(3):
        await asyncio.sleep(0.2)
        current = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks() if t is not current]
        if pending:
            await asyncio.wait(pending, timeout=1.0)
    for thread in threading.enumerate():
        if thread is not threading.main_thread() and thread.daemon:
            thread.join(timeout=1.0)


def _assert_no_send(caplog) -> None:
    assert _Spy.calls == []
    text = "\n".join(r.getMessage().lower() for r in caplog.records)
    assert "analytics submitted" not in text
    assert "analytics submission" not in text


@pytest.mark.asyncio
async def test_finalizer_sends_nothing_and_never_builds_analytics(
    transport, monkeypatch, caplog
):
    from tests.unit.core.test_example_consistency_egress import (
        _SCRIPT,
        _egress_orchestrator,
        _RecordingBackend,
        _run,
        _TraceTracker,
    )

    built: list[str] = []
    real_init = LocalAnalytics.__init__

    def blocked_init(self, *a: Any, **k: Any) -> None:
        built.append("built")
        raise AssertionError("finalizer must not construct LocalAnalytics")

    monkeypatch.setattr(LocalAnalytics, "__init__", blocked_init)
    caplog.set_level(logging.DEBUG)
    result = await _run(5, _SCRIPT)
    orchestrator = _egress_orchestrator(
        _RecordingBackend(), _TraceTracker(), [], execution_mode="local"
    )
    started = asyncio.get_running_loop().time()
    await asyncio.wait_for(
        orchestrator._finalize_optimization(result, "session-3372", None), timeout=5
    )
    assert asyncio.get_running_loop().time() - started < 5
    await _drain()
    monkeypatch.setattr(LocalAnalytics, "__init__", real_init)
    assert built == []
    _assert_no_send(caplog)


@pytest.mark.asyncio
async def test_run_end_hint_update_usage_stats_sends_nothing(transport, caplog):
    from traigent.utils.incentives import IncentiveManager

    caplog.set_level(logging.DEBUG)
    manager = IncentiveManager(_config(transport))
    manager.update_usage_stats()
    await _drain()
    _assert_no_send(caplog)


@pytest.mark.asyncio
async def test_run_end_show_upgrade_hint_sends_nothing(transport, caplog):
    from traigent.utils.incentives import show_upgrade_hint

    caplog.set_level(logging.DEBUG)
    show_upgrade_hint(
        "session_complete", config=_config(transport), trial_count=3, best_score=0.5
    )
    await _drain()
    _assert_no_send(caplog)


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
    result = await asyncio.to_thread(
        CliRunner().invoke, local_commands.show_session, ["s0"]
    )
    assert result.exit_code == 0, result.output
    await _drain()
    _assert_no_send(caplog)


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
    await asyncio.to_thread(local_commands.list_sessions.callback, None, 10, "table")
    await _drain()
    _assert_no_send(caplog)


# ---- static pins -----------------------------------------------------------

_PACKAGE = Path(traigent.__file__).resolve().parent
_FORBIDDEN_CALLS = {"submit_usage_stats", "collect_and_submit_analytics"}


def test_no_module_calls_a_usage_analytics_submit_function():
    offenders = []
    for path in _PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Call):
                fn = node.func
                name = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else getattr(fn, "id", None)
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
            if name in _FORBIDDEN_CALLS | {"_submit_usage_analytics"}:
                offenders.append(f"{path.relative_to(_PACKAGE)}:{node.lineno}:{name}")
    assert offenders == []


def test_local_analytics_has_no_network_capable_code():
    assert not [
        name
        for name, member in inspect.getmembers(LocalAnalytics)
        if inspect.iscoroutinefunction(member) or "submit" in name.lower()
    ]
    tree = ast.parse(Path(local_analytics.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(a.name for a in node.names)
    banned = ("asyncio", "threading", "aiohttp", "requests", "httpx", "backend_client")
    assert [i for i in imported if any(b in i for b in banned)] == []
