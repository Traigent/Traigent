"""Console progress, the public global config and the MCP result tools mask credentials.

Canaries are fake; nothing here touches the network.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from traigent.api.types import (
    OptimizationResult,
    OptimizationStatus,
    TrialResult,
    TrialStatus,
)
from traigent.security import redaction
from traigent.utils.callbacks import (
    DetailedProgressCallback,
    ProgressInfo,
    SimpleProgressCallback,
)

C = "sk-PLAINSECRET1234567890abcd"  # pragma: allowlist secret
CFG = {"model": "gpt-x", "api_key": C, "temperature": 0.1}


def _result() -> OptimizationResult:
    return OptimizationResult(
        trials=[],
        best_config=dict(CFG),
        best_score=0.9,
        optimization_id="o",
        duration=1.0,
        convergence_info={},
        status=OptimizationStatus.COMPLETED,
        objectives=["accuracy"],
        algorithm="grid",
        timestamp=datetime.now(UTC),
        metadata={},
    )


def _trial() -> TrialResult:
    return TrialResult(
        trial_id="t1",
        config=dict(CFG),
        metrics={"accuracy": 0.9},
        status=TrialStatus.COMPLETED,
        duration=1.0,
        timestamp=datetime.now(UTC),
    )


def _progress() -> ProgressInfo:
    return ProgressInfo(
        current_trial=1,
        total_trials=1,
        completed_trials=1,
        successful_trials=1,
        failed_trials=0,
        best_score=0.9,
        best_config=dict(CFG),
        elapsed_time=1.0,
        estimated_remaining=0.0,
        current_algorithm="grid",
    )


def _break_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("walk failed")

    monkeypatch.setattr(redaction, "_redact_for_log", boom)


class TestSimpleProgressCallback:
    def test_trial_start_and_best_config_lines_mask_the_credential(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cb = SimpleProgressCallback(output="print", show_details=True)
        cb.on_optimization_start(
            {"model": ["gpt-x"], "api_key": [C]}, ["accuracy"], "grid"
        )
        cb.on_trial_start(0, dict(CFG))
        cb.on_trial_complete(_trial(), _progress())
        cb.on_optimization_complete(_result())
        out = capsys.readouterr().out
        assert "Testing:" in out and "Best config:" in out  # not vacuous
        assert C not in out
        assert "gpt-x" in out

    def test_a_failing_walk_prints_the_marker_and_does_not_raise(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _break_walk(monkeypatch)
        cb = SimpleProgressCallback(output="print", show_details=True)
        cb.on_trial_start(0, dict(CFG))
        cb.on_optimization_complete(_result())
        out = capsys.readouterr().out
        assert C not in out
        assert "***REDACTED***" in out


class TestDetailedProgressCallback:
    def test_a_failing_walk_does_not_raise_and_prints_the_marker(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _break_walk(monkeypatch)
        cb = DetailedProgressCallback(show_config_details=True, show_metrics=False)
        cb.on_optimization_start({"api_key": [C]}, ["accuracy"], "grid")
        cb.on_trial_start(0, dict(CFG))
        cb.on_optimization_complete(_result())
        out = capsys.readouterr().out
        assert C not in out
        assert "***REDACTED***" in out


class TestPublicGlobalConfig:
    def test_top_level_credential_kwargs_are_masked_in_both_views(self) -> None:
        import traigent
        from traigent.api import functions

        saved = dict(functions._GLOBAL_CONFIG)
        try:
            traigent.initialize(
                openai_api_key="KWARGSECRET-openai",  # pragma: allowlist secret
                backend_token="KWARGTOKEN-backend",  # pragma: allowlist secret
            )
            views = [repr(functions.get_global_config())]
            views.append(repr(functions.get_version_info()))
            for view in views:
                assert "KWARGSECRET" not in view, view
                assert "KWARGTOKEN" not in view, view
            assert "logging_level" in views[0]  # other keys stay readable
        finally:
            functions._GLOBAL_CONFIG.clear()
            functions._GLOBAL_CONFIG.update(saved)


class TestMcpResultTools:
    def _persistence(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        from traigent.mcp import tools

        result = _result()
        result.trials = [_trial()]
        result.metadata = {"note": "ok", "api_key": C}

        class FakePersistence:
            base_dir = Path(".")

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def list_results(self) -> list[dict[str, str]]:
                return [{"name": "r1"}]

            def load_result(self, name: str) -> Any:
                return result

        monkeypatch.setattr(tools, "PersistenceManager", FakePersistence)
        return tools

    def test_get_results_tool_masks_credential_named_values(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        tools = self._persistence(monkeypatch)
        out = tools.get_results_tool("r1")
        assert out["ok"] is True
        assert C not in json.dumps(out, default=str)
        assert out["result"]["best_config"]["model"] == "gpt-x"

    def test_result_summary_masks_credential_named_values(self) -> None:
        from traigent.mcp import tools

        summary = tools._serialize_optimization_result_summary("fn", "r1", _result())
        assert C not in json.dumps(summary, default=str)
        assert summary["best_config"]["model"] == "gpt-x"

    def test_a_failing_walk_does_not_break_the_tools(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        tools = self._persistence(monkeypatch)
        _break_walk(monkeypatch)
        got = tools.get_results_tool("r1")
        assert got["ok"] is True and C not in json.dumps(got, default=str)
        summary = tools._serialize_optimization_result_summary("fn", "r1", _result())
        assert C not in json.dumps(summary, default=str)
        bundle = tools.export_evidence_tool(result_name="r1", output_dir="evidence")
        assert bundle["ok"] is True, bundle
        assert C not in Path(bundle["json_path"]).read_text()
        assert C not in Path(bundle["markdown_path"]).read_text()
