"""Unit tests for the agent-facing analytics MCP tools.

These tests verify the tools REALLY call BackendAnalyticsClient (no fake
completion), enforce explicit project_id, accept no tenant_id, and normalize
backend/transport failures into structured ``ok=False`` payloads. The backend
client is mocked at the tools-module boundary; no live backend is contacted.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import os
from pathlib import Path
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import pytest

HTTPX_AVAILABLE = importlib.util.find_spec("httpx") is not None


def _backend_url_with_userinfo() -> str:
    return "https://" + "user:pass@" + "backend.example.com/root?token=raw-secret"


def _install_fake_client(
    monkeypatch,
    reader: AsyncMock,
    *,
    backend_url: str = "https://backend.example.com",
):
    """Patch ``_new_analytics_client`` to yield ``reader`` as an async ctx mgr.

    The tools open the client with ``async with await _new_analytics_client() as
    reader``; this returns an object whose async context manager yields the
    provided mock ``reader`` so each tool's real call path is exercised.
    """
    from traigent.analytics_mcp import tools as tools_mod

    class _FakeClient:
        def __init__(self) -> None:
            self.backend_url = backend_url

        async def __aenter__(self):
            return reader

        async def __aexit__(self, *exc):
            return False

    async def _fake_new_analytics_client():
        return _FakeClient()

    monkeypatch.setattr(tools_mod, "_new_analytics_client", _fake_new_analytics_client)
    return reader


def _http_status_error(status_code: int, payload: dict[str, object]):
    import httpx

    request = httpx.Request(
        "GET",
        "https://secret-host.invalid/internal/run?api_key=raw-secret",
    )
    response = httpx.Response(status_code, json=payload, request=request)
    return httpx.HTTPStatusError(
        f"HTTP {status_code} raw-response-body https://secret-host.invalid",
        request=request,
        response=response,
    )


def _assert_failure_context(
    result: dict[str, object],
    *,
    http_status: int | None,
) -> None:
    assert result["http_status"] == http_status
    assert result["backend_url"] == "https://backend.example.com/root"
    rendered = str(result)
    assert "user:pass" not in rendered
    assert "token=raw-secret" not in rendered
    assert "raw-response-body" not in rendered
    assert "secret-host" not in rendered


_RUN_REF = "experiment_run_" + "0123456789abcdef" * 2


class TestRunReportTool:
    @pytest.mark.asyncio
    async def test_calls_client_and_wraps_payload(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_report_tool

        reader = AsyncMock()
        reader.get_run_report.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_report_tool("proj_abc", _RUN_REF)

        assert result["ok"] is True
        assert result["run_report"] == {"run_id": "run_123"}
        reader.get_run_report.assert_awaited_once_with("proj_abc", _RUN_REF)

    @pytest.mark.asyncio
    async def test_missing_project_id_rejected_without_call(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_report_tool

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_report_tool("", _RUN_REF)

        assert result["ok"] is False
        assert "project_id" in result["message"]
        reader.get_run_report.assert_not_called()

    @pytest.mark.asyncio
    async def test_backend_failure_is_structured(
        self, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_report_tool

        caplog.set_level(logging.DEBUG, logger="traigent.analytics_mcp.tools")
        reader = AsyncMock()
        reader.get_run_report.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_report_tool("proj_abc", _RUN_REF)

        assert result["ok"] is False
        assert result["code"] == "backend_unavailable"
        # The raw exception text (which embedded a URL) must NOT leak.
        assert "secret-host" not in result["message"]
        assert "secret-host" not in caplog.text

    @pytest.mark.asyncio
    async def test_malformed_response_is_structured(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_report_tool
        from traigent.cloud.analytics_client import AnalyticsClientError

        reader = AsyncMock()
        reader.get_run_report.side_effect = AnalyticsClientError("bad shape")
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_report_tool("proj_abc", _RUN_REF)

        assert result["ok"] is False
        assert result["code"] == "malformed_response"

    @pytest.mark.asyncio
    async def test_client_construction_auth_failure_is_structured(
        self, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod
        from traigent.cloud.auth import InvalidCredentialsError

        caplog.set_level(logging.DEBUG, logger="traigent.analytics_mcp.tools")

        async def _raise_invalid_credentials():
            raise InvalidCredentialsError("https://secret-host rejected the token")

        monkeypatch.setattr(
            tools_mod, "_new_analytics_client", _raise_invalid_credentials
        )

        result = await tools_mod.analytics_get_run_report_tool("proj_abc", _RUN_REF)

        assert result["ok"] is False
        assert result["code"] == "authentication_failed"
        assert "secret-host" not in result["message"]
        assert "secret-host" not in caplog.text


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestBackendErrorTaxonomy:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status_code", "payload", "expected_code", "message_fragment"),
        [
            (
                401,
                {"error": "raw-response-body"},
                "authentication_failed",
                "authentication failed",
            ),
            (
                403,
                {"error": "raw-response-body"},
                "forbidden",
                "WAF/Cloudflare",
            ),
            (
                404,
                {"error_code": "NOT_FOUND", "message": "Run not found"},
                "not_found",
                "not found",
            ),
            (
                404,
                {
                    "error": "Scores not yet computed",
                    "message": "Call POST /compute to trigger scoring",
                },
                "not_ready",
                "not ready",
            ),
        ],
    )
    async def test_http_status_errors_map_to_specific_failure_codes(
        self,
        monkeypatch,
        status_code: int,
        payload: dict[str, object],
        expected_code: str,
        message_fragment: str,
    ) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_report_tool

        reader = AsyncMock()
        reader.get_run_report.side_effect = _http_status_error(status_code, payload)
        _install_fake_client(
            monkeypatch,
            reader,
            backend_url=_backend_url_with_userinfo(),
        )

        result = await analytics_get_run_report_tool("proj_abc", _RUN_REF)

        assert result["ok"] is False
        assert result["code"] == expected_code
        assert message_fragment in str(result["message"])
        _assert_failure_context(result, http_status=status_code)

    @pytest.mark.asyncio
    async def test_connect_error_maps_to_backend_unavailable(
        self, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import httpx

        from traigent.analytics_mcp.tools import analytics_get_run_report_tool

        caplog.set_level(logging.DEBUG, logger="traigent.analytics_mcp.tools")
        request = httpx.Request(
            "GET",
            "https://secret-host.invalid/internal/run?api_key=raw-secret",
        )
        reader = AsyncMock()
        reader.get_run_report.side_effect = httpx.ConnectError(
            "connect failed https://secret-host.invalid", request=request
        )
        _install_fake_client(
            monkeypatch,
            reader,
            backend_url=_backend_url_with_userinfo(),
        )

        result = await analytics_get_run_report_tool("proj_abc", _RUN_REF)

        assert result["ok"] is False
        assert result["code"] == "backend_unavailable"
        _assert_failure_context(result, http_status=None)
        assert "secret-host" not in caplog.text
        assert "raw-secret" not in caplog.text


class TestProjectOverviewTool:
    @pytest.mark.asyncio
    async def test_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_project_overview_tool

        reader = AsyncMock()
        reader.get_project_overview.return_value = {"project_id": "proj_abc"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_project_overview_tool("proj_abc")

        assert result["ok"] is True
        assert result["project_overview"] == {"project_id": "proj_abc"}
        reader.get_project_overview.assert_awaited_once_with("proj_abc")


class TestCompareRunsTool:
    @pytest.mark.asyncio
    async def test_calls_client_with_cleaned_runs(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_compare_runs_tool

        reader = AsyncMock()
        reader.compare_runs.return_value = {"comparison": []}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_compare_runs_tool("proj_abc", ["run_1", " run_2 ", ""])

        assert result["ok"] is True
        reader.compare_runs.assert_awaited_once_with("proj_abc", ["run_1", "run_2"])

    @pytest.mark.asyncio
    async def test_single_run_rejected(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_compare_runs_tool

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        result = await analytics_compare_runs_tool("proj_abc", ["run_1"])

        assert result["ok"] is False
        assert "at least two" in result["message"]
        reader.compare_runs.assert_not_called()


class TestDecisionBriefTool:
    @pytest.mark.asyncio
    async def test_calls_client_with_intent(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_decision_brief_tool

        reader = AsyncMock()
        reader.get_run_decision_brief.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_decision_brief_tool(
            "proj_abc",
            _RUN_REF,
            intent="deploy",
        )

        assert result["ok"] is True
        assert result["decision_brief"] == {"run_id": "run_123"}
        reader.get_run_decision_brief.assert_awaited_once_with(
            "proj_abc", _RUN_REF, "deploy"
        )

    @pytest.mark.asyncio
    async def test_defaults_intent_to_iterate(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_decision_brief_tool

        reader = AsyncMock()
        reader.get_run_decision_brief.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        await analytics_get_run_decision_brief_tool("proj_abc", _RUN_REF)

        args = reader.get_run_decision_brief.await_args.args
        assert args[2] == "iterate"

    @pytest.mark.asyncio
    async def test_rejects_unregistered_intent_without_client_call(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_decision_brief_tool

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_decision_brief_tool(
            "proj_abc",
            _RUN_REF,
            intent="promote",
        )

        assert result["ok"] is False
        assert "intent must be one of" in result["message"]
        reader.get_run_decision_brief.assert_not_called()


class TestWave2AnalyticsTools:
    @pytest.mark.asyncio
    async def test_pareto_tool_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_single_run_pareto_tool

        reader = AsyncMock()
        reader.get_single_run_pareto.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_single_run_pareto_tool(
            "proj_abc",
            "run_123",
            x_measure="cost",
            y_measure="quality",
            request_count=5,
        )

        assert result["ok"] is True
        assert result["single_run_pareto"] == {"run_id": "run_123"}
        reader.get_single_run_pareto.assert_awaited_once_with(
            "proj_abc",
            "run_123",
            x_measure="cost",
            y_measure="quality",
            request_count=5,
        )

    @pytest.mark.asyncio
    async def test_correlation_tool_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_correlation_matrix_tool

        reader = AsyncMock()
        reader.get_correlation_matrix.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_correlation_matrix_tool(
            "proj_abc", "run_123", method="spearman", min_sample=4
        )

        assert result["ok"] is True
        assert result["correlation_matrix"] == {"run_id": "run_123"}
        reader.get_correlation_matrix.assert_awaited_once_with(
            "proj_abc", "run_123", method="spearman", min_sample=4
        )

    @pytest.mark.asyncio
    async def test_leaderboard_tool_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_run_leaderboard_tool

        reader = AsyncMock()
        reader.get_run_leaderboard.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_run_leaderboard_tool(
            "proj_abc",
            "run_123",
            objective="weighted",
            weights={"quality": 0.8},
            constraints='{"cost":1.0}',
            request_count=7,
            limit=10,
        )

        assert result["ok"] is True
        assert result["run_leaderboard"] == {"run_id": "run_123"}
        reader.get_run_leaderboard.assert_awaited_once_with(
            "proj_abc",
            "run_123",
            objective="weighted",
            weights={"quality": 0.8},
            constraints='{"cost":1.0}',
            request_count=7,
            limit=10,
        )

    @pytest.mark.asyncio
    async def test_parameter_insights_tool_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_parameter_insights_tool

        reader = AsyncMock()
        reader.get_parameter_insights.return_value = {"run_id": "run_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_parameter_insights_tool(
            "proj_abc",
            "run_123",
            target_measure="accuracy",
            min_trials=12,
            top_k=5,
        )

        assert result["ok"] is True
        assert result["parameter_insights"] == {"run_id": "run_123"}
        reader.get_parameter_insights.assert_awaited_once_with(
            "proj_abc",
            "run_123",
            target_measure="accuracy",
            min_trials=12,
            top_k=5,
        )

    @pytest.mark.asyncio
    async def test_example_insights_tool_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_example_insights_tool

        reader = AsyncMock()
        reader.get_example_insights.return_value = {
            "run_id": "run_123",
            "privacy_mode": "safe_agent_projection",
        }
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_example_insights_tool("proj_abc", "run_123")

        assert result["ok"] is True
        assert result["example_insights"] == {
            "run_id": "run_123",
            "privacy_mode": "safe_agent_projection",
        }
        reader.get_example_insights.assert_awaited_once_with("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_example_insights_tool_preserves_forward_compatible_fields(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp.tools import analytics_get_example_insights_tool

        extended_payload = {
            "run_id": "run_123",
            "privacy_mode": "safe_agent_projection",
            "summary": {
                "example_count": 10,
                "weak_example_count": 2,
                "unstable_example_count": 1,
                "dataset_quality": "medium",
                "suspicious_example_count": 1,
                "notable_example_count": 2,
                "stable_example_count": 7,
            },
            "cohorts": [],
            "recommendations": [],
            "redactions": {
                "raw_proprietary_signals_hidden": True,
                "raw_prompt_text_hidden_by_default": True,
            },
            "example_rows": [
                {
                    "safe_example_ref": "exref_a1b2c3d4e5f6a7b8",
                    "review_priority": "high",
                    "difficulty_bucket": "medium",
                    "suspicious_flags": ["possible_mislabel"],
                    "recommended_action": "review_label",
                }
            ],
        }
        reader = AsyncMock()
        reader.get_example_insights.return_value = extended_payload
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_example_insights_tool("proj_abc", "run_123")

        assert result["ok"] is True
        assert result["example_insights"] == extended_payload
        reader.get_example_insights.assert_awaited_once_with("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_missing_project_id_is_rejected_for_new_tools(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)
        calls = [
            tools_mod.analytics_get_single_run_pareto_tool("", "run_123"),
            tools_mod.analytics_get_correlation_matrix_tool("", "run_123"),
            tools_mod.analytics_get_run_leaderboard_tool("", "run_123"),
            tools_mod.analytics_get_parameter_insights_tool("", "run_123"),
            tools_mod.analytics_get_example_insights_tool("", "run_123"),
        ]

        for call in calls:
            result = await call
            assert result["ok"] is False
            assert "project_id" in result["message"]

        reader.get_single_run_pareto.assert_not_called()
        reader.get_correlation_matrix.assert_not_called()
        reader.get_run_leaderboard.assert_not_called()
        reader.get_parameter_insights.assert_not_called()
        reader.get_example_insights.assert_not_called()

    @pytest.mark.asyncio
    async def test_example_insights_requires_run_id(self, monkeypatch) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        result = await tools_mod.analytics_get_example_insights_tool("proj_abc", "")

        assert result["ok"] is False
        assert "run_id" in result["message"]
        reader.get_example_insights.assert_not_called()

    @pytest.mark.asyncio
    async def test_backend_failures_are_structured_for_new_tools(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        reader = AsyncMock()
        reader.get_single_run_pareto.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        reader.get_correlation_matrix.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        reader.get_run_leaderboard.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        reader.get_parameter_insights.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        reader.get_example_insights.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        _install_fake_client(monkeypatch, reader)

        calls = [
            tools_mod.analytics_get_single_run_pareto_tool("proj_abc", "run_123"),
            tools_mod.analytics_get_correlation_matrix_tool("proj_abc", "run_123"),
            tools_mod.analytics_get_run_leaderboard_tool("proj_abc", "run_123"),
            tools_mod.analytics_get_parameter_insights_tool("proj_abc", "run_123"),
            tools_mod.analytics_get_example_insights_tool("proj_abc", "run_123"),
        ]

        for call in calls:
            result = await call
            assert result["ok"] is False
            assert result["code"] == "backend_unavailable"
            assert "secret-host" not in result["message"]


class TestExperimentGroupTools:
    def test_experiment_group_tools_are_registered(self) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        assert tools_mod.ANALYTICS_TOOL_NAMES[-3:] == (
            "analytics_list_experiment_groups",
            "analytics_get_experiment_group",
            "analytics_list_experiment_group_configuration_runs",
        )

    @pytest.mark.asyncio
    async def test_list_experiment_groups_calls_client_with_filters(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp.tools import analytics_list_experiment_groups_tool

        class _Payload:
            def to_dict(self) -> dict[str, object]:
                return {"items": []}

        reader = AsyncMock()
        reader.list_experiment_groups.return_value = _Payload()
        _install_fake_client(monkeypatch, reader)

        result = await analytics_list_experiment_groups_tool(
            "proj_abc",
            agent_id="agent_123",
            dataset_id="dataset_456",
        )

        assert result["ok"] is True
        assert result["experiment_groups"] == {"items": []}
        reader.list_experiment_groups.assert_awaited_once_with(
            "proj_abc",
            agent_id="agent_123",
            dataset_id="dataset_456",
        )

    @pytest.mark.asyncio
    async def test_get_experiment_group_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_experiment_group_tool

        reader = AsyncMock()
        reader.get_experiment_group.return_value = {"group_id": "group_123"}
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_experiment_group_tool("proj_abc", "group_123")

        assert result["ok"] is True
        assert result["experiment_group"] == {"group_id": "group_123"}
        reader.get_experiment_group.assert_awaited_once_with("group_123", "proj_abc")

    @pytest.mark.asyncio
    async def test_configuration_runs_tool_calls_client(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import (
            analytics_list_experiment_group_configuration_runs_tool,
        )

        reader = AsyncMock()
        reader.list_experiment_group_configuration_runs.return_value = {
            "items": [{"configuration_run_id": "cfg_run_123"}]
        }
        _install_fake_client(monkeypatch, reader)

        result = await analytics_list_experiment_group_configuration_runs_tool(
            "proj_abc", "group_123", cursor="cur_1", limit=10
        )

        assert result["ok"] is True
        assert result["experiment_group_configuration_runs"] == {
            "items": [{"configuration_run_id": "cfg_run_123"}]
        }
        reader.list_experiment_group_configuration_runs.assert_awaited_once_with(
            "group_123", "proj_abc", cursor="cur_1", limit=10
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kwargs", [{"limit": 0}, {"limit": 101}, {"cursor": ""}])
    async def test_configuration_runs_tool_refuses_bad_page(
        self, monkeypatch, kwargs
    ) -> None:
        from traigent.analytics_mcp.tools import (
            analytics_list_experiment_group_configuration_runs_tool,
        )

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        result = await analytics_list_experiment_group_configuration_runs_tool(
            "proj_abc", "group_123", **kwargs
        )

        assert result["ok"] is False
        reader.list_experiment_group_configuration_runs.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_required_ids_rejected_without_call(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)
        calls = [
            tools_mod.analytics_list_experiment_groups_tool(""),
            tools_mod.analytics_get_experiment_group_tool("proj_abc", ""),
            tools_mod.analytics_list_experiment_group_configuration_runs_tool(
                "", "group_123"
            ),
            tools_mod.analytics_list_experiment_group_configuration_runs_tool(
                "proj_abc", ""
            ),
        ]

        for call in calls:
            result = await call
            assert result["ok"] is False
            assert "required" in result["message"]

        reader.list_experiment_groups.assert_not_called()
        reader.get_experiment_group.assert_not_called()
        reader.list_experiment_group_configuration_runs.assert_not_called()

    @pytest.mark.asyncio
    async def test_backend_failures_are_structured(self, monkeypatch) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        reader = AsyncMock()
        reader.list_experiment_groups.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        reader.get_experiment_group.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        reader.list_experiment_group_configuration_runs.side_effect = RuntimeError(
            "https://secret-host/internal leaked"
        )
        _install_fake_client(monkeypatch, reader)

        calls = [
            tools_mod.analytics_list_experiment_groups_tool("proj_abc"),
            tools_mod.analytics_get_experiment_group_tool("proj_abc", "group_123"),
            tools_mod.analytics_list_experiment_group_configuration_runs_tool(
                "proj_abc", "group_123"
            ),
        ]

        for call in calls:
            result = await call
            assert result["ok"] is False
            assert result["code"] == "backend_unavailable"
            assert "secret-host" not in result["message"]


class TestRenderChartTool:
    @pytest.fixture(autouse=True)
    def _cwd_is_tmp(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)

    def test_path_outside_cwd_refused(self, tmp_path, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        target = tmp_path / "elsewhere" / "deep" / "x.png"
        payload = {
            "run_id": "run_123",
            "measures": {},
            "frontier": [
                {"config_id": "cfg_1", "metrics": {"quality": 0.9, "cost": 0.02}}
            ],
            "dominated": [],
        }
        result = analytics_render_chart_tool(payload, "run_pareto", str(target))

        assert result["ok"] is False
        assert result["code"] == "render_failed"
        assert not (tmp_path / "elsewhere").exists()

    def _payload(self) -> dict:
        return {
            "run_id": "run_123",
            "measures": {},
            "frontier": [
                {"config_id": "cfg_1", "metrics": {"quality": 0.9, "cost": 0.02}}
            ],
            "dominated": [],
        }

    def test_cwd_root_refused(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        monkeypatch.delenv("TRAIGENT_CHART_DIR", raising=False)
        monkeypatch.chdir("/")
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is False
        assert "filesystem root" in result["message"]

    def test_chart_dir_env_honoured_and_created_private(
        self, tmp_path, monkeypatch
    ) -> None:
        import stat as _stat

        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        chart_dir = tmp_path / "charts" / "out"
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(chart_dir))
        monkeypatch.chdir("/")  # cwd would be refused; the env dir wins
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is True
        assert Path(result["chart_path"]).parent == chart_dir.resolve()
        assert _stat.S_IMODE(chart_dir.stat().st_mode) == 0o700

        outside = analytics_render_chart_tool(
            self._payload(), "run_pareto", str(tmp_path / "elsewhere.png")
        )
        assert outside["ok"] is False

    def test_chart_dir_symlink_refused(self, tmp_path, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        real = tmp_path / "real"
        real.mkdir()
        # owner/mode checks must pass so only the symlink check can fire
        real.chmod(0o700)
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(link))
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is False
        assert "symlink" in result["message"]
        assert list(real.iterdir()) == []

    def test_chart_dir_symlink_swapped_after_check_refused(
        self, tmp_path, monkeypatch
    ) -> None:
        from unittest import mock

        from traigent.analytics_mcp import tools
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        shared = tmp_path / "shared"
        shared.mkdir()
        victim = tmp_path / "victim_private"
        victim.mkdir(mode=0o700)
        (victim / "keep.png").write_bytes(b"ORIGINAL")
        cfg = shared / "charts"
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(cfg))
        real_is_symlink = Path.is_symlink

        def racy(self):
            result = real_is_symlink(self)
            if self == cfg and not result and not os.path.lexists(cfg):
                os.symlink(victim, cfg)  # attacker wins the window
            return result

        with mock.patch.object(Path, "is_symlink", racy):
            with pytest.raises(tools.ChartDirError, match="symlink"):
                tools._chart_output_root()
            os.unlink(cfg)
            result = analytics_render_chart_tool(
                self._payload(), "run_pareto", "keep.png"
            )
        assert result["ok"] is False
        assert (victim / "keep.png").read_bytes() == b"ORIGINAL"

    def test_chart_dir_swapped_after_lstat_is_refused(
        self, tmp_path, monkeypatch
    ) -> None:
        """The checked directory is pinned by (dev, ino): a link swapped in
        right after the lstat must not receive the chart."""
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        shared = tmp_path / "shared"
        shared.mkdir()
        victim = tmp_path / "victim_private"
        victim.mkdir(mode=0o700)
        cfg = shared / "charts"
        cfg.mkdir(mode=0o700)
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(cfg))
        real_lstat = Path.lstat
        real_mkdir = Path.mkdir
        swapped: list[int] = []
        made: list[int] = []

        def mkdir_seen(self, *args, **kwargs):
            real_mkdir(self, *args, **kwargs)
            if self == cfg:
                made.append(1)

        def lstat_then_swap(self, *args, **kwargs):
            result = real_lstat(self, *args, **kwargs)
            # swap right after the validating lstat (the one after mkdir)
            if self == cfg and made and not swapped:
                swapped.append(1)
                os.rename(cfg, shared / "moved")
                os.symlink(victim, cfg)
            return result

        with (
            mock.patch.object(Path, "mkdir", mkdir_seen),
            mock.patch.object(Path, "lstat", lstat_then_swap),
        ):
            result = analytics_render_chart_tool(self._payload(), "run_pareto", "c.png")
        assert swapped
        assert result["ok"] is False
        assert list(victim.iterdir()) == []

    def test_ancestor_swapped_at_writer_open_is_refused(
        self, tmp_path, monkeypatch
    ) -> None:
        """An ancestor of the validated chart dir swapped for a link to a real
        look-alike directory exactly at the writer's open of the root: only the
        (dev, ino) pin handed through by the tool catches it."""
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        base = tmp_path.resolve()
        shared = base / "shared"
        shared.mkdir()
        cfg = shared / "charts"
        cfg.mkdir(mode=0o700)
        decoy = base / "evil" / "charts"
        decoy.mkdir(parents=True)
        decoy.chmod(0o700)
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(cfg))
        real_open = os.open
        swapped: list[int] = []

        def hook(path, *args, **kwargs):
            if not swapped and "dir_fd" not in kwargs and str(path) == str(cfg):
                swapped.append(1)
                os.rename(shared, base / "shared.moved")
                os.symlink(base / "evil", shared)
            return real_open(path, *args, **kwargs)

        with (
            mock.patch("os.open", hook),
            mock.patch("os.supports_dir_fd", set(os.supports_dir_fd) | {hook}),
        ):
            result = analytics_render_chart_tool(self._payload(), "run_pareto", "c.png")
        assert swapped
        assert result["ok"] is False
        assert list(decoy.iterdir()) == []

    def test_write_refused_when_root_is_not_the_validated_directory(
        self, tmp_path
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        real = tmp_path / "real"
        real.mkdir()
        other = tmp_path / "other"
        other.mkdir()
        info = other.stat()
        with pytest.raises(ChartRenderError):
            render_chart(
                self._payload(),
                "run_pareto",
                "c.png",
                output_root=real,
                output_root_id=(info.st_dev, info.st_ino),
            )
        assert list(real.iterdir()) == []

    def test_chart_dir_is_a_file_refused(self, tmp_path, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        target = tmp_path / "afile"
        target.write_text("x", encoding="utf-8")
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(target))
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is False
        assert "TRAIGENT_CHART_DIR" in result["message"]

    def test_chart_dir_uncreatable_names_setting(self, tmp_path, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        blocker = tmp_path / "afile"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(blocker / "sub"))
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is False
        assert "TRAIGENT_CHART_DIR cannot be used" in result["message"]
        assert str(blocker) not in result["message"]

    def test_chart_dir_group_writable_refused(self, tmp_path, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        shared = tmp_path / "shared"
        shared.mkdir()
        shared.chmod(0o777)
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(shared))
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is False
        assert "group/world-writable" in result["message"]
        assert list(shared.iterdir()) == []

    def test_chart_dir_group_only_writable_refused(self, tmp_path, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        shared = tmp_path / "group_shared"
        shared.mkdir()
        shared.chmod(0o770)
        monkeypatch.setenv("TRAIGENT_CHART_DIR", str(shared))
        result = analytics_render_chart_tool(self._payload(), "run_pareto")
        assert result["ok"] is False
        # The deeper writer re-checks the root with the same words, so pin the
        # chart-dir check itself: its message names the setting.
        assert "TRAIGENT_CHART_DIR must be owned by you" in result["message"]
        assert list(shared.iterdir()) == []

    def test_renders_and_returns_path(self, tmp_path) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        payload = {
            "run_id": "run_123",
            "measures": {},
            "frontier": [
                {"config_id": "cfg_1", "metrics": {"quality": 0.9, "cost": 0.02}}
            ],
            "dominated": [],
        }
        out = tmp_path / "p.png"
        result = analytics_render_chart_tool(payload, "run_pareto", str(out))

        assert result["ok"] is True
        assert result["kind"] == "run_pareto"
        from pathlib import Path

        assert Path(result["chart_path"]).exists()

    def test_unsupported_kind_rejected(self) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        result = analytics_render_chart_tool({}, "scatter")
        assert result["ok"] is False
        assert "kind must be one of" in result["message"]

    def test_non_dict_payload_rejected(self) -> None:
        from traigent.analytics_mcp.tools import analytics_render_chart_tool

        result = analytics_render_chart_tool(["x"], "run_pareto")  # type: ignore[arg-type]
        assert result["ok"] is False


class TestHealthAndAuthTools:
    @pytest.mark.asyncio
    async def test_health_check_makes_no_network_call_and_reports_flags(self) -> None:
        from traigent.analytics_mcp.tools import health_check_tool

        result = await health_check_tool()

        assert result["ok"] is True
        assert result["service"] == "traigent-analytics-mcp"
        assert "httpx_available" in result
        assert "chart_rendering_available" in result
        assert "run_pareto" in result["supported_chart_kinds"]

    @pytest.mark.asyncio
    async def test_health_check_reports_missing_endpoint_instead_of_raising(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp.tools import health_check_tool
        from traigent.config.backend_config import (
            BackendConfig,
            EndpointNotConfiguredError,
        )

        def _no_endpoint() -> str:
            raise EndpointNotConfiguredError("no backend endpoint configured")

        monkeypatch.setattr(BackendConfig, "get_backend_url", _no_endpoint)

        result = await health_check_tool()

        assert result["ok"] is True
        assert result["backend_url"] is None
        assert result["endpoint_not_configured"] is True
        assert "httpx_available" in result

    @pytest.mark.asyncio
    async def test_auth_status_masks_key(self, monkeypatch) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        monkeypatch.setattr(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            classmethod(
                lambda cls: {
                    "api_key": "uk_abcdef123456",  # pragma: allowlist secret
                    "backend_url": "http://localhost:5000",
                    "source": "environment",
                }
            ),
        )
        result = await tools_mod.auth_status_tool()

        assert result["ok"] is True
        assert result["authenticated"] is True
        assert result["auth_type"] == "api_key"
        # Full key must never appear; only prefix + last4.
        assert result["api_key"]["present"] is True
        assert result["api_key"]["prefix"] == "uk_a"
        assert result["api_key"]["last4"] == "3456"
        assert "uk_abcdef123456" not in str(result)

    @pytest.mark.asyncio
    async def test_auth_status_rejects_malformed_jwt_only_credential(
        self, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod
        from traigent.cloud.auth import InvalidCredentialsError

        caplog.set_level(logging.DEBUG, logger="traigent.analytics_mcp.tools")
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        monkeypatch.setattr(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            classmethod(
                lambda cls: {
                    "jwt_token": "not-a-jwt",
                    "backend_url": "http://localhost:5000",
                    "source": "cli",
                }
            ),
        )
        validation_result = type(
            "ValidationResult",
            (),
            {
                "valid": False,
                "claims": {},
                "warnings": [],
                "expires_at": None,
                "error": "malformed JWT",
            },
        )()
        monkeypatch.setattr(
            "traigent.security.jwt_validator.get_secure_jwt_validator",
            lambda mode: type(
                "Validator",
                (),
                {"validate_token": lambda self, token: validation_result},
            )(),
        )

        async def _raise_invalid_credentials():
            raise InvalidCredentialsError(
                "https://secret-host.invalid/auth?token=raw-secret"
            )

        monkeypatch.setattr(
            "traigent.cloud.analytics_auth.resolve_analytics_read_client_credentials",
            _raise_invalid_credentials,
        )

        result = await tools_mod.auth_status_tool()

        assert result["ok"] is True
        assert result["credential_present"] is True
        assert result["authenticated"] is False
        assert result["auth_type"] == "jwt"
        assert "malformed JWT" not in str(result)
        assert "secret-host" not in caplog.text
        assert "raw-secret" not in caplog.text

    @pytest.mark.asyncio
    async def test_auth_status_accepts_valid_jwt_only_credential(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        monkeypatch.setattr(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            classmethod(
                lambda cls: {
                    "jwt_token": "header.payload.signature",
                    "backend_url": "http://localhost:5000",
                    "source": "cli",
                }
            ),
        )
        validation_result = type(
            "ValidationResult",
            (),
            {
                "valid": True,
                "claims": {"sub": "user_123"},
                "warnings": [],
                "expires_at": None,
                "error": None,
            },
        )()
        monkeypatch.setattr(
            "traigent.security.jwt_validator.get_secure_jwt_validator",
            lambda mode: type(
                "Validator",
                (),
                {"validate_token": lambda self, token: validation_result},
            )(),
        )

        result = await tools_mod.auth_status_tool()

        assert result["ok"] is True
        assert result["credential_present"] is True
        assert result["authenticated"] is True
        assert result["auth_type"] == "jwt"

    @pytest.mark.asyncio
    async def test_new_client_uses_bearer_header_for_jwt_only_credential(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        monkeypatch.setattr(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            classmethod(
                lambda cls: {
                    "jwt_token": "header.payload.signature",
                    "backend_url": "http://localhost:5000",
                    "source": "cli",
                }
            ),
        )

        validation_result = type(
            "ValidationResult",
            (),
            {
                "valid": True,
                "claims": {"sub": "user_123"},
                "warnings": [],
                "expires_at": None,
                "error": None,
            },
        )()
        monkeypatch.setattr(
            "traigent.security.jwt_validator.get_secure_jwt_validator",
            lambda mode: type(
                "Validator",
                (),
                {"validate_token": lambda self, token: validation_result},
            )(),
        )

        client = await tools_mod._new_analytics_client()

        assert client._auth_headers() == {
            "Authorization": "Bearer header.payload.signature"
        }

    @pytest.mark.asyncio
    async def test_new_client_uses_x_api_key_header_for_api_key(
        self, monkeypatch
    ) -> None:
        from traigent.analytics_mcp import tools as tools_mod
        from traigent.cloud.auth import AuthManager

        async def _ok(self, api_key):  # noqa: ARG001
            return None

        fake_key = "uk_" + "a" * 43
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        monkeypatch.setattr(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            classmethod(
                lambda cls: {
                    "api_key": fake_key,
                    "backend_url": "http://localhost:5000",
                    "source": "cli",
                }
            ),
        )
        monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _ok)

        client = await tools_mod._new_analytics_client()

        assert client._auth_headers() == {"X-API-Key": fake_key}
        assert "Authorization" not in client._auth_headers()


class TestAuthStatusEnvJwtPrecedence:
    @pytest.mark.asyncio
    async def test_env_jwt_beats_stored_jwt(self, monkeypatch) -> None:
        """SDK #2227: TRAIGENT_JWT_TOKEN wins over a stored login JWT."""
        from traigent.analytics_mcp import tools as tools_mod

        monkeypatch.setenv("TRAIGENT_JWT_TOKEN", "env-jwt")
        monkeypatch.setattr(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            classmethod(lambda cls: {"jwt_token": "stored-jwt", "source": "cli"}),
        )
        monkeypatch.setattr(
            "traigent.cloud.analytics_auth.resolve_analytics_read_client_credentials",
            AsyncMock(return_value={"jwt_token": "env-jwt"}),
        )

        result = await tools_mod.auth_status_tool()

        assert result["credential_source"] == "environment"
        assert result["auth_type"] == "jwt"


class TestNoTenantArgument:
    """The MCP must not accept caller-supplied tenancy; the backend owns it."""

    def test_no_tool_exposes_a_tenant_parameter(self) -> None:
        from traigent.analytics_mcp import tools as tools_mod

        tool_callables = [
            tools_mod.analytics_get_experiment_run_ref_tool,
            tools_mod.analytics_get_run_report_tool,
            tools_mod.analytics_get_project_overview_tool,
            tools_mod.analytics_compare_runs_tool,
            tools_mod.analytics_get_run_decision_brief_tool,
            tools_mod.analytics_get_single_run_pareto_tool,
            tools_mod.analytics_get_correlation_matrix_tool,
            tools_mod.analytics_get_run_leaderboard_tool,
            tools_mod.analytics_get_parameter_insights_tool,
            tools_mod.analytics_get_example_insights_tool,
            tools_mod.analytics_render_chart_tool,
            tools_mod.analytics_list_experiment_groups_tool,
            tools_mod.analytics_get_experiment_group_tool,
            tools_mod.analytics_list_experiment_group_configuration_runs_tool,
        ]
        for fn in tool_callables:
            params = set(inspect.signature(fn).parameters)
            assert not any("tenant" in p.lower() for p in params), (
                f"{fn.__name__} must not accept a tenant parameter"
            )


def _make_analytics_client():
    from traigent.cloud.analytics_client import BackendAnalyticsClient

    return BackendAnalyticsClient(
        backend_url="http://localhost:5000",
        api_key="uk_test_key",  # pragma: allowlist secret
    )


def _mock_client_http(client, payload: dict):
    """Install a mocked HTTP transport on a BackendAnalyticsClient instance."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "success": True,
        "message": "ok",
        "data": payload,
    }
    mock_response.raise_for_status = MagicMock()
    mock_http = AsyncMock()
    mock_http.get.return_value = mock_response
    client._client = mock_http
    return mock_http


def _base_example_insights_payload() -> dict:
    return {
        "run_id": "run_123",
        "privacy_mode": "safe_agent_projection",
        "summary": {
            "example_count": 5,
            "weak_example_count": 1,
            "unstable_example_count": 0,
            "dataset_quality": "high",
        },
        "example_rows": [
            {
                "safe_example_ref": "exref_0123456789abcdef",
                "review_priority": "low",
                "difficulty_bucket": "low",
                "suspicious_flags": [],
                "recommended_action": "keep_as_hard_case",
            }
        ],
        "cohorts": [
            {
                "kind": "stable_examples",
                "count": 4,
                "impact": "positive",
                "safe_example_refs": [],
                "recommendation": "No action needed.",
            }
        ],
        "recommendations": [
            {
                "action": "keep_as_hard_case",
                "reason": "Dataset is high quality.",
            }
        ],
        "redactions": {
            "raw_proprietary_signals_hidden": True,
            "raw_prompt_text_hidden_by_default": False,
        },
    }


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestExampleInsightsAggregateProjection:
    """Canary: nested unknown/raw keys inside aggregate fields must be dropped.

    BackendAnalyticsClient.get_example_insights() rebuilds per-row output by
    allowlist (via _project_example_insight_row). This suite verifies the same
    property holds for the aggregate fields — summary, cohorts items,
    recommendations items, and redactions — after the defense-in-depth fix for
    issue #1562. Any truly raw backend key injected into a nested aggregate must
    be absent from the returned payload; known fields must pass through unchanged.
    """

    @pytest.mark.asyncio
    async def test_unknown_key_in_summary_is_dropped(self, monkeypatch) -> None:
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        payload = _base_example_insights_payload()
        payload["summary"]["raw_signal_vector"] = [0.9, 0.1, 0.5]
        client = _make_analytics_client()
        _mock_client_http(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        assert "raw_signal_vector" not in result["summary"]
        assert result["summary"]["example_count"] == 5
        assert result["summary"]["dataset_quality"] == "high"

    @pytest.mark.asyncio
    async def test_unknown_key_in_cohort_item_is_dropped(self, monkeypatch) -> None:
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        payload = _base_example_insights_payload()
        payload["cohorts"][0]["raw_member_ids"] = ["id_1", "id_2"]
        client = _make_analytics_client()
        _mock_client_http(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        cohort = result["cohorts"][0]
        assert "raw_member_ids" not in cohort
        assert cohort["kind"] == "stable_examples"
        assert cohort["count"] == 4

    @pytest.mark.asyncio
    async def test_unknown_key_in_recommendation_item_is_dropped(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        payload = _base_example_insights_payload()
        payload["recommendations"][0]["raw_priority_score"] = 0.95
        client = _make_analytics_client()
        _mock_client_http(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        rec = result["recommendations"][0]
        assert "raw_priority_score" not in rec
        assert rec["action"] == "keep_as_hard_case"
        assert rec["reason"] == "Dataset is high quality."

    @pytest.mark.asyncio
    async def test_unknown_key_in_redactions_is_dropped(self, monkeypatch) -> None:
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        payload = _base_example_insights_payload()
        payload["redactions"]["raw_suppressed_fields"] = ["signals", "scores"]
        client = _make_analytics_client()
        _mock_client_http(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        assert "raw_suppressed_fields" not in result["redactions"]
        assert result["redactions"]["raw_proprietary_signals_hidden"] is True

    @pytest.mark.asyncio
    async def test_known_aggregate_fields_pass_through_with_identical_values(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        payload = _base_example_insights_payload()
        # inject unknown keys into all aggregates simultaneously
        payload["summary"]["__canary__"] = "must_not_appear"
        payload["cohorts"][0]["__canary__"] = "must_not_appear"
        payload["recommendations"][0]["__canary__"] = "must_not_appear"
        payload["redactions"]["__canary__"] = "must_not_appear"
        client = _make_analytics_client()
        _mock_client_http(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        # known fields in all aggregates pass through with identical values
        assert result["summary"]["example_count"] == 5
        assert result["summary"]["weak_example_count"] == 1
        assert result["summary"]["unstable_example_count"] == 0
        assert result["summary"]["dataset_quality"] == "high"
        assert result["cohorts"][0]["kind"] == "stable_examples"
        assert result["cohorts"][0]["count"] == 4
        assert result["cohorts"][0]["impact"] == "positive"
        assert result["cohorts"][0]["safe_example_refs"] == []
        assert result["cohorts"][0]["recommendation"] == "No action needed."
        assert result["recommendations"][0]["action"] == "keep_as_hard_case"
        assert result["recommendations"][0]["reason"] == "Dataset is high quality."
        assert result["redactions"]["raw_proprietary_signals_hidden"] is True
        assert result["redactions"]["raw_prompt_text_hidden_by_default"] is False
        # injected unknown canary keys absent in every aggregate
        assert "__canary__" not in result["summary"]
        assert "__canary__" not in result["cohorts"][0]
        assert "__canary__" not in result["recommendations"][0]
        assert "__canary__" not in result["redactions"]


class TestServerToolParity:
    """Every name in ANALYTICS_TOOL_NAMES must be registered on the server.

    Guards against defining a *_tool function and forgetting the
    @server.tool() wrapper in server.py (a silently dead tool).
    """

    @pytest.mark.asyncio
    async def test_analytics_tool_names_all_registered_on_server(self) -> None:
        pytest.importorskip("mcp")
        from traigent.analytics_mcp.server import create_server
        from traigent.analytics_mcp.tools import ANALYTICS_TOOL_NAMES

        server = create_server()
        registered = {tool.name for tool in await server.list_tools()}
        missing = set(ANALYTICS_TOOL_NAMES) - registered
        assert not missing, f"tools declared but not registered: {sorted(missing)}"


class TestRunRefRejectedBeforeAnyRequest:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [None, "", "run_123", "internal-uuid-1"])
    async def test_report_and_decision_tools_refuse_non_refs(
        self, monkeypatch, bad
    ) -> None:
        from traigent.analytics_mcp.tools import (
            analytics_get_run_decision_brief_tool,
            analytics_get_run_report_tool,
        )

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        for result in (
            await analytics_get_run_report_tool("proj_abc", bad),
            await analytics_get_run_decision_brief_tool("proj_abc", bad),
        ):
            assert result["ok"] is False
            assert "experiment_run_ref" in result["message"]
        reader.get_run_report.assert_not_called()
        reader.get_run_decision_brief.assert_not_called()


class TestGetExperimentRunRefTool:
    @pytest.mark.asyncio
    async def test_returns_the_ref(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_experiment_run_ref_tool

        reader = AsyncMock()
        reader.get_experiment_run_ref.return_value = _RUN_REF
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_experiment_run_ref_tool("proj_abc", "run-1")

        assert result == {"ok": True, "experiment_run_ref": _RUN_REF}
        reader.get_experiment_run_ref.assert_awaited_once_with("proj_abc", "run-1")

    @pytest.mark.asyncio
    async def test_refusal_text_reaches_the_assistant(self, monkeypatch) -> None:
        from traigent.analytics_mcp.tools import analytics_get_experiment_run_ref_tool
        from traigent.cloud.analytics_client import AnalyticsClientError

        reader = AsyncMock()
        reader.get_experiment_run_ref.side_effect = AnalyticsClientError(
            "This run has no experiment_run_ref: it predates run references."
        )
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_experiment_run_ref_tool("proj_abc", "run-secret-1")

        assert result["ok"] is False
        assert "predates run references" in result["message"]
        assert "run-secret-1" not in str(result)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("project_id", "run_id"), [("", "run-1"), ("p", " ")])
    async def test_blank_ids_send_nothing(
        self, monkeypatch, project_id: str, run_id: str
    ) -> None:
        from traigent.analytics_mcp.tools import analytics_get_experiment_run_ref_tool

        reader = AsyncMock()
        _install_fake_client(monkeypatch, reader)

        result = await analytics_get_experiment_run_ref_tool(project_id, run_id)

        assert result["ok"] is False
        reader.get_experiment_run_ref.assert_not_called()
