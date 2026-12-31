"""Unit tests for BackendAnalyticsClient (the client.analytics read client).

All backend transport is mocked; no live backend is contacted. Fixtures match
the frozen v0 contracts (decision_payload / run_pareto / run_correlations).
"""

from __future__ import annotations

import importlib.util
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

HTTPX_AVAILABLE = importlib.util.find_spec("httpx") is not None

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = [
    pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed"),
    pytest.mark.backend_online,
]


@pytest.fixture()
def decision_payload() -> dict[str, object]:
    """A frozen-v0 decision_payload contract instance."""
    return {
        "run_id": "run_123",
        "project_id": "proj_abc",
        "intent": "iterate",
        "headline": "gpt-4o-mini at temp 0.0 is the best cost/quality tradeoff.",
        "confidence": "high",
        "recommended_action": {
            "kind": "promote_config",
            "config_id": "cfg_7",
            "why": "Top quality at lowest cost on the holdout slice.",
        },
        "evidence": [
            {"type": "pareto", "summary": "cfg_7 is the knee of the frontier."}
        ],
        "drilldowns": [
            {"label": "See the Pareto frontier", "tool": "analytics_get_run_report"}
        ],
        "warnings": [],
    }


@pytest.fixture()
def run_report_payload() -> dict[str, object]:
    return {"run_id": "run_123", "project_id": "proj_abc", "measures": {}}


def _make_client(api_key: str | None = "uk_test_key", jwt_token: str | None = None):
    from traigent.cloud.analytics_client import BackendAnalyticsClient

    return BackendAnalyticsClient(
        backend_url="http://localhost:5000",
        api_key=api_key,
        jwt_token=jwt_token,
    )


def _success_envelope(data: object) -> dict[str, object]:
    return {"success": True, "message": "ok", "data": data}


def _mock_get_response(client, data: object, *, envelope: bool = True):
    mock_response = MagicMock()
    # The Director's endpoints return BARE objects (their frozen contract);
    # every other analytics endpoint returns the {success, data} envelope.
    mock_response.json.return_value = _success_envelope(data) if envelope else data
    mock_response.raise_for_status = MagicMock()
    mock_http = AsyncMock()
    mock_http.get.return_value = mock_response
    client._client = mock_http
    return mock_http, mock_response


_RUN_REF = "experiment_run_" + "0123456789abcdef" * 2


class TestInit:
    def test_defaults_resolve_backend_url_and_key(self) -> None:
        from traigent.cloud.analytics_client import BackendAnalyticsClient

        with (
            patch(
                "traigent.config.backend_config.BackendConfig.get_backend_url",
                return_value="http://localhost:5000",
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_api_key",
                return_value="uk_resolved",  # pragma: allowlist secret
            ),
        ):
            client = BackendAnalyticsClient()

        assert client.backend_url == "http://localhost:5000"
        assert client.api_key == "uk_resolved"  # pragma: allowlist secret
        assert client._client is None

    def test_strips_trailing_slash(self) -> None:
        client = _make_client()
        assert client.backend_url == "http://localhost:5000"

    def test_api_key_uses_x_api_key_header(self) -> None:
        """An API key (no dots) must go in X-API-Key, never as a bearer token."""
        fake_key = "uk_abcdef"
        client = _make_client(api_key=fake_key)
        headers = client._auth_headers()
        assert headers == {"X-API-Key": fake_key}

    def test_dotted_api_key_uses_x_api_key_header(self) -> None:
        """Regression: a three-segment API key is still an API key, not a JWT."""
        client = _make_client(api_key="uk_test.segment.withdots")
        headers = client._auth_headers()
        assert headers == {"X-API-Key": "uk_test.segment.withdots"}
        assert "Authorization" not in headers

    def test_jwt_uses_bearer_header(self) -> None:
        client = _make_client(api_key=None, jwt_token="aaa.bbb.ccc")
        headers = client._auth_headers()
        assert headers == {"Authorization": "Bearer aaa.bbb.ccc"}

    def test_api_key_wins_when_api_key_and_jwt_are_both_set(self) -> None:
        """Match JS buildTraigentHeaders: apiKey wins over jwtToken."""
        fake_key = "uk_abcdef"
        client = _make_client(
            api_key=fake_key,
            jwt_token="aaa.bbb.ccc",
        )

        headers = client._auth_headers()

        assert headers == {"X-API-Key": fake_key}
        assert "Authorization" not in headers


@pytest.mark.skipif(HTTPX_AVAILABLE, reason="only when httpx missing")
def test_init_raises_without_httpx() -> None:  # pragma: no cover - env-dependent
    from traigent.cloud import analytics_client

    with pytest.raises(ImportError, match="httpx is required"):
        analytics_client.BackendAnalyticsClient()


class TestGetClientOffline:
    def test_offline_mode_fails_closed(self, monkeypatch) -> None:
        from traigent.utils.error_handler import OfflineModeError

        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")
        client = _make_client()
        with pytest.raises(OfflineModeError):
            client._get_client()


class TestGetClientHeaders:
    def test_default_headers_include_versioned_user_agent(self, monkeypatch) -> None:
        from traigent.cloud import analytics_client as analytics_client_mod

        captured: dict[str, object] = {}

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs) -> None:
                captured["headers"] = kwargs["headers"]

        monkeypatch.setattr(analytics_client_mod.httpx, "AsyncClient", _FakeAsyncClient)

        fake_key = "uk_abcdef"
        client = _make_client(api_key=fake_key)
        client._get_client()

        headers = captured["headers"]
        assert headers["X-API-Key"] == fake_key
        assert headers["User-Agent"].startswith("traigent-sdk/")


class TestGetRunReport:
    @pytest.mark.asyncio
    async def test_calls_correct_path_and_returns_payload(
        self, run_report_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(run_report_payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        result = await client.get_run_report("proj_abc", _RUN_REF)

        assert result == run_report_payload
        mock_http.get.assert_called_once_with(
            f"/api/v1/projects/proj_abc/experiment-runs/{_RUN_REF}/report",
            headers={"X-Project-Id": "proj_abc"},
            params=None,
        )

    @pytest.mark.asyncio
    async def test_url_encodes_identifiers(self) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"ok": True})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        await client.get_run_report("proj/with slash", _RUN_REF)

        called_path = mock_http.get.call_args.args[0]
        assert called_path == (
            f"/api/v1/projects/proj%2Fwith%20slash/experiment-runs/{_RUN_REF}/report"
        )
        assert mock_http.get.call_args.kwargs["headers"] == {
            "X-Project-Id": "proj/with slash"
        }

    @pytest.mark.asyncio
    async def test_empty_project_id_rejected(self) -> None:
        client = _make_client()
        client._client = AsyncMock()
        with pytest.raises(ValueError, match="project_id"):
            await client.get_run_report("", _RUN_REF)

    @pytest.mark.asyncio
    async def test_non_object_response_raises(self) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = ["not", "an", "object"]
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="expected a JSON object"):
            await client.get_run_report("proj_abc", _RUN_REF)

    @pytest.mark.asyncio
    async def test_bare_dto_response_raises(
        self, run_report_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = run_report_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="success envelope"):
            await client.get_run_report("proj_abc", _RUN_REF)


class TestGetProjectOverview:
    @pytest.mark.asyncio
    async def test_calls_correct_path(self) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(
            {"project_id": "proj_abc", "runs": []}
        )
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        result = await client.get_project_overview("proj_abc")

        assert result == {"project_id": "proj_abc", "runs": []}
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/analytics/optimization-overview",
            headers={"X-Project-Id": "proj_abc"},
            params=None,
        )


class TestCompareRuns:
    @pytest.mark.asyncio
    async def test_posts_run_ids_to_optimization_comparisons(self) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"comparison": []})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        result = await client.compare_runs("proj_abc", ["run_1", "run_2", "run_3"])

        assert result == {"comparison": []}
        path = mock_http.post.call_args.args[0]
        kwargs = mock_http.post.call_args.kwargs
        assert path == "/api/v1/optimization-comparisons"
        assert kwargs["json"] == {"run_ids": ["run_1", "run_2", "run_3"]}
        assert kwargs["headers"] == {"X-Project-Id": "proj_abc"}

    @pytest.mark.asyncio
    async def test_requires_two_runs(self) -> None:
        client = _make_client()
        client._client = AsyncMock()
        with pytest.raises(ValueError, match="at least two"):
            await client.compare_runs("proj_abc", ["run_1"])


class TestGetRunDecisionBrief:
    @pytest.mark.asyncio
    async def test_calls_decision_payload_endpoint_with_project_header(
        self, decision_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(decision_payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        result = await client.get_run_decision_brief(
            "proj_abc",
            _RUN_REF,
            intent="deploy",
        )

        assert result == decision_payload
        path = mock_http.get.call_args.args[0]
        params = mock_http.get.call_args.kwargs["params"]
        headers = mock_http.get.call_args.kwargs["headers"]
        assert (
            path
            == f"/api/v1/projects/proj_abc/experiment-runs/{_RUN_REF}/decision-payload"
        )
        assert params == {"intent": "deploy"}
        assert headers == {"X-Project-Id": "proj_abc"}

    @pytest.mark.asyncio
    async def test_project_segment_comes_only_from_the_project_argument(
        self, decision_payload: dict[str, object], monkeypatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(decision_payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        await client.get_run_decision_brief("proj/abc", _RUN_REF)

        call = mock_http.get.call_args
        assert call.args[0] == (
            f"/api/v1/projects/proj%2Fabc/experiment-runs/{_RUN_REF}/decision-payload"
        )
        assert call.kwargs["headers"] == {"X-Project-Id": "proj/abc"}
        assert call.kwargs["params"] == {"intent": "iterate"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blank", ["", "   "])
    async def test_blank_project_raises_and_sends_nothing(self, blank: str) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http

        with pytest.raises(ValueError, match="project_id"):
            await client.get_run_decision_brief(blank, _RUN_REF)

        mock_http.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_defaults_intent_to_iterate(
        self, decision_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(decision_payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        await client.get_run_decision_brief("proj_abc", _RUN_REF)

        params = mock_http.get.call_args.kwargs["params"]
        assert params["intent"] == "iterate"

    @pytest.mark.asyncio
    async def test_missing_contract_key_fails_closed(
        self, decision_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        malformed = dict(decision_payload)
        malformed.pop("recommended_action")

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(malformed)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="missing required key"):
            await client.get_run_decision_brief("proj_abc", _RUN_REF)

    @pytest.mark.asyncio
    async def test_rejects_unsupported_intent_before_request(self) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http

        with pytest.raises(ValueError, match="intent must be one of"):
            await client.get_run_decision_brief(
                "proj_abc",
                _RUN_REF,
                intent="promote",
            )

        mock_http.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_preserves_and_validates_optional_attribution(
        self, decision_payload: dict[str, object]
    ) -> None:
        """A well-formed first-party attribution block is accepted + surfaced."""
        attribution = {
            "source": "traigent",
            "label": "Traigent",
            "headline": "Traigent tuned this recommendation.",
            "why": "Chosen from your optimization history and run comparison.",
            "basis": ["optimization_history", "run_comparison"],
            "engine": "rules",
        }
        payload_with_attribution = {**decision_payload, "attribution": attribution}

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(payload_with_attribution)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        result = await client.get_run_decision_brief("proj_abc", _RUN_REF)

        assert result == payload_with_attribution
        assert result["attribution"] == attribution

    @pytest.mark.asyncio
    async def test_without_attribution_is_unchanged(
        self, decision_payload: dict[str, object]
    ) -> None:
        """Backward compat: the absent attribution case still works."""
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(decision_payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        result = await client.get_run_decision_brief("proj_abc", _RUN_REF)

        assert result == decision_payload
        assert "attribution" not in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "attribution",
        [
            "not-an-object",
            {"source": "traigent", "label": "Traigent"},  # missing fields
            {  # third-party source
                "source": "acme",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["optimization_history"],
                "engine": "rules",
            },
            {  # empty basis
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": [],
                "engine": "rules",
            },
            {  # unknown basis token
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["mystery_signal"],
                "engine": "rules",
            },
            {  # unhashable basis token (dict) must fail closed, not raise TypeError
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": [{}],
                "engine": "rules",
            },
            {  # non-string, non-dict basis token
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": [123],
                "engine": "rules",
            },
            {  # whitespace-only headline
                "source": "traigent",
                "label": "Traigent",
                "headline": "   ",
                "why": "w",
                "basis": ["optimization_history"],
                "engine": "rules",
            },
            {  # headline exceeds the schema bound
                "source": "traigent",
                "label": "Traigent",
                "headline": "h" * 501,
                "why": "w",
                "basis": ["optimization_history"],
                "engine": "rules",
            },
            {  # why exceeds the schema bound
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w" * 1001,
                "basis": ["optimization_history"],
                "engine": "rules",
            },
            {  # basis tokens must be unique
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["optimization_history", "optimization_history"],
                "engine": "rules",
            },
            {  # unsupported engine
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["optimization_history"],
                "engine": "smartopt",
            },
            {  # unhashable engine (dict) must fail closed, not raise TypeError
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["optimization_history"],
                "engine": {},
            },
            {  # non-string, non-dict engine
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["optimization_history"],
                "engine": 123,
            },
            {  # unexpected extra field
                "source": "traigent",
                "label": "Traigent",
                "headline": "h",
                "why": "w",
                "basis": ["optimization_history"],
                "engine": "rules",
                "internal_signal": 0.99,
            },
        ],
    )
    async def test_malformed_attribution_fails_closed(
        self, decision_payload: dict[str, object], attribution: object
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        payload = {**decision_payload, "attribution": attribution}
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="attribution"):
            await client.get_run_decision_brief("proj_abc", _RUN_REF)


class TestWave2SingleRunAnalytics:
    @pytest.fixture()
    def pareto_payload(self) -> dict[str, object]:
        return {
            "run_id": "run_123",
            "project_id": "proj_abc",
            "measures": {
                "quality": "quality",
                "cost": "cost",
                "latency": "latency",
            },
            "frontier": [],
            "dominated": [],
            "shape": "flat",
            "warnings": [],
        }

    @pytest.fixture()
    def correlations_payload(self) -> dict[str, object]:
        return {
            "run_id": "run_123",
            "method": "spearman",
            "sample_size": 12,
            "measure_correlations": [],
            "parameter_correlations": [],
            "warnings": [],
        }

    @pytest.fixture()
    def leaderboard_payload(self) -> dict[str, object]:
        return {
            "run_id": "run_123",
            "ranking_basis": {
                "objective": "weighted",
                "weights": {"quality": 0.8},
                "constraints": {"cost": 1.0},
            },
            "configs": [],
        }

    @pytest.fixture()
    def parameter_insights_payload(self) -> dict[str, object]:
        return {
            "run_id": "run_123",
            "target_measure": "quality",
            "min_trials": 10,
            "drivers": [],
            "interactions": [],
            "warnings": [],
        }

    @pytest.fixture()
    def example_insights_payload(self) -> dict[str, object]:
        return {
            "run_id": "run_123",
            "privacy_mode": "safe_agent_projection",
            "summary": {
                "example_count": 10,
                "weak_example_count": 2,
                "unstable_example_count": 1,
                "suspicious_example_count": 1,
                "notable_example_count": 3,
                "stable_example_count": 4,
                "dataset_quality": "medium",
            },
            "example_rows": [
                {
                    "safe_example_ref": "exref_0123456789abcdef",
                    "example_id": "ex_a3f4b2c8_17",
                    "review_priority": "high",
                    "difficulty_bucket": "medium",
                    "suspicious_flags": ["possible_mislabel"],
                    "recommended_action": "review_label",
                }
            ],
            "cohorts": [
                {
                    "kind": "weak_examples",
                    "count": 2,
                    "impact": "quality_risk",
                    "safe_example_refs": ["exref_abcdef0123456789"],
                    "recommendation": "Review weak examples before promotion.",
                }
            ],
            "recommendations": [
                {
                    "action": "rebalance_dataset",
                    "reason": "Weak example cohort is non-empty.",
                }
            ],
            "redactions": {
                "raw_proprietary_signals_hidden": True,
                "raw_prompt_text_hidden_by_default": True,
            },
        }

    @pytest.mark.asyncio
    async def test_get_single_run_pareto_calls_endpoint(
        self, pareto_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, mock_response = _mock_get_response(client, pareto_payload)

        result = await client.get_single_run_pareto(
            "proj_abc",
            "run 123",
            x_measure="cost",
            y_measure="quality",
            request_count=5,
        )

        assert result == pareto_payload
        mock_response.raise_for_status.assert_called_once()
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/analytics/runs/run%20123/pareto",
            headers={"X-Project-Id": "proj_abc"},
            params={
                "x_measure": "cost",
                "y_measure": "quality",
                "request_count": "5",
            },
        )

    @pytest.mark.asyncio
    async def test_get_correlation_matrix_calls_endpoint(
        self, correlations_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, mock_response = _mock_get_response(client, correlations_payload)

        result = await client.get_correlation_matrix(
            "proj_abc", "run_123", method="spearman", min_sample=4
        )

        assert result == correlations_payload
        mock_response.raise_for_status.assert_called_once()
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/analytics/runs/run_123/correlations",
            headers={"X-Project-Id": "proj_abc"},
            params={"method": "spearman", "min_sample": "4"},
        )

    @pytest.mark.asyncio
    async def test_get_run_leaderboard_calls_endpoint_with_json_query(
        self, leaderboard_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, mock_response = _mock_get_response(client, leaderboard_payload)

        result = await client.get_run_leaderboard(
            "proj_abc",
            "run_123",
            objective="weighted",
            weights={"quality": 0.8},
            constraints='{"cost":1.0}',
            request_count=7,
            limit=10,
        )

        assert result == leaderboard_payload
        mock_response.raise_for_status.assert_called_once()
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/analytics/runs/run_123/leaderboard",
            headers={"X-Project-Id": "proj_abc"},
            params={
                "objective": "weighted",
                "weights": '{"quality":0.8}',
                "constraints": '{"cost":1.0}',
                "request_count": "7",
                "limit": "10",
            },
        )

    @pytest.mark.asyncio
    async def test_get_parameter_insights_calls_endpoint(
        self, parameter_insights_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, mock_response = _mock_get_response(
            client, parameter_insights_payload
        )

        result = await client.get_parameter_insights(
            "proj_abc",
            "run_123",
            target_measure="accuracy",
            min_trials=12,
            top_k=5,
        )

        assert result == parameter_insights_payload
        mock_response.raise_for_status.assert_called_once()
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/analytics/runs/run_123/parameter-insights",
            headers={"X-Project-Id": "proj_abc"},
            params={
                "target_measure": "accuracy",
                "min_trials": "12",
                "top_k": "5",
            },
        )

    @pytest.mark.asyncio
    async def test_get_example_insights_calls_endpoint(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, mock_response = _mock_get_response(client, example_insights_payload)

        result = await client.get_example_insights("proj_abc", "run 123")

        assert result == example_insights_payload
        assert result is not example_insights_payload
        rows = result["example_rows"]
        assert isinstance(rows, list)
        assert set(rows[0]) == {
            "safe_example_ref",
            "example_id",
            "review_priority",
            "difficulty_bucket",
            "suspicious_flags",
            "recommended_action",
        }
        # The client-owned identity passes through verbatim (TraigentSchema
        # 5.6.0): it enables the caller's local content join and carries no
        # signal values.
        assert rows[0]["example_id"] == "ex_a3f4b2c8_17"
        mock_response.raise_for_status.assert_called_once()
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/analytics/runs/run%20123/example-insights",
            headers={"X-Project-Id": "proj_abc"},
            params=None,
        )

    @pytest.mark.asyncio
    async def test_get_example_insights_projects_extra_raw_row_fields(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        extended_payload = dict(example_insights_payload)
        rows = example_insights_payload["example_rows"]
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        extended_payload["example_rows"] = [
            {
                **rows[0],
                "composite_score": 0.9,
                "success_rate": 0.1,
                "example_id": "raw-123",
            }
        ]
        _, _ = _mock_get_response(client, extended_payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        result_rows = result["example_rows"]
        assert isinstance(result_rows, list)
        row = result_rows[0]
        assert isinstance(row, dict)
        assert set(row) == {
            "safe_example_ref",
            "example_id",
            "review_priority",
            "difficulty_bucket",
            "suspicious_flags",
            "recommended_action",
        }
        assert "composite_score" not in row
        assert "success_rate" not in row
        # example_id is an allowlisted identity field (TraigentSchema 5.6.0),
        # not a raw signal: it passes through while unknown fields are dropped.
        assert row["example_id"] == "raw-123"

    @pytest.mark.asyncio
    async def test_get_example_insights_accepts_row_without_example_id(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """example_id is optional: unresolved rows stay exref_-only and pass."""
        client = _make_client()
        payload = dict(example_insights_payload)
        rows = example_insights_payload["example_rows"]
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        legacy_row = {k: v for k, v in rows[0].items() if k != "example_id"}
        payload["example_rows"] = [legacy_row]
        _mock_get_response(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        result_rows = result["example_rows"]
        assert isinstance(result_rows, list)
        assert isinstance(result_rows[0], dict)
        assert "example_id" not in result_rows[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "bad_value", "message"),
        [
            ("review_priority", "urgent", "review_priority"),
            ("difficulty_bucket", "hard", "difficulty_bucket"),
            ("recommended_action", "review_before_promotion", "recommended_action"),
            ("suspicious_flags", ["format_drift"], "suspicious_flags"),
            ("safe_example_ref", "exref_bad", "safe_example_ref"),
            # example_id is identity-only: a number here would be a covert
            # signal channel, and empty/oversized values are off-contract.
            ("example_id", 0.91, "example_id"),
            ("example_id", 17, "example_id"),
            ("example_id", "", "example_id"),
            ("example_id", "x" * 256, "example_id"),
        ],
    )
    async def test_get_example_insights_rejects_invalid_row_fields(
        self,
        example_insights_payload: dict[str, object],
        field: str,
        bad_value: object,
        message: str,
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        rows = example_insights_payload["example_rows"]
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        payload["example_rows"] = [{**rows[0], field: bad_value}]
        _mock_get_response(client, payload)

        with pytest.raises(AnalyticsClientError, match=message):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "recommended_action",
        [
            "review_label",
            "clarify_expected_output",
            "increase_repetitions",
            "replace_or_rewrite",
            "keep_as_hard_case",
            "inspect_evaluator",
        ],
    )
    async def test_get_example_insights_accepts_all_current_recommended_action_values(
        self,
        example_insights_payload: dict[str, object],
        recommended_action: str,
    ) -> None:
        """The retirement of remove_redundant must not disturb any surviving value."""
        client = _make_client()
        payload = dict(example_insights_payload)
        rows = example_insights_payload["example_rows"]
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        payload["example_rows"] = [
            {**rows[0], "recommended_action": recommended_action}
        ]
        _mock_get_response(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        rows_out = result["example_rows"]
        assert isinstance(rows_out, list)
        assert rows_out[0]["recommended_action"] == recommended_action

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_retired_remove_redundant_action(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """remove_redundant is retired (Rule 0 / TraigentSchema PR #389): subtractive
        curation advice keyed to an observed signal biases the customer's own
        measurement if acted on (top-15-by-observed-discrimination pruning gave
        -0.202 vs a true -0.073, 2.77x biased; random pruning was unbiased). A
        response that still carries this value — e.g. from a stale/un-upgraded
        backend — must now be rejected fail-closed rather than silently passed
        through to the caller.
        """
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        rows = example_insights_payload["example_rows"]
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        payload["example_rows"] = [
            {**rows[0], "recommended_action": "remove_redundant"}
        ]
        _mock_get_response(client, payload)

        with pytest.raises(AnalyticsClientError, match="recommended_action"):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_too_many_rows(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        rows = example_insights_payload["example_rows"]
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        payload["example_rows"] = [
            {**rows[0], "safe_example_ref": f"exref_{index:016x}"}
            for index in range(101)
        ]
        _mock_get_response(client, payload)

        with pytest.raises(AnalyticsClientError, match="at most 100"):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_conforming_summary_and_cohorts_pass_unchanged(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """A conforming payload's summary/cohort values pass through unchanged."""
        client = _make_client()
        _mock_get_response(client, example_insights_payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        assert result["summary"] == example_insights_payload["summary"]
        assert result["cohorts"] == example_insights_payload["cohorts"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dataset_quality", ["low", "medium", "high"])
    async def test_get_example_insights_accepts_all_dataset_quality_enum_values(
        self,
        example_insights_payload: dict[str, object],
        dataset_quality: str,
    ) -> None:
        client = _make_client()
        payload = dict(example_insights_payload)
        summary = payload["summary"]
        assert isinstance(summary, dict)
        payload["summary"] = {**summary, "dataset_quality": dataset_quality}
        _mock_get_response(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        assert result["summary"]["dataset_quality"] == dataset_quality

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_raw_dataset_quality_value(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """A backend regression emitting a raw value in dataset_quality must fail closed."""
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        summary = payload["summary"]
        assert isinstance(summary, dict)
        payload["summary"] = {
            **summary,
            "dataset_quality": "raw prompt text leaked from backend",
        }
        _mock_get_response(client, payload)

        with pytest.raises(AnalyticsClientError, match=r"summary\.dataset_quality"):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_missing_dataset_quality(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        summary = payload["summary"]
        assert isinstance(summary, dict)
        payload["summary"] = {
            key: value for key, value in summary.items() if key != "dataset_quality"
        }
        _mock_get_response(client, payload)

        with pytest.raises(AnalyticsClientError, match=r"summary\.dataset_quality"):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_non_exref_cohort_safe_example_refs(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """A backend regression placing raw content in safe_example_refs must fail closed."""
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        cohorts = payload["cohorts"]
        assert isinstance(cohorts, list)
        assert isinstance(cohorts[0], dict)
        payload["cohorts"] = [
            {**cohorts[0], "safe_example_refs": ["please summarize this raw prompt"]}
        ]
        _mock_get_response(client, payload)

        with pytest.raises(
            AnalyticsClientError, match=r"cohorts\[0\]\.safe_example_refs"
        ):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_non_list_cohort_safe_example_refs(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """A nested object/scalar in place of the refs list must fail closed."""
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        cohorts = payload["cohorts"]
        assert isinstance(cohorts, list)
        assert isinstance(cohorts[0], dict)
        payload["cohorts"] = [{**cohorts[0], "safe_example_refs": {"nested": "object"}}]
        _mock_get_response(client, payload)

        with pytest.raises(
            AnalyticsClientError,
            match=r"cohorts\[0\]\.safe_example_refs must be a list",
        ):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_too_many_cohort_safe_example_refs(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        payload = dict(example_insights_payload)
        cohorts = payload["cohorts"]
        assert isinstance(cohorts, list)
        assert isinstance(cohorts[0], dict)
        payload["cohorts"] = [
            {
                **cohorts[0],
                "safe_example_refs": [f"exref_{index:016x}" for index in range(51)],
            }
        ]
        _mock_get_response(client, payload)

        with pytest.raises(AnalyticsClientError, match="at most 50 refs"):
            await client.get_example_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_get_example_insights_allows_cohort_without_safe_example_refs(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        """safe_example_refs is optional per cohort; its absence is not a violation."""
        client = _make_client()
        payload = dict(example_insights_payload)
        cohorts = payload["cohorts"]
        assert isinstance(cohorts, list)
        assert isinstance(cohorts[0], dict)
        payload["cohorts"] = [
            {
                key: value
                for key, value in cohorts[0].items()
                if key != "safe_example_refs"
            }
        ]
        _mock_get_response(client, payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        assert "safe_example_refs" not in result["cohorts"][0]

    @pytest.mark.asyncio
    async def test_get_example_insights_drops_unknown_top_level_keys(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        extended_payload = dict(example_insights_payload)
        extended_payload["raw_dataset_scores"] = {"composite_score": 0.9}
        _mock_get_response(client, extended_payload)

        result = await client.get_example_insights("proj_abc", "run_123")

        assert list(result) == [
            "run_id",
            "privacy_mode",
            "summary",
            "example_rows",
            "cohorts",
            "recommendations",
            "redactions",
        ]
        assert "raw_dataset_scores" not in result

    @pytest.mark.asyncio
    async def test_get_example_insights_rejects_empty_ids(
        self, example_insights_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, example_insights_payload)

        with pytest.raises(ValueError, match="project_id"):
            await client.get_example_insights("", "run_123")
        with pytest.raises(ValueError, match="run_id"):
            await client.get_example_insights("proj_abc", " ")

        mock_http.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_defaults_match_backend_query_schema(
        self,
        pareto_payload: dict[str, object],
        correlations_payload: dict[str, object],
        leaderboard_payload: dict[str, object],
        parameter_insights_payload: dict[str, object],
    ) -> None:
        cases = [
            (
                lambda client: client.get_single_run_pareto("proj_abc", "run_123"),
                pareto_payload,
                "pareto",
                {
                    "x_measure": "cost",
                    "y_measure": "quality",
                    "request_count": "1",
                },
            ),
            (
                lambda client: client.get_correlation_matrix("proj_abc", "run_123"),
                correlations_payload,
                "correlations",
                {"method": "pearson", "min_sample": "3"},
            ),
            (
                lambda client: client.get_run_leaderboard("proj_abc", "run_123"),
                leaderboard_payload,
                "leaderboard",
                {
                    "objective": "weighted",
                    "request_count": "1",
                    "limit": "50",
                },
            ),
            (
                lambda client: client.get_parameter_insights("proj_abc", "run_123"),
                parameter_insights_payload,
                "parameter-insights",
                {
                    "target_measure": "quality",
                    "min_trials": "10",
                    "top_k": "10",
                },
            ),
        ]

        for call, payload, tail, expected_params in cases:
            client = _make_client()
            mock_http, _ = _mock_get_response(client, payload)

            await call(client)

            assert mock_http.get.call_args.args[0] == (
                f"/api/v1/projects/proj_abc/analytics/runs/run_123/{tail}"
            )
            assert mock_http.get.call_args.kwargs["params"] == expected_params

    @pytest.mark.asyncio
    async def test_missing_required_dto_keys_fail_closed(
        self,
        pareto_payload: dict[str, object],
        correlations_payload: dict[str, object],
        leaderboard_payload: dict[str, object],
        parameter_insights_payload: dict[str, object],
        example_insights_payload: dict[str, object],
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        cases = [
            (
                "shape",
                pareto_payload,
                lambda client: client.get_single_run_pareto("proj_abc", "run_123"),
            ),
            (
                "sample_size",
                correlations_payload,
                lambda client: client.get_correlation_matrix("proj_abc", "run_123"),
            ),
            (
                "ranking_basis",
                leaderboard_payload,
                lambda client: client.get_run_leaderboard("proj_abc", "run_123"),
            ),
            (
                "drivers",
                parameter_insights_payload,
                lambda client: client.get_parameter_insights("proj_abc", "run_123"),
            ),
            (
                "redactions",
                example_insights_payload,
                lambda client: client.get_example_insights("proj_abc", "run_123"),
            ),
        ]

        for missing_key, payload, call in cases:
            malformed = dict(payload)
            malformed.pop(missing_key)
            client = _make_client()
            _mock_get_response(client, malformed)

            with pytest.raises(AnalyticsClientError, match=missing_key):
                await call(client)

    @pytest.mark.asyncio
    async def test_malformed_envelope_fails_closed(self) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = {"success": True}
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="success envelope"):
            await client.get_parameter_insights("proj_abc", "run_123")

    @pytest.mark.asyncio
    async def test_transport_error_surfaces_before_unwrap(
        self, pareto_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        _, mock_response = _mock_get_response(client, pareto_payload)
        mock_response.raise_for_status.side_effect = RuntimeError("http error")

        with pytest.raises(RuntimeError, match="http error"):
            await client.get_single_run_pareto("proj_abc", "run_123")


# --- SDK #1893: W3C traceparent injection on analytics backend calls ---------
# Follow-up to #1882/#1892. BackendAnalyticsClient uses a *cached, long-lived*
# httpx.AsyncClient, so trace context must be injected per-request (never frozen
# into the cached client's default headers, which would go stale).

import re  # noqa: E402
import sys  # noqa: E402
from contextlib import contextmanager  # noqa: E402

from opentelemetry.sdk.trace import TracerProvider as _SdkTracerProvider  # noqa: E402

_TRACEPARENT_RE = re.compile(r"^00-[0-9a-f]{32}-[0-9a-f]{16}-0[0-9a-f]$")


@contextmanager
def _recording_span():
    """Attach a real, recording OTel span to the current context.

    Uses a *local* SDK ``TracerProvider`` (never the global one) so the test
    does not pollute global tracing state.
    """
    provider = _SdkTracerProvider()
    tracer = provider.get_tracer("test-sdk-1893-analytics")
    with tracer.start_as_current_span("test-span") as span:
        yield span


class TestAnalyticsTraceparentInjection:
    """SDK #1893: analytics backend calls carry a per-request W3C traceparent."""

    @pytest.mark.asyncio
    async def test_get_request_carries_traceparent_matching_active_span(self) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"ok": True})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        with _recording_span() as span:
            await client.get_run_report("proj_abc", _RUN_REF)
            expected_trace_id = format(span.get_span_context().trace_id, "032x")

        headers = mock_http.get.call_args.kwargs["headers"]
        assert _TRACEPARENT_RE.match(headers["traceparent"]), headers["traceparent"]
        assert headers["traceparent"].split("-")[1] == expected_trace_id
        # Caller-supplied project header still rides alongside.
        assert headers["X-Project-Id"] == "proj_abc"

    @pytest.mark.asyncio
    async def test_post_request_carries_traceparent_matching_active_span(self) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"comparison": []})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        with _recording_span() as span:
            await client.compare_runs("proj_abc", ["run_1", "run_2"])
            expected_trace_id = format(span.get_span_context().trace_id, "032x")

        headers = mock_http.post.call_args.kwargs["headers"]
        assert headers["traceparent"].split("-")[1] == expected_trace_id
        assert headers["X-Project-Id"] == "proj_abc"

    @pytest.mark.asyncio
    async def test_post_json_site_carries_traceparent_matching_active_span(
        self,
    ) -> None:
        """Direct coverage of the _post_json injection site (used by e.g.
        observability cohort compare). It builds NO per-request headers of its
        own, so this proves the empty-headers -> per-request-injection path."""
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"ok": True})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        with _recording_span() as span:
            await client._post_json(
                "/api/v1/observability/x/analysis/compare",
                what="observability cohort comparison",
                json_body={"a": 1},
            )
            expected_trace_id = format(span.get_span_context().trace_id, "032x")

        headers = mock_http.post.call_args.kwargs["headers"]
        assert _TRACEPARENT_RE.match(headers["traceparent"]), headers["traceparent"]
        assert headers["traceparent"].split("-")[1] == expected_trace_id

    @pytest.mark.asyncio
    async def test_cached_client_default_headers_never_carry_traceparent(
        self, monkeypatch
    ) -> None:
        """Staleness guard: even when a span is active at client-construction
        time, the cached client's DEFAULT headers must carry no trace context.
        Trace context rides per-request only (see #1892 rev-3)."""
        from traigent.cloud import analytics_client as analytics_client_mod

        captured: dict[str, object] = {}

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs) -> None:
                captured["headers"] = kwargs["headers"]

        monkeypatch.setattr(analytics_client_mod.httpx, "AsyncClient", _FakeAsyncClient)

        client = _make_client(api_key="uk_abcdef")
        with _recording_span():
            client._get_client()

        default_headers = captured["headers"]
        assert not any(
            name.lower() in ("traceparent", "tracestate") for name in default_headers
        ), default_headers

    @pytest.mark.asyncio
    async def test_no_span_headers_are_byte_identical(self) -> None:
        """No active span -> per-request headers are byte-identical to the
        pre-#1893 headers (the injection is a pure no-op)."""
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"ok": True})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.get.return_value = mock_response
        client._client = mock_http

        await client.get_run_report("proj_abc", _RUN_REF)

        headers = mock_http.get.call_args.kwargs["headers"]
        assert headers == {"X-Project-Id": "proj_abc"}

    @pytest.mark.asyncio
    async def test_no_span_post_headers_byte_identical(self) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope({"ok": True})
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        # _post_json path (no per-request headers pre-#1893) -> empty dict now.
        await client.compare_runs("proj_abc", ["run_1", "run_2"])
        assert mock_http.post.call_args.kwargs["headers"] == {
            "X-Project-Id": "proj_abc"
        }

    def test_helper_is_noop_without_opentelemetry(self) -> None:
        """Degrade path: with opentelemetry unimportable, _request_headers is a
        silent no-op returning the caller's headers unchanged."""
        client = _make_client()
        with patch.dict(
            sys.modules,
            {
                "opentelemetry": None,
                "opentelemetry.trace.propagation.tracecontext": None,
            },
        ):
            result = client._request_headers({"X-Project-Id": "p"})
        assert result == {"X-Project-Id": "p"}

    @pytest.mark.asyncio
    async def test_caller_supplied_traceparent_not_overridden(self) -> None:
        caller_tp = "00-" + "b" * 32 + "-" + "c" * 16 + "-01"
        client = _make_client()
        with _recording_span():
            result = client._request_headers({"traceparent": caller_tp})
        assert result == {"traceparent": caller_tp}


# === Director v0 (advisory-only) ===
#
# Frozen contract: ~/.claude/plans/director-v0-contract/ rev 2. Three thin
# pass-throughs (director_start / director_turn / director_state). C1: no
# client-composed free text anywhere in these requests.


@pytest.fixture()
def director_session_payload() -> dict[str, object]:
    return {
        "session_id": "ds_" + "a" * 32,
        "workflow_kind": "optimization_run_advisory",
        "owner_scope": {"access": "owner"},
        "status": "open",
        "revision": 1,
        "advisory_only": True,
        "evidence": [],
        "evidence_state": "no_registered_evidence",
        "created_at": "2026-09-19T00:00:00Z",
    }


@pytest.fixture()
def director_turn_payload() -> dict[str, object]:
    return {
        "turn_id": "dt_" + "b" * 32,
        "session_id": "ds_" + "a" * 32,
        "session_revision": 2,
        "advisory_only": True,
        "guidance_status": "ok",
        "reason_code": "be_recommendation_followed",
        "be_recommendation": None,
        "director": None,
        "evidence": [],
        "blockers": [],
        "replayed": False,
    }


@pytest.fixture()
def director_state_payload() -> dict[str, object]:
    return {
        "session_id": "ds_" + "a" * 32,
        "workflow_kind": "optimization_run_advisory",
        "owner_scope": {"access": "owner"},
        "status": "open",
        "revision": 1,
        "advisory_only": True,
        "evidence_state": "no_registered_evidence",
        "evidence": [],
        "open_instruction": None,
        "last_turn": None,
        "created_at": "2026-09-19T00:00:00Z",
        "updated_at": "2026-09-19T00:00:00Z",
    }


class TestDirectorStart:
    @pytest.mark.asyncio
    async def test_posts_project_id_in_body_with_idempotency_header(
        self, director_session_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = director_session_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        result = await client.director_start(
            "proj_abc", run_ids=["run_1"], idempotency_key="idem-1"
        )

        assert result == director_session_payload
        path = mock_http.post.call_args.args[0]
        kwargs = mock_http.post.call_args.kwargs
        assert path == "/api/v1/director/sessions"
        assert kwargs["json"] == {
            "project_id": "proj_abc",
            "workflow_kind": "optimization_run_advisory",
            "run_ids": ["run_1"],
        }
        assert kwargs["headers"] == {"Idempotency-Key": "idem-1"}

    @pytest.mark.asyncio
    async def test_generates_idempotency_key_when_not_supplied(
        self, director_session_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = director_session_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        await client.director_start("proj_abc")

        headers = mock_http.post.call_args.kwargs["headers"]
        assert headers["Idempotency-Key"]
        body = mock_http.post.call_args.kwargs["json"]
        assert "run_ids" not in body

    @pytest.mark.asyncio
    async def test_rejects_empty_project_id_before_request(self) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http
        with pytest.raises(ValueError, match="project_id"):
            await client.director_start("")
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_unsupported_workflow_kind_before_request(self) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http
        with pytest.raises(ValueError, match="workflow_kind"):
            await client.director_start("proj_abc", workflow_kind="bogus")
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_more_than_one_run_id_before_request(self) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http
        with pytest.raises(ValueError, match="at most one run_id"):
            await client.director_start("proj_abc", run_ids=["run_1", "run_2"])
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_contract_key_fails_closed(
        self, director_session_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        malformed = dict(director_session_payload)
        malformed.pop("revision")

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = malformed
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="missing required key"):
            await client.director_start("proj_abc")


class TestDirectorTurn:
    @pytest.mark.asyncio
    async def test_posts_to_turn_endpoint_with_idempotency_header(
        self, director_turn_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = director_turn_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        session_id = "ds_" + "a" * 32
        report = {"instruction_id": "di_" + "c" * 32, "status": "done"}
        result = await client.director_turn(
            session_id,
            1,
            intent="report_progress",
            report=report,
            idempotency_key="idem-2",
        )

        assert result == director_turn_payload
        path = mock_http.post.call_args.args[0]
        kwargs = mock_http.post.call_args.kwargs
        assert path == f"/api/v1/director/sessions/{session_id}/turn"
        assert kwargs["json"] == {
            "session_revision": 1,
            "intent": "report_progress",
            "report": report,
        }
        assert kwargs["headers"] == {"Idempotency-Key": "idem-2"}

    @pytest.mark.asyncio
    async def test_defaults_intent_and_omits_report_when_absent(
        self, director_turn_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = director_turn_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        await client.director_turn("ds_" + "a" * 32, 1)

        body = mock_http.post.call_args.kwargs["json"]
        assert body["intent"] == "ask_next_step"
        assert "report" not in body
        headers = mock_http.post.call_args.kwargs["headers"]
        assert headers["Idempotency-Key"]

    @pytest.mark.asyncio
    async def test_rejects_unsupported_intent_before_request(self) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http
        with pytest.raises(ValueError, match="intent must be one of"):
            await client.director_turn("ds_" + "a" * 32, 1, intent="bogus")
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_non_positive_revision_before_request(self) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http
        with pytest.raises(ValueError, match="session_revision"):
            await client.director_turn("ds_" + "a" * 32, 0)
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_contract_key_fails_closed(
        self, director_turn_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        malformed = dict(director_turn_payload)
        malformed.pop("guidance_status")

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = malformed
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError, match="missing required key"):
            await client.director_turn("ds_" + "a" * 32, 1)

    @pytest.mark.asyncio
    async def test_forwards_client_report_verbatim(
        self, director_turn_payload: dict[str, object]
    ) -> None:
        """R1 feed: a client-reported validity-check failure must reach the
        backend so it can force `investigate_first` before any model call."""
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = director_turn_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        client_report = {
            "validity_checks": [{"check": "scorer_discrimination", "status": "failed"}]
        }
        await client.director_turn("ds_" + "a" * 32, 1, client_report=client_report)

        body = mock_http.post.call_args.kwargs["json"]
        assert body["client_report"] == client_report

    @pytest.mark.asyncio
    async def test_omits_client_report_when_absent(
        self, director_turn_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = director_turn_payload
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        await client.director_turn("ds_" + "a" * 32, 1)

        body = mock_http.post.call_args.kwargs["json"]
        assert "client_report" not in body


async def _capture_director_turn_key(**kwargs: object) -> str:
    """Call ``client.director_turn(**kwargs)`` against a fresh mocked client
    and return the ``Idempotency-Key`` header it actually sent."""
    client = _make_client()
    payload = {
        "turn_id": "dt_" + "b" * 32,
        "session_id": kwargs.get("session_id", "ds_" + "a" * 32),
        "session_revision": 99,
        "advisory_only": True,
        "guidance_status": "ok",
        "reason_code": "be_recommendation_followed",
        "evidence": [],
        "blockers": [],
        "replayed": False,
    }
    mock_response = MagicMock()
    mock_response.json.return_value = payload
    mock_response.raise_for_status = MagicMock()
    mock_http = AsyncMock()
    mock_http.post.return_value = mock_response
    client._client = mock_http

    await client.director_turn(**kwargs)
    headers = mock_http.post.call_args.kwargs["headers"]
    return headers["Idempotency-Key"]


async def _capture_director_start_key(**kwargs: object) -> str:
    """Call ``client.director_start(**kwargs)`` against a fresh mocked client
    and return the ``Idempotency-Key`` header it actually sent."""
    client = _make_client()
    payload = {
        "session_id": "ds_" + "a" * 32,
        "workflow_kind": "optimization_run_advisory",
        "owner_scope": {"access": "owner"},
        "status": "open",
        "revision": 1,
        "advisory_only": True,
        "evidence": [],
        "evidence_state": "no_registered_evidence",
        "created_at": "2026-09-19T00:00:00Z",
    }
    mock_response = MagicMock()
    mock_response.json.return_value = payload
    mock_response.raise_for_status = MagicMock()
    mock_http = AsyncMock()
    mock_http.post.return_value = mock_response
    client._client = mock_http

    await client.director_start(**kwargs)
    headers = mock_http.post.call_args.kwargs["headers"]
    return headers["Idempotency-Key"]


class TestDirectorIdempotencyKeyDerivation:
    """state-rules.md §8.2 (BLOCKING).

    The SDK previously minted a fresh ``uuid4()`` per call: a network retry
    of the exact same request never matched its original
    ``(session_id, idempotency_key)`` pair, so the duplicate-replay branch
    (state-rules.md §2 step 2) was dead code -- a retry got
    ``409 stale_revision`` instead of its original answer, precisely the
    failure the replay-before-stale-revision ordering exists to prevent.
    The key must instead be DERIVED from request content.
    """

    @pytest.mark.asyncio
    async def test_turn_two_identical_calls_derive_the_same_key(self) -> None:
        session_id = "ds_" + "a" * 32
        key_a = await _capture_director_turn_key(
            session_id=session_id, session_revision=5, intent="ask_next_step"
        )
        key_b = await _capture_director_turn_key(
            session_id=session_id, session_revision=5, intent="ask_next_step"
        )
        assert key_a == key_b
        assert key_a.startswith("dk_")

    @pytest.mark.asyncio
    async def test_turn_differing_body_derives_a_different_key(self) -> None:
        session_id = "ds_" + "a" * 32
        key_ask = await _capture_director_turn_key(
            session_id=session_id, session_revision=5, intent="ask_next_step"
        )
        key_report = await _capture_director_turn_key(
            session_id=session_id, session_revision=5, intent="report_progress"
        )
        assert key_ask != key_report

    @pytest.mark.asyncio
    async def test_turn_stale_session_revision_retry_with_identical_body_still_replays(
        self,
    ) -> None:
        """state-rules.md §2: duplicate replay fires even when
        session_revision is now stale server-side -- that is the whole
        point. A genuine retry resends the exact session_revision it
        originally computed, so the derived key must be unchanged regardless
        of what the server's current revision has since become."""
        session_id = "ds_" + "a" * 32
        original = await _capture_director_turn_key(
            session_id=session_id, session_revision=5, intent="ask_next_step"
        )
        retry = await _capture_director_turn_key(
            session_id=session_id, session_revision=5, intent="ask_next_step"
        )
        assert original == retry

    @pytest.mark.asyncio
    async def test_turn_explicit_idempotency_key_override_is_honoured(self) -> None:
        session_id = "ds_" + "a" * 32
        key = await _capture_director_turn_key(
            session_id=session_id,
            session_revision=5,
            intent="ask_next_step",
            idempotency_key="caller-supplied-key",
        )
        assert key == "caller-supplied-key"

    @pytest.mark.asyncio
    async def test_start_two_identical_calls_derive_the_same_key(self) -> None:
        key_a = await _capture_director_start_key(project_id="proj_abc")
        key_b = await _capture_director_start_key(project_id="proj_abc")
        assert key_a == key_b
        assert key_a.startswith("dk_")

    @pytest.mark.asyncio
    async def test_start_differing_body_derives_a_different_key(self) -> None:
        key_a = await _capture_director_start_key(project_id="proj_abc")
        key_b = await _capture_director_start_key(project_id="proj_xyz")
        assert key_a != key_b

    @pytest.mark.asyncio
    async def test_start_explicit_idempotency_key_override_is_honoured(self) -> None:
        key = await _capture_director_start_key(
            project_id="proj_abc", idempotency_key="caller-supplied-key"
        )
        assert key == "caller-supplied-key"


class TestDirectorState:
    @pytest.mark.asyncio
    async def test_calls_state_endpoint(
        self, director_state_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, _mock_response = _mock_get_response(
            client, director_state_payload, envelope=False
        )

        session_id = "ds_" + "a" * 32
        result = await client.director_state(session_id)

        assert result == director_state_payload
        path = mock_http.get.call_args.args[0]
        assert path == f"/api/v1/director/sessions/{session_id}/state"

    @pytest.mark.asyncio
    async def test_missing_contract_key_fails_closed(
        self, director_state_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        malformed = dict(director_state_payload)
        malformed.pop("open_instruction")

        client = _make_client()
        _mock_get_response(client, malformed)

        with pytest.raises(AnalyticsClientError, match="missing required key"):
            await client.director_state("ds_" + "a" * 32)


class TestDirectorResponsesAreBareObjects:
    """The Director's frozen contract defines BARE response bodies.

    Found against a real backend on 2026-09-21: every Director call raised
    ``malformed_response`` because the client demanded the analytics
    ``{success, data}`` envelope, while the tests above wrapped the payload the
    same wrong way and passed. These pin the contract shape directly.
    """

    @pytest.mark.asyncio
    async def test_an_enveloped_director_reply_is_not_the_contract(
        self, director_session_payload: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        mock_response = MagicMock()
        mock_response.json.return_value = _success_envelope(director_session_payload)
        mock_response.raise_for_status = MagicMock()
        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        with pytest.raises(AnalyticsClientError):
            await client.director_start("proj_1")


class TestExperimentRunRefCheck:
    @pytest.mark.asyncio
    async def test_valid_ref_sends_exact_report_path(self) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, {"ok": True})

        await client.get_run_report("proj_abc", _RUN_REF)

        assert mock_http.get.call_args.args[0] == (
            f"/api/v1/projects/proj_abc/experiment-runs/{_RUN_REF}/report"
        )

    @pytest.mark.asyncio
    async def test_decision_payload_path_carries_intent(
        self, decision_payload: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, decision_payload)

        await client.get_run_decision_brief("proj_abc", _RUN_REF, "deploy")

        assert mock_http.get.call_args.args[0] == (
            f"/api/v1/projects/proj_abc/experiment-runs/{_RUN_REF}/decision-payload"
        )
        assert mock_http.get.call_args.kwargs["params"] == {"intent": "deploy"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad",
        [
            None,
            "",
            "run_123",
            "9f2c1d0e-1111-2222-3333-444455556666",
            "experiment_run_" + "0123456789ABCDEF" * 2,
            "experiment_run_0123",
            _RUN_REF + "x",
            _RUN_REF + "/../x",
        ],
    )
    @pytest.mark.parametrize("which", ["report", "decision"])
    async def test_non_ref_is_refused_and_nothing_is_sent(self, bad, which) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http

        with pytest.raises(ValueError, match="experiment_run_ref") as excinfo:
            if which == "report":
                await client.get_run_report("proj_abc", bad)
            else:
                await client.get_run_decision_brief("proj_abc", bad)

        mock_http.get.assert_not_called()
        assert str(bad) not in str(excinfo.value) or not bad


class TestGetExperimentRunRef:
    @pytest.mark.asyncio
    async def test_reads_one_results_row_once(self) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(
            client,
            {
                "experiment_run_ref": _RUN_REF,
                "results": [{"configuration": "row-secret"}],
                "total": 1,
            },
            envelope=False,
        )

        assert await client.get_experiment_run_ref("proj_abc", "run-1") == _RUN_REF

        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/experiment-runs/run-1/results",
            headers={"X-Project-Id": "proj_abc"},
            params={"per_page": "1"},
        )

    @pytest.mark.asyncio
    async def test_quotes_both_path_parts(self) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(
            client, {"experiment_run_ref": _RUN_REF}, envelope=False
        )

        await client.get_experiment_run_ref("p/../x?y#z", "r/../../report?view=results")

        assert mock_http.get.call_args.args[0] == (
            "/api/v1/projects/p%2F..%2Fx%3Fy%23z/experiment-runs/"
            "r%2F..%2F..%2Freport%3Fview%3Dresults/results"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("project_id", "run_id"), [("..", "run-1"), ("proj_abc", ".."), ("p", ".")]
    )
    async def test_dot_segments_send_nothing(
        self, project_id: str, run_id: str
    ) -> None:
        client = _make_client()
        client._client = AsyncMock()
        with pytest.raises(ValueError):
            await client.get_experiment_run_ref(project_id, run_id)
        client._client.get.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "message"),
        [
            ({"experiment_run_ref": None}, "predates run references"),
            ({"status": "COMPLETED"}, "Malformed run results response"),
            ({"experiment_run_ref": "run-secret-1"}, "Malformed run results response"),
            (["run-secret-1"], "Malformed run results response"),
        ],
    )
    async def test_no_usable_ref_is_a_fixed_error_after_one_request(
        self, body: object, message: str
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        mock_http, _ = _mock_get_response(client, body, envelope=False)

        with pytest.raises(AnalyticsClientError, match=message) as excinfo:
            await client.get_experiment_run_ref("proj_abc", "run-secret-1")

        assert "run-secret-1" not in str(excinfo.value)
        assert mock_http.get.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("optimization_only", [False, True])
    async def test_wire_request_is_bodyless_with_only_per_page(
        self, monkeypatch, optimization_only: bool
    ) -> None:
        if optimization_only:
            monkeypatch.setenv("TRAIGENT_OPTIMIZATION_ONLY", "true")
        import httpx

        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"experiment_run_ref": _RUN_REF})

        client = _make_client()
        client._get_client()._transport = httpx.MockTransport(handler)

        assert await client.get_experiment_run_ref("proj_abc", "run-1") == _RUN_REF

        assert [(r.method, r.url.raw_path, r.content) for r in requests] == [
            (
                "GET",
                b"/api/v1/projects/proj_abc/experiment-runs/run-1/results?per_page=1",
                b"",
            )
        ]

    @pytest.mark.asyncio
    async def test_unknown_run_is_a_404_after_one_request(self) -> None:
        import httpx

        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(404, json={"error": "not found"})

        client = _make_client()
        client._get_client()._transport = httpx.MockTransport(handler)

        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await client.get_experiment_run_ref("proj_abc", "run-1")

        assert excinfo.value.response.status_code == 404
        assert [r.url.raw_path for r in requests] == [
            b"/api/v1/projects/proj_abc/experiment-runs/run-1/results?per_page=1"
        ]

    @pytest.mark.asyncio
    async def test_backend_client_namespace_passes_through(self) -> None:
        from traigent.cloud.backend_client import AnalyticsNamespace

        reader = AsyncMock()
        reader.__aenter__.return_value = reader
        reader.get_experiment_run_ref.return_value = _RUN_REF
        namespace = AnalyticsNamespace(MagicMock())
        namespace._new_read_client = AsyncMock(return_value=reader)

        assert await namespace.get_experiment_run_ref("proj_abc", "run-1") == _RUN_REF
        reader.get_experiment_run_ref.assert_awaited_once_with("proj_abc", "run-1")
