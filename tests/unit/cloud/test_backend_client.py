"""Tests for Traigent Cloud Backend Client."""

import time
from datetime import UTC
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import traigent.cloud.backend_client
from traigent.cloud.api_operations import TraigentSessionApiResult
from traigent.cloud.backend_client import (
    BackendClientConfig,
    BackendIntegratedClient,
    CloudServiceError,
    get_backend_client,
)
from traigent.cloud.models import (
    AgentSpecification,
    OptimizationSessionStatus,
    SessionCreationRequest,
    TrialResultSubmission,
    TrialStatus,
)
from traigent.config.backend_config import BackendConfig
from traigent.evaluators.base import Dataset, EvaluationExample


def _track_run(client, run_id, project_id):
    """A tracked session for which the backend reported ``project_id``."""
    metadata = {"experiment_run_id": run_id}
    if project_id is not None:
        metadata["project_id"] = project_id
    client._active_sessions[f"sess_{run_id}"] = MagicMock(metadata=metadata)


# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = pytest.mark.backend_online


@pytest.fixture
def sample_dataset():
    """Create sample dataset for testing."""
    examples = [
        EvaluationExample(
            input_data={"query": "What is AI?"},
            expected_output="AI is artificial intelligence.",
        ),
        EvaluationExample(
            input_data={"query": "What is ML?"},
            expected_output="ML is machine learning.",
        ),
        EvaluationExample(
            input_data={"query": "What is DL?"}, expected_output="DL is deep learning."
        ),
    ]
    return Dataset(examples=examples, name="test_dataset")


@pytest.fixture
def agent_specification():
    """Create agent specification for testing."""
    return AgentSpecification(
        id="agent_123",
        name="Test Agent",
        agent_type="conversational",
        agent_platform="openai",
        prompt_template="Test prompt: {input}",
        model_parameters={"temperature": 0.7, "max_tokens": 150},
    )


@pytest.fixture
def backend_config():
    """Create backend configuration for testing."""
    return BackendClientConfig(
        backend_base_url="http://localhost:5000",
        use_mcp=True,
        mcp_server_path="/tmp/test_server",
        enable_session_sync=True,
        session_sync_interval=5.0,
    )


@pytest.fixture
def backend_client(backend_config):
    """Create backend integrated client for testing."""
    return BackendIntegratedClient(
        api_key="tg_test_" + "x" * 56,  # pragma: allowlist secret
        base_url="http://localhost:8000",
        backend_config=backend_config,
        enable_fallback=True,
        max_retries=3,
        timeout=30.0,
    )


class TestBackendClientConfig:
    """Test backend client configuration."""

    def test_default_config(self):
        """Test default configuration creation."""
        config = BackendClientConfig()

        from traigent.config.backend_config import BackendConfig

        assert config.backend_base_url == BackendConfig.get_backend_url().rstrip("/")
        assert config.use_mcp is False
        assert config.mcp_server_path is None
        assert config.enable_session_sync is True
        assert config.session_sync_interval == 5.0

    def test_custom_config(self):
        """Test custom configuration creation."""
        config = BackendClientConfig(
            backend_base_url="https://backend.example.com",
            use_mcp=True,
            mcp_server_path="/custom/path",
            enable_session_sync=False,
            session_sync_interval=10.0,
        )

        assert config.backend_base_url == "https://backend.example.com"
        assert config.use_mcp is True
        assert config.mcp_server_path == "/custom/path"
        assert config.enable_session_sync is False
        assert config.session_sync_interval == 10.0


class TestNormalizeExecutionModeDelegation:
    """_normalize_execution_mode delegates to canonical resolution (#1393).

    The former hand-rolled mapping silently remapped edge_analytics and passed
    the fail-closed privacy/cloud selectors through to the wire. The deduped
    path must produce only canonical wire values and raise on removed or
    fail-closed legacy selectors.
    """

    @pytest.mark.parametrize(
        ("execution_mode", "expected"),
        [
            ("local", "local"),
            ("hybrid", "hybrid"),
            ("hybrid_api", "hybrid_api"),
            (None, "local"),
            ("", "local"),
        ],
    )
    def test_canonical_modes_pass_through(
        self, backend_client, execution_mode, expected
    ):
        assert backend_client._normalize_execution_mode(execution_mode) == expected

    @pytest.mark.parametrize("execution_mode", ["privacy", "cloud"])
    def test_fail_closed_legacy_selectors_raise(self, backend_client, execution_mode):
        from traigent.utils.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="fails closed"):
            backend_client._normalize_execution_mode(execution_mode)

    def test_removed_edge_analytics_raises_migration_error(self, backend_client):
        from traigent.utils.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="has been removed"):
            backend_client._normalize_execution_mode("edge_analytics")

    @pytest.mark.parametrize("execution_mode", ["edge", "saas", "private", "bogus"])
    def test_unknown_selectors_raise_instead_of_defaulting(
        self, backend_client, execution_mode
    ):
        from traigent.utils.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="Unsupported execution selector"):
            backend_client._normalize_execution_mode(execution_mode)


class TestBackendIntegratedClient:
    """Test backend integrated client functionality."""

    def test_client_initialization(self, backend_config):
        """Test client initialization."""
        client = BackendIntegratedClient(
            api_key="test_key",  # pragma: allowlist secret
            base_url="https://api.test.com",
            backend_config=backend_config,
            enable_fallback=False,
            max_retries=5,
            timeout=60.0,
        )

        assert client.base_url == "https://api.test.com"
        assert client.backend_config == backend_config
        assert client.enable_fallback is False
        assert client.max_retries == 5
        assert client.timeout == 60.0
        assert client._session is None
        assert len(client._active_sessions) == 0

    @pytest.mark.asyncio
    async def test_analytics_facade_passes_jwt_token_from_auth_manager(
        self, backend_client, monkeypatch
    ):
        """JWT-configured clients must send analytics Authorization: Bearer."""
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        backend_client.auth_manager.auth.get_headers = AsyncMock(
            return_value={"Authorization": "Bearer aaa.bbb.ccc"}
        )

        with patch(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            return_value={},
        ):
            reader = await backend_client.analytics._new_read_client()

        assert reader._auth_headers() == {"Authorization": "Bearer aaa.bbb.ccc"}
        backend_client.auth_manager.auth.get_headers.assert_awaited_once_with(
            target="backend"
        )

    @pytest.mark.asyncio
    async def test_analytics_facade_passes_api_key_from_auth_manager(
        self, backend_client, monkeypatch
    ):
        """API-key-configured clients must send analytics X-API-Key."""
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        backend_client.auth_manager.auth.get_headers = AsyncMock(
            return_value={"X-API-Key": "uk_facade_key"}
        )

        with patch(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            return_value={},
        ):
            reader = await backend_client.analytics._new_read_client()

        assert reader._auth_headers() == {"X-API-Key": "uk_facade_key"}
        backend_client.auth_manager.auth.get_headers.assert_awaited_once_with(
            target="backend"
        )

    @pytest.mark.asyncio
    async def test_analytics_facade_uses_jwt_mode_for_stored_jwt_only(
        self, backend_client, monkeypatch
    ):
        """Stored JWT-only credentials must not be resolved as API keys."""
        from traigent.cloud.auth import AuthMode

        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
        backend_client._api_key_fallback = None
        backend_client.auth_manager.auth.authenticate = AsyncMock(
            return_value=MagicMock(success=True)
        )
        backend_client.auth_manager.auth.get_headers = AsyncMock(
            return_value={"Authorization": "Bearer stored.header.sig"}
        )

        with patch(
            "traigent.cloud.credential_manager.CredentialManager.get_credentials",
            return_value={"jwt_token": "stored.header.sig", "source": "cli"},
        ):
            reader = await backend_client.analytics._new_read_client()

        backend_client.auth_manager.auth.authenticate.assert_awaited_once_with(
            mode=AuthMode.JWT_TOKEN
        )
        assert reader._auth_headers() == {"Authorization": "Bearer stored.header.sig"}

    @pytest.mark.asyncio
    async def test_experiment_groups_facade_uses_read_client(self, backend_client):
        """Experiment-group namespace is read-only and delegates to the read client."""
        sentinel = object()

        class FakeReadClient:
            def __init__(self):
                self.calls = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return None

            async def list_experiment_groups(self, *args, **kwargs):
                self.calls.append(("list", args, kwargs))
                return sentinel

            async def get_experiment_group(self, *args, **kwargs):
                self.calls.append(("get", args, kwargs))
                return sentinel

            async def list_experiment_group_configuration_runs(self, *args, **kwargs):
                self.calls.append(("configuration_runs", args, kwargs))
                return sentinel

            async def list_experiment_group_experiments(self, *args, **kwargs):
                self.calls.append(("experiments", args, kwargs))
                return sentinel

        fake_reader = FakeReadClient()

        with (
            patch(
                "traigent.cloud.analytics_auth.resolve_analytics_read_client_credentials",
                new=AsyncMock(return_value={"api_key": "uk_read"}),
            ),
            patch(
                "traigent.cloud.analytics_client.BackendAnalyticsClient",
                return_value=fake_reader,
            ),
        ):
            list_result = await backend_client.experiment_groups.list(
                "proj_abc",
                agent_id="agent_1",
                dataset_id="dataset_1",
                page=2,
                page_size=25,
            )
            get_result = await backend_client.experiment_groups.get("grp_1", "proj_abc")
            configuration_runs_result = (
                await backend_client.experiment_groups.configuration_runs(
                    "grp_1", "proj_abc", cursor="cur_1", limit=10
                )
            )
            experiments_result = await backend_client.experiment_groups.experiments(
                "grp_1", "proj_abc", cursor="cur_2", limit=5
            )
            with pytest.raises(ValueError, match="project_id"):
                await backend_client.experiment_groups.list("  ")
            with pytest.raises(TypeError):
                await backend_client.experiment_groups.list()
            with pytest.raises(TypeError):
                await backend_client.experiment_groups.get("grp_1")
            with pytest.raises(TypeError):
                await backend_client.experiment_groups.configuration_runs("grp_1")

        assert list_result is sentinel
        assert get_result is sentinel
        assert configuration_runs_result is sentinel
        assert experiments_result is sentinel
        assert fake_reader.calls == [
            (
                "list",
                ("proj_abc",),
                {
                    "agent_id": "agent_1",
                    "dataset_id": "dataset_1",
                    "page": 2,
                    "page_size": 25,
                },
            ),
            ("get", ("grp_1", "proj_abc"), {}),
            (
                "configuration_runs",
                ("grp_1", "proj_abc"),
                {"cursor": "cur_1", "limit": 10},
            ),
            (
                "experiments",
                ("grp_1", "proj_abc"),
                {"cursor": "cur_2", "limit": 5},
            ),
        ]

    @pytest.mark.asyncio
    async def test_analytics_experiment_groups_alias_forwards_filters(
        self, backend_client
    ):
        """Analytics compatibility alias forwards documented group filters."""
        sentinel = object()

        class FakeReadClient:
            def __init__(self):
                self.calls = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return None

            async def list_experiment_groups(self, *args, **kwargs):
                self.calls.append(("list", args, kwargs))
                return sentinel

            async def get_experiment_group(self, *args, **kwargs):
                self.calls.append(("get", args, kwargs))
                return sentinel

            async def list_experiment_group_configuration_runs(self, *args, **kwargs):
                self.calls.append(("configuration_runs", args, kwargs))
                return sentinel

            async def list_experiment_group_experiments(self, *args, **kwargs):
                self.calls.append(("experiments", args, kwargs))
                return sentinel

        fake_reader = FakeReadClient()

        with (
            patch(
                "traigent.cloud.analytics_auth.resolve_analytics_read_client_credentials",
                new=AsyncMock(return_value={"api_key": "uk_read"}),
            ),
            patch(
                "traigent.cloud.analytics_client.BackendAnalyticsClient",
                return_value=fake_reader,
            ),
        ):
            list_result = await backend_client.analytics.list_experiment_groups(
                "proj_abc",
                agent_id="agent_1",
                dataset_id="dataset_1",
                page=2,
                page_size=25,
            )
            get_result = await backend_client.analytics.get_experiment_group(
                "grp_1", "proj_abc"
            )
            configuration_runs_result = (
                await backend_client.analytics.list_experiment_group_configuration_runs(
                    "grp_1", "proj_abc", cursor="cur_1", limit=10
                )
            )
            experiments_result = await backend_client.experiment_groups.experiments(
                "grp_1", "proj_abc", cursor="cur_2", limit=5
            )
            with pytest.raises(ValueError, match="project_id"):
                await backend_client.analytics.list_experiment_groups("  ")
            with pytest.raises(TypeError):
                await backend_client.analytics.list_experiment_groups()
            with pytest.raises(TypeError):
                await backend_client.analytics.get_experiment_group("grp_1")
            with pytest.raises(TypeError):
                await backend_client.analytics.list_experiment_group_configuration_runs(
                    "grp_1"
                )

        assert list_result is sentinel
        assert get_result is sentinel
        assert configuration_runs_result is sentinel
        assert experiments_result is sentinel
        assert fake_reader.calls == [
            (
                "list",
                ("proj_abc",),
                {
                    "agent_id": "agent_1",
                    "dataset_id": "dataset_1",
                    "page": 2,
                    "page_size": 25,
                },
            ),
            ("get", ("grp_1", "proj_abc"), {}),
            (
                "configuration_runs",
                ("grp_1", "proj_abc"),
                {"cursor": "cur_1", "limit": 10},
            ),
            (
                "experiments",
                ("grp_1", "proj_abc"),
                {"cursor": "cur_2", "limit": 5},
            ),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("facade_method", "reader_method", "kwargs"),
        [
            (
                "get_single_run_pareto",
                "get_single_run_pareto",
                {
                    "x_measure": "latency",
                    "y_measure": "quality",
                    "request_count": 2,
                },
            ),
            (
                "get_correlation_matrix",
                "get_correlation_matrix",
                {"method": "spearman", "min_sample": 4},
            ),
            (
                "get_run_leaderboard",
                "get_run_leaderboard",
                {
                    "objective": "weighted",
                    "weights": {"quality": 0.8},
                    "constraints": {"cost": 1.0},
                    "request_count": 3,
                    "limit": 7,
                },
            ),
            (
                "get_parameter_insights",
                "get_parameter_insights",
                {"target_measure": "accuracy", "min_trials": 12, "top_k": 5},
            ),
        ],
    )
    async def test_wave2_analytics_facade_methods_enter_async_context(
        self,
        backend_client,
        monkeypatch,
        facade_method,
        reader_method,
        kwargs,
    ):
        """Regression: async _new_read_client() must be awaited before async with."""
        reader = MagicMock()
        setattr(reader, reader_method, AsyncMock(return_value={"ok": True}))

        class _FakeReadClient:
            async def __aenter__(self):
                return reader

            async def __aexit__(self, *exc):
                return False

        async def _new_read_client():
            return _FakeReadClient()

        monkeypatch.setattr(
            backend_client.analytics,
            "_new_read_client",
            _new_read_client,
        )

        result = await getattr(backend_client.analytics, facade_method)(
            "proj_abc",
            "run_123",
            **kwargs,
        )

        assert result == {"ok": True}
        getattr(reader, reader_method).assert_awaited_once_with(
            "proj_abc",
            "run_123",
            **kwargs,
        )

    def test_client_default_initialization(self, monkeypatch):
        """Test client with default configuration."""
        # Ensure consistent environment for test
        monkeypatch.delenv("TRAIGENT_BACKEND_URL", raising=False)
        monkeypatch.delenv("TRAIGENT_API_URL", raising=False)
        monkeypatch.setenv("TRAIGENT_ENV", "production")

        with patch(
            "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
            return_value=None,
        ):
            client = BackendIntegratedClient()

        assert client.base_url == BackendConfig.get_backend_url()
        assert isinstance(client.backend_config, BackendClientConfig)
        assert client.backend_config.api_base_url == BackendConfig.get_backend_api_url()
        assert client.enable_fallback is True
        assert client.max_retries == 3
        assert client.timeout == 30.0

    def test_client_url_normalization(self):
        """Test URL normalization on initialization."""
        client = BackendIntegratedClient(base_url="https://api.test.com/")
        assert client.base_url == "https://api.test.com"

    def test_explicit_base_url_overrides_default_backend_config(self, monkeypatch):
        """Explicit base_url should propagate through backend and API URLs."""
        monkeypatch.delenv("TRAIGENT_BACKEND_URL", raising=False)
        monkeypatch.delenv("TRAIGENT_API_URL", raising=False)

        with patch(
            "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
            return_value=None,
        ):
            client = BackendIntegratedClient(base_url="https://api.test.com")

        assert client.base_url == "https://api.test.com"
        assert client.backend_config.backend_base_url == "https://api.test.com"
        assert client.backend_config.api_base_url == "https://api.test.com/api/v1"

    @pytest.mark.asyncio
    async def test_register_trial_start_preserves_offline_none(self, backend_client):
        """register_trial_start propagates None for offline skips."""
        backend_client._trial_ops.register_trial_start = AsyncMock(return_value=None)

        result = await backend_client.register_trial_start(
            "session-1", "trial-1", {"model": "gpt-4o-mini"}
        )

        assert result is None
        backend_client._trial_ops.register_trial_start.assert_awaited_once_with(
            "session-1", "trial-1", {"model": "gpt-4o-mini"}
        )

    def test_register_trial_start_sync_preserves_offline_none(self, backend_client):
        """Sync trial-start wrapper propagates None for offline skips."""
        backend_client._trial_ops.register_trial_start_sync = MagicMock(
            return_value=None
        )

        result = backend_client.register_trial_start_sync(
            "session-1", "trial-1", {"model": "gpt-4o-mini"}
        )

        assert result is None
        backend_client._trial_ops.register_trial_start_sync.assert_called_once_with(
            "session-1", "trial-1", {"model": "gpt-4o-mini"}
        )

    @pytest.mark.asyncio
    async def test_submit_trial_result_preserves_offline_none(self, backend_client):
        """Trial-result wrapper propagates None for offline skips."""
        backend_client._trial_ops.submit_trial_result_via_session = AsyncMock(
            return_value=None
        )

        result = await backend_client._submit_trial_result_via_session(
            "session-1",
            "trial-1",
            {"model": "gpt-4o-mini"},
            {"accuracy": 0.9},
            "completed",
            None,
        )

        assert result is None
        backend_client._trial_ops.submit_trial_result_via_session.assert_awaited_once_with(
            "session-1",
            "trial-1",
            {"model": "gpt-4o-mini"},
            {"accuracy": 0.9},
            "completed",
            None,
        )

    @pytest.mark.asyncio
    async def test_submit_summary_stats_preserves_offline_none(self, backend_client):
        """Summary-stats wrapper propagates None for offline skips."""
        backend_client._trial_ops.submit_summary_stats = AsyncMock(return_value=None)

        result = await backend_client._submit_summary_stats(
            "session-1",
            "trial-1",
            {"model": "gpt-4o-mini"},
            {"metrics": {"accuracy": 0.9}},
            "completed",
        )

        assert result is None
        backend_client._trial_ops.submit_summary_stats.assert_awaited_once_with(
            "session-1",
            "trial-1",
            {"model": "gpt-4o-mini"},
            {"metrics": {"accuracy": 0.9}},
            "completed",
        )

    @pytest.mark.asyncio
    async def test_update_trial_weighted_scores_preserves_offline_none(
        self, backend_client
    ):
        """Weighted-score wrapper propagates None for offline skips."""
        backend_client._trial_ops.update_trial_weighted_scores = AsyncMock(
            return_value=None
        )

        result = await backend_client.update_trial_weighted_scores(
            "trial-1",
            0.87,
            {"accuracy": [0.0, 1.0]},
            {"accuracy": 1.0},
        )

        assert result is None
        backend_client._trial_ops.update_trial_weighted_scores.assert_awaited_once_with(
            "trial-1",
            0.87,
            {"accuracy": [0.0, 1.0]},
            {"accuracy": 1.0},
        )

    @patch("traigent.cloud.backend_client.AIOHTTP_AVAILABLE", False)
    def test_client_without_aiohttp(self, backend_config):
        """Test client initialization without aiohttp."""
        with patch("traigent.cloud.backend_client.logger") as mock_logger:
            client = BackendIntegratedClient(backend_config=backend_config)
            # Check that the aiohttp warning was logged (among possibly other warnings)
            warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
            assert any("aiohttp not available" in msg for msg in warning_calls), (
                f"Expected 'aiohttp not available' warning, but got: {warning_calls}"
            )
            assert client is not None

    def test_async_context_manager(self, backend_client):
        """Test async context manager functionality.

        B4 ROUND 4: ``__aenter__`` now propagates ``AuthenticationError``
        instead of silently swallowing it. Mock the backend-side API-key
        validation so the auth path completes successfully and the
        context manager mechanics can be exercised.
        """
        from traigent.cloud.auth import AuthManager

        async def _ok(self, api_key):  # noqa: ARG001
            return None

        async def run_test():
            with patch.object(AuthManager, "_validate_api_key_with_backend", new=_ok):
                async with backend_client as client:
                    assert client is backend_client
                    # Session initialization is mocked, so we can't test actual session

                # Session should be None after exit (if it was created)
                assert backend_client._session is None

        import asyncio

        asyncio.run(run_test())

    @patch("traigent.cloud.backend_client.AIOHTTP_AVAILABLE", False)
    def test_async_context_manager_no_aiohttp(self, backend_client):
        """Test async context manager without aiohttp."""

        async def run_test():
            async with backend_client as client:
                assert client is backend_client
                assert client._session is None

        import asyncio

        asyncio.run(run_test())

    @patch("requests.post")
    def test_upload_example_features_posts_to_project_endpoint(
        self, mock_post, backend_client
    ):
        """Example features upload uses the project's feature endpoint."""
        _track_run(backend_client, "run_123", "proj_1")
        mock_response = MagicMock(status_code=200, text="ok")
        mock_post.return_value = mock_response
        with patch.object(
            backend_client.auth_manager.auth,
            "get_headers",
            AsyncMock(return_value={"Authorization": "Bearer test-token"}),
        ) as mock_get_headers:
            result = backend_client.upload_example_features(
                "run_123",
                "simhash_v1",
                [{"example_id": "ex_1", "feature": "0f0f"}],
            )

        assert result is True
        mock_get_headers.assert_awaited_once_with(target="backend")
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.args[0] == (
            f"{backend_client.api_base_url}/projects/proj_1/example-scoring/"
            "run_123/features"
        )
        assert call_args.kwargs["json"] == {
            "feature_kind": "simhash_v1",
            "features": [{"example_id": "ex_1", "feature": "0f0f"}],
        }
        assert call_args.kwargs["headers"]["Authorization"] == "Bearer test-token"

    @patch("requests.post")
    def test_upload_example_features_chunks_to_the_service_cap(
        self, mock_post, backend_client
    ):
        """#2992: more than 1000 features are sent in <=1000-row requests."""
        _track_run(backend_client, "run_123", "proj_1")
        mock_post.return_value = MagicMock(status_code=200, text="ok")
        rows = [{"example_id": f"ex_{i}", "feature": "0f0f"} for i in range(2500)]
        with patch.object(
            backend_client.auth_manager.auth,
            "get_headers",
            AsyncMock(return_value={"Authorization": "Bearer test-token"}),
        ):
            result = backend_client.upload_example_features(
                "run_123", "simhash_v1", rows
            )

        assert result is True
        sent = [c.kwargs["json"]["features"] for c in mock_post.call_args_list]
        assert [len(chunk) for chunk in sent] == [1000, 1000, 500]
        assert [row for chunk in sent for row in chunk] == rows

    @patch("requests.post")
    def test_upload_example_features_warns_when_a_chunk_is_rejected(
        self, mock_post, backend_client, caplog
    ):
        """#2992: a rejected chunk is a warning, not a silent debug line."""
        _track_run(backend_client, "run_123", "proj_1")
        mock_post.side_effect = [
            MagicMock(status_code=200, text="ok"),
            MagicMock(status_code=400, text="bad"),
        ]
        rows = [{"example_id": f"ex_{i}", "feature": "0f0f"} for i in range(1500)]
        with (
            caplog.at_level("WARNING"),
            patch.object(
                backend_client.auth_manager.auth,
                "get_headers",
                AsyncMock(return_value={"Authorization": "Bearer test-token"}),
            ),
        ):
            result = backend_client.upload_example_features(
                "run_123", "simhash_v1", rows
            )

        assert result is False
        assert mock_post.call_count == 2
        assert "1000 of 1500" in caplog.text

    @patch("requests.post")
    def test_upload_example_features_rejects_unsupported_feature_kind(
        self, mock_post, backend_client
    ):
        """Example feature upload only accepts supported feature kinds."""
        result = backend_client.upload_example_features(
            "run_123",
            "unknown_v1",
            [{"example_id": "ex_1", "feature": "0f0f"}],
        )

        assert result is False
        mock_post.assert_not_called()

    @patch("requests.post")
    def test_upload_example_features_url_encodes_run_id(
        self, mock_post, backend_client
    ):
        """Run IDs are path-encoded before constructing the upload URL."""
        _track_run(backend_client, "run_123", "proj_1")
        _track_run(backend_client, "run/../unsafe", "proj_1")
        mock_response = MagicMock(status_code=200, text="ok")
        mock_post.return_value = mock_response
        with patch.object(
            backend_client.auth_manager.auth,
            "get_headers",
            AsyncMock(return_value={"Authorization": "Bearer test-token"}),
        ):
            result = backend_client.upload_example_features(
                "run/../unsafe",
                "simhash_v1",
                [{"example_id": "ex_1", "feature": "0f0f"}],
            )

        assert result is True
        assert mock_post.call_args.args[0] == (
            f"{backend_client.api_base_url}/projects/proj_1/example-scoring/"
            "run%2F..%2Funsafe/features"
        )

    @staticmethod
    def _upload(backend_client, run_id="run_123"):
        with patch.object(
            backend_client.auth_manager.auth,
            "get_headers",
            AsyncMock(return_value={"Authorization": "Bearer test-token"}),
        ):
            return backend_client.upload_example_features(
                run_id, "simhash_v1", [{"example_id": "ex_1", "feature": "0f0f"}]
            )

    @patch("requests.post")
    def test_upload_example_features_uses_the_session_project(
        self, mock_post, backend_client, monkeypatch
    ):
        """Uploads go to the project the backend reports for the session."""
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from_env")
        backend_client.project_id = "from_client"
        backend_client._active_sessions["sess_1"] = MagicMock(
            metadata={"experiment_run_id": "run_123", "project_id": "p s"}
        )
        mock_post.return_value = MagicMock(status_code=200, text="ok")

        assert self._upload(backend_client) is True
        assert mock_post.call_args.args[0] == (
            f"{backend_client.api_base_url}/projects/p%20s/example-scoring/"
            "run_123/features"
        )

    @patch("requests.post")
    def test_upload_example_features_uses_backend_ids_for_each_run(
        self, mock_post, backend_client, monkeypatch
    ):
        """Each run's upload goes to the project the backend reports for it."""
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        backend_client.project_id = None
        responses = iter(
            [
                TraigentSessionApiResult(
                    "sess_b", "exp_b", "run_b", project_id="other"
                ),
                TraigentSessionApiResult(
                    "sess_a", "exp_a", "run_123", project_id="mine"
                ),
            ]
        )

        async def create_via_api(_request):
            return next(responses)

        monkeypatch.setattr(
            backend_client, "_create_traigent_session_via_api", create_via_api
        )
        backend_client.create_session(
            "other_function",
            {"model": ["a"]},
            metadata={
                "experiment_id": "exp_a",
                "experiment_run_id": "run_123",
                "project_id": "from_metadata",
            },
        )
        backend_client.create_session("my_function", {"model": ["a"]})
        mock_post.return_value = MagicMock(status_code=200, text="ok")

        other = backend_client._active_sessions["sess_b"].metadata
        assert (other["experiment_id"], other["experiment_run_id"]) == (
            "exp_b",
            "run_b",
        )
        assert self._upload(backend_client) is True
        assert self._upload(backend_client, "run_b") is True
        assert [c.args[0] for c in mock_post.call_args_list] == [
            f"{backend_client.api_base_url}/projects/mine/example-scoring/"
            "run_123/features",
            f"{backend_client.api_base_url}/projects/other/example-scoring/"
            "run_b/features",
        ]

    @patch("requests.post")
    def test_upload_example_features_skips_when_sessions_disagree(
        self, mock_post, backend_client, caplog
    ):
        backend_client.project_id = "from_client"
        for name, project in (("sess_1", "p1"), ("sess_2", "p2")):
            backend_client._active_sessions[name] = MagicMock(
                metadata={"experiment_run_id": "run_123", "project_id": project}
            )

        with caplog.at_level("WARNING"):
            assert self._upload(backend_client) is False

        mock_post.assert_not_called()
        assert "sessions report different projects" in caplog.text

    @pytest.mark.parametrize("tracked", [True, False])
    @patch("requests.post")
    def test_upload_example_features_without_backend_project_sends_nothing(
        self, mock_post, backend_client, monkeypatch, caplog, tracked
    ):
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from_env")
        backend_client.project_id = "from_client"
        if tracked:
            _track_run(backend_client, "run_123", None)

        with caplog.at_level("WARNING"):
            assert self._upload(backend_client) is False

        mock_post.assert_not_called()
        assert "the backend reported no project" in caplog.text

    @patch("requests.post")
    def test_upload_example_features_when_create_reports_no_project(
        self, mock_post, backend_client, monkeypatch
    ):
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from_env")
        backend_client.project_id = "from_client"

        async def create_via_api(_request):
            return TraigentSessionApiResult("sess_a", "exp_a", "run_123")

        monkeypatch.setattr(
            backend_client, "_create_traigent_session_via_api", create_via_api
        )
        backend_client.create_session(
            "my_function",
            {"model": ["a"]},
            metadata={"project_id": "from_metadata", "tenant_id": "from_metadata"},
        )

        tracked = backend_client._active_sessions["sess_a"].metadata
        assert "project_id" not in tracked and "tenant_id" not in tracked
        assert self._upload(backend_client) is False
        mock_post.assert_not_called()

    @pytest.mark.parametrize("project_id", [".", "..", "a/b"])
    @patch("requests.post")
    def test_upload_example_features_bad_project_id_sends_nothing(
        self, mock_post, backend_client, caplog, project_id
    ):
        _track_run(backend_client, "run_123", project_id)

        with caplog.at_level("WARNING"):
            assert self._upload(backend_client) is False

        mock_post.assert_not_called()
        assert "the backend reported no project" in caplog.text

    @pytest.mark.parametrize("run_id", [".", ".."])
    @patch("requests.post")
    def test_upload_example_features_dot_run_id_sends_nothing(
        self, mock_post, backend_client, caplog, run_id
    ):
        _track_run(backend_client, run_id, "proj_1")

        with caplog.at_level("WARNING"):
            assert self._upload(backend_client, run_id) is False

        mock_post.assert_not_called()
        assert "not a valid identifier" in caplog.text

    @patch("requests.post")
    def test_upload_example_features_without_project_skips_and_warns_once(
        self, mock_post, backend_client, caplog
    ):
        _track_run(backend_client, "run_123", None)

        with caplog.at_level("WARNING"):
            assert self._upload(backend_client) is False
            assert self._upload(backend_client, "run_456") is False

        mock_post.assert_not_called()
        assert caplog.text.count("the backend reported no project") == 1


class TestPrivacyFirstOptimization:
    """Test privacy-first optimization functionality."""

    def test_create_privacy_optimization_session(self, backend_client):
        """Test creating privacy-first optimization session."""

        async def run_test():
            with (
                patch.object(backend_client, "_create_cloud_session") as mock_cloud,
                patch.object(
                    backend_client, "_create_traigent_session_via_api"
                ) as mock_session_api,
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
            ):
                # Mock responses
                mock_cloud.return_value = MagicMock(
                    session_id="session_123",
                    optimization_strategy={"algorithm": "bayesian"},
                    metadata={"created_at": time.time()},
                )
                # Mock the session API to return the expected session_id
                mock_session_api.return_value = ("session_123", "exp_456", "run_789")
                mock_bridge.create_session_mapping.return_value = MagicMock()

                (
                    session_id,
                    exp_id,
                    run_id,
                ) = await backend_client._deprecated_create_privacy_optimization_session(
                    function_name="test_function",
                    configuration_space={"param": [1, 2, 3]},
                    objectives=["accuracy"],
                    dataset_metadata={"size": 1000, "type": "qa"},
                    max_trials=25,
                    user_id="test_user",
                )

                assert session_id == "session_123"
                assert exp_id == "exp_456"
                assert run_id == "run_789"

                # Cloud remote execution is not used for hybrid/backend tracking.
                mock_cloud.assert_not_called()

                # Verify session API call
                mock_session_api.assert_called_once()
                session_request = mock_session_api.call_args[0][0]
                assert session_request.function_name == "test_function"
                assert session_request.billing_tier == "privacy"

                # Verify session mapping creation
                mock_bridge.create_session_mapping.assert_called_once()

                # Verify active session storage
                assert session_id in backend_client._active_sessions
                session = backend_client._active_sessions[session_id]
                assert session.function_name == "test_function"
                assert session.status == OptimizationSessionStatus.ACTIVE

        import asyncio

        asyncio.run(run_test())

    def test_create_privacy_session_error_handling(self, backend_client):
        """Test error handling in privacy session creation."""

        async def run_test():
            with patch.object(
                backend_client,
                "_create_traigent_session_via_api",
                side_effect=Exception("Network error"),
            ):
                with pytest.raises(CloudServiceError, match="Failed to create session"):
                    await (
                        backend_client._deprecated_create_privacy_optimization_session(
                            function_name="test_function",
                            configuration_space={"param": [1, 2, 3]},
                            objectives=["accuracy"],
                            dataset_metadata={"size": 1000},
                        )
                    )

        import asyncio

        asyncio.run(run_test())

    def test_get_next_privacy_trial(self, backend_client):
        """Test getting next trial for privacy optimization."""

        async def run_test():
            session_id = "session_123"

            with (
                patch.object(
                    backend_client, "_get_cloud_trial_suggestion"
                ) as mock_cloud,
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
            ):
                # Setup mock response
                from traigent.cloud.models import (
                    DatasetSubsetIndices,
                    NextTrialResponse,
                    TrialSuggestion,
                )

                mock_suggestion = TrialSuggestion(
                    trial_id="trial_123",
                    session_id=session_id,
                    trial_number=1,
                    config={"param": 2},
                    dataset_subset=DatasetSubsetIndices(
                        indices=[0, 1, 2],
                        selection_strategy="random",
                        confidence_level=0.8,
                        estimated_representativeness=0.9,
                    ),
                    exploration_type="exploration",
                )

                mock_cloud.return_value = NextTrialResponse(
                    suggestion=mock_suggestion, should_continue=True
                )

                mock_bridge.get_session_mapping.return_value = MagicMock(
                    experiment_run_id="run_789"
                )
                mock_bridge.trial_suggestion_to_config_run.return_value = MagicMock(
                    config_run_id="config_123"
                )

                # Add active session
                backend_client._active_sessions[session_id] = MagicMock(
                    completed_trials=0, updated_at=time.time()
                )

                suggestion = await backend_client.get_next_privacy_trial(session_id)

                assert suggestion is not None
                assert suggestion.trial_id == "trial_123"
                assert suggestion.config == {"param": 2}

                # Verify cloud call
                mock_cloud.assert_called_once()

                # Verify trial mapping (no backend config run creation anymore)
                mock_bridge.add_trial_mapping.assert_called_once()

                # Verify the suggestion touches the session without counting as a completion.
                assert backend_client._active_sessions[session_id].completed_trials == 0
                assert (
                    backend_client._active_sessions[session_id].updated_at is not None
                )

        import asyncio

        asyncio.run(run_test())

    def test_get_next_privacy_trial_no_session_mapping(self, backend_client):
        """Test getting next trial without session mapping."""

        async def run_test():
            session_id = "session_123"

            with (
                patch.object(
                    backend_client, "_get_cloud_trial_suggestion"
                ) as mock_cloud,
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
            ):
                from traigent.cloud.models import NextTrialResponse

                mock_cloud.return_value = NextTrialResponse(
                    suggestion=MagicMock(trial_id="trial_123"), should_continue=True
                )
                mock_bridge.get_session_mapping.return_value = None

                suggestion = await backend_client.get_next_privacy_trial(session_id)

                # get_next_privacy_trial returns the backend response's
                # suggestion object as-is.
                assert suggestion.trial_id == "trial_123"
                mock_bridge.get_session_mapping.assert_called_once_with(session_id)
                # Should not create backend config run without mapping
                mock_bridge.add_trial_mapping.assert_not_called()

        import asyncio

        asyncio.run(run_test())

    def test_get_next_privacy_trial_error_handling(self, backend_client):
        """Test error handling in getting next trial."""

        async def run_test():
            with patch.object(
                backend_client,
                "_get_cloud_trial_suggestion",
                side_effect=Exception("Network error"),
            ):
                suggestion = await backend_client.get_next_privacy_trial("session_123")
                assert suggestion is None

        import asyncio

        asyncio.run(run_test())

    def test_submit_privacy_trial_results(self, backend_client):
        """Test submitting privacy trial results."""

        async def run_test():
            session_id = "session_123"
            trial_id = "trial_456"

            with (
                patch.object(
                    backend_client,
                    "_submit_cloud_trial_results",
                    new_callable=AsyncMock,
                ) as mock_cloud,
                patch.object(
                    backend_client,
                    "_submit_trial_result_via_session",
                    new_callable=AsyncMock,
                ) as mock_session,
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
            ):
                mock_session.return_value = True  # Mock session submission success
                mock_bridge.get_trial_mapping.return_value = "config_789"

                success = await backend_client.submit_privacy_trial_results(
                    session_id=session_id,
                    trial_id=trial_id,
                    config={"param1": 0.5},  # Add required config parameter
                    metrics={"accuracy": 0.85, "latency": 1.2},
                    duration=30.5,
                )

                assert success is True

                # Cloud remote submission is not used for hybrid/backend tracking.
                mock_cloud.assert_not_called()

                # Verify session submission
                mock_session.assert_called_once()
                args = mock_session.call_args[0]
                assert args[0] == session_id
                assert args[1] == trial_id
                assert args[2] == {"param1": 0.5}  # config
                assert args[3] == {"accuracy": 0.85, "latency": 1.2}  # metrics
                assert args[4] == "COMPLETED"  # status
                assert args[5] is None  # error_message

        import asyncio

        asyncio.run(run_test())

    def test_submit_privacy_trial_results_with_error(self, backend_client):
        """Test submitting privacy trial results with error."""

        async def run_test():
            with (
                patch.object(
                    backend_client,
                    "_submit_cloud_trial_results",
                    new_callable=AsyncMock,
                ) as mock_cloud,
                patch.object(
                    backend_client,
                    "_submit_trial_result_via_session",
                    new_callable=AsyncMock,
                ) as mock_session,
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
            ):
                mock_session.return_value = True  # Mock session submission success
                mock_bridge.get_trial_mapping.return_value = "config_789"

                success = await backend_client.submit_privacy_trial_results(
                    session_id="session_123",
                    trial_id="trial_456",
                    config={"param1": 0.5},  # Add required config parameter
                    metrics={"accuracy": 0.0},
                    duration=5.0,
                    error_message="Execution failed",
                )

                assert success is True

                # Cloud remote submission is not used for hybrid/backend tracking.
                mock_cloud.assert_not_called()

                # Verify session submission with error
                session_args = mock_session.call_args[0]
                assert session_args[4] == "FAILED"  # status
                assert session_args[5] == "Execution failed"  # error_message

        import asyncio

        asyncio.run(run_test())

    def test_submit_privacy_trial_results_error_handling(self, backend_client):
        """Test error handling in submitting trial results."""

        async def run_test():
            with patch.object(
                backend_client,
                "_submit_trial_result_via_session",
                side_effect=Exception("Network error"),
            ):
                success = await backend_client.submit_privacy_trial_results(
                    session_id="session_123",
                    trial_id="trial_456",
                    config={"param1": 0.5},  # Add required config parameter
                    metrics={"accuracy": 0.85},
                    duration=30.0,
                )
                assert success is False

        import asyncio

        asyncio.run(run_test())


class TestCloudSaaSOptimization:
    """Test cloud SaaS optimization functionality."""

    def test_start_agent_optimization(
        self, backend_client, agent_specification, sample_dataset
    ):
        """Test cloud agent optimization fails closed."""

        async def run_test():
            with (
                patch.object(
                    backend_client, "_submit_agent_optimization"
                ) as mock_cloud,
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
            ):
                with pytest.raises(CloudServiceError, match="use hybrid"):
                    await backend_client.start_agent_optimization(
                        agent_spec=agent_specification,
                        dataset=sample_dataset,
                        configuration_space={"temperature": [0.3, 0.7, 1.0]},
                        objectives=["accuracy", "cost"],
                        max_trials=30,
                        user_id="test_user",
                    )

                mock_cloud.assert_not_called()
                mock_bridge.create_session_mapping.assert_not_called()

        import asyncio

        asyncio.run(run_test())

    def test_start_agent_optimization_error_handling(
        self, backend_client, agent_specification, sample_dataset
    ):
        """Test cloud not-implemented guidance in agent optimization."""

        async def run_test():
            with pytest.raises(CloudServiceError, match="use hybrid"):
                await backend_client.start_agent_optimization(
                    agent_spec=agent_specification,
                    dataset=sample_dataset,
                    configuration_space={"temperature": [0.7]},
                    objectives=["accuracy"],
                )

        import asyncio

        asyncio.run(run_test())

    def test_execute_agent(self, backend_client, agent_specification):
        """Test cloud agent execution fails closed."""

        async def run_test():
            with patch.object(backend_client, "_execute_cloud_agent") as mock_execute:
                with pytest.raises(CloudServiceError, match="use hybrid"):
                    await backend_client.execute_agent(
                        agent_spec=agent_specification,
                        input_data={"query": "What is AI?"},
                        config_overrides={"temperature": 0.8},
                    )

                mock_execute.assert_not_called()

        import asyncio

        asyncio.run(run_test())

    def test_execute_agent_error_handling(self, backend_client, agent_specification):
        """Test cloud agent execution does not reach legacy error path."""

        async def run_test():
            with patch.object(
                backend_client,
                "_execute_cloud_agent",
                side_effect=Exception("Execution error"),
            ) as mock_execute:
                with pytest.raises(CloudServiceError, match="use hybrid"):
                    await backend_client.execute_agent(
                        agent_spec=agent_specification, input_data={"query": "test"}
                    )
                mock_execute.assert_not_called()

        import asyncio

        asyncio.run(run_test())


class TestCloudServiceIntegration:
    """Test cloud service integration remote methods."""

    def test_cloud_service_methods_fail_closed(self, backend_client):
        """Test cloud remote methods do not return synthetic success."""

        async def run_test():
            # Test session creation
            session_request = SessionCreationRequest(
                function_name="test_func",
                configuration_space={},
                objectives=["accuracy"],
                dataset_metadata={},
            )
            with pytest.raises(CloudServiceError, match="use hybrid"):
                await backend_client._create_cloud_session(session_request)

            # Test trial suggestion
            from traigent.cloud.models import NextTrialRequest

            trial_request = NextTrialRequest(session_id="session_123")
            with pytest.raises(CloudServiceError, match="use hybrid"):
                await backend_client._get_cloud_trial_suggestion(trial_request)

            # Test trial results submission
            trial_submission = TrialResultSubmission(
                session_id="session_123",
                trial_id="trial_456",
                metrics={"accuracy": 0.8},
                duration=30.0,
                status=TrialStatus.COMPLETED,
            )
            with pytest.raises(CloudServiceError, match="use hybrid"):
                await backend_client._submit_cloud_trial_results(trial_submission)

            # Test agent optimization submission
            from traigent.cloud.models import AgentOptimizationRequest

            agent_request = AgentOptimizationRequest(
                agent_spec=MagicMock(),
                dataset=MagicMock(),
                configuration_space={},
                objectives=["accuracy"],
            )
            with pytest.raises(CloudServiceError, match="use hybrid"):
                await backend_client._submit_agent_optimization(agent_request)

            # Test agent execution
            from traigent.cloud.models import AgentExecutionRequest

            exec_request = AgentExecutionRequest(
                agent_spec=MagicMock(), input_data={"query": "test"}
            )
            with pytest.raises(CloudServiceError, match="use hybrid"):
                await backend_client._execute_cloud_agent(exec_request)

        import asyncio

        asyncio.run(run_test())


class TestUtilityMethods:
    """Test utility methods."""

    def test_get_active_sessions(self, backend_client):
        """Test getting active sessions."""
        # Add a test session
        from traigent.cloud.models import OptimizationSession

        test_session = OptimizationSession(
            session_id="session_123",
            function_name="test_func",
            configuration_space={},
            objectives=["accuracy"],
            max_trials=25,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=time.time(),
            updated_at=time.time(),
        )
        backend_client._active_sessions["session_123"] = test_session

        active_sessions = backend_client.get_active_sessions()
        assert "session_123" in active_sessions
        assert active_sessions["session_123"] == test_session

        # Ensure it's a copy
        assert active_sessions is not backend_client._active_sessions

    def test_get_session_mapping(self, backend_client):
        """Test getting session mapping."""
        with patch("traigent.cloud.backend_client.bridge") as mock_bridge:
            mock_mapping = MagicMock()
            mock_bridge.get_session_mapping.return_value = mock_mapping

            mapping = backend_client.get_session_mapping("session_123")
            assert mapping == mock_mapping
            mock_bridge.get_session_mapping.assert_called_once_with("session_123")

    def test_finalize_session(self, backend_client):
        """Test session finalization."""

        async def run_test():
            # Add active session
            backend_client._active_sessions["session_123"] = MagicMock()

            response = await backend_client.finalize_session(
                "session_123", include_full_history=True
            )

            assert response.session_id == "session_123"
            assert "session_123" not in backend_client._active_sessions

        import asyncio

        asyncio.run(run_test())

    def test_submit_result_updates_session(self, backend_client):
        """submit_result should increment trial count and refresh timestamps."""

        from datetime import datetime

        from traigent.cloud.models import OptimizationSession

        session_id = "session_submit"
        created_at = datetime.now(UTC)

        backend_client._active_sessions[session_id] = OptimizationSession(
            session_id=session_id,
            function_name="test_func",
            configuration_space={"param": [1, 2]},
            objectives=["accuracy"],
            max_trials=10,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=created_at,
            updated_at=created_at,
        )

        backend_client.submit_result(
            session_id=session_id,
            config={"param": 1},
            score=0.9,
            metadata={"source": "unit-test"},
        )

        session = backend_client._active_sessions[session_id]
        assert session.completed_trials == 1
        assert session.updated_at is not None

    def test_submit_result_local_storage_fallback(self, backend_client):
        """submit_result should persist results to local storage when enabled."""

        from datetime import datetime

        from traigent.cloud.models import OptimizationSession

        session_id = "session_fallback"
        backend_client.enable_fallback = True
        backend_client.local_storage = MagicMock()

        backend_client._active_sessions[session_id] = OptimizationSession(
            session_id=session_id,
            function_name="test_func",
            configuration_space={"param": [1, 2]},
            objectives=["accuracy"],
            max_trials=5,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        backend_client.submit_result(
            session_id=session_id,
            config={"param": 2},
            score=0.75,
            metadata={"source": "local"},
        )

        session = backend_client._active_sessions[session_id]
        assert session.completed_trials == 1
        backend_client.local_storage.add_trial_result.assert_called_once_with(
            session_id=session_id,
            config={"param": 2},
            score=0.75,
            metadata={"source": "local"},
        )


class TestGlobalClientInstance:
    """Test global client instance management."""

    def test_get_backend_client_creates_instance(self):
        """Test that get_backend_client creates a new instance."""
        # Clear any existing global instance

        traigent.cloud.backend_client._backend_client = None

        client = get_backend_client(api_key="test_key")
        assert isinstance(client, BackendIntegratedClient)

        # Second call should return same instance
        client2 = get_backend_client(api_key="different_key")  # Should be ignored
        assert client is client2

    def test_get_backend_client_with_kwargs(self):
        """Explicit base_url should override default backend routing."""
        # Clear global instance

        traigent.cloud.backend_client._backend_client = None

        backend_config = BackendClientConfig(
            backend_base_url="https://custom.backend.com"
        )
        client = get_backend_client(
            api_key="test_key",  # pragma: allowlist secret
            base_url="https://custom.api.com",
            backend_config=backend_config,
            enable_fallback=False,
        )

        assert client.base_url == "https://custom.api.com"
        assert client.backend_config.backend_base_url == "https://custom.api.com"
        assert client.backend_config.api_base_url == "https://custom.api.com/api/v1"
        assert client.enable_fallback is False


class TestCloudServiceErrorHandling:
    """Test CloudServiceError exception."""

    def test_cloud_service_error_creation(self):
        """Test CloudServiceError creation."""
        error = CloudServiceError("Test error message")
        assert str(error) == "Test error message"
        assert isinstance(error, Exception)

    def test_cloud_service_error_inheritance(self):
        """Test CloudServiceError inheritance."""
        error = CloudServiceError("Test error")
        assert isinstance(error, Exception)


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_session_operations_without_active_session(self, backend_client):
        """Test operations without active sessions."""

        async def run_test():
            # Test get_next_privacy_trial without active session
            with patch.object(
                backend_client, "_get_cloud_trial_suggestion"
            ) as mock_cloud:
                from traigent.cloud.models import NextTrialResponse

                mock_cloud.return_value = NextTrialResponse(
                    suggestion=MagicMock(trial_id="trial_123"), should_continue=True
                )

                # Should work but not update session state
                suggestion = await backend_client.get_next_privacy_trial(
                    "nonexistent_session"
                )
                # get_next_privacy_trial returns the backend response's
                # suggestion object as-is.
                assert suggestion.trial_id == "trial_123"
                # No active session was registered for this id, so nothing
                # should have been added to in-memory session tracking.
                assert "nonexistent_session" not in backend_client.get_active_sessions()

        import asyncio

        asyncio.run(run_test())

    def test_trial_mapping_without_session_mapping(self, backend_client):
        """Test trial operations without session mapping."""

        async def run_test():
            with (
                patch("traigent.cloud.backend_client.bridge") as mock_bridge,
                patch.object(
                    backend_client,
                    "_submit_cloud_trial_results",
                    new_callable=AsyncMock,
                ) as mock_cloud,
                patch.object(
                    backend_client,
                    "_submit_trial_result_via_session",
                    new_callable=AsyncMock,
                ) as mock_session,
            ):
                mock_bridge.get_trial_mapping.return_value = None
                mock_cloud.return_value = True
                mock_session.return_value = True

                # Should succeed but not update backend
                success = await backend_client.submit_privacy_trial_results(
                    session_id="session_123",
                    trial_id="trial_456",
                    config={"temperature": 0.7, "max_tokens": 150},
                    metrics={"accuracy": 0.8},
                    duration=30.0,
                )
                assert success is True

        import asyncio

        asyncio.run(run_test())

    def test_empty_dataset_handling(self, backend_client, agent_specification):
        """Test agent optimization fails before legacy backend/cloud setup."""

        async def run_test():
            empty_dataset = Dataset(examples=[], name="empty")

            with patch.object(
                backend_client, "_submit_agent_optimization"
            ) as mock_cloud:
                mock_cloud.return_value = MagicMock(session_id="session_123")

                with pytest.raises(CloudServiceError, match="use hybrid"):
                    await backend_client.start_agent_optimization(
                        agent_spec=agent_specification,
                        dataset=empty_dataset,
                        configuration_space={"temperature": [0.7]},
                        objectives=["accuracy"],
                    )
                mock_cloud.assert_not_called()

        import asyncio

        asyncio.run(run_test())
