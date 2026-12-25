"""Backend integration tests with mocked HTTP calls.

Tests backend client integration using mocked HTTP responses to avoid
requiring a running backend server during test execution.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from traigent.cloud.backend_client import BackendClientConfig, BackendIntegratedClient
from traigent.cloud.models import OptimizationSession, OptimizationSessionStatus


@pytest.mark.integration
class TestBackendIntegrationMocked:
    """Integration tests for backend client with mocked HTTP calls."""

    @pytest.fixture
    def backend_config(self):
        """Create backend configuration for tests."""
        return BackendClientConfig(
            backend_base_url="http://localhost:5000", enable_session_sync=True
        )

    @pytest.fixture
    def backend_client(self, backend_config):
        """Create backend client instance."""
        client = BackendIntegratedClient(
            api_key="tg_"
            + "a" * 61,  # Valid 64-char format  # pragma: allowlist secret
            backend_config=backend_config,
            enable_fallback=True,
        )
        client.auth_manager.auth.get_headers = AsyncMock(
            return_value={
                "Authorization": "Bearer test-token",
                "X-API-Key": "tg_" + "a" * 61,
            }
        )
        client._update_config_run_status = AsyncMock(return_value=False)
        client._update_config_run_measures = AsyncMock(return_value=True)
        return client

    @pytest.fixture
    def mock_aiohttp_session(self):
        """Create mocked aiohttp session with proper async context managers."""
        # Create mock response that works as an async context manager
        mock_response = AsyncMock()
        mock_response.status = 201
        mock_response.json = AsyncMock()
        mock_response.text = AsyncMock()
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=None)

        # Create mock for post that returns an async context manager
        mock_post_context = AsyncMock()
        mock_post_context.__aenter__ = AsyncMock(return_value=mock_response)
        mock_post_context.__aexit__ = AsyncMock(return_value=None)

        # Create mock session
        mock_session = AsyncMock()
        mock_session.post = MagicMock(return_value=mock_post_context)
        mock_session.put = MagicMock(return_value=mock_post_context)
        mock_session.get = MagicMock(return_value=mock_post_context)
        mock_session.delete = MagicMock(return_value=mock_post_context)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        # Create session class mock
        mock_session_class = MagicMock(return_value=mock_session)

        return mock_session_class, mock_response

    @pytest.mark.asyncio
    async def test_submit_trial_result_with_mock(
        self, backend_client, mock_aiohttp_session, monkeypatch
    ):
        """Test submitting trial results with mocked responses."""
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        mock_session_class, mock_response = mock_aiohttp_session

        with (
            patch(
                "traigent.cloud.backend_client.aiohttp.ClientSession",
                mock_session_class,
            ),
            patch(
                "traigent.cloud.trial_operations.aiohttp.ClientSession",
                mock_session_class,
            ),
            patch("traigent.cloud.backend_client.aiohttp.ClientTimeout"),
            patch("traigent.cloud.trial_operations.aiohttp.ClientTimeout"),
            patch("traigent.cloud.backend_client.AIOHTTP_AVAILABLE", True),
            patch("traigent.cloud.trial_operations.AIOHTTP_AVAILABLE", True),
        ):
            # Set up mock response for trial submission
            mock_response.status = 200
            mock_response.json.return_value = {"status": "success"}
            now = datetime.now(UTC)
            with backend_client._active_sessions_lock:
                backend_client._active_sessions["test_session_123"] = (
                    OptimizationSession(
                        session_id="test_session_123",
                        function_name="test_function",
                        configuration_space={"temperature": [0.7], "max_tokens": [150]},
                        objectives=["score"],
                        max_trials=1,
                        status=OptimizationSessionStatus.ACTIVE,
                        created_at=now,
                        updated_at=now,
                    )
                )

            # Should not raise exception
            result = await backend_client.submit_privacy_trial_results(
                session_id="test_session_123",
                trial_id="trial_001",
                config={"temperature": 0.7, "max_tokens": 150},
                metrics={"score": 0.85, "cost": 0.002, "latency": 1.23},
                duration=1.5,
            )

            # Should return a boolean (True for success, False for failure)
            assert isinstance(result, bool)
            assert result is True  # Should succeed with our mock
