"""Integration tests for hybrid and SaaS execution modes."""

from unittest.mock import Mock, patch

import pytest

from traigent.adapters.execution_adapter import LocalExecutionAdapter
from traigent.config.types import ExecutionMode
from traigent.traigent_client import TraigentClient as TraigentClient
from traigent.utils.exceptions import ConfigurationError


class TestExecutionModes:
    """Test suite for different execution modes."""

    @pytest.fixture
    def mock_agent_builder(self):
        """Mock agent builder for tests."""
        builder = Mock()

        # Mock agent that returns simple results
        mock_agent = Mock()
        mock_agent.execute = Mock(return_value="test output")
        builder.build_agent = Mock(return_value=mock_agent)

        return builder

    @pytest.fixture
    def test_dataset(self):
        """Test dataset for evaluations."""
        return {
            "name": "test_dataset",
            "examples": [
                {
                    "id": "ex1",
                    "input": {"text": "What is 2+2?"},
                    "expected_output": "4",
                    "metadata": {"evaluation_type": "exact_match"},
                },
                {
                    "id": "ex2",
                    "input": {"text": "What is the capital of France?"},
                    "expected_output": "Paris",
                    "metadata": {"evaluation_type": "exact_match"},
                },
                {
                    "id": "ex3",
                    "input": {"text": "Calculate 10 * 5"},
                    "expected_output": "50",
                    "metadata": {"evaluation_type": "numeric", "tolerance": 0.1},
                },
            ],
        }

    @pytest.fixture
    def configuration_space(self):
        """Test configuration space."""
        return {
            "temperature": [0.1, 0.5, 0.9],
            "max_tokens": [100, 500],
            "model": ["gpt-3.5-turbo"],
        }

    def test_standard_mode_deprecated_resolves_to_hybrid(self, mock_agent_builder):
        """Test that 'standard' mode (deprecated) emits DeprecationWarning and resolves to hybrid."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client = TraigentClient(
                execution_mode="standard",
                agent_builder=mock_agent_builder,
                api_key="test_key",
            )
        assert client.execution_mode == ExecutionMode.HYBRID
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    def test_hybrid_mode_initializes_backend_tracking(self, mock_agent_builder):
        """Test that 'hybrid' mode is supported for portal-tracked local runs."""
        with patch("traigent.traigent_client.BackendIntegratedClient"):
            client = TraigentClient(
                execution_mode="hybrid",
                agent_builder=mock_agent_builder,
                api_key="test_key",
            )

        assert client.execution_mode == ExecutionMode.HYBRID

    def test_cloud_mode_deprecated_fails_closed(self):
        """Test that 'cloud' mode raises before backend initialization."""
        with pytest.raises(ConfigurationError, match="fails closed"):
            TraigentClient(execution_mode="cloud", api_key="test_key")

    def test_execution_mode_auto_detection(self):
        """Test automatic execution mode detection.

        In the current SDK, 'auto' resolves to local execution, with or
        without an API key.
        """
        client = TraigentClient(execution_mode="auto")
        assert client.execution_mode == ExecutionMode.LOCAL

        client = TraigentClient(execution_mode="auto", api_key="test_key")
        assert client.execution_mode == ExecutionMode.LOCAL

    @pytest.mark.asyncio
    async def test_local_execution_adapter(self, mock_agent_builder, test_dataset):
        """Test local execution adapter directly."""
        adapter = LocalExecutionAdapter(mock_agent_builder)

        agent_spec = {"temperature": 0.5, "max_tokens": 500, "model": "gpt-3.5-turbo"}

        result = await adapter.execute_configuration(
            agent_spec=agent_spec, dataset=test_dataset, trial_id="test_trial_1"
        )

        # Verify result structure
        assert result["trial_id"] == "test_trial_1"
        assert "metrics" in result
        assert "execution_time" in result
        assert "metadata" in result

        # Verify metrics calculation
        metrics = result["metrics"]
        assert "accuracy" in metrics
        assert "success_rate" in metrics
        assert "total_examples" in metrics

        # Verify execution mode
        mode = await adapter.get_execution_mode()
        assert mode == "local"

    def test_invalid_mode_raises_configuration_error(self, mock_agent_builder):
        """Test that invalid modes raise ConfigurationError."""
        with pytest.raises(ConfigurationError, match="Unsupported execution selector"):
            TraigentClient(
                execution_mode="invalid_mode",
                agent_builder=mock_agent_builder,
            )


class TestPrivacyCompliance:
    """Test privacy compliance in different modes."""

    @pytest.fixture
    def mock_agent_builder(self):
        """Mock agent builder for tests."""
        builder = Mock()

        # Mock agent that returns simple results
        mock_agent = Mock()
        mock_agent.execute = Mock(return_value="test output")
        builder.build_agent = Mock(return_value=mock_agent)

        return builder

    @pytest.fixture
    def test_dataset(self):
        """Test dataset for evaluations."""
        return {
            "name": "test_dataset",
            "examples": [
                {
                    "id": "ex1",
                    "input": {"text": "What is 2+2?"},
                    "expected_output": "4",
                    "metadata": {"evaluation_type": "exact_match"},
                },
                {
                    "id": "ex2",
                    "input": {"text": "What is the capital of France?"},
                    "expected_output": "Paris",
                    "metadata": {"evaluation_type": "exact_match"},
                },
                {
                    "id": "ex3",
                    "input": {"text": "Calculate 10 * 5"},
                    "expected_output": "50",
                    "metadata": {"evaluation_type": "numeric", "tolerance": 0.1},
                },
            ],
        }

    def test_standard_mode_deprecated_resolves_in_privacy_context(
        self, mock_agent_builder
    ):
        """Verify that standard mode (deprecated) emits DeprecationWarning and resolves to hybrid."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client = TraigentClient(
                execution_mode="standard", agent_builder=mock_agent_builder
            )
        assert client.execution_mode == ExecutionMode.HYBRID
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    @pytest.mark.asyncio
    async def test_cloud_mode_data_encryption(self):
        """Verify that SaaS mode encrypts data before transmission."""
        # This would test the DatasetStorageService encryption
        # Implementation depends on actual encryption setup
        pytest.skip("Requires DatasetStorageService encryption setup")


class TestPerformanceAndScaling:
    """Test performance characteristics of different modes."""

    @pytest.fixture
    def mock_agent_builder(self):
        """Mock agent builder for tests."""
        builder = Mock()

        # Mock agent that returns simple results
        mock_agent = Mock()
        mock_agent.execute = Mock(return_value="test output")
        builder.build_agent = Mock(return_value=mock_agent)

        return builder

    @pytest.fixture
    def test_dataset(self):
        """Test dataset for evaluations."""
        return {
            "name": "test_dataset",
            "examples": [
                {
                    "id": "ex1",
                    "input": {"text": "What is 2+2?"},
                    "expected_output": "4",
                    "metadata": {"evaluation_type": "exact_match"},
                },
                {
                    "id": "ex2",
                    "input": {"text": "What is the capital of France?"},
                    "expected_output": "Paris",
                    "metadata": {"evaluation_type": "exact_match"},
                },
                {
                    "id": "ex3",
                    "input": {"text": "Calculate 10 * 5"},
                    "expected_output": "50",
                    "metadata": {"evaluation_type": "numeric", "tolerance": 0.1},
                },
            ],
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
