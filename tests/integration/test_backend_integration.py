"""Integration tests for Traigent SDK and Traigent Backend integration."""

import time

import pytest

from traigent.cloud.backend_bridges import SessionExperimentMapping, bridge
from traigent.cloud.dataset_converter import converter
from traigent.cloud.models import (
    AgentSpecification,
    DatasetSubsetIndices,
    OptimizationRequest,
    OptimizationSession,
    OptimizationSessionStatus,
    TrialSuggestion,
)
from traigent.cloud.sessions import SessionLifecycleManager
from traigent.evaluators.base import Dataset, EvaluationExample

lifecycle_manager = SessionLifecycleManager()


@pytest.fixture
def sample_dataset():
    """Create sample dataset for testing."""
    examples = [
        EvaluationExample(
            input_data={"query": "What is the capital of France?"},
            expected_output="Paris",
            metadata={"difficulty": "easy"},
        ),
        EvaluationExample(
            input_data={"query": "Explain quantum computing"},
            expected_output="Quantum computing uses quantum mechanics...",
            metadata={"difficulty": "hard"},
        ),
        EvaluationExample(
            input_data={"query": "What is 2+2?"},
            expected_output="4",
            metadata={"difficulty": "easy"},
        ),
    ]

    return Dataset(
        examples=examples,
        name="test_dataset",
        description="Test dataset for integration tests",
    )


@pytest.fixture
def sample_agent_spec():
    """Create sample agent specification."""
    return AgentSpecification(
        id="test_agent_001",
        name="Test Assistant",
        agent_type="conversational",
        agent_platform="openai",
        prompt_template="You are a helpful assistant. Answer: {input}",
        model_parameters={"model": "o4-mini", "temperature": 0.7, "max_tokens": 150},
        reasoning="Think step by step",
        style="helpful and concise",
        tone="professional",
        format="plain text",
        persona="knowledgeable assistant",
        guidelines=["Be accurate", "Be helpful"],
        response_validation=True,
        metadata={"created_from": "test"},
    )


@pytest.fixture
def sample_optimization_request(sample_dataset, sample_agent_spec):
    """Create sample optimization request."""
    return OptimizationRequest(
        function_name="test_function",
        dataset=sample_dataset,
        configuration_space={
            "temperature": (0.1, 1.0),
            "max_tokens": [50, 100, 150, 200],
        },
        objectives=["accuracy", "cost"],
        max_trials=10,
        agent_specification=sample_agent_spec,
        metadata={"test": True},
    )


class TestBackendBridges:
    """Test model bridges between SDK and backend entities."""

    def test_optimization_request_to_backend(self, sample_optimization_request):
        """Test conversion of optimization request to backend format."""
        backend_request = bridge.optimization_request_to_backend(
            sample_optimization_request
        )

        assert "test_function" in backend_request.name
        assert backend_request.description is not None
        assert backend_request.measures == ["accuracy", "cost"]
        assert backend_request.metadata["test"] == "True"
        assert backend_request.agent_data is not None
        assert backend_request.example_set_data is not None

    def test_agent_specification_to_backend(self, sample_agent_spec):
        """Test conversion of agent specification to backend format."""
        backend_agent = bridge.agent_specification_to_backend(sample_agent_spec)

        assert backend_agent["name"] == "Test Assistant"
        assert (
            backend_agent.get("agent_type_id") == "agent-type-1"
        )  # Backend uses agent_type_id
        assert (
            backend_agent.get("prompt_template")
            == "You are a helpful assistant. Answer: {input}"
        )
        assert backend_agent.get("description") is not None
        assert backend_agent.get("metadata") is not None

    def test_session_mapping_creation(self):
        """Test session to experiment mapping creation."""
        mapping = bridge.create_session_mapping(
            session_id="session_123",
            experiment_id="exp_456",
            experiment_run_id="run_789",
            function_name="test_func",
            configuration_space={"temp": (0.1, 1.0)},
            objectives=["accuracy"],
        )

        assert mapping.session_id == "session_123"
        assert mapping.experiment_id == "exp_456"
        assert mapping.experiment_run_id == "run_789"
        assert mapping.function_name == "test_func"
        assert len(mapping.trial_mappings) == 0

    def test_trial_suggestion_to_config_run(self):
        """Test conversion of trial suggestion to configuration run."""

        suggestion = TrialSuggestion(
            trial_id="trial_123",
            session_id="session_456",
            trial_number=1,
            config={"temperature": 0.7, "max_tokens": 100},
            dataset_subset=DatasetSubsetIndices(
                indices=[0, 1, 2],
                selection_strategy="random",
                confidence_level=0.8,
                estimated_representativeness=0.8,
            ),
            exploration_type="exploration",
        )

        config_run = bridge.trial_suggestion_to_config_run(suggestion, "run_789")

        assert config_run.experiment_run_id == "run_789"
        assert config_run.config_run_id == "trial_123"
        assert config_run.experiment_parameters["config"] == {
            "temperature": 0.7,
            "max_tokens": 100,
        }
        assert config_run.experiment_parameters["trial_number"] == 1


class TestSessionLifecycleManager:
    """Test session lifecycle management."""

    @pytest.mark.asyncio
    async def test_session_registration(self, sample_optimization_request):
        """Test session registration with lifecycle manager."""
        session = OptimizationSession(
            session_id="test_session_001",
            function_name=sample_optimization_request.function_name,
            configuration_space=sample_optimization_request.configuration_space,
            objectives=sample_optimization_request.objectives,
            max_trials=sample_optimization_request.max_trials,
            status=OptimizationSessionStatus.CREATED,
            created_at=time.time(),
            updated_at=time.time(),
        )

        mapping = SessionExperimentMapping(
            session_id="test_session_001",
            experiment_id="exp_001",
            experiment_run_id="run_001",
            function_name=sample_optimization_request.function_name,
            configuration_space=sample_optimization_request.configuration_space,
            objectives=sample_optimization_request.objectives,
            trial_mappings={},
        )

        # Register session
        lifecycle_manager.register_session(session, mapping)

        # Check session state
        session_state = lifecycle_manager.get_session_state("test_session_001")
        assert session_state is not None
        assert session_state.session.session_id == "test_session_001"
        assert session_state.mapping.experiment_id == "exp_001"

        # Clean up
        lifecycle_manager.cleanup()

    @pytest.mark.asyncio
    async def test_trial_lifecycle(self):
        """Test complete trial lifecycle."""
        session_id = "test_session_002"

        # Create session first
        session = OptimizationSession(
            session_id=session_id,
            function_name="test_func",
            configuration_space={"temp": (0.1, 1.0)},
            objectives=["accuracy"],
            max_trials=5,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=time.time(),
            updated_at=time.time(),
        )

        mapping = SessionExperimentMapping(
            session_id=session_id,
            experiment_id="exp_002",
            experiment_run_id="run_002",
            function_name="test_func",
            configuration_space={"temp": (0.1, 1.0)},
            objectives=["accuracy"],
            trial_mappings={},
        )

        lifecycle_manager.register_session(session, mapping)

        # Register trial suggestion

        # The refactored lifecycle manager has a different API
        # We can test that the session was registered and can update status
        # Get session state to verify registration worked
        session_state = lifecycle_manager.get_session_state(session_id)
        assert session_state is not None
        assert session_state.session.function_name == "test_func"

        # Test session status update
        success = session_state.update_session_status(
            OptimizationSessionStatus.COMPLETED
        )
        assert success

        # Test incrementing completed trials
        initial_trials = session_state.session.completed_trials
        session_state.increment_completed_trials()
        assert session_state.session.completed_trials == initial_trials + 1

        # Test updating best results
        success = session_state.update_best_results(
            {"temp": 0.7}, {"accuracy": 0.85, "cost": 0.02}
        )
        assert success
        assert session_state.session.best_config == {"temp": 0.7}
        assert session_state.session.best_metrics == {"accuracy": 0.85, "cost": 0.02}

    @pytest.mark.asyncio
    async def test_session_summary(self):
        """Test session summary generation."""
        session_id = "test_session_003"

        # Create and register session
        session = OptimizationSession(
            session_id=session_id,
            function_name="summary_test",
            configuration_space={"param": [1, 2, 3]},
            objectives=["metric1"],
            max_trials=3,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=time.time(),
            updated_at=time.time(),
            best_config={"param": 2},
            best_metrics={"metric1": 0.95},
        )

        mapping = SessionExperimentMapping(
            session_id=session_id,
            experiment_id="exp_003",
            experiment_run_id="run_003",
            function_name="summary_test",
            configuration_space={"param": [1, 2, 3]},
            objectives=["metric1"],
            trial_mappings={},
        )

        lifecycle_manager.register_session(session, mapping)

        # Get summary
        summary = lifecycle_manager.get_session_summary(session_id)

        assert summary is not None
        # The new implementation returns a dict from SessionState.get_session_summary()
        assert summary["session_id"] == session_id
        assert summary["function_name"] == "summary_test"
        assert summary["completed_trials"] == 0  # No trials registered yet
        assert summary["best_config"] == {"param": 2}
        assert summary["best_metrics"] == {"metric1": 0.95}
        assert summary["backend_experiment_id"] == "exp_003"

        # Clean up
        lifecycle_manager.cleanup()


class TestDatasetConverter:
    """Test dataset conversion between SDK and backend formats."""

    def test_sdk_to_backend_conversion(self, sample_dataset):
        """Test SDK dataset to backend examples conversion."""
        examples, metadata = converter.sdk_dataset_to_backend_examples(sample_dataset)

        assert len(examples) == 3
        assert metadata.name == "test_dataset"
        assert metadata.type == "input-output"
        assert metadata.total_examples == 3
        assert not metadata.privacy_mode

        # Check example format
        example = examples[0]
        assert "input" in example
        assert "output" in example
        assert "example_id" in example

    def test_privacy_mode_conversion(self, sample_dataset):
        """Test privacy mode conversion."""
        examples, metadata = converter.sdk_dataset_to_backend_examples(
            sample_dataset, privacy_mode=True
        )

        assert metadata.privacy_mode

        # Check that sensitive data is redacted
        example = examples[0]
        assert "<str>" in example["input"]  # Should be anonymized

    def test_csv_conversion(self, sample_dataset):
        """Test CSV format conversion."""
        csv_content = converter.sdk_dataset_to_csv(
            sample_dataset, include_metadata=True
        )

        assert "input,output,explanation,tags" in csv_content
        assert "What is the capital of France?" in csv_content
        assert "Paris" in csv_content
        assert "difficulty:easy" in csv_content

    def test_privacy_metadata_creation(self, sample_dataset):
        """Test privacy metadata creation."""
        metadata = converter.create_privacy_metadata(sample_dataset)

        assert metadata["name"] == "test_dataset"
        assert metadata["total_examples"] == 3
        assert metadata["privacy_safe"] is True
        assert "statistics" in metadata
        assert "samples" in metadata

        # Check statistics
        stats = metadata["statistics"]
        assert "avg_input_length" in stats
        assert "avg_output_length" in stats

        # Check samples are anonymized
        samples = metadata["samples"]
        assert len(samples) == 3
        for sample in samples:
            assert "input_sample" in sample
            assert "..." in sample["input_sample"]  # Should be anonymized

    def test_dataset_subset_indices(self, sample_dataset):
        """Test dataset subset index generation."""
        indices = converter.create_dataset_subset_indices(
            sample_dataset, subset_size=2, strategy="diverse_sampling"
        )

        assert len(indices) == 2
        assert all(0 <= idx < len(sample_dataset.examples) for idx in indices)
        assert indices == sorted(indices)  # Should be sorted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
