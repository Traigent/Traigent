"""Comprehensive tests for optimization orchestrator.

Tests cover:
- Normal optimization workflows
- Edge cases and boundary conditions
- Error handling and recovery scenarios
- Timeout and stopping conditions
- Progress tracking and state management
- Integration with optimizers and evaluators
- Performance considerations
- Code quality checks
- File versioning support (OptimizationLoggerV2)
- Objective schema integration
- Backward compatibility with legacy logger
"""

import asyncio
import math
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from traigent.api.types import (
    ExampleResult,
    OptimizationResult,
    OptimizationStatus,
    TrialResult,
    TrialStatus,
)
from traigent.config.types import TraigentConfig, resolve_execution_policy
from traigent.core.backend_session_manager import (
    BackendSessionManager,
    BackendTrialSubmissionOutcome,
)
from traigent.core.cost_enforcement import Permit
from traigent.core.execution_budget import ExecutionBudget
from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema
from traigent.core.orchestrator import OptimizationOrchestrator
from traigent.core.orchestrator_helpers import allocate_parallel_ceilings
from traigent.core.parallel_execution_manager import PermittedTrialResult
from traigent.evaluators.base import (
    BaseEvaluator,
    Dataset,
    EvaluationExample,
    EvaluationResult,
)
from traigent.optimizers.base import BaseOptimizer
from traigent.optimizers.interactive_optimizer import CloudBrainOptimizationComplete
from traigent.utils.exceptions import OptimizationError, TrialPrunedError
from traigent.utils.file_versioning import FileVersionManager


class MockOptimizer(BaseOptimizer):
    """Mock optimizer for testing."""

    def __init__(self, config_space: dict[str, Any], objectives: list[str], **kwargs):
        super().__init__(config_space, objectives, **kwargs)
        self.suggested_configs = []
        self.trial_results = []
        self._suggest_count = 0
        self._max_suggestions = 5
        self._should_stop = False

    def set_max_suggestions(self, max_suggestions: int):
        """Set maximum suggestions for testing."""
        self._max_suggestions = max_suggestions
        # If max is 0, stop immediately
        if max_suggestions == 0:
            self._should_stop = True

    def suggest_next_trial(self, history: list[TrialResult]) -> dict[str, Any]:
        """Suggest next configuration to evaluate."""
        config = {
            "param1": self._suggest_count,
            "param2": f"value_{self._suggest_count}",
        }
        self.suggested_configs.append(config)
        self._suggest_count += 1

        # Set stop flag after suggesting the last config
        if self._suggest_count >= self._max_suggestions:
            self._should_stop = True

        return config

    def should_stop(self, history: list[TrialResult]) -> bool:
        """Determine if optimization should stop."""
        return self._should_stop

    def suggest(self) -> dict[str, Any]:
        """Legacy method for backward compatibility."""
        return self.suggest_next_trial([])

    def tell(self, config: dict[str, Any], result: TrialResult) -> None:
        """Record trial result."""
        self.trial_results.append((config, result))

    def is_finished(self) -> bool:
        """Check if optimization should stop."""
        return self._should_stop

    def force_stop(self):
        """Force optimizer to stop."""
        self._should_stop = True


class CloudBrainCompletingOptimizer(MockOptimizer):
    """Async optimizer that completes normally after completed and pruned trials."""

    async def suggest_next_trial_async(
        self,
        history: list[TrialResult],
        remote_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if len(history) == 0:
            return {"param1": 0, "mode": "complete"}
        if len(history) == 1:
            return {"param1": 1, "mode": "prune"}
        raise CloudBrainOptimizationComplete("max_trials_reached")


class CloudBrainFailingOptimizer(MockOptimizer):
    """Async optimizer that fails suggestion with a genuine transport error."""

    async def suggest_next_trial_async(
        self,
        history: list[TrialResult],
        remote_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise OptimizationError("transport failure")


class MockEvaluator(BaseEvaluator):
    """Mock evaluator for testing."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.evaluation_count = 0
        self.should_fail = False
        self.evaluation_delay = 0.0
        self.metrics_to_return = {"accuracy": 0.5, "latency": 100}

    async def evaluate(
        self,
        func: Callable,
        config: dict[str, Any],
        dataset: Dataset,
        *,
        sample_lease=None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        **_kwargs,
    ) -> EvaluationResult:
        """Evaluate configuration for testing."""
        self.evaluation_count += 1

        if self.evaluation_delay > 0:
            await asyncio.sleep(self.evaluation_delay)

        if self.should_fail:
            raise OptimizationError(f"Evaluation failed for config: {config}")

        processed_examples: list[EvaluationExample] = []
        budget_exhausted = False
        for index, example in enumerate(dataset.examples):
            if sample_lease and not sample_lease.try_take(1):
                budget_exhausted = True
                break
            processed_examples.append(example)
            if progress_callback:
                progress_callback(index, {"success": True})

        # Create metrics based on config for deterministic testing
        metrics = self.metrics_to_return.copy()
        if "param1" in config:
            metrics["accuracy"] = 0.5 + config["param1"] * 0.1
            metrics["latency"] = 100 - config["param1"] * 10

        total_examples = len(processed_examples)
        metrics["examples_attempted"] = total_examples

        # Return proper EvaluationResult as expected by BaseEvaluator
        result = EvaluationResult(
            config=config,
            aggregated_metrics=metrics,
            total_examples=total_examples,
            successful_examples=total_examples,
            duration=self.evaluation_delay or 0.1,
            metrics=metrics,  # For backward compatibility
            outputs=[f"output_{i}" for i in range(total_examples)],
            errors=[None for _ in range(total_examples)],
        )

        result.sample_budget_exhausted = budget_exhausted
        result.examples_consumed = total_examples
        return result

    def set_failure_mode(self, should_fail: bool):
        """Set whether evaluator should fail."""
        self.should_fail = should_fail

    def set_evaluation_delay(self, delay: float):
        """Set evaluation delay for timeout testing."""
        self.evaluation_delay = delay

    def set_metrics(self, metrics: dict[str, float]):
        """Set metrics to return."""
        self.metrics_to_return = metrics


class PatternEvaluator(MockEvaluator):
    """Evaluator that returns explicit per-example successes/errors."""

    def __init__(self, *, patterns: list[list[str | None]], accuracy: float):
        super().__init__()
        self._patterns = patterns
        self._accuracy = accuracy

    async def evaluate(
        self,
        func: Callable,
        config: dict[str, Any],
        dataset: Dataset,
        *,
        sample_lease=None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        **_kwargs,
    ) -> EvaluationResult:
        self.evaluation_count += 1
        pattern = self._patterns[
            min(self.evaluation_count - 1, len(self._patterns) - 1)
        ]
        example_results = []
        errors: list[str | None] = []
        for index, example in enumerate(dataset.examples):
            error = pattern[index] if index < len(pattern) else None
            success = error is None
            errors.append(error)
            example_results.append(
                ExampleResult(
                    example_id=f"example_{index}",
                    input_data=example.input_data,
                    expected_output=example.expected_output,
                    actual_output=f"output_{index}" if success else None,
                    metrics={"accuracy": self._accuracy if success else 0.0},
                    execution_time=0.01,
                    success=success,
                    error_message=error,
                    metadata={},
                )
            )
            if progress_callback:
                progress_callback(
                    index,
                    {
                        "success": success,
                        "error": error,
                        "metrics": {"accuracy": self._accuracy if success else 0.0},
                    },
                )

        successful = sum(1 for error in errors if error is None)
        metrics = {"accuracy": self._accuracy, "examples_attempted": len(errors)}
        return EvaluationResult(
            config=config,
            example_results=example_results,
            aggregated_metrics=metrics,
            total_examples=len(errors),
            successful_examples=successful,
            duration=0.1,
            metrics=metrics,
            outputs=[result.actual_output for result in example_results],
            errors=errors,
        )


class PruningModeEvaluator(MockEvaluator):
    """Evaluator that prunes configs marked with mode='prune'."""

    async def evaluate(
        self,
        func: Callable,
        config: dict[str, Any],
        dataset: Dataset,
        *,
        sample_lease=None,
        progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
        **kwargs,
    ) -> EvaluationResult:
        if config.get("mode") == "prune":
            raise TrialPrunedError("backend pruned", step=1)
        return await super().evaluate(
            func,
            config,
            dataset,
            sample_lease=sample_lease,
            progress_callback=progress_callback,
            **kwargs,
        )


class TestOptimizationOrchestrator:
    """Comprehensive tests for OptimizationOrchestrator."""

    @pytest.fixture(autouse=True)
    def isolated_optimization_logs(self, monkeypatch, tmp_path):
        """Keep orchestrator logging isolated from developer-local log history."""
        monkeypatch.setenv(
            "TRAIGENT_OPTIMIZATION_LOG_DIR",
            str(tmp_path / "optimization_logs"),
        )

    @pytest.fixture
    def config_space(self):
        """Sample configuration space."""
        return {"param1": (0, 10), "param2": ["value_a", "value_b", "value_c"]}

    @pytest.fixture
    def objectives(self):
        """Sample objectives."""
        return ["accuracy", "latency"]

    @pytest.fixture
    def mock_optimizer(self, config_space, objectives):
        """Create mock optimizer."""
        return MockOptimizer(config_space, objectives)

    @pytest.fixture
    def mock_evaluator(self):
        """Create mock evaluator."""
        return MockEvaluator()

    @pytest.fixture
    def sample_dataset(self):
        """Create sample dataset."""
        examples = [
            EvaluationExample({"query": "Hello"}, "Hi there!"),
            EvaluationExample({"query": "Goodbye"}, "See you later!"),
        ]
        return Dataset(examples, name="test_dataset", description="Test dataset")

    @pytest.fixture
    def objective_schema(self):
        """Create sample objective schema."""
        objectives = [
            ObjectiveDefinition(name="accuracy", orientation="maximize", weight=0.7),
            ObjectiveDefinition(name="cost", orientation="minimize", weight=0.3),
        ]
        return ObjectiveSchema.from_objectives(objectives)

    @pytest.fixture
    def orchestrator(self, mock_optimizer, mock_evaluator):
        """Create orchestrator with mocks."""
        # Mock the BackendIntegratedClient at its source location (lazy imported)
        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            # Setup mock backend client
            mock_client = MagicMock()
            mock_client.create_session.return_value = "test_session_123"
            mock_client.submit_result.return_value = True
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=10,
                timeout=30.0,
            )
            # Manually set the backend_client to our mock
            orchestrator.backend_client = mock_client
            return orchestrator

    @pytest.fixture
    def mock_function(self):
        """Create a mock function to optimize."""

        async def test_function(input_data: dict[str, Any], **config) -> Any:
            """Mock function that returns based on config."""
            # Simple mock behavior - just return the input query
            return input_data.get("query", "default response")

        return test_function

    def _online_backend_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        algorithm: str = "grid",
    ) -> TraigentConfig:
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        monkeypatch.setenv("TRAIGENT_OFFLINE", "false")
        config = TraigentConfig()
        config.no_egress = False
        config.execution_policy = resolve_execution_policy(
            algorithm=algorithm,
            offline=False,
        )
        return config

    def _orchestrator_with_finalize_wire_capture(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config_space: dict[str, Any],
        objectives: list[str],
        *,
        algorithm: str = "grid",
    ) -> tuple[OptimizationOrchestrator, list[dict[str, Any]]]:
        finalize_calls: list[dict[str, Any]] = []

        def finalize_session_sync(
            session_id: str,
            include_full_history: bool,
            **kwargs: Any,
        ) -> dict[str, Any]:
            terminal_status = "completed" if include_full_history else "failed"
            finalize_calls.append(
                {
                    "session_id": session_id,
                    "status": terminal_status,
                    "certified_selection": kwargs.get("certified_selection"),
                    "session_aggregation": kwargs.get("session_aggregation"),
                }
            )
            return {
                "status": terminal_status,
                "metadata": {"finalized_via_api": True},
                "session_aggregation": kwargs.get("session_aggregation"),
            }

        config = self._online_backend_config(monkeypatch, algorithm=algorithm)
        backend_client = MagicMock()
        backend_client.finalize_session_sync = MagicMock(
            side_effect=finalize_session_sync
        )
        backend_client.update_trial_weighted_scores = AsyncMock(return_value=True)
        backend_client.get_session_mapping = MagicMock(
            return_value=MagicMock(
                experiment_id="exp-finalize",
                experiment_run_id="run-finalize",
            )
        )

        with patch.object(
            BackendSessionManager,
            "create_backend_client",
            return_value=backend_client,
        ):
            orchestrator = OptimizationOrchestrator(
                optimizer=MockOptimizer(config_space, objectives),
                evaluator=MockEvaluator(),
                max_trials=1,
                timeout=None,
                config=config,
            )

        orchestrator._check_cost_approval = MagicMock()
        orchestrator._submit_workflow_traces = AsyncMock()
        orchestrator._cleanup_backend_client = AsyncMock()
        orchestrator._cleanup_hybrid_lifecycle = AsyncMock()
        return orchestrator, finalize_calls

    async def _run_trace_with_wire_capture(
        self,
        orchestrator: OptimizationOrchestrator,
        mock_function: Callable[..., Any],
        sample_dataset: Dataset,
    ) -> OptimizationResult:
        return await orchestrator._run_optimization_with_tracing(
            mock_function,
            sample_dataset,
            "session-finalize",
            "test_function",
            None,
        )

    @pytest.mark.asyncio
    async def test_mid_run_local_only_fallback_still_finalizes_session_once_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """#2961: a mid-run fallback to LOCAL-ONLY must not strand the session.

        The session was created, so the backend experiment stays RUNNING
        unless the SDK sends exactly one finalize with the real outcome.
        """
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        orchestrator.max_trials = 3
        manager = orchestrator.backend_session_manager
        submitted = 0

        async def submit_then_fail(*_args: Any, **_kwargs: Any) -> bool:
            nonlocal submitted
            submitted += 1
            if submitted >= 2:
                manager._flag_backend_degraded("trial submission")
                return False
            return True

        monkeypatch.setattr(manager, "submit_trial", submit_then_fail)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert manager.backend_degraded
        assert result.source == "local_fallback"
        assert result.status == OptimizationStatus.COMPLETED
        assert len(finalize_calls) == 1
        assert finalize_calls[0]["status"] == "completed"
        wire = manager._backend_client.finalize_session_sync
        assert wire.call_args.kwargs["optimization_outcome"] == "completed"
        assert result.metadata["persistence_status"] == "degraded"
        assert result.metadata["backend_tracking"] == "partial"
        assert orchestrator._session_finalized is True

    @pytest.mark.asyncio
    async def test_run_refused_before_any_trial_finalizes_once_with_stop_reason_2508(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """#2508: a created session whose first trial is refused by the cost
        permit ends with zero trials, and its single finalize still says why."""
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        orchestrator.max_trials = 3
        assert orchestrator.cost_enforcer is not None
        monkeypatch.setattr(
            orchestrator.cost_enforcer,
            "acquire_permit_async",
            AsyncMock(return_value=Permit(id=-1, amount=0.0, active=False)),
        )

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert len(result.trials) == 0
        assert result.stop_reason == "cost_limit"
        assert len(finalize_calls) == 1
        wire = (
            orchestrator.backend_session_manager._backend_client.finalize_session_sync
        )
        assert wire.call_args.kwargs["stop_reason"] == "cost_limit"

    @pytest.mark.asyncio
    async def test_zero_timeout_run_finalizes_created_session_once_2508(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """#2508: a zero timeout ends the run before any trial; the created
        session is finalized once, cancelled, with the timeout reason."""
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        orchestrator.timeout = 0.0

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.CANCELLED
        assert len(result.trials) == 0
        assert len(finalize_calls) == 1
        wire = (
            orchestrator.backend_session_manager._backend_client.finalize_session_sync
        )
        assert wire.call_args.kwargs["optimization_outcome"] == "cancelled"
        assert wire.call_args.kwargs["stop_reason"] == "timeout"

    @pytest.mark.asyncio
    async def test_mid_run_fallback_finalize_error_does_not_crash_run_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """#2961: a failing best-effort finalize is logged, never raised."""
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        orchestrator.max_trials = 3
        manager = orchestrator.backend_session_manager
        manager._backend_client.finalize_session_sync = MagicMock(
            side_effect=RuntimeError("backend down")
        )
        submitted = 0

        async def submit_then_fail(*_args: Any, **_kwargs: Any) -> bool:
            nonlocal submitted
            submitted += 1
            if submitted >= 2:
                manager._flag_backend_degraded("trial submission")
                return False
            return True

        monkeypatch.setattr(manager, "submit_trial", submit_then_fail)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert result.source == "local_fallback"
        assert result.metadata["persistence_status"] == "failed"
        assert manager._backend_client.finalize_session_sync.call_count == 1
        assert finalize_calls == []

    @pytest.mark.asyncio
    async def test_preexisting_no_egress_still_blocks_finalize_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
    ):
        """#2961 guard: only a RUNTIME fallback re-opens the finalize path."""
        orchestrator, _calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        manager = orchestrator.backend_session_manager
        assert manager.finalize_egress_allowed() is True
        manager._no_egress = True
        assert manager.finalize_egress_allowed() is False
        manager._no_egress = False
        manager._traigent_config.no_egress = True  # ban without a runtime fallback
        assert manager.finalize_egress_allowed() is False
        manager._runtime_degraded = True  # degraded, but the ban pre-dated it
        manager._egress_banned_before_fallback = True
        assert manager.finalize_egress_allowed() is False
        manager._egress_banned_before_fallback = False  # ban solely from fallback
        assert manager.finalize_egress_allowed() is True

    def test_explicit_no_egress_plus_fallback_blocks_finalize_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
    ):
        """An explicit pre-run no_egress ban stays closed through a fallback."""
        orchestrator, _calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        manager = orchestrator.backend_session_manager
        manager._traigent_config.no_egress = True
        manager._flag_backend_degraded("trial submission")
        assert manager._egress_banned_before_fallback is True
        assert manager.finalize_egress_allowed() is False
        manager.finalize_session("sess-1", OptimizationStatus.COMPLETED)
        assert manager._backend_client.finalize_session_sync.call_count == 0

    def test_fallback_only_finalizes_once_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
    ):
        """A fallback with no prior ban still finalizes the session."""
        orchestrator, _calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        manager = orchestrator.backend_session_manager
        manager._flag_backend_degraded("trial submission")
        assert manager._egress_banned_before_fallback is False
        assert manager.finalize_egress_allowed() is True
        manager.finalize_session("sess-1", OptimizationStatus.COMPLETED)
        assert manager._backend_client.finalize_session_sync.call_count == 1

    def test_fallback_finalize_reports_cancelled_outcome_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
    ):
        """#2961: the fallback finalize carries the real terminal outcome."""
        orchestrator, _calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        manager = orchestrator.backend_session_manager
        manager._flag_backend_degraded("trial submission")

        manager.finalize_session("sess-1", OptimizationStatus.CANCELLED)

        wire = manager._backend_client.finalize_session_sync
        assert wire.call_count == 1
        assert wire.call_args.kwargs["optimization_outcome"] == "cancelled"

    @pytest.mark.asyncio
    async def test_no_fallback_finalizes_session_once_2961(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """#2961 control: the normal path sends one completed finalize."""
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch, config_space, objectives
        )
        orchestrator.max_trials = 3
        manager = orchestrator.backend_session_manager
        monkeypatch.setattr(manager, "submit_trial", AsyncMock(return_value=True))

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert not manager.backend_degraded
        assert result.status == OptimizationStatus.COMPLETED
        assert len(finalize_calls) == 1
        assert finalize_calls[0]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_failed_infra_exception_finalizes_backend_session_as_failed(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch,
            config_space,
            objectives,
        )
        orchestrator._run_optimization_loop = AsyncMock(
            side_effect=RuntimeError("infra boom")
        )

        with pytest.raises(OptimizationError, match="Optimization failed: infra boom"):
            await self._run_trace_with_wire_capture(
                orchestrator,
                mock_function,
                sample_dataset,
            )

        assert finalize_calls == [
            {
                "session_id": "session-finalize",
                "status": "failed",
                "certified_selection": None,
                "session_aggregation": None,
            }
        ]

    @pytest.mark.asyncio
    async def test_declined_cost_approval_creates_no_backend_session_2960(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """#2960: a declined approval is decided BEFORE POST /sessions.

        Creating the session first left a RUNNING experiment and spent one
        plan trial on a run that never started. The decline must fail closed:
        the typed error propagates and no session is created or finalized.
        """
        from traigent.utils.exceptions import CostLimitExceeded

        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch,
            config_space,
            objectives,
        )
        orchestrator._check_cost_approval = MagicMock(
            side_effect=CostLimitExceeded(10.0, 1.0)
        )
        manager = orchestrator.backend_session_manager
        create_spy = MagicMock(wraps=manager.create_session)
        monkeypatch.setattr(manager, "create_session", create_spy)

        with pytest.raises(CostLimitExceeded):
            await orchestrator.optimize(mock_function, sample_dataset)

        orchestrator._check_cost_approval.assert_called_once()
        create_spy.assert_not_called()
        orchestrator.backend_client.create_session.assert_not_called()
        assert finalize_calls == []
        assert orchestrator._status == OptimizationStatus.FAILED

    @pytest.mark.asyncio
    async def test_failed_optimization_error_reraise_finalizes_backend_session_as_failed(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch,
            config_space,
            objectives,
        )
        original_error = OptimizationError("optimizer boom")
        orchestrator._run_optimization_loop = AsyncMock(side_effect=original_error)

        with pytest.raises(OptimizationError) as excinfo:
            await self._run_trace_with_wire_capture(
                orchestrator,
                mock_function,
                sample_dataset,
            )

        assert excinfo.value is original_error
        assert [call["status"] for call in finalize_calls] == ["failed"]

    @pytest.mark.asyncio
    async def test_cloud_required_empty_managed_abort_finalizes_backend_session_as_failed(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch,
            config_space,
            objectives,
            algorithm="bayesian",
        )
        orchestrator._run_optimization_loop = AsyncMock(return_value=None)

        with pytest.raises(OptimizationError) as excinfo:
            await self._run_trace_with_wire_capture(
                orchestrator,
                mock_function,
                sample_dataset,
            )

        message = str(excinfo.value)
        assert "'bayesian'" in message
        assert "without executing a single trial" in message
        assert [call["status"] for call in finalize_calls] == ["failed"]

    @pytest.mark.asyncio
    async def test_success_path_finalizes_backend_session_once(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch,
            config_space,
            objectives,
        )
        orchestrator._run_optimization_loop = AsyncMock(return_value=None)

        result = await self._run_trace_with_wire_capture(
            orchestrator,
            mock_function,
            sample_dataset,
        )

        assert result.status == OptimizationStatus.COMPLETED
        assert [call["status"] for call in finalize_calls] == ["completed"]

    @pytest.mark.asyncio
    async def test_post_finalize_error_does_not_double_finalize_backend_session(
        self,
        monkeypatch,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        orchestrator, finalize_calls = self._orchestrator_with_finalize_wire_capture(
            monkeypatch,
            config_space,
            objectives,
        )
        orchestrator._run_optimization_loop = AsyncMock(return_value=None)
        orchestrator.callback_manager.on_optimization_complete = MagicMock(
            side_effect=RuntimeError("callback boom")
        )

        with pytest.raises(
            OptimizationError, match="Optimization failed: callback boom"
        ):
            await self._run_trace_with_wire_capture(
                orchestrator,
                mock_function,
                sample_dataset,
            )

        assert [call["status"] for call in finalize_calls] == ["completed"]

    # Constructor Tests

    def test_orchestrator_creation_with_valid_params(
        self, mock_optimizer, mock_evaluator
    ):
        """Test creating orchestrator with valid parameters."""
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=5,
            timeout=60.0,
        )

        assert orchestrator.optimizer is mock_optimizer
        assert orchestrator.evaluator is mock_evaluator
        assert orchestrator.max_trials == 5
        assert orchestrator.timeout == 60.0
        assert orchestrator.trial_count == 0
        assert orchestrator.best_result is None
        assert orchestrator.status == OptimizationStatus.PENDING

    @pytest.mark.asyncio
    async def test_systematic_provider_credit_failures_abort_run(
        self, config_space, objectives, sample_dataset, mock_function
    ):
        """All provider auth/quota failures abort instead of plateauing at 0 score."""

        provider_error = (
            "litellm.APIError: OpenRouter returned HTTP 402 "
            "Insufficient credits for this API key"
        )
        fatal_dataset = Dataset(
            [
                EvaluationExample({"query": f"case {index}"}, f"answer {index}")
                for index in range(5)
            ],
            name="fatal_provider_dataset",
        )
        evaluator = PatternEvaluator(
            patterns=[[provider_error for _ in fatal_dataset.examples]],
            accuracy=0.0,
        )
        optimizer = MockOptimizer(config_space, objectives)
        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            config=TraigentConfig(no_egress=True),
        )

        with pytest.raises(OptimizationError) as exc_info:
            await orchestrator.optimize(mock_function, fatal_dataset)

        message = str(exc_info.value)
        assert "provider calls are failing systematically" in message
        assert "insufficient credits" in message.lower()
        assert "billing" in message.lower() or "credits" in message.lower()
        assert orchestrator._stop_reason == "vendor_error"
        assert orchestrator.status == OptimizationStatus.FAILED
        assert len(orchestrator._trials) == 1
        assert orchestrator._trials[0].status == TrialStatus.FAILED

    @pytest.mark.asyncio
    async def test_few_transient_call_failures_complete_normally(
        self, config_space, objectives, sample_dataset, mock_function
    ):
        """A small number of non-fatal/transient call failures does not abort."""

        evaluator = PatternEvaluator(
            patterns=[
                [
                    "temporary socket reset while reading provider response",
                    None,
                    None,
                    None,
                    None,
                ],
                [None for _ in sample_dataset.examples],
                [None for _ in sample_dataset.examples],
            ],
            accuracy=0.7,
        )
        optimizer = MockOptimizer(config_space, objectives)
        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=3,
            config=TraigentConfig(no_egress=True),
        )

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert result.stop_reason in {"max_trials_reached", "optimizer"}
        assert len(result.trials) == 3
        assert evaluator.evaluation_count == 3

    @pytest.mark.asyncio
    async def test_real_zero_accuracy_is_not_provider_failure_abort(
        self, config_space, objectives, sample_dataset, mock_function
    ):
        """Successful calls that score 0.0 remain legitimate low-accuracy trials."""

        evaluator = PatternEvaluator(
            patterns=[[None for _ in sample_dataset.examples]],
            accuracy=0.0,
        )
        optimizer = MockOptimizer(config_space, objectives)
        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=3,
            config=TraigentConfig(no_egress=True),
        )

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert result.stop_reason in {"max_trials_reached", "optimizer"}
        assert len(result.trials) == 3
        assert all(trial.status == TrialStatus.COMPLETED for trial in result.trials)
        assert result.best_score == 0.0

    def test_orchestrator_creation_with_none_params(
        self, mock_optimizer, mock_evaluator
    ):
        """Test creating orchestrator with None parameters."""
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=None,
            timeout=None,
        )

        assert orchestrator.max_trials is None
        assert orchestrator.timeout is None

    def test_orchestrator_creation_invalid_optimizer(self, mock_evaluator):
        """Test creating orchestrator with invalid optimizer."""
        with pytest.raises(TypeError):
            OptimizationOrchestrator(
                optimizer="not_an_optimizer", evaluator=mock_evaluator
            )

    def test_orchestrator_creation_invalid_evaluator(self, mock_optimizer):
        """Test creating orchestrator with invalid evaluator."""
        with pytest.raises(TypeError):
            OptimizationOrchestrator(
                optimizer=mock_optimizer, evaluator="not_an_evaluator"
            )

    def test_orchestrator_creation_negative_max_trials(
        self, mock_optimizer, mock_evaluator
    ):
        """Test creating orchestrator with negative max_trials."""
        with pytest.raises(ValueError):
            OptimizationOrchestrator(
                optimizer=mock_optimizer, evaluator=mock_evaluator, max_trials=-1
            )

    def test_orchestrator_creation_negative_timeout(
        self, mock_optimizer, mock_evaluator
    ):
        """Test creating orchestrator with negative timeout."""
        with pytest.raises(ValueError):
            OptimizationOrchestrator(
                optimizer=mock_optimizer, evaluator=mock_evaluator, timeout=-1.0
            )

    # Main Optimization Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)  # Add timeout to prevent hanging
    async def test_optimize_successful_workflow(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test successful optimization workflow."""
        # Configure optimizer to suggest 3 configs
        orchestrator.optimizer.set_max_suggestions(3)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Verify optimization completed successfully
        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 3
        assert result.best_config is not None
        assert result.best_metrics is not None
        assert len(result.trials) == 3

        # Verify all trials were evaluated
        assert orchestrator.evaluator.evaluation_count == 3
        assert len(orchestrator.optimizer.trial_results) == 3

        # Internal bookkeeping counters should reflect observed trials
        assert orchestrator._successful_trials == 3
        assert orchestrator._failed_trials == 0
        assert orchestrator.best_result is not None

        # Verify trial results are properly structured
        for trial_result in result.trials:
            assert trial_result.status == TrialStatus.COMPLETED
            assert trial_result.config is not None

    @pytest.mark.asyncio
    async def test_cloud_brain_completion_finalizes_completed_and_pruned_trials(
        self,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """Normal cloud-brain completion finalizes instead of failing suggestion."""
        optimizer = CloudBrainCompletingOptimizer(config_space, objectives)
        evaluator = PruningModeEvaluator()

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-cloud-complete"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=optimizer,
                evaluator=evaluator,
                max_trials=10,
                timeout=5.0,
            )
            orchestrator.backend_client = mock_client

            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert isinstance(result, OptimizationResult)
        assert result.status == OptimizationStatus.COMPLETED
        assert result.stop_reason == "max_trials_reached"
        assert [trial.status for trial in result.trials] == [
            TrialStatus.COMPLETED,
            TrialStatus.PRUNED,
        ]
        assert len(result.trials) == 2

    @pytest.mark.asyncio
    async def test_cloud_brain_suggestion_failure_still_raises(
        self,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
    ):
        """Transport or backend suggestion failures are not treated as completion."""
        optimizer = CloudBrainFailingOptimizer(config_space, objectives)
        evaluator = MockEvaluator()

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-cloud-failure"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=optimizer,
                evaluator=evaluator,
                max_trials=10,
                timeout=5.0,
            )
            orchestrator.backend_client = mock_client

            with pytest.raises(OptimizationError, match="transport failure"):
                await orchestrator.optimize(mock_function, sample_dataset)

    @pytest.mark.asyncio
    async def test_submission_completion_finalizes_cloud_result_with_pruned_trial(
        self,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
        monkeypatch,
    ):
        """Submission-time completion breaks the loop without local fallback."""
        monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
        monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
        optimizer = MockOptimizer(config_space, objectives)
        evaluator = PruningModeEvaluator()

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "test_session_123"
            mapping = MagicMock()
            mapping.experiment_id = "exp_submission_complete"
            mapping.experiment_run_id = "run_submission_complete"
            mock_client.get_session_mapping.return_value = mapping
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=optimizer,
                evaluator=evaluator,
                max_trials=5,
                timeout=5.0,
                default_config={"param1": 1, "mode": "prune"},
            )
            orchestrator.backend_client = mock_client
            orchestrator.traigent_config.execution_mode = "hybrid"
            orchestrator.traigent_config.result_source = "cloud_brain"
            orchestrator.traigent_config.fallback_reason = None
            orchestrator.traigent_config.no_egress = False
            orchestrator._workflow_trace_manager.submit_traces = AsyncMock()

            manager = orchestrator.backend_session_manager
            manager._backend_tracking_enabled = True
            manager._runtime_degraded = False
            manager._no_egress = False
            manager._acknowledged_trials.add(("test_session_123", "previous-trial"))
            manager.submit_trial = AsyncMock(
                return_value=BackendTrialSubmissionOutcome.complete("converged")
            )
            manager.update_weighted_scores = AsyncMock(return_value=0)
            manager.build_session_aggregation_payload = MagicMock(return_value=None)
            manager.finalize_session = MagicMock(
                return_value={"status": "completed", "metadata": {}}
            )

            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        manager.submit_trial.assert_awaited_once()
        manager.finalize_session.assert_called_once()
        assert result.stop_reason == "convergence"
        assert result.source == "cloud_brain"
        assert result.metadata["source"] == "cloud_brain"
        assert result.experiment_id == "exp_submission_complete"
        assert result.experiment_run_id == "run_submission_complete"
        assert result.cloud_url is not None
        assert "exp_submission_complete" in result.cloud_url
        assert len(result.trials) == 1
        assert result.trials[0].status == TrialStatus.PRUNED
        assert orchestrator.traigent_config.result_source == "cloud_brain"

    @pytest.mark.asyncio
    async def test_parallel_submission_completion_drains_batch_before_finalizing(
        self,
        config_space,
        objectives,
        mock_function,
        sample_dataset,
        monkeypatch,
    ):
        """Terminal completion in a parallel batch drains already-computed siblings."""
        monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
        monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
        optimizer = MockOptimizer(config_space, objectives)
        optimizer.set_max_suggestions(3)
        evaluator = MockEvaluator(metrics=["accuracy"])

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "parallel-session-complete"
            mapping = MagicMock()
            mapping.experiment_id = "exp_parallel_complete"
            mapping.experiment_run_id = "run_parallel_complete"
            mock_client.get_session_mapping.return_value = mapping
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=optimizer,
                evaluator=evaluator,
                max_trials=5,
                parallel_trials=3,
                timeout=5.0,
            )
            orchestrator.backend_client = mock_client
            orchestrator.traigent_config.execution_mode = "hybrid"
            orchestrator.traigent_config.result_source = "cloud_brain"
            orchestrator.traigent_config.fallback_reason = None
            orchestrator.traigent_config.no_egress = False
            orchestrator._workflow_trace_manager.submit_traces = AsyncMock()

            manager = orchestrator.backend_session_manager
            manager._backend_tracking_enabled = True
            manager._runtime_degraded = False
            manager._no_egress = False
            manager.submit_trial = AsyncMock(
                side_effect=[
                    True,
                    BackendTrialSubmissionOutcome.complete("converged"),
                ]
            )
            manager.update_weighted_scores = AsyncMock(return_value=0)
            manager.build_session_aggregation_payload = MagicMock(return_value=None)
            manager.finalize_session = MagicMock(
                return_value={"status": "completed", "metadata": {}}
            )

            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert result.stop_reason == "convergence"
        assert len(result.trials) == 3
        assert [trial.config["param1"] for trial in result.trials] == [0, 1, 2]
        assert [trial.trial_id for trial in orchestrator._trials] == [
            trial.trial_id for trial in result.trials
        ]
        assert manager.submit_trial.await_count == 2
        submitted_param_values = [
            call.kwargs["trial_result"].config["param1"]
            for call in manager.submit_trial.await_args_list
        ]
        assert submitted_param_values == [0, 1]
        manager.finalize_session.assert_called_once()

    @pytest.mark.asyncio
    async def test_parallel_result_processing_propagates_non_terminal_exception(
        self, orchestrator
    ):
        """Non-terminal processing errors still stop the batch immediately."""
        trial_results = [
            TrialResult(
                trial_id=f"trial-{index}",
                config={"param1": index},
                metrics={"accuracy": 0.5},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
            )
            for index in range(3)
        ]
        permitted_results = [
            PermittedTrialResult(
                result=trial_result,
                permit=Permit(id=index, amount=0.0, active=False),
            )
            for index, trial_result in enumerate(trial_results)
        ]
        handled_trial_ids: list[str] = []

        async def handle_result(**kwargs):
            handled_trial_ids.append(kwargs["trial_result"].trial_id)
            if len(handled_trial_ids) == 2:
                raise RuntimeError("non-terminal failure")
            return kwargs["current_trial_index"] + 1

        orchestrator._handle_trial_result = AsyncMock(side_effect=handle_result)

        with pytest.raises(RuntimeError, match="non-terminal failure"):
            await orchestrator._process_parallel_results(
                scheduled_configs=[trial.config for trial in trial_results],
                results=permitted_results,
                scheduled_optuna_ids=[None, None, None],
                session_id="session-123",
                trial_count=0,
            )

        assert handled_trial_ids == ["trial-0", "trial-1"]

    @pytest.mark.asyncio
    async def test_parallel_mixed_cancelled_and_exception_ids_are_contiguous(
        self, orchestrator
    ):
        """Synthetic IDs must use the batch start, not a changing trial count."""
        permitted_results = [
            PermittedTrialResult(None, Permit(id=1, amount=0.0, active=False)),
            PermittedTrialResult(
                RuntimeError("trial failed"), Permit(id=2, amount=0.0, active=False)
            ),
            PermittedTrialResult(None, Permit(id=3, amount=0.0, active=False)),
        ]
        handled_trial_ids: list[str] = []

        async def handle_result(**kwargs):
            handled_trial_ids.append(kwargs["trial_result"].trial_id)
            return kwargs["current_trial_index"] + 1

        orchestrator._handle_trial_result = AsyncMock(side_effect=handle_result)

        final_trial_count = await orchestrator._process_parallel_results(
            scheduled_configs=[{"value": 1}, {"value": 2}, {"value": 3}],
            results=permitted_results,
            scheduled_optuna_ids=[None, None, None],
            session_id="session-123",
            trial_count=7,
        )

        # #2943: permit-denied placeholders never started, so they are not
        # handled as attempts and do not advance the trial count; the failed
        # trial keeps its batch-anchored synthetic id.
        assert handled_trial_ids == ["trial_8"]
        assert final_trial_count == 8
        # Denied indexes are freed once the batch settles and their placeholder
        # ids cannot collide with a later real trial at the same index.
        dispatched = getattr(orchestrator, "_trial_complete_dispatched", set())
        assert 7 not in dispatched and 9 not in dispatched
        assert [t.trial_id for t in orchestrator._trials] == [
            "trial_7_not_started",
            "trial_9_not_started",
        ]

    @pytest.mark.asyncio
    async def test_scheduled_index_keys_the_completion_dispatch_2943(
        self, orchestrator
    ):
        """A trial after permit-denied items keeps the index it started under."""
        trial = TrialResult(
            trial_id="trial_9",
            config={"value": 2},
            metrics={"accuracy": 0.5},
            status=TrialStatus.COMPLETED,
            duration=0.0,
            timestamp=datetime.now(UTC),
        )
        new_count = await orchestrator._handle_trial_result(
            trial_result=trial,
            optimizer_config={"value": 2},
            current_trial_index=7,
            session_id=None,
            optuna_trial_id=None,
            log_on_success=False,
            scheduled_index=9,
        )
        assert new_count == 8
        assert 9 in orchestrator._trial_complete_dispatched
        assert 7 not in orchestrator._trial_complete_dispatched

    @pytest.mark.asyncio
    async def test_default_config_is_evaluated_first(
        self, mock_optimizer, mock_evaluator, mock_function, sample_dataset
    ):
        """Ensure default_config is used as the baseline trial."""
        default_config = {"param1": 99, "param2": "value_b"}
        mock_optimizer.set_max_suggestions(10)

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-default"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=3,
                timeout=5.0,
                default_config=default_config,
            )
            orchestrator.backend_client = mock_client

            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert len(result.trials) == 3
        assert result.trials[0].config == default_config
        assert len(mock_optimizer.suggested_configs) == 2

    @pytest.mark.asyncio
    async def test_seed_result_is_submitted_before_next_suggestion_1665(
        self, mock_optimizer, mock_evaluator, mock_function, sample_dataset
    ):
        """A seed's result goes through the ordinary trial-submission path, and
        is submitted before the optimizer is asked for the next suggestion."""
        seed = {"param1": 7, "param2": "value_b"}
        mock_optimizer.set_max_suggestions(10)
        events: list[tuple[str, Any]] = []
        original_suggest = mock_optimizer.suggest_next_trial

        def recording_suggest(history):
            events.append(("suggest", len(history)))
            return original_suggest(history)

        mock_optimizer.suggest_next_trial = recording_suggest

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-seed"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=3,
                timeout=5.0,
            )
            orchestrator.backend_client = mock_client
            orchestrator.set_seed_configs([seed])

            async def recording_submit(trial_result, *args, **kwargs):
                events.append(("submit", dict(trial_result.config)))
                return True

            orchestrator.backend_session_manager.submit_trial = AsyncMock(
                side_effect=recording_submit
            )
            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.trials[0].config == seed
        assert len(result.trials) == 3
        submits = [e for e in events if e[0] == "submit"]
        assert submits[0] == ("submit", seed)
        assert events.index(submits[0]) < events.index(
            next(e for e in events if e[0] == "suggest")
        )

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_unbounded_parallel_does_not_overflow(
        self,
        mock_evaluator,
        sample_dataset,
        mock_function,
        config_space,
        objectives,
    ):
        """Ensure infinite trial budgets with parallelism avoid OverflowError."""
        mock_optimizer = MockOptimizer(config_space, objectives)
        mock_optimizer.set_max_suggestions(2)

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-unbounded"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=None,
                timeout=30.0,
                parallel_trials=2,
            )
            orchestrator.backend_client = mock_client

            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 2
        assert mock_evaluator.evaluation_count == 2
        assert orchestrator._successful_trials == 2
        assert orchestrator._failed_trials == 0

    def test_zero_max_trials_rejected_at_construction(
        self,
        mock_optimizer,
        mock_evaluator,
    ):
        """max_trials=0 fails fast instead of creating an empty run."""
        with pytest.raises(ValueError, match="max_trials must be a positive integer"):
            OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=0,
                timeout=5.0,
            )

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_stops_when_sample_budget_reached(
        self,
        mock_evaluator,
        sample_dataset,
        mock_function,
        config_space,
        objectives,
    ):
        """Verify that max_total_examples halts optimization once exhausted."""
        mock_optimizer = MockOptimizer(config_space, objectives)
        mock_optimizer.set_max_suggestions(10)

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-sample-cap"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=10,
                max_total_examples=3,  # dataset has 2 examples per trial
                timeout=10.0,
            )
            orchestrator.backend_client = mock_client

            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert len(result.trials) == 2  # two trials -> 4 examples attempted
        assert orchestrator._stop_reason == "max_samples_reached"
        assert orchestrator._consumed_examples >= 3
        assert mock_evaluator.evaluation_count == 2

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_sample_budget_excludes_pruned_trials_when_requested(
        self,
        sample_dataset,
        mock_function,
        config_space,
        objectives,
    ):
        """Pruned trials should be ignored if samples_include_pruned=False."""

        class PruningEvaluator(MockEvaluator):
            def __init__(self):
                super().__init__()
                self._pruned_once = False

            async def evaluate(
                self,
                func: Callable,
                config: dict[str, Any],
                dataset: Dataset,
                *,
                sample_lease=None,
                progress_callback: Callable[[int, dict[str, Any]], Any] | None = None,
                **kwargs,
            ) -> EvaluationResult:
                if not self._pruned_once:
                    self._pruned_once = True
                    self.evaluation_count += 1
                    raise TrialPrunedError("pruned", step=1)
                return await super().evaluate(
                    func,
                    config,
                    dataset,
                    sample_lease=sample_lease,
                    progress_callback=progress_callback,
                    **kwargs,
                )

        pruned_evaluator = PruningEvaluator()
        mock_optimizer = MockOptimizer(config_space, objectives)
        mock_optimizer.set_max_suggestions(10)

        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "session-sample-cap-exclude"
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=pruned_evaluator,
                max_trials=10,
                max_total_examples=2,
                timeout=10.0,
                samples_include_pruned=False,
            )
            orchestrator.backend_client = mock_client

            result = await orchestrator.optimize(mock_function, sample_dataset)

        # First trial pruned, second trial successful, then budget reached.
        assert len(result.trials) == 2
        assert any(trial.status == TrialStatus.PRUNED for trial in result.trials)
        assert orchestrator._consumed_examples == 2
        assert orchestrator._stop_reason == "max_samples_reached"
        assert pruned_evaluator.evaluation_count == 2

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_with_max_trials_limit(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization stops at max_trials limit."""
        # Set max trials to 2, but optimizer can suggest more
        orchestrator.max_trials = 2
        orchestrator.optimizer.set_max_suggestions(10)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 2
        assert orchestrator.evaluator.evaluation_count == 2

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_with_timeout(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization stops due to timeout."""
        # Set short timeout and slow evaluation
        orchestrator.timeout = 0.5
        orchestrator.evaluator.set_evaluation_delay(0.3)
        orchestrator.optimizer.set_max_suggestions(10)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Should complete some trials but timeout before finishing all
        assert result.status in [
            OptimizationStatus.CANCELLED,
            OptimizationStatus.COMPLETED,
        ]
        assert len(result.trials) >= 1  # At least one trial should complete
        assert result.duration >= 0.5  # Should take at least timeout duration

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_keyboard_interrupt_returns_completed_partial_trials(
        self, mock_optimizer, mock_function, sample_dataset
    ):
        """Ctrl-C during a trial returns completed partial results."""

        class InterruptAfterOneCompletedTrialEvaluator(MockEvaluator):
            def __init__(self):
                super().__init__()
                self.calls = 0

            async def evaluate(self, *args, **kwargs) -> EvaluationResult:
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt
                return await super().evaluate(*args, **kwargs)

        evaluator = InterruptAfterOneCompletedTrialEvaluator()
        mock_optimizer.set_max_suggestions(5)
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=evaluator,
            max_trials=5,
            config=TraigentConfig.edge_analytics_mode(),
        )

        try:
            result = await orchestrator.optimize(mock_function, sample_dataset)
        except KeyboardInterrupt as exc:
            raise AssertionError(
                "KeyboardInterrupt should return a partial OptimizationResult"
            ) from exc

        assert isinstance(result, OptimizationResult)
        assert result.stop_reason == "user_cancelled"
        assert result.status == OptimizationStatus.CANCELLED
        assert len(result.trials) == 1
        assert result.trials[0].status == TrialStatus.COMPLETED
        assert result.trials[0].config["param1"] == 0
        assert evaluator.calls == 2
        assert evaluator.evaluation_count == 1

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_user_cancel_warns_with_counts_only_2666(
        self, mock_optimizer, mock_function, sample_dataset, caplog
    ):
        """A user cancel logs one clear partial-result warning (#2666)."""

        class InterruptAfterOneCompletedTrialEvaluator(MockEvaluator):
            def __init__(self):
                super().__init__()
                self.calls = 0

            async def evaluate(self, *args, **kwargs) -> EvaluationResult:
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt
                return await super().evaluate(*args, **kwargs)

        mock_optimizer.set_max_suggestions(5)
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=InterruptAfterOneCompletedTrialEvaluator(),
            max_trials=5,
            config=TraigentConfig.edge_analytics_mode(),
        )

        with caplog.at_level("WARNING"):
            result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.CANCELLED
        assert result.stop_reason == "user_cancelled"
        messages = [
            r.getMessage()
            for r in caplog.records
            if "cancelled by the user" in r.getMessage()
        ]
        assert len(messages) == 1
        assert "1 of 5 trials finished" in messages[0]
        assert "partial" in messages[0]

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_cancelled_error_returns_completed_partial_trials(
        self, mock_optimizer, mock_function, sample_dataset
    ):
        """asyncio task cancellation returns completed partial results."""

        class CancelDuringSecondTrialEvaluator(MockEvaluator):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.second_trial_started = asyncio.Event()

            async def evaluate(self, *args, **kwargs) -> EvaluationResult:
                self.calls += 1
                if self.calls > 1:
                    self.second_trial_started.set()
                    await asyncio.sleep(60)
                return await super().evaluate(*args, **kwargs)

        evaluator = CancelDuringSecondTrialEvaluator()
        mock_optimizer.set_max_suggestions(5)
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=evaluator,
            max_trials=5,
            config=TraigentConfig.edge_analytics_mode(),
        )

        task = asyncio.create_task(orchestrator.optimize(mock_function, sample_dataset))
        await asyncio.wait_for(evaluator.second_trial_started.wait(), timeout=1.0)
        task.cancel()

        try:
            result = await task
        except asyncio.CancelledError as exc:
            raise AssertionError(
                "CancelledError should return a partial OptimizationResult"
            ) from exc

        assert isinstance(result, OptimizationResult)
        assert result.stop_reason == "user_cancelled"
        assert result.status == OptimizationStatus.CANCELLED
        assert result.metadata["persistence_status"] == "skipped"
        assert len(result.trials) == 1
        assert result.trials[0].status == TrialStatus.COMPLETED
        assert result.trials[0].config["param1"] == 0
        assert evaluator.calls == 2
        assert evaluator.evaluation_count == 1

    def test_result_source_is_local_when_backend_degraded(self, orchestrator):
        """Issue #1265: when the backend becomes unreachable mid-run, the
        result is marked source='local_fallback' (top-level field and metadata) rather
        than appearing as a cloud-tracked run."""
        bsm = orchestrator.backend_session_manager
        orchestrator.traigent_config.execution_mode = "hybrid"
        bsm._backend_tracking_enabled = True
        # Simulate the mid-run outage signal raised inside _log_trial_to_backend.
        bsm._flag_backend_degraded("trial submission")

        result = orchestrator._create_optimization_result()

        assert result.source == "local_fallback"
        assert result.metadata["source"] == "local_fallback"

    def test_result_source_is_backend_when_tracking_healthy(
        self, orchestrator, monkeypatch
    ):
        """A healthy, cloud-tracked run is marked source='cloud_brain'."""
        monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
        monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
        bsm = orchestrator.backend_session_manager
        orchestrator.traigent_config.execution_mode = "hybrid"
        orchestrator.traigent_config.no_egress = False
        orchestrator.traigent_config.result_source = "cloud_brain"
        orchestrator.traigent_config.fallback_reason = None
        bsm._runtime_degraded = False
        bsm._no_egress = False
        bsm._backend_tracking_enabled = True
        bsm._acknowledged_trials.add(("session", "trial"))

        result = orchestrator._create_optimization_result()

        assert result.source == "cloud_brain"
        assert result.metadata["source"] == "cloud_brain"

    @pytest.mark.asyncio
    @pytest.mark.timeout(10)
    async def test_wall_clock_watchdog_stops_a_hung_trial(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Regression for #1266: a trial that hangs far past the timeout must
        not deadlock the run forever.

        The per-trial ``_should_stop`` timeout is only checked *between* trials,
        so a single trial whose evaluation never returns (here simulated by an
        evaluation delay an order of magnitude longer than the timeout) would
        otherwise run to completion (or hang forever) regardless of ``timeout``.
        The hard wall-clock watchdog must cancel the run shortly after the
        deadline and finalize with ``stop_reason == "timeout"``.
        """
        orchestrator.timeout = 0.5  # watchdog deadline = 0.5 + 1.0 grace = 1.5s
        # 30s "hang" — 20x the watchdog deadline. Without the watchdog the run
        # would block on this single trial well past the test's 10s timeout.
        orchestrator.evaluator.set_evaluation_delay(30.0)
        orchestrator.optimizer.set_max_suggestions(10)

        start = time.monotonic()
        result = await orchestrator.optimize(mock_function, sample_dataset)
        elapsed = time.monotonic() - start

        # The watchdog must have fired well before the 30s trial could finish.
        assert elapsed < 5.0, f"run took {elapsed:.1f}s — watchdog did not fire"
        assert orchestrator._stop_reason == "timeout"
        assert result.status == OptimizationStatus.CANCELLED

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_optimizer_suggests_no_configs(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization when optimizer suggests no configurations."""
        # Configure optimizer to suggest 0 configs
        orchestrator.optimizer.set_max_suggestions(0)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 0
        assert result.best_config is None
        assert result.best_metrics == {}
        assert result.best_score is None

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_optimizer_early_stop(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization when optimizer decides to stop early."""
        # Configure optimizer to stop after 2 suggestions
        orchestrator.optimizer.set_max_suggestions(2)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 2

    # Error Handling Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_evaluator_failure_single_trial(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test handling evaluator failure in single trial."""
        # Configure to fail on first evaluation
        orchestrator.evaluator.set_failure_mode(True)
        orchestrator.optimizer.set_max_suggestions(3)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # All trials should fail
        # #2477: a run where every trial failed is FAILED, not COMPLETED, and
        # carries the ALL_TRIALS_FAILED warning code (no exception is raised).
        assert result.status == OptimizationStatus.FAILED
        assert "ALL_TRIALS_FAILED" in (
            getattr(result, "warning_codes", None)
            or result.metadata.get("warning_codes", [])
        )
        assert len(result.trials) == 3  # All trials are recorded, even if failed
        assert result.best_config is None  # No successful config
        assert result.best_score is None

        # Check that failed trials are recorded
        failed_trials = [t for t in result.trials if t.status == TrialStatus.FAILED]
        assert len(failed_trials) == 3  # All 3 trials failed

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_evaluator_intermittent_failures(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test handling intermittent evaluator failures."""
        orchestrator.optimizer.set_max_suggestions(5)

        # Mock evaluator to fail on specific trials
        original_evaluate = orchestrator.evaluator.evaluate
        evaluation_count = 0

        async def failing_evaluate(func, config, dataset):
            nonlocal evaluation_count
            evaluation_count += 1
            if evaluation_count in [2, 4]:  # Fail on 2nd and 4th evaluations
                raise OptimizationError(f"Evaluation {evaluation_count} failed")
            return await original_evaluate(func, config, dataset)

        orchestrator.evaluator.evaluate = failing_evaluate

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Should have some successful and some failed trials
        successful_trials = [
            t for t in result.trials if t.status == TrialStatus.COMPLETED
        ]
        failed_trials = [t for t in result.trials if t.status == TrialStatus.FAILED]

        assert len(successful_trials) >= 1
        assert len(failed_trials) == 2
        assert result.best_config is not None  # Should find best from successful trials

    def test_create_optimization_result_ranking_summary_counts_failed_trials(
        self, orchestrator
    ):
        """Ranking summary should reflect all recorded trials, not successes only."""
        successful_trial = TrialResult(
            trial_id="trial_success",
            config={"param1": 1},
            metrics={"accuracy": 0.9},
            status=TrialStatus.COMPLETED,
            duration=0.1,
            timestamp=datetime.now(UTC),
            metadata={
                "comparability": {
                    "schema_version": "1.0",
                    "primary_objective": "accuracy",
                    "evaluation_mode": "evaluated",
                    "total_examples": 2,
                    "examples_with_primary_metric": 2,
                    "coverage_ratio": 1.0,
                    "derivation_path": "explicit",
                    "ranking_eligible": True,
                    "warning_codes": [],
                    "per_metric_coverage": {
                        "accuracy": {"present": 2, "total": 2, "ratio": 1.0}
                    },
                    "missing_example_ids": [],
                }
            },
        )
        failed_trial = TrialResult(
            trial_id="trial_failed",
            config={"param1": 2},
            metrics={},
            status=TrialStatus.FAILED,
            duration=0.1,
            timestamp=datetime.now(UTC),
            error_message="boom",
            metadata={},
        )
        orchestrator._trials = [successful_trial, failed_trial]
        orchestrator._status = OptimizationStatus.COMPLETED

        result = orchestrator._create_optimization_result()

        ranking = result.metadata["session_summary"]["ranking"]
        assert ranking["total_input_trials"] == 2
        assert ranking["total_successful_trials"] == 1
        assert ranking["non_successful_count"] == 1
        assert ranking["eligible_count"] == 1

    @pytest.mark.parametrize("stop_reason", ["execution_budget", "cost_limit"])
    def test_all_failed_wins_over_budget_stop_reason(self, orchestrator, stop_reason):
        """#2477: all trials failed + budget stop -> FAILED + ALL_TRIALS_FAILED."""
        orchestrator._trials = [
            TrialResult(
                trial_id=f"failed_{i}",
                config={"param1": i},
                metrics={},
                status=TrialStatus.FAILED,
                duration=0.1,
                timestamp=datetime.now(UTC),
                error_message="boom",
                metadata={},
            )
            for i in range(2)
        ]
        orchestrator._status = OptimizationStatus.COMPLETED
        orchestrator._stop_reason = stop_reason

        result = orchestrator._create_optimization_result()

        assert result.status == OptimizationStatus.FAILED
        assert "ALL_TRIALS_FAILED" in result.warning_codes
        assert orchestrator._stop_reason == stop_reason

    def test_create_optimization_result_success_rate_excludes_all_errored_trials(
        self, orchestrator
    ):
        """Regression #1183: 3 all-errored completed trials yield 5/8."""
        trials = [
            TrialResult(
                trial_id=f"ok_{i}",
                config={"param1": i},
                metrics={"accuracy": 1.0},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
                metadata={"successful_examples": 20, "examples_attempted": 20},
            )
            for i in range(5)
        ]
        trials.extend(
            TrialResult(
                trial_id=f"errored_{i}",
                config={"param1": i + 5},
                metrics={"accuracy": 0.0, "cost": 0.0},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
                metadata={"successful_examples": 0, "examples_attempted": 20},
            )
            for i in range(3)
        )
        orchestrator._trials = trials
        orchestrator._status = OptimizationStatus.COMPLETED

        result = orchestrator._create_optimization_result()

        assert result.convergence_info["successful_trials"] == 5
        assert result.convergence_info["success_rate"] == pytest.approx(5 / 8)

    def test_create_optimization_result_with_empty_objectives(self, orchestrator):
        """RED before the fix: objectives-free runs (a supported BaseOptimizer
        mode — weighted scoring disabled) hit an unguarded objectives[0] at
        the terminal selection and crashed with IndexError (#1108 review NB).
        The honest result is the selector's no-eligible shape."""
        orchestrator.optimizer.objectives = []
        orchestrator._trials = [
            TrialResult(
                trial_id="trial_no_obj",
                config={"param1": 1},
                metrics={"accuracy": 0.9},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
                metadata={},
            )
        ]
        orchestrator._status = OptimizationStatus.COMPLETED

        result = orchestrator._create_optimization_result()

        assert result.best_config == {}
        assert result.best_score is None
        summary = result.metadata["session_summary"]
        assert summary["reason_code"] == "NO_RANKING_ELIGIBLE_TRIALS"
        assert "no objectives declared" in summary["reason"]
        # the selector's full no-eligible shape, ranking summary included
        ranking = summary["ranking"]
        assert ranking["total_input_trials"] == 1
        assert ranking["total_successful_trials"] == 1
        assert ranking["eligible_count"] == 0
        assert ranking["excluded_count"] == 1

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_optimizer_exception(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test handling optimizer exceptions."""

        # Mock optimizer to throw exception
        def failing_suggest(history):
            raise OptimizationError("Optimizer failure")

        orchestrator.optimizer.suggest_next_trial = failing_suggest

        with pytest.raises(OptimizationError) as exc_info:
            await orchestrator.optimize(mock_function, sample_dataset)

        assert str(exc_info.value) == "Optimizer failure"

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_dataset_none(self, orchestrator, mock_function):
        """Test optimization with None dataset."""
        with pytest.raises(ValueError, match="Dataset cannot be None"):
            await orchestrator.optimize(mock_function, None)

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_empty_dataset(self, orchestrator, mock_function):
        """Test optimization with empty dataset."""
        from traigent.evaluators.base import Dataset

        empty_dataset = Dataset([], name="empty", description="Empty dataset")

        with pytest.raises(ValueError, match="Dataset cannot be empty"):
            await orchestrator.optimize(mock_function, empty_dataset)

    # Progress Tracking Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_progress_tracking_during_optimization(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test that progress is tracked correctly during optimization."""
        orchestrator.max_trials = 5
        orchestrator.optimizer.set_max_suggestions(5)

        # Track progress during optimization
        progress_values = []

        original_run_trial = orchestrator._trial_lifecycle.run_trial

        async def tracking_run_trial(*args, **kwargs):
            result = await original_run_trial(*args, **kwargs)
            progress_values.append(orchestrator.progress)
            return result

        orchestrator._trial_lifecycle.run_trial = tracking_run_trial

        await orchestrator.optimize(mock_function, sample_dataset)

        # Verify progress increased monotonically
        assert len(progress_values) == 5
        for i in range(1, len(progress_values)):
            assert progress_values[i] >= progress_values[i - 1]
        # Progress might be 0.8 (4/5) or 1.0 depending on when it's checked
        assert progress_values[-1] >= 0.8  # At least 80% complete
        # Check final progress after optimization
        assert orchestrator.progress == 1.0  # Should be 100% after completion

    def test_progress_calculation_edge_cases(self, orchestrator):
        """Test progress calculation edge cases."""
        from datetime import datetime

        # No max trials set and no trials executed
        orchestrator.max_trials = None
        orchestrator._trials = []
        assert orchestrator.progress == 0.0

        # Create some dummy trials
        for i in range(5):
            trial = TrialResult(
                trial_id=f"test_{i}",
                config={},
                metrics={},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(),
            )
            orchestrator._trials.append(trial)

        # No max trials set after trials executed (indeterminate progress)
        orchestrator.max_trials = None
        assert orchestrator.progress == 0.0

        # Zero max trials
        orchestrator.max_trials = 0
        orchestrator._trials = []
        assert orchestrator.progress == 1.0

        # More trials than max (shouldn't happen but test robustness)
        orchestrator.max_trials = 3
        orchestrator._trials = [trial] * 5  # 5 trials
        assert orchestrator.progress == 1.0

    # State Management Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimization_status_transitions(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test that optimization status transitions correctly."""
        # Initially not started
        assert orchestrator.status == OptimizationStatus.PENDING

        orchestrator.optimizer.set_max_suggestions(2)

        # Track status during optimization
        status_history = [orchestrator.status]

        original_run_trial = orchestrator._trial_lifecycle.run_trial

        async def tracking_run_trial(*args, **kwargs):
            if orchestrator.status not in status_history:
                status_history.append(orchestrator.status)
            return await original_run_trial(*args, **kwargs)

        orchestrator._trial_lifecycle.run_trial = tracking_run_trial

        await orchestrator.optimize(mock_function, sample_dataset)
        status_history.append(orchestrator.status)

        # Should transition: PENDING -> RUNNING -> COMPLETED
        assert OptimizationStatus.PENDING in status_history
        assert OptimizationStatus.RUNNING in status_history
        assert status_history[-1] == OptimizationStatus.COMPLETED

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_best_result_tracking(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test that best result is tracked correctly."""
        orchestrator.optimizer.set_max_suggestions(3)

        # Configure evaluator to return different metrics
        evaluation_count = 0
        original_evaluate = orchestrator.evaluator.evaluate

        async def varying_evaluate(func, config, dataset):
            nonlocal evaluation_count
            evaluation_count += 1

            # Return increasing accuracy values
            result = await original_evaluate(func, config, dataset)
            result.metrics["accuracy"] = 0.1 * evaluation_count  # 0.1, 0.2, 0.3
            return result

        orchestrator.evaluator.evaluate = varying_evaluate

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Best result should have highest accuracy (0.3)
        assert abs(result.best_metrics["accuracy"] - 0.3) < 1e-9
        assert abs(orchestrator.best_result.metrics["accuracy"] - 0.3) < 1e-9

    def test_best_result_tracking_minimization_objective(self, orchestrator):
        """Best result should use minimum for minimize-oriented objectives."""
        orchestrator.optimizer.objectives = ["latency"]
        orchestrator._best_trial_cached = None

        orchestrator._trials = [
            TrialResult(
                trial_id="t1",
                config={"param1": 1},
                metrics={"latency": 120.0},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
            ),
            TrialResult(
                trial_id="t2",
                config={"param1": 2},
                metrics={"latency": 80.0},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
            ),
            TrialResult(
                trial_id="t3",
                config={"param1": 3},
                metrics={"latency": 95.0},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=datetime.now(UTC),
            ),
        ]

        best = orchestrator.best_result
        assert best is not None
        assert best.trial_id == "t2"
        assert best.metrics["latency"] == 80.0

    # Timeout Handling Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_timeout_during_evaluation(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test timeout during long evaluation."""
        orchestrator.timeout = 0.2
        orchestrator.evaluator.set_evaluation_delay(0.5)  # Longer than timeout
        orchestrator.optimizer.set_max_suggestions(1)

        start_time = time.time()
        result = await orchestrator.optimize(mock_function, sample_dataset)
        duration = time.time() - start_time

        # Should timeout reasonably close to expected time
        assert (
            duration < 2.0
        )  # Lenient timeout check for CI environments with variable load
        assert result.status == OptimizationStatus.CANCELLED

    @pytest.mark.asyncio
    @pytest.mark.timeout(10)  # Generous timeout for CI
    async def test_timeout_precision(self, orchestrator, mock_function, sample_dataset):
        """Test that timeout is enforced with reasonable precision.

        Note: This test uses generous tolerances because CI environments have
        variable load that can cause timing inconsistencies. We primarily verify
        that the timeout mechanism works, not exact timing precision.
        """
        timeout_duration = 0.5  # Longer timeout for more reliable measurement
        orchestrator.timeout = timeout_duration
        orchestrator.evaluator.set_evaluation_delay(0.1)  # Short evaluation
        orchestrator.optimizer.set_max_suggestions(10)  # Many trials

        start_time = time.time()
        result = await orchestrator.optimize(mock_function, sample_dataset)
        actual_duration = time.time() - start_time

        # Should timeout within reasonable bounds (generous tolerance for CI)
        # The key assertion is that we stopped reasonably close to timeout,
        # not that we hit it exactly
        timeout_message = f"Timeout took too long: {actual_duration:.2f}s (expected ~{timeout_duration}s)"
        too_fast_message = f"Finished too quickly: {actual_duration:.2f}s (expected ~{timeout_duration}s)"
        assert actual_duration < timeout_duration + 1.0, timeout_message
        assert actual_duration >= timeout_duration * 0.5, too_fast_message
        assert result.status == OptimizationStatus.CANCELLED

    # Performance Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(10)  # Longer timeout for performance test
    async def test_optimization_memory_efficiency(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test that optimization doesn't leak memory with many trials."""
        import gc
        import os

        import psutil

        # Get initial memory usage
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss

        # Run optimization with many trials
        orchestrator.max_trials = 50
        orchestrator.optimizer.set_max_suggestions(50)
        orchestrator.evaluator.set_evaluation_delay(0.01)  # Fast evaluation
        orchestrator.cost_enforcer.config.fallback_trial_limit = 50

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Force garbage collection
        gc.collect()

        # Check memory usage after optimization
        final_memory = process.memory_info().rss
        memory_increase = final_memory - initial_memory

        # Memory increase should be reasonable (< 50MB for 50 trials)
        assert memory_increase < 50 * 1024 * 1024
        assert len(result.trials) == 50

    @pytest.mark.asyncio
    @pytest.mark.timeout(10)  # Longer timeout for concurrent test
    async def test_concurrent_optimization_safety(
        self, config_space, objectives, sample_dataset
    ):
        """Test that multiple optimizations can run concurrently safely."""
        # Create multiple orchestrators with mocked backend
        orchestrators = []
        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            # Setup mock backend client factory - each orchestrator gets its own mock
            def create_mock_client(*args, **kwargs):
                mock_client = MagicMock()
                # Each orchestrator gets a unique session ID to ensure unique trial IDs
                unique_session_id = f"test_session_{uuid.uuid4().hex[:8]}"
                mock_client.create_session.return_value = unique_session_id
                mock_client.submit_result.return_value = True
                return mock_client

            # Make the mock backend return a new client instance each time
            mock_backend.side_effect = create_mock_client

            for _i in range(3):
                optimizer = MockOptimizer(config_space, objectives)
                optimizer.set_max_suggestions(5)
                evaluator = MockEvaluator()
                evaluator.set_evaluation_delay(0.05)

                orchestrator = OptimizationOrchestrator(
                    optimizer=optimizer, evaluator=evaluator, max_trials=5
                )
                # Each orchestrator gets its own unique mock client
                # No need to manually set backend_client since it's created in __init__
                orchestrators.append(orchestrator)

        # Run optimizations concurrently
        # Create a mock function for each orchestrator to use
        async def mock_func(input_data: dict[str, Any], **config) -> Any:
            return input_data.get("query", "default")

        tasks = [orch.optimize(mock_func, sample_dataset) for orch in orchestrators]
        results = await asyncio.gather(*tasks)

        # All should complete successfully
        for result in results:
            assert result.status == OptimizationStatus.COMPLETED
            assert len(result.trials) == 5

        # Results should be independent (different trial IDs)
        all_trial_ids = set()
        for result in results:
            for trial in result.trials:
                assert trial.trial_id not in all_trial_ids
                all_trial_ids.add(trial.trial_id)

    # Edge Cases and Boundary Conditions

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimization_with_zero_timeout(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization with zero timeout."""
        orchestrator.timeout = 0.0

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Should timeout immediately
        assert result.status == OptimizationStatus.CANCELLED
        assert len(result.trials) == 0

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimization_very_large_max_trials(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization with very large max_trials."""
        orchestrator.max_trials = 1000000
        orchestrator.optimizer.set_max_suggestions(2)  # But optimizer stops early

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Should complete when optimizer finishes, not max_trials
        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 2

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimization_single_trial(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test optimization with exactly one trial."""
        orchestrator.max_trials = 1
        orchestrator.optimizer.set_max_suggestions(1)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 1
        assert result.best_config is not None
        assert len(result.trials) == 1

    # Integration Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_orchestrator_optimizer_integration(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test integration between orchestrator and optimizer."""
        orchestrator.optimizer.set_max_suggestions(3)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Verify optimizer was called correctly
        assert len(orchestrator.optimizer.suggested_configs) == 3
        assert len(orchestrator.optimizer.trial_results) == 3

        # Verify all suggested configs were evaluated
        suggested_configs = {
            str(config) for config in orchestrator.optimizer.suggested_configs
        }
        evaluated_configs = {str(trial.config) for trial in result.trials}
        assert suggested_configs == evaluated_configs

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_orchestrator_evaluator_integration(
        self, orchestrator, mock_function, sample_dataset
    ):
        """Test integration between orchestrator and evaluator."""
        orchestrator.optimizer.set_max_suggestions(2)

        result = await orchestrator.optimize(mock_function, sample_dataset)

        # Verify evaluator was called for each suggested config
        assert orchestrator.evaluator.evaluation_count == 2

        # Verify all evaluations received correct dataset
        for trial in result.trials:
            assert trial.status == TrialStatus.COMPLETED
            assert "accuracy" in trial.metrics
            assert "latency" in trial.metrics

    @pytest.mark.asyncio
    @pytest.mark.timeout(10)  # Longer timeout for end-to-end test
    async def test_end_to_end_optimization_workflow(
        self, config_space, objectives, mock_function, sample_dataset
    ):
        """Test complete end-to-end optimization workflow."""
        # Create fresh instances for integration test
        optimizer = MockOptimizer(config_space, objectives)
        optimizer.set_max_suggestions(5)

        evaluator = MockEvaluator()
        evaluator.set_metrics({"accuracy": 0.8, "f1_score": 0.75, "precision": 0.85})

        # Mock the backend to prevent connection issues
        with patch(
            "traigent.cloud.backend_client.BackendIntegratedClient"
        ) as mock_backend:
            mock_client = MagicMock()
            mock_client.create_session.return_value = "test_session"
            mock_client.submit_result.return_value = True
            mock_backend.return_value = mock_client

            orchestrator = OptimizationOrchestrator(
                optimizer=optimizer, evaluator=evaluator, max_trials=5, timeout=10.0
            )
            orchestrator.backend_client = mock_client

            # Run full optimization
            result = await orchestrator.optimize(mock_function, sample_dataset)

        # Comprehensive verification
        assert result.status == OptimizationStatus.COMPLETED
        assert len(result.trials) == 5
        assert result.duration > 0
        assert result.best_config is not None
        assert result.best_metrics is not None
        assert len(result.trials) == 5

        # Verify result structure
        assert "accuracy" in result.best_metrics
        assert "f1_score" in result.best_metrics
        assert "precision" in result.best_metrics

        # Verify all trials are properly formed
        for i, trial in enumerate(result.trials):
            assert trial.trial_id is not None
            assert trial.config is not None
            assert trial.metrics is not None
            assert trial.status == TrialStatus.COMPLETED
            assert trial.duration > 0
            assert trial.error_message is None

            # Verify config matches what optimizer suggested
            assert trial.config == optimizer.suggested_configs[i]

    # File Versioning and Logger V2 Tests

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_initialization_with_versioned_logger(
        self, mock_optimizer, mock_evaluator, objective_schema
    ):
        """Test orchestrator initialization with versioned logger."""
        config = TraigentConfig(execution_mode="local")

        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=10,
            config=config,
            objective_schema=objective_schema,
            use_versioned_logger=True,
            file_version="2",
        )

        assert orchestrator.use_versioned_logger is True
        assert orchestrator.file_version == "2"
        assert orchestrator._logger_v2 is None  # Not initialized yet

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_initialization_with_legacy_logger(
        self, mock_optimizer, mock_evaluator
    ):
        """Test orchestrator initialization with legacy logger."""
        config = TraigentConfig(execution_mode="local")

        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=10,
            config=config,
            use_versioned_logger=False,
        )

        assert orchestrator.use_versioned_logger is False
        assert orchestrator._logger_v2 is None

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_with_legacy_logger(
        self,
        monkeypatch,
        mock_optimizer,
        mock_evaluator,
        sample_dataset,
        objective_schema,
    ):
        """Test optimization with unified legacy logger."""
        import tempfile

        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
        monkeypatch.setenv("TRAIGENT_OFFLINE", "false")

        with tempfile.TemporaryDirectory() as tmpdir:
            config = TraigentConfig(execution_mode="local", local_storage_path=tmpdir)

            orchestrator = OptimizationOrchestrator(
                optimizer=mock_optimizer,
                evaluator=mock_evaluator,
                max_trials=2,
                timeout=10.0,
                config=config,
                objective_schema=objective_schema,
                use_versioned_logger=False,
            )

            # Mock backend client to provide session ID
            with patch.object(orchestrator, "backend_client") as mock_backend:
                mock_backend.create_session.return_value = "test_session_123"
                mock_backend.submit_result.return_value = True

                # Configure optimizer
                orchestrator.optimizer.set_max_suggestions(2)

                # Run optimization
                async def test_func(input_data, **config):
                    return input_data.get("query", "response")

                await orchestrator.optimize(
                    func=test_func,
                    dataset=sample_dataset,
                    function_name="test_function",
                )

                # Check legacy logger was initialized
                assert orchestrator._logger is not None
                run_path = orchestrator._logger.run_path
                file_manager = FileVersionManager(version="2")
                legacy_manager = FileVersionManager(use_legacy=True)

                def _has_file(subdir: str, file_type: str) -> bool:
                    candidates = [
                        run_path / subdir / file_manager.get_filename(file_type),
                        run_path / subdir / legacy_manager.get_filename(file_type),
                    ]
                    return any(path.exists() for path in candidates)

                assert _has_file("meta", "session")
                assert _has_file("meta", "config")

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_log_trial_with_legacy_logger(
        self, mock_optimizer, mock_evaluator, objective_schema
    ):
        """Test logging trial with legacy logger."""
        config = TraigentConfig(execution_mode="local")

        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            config=config,
            objective_schema=objective_schema,
            use_versioned_logger=False,
        )

        # Create mock legacy logger
        orchestrator._logger = MagicMock()

        # Create trial result
        trial_result = TrialResult(
            trial_id="trial_001",
            config={"model": "gpt-4"},
            metrics={"accuracy": 0.9},
            status=TrialStatus.COMPLETED,
            duration=5.0,
            timestamp=None,
        )

        # Log trial
        orchestrator._log_trial(trial_result)

        # Check legacy logger was called
        orchestrator._logger.log_trial_result.assert_called_once_with(trial_result)

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_log_checkpoint_with_legacy_logger(
        self, mock_optimizer, mock_evaluator
    ):
        """Test logging checkpoint with legacy logger."""
        config = TraigentConfig(execution_mode="local")

        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            config=config,
            use_versioned_logger=False,
        )

        # Create mock legacy logger with save_checkpoint method
        orchestrator._logger = MagicMock()
        orchestrator._logger.save_checkpoint = MagicMock()

        # Log checkpoint with correct parameters for legacy logger
        optimizer_state = {"iteration": 5, "best_score": 0.85}
        trials_history = []
        orchestrator._log_checkpoint(
            optimizer_state, trials_history=trials_history, trial_count=5
        )

        # Check legacy logger was called with correct parameters
        orchestrator._logger.save_checkpoint.assert_called_once_with(
            optimizer_state=optimizer_state,
            trials_history=trials_history,
            trial_count=5,
        )

    def test_file_versioning_integration(self):
        """Test that file versioning creates expected files."""
        import tempfile
        from pathlib import Path

        from traigent.utils.optimization_logger import OptimizationLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_dir = Path(tmpdir)

            # Create logger
            logger = OptimizationLogger(
                experiment_name="test_exp",
                session_id="test_123",
                execution_mode="local",
                base_path=temp_dir,
                buffer_size=1,
            )

            # Log some data
            logger.log_session_start(
                {"test": "config"}, objectives=["accuracy"], algorithm="test"
            )

            # Check versioned files exist
            run_path = logger.run_path
            file_manager = FileVersionManager(version="2")
            assert (run_path / "meta" / file_manager.get_filename("session")).exists()
            assert (run_path / "meta" / file_manager.get_filename("config")).exists()

            # Check version info exists
            # No version info in legacy logger

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_optimize_with_objective_schema(
        self, mock_optimizer, mock_evaluator, sample_dataset, objective_schema
    ):
        """Test optimization with objective schema."""
        config = TraigentConfig(execution_mode="local")

        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=2,
            config=config,
            objective_schema=objective_schema,
            use_versioned_logger=True,
        )

        # Mock backend
        with patch.object(orchestrator, "backend_client") as mock_backend:
            mock_backend.create_session.return_value = "test_session_123"
            mock_backend.submit_result.return_value = True

            orchestrator.optimizer.set_max_suggestions(2)

            async def test_func(input_data, **config):
                return input_data.get("query", "response")

            result = await orchestrator.optimize(
                func=test_func,
                dataset=sample_dataset,
                function_name="test_function",
            )

            # Verify objective schema is used
            assert orchestrator.objective_schema == objective_schema
            assert result.status == OptimizationStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_plateau_stop_triggers_early(self, sample_dataset):
        """Optimization stops when improvements plateau for configured window."""

        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(20)

        # Force optimizer to keep suggesting the same configuration
        constant_config = {"param1": 0, "param2": "value_0"}

        def constant_suggest(_history):
            return constant_config.copy()

        optimizer.suggest_next_trial = constant_suggest  # type: ignore[assignment]

        class ConstantEvaluator(BaseEvaluator):
            async def evaluate(
                self,
                func,
                config,
                dataset,
                *,
                sample_lease=None,
                progress_callback=None,
            ) -> EvaluationResult:
                allowed = 0
                for idx, _example in enumerate(dataset.examples):
                    if sample_lease and not sample_lease.try_take(1):
                        break
                    allowed += 1
                    if progress_callback is not None:
                        progress_callback(
                            idx,
                            {
                                "success": True,
                                "metrics": {"accuracy": 0.6},
                                "output": "stub",
                            },
                        )

                metrics = {"accuracy": 0.6, "examples_attempted": allowed}

                result = EvaluationResult(
                    config=config,
                    example_results=[],
                    aggregated_metrics=metrics,
                    total_examples=allowed,
                    successful_examples=allowed,
                    duration=0.01,
                    metrics=metrics,
                )
                result.sample_budget_exhausted = bool(sample_lease) and allowed < len(
                    dataset.examples
                )
                result.examples_consumed = allowed
                return result

        evaluator = ConstantEvaluator(metrics=["accuracy"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=20,
            config=TraigentConfig.edge_analytics_mode(),
            objectives=["accuracy"],
            plateau_window=3,
            plateau_epsilon=0.0,
        )

        result = await orchestrator.optimize(lambda _: "stub", sample_dataset)

        assert orchestrator._stop_reason == "plateau"
        assert result.stop_reason == "plateau"  # Verify public API
        assert len(result.trials) <= 4

    @pytest.mark.asyncio
    async def test_metric_limit_stop_condition(self, sample_dataset):
        """Metric limit halts optimization once the named metric is reached."""

        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["total_cost"])
        optimizer.set_max_suggestions(20)

        class FixedCostEvaluator(BaseEvaluator):
            async def evaluate(
                self,
                func,
                config,
                dataset,
                *,
                sample_lease=None,
                progress_callback=None,
            ) -> EvaluationResult:
                allowed = 0
                for idx, _example in enumerate(dataset.examples):
                    if sample_lease and not sample_lease.try_take(1):
                        break
                    allowed += 1
                    if progress_callback is not None:
                        progress_callback(
                            idx,
                            {
                                "success": True,
                                "metrics": {"total_cost": 0.06},
                                "output": "ok",
                            },
                        )

                metrics = {"total_cost": 0.06, "examples_attempted": allowed}
                result = EvaluationResult(
                    config=config,
                    example_results=[],
                    aggregated_metrics=metrics,
                    total_examples=allowed,
                    successful_examples=allowed,
                    duration=0.01,
                    metrics=metrics,
                )
                result.sample_budget_exhausted = bool(sample_lease) and allowed < len(
                    dataset.examples
                )
                result.examples_consumed = allowed
                return result

        evaluator = FixedCostEvaluator(metrics=["total_cost"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=20,
            config=TraigentConfig.edge_analytics_mode(),
            objectives=["total_cost"],
            metric_limit=0.15,
            metric_name="total_cost",
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert orchestrator._stop_reason == "metric_limit"
        total_cost = sum(tr.metrics.get("total_cost", 0.0) for tr in result.trials)
        assert total_cost >= 0.15
        assert len(result.trials) <= 4

    def test_abandon_optuna_trial_prunes_when_supported(self, orchestrator):
        orchestrator.optimizer.report_trial_pruned = MagicMock()

        orchestrator._abandon_optuna_trial(123, reason="trial_skipped_for_test")

        orchestrator.optimizer.report_trial_pruned.assert_called_once_with(123, 0)

    def test_abandon_optuna_trial_logs_to_trials_list(self, orchestrator):
        """Verify abandoned Optuna trials are recorded in the trials list."""
        orchestrator.optimizer.report_trial_pruned = MagicMock()
        initial_count = len(orchestrator._trials)

        orchestrator._abandon_optuna_trial(
            456, reason="budget_exhausted", pruned_step=3
        )

        # Trial should be appended to the list
        assert len(orchestrator._trials) == initial_count + 1
        abandoned_trial = orchestrator._trials[-1]
        assert abandoned_trial.trial_id == "optuna_456"
        assert abandoned_trial.status == TrialStatus.PRUNED
        assert abandoned_trial.error_message == "budget_exhausted"
        assert abandoned_trial.metadata["pruned_step"] == 3
        assert abandoned_trial.metadata["stop_reason"] == "budget_exhausted"

    def test_abandon_optuna_trial_includes_config_when_provided(self, orchestrator):
        """Verify abandoned trials include the config when provided."""
        orchestrator.optimizer.report_trial_pruned = MagicMock()
        test_config = {"model": "gpt-4", "temperature": 0.7}

        orchestrator._abandon_optuna_trial(
            789,
            reason="cache_policy_skip",
            config=test_config,
            status=TrialStatus.PRUNED,
        )

        abandoned_trial = orchestrator._trials[-1]
        assert abandoned_trial.config == test_config
        assert abandoned_trial.config["model"] == "gpt-4"
        assert abandoned_trial.metadata["abandoned"] is True

    def test_abandon_optuna_trial_does_not_count_toward_max_trials(self, orchestrator):
        """Verify abandoned trials don't trigger max_trials stop condition."""
        from traigent.core.stop_conditions import MaxTrialsStopCondition

        orchestrator.optimizer.report_trial_pruned = MagicMock()
        stop_condition = MaxTrialsStopCondition(max_trials=3)

        # Add 2 completed trials
        for i in range(2):
            trial = TrialResult(
                trial_id=f"completed_{i}",
                config={},
                metrics={},
                status=TrialStatus.COMPLETED,
                duration=0.1,
                timestamp=None,
            )
            orchestrator._trials.append(trial)

        # Add 5 abandoned/pruned trials - these should NOT count
        for i in range(5):
            orchestrator._abandon_optuna_trial(
                i, reason="cache_policy_skip", status=TrialStatus.PRUNED
            )

        # Should NOT stop because only 2 executed trials (< 3 max_trials)
        assert not stop_condition.should_stop(orchestrator._trials)

        # Add one more completed trial (now 3 total)
        trial = TrialResult(
            trial_id="completed_2",
            config={},
            metrics={},
            status=TrialStatus.COMPLETED,
            duration=0.1,
            timestamp=None,
        )
        orchestrator._trials.append(trial)

        # NOW should stop because 3 executed trials == max_trials
        assert stop_condition.should_stop(orchestrator._trials)

    def test_pruned_trial_counts_toward_max_trials(self, orchestrator):
        """Verify executed pruned trials count toward max_trials."""
        from traigent.core.stop_conditions import MaxTrialsStopCondition

        stop_condition = MaxTrialsStopCondition(max_trials=2)

        pruned_trial = TrialResult(
            trial_id="pruned_0",
            config={},
            metrics={},
            status=TrialStatus.PRUNED,
            duration=0.1,
            timestamp=None,
            metadata={"pruned": True},
        )
        orchestrator._trials.append(pruned_trial)

        assert not stop_condition.should_stop(orchestrator._trials)

        completed_trial = TrialResult(
            trial_id="completed_0",
            config={},
            metrics={},
            status=TrialStatus.COMPLETED,
            duration=0.1,
            timestamp=None,
        )
        orchestrator._trials.append(completed_trial)

        assert stop_condition.should_stop(orchestrator._trials)

    @pytest.mark.asyncio
    async def test_pruned_trial_submits_to_backend(self, orchestrator):
        """Verify pruned trials are submitted to the backend session manager."""
        orchestrator.backend_session_manager.submit_trial = AsyncMock(return_value=True)

        trial_result = TrialResult(
            trial_id="trial_pruned_0",
            config={"temperature": 0.5},
            metrics={"accuracy": 0.5},
            status=TrialStatus.PRUNED,
            duration=0.1,
            timestamp=None,
            metadata={"pruned": True},
        )

        await orchestrator._handle_trial_result(
            trial_result=trial_result,
            optimizer_config=trial_result.config,
            current_trial_index=0,
            session_id="session-123",
            optuna_trial_id=None,
            log_on_success=False,
        )

        orchestrator.backend_session_manager.submit_trial.assert_awaited_once_with(
            trial_result=trial_result,
            session_id="session-123",
            dataset_name="dataset",  # default value from orchestrator
        )

    @pytest.mark.asyncio
    async def test_backend_trial_rebind_updates_collected_workflow_spans(
        self, orchestrator
    ):
        """Collected spans must use the backend trial id after submission rebinds it."""
        span = MagicMock()
        span.configuration_run_id = "client-trial-1"
        orchestrator._workflow_trace_manager._collected_spans = [span]

        async def submit_trial_rebinding_id(**kwargs):
            kwargs["trial_result"].trial_id = "backend-trial-1"
            return True

        orchestrator.backend_session_manager.submit_trial = AsyncMock(
            side_effect=submit_trial_rebinding_id
        )

        trial_result = TrialResult(
            trial_id="client-trial-1",
            config={"temperature": 0.5},
            metrics={"accuracy": 0.5},
            status=TrialStatus.COMPLETED,
            duration=0.1,
            timestamp=None,
        )

        await orchestrator._handle_trial_result(
            trial_result=trial_result,
            optimizer_config=trial_result.config,
            current_trial_index=0,
            session_id="session-123",
            optuna_trial_id=None,
            log_on_success=False,
        )

        assert trial_result.trial_id == "backend-trial-1"
        assert span.configuration_run_id == "backend-trial-1"

    @pytest.mark.asyncio
    async def test_cancelled_no_cost_trial_still_debits_budget(self, orchestrator):
        """Finding #5 (#1980): a CANCELLED trial with NO observable cost must still
        debit the shared ExecutionBudget — its examples and the trial itself count
        (cost=None -> untracked=True), matching the success/failed path. Before the
        fix the debit sat inside ``if trial_cost is not None:`` so such a trial
        debited neither examples nor a trial (and ``untracked`` was dead)."""
        budget = ExecutionBudget(max_examples=100)
        orchestrator.execution_budget = budget

        cancelled_trial = TrialResult(
            trial_id="cancelled_no_cost",
            config={"temperature": 0.5},
            metrics={"examples_attempted": 3},  # examples but NO cost metric
            status=TrialStatus.CANCELLED,
            duration=0.1,
            timestamp=None,
        )

        await orchestrator._handle_trial_result(
            trial_result=cancelled_trial,
            optimizer_config=cancelled_trial.config,
            current_trial_index=0,
            session_id=None,
            optuna_trial_id=None,
            log_on_success=False,
            submit_to_backend=False,
        )

        snap = budget.snapshot()
        assert snap.trials == 1  # the trial itself debited
        assert snap.consumed_examples == 3  # its examples debited
        assert snap.untracked_trials == 1  # cost was None -> counted untracked
        assert snap.cost_tracking != "complete"


class TestStopReasonInResult:
    """Tests for stop_reason field in OptimizationResult."""

    @pytest.fixture
    def sample_dataset(self):
        """Create sample dataset."""
        examples = [
            EvaluationExample({"query": "Hello"}, "Hi there!"),
            EvaluationExample({"query": "Goodbye"}, "See you later!"),
        ]
        return Dataset(examples, name="test_dataset", description="Test dataset")

    @pytest.mark.asyncio
    async def test_stop_reason_max_trials_reached(self, sample_dataset):
        """stop_reason is 'max_trials_reached' when max_trials limit hit."""
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(10)  # More than max_trials

        evaluator = MockEvaluator(metrics=["accuracy"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=3,  # Limit to 3 trials
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "max_trials_reached"
        assert len(result.trials) == 3

    @pytest.mark.asyncio
    async def test_stop_reason_timeout(self, sample_dataset):
        """stop_reason is 'timeout' when timeout is reached."""
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(100)

        evaluator = MockEvaluator(metrics=["accuracy"])
        evaluator.set_evaluation_delay(0.3)  # Slow evaluation

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=100,
            timeout=0.5,  # Short timeout
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "timeout"

    @pytest.mark.asyncio
    async def test_stop_reason_timeout_parallel(self, sample_dataset, monkeypatch):
        """Parallel timeout is checked between batches and reports timeout.

        The orchestrator's wall clock is replaced by a fake clock that only
        moves when an evaluation runs. Real setup time (cold lazy imports of
        the session/cost stack) therefore cannot consume the 0.05s budget before
        the first batch, and the first batch always completes before the
        between-batch timeout check fires.
        """
        import traigent.core.orchestrator as orchestrator_module

        parallel_trials = 3
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(100)

        evaluator = MockEvaluator(metrics=["accuracy"])
        evaluator.set_evaluation_delay(0.08)

        # Fake wall clock. Start well above zero: _start_time == 0.0 is falsy
        # and would disable the timeout check.
        clock = {"now": 1000.0}
        real_time = time

        class _FakeClockTime:
            @staticmethod
            def time() -> float:
                return clock["now"]

            def __getattr__(self, name: str) -> Any:
                return getattr(real_time, name)

        monkeypatch.setattr(orchestrator_module, "time", _FakeClockTime())

        # Each evaluation advances the fake clock by its configured delay, so
        # after the first batch elapsed >= timeout (0.05s) deterministically.
        original_evaluate = evaluator.evaluate

        async def evaluate_on_fake_clock(*args: Any, **kwargs: Any) -> Any:
            clock["now"] += 0.08
            return await original_evaluate(*args, **kwargs)

        evaluator.evaluate = evaluate_on_fake_clock

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=100,
            parallel_trials=parallel_trials,
            timeout=0.05,
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "timeout"
        assert orchestrator._stop_reason == "timeout"
        assert 1 <= len(result.trials) <= parallel_trials

    @pytest.mark.asyncio
    async def test_stop_reason_max_samples_reached(self, sample_dataset):
        """stop_reason is 'max_samples_reached' when sample budget is reached."""
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["accuracy"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            max_total_examples=3,
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "max_samples_reached"
        assert orchestrator._stop_reason == "max_samples_reached"
        assert len(result.trials) == 2

    @pytest.mark.asyncio
    async def test_stop_reason_metric_limit(self, sample_dataset):
        """stop_reason is 'metric_limit' when cumulative metric limit is reached."""
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["total_cost"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["total_cost"])
        evaluator.set_metrics({"total_cost": 0.06, "accuracy": 0.5})

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            metric_limit=0.15,
            metric_name="total_cost",
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "metric_limit"
        assert orchestrator._stop_reason == "metric_limit"
        assert len(result.trials) == 3

    @pytest.mark.asyncio
    async def test_metric_limit_parallel_overshoot_is_bounded(self, sample_dataset):
        """Parallel metric_limit is post-batch and may overshoot by one batch."""
        metric_limit = 0.10
        metric_per_trial = 0.06
        parallel_trials = 3

        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["total_cost"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["total_cost"])
        evaluator.set_metrics({"total_cost": metric_per_trial, "accuracy": 0.5})

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            parallel_trials=parallel_trials,
            metric_limit=metric_limit,
            metric_name="total_cost",
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        sequential_threshold_trials = math.ceil(metric_limit / metric_per_trial)
        max_after_batch = sequential_threshold_trials + parallel_trials - 1
        total_metric = sum(
            trial.metrics.get("total_cost", 0.0) for trial in result.trials
        )

        assert result.stop_reason == "metric_limit"
        assert orchestrator._stop_reason == "metric_limit"
        assert total_metric >= metric_limit
        assert sequential_threshold_trials <= len(result.trials) <= max_after_batch

    @pytest.mark.asyncio
    async def test_stop_reason_plateau_parallel(self, sample_dataset):
        """Parallel plateau is post-batch and reports the public stop reason."""
        plateau_window = 3
        parallel_trials = 3

        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(20)

        class ConstantEvaluator(BaseEvaluator):
            async def evaluate(
                self,
                func,
                config,
                dataset,
                *,
                sample_lease=None,
                progress_callback=None,
            ) -> EvaluationResult:
                allowed = 0
                for idx, _example in enumerate(dataset.examples):
                    if sample_lease and not sample_lease.try_take(1):
                        break
                    allowed += 1
                    if progress_callback is not None:
                        progress_callback(
                            idx,
                            {
                                "success": True,
                                "metrics": {"accuracy": 0.6},
                                "output": "stub",
                            },
                        )

                metrics = {"accuracy": 0.6, "examples_attempted": allowed}
                result = EvaluationResult(
                    config=config,
                    example_results=[],
                    aggregated_metrics=metrics,
                    total_examples=allowed,
                    successful_examples=allowed,
                    duration=0.01,
                    metrics=metrics,
                )
                result.sample_budget_exhausted = bool(sample_lease) and allowed < len(
                    dataset.examples
                )
                result.examples_consumed = allowed
                return result

        evaluator = ConstantEvaluator(metrics=["accuracy"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=20,
            parallel_trials=parallel_trials,
            config=TraigentConfig.edge_analytics_mode(),
            objectives=["accuracy"],
            plateau_window=plateau_window,
            plateau_epsilon=0.0,
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        max_after_batch = plateau_window + parallel_trials - 1
        assert result.stop_reason == "plateau"
        assert orchestrator._stop_reason == "plateau"
        assert plateau_window <= len(result.trials) <= max_after_batch

    @pytest.mark.asyncio
    async def test_stop_reason_hypervolume_convergence(self, sample_dataset):
        """Built-in hypervolume convergence reports a specific public reason."""

        class ConstantEvaluator(BaseEvaluator):
            async def evaluate(
                self,
                func,
                config,
                dataset,
                *,
                sample_lease=None,
                progress_callback=None,
            ) -> EvaluationResult:
                metrics = {
                    "accuracy": 0.6,
                    "examples_attempted": len(dataset.examples),
                }
                return EvaluationResult(
                    config=config,
                    example_results=[],
                    aggregated_metrics=metrics,
                    total_examples=len(dataset.examples),
                    successful_examples=len(dataset.examples),
                    duration=0.01,
                    metrics=metrics,
                )

        schema = ObjectiveSchema.from_objectives(
            [ObjectiveDefinition("accuracy", "maximize", 1.0)]
        )
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(20)

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=ConstantEvaluator(metrics=["accuracy"]),
            max_trials=20,
            config=TraigentConfig.edge_analytics_mode(),
            objective_schema=schema,
            convergence_metric="hypervolume_improvement",
            convergence_window=2,
            convergence_threshold=0.01,
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "convergence"
        assert orchestrator._stop_reason == "convergence"
        assert len(result.trials) >= 3

    @pytest.mark.asyncio
    async def test_stop_reason_optimizer_stop(self, sample_dataset):
        """stop_reason is 'optimizer' when optimizer requests stop."""
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(2)  # Optimizer stops after 2

        evaluator = MockEvaluator(metrics=["accuracy"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=100,
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        # Optimizer provides exactly 2 configs then stops - treated as optimizer stop
        assert result.stop_reason == "optimizer"
        assert len(result.trials) == 2

    @pytest.mark.asyncio
    async def test_stop_reason_optimizer_when_no_suggestions(self, sample_dataset):
        """stop_reason is 'optimizer' when optimizer provides no suggestions."""
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(0)  # No suggestions

        evaluator = MockEvaluator(metrics=["accuracy"])

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            config=TraigentConfig.edge_analytics_mode(),
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        # When optimizer provides no suggestions, stop_reason is "optimizer"
        assert result.stop_reason == "optimizer"
        assert len(result.trials) == 0

    @pytest.mark.asyncio
    async def test_mid_run_cost_limit_gracefully_returns_result(
        self, sample_dataset, monkeypatch
    ):
        """Mid-run cost stops return a partial result with stop_reason='cost_limit'."""
        # Disable mock-LLM bypass so CostEnforcer tracks real permits.
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["accuracy"])
        evaluator.set_metrics({"accuracy": 0.5, "cost": 0.06})

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            config=TraigentConfig.edge_analytics_mode(),
            cost_limit=0.12,
            cost_approved=True,
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert isinstance(result, OptimizationResult)
        assert result.stop_reason == "cost_limit"
        assert orchestrator._stop_reason == "cost_limit"
        assert len(result.trials) >= 1
        assert orchestrator.cost_enforcer.get_status().limit_reached is True

    @pytest.mark.asyncio
    async def test_cost_limit_block_emits_explicit_budget_gate_message(
        self, sample_dataset, monkeypatch, caplog
    ):
        """Budget-gate blocks are loud: N planned trials, $X vs limit $Y (#1684)."""
        import logging
        import re

        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["accuracy"])
        evaluator.set_metrics({"accuracy": 0.5, "cost": 0.06})

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            config=TraigentConfig.edge_analytics_mode(),
            cost_limit=0.12,
            cost_approved=True,
        )

        with caplog.at_level(logging.WARNING, logger="traigent.core.orchestrator"):
            result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "cost_limit"

        log_text = " ".join(record.getMessage() for record in caplog.records)
        match = re.search(
            r"budget gate blocked (\d+) planned trials "
            r"\(estimated \$(\d+\.\d{2}) > limit \$(\d+\.\d{2})\)",
            log_text,
        )
        assert match, f"Expected explicit budget-gate message, got: {log_text!r}"
        assert int(match.group(1)) > 0
        assert float(match.group(2)) >= float(match.group(3))
        assert float(match.group(3)) == pytest.approx(0.12)

        # The precise detail is retained for stop metadata surfacing.
        detail = getattr(orchestrator, "_budget_gate_detail", None)
        assert detail is not None
        assert "budget gate blocked" in detail

    @pytest.mark.parametrize("bad_limit", [-1.0, 0, 0.0])
    def test_nonpositive_cost_limit_raises_at_orchestrator_config_time(self, bad_limit):
        """A nonpositive cost limit fails at config time, not as a 0-trial run.

        Includes the literal-0 boundary: a provided-but-falsy limit must raise
        rather than being silently coerced to the $2.00 default.
        """
        from traigent.utils.exceptions import ConfigurationError

        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        evaluator = MockEvaluator(metrics=["accuracy"])

        with pytest.raises(ConfigurationError, match="must be > 0"):
            OptimizationOrchestrator(
                optimizer=optimizer,
                evaluator=evaluator,
                max_trials=2,
                config=TraigentConfig.edge_analytics_mode(),
                cost_limit=bad_limit,
                cost_approved=True,
            )

    @pytest.mark.asyncio
    async def test_stop_reason_cost_limit_parallel(self, sample_dataset, monkeypatch):
        """Parallel cost-limit cancellation still reports public stop_reason."""
        # Disable mock-LLM bypass so CostEnforcer tracks real permits.
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["accuracy"])
        evaluator.set_metrics({"accuracy": 0.5, "cost": 0.06})

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=10,
            parallel_trials=2,
            config=TraigentConfig.edge_analytics_mode(),
            cost_limit=0.12,
            cost_approved=True,
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert result.stop_reason == "cost_limit"
        assert orchestrator._stop_reason == "cost_limit"
        assert 1 <= len(result.trials) <= 3
        assert orchestrator.cost_enforcer.get_status().limit_reached is True

    @pytest.mark.asyncio
    async def test_stop_reason_cost_limit_precedes_max_trials(
        self, sample_dataset, monkeypatch
    ):
        """If cost and trial limits are both true, report the binding cost guard."""
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        config_space = {"param1": (0, 1)}
        optimizer = MockOptimizer(config_space, ["accuracy"])
        optimizer.set_max_suggestions(10)

        evaluator = MockEvaluator(metrics=["accuracy"])
        evaluator.set_metrics({"accuracy": 0.5, "cost": 0.06})

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=2,
            config=TraigentConfig.edge_analytics_mode(),
            cost_limit=0.12,
            cost_approved=True,
        )

        result = await orchestrator.optimize(lambda _: "ok", sample_dataset)

        assert len(result.trials) == 2
        assert orchestrator.cost_enforcer.get_status().limit_reached is True
        assert result.stop_reason == "cost_limit"
        assert result.stop_reason != "max_trials_reached"


class TestOrchestratorCodeQuality:
    """Test code quality aspects of orchestrator.py."""

    def test_no_duplicate_properties(self):
        """Ensure no duplicate property definitions in orchestrator.py."""
        file_path = Path("traigent/core/orchestrator.py")
        with open(file_path) as f:
            content = f.read()

        # Count property definitions
        status_count = content.count("def status(self)")
        optimization_id_count = content.count("def optimization_id(self)")

        status_message = f"Found {status_count} status property definitions, expected 1"
        optimization_id_message = (
            f"Found {optimization_id_count} optimization_id definitions, expected 1"
        )
        assert status_count == 1, status_message
        assert optimization_id_count == 1, optimization_id_message


def test_allocate_parallel_ceilings_distribution():
    dataset_sizes = [5, 5, 5]
    allocations = allocate_parallel_ceilings(dataset_sizes, 7)
    assert allocations == [3, 2, 2]

    dataset_sizes = [2, 10]
    allocations = allocate_parallel_ceilings(dataset_sizes, 5)
    assert allocations == [2, 3]

    dataset_sizes = [1, 1, 1]
    allocations = allocate_parallel_ceilings(dataset_sizes, 10)
    assert allocations == [1, 1, 1]


class TestCostEstimation:
    """Tests for cost estimation behavior (Issue C fix)."""

    @pytest.fixture
    def mock_optimizer(self) -> MockOptimizer:
        return MockOptimizer(
            config_space={"param": {"min": 0, "max": 1}},
            objectives=["accuracy"],
        )

    @pytest.fixture
    def mock_evaluator(self) -> MockEvaluator:
        return MockEvaluator()

    @pytest.fixture
    def small_dataset(self) -> list[EvaluationExample]:
        """Create a small dataset with 10 examples."""
        return [
            EvaluationExample(input_data={"x": i}, expected_output={"y": i * 2})
            for i in range(10)
        ]

    def test_cost_estimate_uses_budget_not_dataset_size(
        self,
        mock_optimizer: MockOptimizer,
        mock_evaluator: MockEvaluator,
        small_dataset: Dataset,
    ) -> None:
        """Issue C fix: Cost estimate uses configured budget, not clipped to dataset size.

        When max_total_examples (budget) exceeds dataset size, the estimate should
        use the full budget because:
        1. Multiple trials can re-evaluate samples with different configs
        2. The budget represents total API calls, not unique samples
        3. Clipping would underestimate cost
        """
        # Budget (1000) exceeds dataset size (10)
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=100,
            max_total_examples=1000,  # Much larger than dataset
        )

        # Estimate should use the full budget (1000), not clip to dataset size (10)
        estimate = orchestrator._estimate_optimization_cost(small_dataset)
        base_cost_per_example, _pricing_source = (
            orchestrator._cost_estimator._estimate_base_cost_per_example()
        )

        expected_full_budget = 1000 * base_cost_per_example * 1.2
        clipped_to_dataset = 10 * base_cost_per_example * 1.2
        assert estimate > clipped_to_dataset, (
            f"Expected estimate > {clipped_to_dataset} (using full budget), got {estimate}. "
            "Cost estimate may be incorrectly clipping to dataset size."
        )
        estimate_message = f"Expected estimate ~{expected_full_budget}, got {estimate}"
        estimate_approx = pytest.approx(expected_full_budget, rel=0.1)
        assert estimate == estimate_approx, estimate_message

    def test_cost_estimate_without_budget_uses_dataset_size(
        self,
        mock_optimizer: MockOptimizer,
        mock_evaluator: MockEvaluator,
        small_dataset: Dataset,
    ) -> None:
        """When no budget is set, estimation uses dataset size as conservative estimate."""
        orchestrator = OptimizationOrchestrator(
            optimizer=mock_optimizer,
            evaluator=mock_evaluator,
            max_trials=5,
            # No max_total_examples set
        )

        estimate = orchestrator._estimate_optimization_cost(small_dataset)
        base_cost_per_example, _pricing_source = (
            orchestrator._cost_estimator._estimate_base_cost_per_example()
        )

        expected = 10 * 5 * base_cost_per_example * 1.2
        assert estimate == pytest.approx(expected, rel=0.1)

    def test_cost_estimator_uses_optimizer_model_candidates(
        self,
        mock_evaluator: MockEvaluator,
    ) -> None:
        """Hybrid-style model candidates should reach the shared estimator."""
        optimizer = MockOptimizer(
            config_space={"model": ["gpt-4o-mini", "gpt-4o"]},
            objectives=["accuracy"],
        )
        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=mock_evaluator,
            max_trials=5,
        )

        with patch(
            "traigent.core.cost_estimator.get_model_token_pricing",
            side_effect=[
                (0.15e-6, 0.6e-6, "litellm"),
                (2.5e-6, 10.0e-6, "litellm"),
            ],
        ):
            base_cost, pricing_source = (
                orchestrator._cost_estimator._estimate_base_cost_per_example()
            )

        assert base_cost == pytest.approx(0.01)
        assert pricing_source == "litellm:config_space_max(gpt-4o)"

    def test_cost_estimator_uses_hybrid_token_estimate_metadata(
        self,
        mock_evaluator: MockEvaluator,
    ) -> None:
        """Hybrid discovery metadata should replace generic token defaults."""
        optimizer = MockOptimizer(
            config_space={"model": ["gpt-4o-mini", "gpt-4o"]},
            objectives=["accuracy"],
        )
        mock_evaluator.optimization_spec = {
            "estimated_tokens_per_example": {"input_tokens": 100, "output_tokens": 50}
        }
        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=mock_evaluator,
            max_trials=5,
        )

        with patch(
            "traigent.core.cost_estimator.get_model_token_pricing",
            side_effect=[
                (0.15e-6, 0.6e-6, "litellm"),
                (2.5e-6, 10.0e-6, "litellm"),
            ],
        ):
            base_cost, pricing_source = (
                orchestrator._cost_estimator._estimate_base_cost_per_example()
            )

        assert base_cost == pytest.approx(0.00075)
        assert pricing_source == "litellm:config_space_max(gpt-4o)"

    def test_cost_estimator_ignores_zero_hybrid_token_estimate_metadata(
        self,
        mock_evaluator: MockEvaluator,
    ) -> None:
        """Zero token estimates must not bypass pre-approval via a $0 base cost."""
        optimizer = MockOptimizer(
            config_space={"model": ["gpt-4o-mini", "gpt-4o"]},
            objectives=["accuracy"],
        )
        mock_evaluator.optimization_spec = {
            "estimated_tokens_per_example": {"input_tokens": 0, "output_tokens": 0}
        }
        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=mock_evaluator,
            max_trials=5,
        )

        with patch(
            "traigent.core.cost_estimator.get_model_token_pricing",
            side_effect=[
                (0.15e-6, 0.6e-6, "litellm"),
                (2.5e-6, 10.0e-6, "litellm"),
            ],
        ):
            base_cost, pricing_source = (
                orchestrator._cost_estimator._estimate_base_cost_per_example()
            )

        assert base_cost == pytest.approx(0.01)
        assert pricing_source == "litellm:config_space_max(gpt-4o)"

    def test_extract_estimated_tokens_per_example_ignores_invalid_values(self) -> None:
        """Only strictly positive integer estimates should be propagated."""
        result = OptimizationOrchestrator._extract_estimated_tokens_per_example(
            {
                "estimated_tokens_per_example": {
                    "input_tokens": False,
                    "output_tokens": "50",
                }
            }
        )

        assert result == (None, None)

    def test_extract_raw_model_candidates_accepts_supported_shapes(self) -> None:
        """Candidate extraction helper should support string, list, and dict values."""
        assert OptimizationOrchestrator._extract_raw_model_candidates("gpt-4o") == (
            "gpt-4o",
        )
        assert OptimizationOrchestrator._extract_raw_model_candidates(
            ["gpt-4o", "gpt-4o-mini"]
        ) == ["gpt-4o", "gpt-4o-mini"]
        assert OptimizationOrchestrator._extract_raw_model_candidates(
            {"values": "gpt-4o"}
        ) == ("gpt-4o",)
        assert OptimizationOrchestrator._extract_raw_model_candidates(
            {"values": ["gpt-4o", "gpt-4o-mini"]}
        ) == ["gpt-4o", "gpt-4o-mini"]

    def test_extract_raw_model_candidates_rejects_unsupported_shapes(self) -> None:
        """Unsupported candidate shapes should be ignored safely."""
        assert OptimizationOrchestrator._extract_raw_model_candidates(object()) is None
        assert (
            OptimizationOrchestrator._extract_raw_model_candidates({"values": 123})
            is None
        )
        assert OptimizationOrchestrator._extract_raw_model_candidates(b"gpt-4o") is None

    def test_extract_model_candidates_from_config_space_uses_fallback_key(self) -> None:
        """Invalid model entries should fall through to model_name definitions."""
        result = OptimizationOrchestrator._extract_model_candidates_from_config_space(
            {
                "model": object(),
                "model_name": {"values": [" gpt-4o-mini ", "gpt-4o-mini", "", 1]},
            }
        )

        assert result == ("gpt-4o-mini",)
