"""MLflow integration for Traigent experiment tracking."""

# Traceability: CONC-Layer-Integration CONC-Quality-Observability CONC-Quality-Compatibility FUNC-INTEGRATIONS FUNC-ANALYTICS REQ-INT-008 REQ-ANLY-011 SYNC-Observability

from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any, cast

# Availability is a spec lookup, never an import. `traigent/integrations/__init__.py`
# and `traigent/integrations/observability/__init__.py` import this module
# unconditionally on every `import traigent`, so an eager `import mlflow` here paid
# for MLflow's own (heavy, and on some platforms process-spawning -- an egress audit
# via scripts/security/behaviour_audit.py caught a `uname` spawn on every
# @traigent.optimize run) import machinery whether or not MLflow tracking was ever
# configured. The real package is now imported lazily by `_import_mlflow()`, only
# when the integration is actually used. This integration also uses only MLflow's
# tracking surface (start_run, log_param/metric/dict/artifact, set_tag, search_runs,
# MlflowClient) -- never a model-flavor module (mlflow.sklearn / mlflow.pytorch, which
# pull in numpy/pandas or torch) -- so those are not imported at all, guarded or
# otherwise. See #2183.
try:
    if importlib.util.find_spec("mlflow") is None:
        raise ImportError("mlflow not installed")
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

    # Mock mlflow for type hints
    class mlflow:  # type: ignore[no-redef]
        _tracking_uri: str | None = None
        _active_experiment: str | None = None
        _experiments: dict[str, Any] = {}
        _current_run: Any = None

        class tracking:  # type: ignore[no-redef]
            class MlflowClient:
                def get_run(self, run_id: str) -> Any:
                    raise RuntimeError("MLflow not available")

        @staticmethod
        def start_run(*args, **kwargs) -> Any:
            class MockRun:
                class Info:
                    run_id = "mock_run_id"

                info = Info()

            run = MockRun()
            mlflow._current_run = run
            return run

        @staticmethod
        def set_tracking_uri(uri: str) -> None:
            mlflow._tracking_uri = uri

        @staticmethod
        def get_experiment_by_name(name: str) -> Any | None:
            return mlflow._experiments.get(name)

        @staticmethod
        def create_experiment(name: str) -> str:
            experiment_id = f"exp_{len(mlflow._experiments)}"
            experiment = type("MockExperiment", (), {"experiment_id": experiment_id})()
            mlflow._experiments[name] = experiment
            return experiment_id

        @staticmethod
        def set_experiment(name: str) -> None:
            mlflow._active_experiment = name

        @staticmethod
        def end_run(*args, **kwargs) -> None:
            """Stand-in used when mlflow is not installed: intentionally a no-op."""

        @staticmethod
        def log_param(*args, **kwargs) -> None:
            """Stand-in used when mlflow is not installed: intentionally a no-op."""

        @staticmethod
        def log_metric(*args, **kwargs) -> None:
            """Stand-in used when mlflow is not installed: intentionally a no-op."""

        @staticmethod
        def log_artifact(*args, **kwargs) -> None:
            """Stand-in used when mlflow is not installed: intentionally a no-op."""

        @staticmethod
        def log_dict(*args, **kwargs) -> None:
            """Stand-in used when mlflow is not installed: intentionally a no-op."""

        @staticmethod
        def set_tag(*args, **kwargs) -> None:
            """Stand-in used when mlflow is not installed: intentionally a no-op."""

else:
    _mlflow_module: Any = None

    def _import_mlflow() -> Any:
        """Import the real ``mlflow`` package, once, on first actual use."""
        global _mlflow_module
        if _mlflow_module is None:
            import mlflow as _real_mlflow

            _mlflow_module = _real_mlflow
        return _mlflow_module

    class _LazyMlflowProxy:
        """Delegates every attribute access to the real, lazily-imported
        ``mlflow`` package, so referencing ``mlflow.<anything>`` anywhere below
        triggers the real import on first use instead of at module import
        time."""

        def __getattr__(self, name: str) -> Any:
            return getattr(_import_mlflow(), name)

    mlflow: Any = _LazyMlflowProxy()  # type: ignore[no-redef]


from traigent.api.types import OptimizationResult, TrialResult
from traigent.integrations.observability._offline_guard import offline_guarded
from traigent.security.redaction import redact_mapping_for_log
from traigent.utils.callbacks import OptimizationCallback

from ...utils.logging import get_logger
from ...utils.secure_path import safe_write_text

logger = get_logger(__name__)


def _mlflow_name(name: str) -> str:
    """``name`` as MLflow accepts it when masking rewrote part of it.

    MLflow refuses the brackets and ``*`` of a redaction marker and would abort
    the trial's logging. Every other name is passed through unchanged.
    """
    if "[REDACTED" not in name and "***" not in name:
        return name
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", name)


#: Run-name prefix when the optimized function's name is not available.
_DEFAULT_RUN_LABEL = "traigent"


def _extract_best_metrics(
    run_metrics: dict[str, Any], metrics: list[str] | None
) -> dict[str, Any]:
    best_metrics = {}
    for key, value in run_metrics.items():
        if key.startswith("best_"):
            metric_name = key.replace("best_", "", 1)
            if metrics is not None and metric_name not in metrics:
                continue
            best_metrics[metric_name] = value
    return best_metrics


def _extract_best_config(run_params: dict[str, Any]) -> dict[str, Any]:
    best_config = {}
    for key, value in run_params.items():
        if key.startswith("best_"):
            param_name = key.replace("best_", "")
            best_config[param_name] = value
    return best_config


class TraigentMLflowTracker:
    """MLflow experiment tracker for Traigent optimizations."""

    @offline_guarded("MLflow tracking")
    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str = "traigent_optimization",
        auto_log: bool = True,
    ) -> None:
        """Initialize MLflow tracker.

        Args:
            tracking_uri: Explicit remote MLflow tracking URI. For a local file
                store, pass an explicit ``file://`` URI and set
                ``MLFLOW_ALLOW_FILE_STORE=true``. When omitted, the caller's
                existing MLflow configuration must already point to a remote store.
            experiment_name: Name of MLflow experiment
            auto_log: Automatically log optimization results
        """
        if not MLFLOW_AVAILABLE:
            raise ImportError(
                "MLflow is not installed. Install supported tracking with: "
                "pip install 'traigent[integrations]'"
            )

        self.auto_log = auto_log

        # Set tracking URI
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        # No server contact here: the tracker may be built before an
        # ``offline=True`` run starts. The experiment is looked up or created on
        # the first guarded call (``start_optimization_run``).
        self.experiment_name = experiment_name
        self.experiment_id: str | None = None
        self._experiment_ready = False

        self.current_run = None

    def _ensure_experiment(self) -> None:
        """Look up / create the experiment once, on first use inside a run."""
        if self._experiment_ready:
            return
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                self.experiment_id = mlflow.create_experiment(self.experiment_name)
            else:
                self.experiment_id = experiment.experiment_id
        except Exception as e:
            logger.warning(f"Failed to set MLflow experiment: {e}")
            self.experiment_id = None

        mlflow.set_experiment(self.experiment_name)
        self._experiment_ready = True

    @offline_guarded("MLflow tracking")
    def start_optimization_run(
        self,
        function_name: str,
        objectives: list[str],
        configuration_space: dict[str, Any],
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        """Start MLflow run for optimization.

        Args:
            function_name: Name of function being optimized
            objectives: Optimization objectives
            configuration_space: Parameter search space
            run_name: Optional run name
            tags: Optional tags for the run

        Returns:
            MLflow run ID
        """
        self._ensure_experiment()
        if not run_name:
            timestamp = int(time.time())
            run_name = f"{function_name}_optimization_{timestamp}"

        self.current_run = mlflow.start_run(run_name=run_name)

        # Log optimization metadata
        mlflow.set_tag("traigent.function_name", function_name)
        mlflow.set_tag("traigent.objectives", ",".join(objectives))
        mlflow.set_tag("traigent.optimization_type", "traigent")

        # Log additional tags
        if tags:
            for key, value in tags.items():
                mlflow.set_tag(key, value)

        # Log configuration space
        mlflow.log_dict(
            redact_mapping_for_log(configuration_space), "configuration_space.json"
        )

        # Log parameters
        mlflow.log_param("num_objectives", len(objectives))
        mlflow.log_param("config_space_size", len(configuration_space))

        logger.info(f"Started MLflow run: {self.current_run.info.run_id}")  # type: ignore[attr-defined]
        return cast(str, self.current_run.info.run_id)  # type: ignore[attr-defined]

    def _ensure_run_active(self) -> bool:
        """Re-activate ``current_run`` on the calling thread if needed.

        Returns True when this call pushed the run onto the calling thread's
        stack; the caller must then hand it back with ``_release_resumed_run``
        unless it is about to end the run (otherwise a pooled worker keeps the
        run active and its next ``start_run`` fails).

        MLflow's active-run stack is thread-local, while ``CallbackManager`` may
        dispatch successive hooks on different worker threads. Resuming by run
        id keeps trial logging and run termination bound to our run (#3187).
        """
        run = self.current_run
        active_run = getattr(mlflow, "active_run", None)
        if run is None or not callable(active_run):
            return False
        active = active_run()
        if active is not None and active.info.run_id == run.info.run_id:
            return False
        mlflow.start_run(run_id=run.info.run_id)
        return True

    @staticmethod
    def _release_resumed_run() -> None:
        """Pop a run resumed on this thread without finishing it.

        ``end_run(status="RUNNING")`` clears the thread-local entry and keeps the
        run open; ``end_optimization_run`` still finishes it.
        """
        mlflow.end_run(status="RUNNING")

    @offline_guarded("MLflow tracking")
    def log_trial(
        self, trial: TrialResult, trial_number: int, step: int | None = None
    ) -> None:
        """Log individual trial to MLflow.

        Args:
            trial: TrialResult to log
            trial_number: Trial number in optimization
            step: Optional step number for metrics
        """
        if not self.current_run:
            logger.warning("No active MLflow run. Call start_optimization_run first.")
            return
        resumed = self._ensure_run_active()
        try:
            self._log_trial_body(trial, trial_number, step)
        finally:
            if resumed:
                self._release_resumed_run()

    def _log_trial_body(
        self, trial: TrialResult, trial_number: int, step: int | None
    ) -> None:
        if step is None:
            step = trial_number

        # Log trial configuration as parameters
        for param_name, param_value in redact_mapping_for_log(trial.config).items():
            mlflow.log_param(
                _mlflow_name(f"trial_{trial_number}_{param_name}"), param_value
            )

        # Log trial metrics
        for metric_name, metric_value in trial.metrics.items():
            mlflow.log_metric(f"trial_{metric_name}", metric_value, step=step)

        # Log trial metadata
        mlflow.log_metric("trial_duration", trial.duration, step=step)
        mlflow.log_param(f"trial_{trial_number}_status", trial.status.value)

        # Log trial as artifact
        trial_data = {
            "trial_id": trial.trial_id,
            "trial_number": trial_number,
            "config": redact_mapping_for_log(trial.config),
            "metrics": trial.metrics,
            "duration": trial.duration,
            "status": trial.status.value,
            "timestamp": trial.timestamp.isoformat() if trial.timestamp else None,
        }

        # Create temporary file for trial data
        trial_file = f"trial_{trial_number}.json"
        safe_write_text(
            Path(trial_file),
            json.dumps(trial_data, indent=2),
            Path.cwd(),
            encoding="utf-8",
        )

        mlflow.log_artifact(trial_file, "trials")

        # Clean up temporary file
        Path(trial_file).unlink(missing_ok=True)

    @staticmethod
    def _log_result_metadata(metadata: dict[str, Any]) -> None:
        for key, value in redact_mapping_for_log(metadata).items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(_mlflow_name(f"metadata_{key}"), value)
            else:
                mlflow.log_param(_mlflow_name(f"metadata_{key}"), str(value))

    @staticmethod
    def _log_trial_statistics(result: OptimizationResult) -> None:
        """Log success counts and per-metric mean/std over successful trials."""
        successful_trials = [
            t
            for t in result.trials
            if hasattr(t, "status") and t.status.value == "completed"
        ]
        mlflow.log_metric("successful_trials", len(successful_trials))
        mlflow.log_metric("success_rate", len(successful_trials) / len(result.trials))

        # Log metric statistics
        if not (successful_trials and result.best_metrics):
            return
        for metric_name in result.best_metrics.keys():
            metric_values = [
                t.metrics.get(metric_name, 0)
                for t in successful_trials
                if hasattr(t, "metrics") and metric_name in t.metrics
            ]
            if not metric_values:
                continue
            mean = sum(metric_values) / len(metric_values)
            mlflow.log_metric(f"{metric_name}_mean", mean)
            mlflow.log_metric(
                f"{metric_name}_std",
                (sum((x - mean) ** 2 for x in metric_values) / len(metric_values))
                ** 0.5,
            )

    @offline_guarded("MLflow tracking")
    def log_optimization_result(
        self, result: OptimizationResult, dataset_path: str | None = None
    ) -> None:
        """Log complete optimization result to MLflow.

        Args:
            result: Optimization result to log
            dataset_path: Optional path to evaluation dataset
        """
        if not self.current_run:
            logger.warning("No active MLflow run. Call start_optimization_run first.")
            return
        resumed = self._ensure_run_active()
        try:
            self._log_result_body(result, dataset_path)
        finally:
            if resumed:
                self._release_resumed_run()

    def _log_result_body(
        self, result: OptimizationResult, dataset_path: str | None
    ) -> None:
        # Log best configuration as parameters
        if result.best_config:
            for param_name, param_value in redact_mapping_for_log(
                result.best_config
            ).items():
                mlflow.log_param(_mlflow_name(f"best_{param_name}"), param_value)

        # Log best metrics
        if result.best_metrics:
            for metric_name, metric_value in result.best_metrics.items():
                mlflow.log_metric(f"best_{metric_name}", metric_value)

        # Log optimization summary metrics
        mlflow.log_metric("total_trials", len(result.trials))
        mlflow.log_metric("optimization_duration", result.duration)
        mlflow.log_param("optimization_status", result.status.value)

        # Log trial statistics
        if result.trials:
            self._log_trial_statistics(result)

        # Log metadata if available
        if result.metadata:
            self._log_result_metadata(result.metadata)

        # Log complete result as artifact
        result_data = {
            "best_config": redact_mapping_for_log(result.best_config),
            "best_metrics": result.best_metrics,
            "total_trials": len(result.trials),
            "duration": result.duration,
            "status": result.status.value,
            "metadata": redact_mapping_for_log(result.metadata),
        }

        mlflow.log_dict(result_data, "optimization_result.json")

        # Log dataset if provided
        if dataset_path and Path(dataset_path).exists():
            mlflow.log_artifact(dataset_path, "datasets")

        run = self.current_run
        if run is not None:
            logger.info(f"Logged optimization result to MLflow run: {run.info.run_id}")

    @offline_guarded("MLflow tracking")
    def end_optimization_run(self) -> None:
        """End current MLflow run."""
        if self.current_run:
            self._ensure_run_active()
            # mlflow.end_run() is the real API. This called mlflow.finish() until
            # #2183 -- a method MLflow has never exposed -- so every real-MLflow
            # run raised AttributeError here. It passed CI only because the mock
            # below carried a matching finish() shim.
            mlflow.end_run()
            logger.info(f"Ended MLflow run: {self.current_run.info.run_id}")
            self.current_run = None

    @offline_guarded("MLflow tracking")
    def compare_optimizations(
        self, run_ids: list[str], metrics: list[str] | None = None
    ) -> dict[str, Any]:
        """Compare multiple optimization runs.

        Args:
            run_ids: List of MLflow run IDs to compare
            metrics: Metrics to compare (defaults to all best metrics)

        Returns:
            Comparison results
        """
        if not MLFLOW_AVAILABLE:
            raise ImportError("MLflow not available for comparison") from None

        client = mlflow.tracking.MlflowClient()
        comparison_data = {}

        for run_id in run_ids:
            try:
                run = client.get_run(run_id)

                best_metrics = _extract_best_metrics(run.data.metrics, metrics)
                best_config = _extract_best_config(run.data.params)

                comparison_data[run_id] = {
                    "run_name": run.info.run_name,
                    "function_name": run.data.tags.get("traigent.function_name"),
                    "best_metrics": best_metrics,
                    "best_config": best_config,
                    "total_trials": run.data.metrics.get("total_trials", 0),
                    "duration": run.data.metrics.get("optimization_duration", 0),
                    "status": run.data.params.get("optimization_status", "unknown"),
                }

            except Exception as e:
                logger.exception(f"Failed to get run {run_id}: {e}")
                comparison_data[run_id] = {"error": str(e)}

        return comparison_data

    @offline_guarded("MLflow tracking")
    def get_best_run(
        self, experiment_name: str, metric_name: str, maximize: bool = True
    ) -> dict[str, Any] | None:
        """Get best run from experiment based on metric.

        Args:
            experiment_name: Name of experiment
            metric_name: Metric to optimize
            maximize: Whether to maximize or minimize metric

        Returns:
            Best run information
        """
        if not MLFLOW_AVAILABLE:
            return None

        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if not experiment:
                return None

            # Search for runs with the metric
            runs = cast(Any, mlflow).search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string=f"metrics.best_{metric_name} IS NOT NULL",
                order_by=[
                    f"metrics.best_{metric_name} {'DESC' if maximize else 'ASC'}"
                ],
                max_results=1,
            )

            if runs.empty:
                return None

            best_run = runs.iloc[0]

            return {
                "run_id": best_run["run_id"],
                "run_name": best_run.get("tags.mlflow.runName"),
                "function_name": best_run.get("tags.traigent.function_name"),
                "best_metric_value": best_run[f"metrics.best_{metric_name}"],
                "total_trials": best_run.get("metrics.total_trials", 0),
                "duration": best_run.get("metrics.optimization_duration", 0),
            }

        except Exception as e:
            logger.exception(f"Failed to get best run: {e}")
            return None


class MLflowOptimizationCallback(OptimizationCallback):
    """Callback for automatic MLflow logging during optimization."""

    def __init__(self, tracker: TraigentMLflowTracker) -> None:
        """Initialize callback with MLflow tracker.

        Args:
            tracker: TraigentMLflowTracker instance
        """
        self.tracker = tracker
        self.trial_count = 0
        self._function_name: str | None = None

    def on_run_settings(self, settings: dict[str, Any]) -> None:
        """Remember the optimized function's name for the MLflow run name."""
        name = settings.get("function_name")
        if isinstance(name, str) and name:
            self._function_name = name

    def on_optimization_start(  # type: ignore[override]
        self,
        config_space: dict[str, Any] | None = None,
        objectives: list[str] | None = None,
        algorithm: str | None = None,
        *,
        function_name: str | None = None,
        configuration_space: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when optimization starts.

        Accepts the ``OptimizationCallback`` signature
        ``(config_space, objectives, algorithm)``. The legacy keyword form
        ``function_name=..., configuration_space=...`` still works.
        """
        if isinstance(config_space, str):
            # Legacy positional order (function_name, objectives, config_space),
            # possibly mixed with keywords.
            function_name = function_name or config_space
            config_space = algorithm if isinstance(algorithm, dict) else None
        space = config_space if config_space is not None else configuration_space
        name = function_name or self._function_name or _DEFAULT_RUN_LABEL
        self.tracker.start_optimization_run(
            function_name=name,
            objectives=list(objectives or []),
            configuration_space=dict(space or {}),
            tags=kwargs.get("mlflow_tags", {}),
        )

    def on_trial_start(self, trial_number: int, config: dict[str, Any]) -> None:
        """Called when a trial starts (nothing to log until it completes)."""
        return None

    def on_trial_complete(  # type: ignore[override]
        self, trial: TrialResult, progress: Any = None
    ) -> None:
        """Called when trial completes."""
        self.trial_count += 1
        self.tracker.log_trial(trial, self.trial_count)

    def on_optimization_complete(
        self, result: OptimizationResult, dataset_path: str | None = None
    ) -> None:
        """Called when optimization completes."""
        self.tracker.log_optimization_result(result, dataset_path)
        self.tracker.end_optimization_run()


# Convenience functions
def create_mlflow_tracker(
    tracking_uri: str | None = None, experiment_name: str = "traigent_optimization"
) -> TraigentMLflowTracker:
    """Create MLflow tracker for Traigent.

    Args:
        tracking_uri: MLflow tracking URI
        experiment_name: Experiment name

    Returns:
        Configured MLflow tracker
    """
    return TraigentMLflowTracker(tracking_uri, experiment_name)


def enable_mlflow_autolog(
    tracking_uri: str | None = None, experiment_name: str = "traigent_optimization"
) -> MLflowOptimizationCallback:
    """Enable automatic MLflow logging for Traigent optimizations.

    Args:
        tracking_uri: MLflow tracking URI
        experiment_name: Experiment name

    Returns:
        MLflow callback for use with @traigent.optimize
    """
    tracker = create_mlflow_tracker(tracking_uri, experiment_name)
    return MLflowOptimizationCallback(tracker)


def log_traigent_optimization(
    result: OptimizationResult,
    function_name: str,
    objectives: list[str],
    configuration_space: dict[str, Any],
    dataset_path: str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = "traigent_optimization",
    run_name: str | None = None,
) -> str:
    """Log Traigent optimization result to MLflow.

    Args:
        result: Optimization result
        function_name: Name of optimized function
        objectives: Optimization objectives
        configuration_space: Parameter search space
        dataset_path: Path to evaluation dataset
        tracking_uri: MLflow tracking URI
        experiment_name: Experiment name
        run_name: Run name

    Returns:
        MLflow run ID
    """
    tracker = create_mlflow_tracker(tracking_uri, experiment_name)

    run_id = tracker.start_optimization_run(
        function_name=function_name,
        objectives=objectives,
        configuration_space=configuration_space,
        run_name=run_name,
    )

    # Log all trials
    for i, trial in enumerate(result.trials):
        tracker.log_trial(trial, i + 1)

    # Log final result
    tracker.log_optimization_result(result, dataset_path)
    tracker.end_optimization_run()

    return run_id


def compare_traigent_runs(
    run_ids: list[str],
    metrics: list[str] | None = None,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Compare multiple Traigent optimization runs.

    Args:
        run_ids: MLflow run IDs to compare
        metrics: Metrics to compare
        tracking_uri: MLflow tracking URI

    Returns:
        Comparison results
    """
    tracker = TraigentMLflowTracker(tracking_uri=tracking_uri)
    return tracker.compare_optimizations(run_ids, metrics)


def get_best_traigent_run(
    experiment_name: str,
    metric_name: str,
    maximize: bool = True,
    tracking_uri: str | None = None,
) -> dict[str, Any] | None:
    """Get best Traigent run from experiment.

    Args:
        experiment_name: Experiment name
        metric_name: Metric to optimize
        maximize: Whether to maximize metric
        tracking_uri: MLflow tracking URI

    Returns:
        Best run information
    """
    tracker = TraigentMLflowTracker(tracking_uri=tracking_uri)
    return tracker.get_best_run(experiment_name, metric_name, maximize)
