"""Optimization orchestration engine."""

# Traceability: CONC-Layer-Core CONC-Quality-Performance CONC-Quality-Reliability FUNC-ORCH-LIFECYCLE REQ-ORCH-003 SYNC-OptimizationFlow

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import math
import statistics
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any, cast

from traigent.api.agent_inference import (
    build_agent_configuration,
    extract_parameter_agents,
)
from traigent.api.safety import CompoundSafetyConstraint, SafetyConstraint
from traigent.api.types import (
    AgentConfiguration,
    AgentDefinition,
    OptimizationResult,
    OptimizationStatus,
    StopReason,
    TrialResult,
    TrialStatus,
)

# Type-only imports for optional dependencies
if TYPE_CHECKING:
    from traigent.cloud.backend_client import BackendIntegratedClient
    from traigent.core.execution_budget import ExecutionBudget
    from traigent.integrations.observability.workflow_traces import (
        SpanPayload,
        WorkflowTracesTracker,
    )

from traigent.config.types import (
    ExecutionIntent,
    ExecutionMode,
    TraigentConfig,
    content_identity_enabled,
)
from traigent.core.backend_session_manager import (
    BackendSessionManager,
    session_aggregation_echoed,
)
from traigent.core.cache_policy import CachePolicyHandler
from traigent.core.cost_enforcement import (
    DEFAULT_COST_LIMIT_USD,
    CostEnforcer,
    CostEnforcerConfig,
    Permit,
    _spend_reached_limit,
    normalize_cost_approved,
    normalize_estimated_calls_per_example,
    resolve_fallback_trial_limit,
    run_cost_limit_env_is_set,
    validate_cost_limit,
)
from traigent.core.cost_estimator import OUTPUT_TOKEN_CAP_KEYS, CostEstimator
from traigent.core.exception_handler import (
    VendorErrorCategory,
    classify_systematic_provider_failure,
    provider_failure_action_hint,
)
from traigent.core.execution_policy_runtime import (
    SOURCE_CLOUD_BRAIN,
    SOURCE_LOCAL_FALLBACK,
    CloudBrainUnavailableError,
    backend_egress_disabled,
    backend_optimization_strategy_for_algorithm,
    is_offline_requested,
    policy_from_config,
    policy_is_cloud_brain,
    policy_is_cloud_required,
    policy_requires_cloud,
    unsupported_backend_smart_algorithm_message,
)
from traigent.core.logger_facade import LoggerFacade
from traigent.core.mandatory_metrics import (
    NEVER_STARTED_METADATA_KEY,
    MandatoryMetricsCollector,
)
from traigent.core.metadata_helpers import merge_run_metrics_into_session_summary
from traigent.core.metric_registry import MetricRegistry, MetricSpec
from traigent.core.metrics_aggregator import (
    aggregate_metrics,
    build_safeguards_telemetry,
)
from traigent.core.model_config_keys import is_model_config_key, is_model_suffix_key
from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema
from traigent.core.orchestrator_helpers import (
    allocate_parallel_ceilings,
    constraint_requires_metrics,
    normalize_parallel_trials,
    pre_trial_validate_config,
    prepare_evaluation_config,
    prepare_objectives,
    trial_dataset,
    validate_constructor_arguments,
    validate_dataset,
)
from traigent.core.parallel_execution_manager import (
    ParallelExecutionManager,
    PermittedTrialResult,
)
from traigent.core.progress_manager import ProgressManager
from traigent.core.result_selection import (
    NO_RANKING_ELIGIBLE_TRIALS,
    TieBreaker,
    _primary_scores_tied,
    _secondary_metric_key,
    observed_metric_ranges,
    resolve_weighted_selection_schema,
    select_best_configuration,
)
from traigent.core.run_identity_completion import (
    COMPLETION_STOP_REASONS,
    complete_identity_record,
)
from traigent.core.run_snapshot_links import link_run_end, link_run_start
from traigent.core.sample_budget import SampleBudgetManager
from traigent.core.selection_receipt import build_selection_receipt
from traigent.core.sigterm_cancellation import sigterm_as_cancellation
from traigent.core.stat_significance import compute_significance
from traigent.core.stop_condition_manager import StopConditionManager
from traigent.core.stop_conditions import StopCondition, validate_plateau_window
from traigent.core.trial_lifecycle import (
    CONSTRAINT_REJECTION_CAP_FACTOR,
    TrialLifecycle,
    rejection_cap_applies,
)
from traigent.core.utils import extract_examples_attempted
from traigent.core.workflow_trace_manager import WorkflowTraceManager
from traigent.evaluators.base import MEASURED_ONLY_METRICS, BaseEvaluator, Dataset
from traigent.metrics.registry import clone_registry
from traigent.optimizers.base import BaseOptimizer
from traigent.optimizers.interactive_optimizer import CloudBrainOptimizationComplete
from traigent.security.redaction import redact_mapping_for_log
from traigent.tvl.promotion_gate import PromotionGate
from traigent.utils.callbacks import CallbackManager, OptimizationCallback, ProgressInfo
from traigent.utils.env_config import (
    cost_preflight_mock_exempt,
)
from traigent.utils.env_config import is_backend_offline as is_backend_offline
from traigent.utils.env_config import is_mock_llm, skip_provider_validation
from traigent.utils.example_consistency import (
    DEFAULT_PASS_THRESHOLD,
    ExampleIdCollisionError,
    build_consistency_report,
    scoring_metric,
    summarize_example_outcomes,
    trial_example_outcomes,
)
from traigent.utils.example_manifest import is_held_out
from traigent.utils.exceptions import (
    ConfigurationError,
    OptimizationError,
    TVLConstraintError,
    VendorPauseError,
)
from traigent.utils.function_identity import (
    FunctionDescriptor,
    resolve_function_descriptor,
)
from traigent.utils.hashing import generate_run_label
from traigent.utils.logging import get_logger
from traigent.utils.mock_provenance import MockProvenanceRecorder
from traigent.utils.money import format_usd
from traigent.utils.numeric_validation import validate_positive_int
from traigent.utils.objectives import (
    coerce_finite_objective_score,
    is_minimization_objective,
)
from traigent.utils.optimization_logger import OptimizationLogger
from traigent.utils.trial_costs import (
    COST_FLOOR_WIRE_KEY,
    is_cost_unmeasured,
    known_spend_lower_bound,
    unmeasured_example_coverage,
    unmeasured_example_ids,
)

from .tracing import optimization_session_span, record_optimization_complete

logger = get_logger(__name__)

# Orchestrator constants
PROGRESS_LOG_INTERVAL = 10  # Log progress every N trials

# Stop reasons that already own an empty (0-trial) cloud-required run and must
# not be relabeled by the smart-managed-path fail-closed guard (issue #1681):
# an interrupted/timed-out/cancelled run, a cost-limit stop (#1684 owns that),
# a cumulative ExecutionBudget stop (#1980 owns that — a CLOUD_REQUIRED phase
# started with an already-exhausted shared budget pre-batch-blocks with 0 trials
# and must return gracefully, not raise), or an explicit provider/connectivity
# error already surfaced elsewhere.
_EMPTY_SMART_RUN_OWNED_STOP_REASONS = frozenset(
    {
        "timeout",
        "user_cancelled",
        "cost_limit",
        "execution_budget",
        "vendor_error",
        "network_error",
        "error",
    }
)
_OBJECTIVE_UNMATCHED_WARNING_CODE = "OBJECTIVE_UNMATCHED"
# Issue #2477: every executed trial failed (none succeeded).
_ALL_TRIALS_FAILED_WARNING_CODE = "ALL_TRIALS_FAILED"
_MOCK_TRANSPORT_BLOCKED_WARNING_CODE = "MOCK_TRANSPORT_BLOCKED"
# Issue #1832: a declared, weighted, matched objective whose value is uniformly
# constant across the ranking-eligible trials cannot influence ``best_config`` —
# its weight is a silent no-op (e.g. cost/latency = 0 on a no-LLM-scored or
# free/unpriceable model run). Sibling of _OBJECTIVE_UNMATCHED_WARNING_CODE
# (#1691): same register/append/consume mechanism, warning-only (never fatal).
_OBJECTIVE_INERT_CONSTANT_WARNING_CODE = "OBJECTIVE_INERT_CONSTANT"
# (#2664): trials were excluded from ranking because the primary objective was
# present on only some of their examples; named so the run never silently ends
# with no winner.
_METRIC_PARTIAL_COVERAGE_WARNING_CODE = "METRIC_PARTIAL_COVERAGE"
# (#2422): a custom_evaluator raised on some (not all) rows of a trial; those
# rows scored 0.0 on quality metrics. Visibility only, scoring is unchanged.
_CUSTOM_EVALUATOR_ROWS_FAILED_WARNING_CODE = "CUSTOM_EVALUATOR_ROWS_FAILED"


def _format_partial_coverage_warning(
    partial: Sequence[tuple[str, int, int]],
    primary_objective: str,
    reason_code: str | None,
    best_config: Any,
    eligible_ids: Sequence[str] | None,
) -> str:
    """Describe partial coverage in terms of what selection actually did."""
    tid, present, total = partial[0]
    eligible = set(eligible_ids or [])
    excluded = [p for p in partial if p[0] not in eligible]
    head = (
        f"objective '{primary_objective}' was reported on only {present}/{total} "
        f"examples (e.g. trial {tid}). "
    )
    if not excluded:
        # Legacy comparability mode ranks partially covered trials.
        return (
            f"{len(partial)} trial(s) had partial coverage but were still "
            f"eligible for ranking: " + head
        )
    prefix = f"{len(excluded)} trial(s) excluded from ranking: "
    if reason_code == NO_RANKING_ELIGIBLE_TRIALS:
        return prefix + head + "No winner is declared."
    if not best_config:
        return (
            prefix + head + f"No winner was selected (reason: {reason_code or 'none'})."
        )
    return prefix + head + "The winner was chosen among the remaining eligible trials."


def _partial_coverage_trials(
    trials: Sequence[Any], primary_objective: str
) -> list[tuple[str, int, int]]:
    """Return (trial_id, present, total) for trials with partial primary coverage."""
    found: list[tuple[str, int, int]] = []
    key = primary_objective.strip().lower()
    for trial in trials:
        comparability: Any = (getattr(trial, "metadata", None) or {}).get(
            "comparability"
        )
        if hasattr(comparability, "to_dict"):
            comparability = comparability.to_dict()
        if not isinstance(comparability, dict):
            continue
        if str(comparability.get("primary_objective", "")).strip().lower() != key:
            continue
        codes = comparability.get("warning_codes") or []
        if "MCI-002" not in codes:
            continue
        found.append(
            (
                str(getattr(trial, "trial_id", "")),
                int(comparability.get("examples_with_primary_metric") or 0),
                int(comparability.get("total_examples") or 0),
            )
        )
    return found


# Zero-span tolerance mirroring normalize_value()'s normative epsilon in
# objectives.py (``abs(max - min) < 1e-9``): an objective whose observed span is
# below this normalizes to a constant 0.5 on every trial, so its weight becomes a
# fixed additive term that cannot change the argmax. Using selection's OWN span
# test makes the #1832 inertness warning provably equivalent to actual inertness.
_OBJECTIVE_ZERO_SPAN_EPSILON = 1e-9
# Marker ``_abandon_optuna_trial`` stamps on the trials it appends to the result
# without ever evaluating them. Mirrors the same marker
# ``MaxTrialsStopCondition`` excludes from the execution budget
# (``stop_conditions.py``); that one is a private class attribute of an
# unrelated stop condition, so it is not importable as a shared constant —
# writer and reader are kept in sync here instead.
_ABANDONED_TRIAL_METADATA_KEY = "abandoned"


def _safe_exception_text(exc: BaseException) -> str:
    """``str(exc)`` for an exception whose ``__str__`` may itself raise (#2029).

    The failure handler renders the caught exception twice — once into the
    ``logger.error`` diagnostic and once into the ``OptimizationError`` wrapper
    message. Both are f-string conversions, i.e. calls into user-controlled
    code: a dataclass-y exception whose ``__str__`` dereferences a half-built
    attribute raises from inside the handler, and that formatting error then
    *replaces* the real optimization failure the caller was about to receive.

    Boundary (same as ``_attach_sync_session_id``): only ``Exception`` is
    absorbed. A ``__str__`` that raises ``KeyboardInterrupt`` / ``SystemExit``
    is the interpreter or the user asking to stop, and a text-formatting helper
    must not be the thing that swallows that.
    """
    try:
        return str(exc)
    except Exception:
        pass
    # Never re-enter user code: ``type(exc).__name__`` reads the class, not the
    # instance, so it cannot run the same broken ``__str__`` again.
    try:
        return f"<unprintable {type(exc).__name__}>"
    except Exception:
        return "<unprintable exception>"


def _successful_trial_metric_names(trials: Sequence[TrialResult]) -> list[str]:
    metric_names: set[str] = set()
    for trial in trials:
        if not trial.is_successful:
            continue
        metrics = trial.metrics or {}
        metric_names.update(str(name) for name in metrics)
    return sorted(metric_names)


def _objective_metric_never_measured(
    trials: Sequence[TrialResult],
    objective: str,
) -> bool:
    saw_any_metric = False
    for trial in trials:
        if not trial.is_successful:
            continue
        metrics = trial.metrics or {}
        if metrics:
            saw_any_metric = True
        if objective in metrics:
            return False
    return saw_any_metric


_CONNECTION_FAILURE_MARKERS = (
    "connection error",
    "connectionerror",
    "connecterror",
    "connection refused",
    "connection reset",
    "connection attempts failed",
    "connection aborted",
    "name resolution",
    "name or service not known",
    "nodename nor servname",
    "getaddrinfo",
    "econnrefused",
    "econnreset",
    "network is unreachable",
    "timed out connecting",
    "connect timeout",
    "connecttimeout",
)


def _trial_error_texts(trial: Any) -> list[object]:
    """Trial-level and per-example error texts (the root cause is per example)."""
    texts: list[object] = [getattr(trial, "error_message", None)]
    metadata = getattr(trial, "metadata", None)
    rows = metadata.get("example_results") if isinstance(metadata, dict) else None
    if isinstance(rows, list):
        texts.extend(r.get("error_message") for r in rows if isinstance(r, dict))
    return texts


def _is_connection_failure(error_message: object) -> bool:
    """Whether a trial error text looks like a network/connection failure."""
    if not isinstance(error_message, str):
        return False
    lowered = error_message.lower()
    return any(marker in lowered for marker in _CONNECTION_FAILURE_MARKERS)


def _format_unmatched_objective_warning(
    objective: str,
    available_metric_names: Sequence[str],
) -> tuple[str, str | None]:
    suggestion = None
    matches = get_close_matches(
        objective, list(available_metric_names), n=1, cutoff=0.6
    )
    if matches:
        suggestion = matches[0]

    available = ", ".join(available_metric_names) if available_metric_names else "none"
    suggestion_text = f" Did you mean '{suggestion}'?" if suggestion else ""
    return (
        f"No winner: objective metric '{objective}' was never measured in any "
        "successful trial; best_config is None. "
        f"Available metrics: {available}.{suggestion_text}",
        suggestion,
    )


def _detect_inert_constant_objectives(
    eligible_trials: Sequence[TrialResult],
    schema: ObjectiveSchema,
) -> list[str]:
    """Return declared weighted objectives that are inert because constant (#1832).

    An objective is inert when it is (a) declared with a nonzero normalized
    weight, (b) matched/measured — present and finite on *every* ranking-eligible
    trial — and (c) uniformly constant across that set (every trial's value equal
    within float tolerance). Such an objective's weight cannot change which config
    ranks best, so weighted selection silently collapses onto the remaining
    objective(s).

    ``eligible_trials`` MUST be the exact ranking-eligible set that selection
    ranked over (``SelectionResult.ranking_eligible_trial_ids``), not a re-derived
    set. Runs with fewer than two eligible trials are degenerate — every objective
    is trivially "constant" when there was no choice to make — and never warn.

    Constancy uses selection's OWN zero-span criterion — ``abs(max - min) < 1e-9``
    (``_OBJECTIVE_ZERO_SPAN_EPSILON``), the same absolute span test
    ``normalize_value`` (objectives.py) uses to collapse an objective to a constant
    0.5. This makes the warning provably equivalent to the objective being inert in
    selection: exact ``0.0``-valued objectives (the motivating case) are flagged,
    and a relatively-close-but-large-span objective is never falsely flagged.
    """
    if len(eligible_trials) < 2:
        return []
    inert: list[str] = []
    for obj in schema.objectives:
        if schema.get_normalized_weight(obj.name) <= 0:
            continue
        values: list[float] = []
        fully_matched = True
        for trial in eligible_trials:
            value = coerce_finite_objective_score(trial.get_metric(obj.name))
            if value is None:
                fully_matched = False
                break
            values.append(value)
        if not fully_matched or len(values) < 2:
            continue
        if abs(max(values) - min(values)) < _OBJECTIVE_ZERO_SPAN_EPSILON:
            inert.append(obj.name)
    return inert


def _format_inert_objective_warning(
    inert_objectives: Sequence[str],
    all_objective_names: Sequence[str],
    constant_value: float,
) -> str:
    inert_list = ", ".join(f"'{name}'" for name in inert_objectives)
    remaining = [name for name in all_objective_names if name not in inert_objectives]
    remaining_text = (
        ", ".join(f"'{name}'" for name in remaining)
        if remaining
        else "no other objectives"
    )
    plural = "objectives" if len(inert_objectives) > 1 else "objective"
    were = "were" if len(inert_objectives) > 1 else "was"
    return (
        f"Weighted {plural} {inert_list} {were} uniformly constant "
        f"(value {constant_value:g}) across every ranking-eligible trial, so the "
        "declared weight had no effect on best_config: the run effectively "
        f"optimized only {remaining_text}. This happens when an objective binds "
        "to a genuinely uniform measurement — e.g. cost/latency = 0 on a "
        "no-LLM-scored, free, or unpriceable-model run. Real priced runs whose "
        "cost/latency varies across configs are unaffected."
    )


# Read from the dataclass rather than re-typed here: if the default ever changes,
# this follows it instead of silently starting to send the old value as if it were
# meaningful.
_DEFAULT_NORMALIZATION = next(
    (
        f.default
        for f in dataclasses.fields(ObjectiveDefinition)
        if f.name == "normalization"
    ),
    "min_max",
)


@dataclasses.dataclass
class _WinnerStabilityAttempt:
    """Mutable per-rerun state shared by the winner-stability helpers."""

    trial_id: str
    permit: Permit | None = None
    trial: TrialResult | None = None
    dispatched: bool = False
    accounted: bool = False
    accounting_task: asyncio.Task[float | None] | None = None

    def mark_dispatched(self) -> None:
        """Record the lifecycle's actual evaluator-dispatch boundary."""
        self.dispatched = True


def _resolve_objective_metric(objective: Any, metrics: dict[str, Any]) -> Any:
    """Resolve one objective's raw metric value, applying aliases and the cost fallback."""
    metric_value = metrics.get(objective)
    # Fallback for common objective aliases
    if metric_value is None and objective in {"accuracy", "success_rate"}:
        metric_value = metrics.get("accuracy") or metrics.get("success_rate")
    # The per-config ``cost`` metric can be decoupled from the real spend
    # (provider/meta-reported total) and arrive missing or 0.0 while
    # ``total_cost`` is correct. A ``minimize cost`` objective pinned at 0
    # is inert — every config looks free — so prefer ``total_cost`` when
    # the ``cost`` metric is absent or zero (#1423). ``total_cost`` is the
    # SDK's authoritative aggregate cost and is never wrongly zeroed.
    if objective == "cost" and not metric_value:
        total_cost = metrics.get("total_cost")
        if total_cost:
            metric_value = total_cost
    if metric_value is None and objective in {"cost", "latency", "error"}:
        metric_value = metrics.get(objective, 0.0)
    return metric_value


# Non-recoverable categories get priority so we don't offer "resume" on
# insufficient funds just because rate_limit happened to come first.
_VENDOR_CATEGORY_PRIORITY = {
    VendorErrorCategory.AUTHENTICATION: 0,
    VendorErrorCategory.INSUFFICIENT_FUNDS: 1,
    VendorErrorCategory.QUOTA_EXHAUSTED: 2,
    VendorErrorCategory.SERVICE_UNAVAILABLE: 3,
    VendorErrorCategory.RATE_LIMIT: 4,
}


def _vendor_category_rank(category: VendorErrorCategory) -> int:
    return _VENDOR_CATEGORY_PRIORITY.get(category, len(_VENDOR_CATEGORY_PRIORITY))


def _classify_vendor_pause(payload: VendorPauseError) -> VendorErrorCategory | None:
    from traigent.core.exception_handler import classify_vendor_error

    if payload.category is not None:
        return payload.category
    # category is declared optional; cascade through original_error
    # then the message so an opaquely-wrapped original doesn't drop
    # the trial from the vendor count.
    if payload.original_error is not None:
        category = classify_vendor_error(payload.original_error)
        if category is not None:
            return category
    return classify_vendor_error(RuntimeError(str(payload)))


def _classify_batch_vendor_error(r: PermittedTrialResult) -> VendorErrorCategory | None:
    from traigent.core.exception_handler import classify_vendor_error

    payload = getattr(r, "result", r)
    if isinstance(payload, VendorPauseError):
        return _classify_vendor_pause(payload)
    if isinstance(payload, Exception):
        return classify_vendor_error(payload)
    if (
        isinstance(payload, TrialResult)
        and payload.status == TrialStatus.FAILED
        and payload.error_message
    ):
        return classify_vendor_error(RuntimeError(payload.error_message))
    return None


_NON_LLM_MODEL_KEYS = frozenset(
    {
        "embedding_model",
        "embedder_model",
        "embed_model",
        "rerank_model",
        "reranker_model",
    }
)


def _deterministic_fill(definition: Any) -> tuple[bool, Any]:
    """Deterministic value for a tuned variable with no default, if one exists.

    Categorical: first declared value. Range: lower bound (the first point of
    the step grid). Anything else has no fill.
    """
    if isinstance(definition, (list, tuple)) and definition:
        # A list is a categorical; a (low, high) tuple is a range. Either way
        # the first element is the deterministic fill.
        return True, definition[0]
    if isinstance(definition, dict):
        if "low" in definition and "high" in definition:
            return True, definition["low"]
        for key in ("choices", "values"):
            values = definition.get(key)
            if isinstance(values, (list, tuple)) and values:
                return True, values[0]
    return False, None


async def _release_permit_after_parallel_error(orchestrator: Any, permit: Any) -> None:
    # Release permit on any exception to prevent stranding
    # (only if permit is still active - wasn't already released)
    if permit.active and orchestrator.cost_enforcer is not None:
        await orchestrator.cost_enforcer.release_permit_async(permit)
        logger.debug(
            "Released permit %d after exception in _process_parallel_results",
            permit.id,
        )


def _record_interrupted_parallel_batch(
    orchestrator: Any,
    scheduled_configs: list[dict[str, Any]],
    results: list[PermittedTrialResult],
    batch_start: int,
) -> None:
    # #3234: pair every started trial of the batch, real result first.
    for offset, (cfg, permitted) in enumerate(
        zip(scheduled_configs, results, strict=False)
    ):
        orchestrator._remember_trial_result(
            batch_start + offset,
            orchestrator._trial_result_from_parallel_item(
                permitted.result, cfg, f"trial_{batch_start + offset}"
            ),
        )
        orchestrator._notify_interrupted_trial(batch_start + offset, cfg)


class OptimizationOrchestrator:
    """Orchestrates the optimization process.

    Coordinates between optimizers and evaluators to run optimization trials,
    track progress, and manage the overall optimization lifecycle.
    """

    def __init__(
        self,
        optimizer: BaseOptimizer,
        evaluator: BaseEvaluator,
        max_trials: int | None = None,
        max_total_examples: int | None = None,
        timeout: float | None = None,
        callbacks: list[Callable[..., Any]] | None = None,
        config: TraigentConfig | None = None,
        parallel_trials: int | None = None,
        objectives: Sequence[str | None] | None = None,
        objective_schema: ObjectiveSchema | None = None,
        metric_registry: MetricRegistry | None = None,
        workflow_traces_tracker: WorkflowTracesTracker | None = None,
        use_versioned_logger: bool = False,
        file_version: str = "2",
        **kwargs: Any,
    ) -> None:
        """Initialize optimization orchestrator.

        Keyword Args:
            default_config: Optional baseline configuration evaluated once before
                optimizer-driven suggestions. Counts toward max_trials.
            workflow_traces_tracker: Optional tracker for collecting and submitting
                workflow spans to the backend for visualization.
        """

        self._initialized = False
        validate_constructor_arguments(
            optimizer,
            evaluator,
            max_trials,
            max_total_examples,
            timeout,
        )
        # Validated above; an integer scalar such as numpy.int64 becomes an int.
        max_trials = None if max_trials is None else int(max_trials)

        self.optimizer = optimizer
        self.evaluator = evaluator
        self._max_trials = max_trials
        # Store the normalised int so 3.0 behaves exactly like 3 (Traigent#2898).
        self._max_total_examples = (
            validate_positive_int("max_total_examples", max_total_examples)
            if max_total_examples is not None
            else None
        )
        self.timeout = timeout
        self.traigent_config = config or TraigentConfig()
        self.config = kwargs
        self.parallel_trials = normalize_parallel_trials(parallel_trials)
        self.parallel_execution_manager = ParallelExecutionManager(
            parallel_trials=self.parallel_trials,
        )
        self.progress_manager = ProgressManager(
            total_trials=self._expected_total_trials(
                optimizer,
                max_trials,
                extra_trials=1 if kwargs.get("default_config") else 0,
            ),
            algorithm_name=optimizer.__class__.__name__,
            objectives=(
                [obj for obj in objectives if obj is not None] if objectives else None
            ),
            log_interval=PROGRESS_LOG_INTERVAL,
        )

        raw_constraints = kwargs.pop("constraints", None)
        raw_safety_constraints = kwargs.pop("safety_constraints", None)
        default_config = kwargs.pop("default_config", None)
        combined_constraints = list(raw_constraints or [])
        combined_constraints.extend(raw_safety_constraints or [])
        # _init_constraints excludes mode == "soft" constraints (every
        # safety_constraints entry) from the hard pre/post-eval lists below, so
        # combining the two lists here is safe: a safety constraint never reaches
        # enforce_constraints and cannot fail a trial on its own.
        self._init_constraints(combined_constraints)
        # Kept separately (not just via _constraints_post_eval) so
        # _configure_stop_conditions can wire the statistical chance-constraint
        # halt (SafetyConstraintStopCondition, stop_reason="safety_constraint")
        # in addition to the per-trial reject/accept behavior above.
        self._safety_constraints: list[SafetyConstraint | CompoundSafetyConstraint] = (
            list(raw_safety_constraints or [])
        )

        self.objectives, self.objective_schema = prepare_objectives(
            objectives, objective_schema
        )

        # TVL 0.9 tie-breaker and promotion gate configuration
        self._tie_breakers: dict[str, TieBreaker] = (
            kwargs.pop("tie_breakers", None) or {}
        )
        self._promotion_gate: PromotionGate | None = kwargs.pop("promotion_gate", None)
        self._warm_start_from: str | None = kwargs.pop("warm_start_from", None)
        # Per-run narrative, read at session-create time. Held as instance state
        # (like _warm_start_from) rather than optimize() parameters so the public
        # optimize() signature — which test doubles and callers mirror — is unchanged.
        self._run_title: str | None = kwargs.pop("run_title", None)
        self._run_description: str | None = kwargs.pop("run_description", None)
        self._agent_key: str | None = kwargs.pop("agent_key", None)
        # Content-less session options (group 1); None unless optimize() set them.
        self._content_less: Any = kwargs.pop("content_less", None)
        # Crew declaration (set by OptimizedFunction; content, session metadata only)
        # and the closed binding the backend answered with.
        self.crew_declaration: Any = None
        self.crew_binding: Any = None
        # Best-config environment whose agent head is captured at step start,
        # and the promotion precondition captured for the current run.
        self.head_environment: str | None = None
        self.head_environment_explicit: bool = False
        # Identity the development log is stamped with (set by OptimizedFunction),
        # so auto-discovery loads only artifacts that are this function's.
        self.head_function_ref: str | None = None
        self.head_config_id: str | None = None
        self._promotion_precondition: dict[str, Any] | None = None
        self._smart_pruning: dict[str, Any] | None = kwargs.pop("smart_pruning", None)
        self._config_metrics_history: dict[str, dict[str, list[float]]] = {}
        self._incumbent_config_hash: str | None = None
        # config hash -> the closed promotion decision last made for that candidate
        # (additive record; nothing here changes which config wins).
        self._promotion_decisions: dict[str, str] = {}

        # Multi-agent configuration
        self._agent_configuration = self._init_agent_configuration(kwargs)

        # Derive band_target from objective_schema if available
        self._band_target = self._compute_band_target()

        self._default_config: dict[str, Any] | None = None
        self._default_config_used = False
        self._init_default_config(default_config)
        # User-supplied starting configs (issue #1665), run after the baseline.
        self._seed_configs: list[dict[str, Any]] = []

        self.use_versioned_logger = use_versioned_logger
        self.file_version = file_version

        self._configure_evaluator_execution_mode()

        self.callback_manager = CallbackManager(
            cast(list[OptimizationCallback] | None, callbacks) if callbacks else None
        )
        self.metric_registry = (
            metric_registry.clone() if metric_registry is not None else clone_registry()
        )

        self._workflow_traces_tracker: WorkflowTracesTracker | None = (
            workflow_traces_tracker
        )

        self._backend_client: BackendIntegratedClient | None = None
        self.backend_client = self._initialize_backend_client()
        self._initialize_runtime_state()
        self.artifact_fingerprints: dict[str, str | None] | None = None
        self.fingerprint_meta: dict[str, Any] | None = None
        self.evaluator_definition_id: str | None = None
        # ecd1 digest of the scorer that actually runs; set by OptimizedFunction
        # only for origin ``code`` (see traigent.utils.artifact_fingerprints).
        self.evaluator_code_digest: str | None = None
        # Explicit stable dataset identity (EvaluationOptions.dataset_id), set by
        # OptimizedFunction after construction like evaluator_definition_id.
        self.dataset_id: str | None = None
        # ``ExampleUpload`` of a run with ``upload_examples`` on, else None.
        self.example_upload: Any = None
        self.task_type: str | None = None

        # Interactive pause prompt adapter (None in non-interactive environments)
        from traigent.core.exception_handler import (
            PausePromptAdapter,
            TerminalPausePrompt,
        )

        self._prompt_adapter: PausePromptAdapter | None = (
            TerminalPausePrompt() if sys.stdin.isatty() else None
        )

        # Workflow trace manager for span collection and backend submission
        self._workflow_trace_manager = WorkflowTraceManager(
            workflow_traces_tracker=workflow_traces_tracker,
            backend_client=self.backend_client,
            function_descriptor=None,  # Set later in _initialize_optimization_run
            optimizer_config_space=(
                self.optimizer.config_space if self.optimizer.config_space else {}
            ),
            max_trials=self.max_trials,
            optimizer_class_name=self.optimizer.__class__.__name__,
            optimization_id=self._optimization_id,
        )
        self._register_declared_workflow_trace_nodes()

        self.backend_session_manager = BackendSessionManager(
            backend_client=self.backend_client,
            traigent_config=self.traigent_config,
            objectives=self.objectives,
            objective_schema=self.objective_schema,
            optimizer=self.optimizer,
            optimization_id=self._optimization_id,
            optimization_status=self._status,
            smart_pruning=self._smart_pruning,
            require_run_id=self.config.get("require_run_id"),
        )

        self.cache_policy_handler = CachePolicyHandler(
            traigent_config=self.traigent_config,
            optimizer=self.optimizer,
        )
        self._function_descriptor: FunctionDescriptor | None = None

        logger.debug(
            f"Created orchestrator with {optimizer.__class__.__name__} "
            f"and {evaluator.__class__.__name__}, {len(callbacks or [])} callbacks"
        )

        self._configure_stop_conditions()
        estimated_input_tokens, estimated_output_tokens = (
            self._extract_estimated_tokens_per_example(
                getattr(self.evaluator, "optimization_spec", None)
            )
        )

        self._cost_estimator = CostEstimator(
            cost_enforcer=self.cost_enforcer,
            max_trials=self._max_trials,
            max_total_examples=self._max_total_examples,
            model_name=self.traigent_config.model,
            candidate_models=self._extract_model_candidates_from_config_space(
                getattr(self.optimizer, "config_space", None)
            ),
            estimated_input_tokens_per_example=estimated_input_tokens,
            estimated_output_tokens_per_example=estimated_output_tokens,
            estimated_calls_per_example=self._estimated_calls_per_example,
            configured_max_output_tokens=(
                self._extract_max_output_tokens_from_config_space(
                    getattr(self.optimizer, "config_space", None)
                )
            ),
            max_output_tokens_key=self._max_output_tokens_key(
                getattr(self.optimizer, "config_space", None)
            ),
        )

        self._trial_lifecycle = TrialLifecycle(self)
        self._initialized = True

    @staticmethod
    def _extract_raw_model_candidates(definition: Any) -> Sequence[Any] | None:
        """Extract raw candidate values from a config-space definition."""
        if isinstance(definition, str):
            return (definition,)
        if isinstance(definition, Sequence) and not isinstance(
            definition, (str, bytes, bytearray)
        ):
            return definition
        if not isinstance(definition, dict):
            return None

        values = definition.get("values")
        if isinstance(values, str):
            return (values,)
        if isinstance(values, Sequence) and not isinstance(
            values, (str, bytes, bytearray)
        ):
            return values
        return None

    @staticmethod
    def _normalize_model_candidates(
        raw_candidates: Sequence[Any] | None,
    ) -> tuple[str, ...]:
        """Normalize candidate model values into a deduplicated tuple."""
        if raw_candidates is None:
            return ()
        return tuple(
            dict.fromkeys(
                candidate.strip()
                for candidate in raw_candidates
                if isinstance(candidate, str) and candidate.strip()
            )
        )

    @staticmethod
    def _extract_model_candidates_from_config_space(
        config_space: dict[str, Any] | None,
    ) -> tuple[str, ...]:
        """Extract model candidates from optimizer config space for estimation.

        Every model-bearing key is read, not just ``model``/``model_name``: the
        estimate is an upper bound, so a cascade's ``expert_model`` arm must be
        priced too (#2807). The fixed keys (``model``, ``model_name``,
        ``model_id``, ``engine``) are always kept, so an unpriced value is
        refused by the preflight. Values under a user ``*_model`` knob may be
        free non-LLM models (embeddings, rerankers); those without a known
        price are left out, and the keys are named in a log line. Only the
        explicit non-LLM names in ``_NON_LLM_MODEL_KEYS`` are left out; any
        other unpriced ``*_model`` value stays so the conservative fallback
        fires (a paid but unknown ``expert_model`` must not start a run).
        """
        if not isinstance(config_space, dict):
            return ()

        from traigent.utils.cost_calculator import (  # noqa: PLC0415
            find_models_missing_price_coverage,
        )

        candidates: list[str] = []
        left_out_keys: list[str] = []
        for key, definition in config_space.items():
            fixed = is_model_config_key(key)
            if not (fixed or is_model_suffix_key(key)):
                continue
            values = OptimizationOrchestrator._normalize_model_candidates(
                OptimizationOrchestrator._extract_raw_model_candidates(definition)
            )
            if not fixed and values and str(key).strip().lower() in _NON_LLM_MODEL_KEYS:
                unpriced = set(find_models_missing_price_coverage(values))
                if unpriced:
                    left_out_keys.append(str(key))
                values = tuple(v for v in values if v not in unpriced)
            candidates.extend(values)
        if left_out_keys:
            logger.info(
                "Cost estimate leaves out unpriced values under non-LLM model keys: %s",
                ", ".join(left_out_keys),
            )
        return tuple(dict.fromkeys(candidates))

    @staticmethod
    def _positive_int_candidates(definition: Any) -> list[int]:
        """Positive ints in one cap definition (a scalar, sequence or range dict)."""
        if isinstance(definition, dict):
            definition = definition.get("values", definition.get("high"))
        raw = (
            definition
            if isinstance(definition, Sequence)
            and not isinstance(definition, (str, bytes, bytearray))
            else (definition,)
        )
        return [
            v for v in raw if isinstance(v, int) and not isinstance(v, bool) and v > 0
        ]

    @staticmethod
    def _extract_max_output_tokens_with_key(
        config_space: dict[str, Any] | None,
    ) -> tuple[int, str] | None:
        """Largest output-token cap in the config space and the key it came from.

        Every spelling of the cap counts (``max_tokens`` plus the provider
        aliases), and the maximum over all of them is used so the pre-run
        estimate is never below a cap the run may actually apply (#2815).
        """
        if not isinstance(config_space, dict):
            return None
        best: tuple[int, str] | None = None
        for key in OUTPUT_TOKEN_CAP_KEYS:
            for v in OptimizationOrchestrator._positive_int_candidates(
                config_space.get(key)
            ):
                if best is None or v > best[0]:
                    best = (v, key)
        return best

    @staticmethod
    def _max_output_tokens_key(config_space: dict[str, Any] | None) -> str | None:
        found = OptimizationOrchestrator._extract_max_output_tokens_with_key(
            config_space
        )
        return found[1] if found else None

    @staticmethod
    def _extract_max_output_tokens_from_config_space(
        config_space: dict[str, Any] | None,
    ) -> int | None:
        """Largest output-token cap value in the config space, or None."""
        found = OptimizationOrchestrator._extract_max_output_tokens_with_key(
            config_space
        )
        return found[0] if found else None

    @staticmethod
    def _extract_estimated_tokens_per_example(
        optimization_spec: dict[str, Any] | None,
    ) -> tuple[int | None, int | None]:
        """Extract per-example token estimate from hybrid optimization metadata."""
        if not isinstance(optimization_spec, dict):
            return (None, None)

        estimate = optimization_spec.get("estimated_tokens_per_example")
        if not isinstance(estimate, dict):
            return (None, None)

        def _normalize(key: str) -> int | None:
            value = estimate.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
            return None

        return (_normalize("input_tokens"), _normalize("output_tokens"))

    def _init_constraints(
        self, raw_constraints: list[Callable[..., bool]] | None
    ) -> None:
        """Initialize pre and post evaluation constraints.

        A constraint whose ``mode`` attribute is ``"soft"`` (the statistical
        chance-constraint family -- see ``traigent.api.safety.SafetyConstraint``)
        is never added to ``_constraints_pre_eval``/``_constraints_post_eval``:
        those lists feed ``enforce_constraints``, which raises on a single
        failure and fails the trial. A soft constraint's per-trial outcome is
        instead evidence for its own statistical stop condition
        (``SafetyConstraintStopCondition``, wired separately in
        ``_configure_stop_conditions``) -- one violating trial should not by
        itself end the run. A plain constraint callable has no ``mode``
        attribute and defaults to hard, unaffected by this check.
        """
        self._constraints_pre_eval: list[Callable[..., bool]] = []
        self._constraints_post_eval: list[Callable[..., bool]] = []
        if not raw_constraints:
            return
        for constraint in raw_constraints:
            if getattr(constraint, "mode", "hard") == "soft":
                continue
            if constraint_requires_metrics(constraint):
                self._constraints_post_eval.append(constraint)
            else:
                self._constraints_pre_eval.append(constraint)

    def _init_agent_configuration(
        self, kwargs: dict[str, Any]
    ) -> AgentConfiguration | None:
        """Initialize multi-agent configuration from kwargs."""
        explicit_agents: dict[str, AgentDefinition] | None = kwargs.pop("agents", None)
        agent_prefixes: list[str] | None = kwargs.pop("agent_prefixes", None)
        self._declared_trace_agents = dict(explicit_agents or {})
        self._declared_trace_agent_prefixes = list(agent_prefixes or [])
        agent_measures: dict[str, list[str]] | None = kwargs.pop("agent_measures", None)
        global_measures: list[str] | None = kwargs.pop("global_measures", None)
        tvl_parameter_agents: dict[str, str] | None = kwargs.pop(
            "tvl_parameter_agents", None
        )

        has_multi_agent_config = any(
            [
                explicit_agents,
                agent_prefixes,
                agent_measures,
                global_measures,
                tvl_parameter_agents,
            ]
        )
        if not has_multi_agent_config:
            return None

        parameter_agents = extract_parameter_agents(self.optimizer.config_space)
        if tvl_parameter_agents:
            merged_agents = dict(tvl_parameter_agents)
            merged_agents.update(parameter_agents)
            parameter_agents = merged_agents

        return cast(
            AgentConfiguration | None,
            build_agent_configuration(
                configuration_space=self.optimizer.config_space,
                explicit_agents=explicit_agents,
                agent_prefixes=agent_prefixes,
                agent_measures=agent_measures,
                global_measures=global_measures,
                parameter_agents=parameter_agents,
            ),
        )

    @staticmethod
    def _workflow_node_type_for_agent(agent: AgentDefinition) -> str:
        """Map public agent types to workflow graph node types."""

        if agent.agent_type in {"llm", "retriever", "router", "tool"}:
            return cast(str, agent.agent_type)
        return "agent"

    def _register_declared_workflow_trace_nodes(self) -> None:
        """Register declared multi-agent nodes in the workflow trace graph."""

        manager = getattr(self, "_workflow_trace_manager", None)
        if manager is None:
            return

        registered: set[str] = set()
        if self._agent_configuration is not None:
            for agent_id, agent in self._agent_configuration.agents.items():
                manager.register_node(
                    agent_id,
                    node_type=self._workflow_node_type_for_agent(agent),
                    display_name=agent.display_name,
                    tunable_params=list(agent.parameter_keys),
                    metadata={
                        "source": "declared_agent",
                        "measure_ids": list(agent.measure_ids),
                        "primary_model": agent.primary_model,
                        "order": agent.order,
                        "auto_inferred": self._agent_configuration.auto_inferred,
                    },
                )
                registered.add(agent_id)

        for prefix in getattr(self, "_declared_trace_agent_prefixes", []):
            if prefix in registered:
                continue
            manager.register_node(
                str(prefix),
                node_type="agent",
                metadata={"source": "agent_prefixes"},
            )

    def _compute_band_target(self) -> float | None:
        """Derive band_target from objective_schema if available."""
        if self.objective_schema is None or not self.objective_schema.objectives:
            return None
        primary_obj = self.objective_schema.objectives[0]
        if not hasattr(primary_obj, "band") or primary_obj.band is None:
            return None
        band = primary_obj.band
        if band.center is not None:
            return float(band.center)
        if band.low is not None and band.high is not None:
            return float((band.low + band.high) / 2.0)
        return None

    def _init_default_config(self, default_config: Any) -> None:
        """Initialize default config from provided value."""
        if isinstance(default_config, dict) and default_config:
            self._default_config = copy.deepcopy(default_config)
        elif default_config is not None:
            logger.debug(
                "Ignoring default_config with unexpected type: %s",
                type(default_config).__name__,
            )

    @staticmethod
    def _coerce_positive_limit(value: Any, *, name: str) -> float:
        limit = float(value)
        if limit <= 0:
            raise ValueError(f"{name} must be a positive number")
        return limit

    def _resolve_metric_limit_config(self) -> tuple[float | None, str | None, bool]:
        """Resolve metric_limit config."""
        raw_metric_limit = self.config.get("metric_limit")
        metric_include_pruned = bool(self.config.get("metric_include_pruned", True))

        if raw_metric_limit is not None:
            metric_name = self.config.get("metric_name")
            if metric_name is None:
                raise ValueError("metric_name is required when metric_limit is set")
            return (
                self._coerce_positive_limit(raw_metric_limit, name="metric_limit"),
                str(metric_name),
                metric_include_pruned,
            )

        return (None, None, metric_include_pruned)

    def _setup_convergence_condition(self) -> None:
        """Configure hypervolume-based convergence if specified in config."""
        convergence_metric = self.config.get("convergence_metric")
        convergence_window = self.config.get("convergence_window")
        convergence_threshold = self.config.get("convergence_threshold")

        if convergence_metric != "hypervolume_improvement":
            return
        if convergence_window is None or convergence_threshold is None:
            return
        if self.objective_schema is None:
            return

        directions = [obj.orientation for obj in self.objective_schema.objectives]
        if "band" in directions:
            logger.info(
                "Skipping hypervolume convergence: band objectives are not "
                "compatible with hypervolume computation"
            )
            return

        objective_names = [obj.name for obj in self.objective_schema.objectives]
        self._stop_condition_manager.add_convergence_condition(
            window=int(convergence_window),
            threshold=float(convergence_threshold),
            objective_names=objective_names,
            directions=cast(list[str], directions),
        )

    def _setup_cost_enforcer(self) -> None:
        """Initialize cost enforcer for cost limit enforcement."""
        cost_limit = self.config.get("cost_limit")
        cost_approved = normalize_cost_approved(self.config.get("cost_approved", False))
        cost_config = None
        if cost_limit is not None or cost_approved:
            # None means "use the default"; any provided value (including a
            # falsy 0) must pass config-time validation instead of being
            # silently coerced to the default (issue #1684 item 3).
            cost_config = CostEnforcerConfig(
                limit=(
                    DEFAULT_COST_LIMIT_USD
                    if cost_limit is None
                    else float(validate_cost_limit(cost_limit))
                ),
                approved=cost_approved,
                # A named cap refuses a completed trial that reports no cost
                # (stop-rules parity). Only the inherited default cap (no
                # cost_limit and no TRAIGENT_RUN_COST_LIMIT) keeps the
                # unknown-cost fallback.
                limit_explicit=(cost_limit is not None or run_cost_limit_env_is_set()),
                # The default unknown-cost trial cap honours its env override
                # on this path too; it used to fall back to 10 here.
                fallback_trial_limit=resolve_fallback_trial_limit(),
            )
        self.cost_enforcer = CostEnforcer(config=cost_config)
        # Declared calls-per-example lever (issue #1750): scales the rough
        # pre-trial figure used by the informational remaining-cost estimate
        # (it does not seed the in-run mean estimate). Resolved once here
        # (whether cost_config came from the block above or from env-loaded
        # defaults inside CostEnforcer) and reused for the pre-run estimator.
        self._estimated_calls_per_example = normalize_estimated_calls_per_example(
            self.config.get("estimated_calls_per_example")
        )
        if self._estimated_calls_per_example is not None:
            self.cost_enforcer.seed_estimated_cost_per_trial(
                self._estimated_calls_per_example
            )
        self.parallel_execution_manager.set_cost_enforcer(self.cost_enforcer)
        self._stop_condition_manager.register_cost_limit_condition(self.cost_enforcer)

    def _configure_stop_conditions(self) -> None:
        """Configure stop conditions and sample budget management."""
        raw_plateau_window = self.config.get("plateau_window")
        plateau_window = (
            validate_plateau_window(raw_plateau_window)
            if raw_plateau_window is not None
            else 0
        )
        plateau_epsilon = (
            float(self.config.get("plateau_epsilon", 1e-6) or 1e-6)
            if plateau_window > 0
            else None
        )
        samples_include_pruned = bool(self.config.get("samples_include_pruned", True))
        metric_limit, metric_name, metric_include_pruned = (
            self._resolve_metric_limit_config()
        )

        self._stop_condition_manager = StopConditionManager(
            max_trials=self._max_trials,
            max_samples=self._max_total_examples,
            samples_include_pruned=samples_include_pruned,
            plateau_window=plateau_window or None,
            plateau_epsilon=plateau_epsilon,
            objective_schema=self.objective_schema,
            metric_limit=metric_limit,
            metric_name=metric_name,
            metric_include_pruned=metric_include_pruned,
            semantic_saturation=self.config.get("semantic_saturation"),
            safety_constraints=self._safety_constraints,
        )

        self._setup_convergence_condition()
        self._setup_cost_enforcer()

        self._samples_include_pruned = samples_include_pruned
        self._sample_budget_manager: SampleBudgetManager | None = (
            SampleBudgetManager(
                self._max_total_examples,
                include_pruned=self._samples_include_pruned,
            )
            if self._max_total_examples is not None
            else None
        )

    @property
    def backend_client(self) -> BackendIntegratedClient | None:
        """Return the active backend client (may be None for local-only runs)."""

        return self._backend_client

    @backend_client.setter
    def backend_client(self, client: BackendIntegratedClient | None) -> None:
        self._backend_client = client
        if hasattr(self, "backend_session_manager") and self.backend_session_manager:
            self.backend_session_manager.update_backend_client(client)

    @backend_client.deleter
    def backend_client(self) -> None:
        self._backend_client = None
        if hasattr(self, "backend_session_manager") and self.backend_session_manager:
            self.backend_session_manager.update_backend_client(None)

    @property
    def trial_count(self) -> int:
        """Get the number of completed trials."""
        return len(self._trials)

    @property
    def agent_configuration(self) -> AgentConfiguration | None:
        """Get the agent configuration for multi-agent experiments.

        Returns None for single-agent experiments (no grouping needed).
        """
        return self._agent_configuration

    def _configure_evaluator_execution_mode(self) -> None:
        if hasattr(self.evaluator, "execution_mode"):
            self.evaluator.execution_mode = self.traigent_config.execution_mode

        # Register hybrid lifecycle manager for cleanup if present
        # (HybridAPIEvaluator exposes lifecycle_manager property)
        self._hybrid_lifecycle_manager = getattr(
            self.evaluator, "lifecycle_manager", None
        )

    def _initialize_backend_client(self) -> BackendIntegratedClient | None:
        """Initialize backend client. Delegates to BackendSessionManager."""
        if backend_egress_disabled(self.traigent_config):
            return None
        return BackendSessionManager.create_backend_client(self.traigent_config)

    def _is_cloud_brain_run(self) -> bool:
        """Whether this orchestrator is running cloud-brain guidance."""

        policy = policy_from_config(self.traigent_config)
        return bool(
            (policy_is_cloud_brain(policy) or policy_is_cloud_required(policy))
            and getattr(self.traigent_config, "result_source", None)
            == SOURCE_CLOUD_BRAIN
            and not backend_egress_disabled(self.traigent_config)
        )

    def _backend_optimization_strategy_for_run(self) -> dict[str, Any] | None:
        """Return the ``optimization_strategy`` payload for backend session-create.

        Traigent#2271: ALWAYS attaches canonical ``execution_options``
        (``algorithm`` + ``offline``, plus a non-secret external-evaluator
        marker when one is configured) for every backend-connected session —
        not only named cloud-required smart algorithms. TraigentBackend #3255
        labels each trial's mode from this session-level state
        (``optimization_strategy.execution_options``); without it a connected
        grid/random run defaulted to ``algorithm="auto"`` server-side and was
        mislabeled "hybrid" instead of "local". Mirrors the JS SDK
        (``traigent-js/src/optimization/hybrid.ts`` ``buildHybridOptimizationStrategy``),
        which always sends the same nested shape.

        Named cloud-required algorithms additionally keep the existing
        top-level backend engine selection (``{"algorithm": "optuna",
        "sampler": ...}``) — ``execution_options`` is merged in, never
        replacing those keys.

        Offline runs never reach here with effect: ``backend_session_manager
        .create_session`` short-circuits to a local-only session before this
        payload is ever sent (no new egress for ``offline=True``).
        """
        policy = policy_from_config(self.traigent_config)

        strategy: dict[str, Any] = {}
        if policy is not None and policy_is_cloud_required(policy):
            named_strategy = backend_optimization_strategy_for_algorithm(
                policy.algorithm
            )
            if named_strategy is None:
                raise ConfigurationError(
                    unsupported_backend_smart_algorithm_message(policy.algorithm)
                )
            strategy.update(named_strategy)

        strategy["execution_options"] = self._canonical_execution_options(policy)
        return strategy

    def _canonical_execution_options(self, policy: Any) -> dict[str, Any]:
        """Build the canonical ``execution_options`` the backend's typed
        session-create adapter reads (Traigent#2271):
        ``TraigentBackend src/shared_infrastructure/types/execution_mode.py``
        ``normalize_optimization_strategy_execution_surface`` /
        ``canonicalize_execution_surface``, storing ``execution_options`` on
        the session so #3255 can label every trial from it.
        """
        algorithm = policy.algorithm if policy is not None else "auto"
        offline = bool(policy.offline) if policy is not None else False
        options: dict[str, Any] = {"algorithm": algorithm, "offline": offline}
        external_evaluator = self._external_evaluator_marker()
        if external_evaluator is not None:
            options["external_evaluator"] = external_evaluator
        return options

    def _external_evaluator_marker(self) -> dict[str, str] | None:
        """Non-secret presence marker for a configured external-service
        evaluator, in the shape TraigentBackend's ``_normalize_hybrid_api_options``
        (same module) accepts.

        That adapter requires the nested object to carry a non-empty
        ``endpoint`` or ``transport_type`` — a bare boolean is rejected
        (raises ``... must be an object``) — so this sends only
        ``transport_type`` (a closed ``"http"``/``"mcp"``/``"auto"``
        selector, never a secret or an address) and never ``endpoint`` or
        ``auth_header``.
        """
        from traigent.evaluators.hybrid_api import HybridAPIEvaluator

        evaluator = self.evaluator
        if not isinstance(evaluator, HybridAPIEvaluator):
            return None
        return {"transport_type": evaluator.transport_type}

    def _optimizer_uses_remote_guidance(self) -> bool:
        """Whether the active optimizer would call remote next-trial guidance."""

        return bool(
            getattr(self.optimizer, "remote_service", None) is not None
            and callable(getattr(self.optimizer, "get_next_suggestion", None))
        )

    def _local_optimizer_planned_trials(self) -> int | None:
        """Trial count the LOCAL optimizer plans to run when unconstrained.

        Grid exposes ``total_combinations`` (the exhaustive cartesian size);
        random exposes its configured ``max_trials``. Returns None when the
        optimizer declares neither.
        """
        total = getattr(self.optimizer, "total_combinations", None)
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            return total
        configured = getattr(self.optimizer, "max_trials", None)
        if (
            isinstance(configured, int)
            and not isinstance(configured, bool)
            and configured > 0
        ):
            return configured
        return None

    def _planned_backend_max_trials(self) -> int | None:
        """Wire ``max_trials`` for backend session-create.

        #1938: for connected local-decision runs (grid/random with egress
        enabled) the backend is a tracking sink, not the sequencer — the wire
        budget must equal the PLANNED local trial count so server-side budget
        logic never under- or over-states the plan. The plan is the local
        optimizer's own count (exhaustive grid size / configured random count)
        bounded by the run's ``max_trials`` cap when one is set. Cloud-brain /
        cloud-required runs pass the user's value through untouched.
        """
        policy = policy_from_config(self.traigent_config)
        if (
            policy is None
            or policy.intent is not ExecutionIntent.LOCAL_ONLY
            or policy.offline
        ):
            return self.max_trials
        planned = self._local_optimizer_planned_trials()
        if planned is None:
            return self.max_trials
        if self.max_trials is None:
            return planned
        return min(self.max_trials, planned)

    def _initialize_runtime_state(self) -> None:
        self._trials: list[TrialResult] = []
        # Trials reused from a prior result by ``resume_from`` (#1697).
        self._resume_source: OptimizationResult | None = None
        self._resume_summary: dict[str, Any] | None = None
        self._resume_prefill: Any = None
        self._resume_prefill_token: Any = None
        # Known spend from opt-in winner-stability reruns. These reruns are
        # intentionally excluded from ``_trials`` and must therefore be carried
        # into both normal and cancellation result construction explicitly.
        self._winner_stability_accounted_cost = 0.0
        self._winner_stability_unmeasured_reruns = 0
        self._winner_stability_recorded_ids: dict[Any, Any] = {}
        # One entry per attempted rerun; ``None`` is an errored attempt (it
        # crashed or returned no per-example results).
        self._winner_stability_example_outcomes: list[dict[str, str] | None] = []
        self._winner_stability_example_collision = False
        # The backend session id for the active run. Read by the
        # certified-selection report guard to verify the incumbent's trial id
        # was backend-acknowledged before attesting a winner.
        self._active_session_id: str | None = None
        # RFC 0001 (knob bindings): optional resolver injecting Fixed/CVAR
        # values post-suggest, pre-validation. None => byte-identical legacy
        # behavior. Set via `orchestrator.knob_resolver = KnobResolver(...)`.
        self.knob_resolver: Any | None = None
        # Issue #1980: optional shared cumulative ExecutionBudget. None =>
        # byte-identical legacy behavior. NOT an __init__ param (same seam as
        # knob_resolver): set via `orchestrator.execution_budget = budget` AFTER
        # construction, then applied at run start by `_apply_execution_budget`.
        self.execution_budget: ExecutionBudget | None = None
        self._strict_withheld_promotions: list[str] = []
        self._certified_promotions = 0
        self._start_time: float | None = None
        self._status = OptimizationStatus.PENDING
        self._optimization_id = str(uuid.uuid4())
        # Content identity v1 snapshot for the run in progress (see optimize()).
        self._content_identity_run: Any = None
        self._reset_identity_completion()
        self._stop_reason: StopReason | None = None
        # #1404: bounded auto-retry budget for transient vendor errors (429/503)
        # before the run loop gives up. Cumulative per category so the run always
        # terminates. Opt-in via TRAIGENT_VENDOR_MAX_RETRIES (default 0 = off).
        self._vendor_retry_counts: dict[VendorErrorCategory, int] = {}
        # attempt ledgers of trials that ended in a vendor pause (no
        # TrialResult exists for them), kept so run totals include them.
        self._abandoned_vendor_attempts: list[dict[str, Any]] = []
        self._provider_call_attempts = 0
        self._provider_call_failures = 0
        self._provider_consecutive_call_failures = 0
        self._provider_failure_first_error: str | None = None
        self._provider_failure_category: str | None = None
        self._session_finalized = False
        self._logger: OptimizationLogger | None = None
        self._logger_v2: Any | None = None
        self._logger_facade = LoggerFacade()
        self._trials_prevented = 0
        self._examples_capped = 0
        self._cached_results_reused = 0
        self._cloud_guidance_client: Any | None = None
        self._ci_blocks = 0
        self._successful_trials = 0
        self._failed_trials = 0
        self._best_trial_cached: TrialResult | None = None
        # R3: (OptimizationResult, selection receipt) from the last result build.
        self._selection_receipt_binding: tuple[Any, dict[str, Any] | None] | None = None
        self._consumed_examples = 0
        # Lock for protecting shared state mutations during parallel trial execution
        self._state_lock = asyncio.Lock()

    def _warn_if_baseline_shrinks_grid(self) -> None:
        """Warn when the default_config baseline leaves grid points unevaluated.

        The baseline trial counts against ``max_trials``, so ``max_trials`` equal
        to the grid size silently drops the last grid point (#1808).
        """
        grid_size = getattr(self.optimizer, "total_combinations", None)
        max_trials = getattr(self, "max_trials", None)
        if (
            not isinstance(grid_size, int)
            or isinstance(grid_size, bool)
            or not isinstance(max_trials, int)
            or isinstance(max_trials, bool)
        ):
            return
        if max_trials < grid_size + 1:
            logger.warning(
                "default_config runs as an extra baseline trial that counts against "
                "max_trials=%d, so the %d-point grid will not be fully evaluated. "
                "Set max_trials >= %d to cover the whole grid.",
                max_trials,
                grid_size,
                grid_size + 1,
            )

    def _consume_default_config(self) -> dict[str, Any] | None:
        """Return the next fixed starting config, or None.

        The ``default_config`` baseline comes first (once), then any
        user-supplied ``seed_configs`` one per call (issue #1665). Every
        trial-start path already calls this, so seeds reach sequential and
        parallel runs alike.
        """
        if self._default_config_used:
            return self._consume_seed_config()

        self._default_config_used = True
        if not self._default_config:
            return self._consume_seed_config()

        baseline = self._complete_default_config()
        if baseline is None:
            return self._consume_seed_config()

        self._warn_if_baseline_shrinks_grid()

        # Keep optimizer trial counts aligned with max_trials when applicable.
        # Some optimizers (random/optuna) track an internal _trial_count and can
        # stop early if it isn't incremented for the baseline trial.
        if hasattr(self.optimizer, "_trial_count"):
            try:
                self.optimizer._trial_count += 1  # type: ignore[attr-defined]
            except Exception:
                logger.debug("Unable to increment optimizer trial count for baseline.")

        return baseline

    def _complete_default_config(self) -> dict[str, Any] | None:
        """The baseline with every tuned key present, or None to skip it (#3200).

        Keys the ``default_config`` lacks are filled from the configuration
        space itself, never from the optimizer, so the optimizer's own sequence
        and tried-hash accounting are unaffected: a Choices takes its first
        declared value; a range takes its lower bound (the first point of its
        step grid). A parameter with no deterministic fill, or a completed
        baseline that violates a pre-evaluation constraint, skips the baseline
        with one warning.
        """
        if self._default_config is None:
            # An explicit raise, not an assert: ``python -O`` strips asserts.
            raise OptimizationError(
                "default config baseline requested without a default_config"
            )
        baseline = copy.deepcopy(self._default_config)
        space = getattr(self.optimizer, "config_space", None)
        if not isinstance(space, dict):
            return baseline
        for name, definition in space.items():
            if name in baseline:
                continue
            found, value = _deterministic_fill(definition)
            if not found:
                logger.warning(
                    "Skipping the default_config baseline: parameter '%s' has no "
                    "default and no deterministic fill, so trial 1 would lack it.",
                    name,
                )
                return None
            baseline[name] = value
        try:
            satisfied = pre_trial_validate_config(baseline, self._constraints_pre_eval)
        except TVLConstraintError:
            satisfied = False
        if not satisfied:
            logger.warning(
                "Skipping the default_config baseline: the baseline completed from "
                "the configuration space violates a pre-evaluation constraint."
            )
            return None
        return baseline

    def set_seed_configs(self, seed_configs: list[dict[str, Any]]) -> None:
        """Queue validated seed configs to run before any optimizer suggestion.

        They run in order, after the ``default_config`` baseline (if any), and
        count toward ``max_trials``. The caller validates them against the
        configuration space (``traigent.core.seed_configs``).
        """
        for index, seed in enumerate(seed_configs):
            if not pre_trial_validate_config(seed, self._constraints_pre_eval):
                raise ValueError(
                    f"Seed config #{index} violates a pre-evaluation constraint "
                    "of this run."
                )
        self._seed_configs = [copy.deepcopy(c) for c in seed_configs]
        planned = self._max_trials
        baseline = 1 if self._default_config else 0
        if planned is not None and len(self._seed_configs) + baseline > planned:
            logger.warning(
                "%d seed config(s) plus the default_config baseline exceed "
                "max_trials=%d, so some seeds will not be evaluated.",
                len(self._seed_configs),
                planned,
            )

    def _consume_seed_config(self) -> dict[str, Any] | None:
        """Return the next queued seed config, or None when none are left."""
        if not self._seed_configs:
            return None
        # Keep local optimizers' internal trial counters aligned with
        # max_trials, exactly as for the baseline trial.
        if hasattr(self.optimizer, "_trial_count"):
            try:
                self.optimizer._trial_count += 1  # type: ignore[attr-defined]
            except Exception:
                logger.debug("Unable to increment optimizer trial count for seed.")
        seed = self._seed_configs.pop(0)
        # Tell local optimizers this point is spent so they never re-propose it
        # (same call resume_from uses for reused configs, #1697).
        mark = getattr(self.optimizer, "mark_config_evaluated", None)
        if callable(mark):
            try:
                mark(seed)
            except (ValueError, TypeError, KeyError, AttributeError):
                logger.warning("seed_configs: optimizer could not record a seed")
        return seed

    @property
    def status(self) -> OptimizationStatus:
        """Get the current optimization status."""
        return self._status

    @property
    def optimization_id(self) -> str:
        """Get the unique optimization ID."""
        return self._optimization_id

    @property
    def progress(self) -> float:
        """Get optimization progress as a percentage (0.0 to 1.0)."""
        if self.max_trials is None:
            # Unbounded runs have indeterminate completion percentage.
            return 0.0
        if self.max_trials == 0:
            # Explicit no-op optimization is immediately complete.
            return 1.0

        return min(self.trial_count / self.max_trials, 1.0)

    @property
    def best_result(self) -> TrialResult | None:
        """Get the best trial result so far."""
        if self._best_trial_cached is not None:
            return self._best_trial_cached

        rankable_trials = [trial for trial in self._trials if trial.is_successful]
        if not rankable_trials:
            return None

        # Find trial with best primary objective (assuming first objective is primary)
        if self.optimizer.objectives:
            primary_objective = self.optimizer.objectives[0]
            # Honor the declared orientation (issue #1959) so a minimize
            # objective whose name misses the heuristic patterns (e.g. 'brier',
            # 'spend', 'perplexity') is not misclassified as maximize.
            minimization = is_minimization_objective(
                primary_objective,
                orientation=(
                    self.objective_schema.get_orientation(primary_objective)
                    if self.objective_schema
                    else None
                ),
            )
            scored_trials = [
                (trial, score)
                for trial in rankable_trials
                if (
                    score := coerce_finite_objective_score(
                        trial.metrics.get(primary_objective)
                    )
                )
                is not None
            ]
            if not scored_trials:
                return None
            if minimization:
                best_trial = min(scored_trials, key=lambda item: item[1])[0]
            else:
                best_trial = max(scored_trials, key=lambda item: item[1])[0]
            self._best_trial_cached = best_trial
            return best_trial

        # If no objectives are defined, rankable_trials is known non-empty.
        return rankable_trials[-1]

    def _get_config_hash(self, config: dict[str, Any] | None) -> str:
        """Generate a hash for a configuration to track metrics across trials."""
        from traigent.utils.hashing import generate_config_hash

        result: str = generate_config_hash(config or {})
        return result

    def _track_trial_metrics(self, trial_result: TrialResult) -> str:
        """Track metrics for a trial result, grouped by config hash.

        Returns:
            The config hash for this trial.
        """
        config_hash = self._get_config_hash(trial_result.config)

        if config_hash not in self._config_metrics_history:
            self._config_metrics_history[config_hash] = {}

        # Add this trial's metrics to the history
        for metric_name, metric_value in (trial_result.metrics or {}).items():
            if isinstance(metric_value, (int, float)):
                if metric_name not in self._config_metrics_history[config_hash]:
                    self._config_metrics_history[config_hash][metric_name] = []
                self._config_metrics_history[config_hash][metric_name].append(
                    float(metric_value)
                )

        return config_hash

    def _has_sufficient_samples(
        self,
        candidate_metrics: dict[str, list[float]],
        incumbent_metrics: dict[str, list[float]],
        min_samples: int = 2,
    ) -> bool:
        """Check if both configs have enough samples for statistical comparison.

        Requires ALL objectives to have sufficient samples. This is intentional:
        epsilon-Pareto dominance testing requires complete metric data for all
        objectives to produce valid multi-objective comparisons. Partial data
        would lead to incorrect dominance conclusions.
        """
        objectives = self.optimizer.objectives or []
        return all(
            len(candidate_metrics.get(obj, [])) >= min_samples
            and len(incumbent_metrics.get(obj, [])) >= min_samples
            for obj in objectives
        )

    def _is_strict_evidence_mode(self) -> bool:
        """RFC 0001 §3.6 strict(M, c): the declared strict evidence modes.

        Disjuncts: promotion_policy.require_calibration ∨ chance_constraints
        ∨ a declared-governed CVAR in the resolved space (per-CVAR
        require_calibration, declaration-pinned certificate, or a
        certificate-backed / guaranteed-selection target). The per-CVAR
        disjuncts are GATE-INDEPENDENT: declaring a governed CVAR demands
        certificate-backed promotion evidence even when no promotion policy
        was configured. Governance is read from the resolver's DECLARED
        bindings (``has_governed_cvars``) — never inferred from runtime
        evidence; a duck-typed custom resolver without that method
        contributes no per-CVAR disjunct (declare strictness via the
        promotion policy in that case).
        """
        resolver = getattr(self, "knob_resolver", None)
        if resolver is not None:
            has_governed = getattr(resolver, "has_governed_cvars", None)
            if callable(has_governed) and has_governed():
                return True
        gate = self._promotion_gate
        if gate is None:
            return False
        policy = getattr(gate, "policy", None)
        if policy is None:
            return False
        if isinstance(policy, dict):
            # Defensive normalization: a raw dict policy must not silently
            # read as non-strict (it would then fail OPEN on gate errors).
            raw_policy = policy
            try:
                from traigent.tvl.models import PromotionPolicy

                policy = PromotionPolicy.from_dict(raw_policy)
            except Exception:
                # Unparseable policy declaring strict keys ⇒ fail CLOSED.
                return bool(
                    raw_policy.get("require_calibration")
                    or raw_policy.get("chance_constraints")
                )
        require_calibration = getattr(policy, "require_calibration", None)
        if require_calibration is not None and getattr(
            require_calibration, "enabled", False
        ):
            return True
        return bool(getattr(policy, "chance_constraints", None))

    def _build_session_objectives_payload(self) -> list[Any]:
        """Objectives for the session-create wire payload.

        With a declared ``ObjectiveSchema``, emit weighted objective dicts
        (``{"name", "orientation", "weight"}``) so the backend receives the
        user's weights (Traigent#1715); otherwise fall back to the bare
        metric-name list exactly as before.
        """
        if self.objective_schema is not None and self.objective_schema.objectives:
            return [
                self._session_objective_to_wire(objective)
                for objective in self.objective_schema.objectives
            ]
        return list(self.optimizer.objectives or [])

    @staticmethod
    def _session_objective_to_wire(objective: Any) -> dict[str, Any]:
        """One ObjectiveDefinition in the canonical session-create shape.

        This used to emit only name/orientation/weight, which silently dropped the
        band of a banded objective -- and the backend REJECTS an objective whose
        orientation is "band" with neither band nor bounds, so a banded objective
        declared through ObjectiveSchema failed at session create rather than
        optimizing wrongly (#304).

        normalization, unit and bounds are carried for the same reason: the backend
        now persists them (TraigentBackend#3394) and cannot recover a value the SDK
        never sent.
        """
        payload: dict[str, Any] = {
            "name": objective.name,
            "orientation": objective.orientation,
            "weight": objective.weight,
        }

        band = getattr(objective, "band", None)
        if band is not None and band.low is not None and band.high is not None:
            # Canonical BandTarget only -- additionalProperties is false on it, so
            # center/tol must not travel even though BandTarget accepts them as input.
            band_payload: dict[str, Any] = {"target": [band.low, band.high]}
            band_test = getattr(objective, "band_test", None)
            band_alpha = getattr(objective, "band_alpha", None)
            if band_test is not None:
                band_payload["test"] = band_test
            if band_alpha is not None:
                band_payload["alpha"] = band_alpha
            payload["band"] = band_payload

        # `normalization` defaults to "min_max", so sending it unconditionally would
        # echo a default the caller never set onto every objective. Send it only when
        # it carries information -- i.e. when it differs from the default.
        normalization = getattr(objective, "normalization", None)
        if normalization is not None and normalization != _DEFAULT_NORMALIZATION:
            payload["normalization"] = normalization

        unit = getattr(objective, "unit", None)
        if unit is not None:
            payload["unit"] = unit

        bounds = getattr(objective, "bounds", None)
        if bounds is not None and "band" not in payload:
            payload["bounds"] = list(bounds)

        return payload

    def _build_session_default_config_payload(self) -> dict[str, Any] | None:
        """``default_config`` for the session-create wire payload.

        ``@optimize(default_config=...)`` is materialized locally (see
        ``_init_default_config`` / ``_consume_default_config``) but was never
        placed on the session-create payload, so backend warm-start seed
        projection never saw the user's declared baseline and the
        persisted/returned ``default_config`` was always empty. Peek at the
        stored value (do not consume it — consumption is reserved for
        seeding the actual baseline trial) and project it read-only, exactly
        as declared, omitting it entirely when unset so the payload stays
        byte-identical for runs without a default_config.
        """
        if not self._default_config:
            return None
        return copy.deepcopy(self._default_config)

    def _build_wire_governance(
        self,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Project the declared governance onto the wire (RFC 0001 P8).

        promotion_policy: from the promotion gate's declared policy.
        tvl_governance: cvar names/types/governed flags from the resolver's
        DECLARED bindings (the same source _is_strict_evidence_mode trusts) —
        never runtime or calibrated state. Both None for ungoverned sessions
        so their wire payload stays byte-identical.
        """
        from traigent.cloud.governance import (
            build_tvl_governance,
            promotion_policy_to_wire,
        )

        gate = self._promotion_gate
        policy = getattr(gate, "policy", None) if gate is not None else None
        wire_policy = promotion_policy_to_wire(policy)

        wire_governance = None
        resolver = getattr(self, "knob_resolver", None)
        space = getattr(resolver, "_space", None) if resolver is not None else None
        if space is not None:
            wire_governance = build_tvl_governance(space)
        return wire_policy, wire_governance

    def _selection_receipt_for(self, result: Any) -> dict[str, Any] | None:
        """The R3 selection receipt built with ``result``, else ``None``.

        Identity-bound: a receipt is returned only for the exact
        ``OptimizationResult`` object whose selection produced it, so a
        result built elsewhere never carries another run's receipt.
        """
        binding = getattr(self, "_selection_receipt_binding", None)
        if not isinstance(binding, tuple) or len(binding) != 2:
            return None
        bound_result, receipt = binding
        return receipt if bound_result is result else None

    def _incumbent_backend_acknowledged(self, incumbent: Any) -> bool:
        # The report binds the winner to its BACKEND trial id. If the
        # incumbent's id was never minted+acknowledged by the backend (the
        # slot request or result submission failed), the server cannot bind
        # it — sending a report would be a 400 at best and an attestation of
        # an unbound winner at worst. Fail closed: send NO report (the
        # risk-register rule for the unbindable case).
        manager = getattr(self, "backend_session_manager", None)
        ack = (
            getattr(manager, "is_trial_backend_acknowledged", None) if manager else None
        )
        session_id = getattr(self, "_active_session_id", None)
        if callable(ack):
            if session_id is None or not ack(session_id, incumbent.trial_id):
                logger.debug(
                    "certified_selection withheld: incumbent trial %s is not "
                    "backend-acknowledged (unbindable)",
                    incumbent.trial_id,
                )
                return False
        return True

    @staticmethod
    def _collect_governed_certificates(
        resolver: Any, governed: list[str]
    ) -> dict[str, Any] | None:
        calibrated_inputs = getattr(resolver, "_calibrated_inputs", {}) or {}
        certificates: dict[str, Any] = {}
        for name in governed:
            certificate = getattr(calibrated_inputs.get(name), "certificate", None)
            if certificate is None:
                logger.debug(
                    "certified_selection withheld: governed cvar %s has no "
                    "certificate at finalize",
                    name,
                )
                return None
            certificates[name] = certificate
        return certificates

    def _build_certified_selection_report(self) -> dict[str, Any] | None:
        """Phase 8: the client-attested certified-selection finalize report.

        Built ONLY when every condition holds (mirror of the server's
        fail-closed rules so a 400 means a bug, not a flow): strict evidence
        mode, a certified incumbent exists, the resolver's DECLARED governed
        cvars are each backed by a CERTIFIED certificate with an issued
        hash. Any gap ⇒ None ⇒ the honest no-winner finalize. The incumbent's
        trial_id is the BACKEND id (trials are submitted under it), so the
        server can bind the winner to its own record.
        """
        if not self._is_strict_evidence_mode():
            return None
        # The FIRST trial seeds the incumbent as comparison initialization,
        # NOT as certification — terminal strict selection only names a
        # winner after >=1 explicit gate promotion (the _certified_promotions
        # guard in result assembly). Mirror it here so the wire report can
        # never overclaim a winner the SDK result itself refuses to certify.
        # An absent attribute reads 0 ⇒ fail closed.
        if not getattr(self, "_certified_promotions", 0):
            return None
        incumbent = self._best_trial_cached
        if incumbent is None or not getattr(incumbent, "trial_id", None):
            return None
        if not OptimizationOrchestrator._incumbent_backend_acknowledged(
            self, incumbent
        ):
            return None
        resolver = getattr(self, "knob_resolver", None)
        space = getattr(resolver, "_space", None) if resolver is not None else None
        if space is None:
            return None

        try:
            from traigent.knobs.bindings import Calibrated, is_governed
        except Exception:  # pragma: no cover - knobs is a hard dependency
            return None

        governed = [
            name
            for name, knob in dict(getattr(space, "knobs", {}) or {}).items()
            if isinstance(getattr(knob, "binding", None), Calibrated)
            and is_governed(knob.binding)
        ]
        if not governed:
            return None

        certificates = OptimizationOrchestrator._collect_governed_certificates(
            resolver, governed
        )
        if certificates is None:
            return None

        from traigent.cloud.governance import build_certified_selection

        return cast(
            dict[str, Any] | None,
            build_certified_selection(incumbent.trial_id, certificates),
        )

    def _withhold_promotion(self, reason: str) -> bool:
        """Fail closed: record + log a strict-mode withheld promotion."""
        self._strict_withheld_promotions.append(reason)
        logger.warning(
            "Strict evidence mode: promotion withheld (%s); "
            "no winner-by-objective fallback",
            reason,
        )
        return False

    def _handle_promotion_decision(
        self,
        decision: Any,
        candidate_trial: TrialResult,
    ) -> bool:
        """Handle the promotion decision from PromotionGate."""
        if decision.decision == "promote":
            logger.info(
                "PromotionGate: promoting candidate config (reason: %s)",
                decision.reason,
            )
            return True
        if decision.decision == "reject":
            logger.debug(
                "PromotionGate: rejecting candidate config (reason: %s)",
                decision.reason,
            )
            return False
        # "no_decision": strict evidence modes fail CLOSED — insufficient
        # evidence never promotes and never falls back to simple comparison
        # (RFC 0001 P7). Non-strict keeps the legacy simple comparison.
        if self._is_strict_evidence_mode():
            return self._withhold_promotion(f"gate no_decision: {decision.reason}")
        logger.debug(
            "PromotionGate: no decision, using simple comparison (reason: %s)",
            decision.reason,
        )
        return self._simple_is_better(candidate_trial)

    def _record_promotion(self, config_hash: str, decision: str) -> None:
        """Record the closed promotion decision for a candidate (additive; never raises)."""
        decisions = self.__dict__.setdefault("_promotion_decisions", {})
        decisions[config_hash] = decision

    def _promotion_without_gate(
        self, candidate_hash: str, candidate_trial: TrialResult
    ) -> bool:
        self._record_promotion(
            candidate_hash,
            "withheld_no_gate" if self._is_strict_evidence_mode() else "no_gate",
        )
        if self._is_strict_evidence_mode():
            # RFC 0001 §3.6: a declared-governed CVAR demands
            # certificate-backed promotion evidence; with no promotion
            # gate there is no certification machinery, so the raw
            # comparison MUST NOT promote (it would otherwise be counted
            # as a certified promotion by _update_best_trial_cache and
            # launder an uncertified winner — fail open).
            return self._withhold_promotion("no promotion gate in strict evidence mode")
        return self._simple_is_better(candidate_trial)

    def _promotion_gate_failed(
        self,
        candidate_hash: str,
        candidate_trial: TrialResult,
        e: Exception,
        decision: Any,
    ) -> bool:
        if decision is None:  # the gate itself failed (not the handling of its answer)
            self._record_promotion(candidate_hash, "gate_error")
        if self._is_strict_evidence_mode():
            # Gate exception fails CLOSED in strict modes (Rule 1: a
            # failing policy surface denies; it never silently degrades
            # to the permissive simple comparison).
            logger.exception(
                "PromotionGate evaluation failed in strict evidence "
                "mode; promotion withheld: %s",
                e,
            )
            return self._withhold_promotion(f"gate exception: {e}")
        logger.warning(
            "PromotionGate evaluation failed, using simple comparison: %s", e
        )
        return self._simple_is_better(candidate_trial)

    def _evaluate_promotion(
        self,
        candidate_hash: str,
        candidate_trial: TrialResult,
    ) -> bool:
        """Evaluate whether candidate should be promoted over incumbent.

        Uses PromotionGate for statistical evaluation when available and
        sufficient samples exist. Falls back to simple score comparison.

        Returns:
            True if candidate should become the new incumbent.
        """
        # If no promotion gate or no incumbent, use simple logic
        if self._promotion_gate is None:
            return self._promotion_without_gate(candidate_hash, candidate_trial)
        if self._incumbent_config_hash is None:
            self._record_promotion(candidate_hash, "no_incumbent")
            return True

        # Get metrics for both configs
        candidate_metrics = self._config_metrics_history.get(candidate_hash, {})
        incumbent_metrics = self._config_metrics_history.get(
            self._incumbent_config_hash, {}
        )

        # Check if we have sufficient samples for statistical comparison
        has_data = bool(candidate_metrics and incumbent_metrics)
        if not has_data or not self._has_sufficient_samples(
            candidate_metrics, incumbent_metrics
        ):
            self._record_promotion(candidate_hash, "insufficient_samples")
            if self._is_strict_evidence_mode():
                return self._withhold_promotion(
                    "insufficient samples for statistical comparison"
                )
            return self._simple_is_better(candidate_trial)

        # Use PromotionGate for statistical evaluation
        inc_metrics_seq = cast(dict[str, Sequence[float]], incumbent_metrics)
        cand_metrics_seq = cast(dict[str, Sequence[float]], candidate_metrics)
        decision: Any = None
        try:
            decision = self._promotion_gate.evaluate(
                incumbent_metrics=inc_metrics_seq,
                candidate_metrics=cand_metrics_seq,
            )
            self._record_promotion(candidate_hash, str(decision.decision))
            return self._handle_promotion_decision(decision, candidate_trial)
        except Exception as e:
            return self._promotion_gate_failed(
                candidate_hash, candidate_trial, e, decision
            )

    def _weighted_selection_schema(self) -> ObjectiveSchema | None:
        """Schema governing weighted incumbent ranking, or None for legacy.

        Mirrors the terminal-selection gate in ``result_selection`` (issue
        #1682): weighted ranking activates only for schemas with meaningful
        (non-uniform) weights over >1 non-banded objectives.
        """
        return resolve_weighted_selection_schema(self.objective_schema)

    def _weighted_is_better(
        self, schema: ObjectiveSchema, trial_result: TrialResult
    ) -> bool:
        """Compare candidate vs incumbent by the schema's weighted aggregate.

        Normalization uses the min-max ranges observed SO FAR (successful
        trials seen to date plus the incumbent and the candidate), matching
        terminal selection's observed-range normalization (issue #1682).
        Ranges evolve as trials arrive, so the incumbent comparison is
        recomputed under current ranges each time; live tracking is therefore
        an online approximation — the authoritative ``best_config`` comes
        from terminal selection over the full trial set.
        """
        observed: list[TrialResult] = [
            trial for trial in self._trials if trial.is_successful
        ]
        observed.append(trial_result)
        if self._best_trial_cached is not None:
            observed.append(self._best_trial_cached)
        ranges = observed_metric_ranges(
            observed, (obj.name for obj in schema.objectives)
        )

        new_weighted = schema.compute_weighted_score(
            trial_result.metrics or {}, ranges=ranges
        )
        if new_weighted is None or not math.isfinite(new_weighted):
            return False

        if self._best_trial_cached is None:
            return True

        current_weighted = schema.compute_weighted_score(
            self._best_trial_cached.metrics or {}, ranges=ranges
        )
        if current_weighted is None or not math.isfinite(current_weighted):
            return True

        if _primary_scores_tied(new_weighted, current_weighted):
            return self._secondary_tie_breaks_incumbent(
                trial_result, self.optimizer.objectives[0]
            )
        return bool(new_weighted > current_weighted)

    def _simple_is_better(self, trial_result: TrialResult) -> bool:
        """Check if trial_result is better than current best using simple comparison."""
        if not self.optimizer.objectives:
            return True

        weighted_schema = self._weighted_selection_schema()
        if weighted_schema is not None:
            # Honor declared ObjectiveSchema weights in live incumbent
            # tracking (issue #1682) via the shared objectives.py scorer.
            return self._weighted_is_better(weighted_schema, trial_result)

        primary_objective = self.optimizer.objectives[0]
        new_score_value = coerce_finite_objective_score(
            trial_result.get_metric(primary_objective)
            if hasattr(trial_result, "get_metric")
            else (trial_result.metrics or {}).get(primary_objective)
        )
        if new_score_value is None:
            return False

        if self._best_trial_cached is None:
            return True

        current_score_value = coerce_finite_objective_score(
            self._best_trial_cached.get_metric(primary_objective)
            if hasattr(self._best_trial_cached, "get_metric")
            else (self._best_trial_cached.metrics or {}).get(primary_objective)
        )
        if current_score_value is None:
            return True

        # Honor the declared orientation (issue #1960) so live incumbent
        # tracking uses the schema direction rather than a name heuristic.
        minimization = is_minimization_objective(
            primary_objective,
            orientation=(
                self.objective_schema.get_orientation(primary_objective)
                if self.objective_schema
                else None
            ),
        )
        if _primary_scores_tied(new_score_value, current_score_value):
            return self._secondary_tie_breaks_incumbent(trial_result, primary_objective)
        if minimization:
            return bool(new_score_value < current_score_value)
        return bool(new_score_value > current_score_value)

    def _secondary_tie_breaks_incumbent(
        self,
        trial_result: TrialResult,
        primary_objective: str,
    ) -> bool:
        """Return whether secondary declared objectives promote the candidate."""
        if len(self.optimizer.objectives) <= 1 or self._best_trial_cached is None:
            return False

        # Thread the declared orientation into the live secondary comparison
        # (issue #1955) so a minimize-oriented secondary (e.g. 'brier') promotes
        # the LOWER value, matching every terminal / post-hoc selection path.
        orientations = (
            {obj.name: str(obj.orientation) for obj in self.objective_schema.objectives}
            if self.objective_schema and self.objective_schema.objectives
            else None
        )

        candidate_key = _secondary_metric_key(
            trial_result.metrics or {},
            primary_objective,
            self.optimizer.objectives,
            orientations,
        )
        incumbent_key = _secondary_metric_key(
            self._best_trial_cached.metrics or {},
            primary_objective,
            self.optimizer.objectives,
            orientations,
        )
        return bool(candidate_key > incumbent_key)

    def _update_best_trial_cache(self, trial_result: TrialResult) -> None:
        if not self.optimizer.objectives:
            self._best_trial_cached = trial_result
            return

        primary_objective = self.optimizer.objectives[0]
        if (
            coerce_finite_objective_score(trial_result.get_metric(primary_objective))
            is None
        ):
            return

        # Track metrics for this trial
        config_hash = self._track_trial_metrics(trial_result)

        # First trial becomes incumbent
        if self._best_trial_cached is None:
            # Recorded explicitly: there was no incumbent to compare against.
            self._record_promotion(config_hash, "no_incumbent")
            self._best_trial_cached = trial_result
            self._incumbent_config_hash = config_hash
            return

        # Evaluate if this trial should become the new best
        if self._evaluate_promotion(config_hash, trial_result):
            if self._is_strict_evidence_mode():
                # In strict mode a True here can only come from the gate's
                # explicit "promote": the no-gate lane, the no-decision /
                # insufficient-samples / exception lanes all withhold — so
                # counting it is sound: only gate-certified promotions
                # justify a certified winner.
                self._certified_promotions += 1
            self._best_trial_cached = trial_result
            self._incumbent_config_hash = config_hash

    def _remaining_sample_budget(self) -> float:
        """Return remaining sample budget.

        Note: reads ``_consumed_examples`` which is mutated under
        ``_state_lock``.  Callers in the optimisation loop already
        serialise via the loop structure, but any new call-site that
        runs concurrently **must** hold ``self._state_lock`` first.
        """
        if self._sample_budget_manager is not None:
            return float(self._sample_budget_manager.remaining())
        if self._max_total_examples is None:
            return float("inf")
        return max(self._max_total_examples - self._consumed_examples, 0)

    def _note_resumed_examples(self, trial_result: TrialResult) -> None:
        """Record how many example rows a trial reused from a prior run (#2541)."""
        prefill = getattr(self, "_resume_prefill", None)
        metadata = trial_result.metadata
        if prefill is None or metadata is None or "resumed_examples_reused" in metadata:
            return
        from traigent.core.resume import (
            reused_rows_cost_unmeasured,
            reused_rows_stats,
        )

        count, cost = reused_rows_stats(trial_result)
        if count:
            metadata["resumed_examples_reused"] = count
            metadata["resumed_examples_reused_cost"] = cost
            if reused_rows_cost_unmeasured(trial_result) and isinstance(
                trial_result.metrics, dict
            ):
                # Reused rows came from a trial whose cost was uncertain: the
                # resumed trial inherits the uncertainty (never rankable).
                trial_result.metrics["cost_unmeasured"] = 1.0

    @staticmethod
    def _resumed_reused_count(trial_result: TrialResult) -> int:
        value = (trial_result.metadata or {}).get("resumed_examples_reused")
        return value if isinstance(value, int) and value > 0 else 0

    @staticmethod
    def _resumed_reused_cost(trial_result: TrialResult) -> float:
        value = (trial_result.metadata or {}).get("resumed_examples_reused_cost")
        return float(value) if isinstance(value, (int, float)) and value > 0 else 0.0

    def _register_examples_attempted(self, trial_result: TrialResult) -> None:
        if self._sample_budget_manager is not None:
            self._consumed_examples = int(self._sample_budget_manager.consumed())
            return
        if (
            not self._samples_include_pruned
            and trial_result.status == TrialStatus.PRUNED
        ):
            return
        attempted = extract_examples_attempted(
            trial_result, default=None, check_example_results=True
        )
        if attempted is None:
            return
        # Reused example rows (#2541) ran no new evaluation.
        attempted = max(0, attempted - self._resumed_reused_count(trial_result))
        self._consumed_examples += attempted

    def _extract_provider_failure_summary(
        self,
        trial_result: TrialResult,
    ) -> dict[str, Any] | None:
        """Extract fatal provider-call failure counts from trial metadata/error text."""

        metadata = trial_result.metadata or {}
        summary = metadata.get("provider_failure_summary")
        if isinstance(summary, dict):
            return summary

        if trial_result.status != TrialStatus.FAILED or not trial_result.error_message:
            return None

        if trial_result.error_message.startswith("No examples succeeded"):
            # Aggregate all-failed message: provider failures were already
            # summarised into metadata from the per-example errors above.
            return None
        category = classify_systematic_provider_failure(trial_result.error_message)
        if category is None:
            return None

        attempted = extract_examples_attempted(trial_result, default=1)
        if attempted is None or attempted <= 0:
            attempted = 1
        return {
            "attempted_calls": attempted,
            "fatal_failures": attempted,
            "failure_rate": 1.0,
            "category": category.value,
            "category_counts": {category.value: attempted},
            "sample_error": trial_result.error_message,
        }

    def _provider_failure_abort_triggered(self) -> bool:
        failure_rate = (
            self._provider_call_failures / self._provider_call_attempts
            if self._provider_call_attempts
            else 0.0
        )
        consecutive_abort = self._provider_consecutive_call_failures >= 3
        high_fraction_abort = (
            self._provider_call_attempts >= 5
            and self._provider_call_failures >= 3
            and failure_rate >= 0.80
        )
        return consecutive_abort or high_fraction_abort

    def _record_provider_failure_signal(self, trial_result: TrialResult) -> None:
        """Abort when provider/auth/quota failures dominate attempted calls."""

        summary = self._extract_provider_failure_summary(trial_result)
        if summary is None:
            self._provider_consecutive_call_failures = 0
            return

        attempted = max(int(summary.get("attempted_calls") or 0), 0)
        fatal_failures = max(int(summary.get("fatal_failures") or 0), 0)
        if attempted <= 0 or fatal_failures <= 0:
            return

        self._provider_call_attempts += attempted
        self._provider_call_failures += fatal_failures
        if fatal_failures >= attempted:
            self._provider_consecutive_call_failures += fatal_failures
        else:
            self._provider_consecutive_call_failures = 0

        sample_error = summary.get("sample_error")
        if self._provider_failure_first_error is None and sample_error:
            self._provider_failure_first_error = str(sample_error)
        category = summary.get("category")
        if self._provider_failure_category is None and category:
            self._provider_failure_category = str(category)

        if not self._provider_failure_abort_triggered():
            return

        hint = provider_failure_action_hint(self._provider_failure_category)
        first_error = self._provider_failure_first_error or "provider call failed"
        self._stop_reason = "vendor_error"
        self._status = OptimizationStatus.FAILED
        raise OptimizationError(
            "Aborting optimization because provider calls are failing "
            "systematically before they can be scored. "
            f"{self._provider_call_failures}/{self._provider_call_attempts} "
            f"attempted call(s) failed with {self._provider_failure_category or 'provider'} "
            f"errors. Likely cause: {hint} First provider error: {first_error}"
        )

    async def _cleanup_backend_client(self) -> None:
        """Close backend HTTP session if one was opened."""

        guidance_client = getattr(self, "_cloud_guidance_client", None)
        if guidance_client is not None:
            closer = getattr(guidance_client, "close", None)
            if callable(closer):
                try:
                    result = closer()
                    if inspect.isawaitable(result):
                        await result
                except Exception as exc:
                    logger.debug("Cloud guidance client cleanup failed: %s", exc)
            self._cloud_guidance_client = None

        client = self.backend_client
        if client is None:
            return

        closer = getattr(client, "close", None) or getattr(
            client, "_reset_http_session", None
        )
        if not closer:
            return

        try:
            try:
                result = closer()
            except TypeError:
                # Some closers require an argument
                result = closer("shutdown")

            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.debug("Backend client cleanup failed: %s", exc)

    async def _cleanup_hybrid_lifecycle(self) -> None:
        """Release hybrid API lifecycle manager if one was registered."""
        lifecycle_manager = getattr(self, "_hybrid_lifecycle_manager", None)
        if lifecycle_manager is None:
            return

        try:
            releaser = getattr(lifecycle_manager, "release", None)
            if releaser:
                result = releaser()
                if inspect.isawaitable(result):
                    await result
                logger.debug("Hybrid lifecycle manager released")
        except Exception as exc:
            logger.debug("Hybrid lifecycle cleanup failed: %s", exc)

    @staticmethod
    def _expected_total_trials(
        optimizer: BaseOptimizer,
        max_trials: int | None,
        extra_trials: int = 0,
    ) -> int | None:
        """Planned trial count: max_trials capped by a finite search space.

        ``extra_trials`` are fixed trials that run on top of the optimizer's own
        suggestions (the ``default_config`` baseline); it counts toward
        ``max_trials`` but is not marked as an evaluated grid point. Seed
        configs are grid points and are already inside the cardinality.
        Only optimizers that never repeat a configuration (grid, random) are
        capped; others may repeat, so their total stays ``max_trials``.

        Reuses ``BaseOptimizer.config_space_cardinality`` (None for continuous
        or unknown spaces, where max_trials is returned unchanged). Traigent#3207.
        """
        if max_trials is None:
            return None
        from traigent.optimizers.grid import GridSearchOptimizer
        from traigent.optimizers.random import RandomSearchOptimizer

        if not isinstance(optimizer, (GridSearchOptimizer, RandomSearchOptimizer)):
            return max_trials
        cardinality = getattr(optimizer, "config_space_cardinality", None)
        if isinstance(cardinality, int) and not isinstance(cardinality, bool):
            capped = cardinality + max(extra_trials, 0)
            if 0 < cardinality and capped < max_trials:
                return capped
        return max_trials

    def _get_progress_info(self, current_trial: int) -> ProgressInfo:
        """Create progress information for callbacks."""
        elapsed_time = time.time() - self._start_time if self._start_time else 0.0

        # Count successful and failed trials
        successful_trials = self._successful_trials
        failed_trials = self._failed_trials

        # Get best score and config
        best_result = self.best_result
        best_score = None
        best_config = None
        if best_result and best_result.metrics and self.optimizer.objectives:
            primary_objective = self.optimizer.objectives[0]
            best_score = best_result.metrics.get(primary_objective)
            best_config = best_result.config

        # Estimate remaining time
        # Constraint-rejected records were never evaluated (Traigent#3210).
        executed_count = sum(
            1
            for trial in self._trials
            if not (getattr(trial, "metadata", None) or {}).get("constraint_rejected")
        )
        avg_trial_time = elapsed_time / executed_count if executed_count else 0
        planned_total = OptimizationOrchestrator._expected_total_trials(
            self.optimizer,
            self.max_trials,
            extra_trials=1 if getattr(self, "_default_config", None) else 0,
        )
        remaining_trials = (planned_total or 0) - executed_count
        estimated_remaining = (
            avg_trial_time * remaining_trials if remaining_trials > 0 else None
        )

        return ProgressInfo(
            current_trial=current_trial,
            total_trials=planned_total or 0,
            completed_trials=executed_count,
            successful_trials=successful_trials,
            failed_trials=failed_trials,
            best_score=best_score,
            best_config=best_config,
            elapsed_time=elapsed_time,
            estimated_remaining=estimated_remaining,
            current_algorithm=self.optimizer.__class__.__name__,
        )

    # --- Consolidated logging helpers (V2 + legacy) ---
    def _initialize_logger(
        self,
        session_id: str | None,
        func: Callable[..., Any],
        dataset: Dataset,
        *,
        experiment_display_name: str | None = None,
    ) -> None:
        if not session_id:
            return

        experiment_name = experiment_display_name or (
            func.__name__ if hasattr(func, "__name__") else "unknown_function"
        )

        self._logger = OptimizationLogger(
            experiment_name=experiment_name,
            session_id=session_id,
            execution_mode=cast(
                ExecutionMode | str,
                self.traigent_config.execution_mode or "local",
            ),
            best_config_identity=self._best_config_identity(),
        )
        self._logger_facade.attach(self._logger)

        self._logger_facade.log_session_start(
            config=self._build_logger_run_config(),
            objectives=(
                self.objective_schema
                if self.objective_schema
                else self.optimizer.objectives
            ),
            algorithm=self.optimizer.__class__.__name__,
            dataset_info={
                "size": len(dataset),
                "name": getattr(dataset, "name", "unknown"),
            },
        )

    def _best_config_identity(self) -> dict[str, str] | None:
        """The identity stamped on the development log's best-config artifacts."""
        identity = {
            "config_id": self.head_config_id,
            "function_ref": self.head_function_ref,
            "environment": self.head_environment,
        }
        present = {key: value for key, value in identity.items() if value}
        return present or None

    def _build_logger_run_config(self) -> dict[str, Any]:
        resolved_algorithm = self.optimizer.__class__.__name__
        requested_algorithm = self.config.get("requested_algorithm")
        algorithm_config = getattr(self.optimizer, "algorithm_config", {}) or {}
        traigent_config = (
            self.traigent_config.to_dict()
            if hasattr(self.traigent_config, "to_dict")
            else {}
        )

        return {
            "schema_version": "2",
            "algorithm": requested_algorithm or resolved_algorithm,
            "requested_algorithm": requested_algorithm,
            "resolved_algorithm": resolved_algorithm,
            "max_trials": self.max_trials,
            "max_total_examples": self._max_total_examples,
            "configuration_space": getattr(self.optimizer, "config_space", {}) or {},
            "objectives": list(getattr(self.optimizer, "objectives", []) or []),
            "parallel_trials": self.parallel_trials,
            "timeout": self.timeout,
            "budget": {
                "cost_limit": self.config.get("cost_limit"),
                "metric_limit": self.config.get("metric_limit"),
                "metric_name": self.config.get("metric_name"),
                "max_total_examples": self._max_total_examples,
                "samples_include_pruned": self.samples_include_pruned,
            },
            "execution": {
                "mode": self.traigent_config.execution_mode,
                "result_source": getattr(self.traigent_config, "result_source", None),
                "no_egress": getattr(self.traigent_config, "no_egress", None),
                "privacy_enabled": self.traigent_config.privacy_enabled,
            },
            "optimizer_config": dict(algorithm_config),
            "traigent_config": traigent_config,
        }

    @staticmethod
    def _failed_on_vendor_errors_only(trial_result: TrialResult) -> bool:
        """True when a failed trial made no call that returned a response (#3249).

        Requires the trial failed and every provider-call attempt in it raised
        before any response came back (at least one attempt). One returned
        response, even with usage that cannot be priced, an interrupted stream,
        or an incomplete attempt keeps strict mode fail-closed. So does any
        response captured by a path outside the attempt ledger (LangChain etc.).
        """
        if trial_result.status != TrialStatus.FAILED:
            return False
        meta = trial_result.metadata or {}
        attempts = meta.get("vendor_call_attempts")
        no_response = meta.get("vendor_call_no_response_attempts")
        captured = meta.get("vendor_call_responses_captured")
        if (
            not isinstance(attempts, int)
            or not isinstance(no_response, int)
            or not isinstance(captured, int)
        ):
            return False  # unknown capture state is never exempt
        return no_response > 0 and attempts == no_response and captured == 0

    async def _track_trial_cost(
        self,
        trial_result: TrialResult,
        trial_cost: float | None,
        effective_permit: Permit,
        *,
        flagged: bool,
        missing_examples: Any,
        missing_count: int | None,
        attempted_count: int | None,
        vendor_error_only: bool = False,
    ) -> None:
        if self.cost_enforcer is None:
            return
        if trial_result.status == TrialStatus.CANCELLED:
            if trial_cost is not None:
                await self.cost_enforcer.track_cost_async(
                    cost=trial_cost,
                    permit=effective_permit,
                    trial_failed=True,
                    trial_id=trial_result.trial_id,
                    cost_unmeasured=flagged,
                    unmeasured_examples=missing_examples,
                    missing_usage_examples=missing_count,
                    attempted_examples=attempted_count,
                )
        else:
            await self.cost_enforcer.track_cost_async(
                cost=trial_cost,
                permit=effective_permit,
                trial_failed=trial_result.status == TrialStatus.FAILED,
                trial_id=trial_result.trial_id,
                cost_unmeasured=flagged,
                unmeasured_examples=missing_examples,
                missing_usage_examples=missing_count,
                attempted_examples=attempted_count,
                vendor_error_only=vendor_error_only,
            )

    async def _account_trial_spend(
        self,
        trial_result: TrialResult,
        *,
        permit: Permit | None = None,
    ) -> float | None:
        """Account one trial's spend without changing selection or history.

        Winner-stability reruns are deliberately measured after selection and
        must not become optimizer trials.  They still consumed provider spend,
        examples, and (when attached) shared ExecutionBudget trial slots, so
        those ledgers are updated through the same accounting path as ordinary
        trials.
        """
        effective_permit = permit or Permit(id=0, amount=0.0, active=True)
        # Called through the class: the helper is a no-op unless a resume
        # prefill is bound, and callers that pass a bare stand-in (no resume
        # state) must keep working.
        OptimizationOrchestrator._note_resumed_examples(self, trial_result)
        trial_cost = self._extract_trial_cost(trial_result)
        reused_cost = OptimizationOrchestrator._resumed_reused_cost(trial_result)
        # Example rows reused by resume_from (#2541) were paid for by the prior
        # run: they stay in the trial's totals but are not charged to this run's
        # cost limit or shared budget. A negative raw cost is left untouched so
        # the cost enforcer still rejects it (it must not be clamped to zero).
        if trial_cost is not None and reused_cost > 0 and trial_cost >= 0:
            trial_cost = max(0.0, trial_cost - reused_cost)
        flagged = is_cost_unmeasured(trial_result.metrics)
        missing_examples = (
            unmeasured_example_ids((trial_result.metadata or {}).get("example_results"))
            if flagged
            else []
        )
        # Complete example-attempt counts for the end-of-run message, from the
        # trial's own rows and attempted count (never the truncated id list).
        coverage = (
            unmeasured_example_coverage(
                (trial_result.metadata or {}).get("example_results"),
                (trial_result.metadata or {}).get("examples_attempted"),
            )
            if flagged
            else None
        )
        missing_count, attempted_count = coverage if coverage else (None, None)

        # The shared budget is debited even when strict mode rejects the trial:
        # the known floor was spent, so the ledger must show it (a flagged
        # trial stays "untracked"). ``finally`` only orders the debit before
        # the error propagates; it does not swallow it.
        try:
            await OptimizationOrchestrator._track_trial_cost(
                self,
                trial_result,
                trial_cost,
                effective_permit,
                flagged=flagged,
                missing_examples=missing_examples,
                missing_count=missing_count,
                attempted_count=attempted_count,
                vendor_error_only=OptimizationOrchestrator._failed_on_vendor_errors_only(
                    trial_result
                ),
            )
        finally:
            if (budget := getattr(self, "execution_budget", None)) is not None:
                budget.debit_trial(
                    cost=trial_cost,
                    examples=self._examples_of(trial_result),
                    # A flagged trial is charged its known floor but stays
                    # "untracked": the ledger is then a minimum, not exact.
                    untracked=trial_cost is None
                    or is_cost_unmeasured(trial_result.metrics),
                    trial_id=trial_result.trial_id,
                )

        return trial_cost

    async def _account_untracked_trial_attempt(
        self,
        *,
        trial_id: str,
        permit: Permit | None,
    ) -> None:
        """Record a lifecycle attempt whose provider cost was not observable.

        A lifecycle exception can escape before it produces a ``TrialResult``
        (for example, a vendor pause rethrown from ``RateLimitError``).  Such
        an attempt must still consume shared trial accounting and make the
        monetary ledger a lower bound; inventing a zero-dollar result would
        falsely preserve complete cost tracking.
        """
        if (budget := getattr(self, "execution_budget", None)) is not None:
            budget.debit_trial(cost=None, trial_id=trial_id, untracked=True)

        if self.cost_enforcer is not None:
            effective_permit = permit or Permit(id=0, amount=0.0, active=True)
            await self.cost_enforcer.track_cost_async(
                cost=None,
                permit=effective_permit,
                trial_failed=True,
                trial_id=trial_id,
            )

    async def _account_winner_stability_rerun_attempt(
        self,
        *,
        rerun_trial: TrialResult | None,
        rerun_dispatched: bool,
        permit: Permit | None,
        trial_id: str,
    ) -> float | None:
        """Account one dispatched winner-stability rerun under the state lock.

        The caller creates at most one task for this small critical section and
        shields only that task while preserving task cancellation at the public
        optimization boundary. A pre-dispatch cancellation has neither a trial
        result nor ``rerun_dispatched`` and therefore deliberately has no debit.
        """
        async with self._state_lock:
            if rerun_trial is not None:
                # Record the rerun's spend, unknownness and floor BEFORE cost
                # enforcement runs: strict/explicit-limit enforcement can raise
                # from ``_account_trial_spend`` (fail closed), and that must
                # never lose the unmeasured status or the floor (#2688).
                recorded = self._record_winner_stability_spend(rerun_trial)
                trial_cost = await self._account_trial_spend(
                    rerun_trial,
                    permit=permit,
                )
                # Stability reruns are excluded from optimizer history, but
                # their sample accounting is still serialized.
                self._register_examples_attempted(rerun_trial)
                return recorded if recorded is not None else trial_cost
            if rerun_dispatched:
                # Dispatched with no result: spend unknown, floor unknown (0).
                if self._winner_stability_mark_recorded(trial_id):
                    self._winner_stability_unmeasured_reruns += 1
                # The lifecycle also filed this attempt in the abandoned-attempt
                # ledger; the stability counter owns it, so the abandoned-cost
                # reader must not count it a second time.
                start = getattr(self, "_winner_stability_ledger_start", None)
                if isinstance(start, int):
                    for entry in getattr(self, "_abandoned_vendor_attempts", [])[
                        start:
                    ]:
                        entry["counted_as_winner_stability"] = True
                await self._account_untracked_trial_attempt(
                    trial_id=trial_id,
                    permit=permit,
                )
            return None

    def _winner_stability_mark_recorded(self, key: Any, keepalive: Any = None) -> bool:
        """True the first time a rerun is recorded (idempotent across retries).

        The key is the rerun's attempt id, or the identity of its result
        object (the result is kept alive here so the identity is never reused).
        """
        recorded = getattr(self, "_winner_stability_recorded_ids", None)
        if recorded is None:
            recorded = {}
            self._winner_stability_recorded_ids = recorded
        if key in recorded:
            return False
        recorded[key] = keepalive
        return True

    def _record_winner_stability_spend(self, rerun_trial: TrialResult) -> float | None:
        """Add a rerun's known spend/floor and unmeasured status to the run ledger.

        Returns the amount recorded (``None`` when the rerun reported no cost).
        Idempotent per trial id, so a retried accounting never double counts.
        """
        if not self._winner_stability_mark_recorded(id(rerun_trial), rerun_trial):
            return None
        trial_cost = self._extract_trial_cost(rerun_trial)
        known = float(trial_cost or 0.0)
        amount = trial_cost
        if MandatoryMetricsCollector._is_cost_unmeasured(rerun_trial, known):
            self._winner_stability_unmeasured_reruns += 1
            floor = max(
                known,
                known_spend_lower_bound(rerun_trial.metrics, rerun_trial.metadata),
            )
            amount = floor if floor > 0 else trial_cost
        if amount is not None:
            self._winner_stability_accounted_cost += amount
        return amount

    @staticmethod
    def _add_winner_stability_cost_to_result(
        result: OptimizationResult,
        stability_cost: float,
        unmeasured_reruns: int = 0,
    ) -> None:
        """Reconcile stability-rerun spend into an outward result.

        Known rerun spend is added to the total. A rerun whose cost is
        unmeasured makes the run total unknown (#2688): ``total_cost`` becomes
        ``None``, ``cost_floor_usd`` carries known spend plus the rerun floors
        and ``cost_unmeasured_trials`` counts the rerun.
        """
        if stability_cost <= 0 and unmeasured_reruns <= 0:
            return
        floor_key = COST_FLOOR_WIRE_KEY
        already_unknown = result.total_cost is None and floor_key in result.metrics
        if already_unknown or unmeasured_reruns > 0:
            if already_unknown:
                prior_floor = result.metrics[floor_key]
            else:
                prior_floor = result.total_cost or 0.0
            try:
                floor = float(prior_floor) + stability_cost
            except (TypeError, ValueError):
                floor = stability_cost
            result.total_cost = None
            result.metrics.pop("total_cost", None)
            result.metrics[floor_key] = floor
            try:
                prior_count = int(result.metrics.get("cost_unmeasured_trials", 0))
            except (TypeError, ValueError):
                prior_count = 0
            result.metrics["cost_unmeasured_trials"] = float(
                prior_count + unmeasured_reruns
            )
            return
        prior_total_cost = result.total_cost or 0.0
        result.total_cost = prior_total_cost + stability_cost
        prior_metric_cost = result.metrics.get("total_cost", prior_total_cost)
        try:
            result.metrics["total_cost"] = float(prior_metric_cost) + stability_cost
        except (TypeError, ValueError):
            result.metrics["total_cost"] = result.total_cost

    def _count_trial_outcome(self, trial_result: TrialResult) -> None:
        if trial_result.is_successful:
            self._successful_trials += 1
            self.optimizer.update_best(trial_result)
            self._update_best_trial_cache(trial_result)
        elif trial_result.status == TrialStatus.FAILED:
            self._failed_trials += 1

    async def _submit_trial_and_rebind_trace(
        self, trial_result: TrialResult, session_id: str
    ) -> Any:
        pre_submit_trial_id = (
            str(trial_result.trial_id)
            if getattr(trial_result, "trial_id", None) is not None
            else None
        )
        submission_outcome = await self.backend_session_manager.submit_trial(
            trial_result=trial_result,
            session_id=session_id,
            dataset_name=getattr(self, "_dataset_name", "dataset"),
        )
        post_submit_trial_id = (
            str(trial_result.trial_id)
            if getattr(trial_result, "trial_id", None) is not None
            else None
        )
        if post_submit_trial_id != pre_submit_trial_id:
            self._workflow_trace_manager.rebind_configuration_run_id(
                pre_submit_trial_id,
                post_submit_trial_id,
            )
        return submission_outcome

    async def _handle_trial_result(
        self,
        trial_result: TrialResult,
        optimizer_config: dict[str, Any] | Any,
        current_trial_index: int,
        session_id: str | None,
        optuna_trial_id: int | None,
        *,
        log_on_success: bool,
        permit: Permit | None = None,
        submit_to_backend: bool = True,
        scheduled_index: int | None = None,
    ) -> int:
        """Update orchestrator state after a single trial completes.

        Args:
            scheduled_index: Index the trial was announced under in
                ``on_trial_start``, when it differs from ``current_trial_index``
                (permit-denied batch items do not advance the count, #2943).
            permit: The Permit object from permit acquisition.
                When provided, track_cost_async uses this to release the
                reservation exactly with single-release semantics, preventing
                over/under-release when EMA changes between acquisition and tracking.
        """

        # Protect shared state mutations with lock to prevent race conditions
        # during parallel trial execution (P1/P2/P3 fixes)
        async with self._state_lock:
            self._trials.append(trial_result)
            logger.info(  # no-echo-ok: local log; credentials masked (config); metrics are numeric scores
                "Trial #%d result: status=%s, config=%s, metrics=%s",
                current_trial_index + 1,
                trial_result.status,
                redact_mapping_for_log(trial_result.config),
                trial_result.metrics,
            )
            self._log_trial(trial_result)

            # Track cost and cumulative budget spend without changing the
            # selection/history semantics of the ordinary trial path.
            await self._account_trial_spend(trial_result, permit=permit)
            # Keep the shared sample counter mutation under the same lock as
            # the rest of the ordinary trial state update.
            self._register_examples_attempted(trial_result)

            self._count_trial_outcome(trial_result)

            self._notify_optimizer_of_result(trial_result, optuna_trial_id)

            self._record_provider_failure_signal(trial_result)

        submission_outcome: Any = None
        # #1939: no backend-client requirement — submit_trial persists the
        # trial LOCALLY even when there is no backend client (offline runs),
        # and only performs the remote submission when egress is enabled.
        if submit_to_backend and session_id:
            submission_outcome = await self._submit_trial_and_rebind_trace(
                trial_result, session_id
            )

        if hasattr(self.optimizer, "tell"):
            try:
                self.optimizer.tell(optimizer_config, trial_result)
            except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as e:
                logger.exception(
                    "Optimizer tell() failed for trial %s: %s", trial_result.trial_id, e
                )

        new_count = current_trial_index + 1

        progress_info = self._get_progress_info(new_count)
        if getattr(self, "_trial_complete_dispatched", None) is None:
            self._trial_complete_dispatched = set()
        self._trial_real_results: dict[int, TrialResult] = {}
        started_index = (
            current_trial_index if scheduled_index is None else scheduled_index
        )
        self._trial_complete_dispatched.add(started_index)
        self._trial_real_results.pop(started_index, None)
        self.callback_manager.on_trial_complete(trial_result, progress_info)

        if new_count % PROGRESS_LOG_INTERVAL == 0 or (
            log_on_success and trial_result.is_successful
        ):
            self._log_progress(new_count)

        if getattr(submission_outcome, "optimization_complete", False) is True:
            reason = getattr(submission_outcome, "reason", None)
            raise CloudBrainOptimizationComplete(
                str(reason) if reason else "cloud brain completed optimization"
            )

        return new_count

    def _calculate_parallel_batch_caps(
        self,
        remaining: float,
        remaining_samples: float | None,
    ) -> tuple[int, int, bool]:
        """Calculate caps for parallel batch execution.

        Delegates to ParallelExecutionManager for computation.

        Returns:
            Tuple of (remaining_cap, target_batch_size, infinite_budget)
        """
        caps = self.parallel_execution_manager.calculate_batch_caps(
            remaining, remaining_samples
        )
        return caps.remaining_cap, caps.target_batch_size, caps.infinite_budget

    async def _try_hybrid_batch_generation(
        self, dataset: Dataset, remaining: int
    ) -> list[dict[str, Any]]:
        """Try to generate configs via hybrid/async batch generation."""
        try:
            remote_context = {
                "privacy_enabled": getattr(
                    self.traigent_config, "privacy_enabled", False
                ),
                "parallel_trials": remaining,
                "mode": "hybrid",
                "dataset_size": len(dataset),
            }
            return (
                await self.optimizer.generate_candidates_async(
                    remaining, remote_context=remote_context
                )
                or []
            )
        except (ValueError, TypeError, AttributeError, NotImplementedError) as e:
            logger.warning(
                "Async batch suggestion unavailable, falling back to sequential: %s", e
            )
            return []

    def _generate_sequential_configs(self, count: int) -> list[dict[str, Any]]:
        """Generate configs sequentially from the optimizer.

        Validates each config against pre-trial constraints
        (``config_space.validate``) before including it, to avoid
        wasting budget on configurations that violate structural
        constraints.
        """
        configs: list[dict[str, Any]] = []
        attempts = 0
        # Rejected suggestions do not fill a slot; keep drawing, bounded.
        # The cap only applies to unbounded spaces; grid and finite random
        # end by exhaustion (optimizer raises OptimizationError).
        max_attempts = (
            count + CONSTRAINT_REJECTION_CAP_FACTOR * count
            if rejection_cap_applies(self.optimizer)
            else None
        )
        while len(configs) < count and (
            max_attempts is None or attempts < max_attempts
        ):
            attempts += 1
            trial_count_before = getattr(self.optimizer, "_trial_count", None)
            try:
                config = self.optimizer.suggest_next_trial(self._trials)
                config = self._apply_knob_resolution(config)
            except OptimizationError:
                break
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                logger.exception(
                    "Optimizer failed to suggest trial during batch generation: %s", e
                )
                break
            # Pre-trial constraint validation — reject before execution
            if not pre_trial_validate_config(config, self._constraints_pre_eval):
                logger.debug(  # no-echo-ok: local log; credentials masked
                    "Config rejected by pre-trial constraints: %s",
                    redact_mapping_for_log(config),
                )
                # Give the optimizer's slot back (Traigent#3210); keep the
                # config marked tried so it is not re-drawn.
                if isinstance(trial_count_before, int) and isinstance(
                    getattr(self.optimizer, "_trial_count", None), int
                ):
                    self.optimizer._trial_count = trial_count_before
                continue
            configs.append(config)
        return configs

    async def _generate_parallel_configs(
        self,
        dataset: Dataset,
        target_batch_size: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Generate batch of configs from optimizer.

        Returns:
            Tuple of (configs, used_async_batch)
        """
        configs: list[dict[str, Any]] = []
        remaining = target_batch_size

        # Baseline, then user seed configs (#1665): fixed starting trials.
        seeds_before = len(self._seed_configs)
        self._parallel_batch_had_seeds = False
        while remaining > 0:
            start_config = self._consume_default_config()
            if start_config is None:
                break
            # start trials get the same Fixed/CVAR injection as suggested
            # ones — no bypass of R3/R6/R8 (RFC 0001)
            configs.append(self._apply_knob_resolution(start_config))
            remaining -= 1
        self._parallel_batch_had_seeds = len(self._seed_configs) < seeds_before
        # Seeds run alone in their batch: suggestions made in the same batch
        # could not see the seeds' results.
        if configs and (remaining <= 0 or len(self._seed_configs) < seeds_before):
            return configs, False

        # Try hybrid/async generation if applicable
        used_async_batch = False
        if self.traigent_config.execution_mode_enum is ExecutionMode.HYBRID:
            async_configs = await self._try_hybrid_batch_generation(dataset, remaining)
            if async_configs:
                configs.extend(
                    self._apply_knob_resolution(async_config)
                    for async_config in async_configs
                )
                used_async_batch = True

        # Fall back to sequential generation
        if not used_async_batch:
            configs.extend(self._generate_sequential_configs(remaining))

        return configs, used_async_batch

    def _apply_knob_resolution(self, config: dict[str, Any]) -> dict[str, Any]:
        """Resolve knob bindings for one suggestion (RFC 0001 §3.4).

        With no resolver configured this is an exact passthrough (legacy
        behavior byte-identical). With a resolver, Fixed and Calibrated
        values are injected fail-closed: any rejection (stale certificate,
        evidence leakage, missing producer, ...) raises ResolutionError —
        there is no silent fallback. Recorded fallback use is logged.
        """
        if self.knob_resolver is None:
            return config
        from traigent.knobs import ResolutionError, ResolutionRejection

        try:
            resolved = self.knob_resolver.resolve(config)
        except ResolutionError:
            raise
        except Exception as exc:
            # Internal resolver failures (ValueError, canonicalization, ...)
            # MUST surface as the typed fail-closed error — the suggest-site
            # except tuples catch ValueError and would silently break.
            raise ResolutionError(
                (ResolutionRejection.INFEASIBLE_VALUE,),
                f"resolver internal failure: {exc}",
            ) from exc
        if resolved.used_fallbacks:
            logger.warning(
                "Knob resolution used declared fallbacks for: %s",
                ", ".join(resolved.used_fallbacks),
            )
        return dict(resolved.config)

    async def _suggest_next_trial_config(self, dataset: Dataset) -> dict[str, Any]:
        """Get the next trial config, using async cloud guidance when available."""

        if self._optimizer_uses_remote_guidance() and (
            backend_egress_disabled(self.traigent_config)
            or getattr(self.traigent_config, "result_source", None)
            == SOURCE_LOCAL_FALLBACK
        ):
            reason = (
                getattr(self.traigent_config, "fallback_reason", None)
                or self.backend_session_manager.fallback_reason
                or "backend egress disabled"
            )
            raise CloudBrainUnavailableError(
                "next-trial",
                str(reason),
                failure_reason=self.backend_session_manager.fallback_failure_reason,
            )

        remote_context = {
            "privacy_enabled": getattr(self.traigent_config, "privacy_enabled", False),
            "mode": (
                SOURCE_CLOUD_BRAIN
                if self._is_cloud_brain_run()
                else self.traigent_config.execution_mode
            ),
            "dataset_size": len(dataset),
            "session_id": self._active_session_id,
            "completed_trials": len(self._trials),
        }
        config = await self.optimizer.suggest_next_trial_async(
            self._trials,
            remote_context=remote_context,
        )
        return self._apply_knob_resolution(config)

    def _build_trial_descriptors(
        self,
        configs: list[dict[str, Any]],
        dataset: Dataset,
    ) -> list[tuple[dict[str, Any], dict[str, Any] | Any, Dataset, int | None]]:
        """Build trial descriptors with subset handling.

        Returns:
            List of (original_config, eval_config, dataset_for_trial, optuna_id)
        """
        trial_descriptors: list[
            tuple[dict[str, Any], dict[str, Any] | Any, Dataset, int | None]
        ] = []

        for cfg in configs:
            cfg_copy = dict(cfg) if isinstance(cfg, dict) else cfg
            optuna_id = (
                cfg_copy.get("_optuna_trial_id") if isinstance(cfg_copy, dict) else None
            )

            cfg_eval = prepare_evaluation_config(cfg_copy)

            ds_for_trial = trial_dataset(cfg_copy, dataset)

            trial_descriptors.append((cfg, cfg_eval, ds_for_trial, optuna_id))

        return trial_descriptors

    def _allocate_trial_ceilings(
        self,
        trial_descriptors: list[
            tuple[dict[str, Any], dict[str, Any] | Any, Dataset, int | None]
        ],
    ) -> list[int | None]:
        """Allocate sample ceilings for parallel trials.

        This is a safety mechanism to ensure that when spinning up N parallel
        trials with X remaining budget, each trial gets at most X/N samples.
        This prevents any single trial from consuming more than its fair share
        when running in parallel.

        Args:
            trial_descriptors: List of trial descriptor tuples

        Returns:
            List of sample ceilings for each trial
        """
        if self._sample_budget_manager is None:
            return [len(desc[2].examples) for desc in trial_descriptors]

        remaining_float = self._sample_budget_manager.remaining()
        if math.isfinite(remaining_float):
            dataset_sizes = [len(desc[2].examples) for desc in trial_descriptors]
            return list(allocate_parallel_ceilings(dataset_sizes, int(remaining_float)))
        return cast(
            list[int | None], [len(desc[2].examples) for desc in trial_descriptors]
        )

    async def _schedule_and_run_parallel_trials(
        self,
        func: Callable[..., Any],
        trial_descriptors: list[
            tuple[dict[str, Any], dict[str, Any] | Any, Dataset, int | None]
        ],
        ceilings: list[int | None],
        session_id: str | None,
        trial_count: int,
    ) -> tuple[list[dict[str, Any]], list[int | None], list[PermittedTrialResult]]:
        """Schedule and execute parallel trials.

        Returns:
            Tuple of (scheduled_configs, scheduled_optuna_ids, results)
        """
        scheduled_configs: list[dict[str, Any]] = []
        scheduled_optuna_ids: list[int | None] = []
        tasks = []

        for descriptor, sample_ceiling in zip(
            trial_descriptors, ceilings, strict=False
        ):
            cfg, _, ds_for_trial, optuna_id = descriptor
            if sample_ceiling is not None and sample_ceiling <= 0:
                logger.debug(  # no-echo-ok: local log; credentials masked
                    "Skipping parallel trial due to zero sample ceiling (config=%s)",
                    redact_mapping_for_log(cfg),
                )
                self._trials_prevented += 1
                self._abandon_optuna_trial(
                    optuna_id,
                    reason="trial_skipped_zero_sample_ceiling",
                    config=cfg,
                    status=TrialStatus.CANCELLED,
                    pruned_step=0,
                )
                continue

            trial_index = trial_count + len(scheduled_configs)
            self.callback_manager.on_trial_start(trial_index, cfg)
            scheduled_configs.append(cfg)
            scheduled_optuna_ids.append(optuna_id)
            tasks.append(
                self._run_and_remember_trial(
                    trial_index,
                    self._trial_lifecycle.run_trial,
                    func,
                    cfg,
                    ds_for_trial,
                    trial_index,
                    session_id,
                    optuna_trial_id=optuna_id,
                    sample_ceiling=sample_ceiling,
                )
            )

        if not tasks:
            return [], [], []

        # Use permit-based execution with cost enforcement
        # Each trial checks for a cost permit before execution
        # Trials that exceed the cost limit are cancelled (returned as None)
        try:
            (
                results,
                cancelled_count,
            ) = await self.parallel_execution_manager.run_with_cost_permits(
                tasks,
                cancel_sentinel=None,  # None indicates cost limit cancellation
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            # #3234: pair every started trial with a completion, then propagate.
            for offset, cfg in enumerate(scheduled_configs):
                self._notify_interrupted_trial(trial_count + offset, cfg)
            raise

        # Track cancelled trials for reporting
        if cancelled_count > 0:
            self._trials_prevented += cancelled_count
            logger.info(
                "Prevented %d trial(s) due to cost limit during parallel execution",
                cancelled_count,
            )

        return scheduled_configs, scheduled_optuna_ids, results

    @staticmethod
    def _trial_result_from_parallel_item(
        result: Any, config: dict[str, Any], synthetic_trial_id: str
    ) -> TrialResult:
        # Handle cost limit cancellation (None sentinel from permit check)
        if result is None:
            logger.info(  # no-echo-ok: local log; credentials masked
                "Trial cancelled due to cost limit (config=%s)",
                redact_mapping_for_log(config),
            )
            # For cancelled trials, permit is denied (no permit acquired)
            return TrialResult(
                trial_id=synthetic_trial_id,
                config=config,
                metrics={},
                status=TrialStatus.CANCELLED,
                duration=0.0,
                timestamp=datetime.now(UTC),
                error_message="Trial cancelled: cost limit reached",
            )
        # Handle exceptions from gather (P4 fix)
        if isinstance(result, BaseException):
            logger.warning(
                "Trial failed with exception during parallel execution: %s",
                result,
                exc_info=result,
            )
            # Convert exception to failed TrialResult
            # Keep synthetic IDs contiguous despite the per-item
            # reassignment of trial_count in the caller.
            # For exceptions, permit was already released in parallel_execution_manager
            return TrialResult(
                trial_id=synthetic_trial_id,
                config=config,
                metrics={},
                status=TrialStatus.FAILED,
                duration=0.0,
                timestamp=datetime.now(UTC),
                error_message=str(result),
            )
        return cast(TrialResult, result)

    def _record_unstarted_cost_limit_trial(
        self, trial_result: TrialResult, trial_number: int, optuna_id: int | None
    ) -> None:
        """Record a permit-denied parallel trial without counting it as an attempt.

        The placeholder stays visible in ``trials`` but carries the ``abandoned``
        marker, so ``max_trials`` and the mandatory-cost collector ignore it
        (it never ran, so it spent nothing). Whether the run stops for
        ``cost_limit`` is decided once the batch settles.
        """
        trial_result.metadata[_ABANDONED_TRIAL_METADATA_KEY] = True
        trial_result.metadata[NEVER_STARTED_METADATA_KEY] = True
        # Never collide with the id a later real trial takes at this index.
        trial_result.trial_id = f"{trial_result.trial_id}_not_started"
        trial_result.metadata["stop_reason"] = "cost_limit"
        self._trials.append(trial_result)
        self._log_trial(trial_result)
        self._notify_optimizer_of_result(trial_result, optuna_id)
        dispatched = getattr(self, "_trial_complete_dispatched", None)
        if dispatched is None:
            dispatched = self._trial_complete_dispatched = set()
        dispatched.add(trial_number)
        self.callback_manager.on_trial_complete(
            trial_result, self._get_progress_info(trial_number)
        )

    async def _cost_budget_exhausted_after_denial(self) -> bool:
        """Probe admission once the batch settled; True when no trial fits."""
        enforcer = getattr(self, "cost_enforcer", None)
        if enforcer is None:
            return True
        probe = await enforcer.acquire_permit_async()
        if not probe.is_granted:
            return True
        await enforcer.release_permit_async(probe)
        return False

    async def _process_parallel_results(
        self,
        scheduled_configs: list[dict[str, Any]],
        results: list[PermittedTrialResult],
        scheduled_optuna_ids: list[int | None],
        session_id: str | None,
        trial_count: int,
    ) -> int:
        """Process results from parallel trial execution.

        Results are wrapped in PermittedTrialResult to carry the Permit object
        through to track_cost_async for exact budget release with single-release
        semantics.

        Results may include:
        - TrialResult objects for successful trials
        - Exceptions (due to return_exceptions=True in gather)
        - None for trials cancelled due to cost limit
        """
        terminal_completion: CloudBrainOptimizationComplete | None = None
        submit_to_backend = True
        # _handle_trial_result increments trial_count on every item, so anchor
        # synthetic cancelled/failed IDs once for contiguous batch numbering.
        batch_start = trial_count
        denied_numbers: list[int] = []

        try:
            for batch_offset, (config, permitted_result, optuna_id) in enumerate(
                zip(scheduled_configs, results, scheduled_optuna_ids, strict=False)
            ):
                # Unwrap PermittedTrialResult to get result and permit
                result = permitted_result.result
                permit = permitted_result.permit

                # Use try/finally to ensure permit is released on any exception
                # during result processing (Gemini Phase 1.5 fix)
                try:
                    trial_result = self._trial_result_from_parallel_item(
                        result, config, f"trial_{batch_start + batch_offset}"
                    )

                    if result is None:
                        # #2943: the cost permit was denied, so the trial never
                        # started. It spent nothing and must not consume the
                        # max_trials budget or count as unmeasured spend.
                        self._record_unstarted_cost_limit_trial(
                            trial_result,
                            batch_start + batch_offset,
                            optuna_id,
                        )
                        denied_numbers.append(batch_start + batch_offset)
                        continue

                    trial_count = await self._handle_trial_result(
                        trial_result=trial_result,
                        optimizer_config=config,
                        current_trial_index=trial_count,
                        session_id=session_id,
                        optuna_trial_id=optuna_id,
                        log_on_success=False,
                        permit=permit,
                        submit_to_backend=submit_to_backend,
                        scheduled_index=batch_start + batch_offset,
                    )
                except CloudBrainOptimizationComplete as complete:
                    if terminal_completion is None:
                        terminal_completion = complete
                    submit_to_backend = False
                    trial_count = len(self._trials)
                except Exception:
                    await _release_permit_after_parallel_error(self, permit)
                    raise
        except (KeyboardInterrupt, asyncio.CancelledError):
            _record_interrupted_parallel_batch(
                self, scheduled_configs, results, batch_start
            )
            raise
        # The batch is settled: free the denied indexes so a later batch that
        # reuses them (denied items do not advance the count) dispatches its
        # own completion normally.
        dispatched = getattr(self, "_trial_complete_dispatched", None)
        if dispatched is not None:
            dispatched.difference_update(denied_numbers)
        if terminal_completion is not None:
            raise terminal_completion
        return trial_count

    def _apply_cap_and_prevent_excess(
        self,
        configs: list[dict[str, Any]],
        slice_cap: int,
    ) -> list[dict[str, Any]]:
        """Apply cap to configs and mark prevented trials as pruned.

        Args:
            configs: List of trial configurations
            slice_cap: Maximum number of configs to keep

        Returns:
            Capped list of configurations
        """
        original_count = len(configs)
        prevented_configs = configs[slice_cap:]
        capped_configs = configs[:slice_cap]

        if original_count > len(capped_configs):
            prevented_count = original_count - len(capped_configs)
            self._trials_prevented += prevented_count
            logger.info("Prevented %s trials due to cap", prevented_count)
            for cfg in prevented_configs:
                optuna_id = (
                    cfg.get("_optuna_trial_id") if isinstance(cfg, dict) else None
                )
                self._abandon_optuna_trial(
                    optuna_id,
                    reason="trial_prevented_by_cap",
                    config=cfg,
                    status=TrialStatus.PRUNED,
                    pruned_step=0,
                )
        return capped_configs

    def _apply_cache_policy_and_prune(
        self,
        configs: list[dict[str, Any]],
        function_name: str | None,
        dataset: Dataset,
    ) -> list[dict[str, Any]]:
        """Apply cache policy and mark filtered trials as pruned.

        Args:
            configs: List of trial configurations
            function_name: Name of the function being optimized
            dataset: The dataset being used

        Returns:
            Filtered list of configurations
        """
        cache_policy = self.config.get("cache_policy", "allow_repeats")
        if cache_policy == "allow_repeats":
            return configs

        dataset_name = getattr(dataset, "name", "unnamed_dataset")
        # Build a map from optuna_trial_id to config before filtering
        id_to_config: dict[int, dict[str, Any]] = {
            cast(int, cfg.get("_optuna_trial_id")): cfg
            for cfg in configs
            if isinstance(cfg, dict) and isinstance(cfg.get("_optuna_trial_id"), int)
        }
        before_ids = set(id_to_config.keys())

        filtered_configs: list[dict[str, Any]] = self.cache_policy_handler.apply_policy(
            configs, cache_policy, function_name or "unknown_function", dataset_name
        )

        after_ids = {
            cfg.get("_optuna_trial_id")
            for cfg in filtered_configs
            if isinstance(cfg, dict) and cfg.get("_optuna_trial_id") is not None
        }
        dropped_ids = before_ids - after_ids
        if dropped_ids:
            self._trials_prevented += len(dropped_ids)
            for optuna_id in dropped_ids:
                if isinstance(optuna_id, int):
                    self._abandon_optuna_trial(
                        optuna_id,
                        reason=f"trial_filtered_by_cache_policy:{cache_policy}",
                        config=id_to_config.get(optuna_id),
                        status=TrialStatus.PRUNED,
                        pruned_step=0,
                    )
        return filtered_configs

    def _maybe_log_checkpoint(self, trial_count: int) -> None:
        """Log a checkpoint if the trial count is at a logging interval."""
        if trial_count % PROGRESS_LOG_INTERVAL == 0:
            optimizer_state = {}
            if hasattr(self.optimizer, "get_state"):
                optimizer_state = self.optimizer.get_state()
            self._log_checkpoint(
                optimizer_state=optimizer_state,
                trials_history=self._trials,
                trial_count=trial_count,
            )

    async def _run_parallel_batch(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
        function_name: str | None,
        trial_count: int,
        remaining: float,
        remaining_samples: float | None = None,
    ) -> tuple[int, str]:
        """Execute a batch of trials when parallel execution is enabled.

        This method orchestrates parallel trial execution by delegating to
        specialized helper methods for each phase.
        """
        # Phase 1: Calculate caps and check if we should continue
        remaining_cap, target_batch_size, infinite_budget = (
            self._calculate_parallel_batch_caps(remaining, remaining_samples)
        )

        if remaining_cap == 0:
            return trial_count, "break"

        # Phase 2: Generate configs from optimizer
        configs, _ = await self._generate_parallel_configs(dataset, target_batch_size)

        # Phase 3: Apply caps and prevent excess trials
        slice_cap = self.parallel_trials if infinite_budget else remaining_cap
        configs = self._apply_cap_and_prevent_excess(configs, slice_cap)

        # Phase 4: Apply cache policy
        configs = self._apply_cache_policy_and_prune(configs, function_name, dataset)

        if not configs:
            if getattr(self, "_parallel_batch_had_seeds", False):
                # Every seed in this batch was filtered by the cache policy
                # (already seen). That must not end the run: the seeds are spent
                # and the optimizer's own suggestions come next (#1665).
                logger.info(
                    "seed_configs: seed batch fully filtered by cache policy; "
                    "continuing with optimizer suggestions."
                )
                self._parallel_batch_had_seeds = False
                return trial_count, "continue"
            return trial_count, "break"

        # Phase 5: Build trial descriptors
        trial_descriptors = self._build_trial_descriptors(configs, dataset)

        if not trial_descriptors:
            return trial_count, "break"

        # Phase 6: Allocate sample ceilings
        ceilings = self._allocate_trial_ceilings(trial_descriptors)

        # Phase 7: Schedule and run trials
        (
            scheduled_configs,
            scheduled_optuna_ids,
            results,
        ) = await self._schedule_and_run_parallel_trials(
            func, trial_descriptors, ceilings, session_id, trial_count
        )

        if not results:
            return trial_count, "break"

        # Phase 8: Process results
        trial_count = await self._process_parallel_results(
            scheduled_configs, results, scheduled_optuna_ids, session_id, trial_count
        )

        # Phase 9: Check for batch-wide vendor errors (parallel mode)
        vendor_stop = await self._check_batch_vendor_errors(results)
        if vendor_stop:
            self._stop_reason = "vendor_error"
            return trial_count, "break"

        if getattr(self, "_execution_debit_denied", False):
            self._stop_reason = "execution_budget"
            return trial_count, "break"

        # #2943: permits denied while sibling trials held reservations may be a
        # transient shortage. Now that the batch has settled, stop for
        # cost_limit only if the budget genuinely cannot admit another trial.
        if any(item.result is None for item in results):
            if await self._cost_budget_exhausted_after_denial():
                self._stop_reason = "cost_limit"
                return trial_count, "break"

        # Phase 10: Checkpoint logging
        self._maybe_log_checkpoint(trial_count)

        return trial_count, "continue"

    def collect_workflow_span(self, span_data: SpanPayload) -> None:
        """Collect a workflow span for later submission. Delegates to WorkflowTraceManager."""
        self._workflow_trace_manager.collect_span(span_data)

    async def _submit_workflow_traces(self, session_id: str | None = None) -> None:
        """Submit collected workflow traces. Delegates to WorkflowTraceManager."""
        if backend_egress_disabled(self.traigent_config):
            return
        # #2060: tell the trace manager whether any trial actually executed
        # so a legitimate zero-trial completion (e.g. an exhausted shared
        # ExecutionBudget, issue #1980) does not fire the zero-span
        # wiring-fault WARNING.
        await self._workflow_trace_manager.submit_traces(
            session_id, trials_executed=bool(self._trials)
        )

    @staticmethod
    def _populate_experiment_cloud_url(result: OptimizationResult) -> None:
        """Populate backend experiment/run ids and portal URL from session metadata."""
        metadata = result.metadata or {}
        exp_id = metadata.get("experiment_id")
        if not exp_id:
            return
        run_id = metadata.get("experiment_run_id")
        result.experiment_id = str(exp_id)
        if run_id:
            result.experiment_run_id = str(run_id)
        try:
            from traigent.cloud.sync_manager import build_experiment_url
            from traigent.config.backend_config import BackendConfig

            result.cloud_url = build_experiment_url(
                BackendConfig.get_cloud_web_url(),
                str(exp_id),
                run_id=str(run_id) if run_id else None,
                project_id=metadata.get("project_id"),
                tenant_id=metadata.get("tenant_id"),
            )
        except Exception as exc:
            # Includes EndpointNotConfiguredError (set TRAIGENT_BACKEND_URL or
            # TRAIGENT_WEB_URL); cosmetic link only, so not a warning.
            logger.debug("Cloud URL construction failed: %s", exc)

    def _initialize_optimization_run(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        function_name: str | None,
    ) -> str | None:
        """Perform common setup before entering the optimization loop."""

        logger.info(
            "Starting optimization %s: %s examples, max_trials=%s, max_total_examples=%s",
            self._optimization_id,
            len(dataset),
            self.max_trials,
            self.max_total_examples,
        )

        self._status = OptimizationStatus.RUNNING
        self._session_finalized = False
        self._reset_identity_completion()
        self._start_time = time.time()
        # ExecutionBudget per-run flags (issue #1980); reset before
        # _apply_execution_budget so a reused orchestrator never carries stale
        # deadline attribution into a subsequent (possibly budget-less) run.
        self._timeout_source: str | None = None
        self._deadline_hard_stop = False
        self._successful_trials = 0
        self._failed_trials = 0
        self._best_trial_cached = None
        self._strict_withheld_promotions = []
        self._certified_promotions = 0
        self._winner_stability_accounted_cost = 0.0
        self._winner_stability_unmeasured_reruns = 0
        self._winner_stability_recorded_ids = {}

        # Reset stop conditions for fresh optimization run
        self._stop_condition_manager.reset()

        # Reset cost enforcer to prevent cost accumulation across multiple optimize() calls
        # on the same orchestrator instance (defensive programming)
        if self.cost_enforcer is not None:
            self.cost_enforcer.reset()

        # Seed this run's per-operation allowances from a shared cumulative
        # ExecutionBudget, if one is attached (issue #1980). Absent budget ->
        # returns immediately -> byte-identical legacy behavior. Runs AFTER the
        # cost-enforcer and stop-condition resets so the timeout / sample-pool
        # clamps and the FRONT-registered ExecutionBudget stop condition are
        # applied on top of freshly-reset per-run state. (The per-run cost limit is
        # intentionally NOT clamped — that clamp was removed with the F1 fix.)
        self._apply_execution_budget()

        # validate the vendor-retry env at run start so a typo fails
        # here with a clear message instead of silently disabling retries.
        self._vendor_retry_settings()
        self._abandoned_vendor_attempts = []

        descriptor = resolve_function_descriptor(func)
        self._function_descriptor = descriptor
        self._workflow_trace_manager._function_descriptor = descriptor

        self._dataset_name = getattr(dataset, "name", "dataset")

        # function_name may carry the user-supplied experiment_name override (from
        # @traigent.optimize(experiment_name=...)). The fully-qualified descriptor
        # identifier is still used for session keying; the override becomes the
        # human-readable display name forwarded to the portal.
        experiment_display_name: str | None = None
        if function_name and function_name != descriptor.identifier:
            logger.debug(
                "function_name='%s' supplied — using as experiment display name "
                "(session keyed by descriptor identifier '%s')",
                function_name,
                descriptor.identifier,
            )
            experiment_display_name = function_name

        # Cost approval is decided BEFORE the backend session exists (#2960): a
        # declined approval used to raise after POST /sessions, stranding a
        # RUNNING experiment and consuming one plan trial for a run that never
        # started. Fail closed: any refusal propagates and no session or trial
        # reservation is ever created.
        try:
            self._check_cost_approval(dataset)
        except BaseException:
            self._status = OptimizationStatus.FAILED
            if not self._stop_reason:
                self._stop_reason = "error"
            raise

        # Create backend session using manager. Governance crosses the wire
        # content-free (Phase 8): the declared promotion policy and the
        # cvar summary from DECLARED bindings — never values or evidence.
        wire_policy, wire_governance = self._build_wire_governance()
        objectives_payload = self._build_session_objectives_payload()
        default_config_payload = self._build_session_default_config_payload()
        optimization_strategy_payload = self._backend_optimization_strategy_for_run()
        self._promotion_precondition = None
        head_environment_kwargs: dict[str, Any] = (
            {
                "head_environment": self.head_environment,
                "head_environment_explicit": self.head_environment_explicit,
            }
            if self.head_environment
            else {}
        )
        session_context = self.backend_session_manager.create_session(
            func=func,
            dataset=dataset,
            function_descriptor=descriptor,
            # #1938: connected local runs advertise the PLANNED local trial
            # count (never an over-/under-stated budget); other runs pass the
            # user's max_trials through unchanged.
            max_trials=self._planned_backend_max_trials(),
            max_total_examples=self.max_total_examples,
            start_time=self._start_time or time.time(),
            agent_configuration=self._agent_configuration,
            objectives=objectives_payload,
            default_config=default_config_payload,
            **self._session_content_identity_kwargs(default_config_payload),
            **self._session_code_digest_kwargs(),
            promotion_policy=wire_policy,
            tvl_governance=wire_governance,
            experiment_display_name=experiment_display_name,
            agent_key=self._agent_key,
            run_title=self._run_title,
            run_description=self._run_description,
            warm_start_from=self._warm_start_from,
            smart_pruning=self._smart_pruning,
            artifact_fingerprints=self.artifact_fingerprints,
            fingerprint_meta=self.fingerprint_meta,
            evaluator_definition_id=self.evaluator_definition_id,
            cost_limit=self.config.get("cost_limit"),
            optimization_strategy=optimization_strategy_payload,
            task_type=getattr(self, "task_type", None),
            dataset_id=getattr(self, "dataset_id", None),
            **head_environment_kwargs,
            **({"content_less": self._content_less} if self._content_less else {}),
            **(
                {"evaluation_examples": upload}
                if (upload := getattr(self, "example_upload", None)) is not None
                else {}
            ),
            **(
                {"crew_declaration": self.crew_declaration}
                if self.crew_declaration is not None
                else {}
            ),
        )
        self.crew_binding = getattr(session_context, "crew_binding", None)
        session_id: str | None = session_context.session_id
        self._active_session_id = session_id
        self._promotion_precondition = self._promotion_precondition_from(
            session_context
        )
        self._bind_interactive_optimizer_session(
            session_id=session_id,
            function_name=experiment_display_name or descriptor.identifier,
            dataset=dataset,
        )

        if session_id:
            self._initialize_logger(
                session_id,
                func,
                dataset,
                experiment_display_name=experiment_display_name,
            )

        example_limit = getattr(self.evaluator, "timeout", None)
        # Closed, non-content run settings. ``function_name`` is the code
        # identifier (or the user's experiment name), which trackers use to name
        # their run.
        run_settings: dict[str, Any] = {
            "function_name": experiment_display_name or descriptor.identifier
        }
        if isinstance(example_limit, (int, float)) and not isinstance(
            example_limit, bool
        ):
            run_settings["example_timeout"] = example_limit
        self.callback_manager.on_run_settings(run_settings)
        self._optimization_complete_notified = False
        self._optimization_start_notified = True
        self._trial_complete_dispatched = set()
        self.callback_manager.on_optimization_start(
            config_space=self.optimizer.config_space,
            objectives=self.optimizer.objectives,
            algorithm=self.optimizer.__class__.__name__,
        )

        return session_id

    def _bind_interactive_optimizer_session(
        self,
        *,
        session_id: str | None,
        function_name: str,
        dataset: Dataset,
    ) -> None:
        """Bind a backend-created session to InteractiveOptimizer."""

        if (
            self._optimizer_uses_remote_guidance()
            and getattr(self.traigent_config, "result_source", None)
            == SOURCE_LOCAL_FALLBACK
        ):
            reason = (
                getattr(self.traigent_config, "fallback_reason", None)
                or self.backend_session_manager.fallback_reason
                or "backend session creation failed"
            )
            raise CloudBrainUnavailableError(
                "session-create",
                str(reason),
                failure_reason=self.backend_session_manager.fallback_failure_reason,
            )

        if not self._is_cloud_brain_run():
            return

        if not session_id or not self.backend_session_manager.backend_tracking_enabled:
            raise CloudBrainUnavailableError(
                "session-create",
                "backend session was not created",
            )

        try:
            from traigent.cloud.models import (
                OptimizationSession,
                OptimizationSessionStatus,
            )
        except ModuleNotFoundError as exc:  # pragma: no cover - optional install guard
            raise CloudBrainUnavailableError(
                "session-create",
                "cloud models are unavailable",
                original=exc,
            ) from exc

        optimizer = cast(Any, self.optimizer)
        optimizer.session = OptimizationSession(
            session_id=session_id,
            function_name=function_name,
            configuration_space=getattr(self.optimizer, "config_space", {}) or {},
            objectives=list(getattr(self.optimizer, "objectives", []) or []),
            max_trials=self.max_trials if self.max_trials is not None else 10,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            metadata={
                "dataset_size": len(dataset),
                "source": SOURCE_CLOUD_BRAIN,
            },
        )
        optimizer.session_id = session_id
        optimizer._start_time = time.time()

    @property
    def max_trials(self) -> int | None:
        return self._max_trials

    @max_trials.setter
    def max_trials(self, value: int | None) -> None:
        self._max_trials = value
        if getattr(self, "_initialized", False):
            self._stop_condition_manager.update_max_trials(value)

    @property
    def max_total_examples(self) -> int | None:
        return self._max_total_examples

    @max_total_examples.setter
    def max_total_examples(self, value: int | None) -> None:
        self._max_total_examples = value
        if getattr(self, "_initialized", False):
            self._stop_condition_manager.update_max_samples(value)

    @property
    def samples_include_pruned(self) -> bool:
        return self._samples_include_pruned

    @samples_include_pruned.setter
    def samples_include_pruned(self, value: bool) -> None:
        self._samples_include_pruned = bool(value)
        if getattr(self, "_initialized", False):
            self._stop_condition_manager.update_samples_include_pruned(
                self._samples_include_pruned
            )

    @staticmethod
    def _validate_dataset(dataset: Dataset) -> None:
        """Ensure dataset is present and non-empty. Delegates to orchestrator_helpers."""
        validate_dataset(dataset)

    async def create_session(  # NOSONAR - async for API consistency with other orchestrator methods
        self, function_name: str | None = None, dataset_name: str | None = None
    ) -> str:
        """Create a session for optimization tracking.

        Args:
            function_name: Name of the function being optimized
            dataset_name: Name of the dataset being used

        Returns:
            Session ID string
        """
        descriptor = self._function_descriptor
        identifier = function_name or (
            descriptor.identifier if descriptor is not None else "unknown_function"
        )

        if backend_egress_disabled(self.traigent_config):
            mock_session_id = f"mock-session-{self._optimization_id[:8]}"
            logger.debug("Created local-only mock session: %s", mock_session_id)
            return mock_session_id

        if self.backend_client:
            # Ensure max_trials is not None
            max_trials_value = self.max_trials if self.max_trials is not None else 10
            logger.info(
                f"Creating session with max_trials={max_trials_value} (self.max_trials={self.max_trials})"
            )

            metadata = {
                "optimization_id": self._optimization_id,
                "max_trials": max_trials_value,
                "function_name": identifier,
                "function_display_name": (
                    descriptor.display_name if descriptor else identifier
                ),
                "evaluation_set": dataset_name or "default_evaluation",
            }

            raw_result = self.backend_client.create_session(
                function_name=identifier,
                agent_key=self._agent_key,
                search_space=getattr(self.optimizer, "config_space", {}),
                optimization_goal="maximize",  # Default assumption
                metadata=metadata,
                smart_pruning=self._smart_pruning,
                artifact_fingerprints=self.artifact_fingerprints,
                fingerprint_meta=self.fingerprint_meta,
                evaluator_definition_id=self.evaluator_definition_id,
                task_type=getattr(self, "task_type", None),
                dataset_id=getattr(self, "dataset_id", None),
                **self._session_content_identity_kwargs(None, privacy_filter=True),
                **self._session_code_digest_kwargs(privacy_filter=True),
            )
            session_id = self.backend_session_manager.handle_session_creation_result(
                self.backend_session_manager.normalize_session_creation_result(
                    raw_result
                )
            )
            return cast(str, session_id)
        else:
            # Return a mock session ID if no backend client
            mock_session_id = f"mock-session-{self._optimization_id[:8]}"
            logger.debug(f"Created mock session: {mock_session_id}")
            return mock_session_id

    def _content_identity_grant_client(self) -> Any:
        """The Backend client to fetch the purpose-key grant from, or ``None``.

        Opt-in (Release 1): an explicit ``TraigentConfig.content_identity``,
        else ``TRAIGENT_CONTENT_IDENTITY``. Closed without a Backend client
        (offline / no-egress runs have none) and in privacy mode, which
        withholds content identity from every Backend payload anyway.
        """
        config = self.traigent_config
        if not content_identity_enabled(config):
            return None
        if bool(getattr(config, "privacy_enabled", False)):
            return None
        return self.backend_client

    async def _fetch_run_content_identity_keys(self) -> Any:
        """This run's fetched purpose keys, or ``None``.

        A grant the user installed (``set_content_identity_keys``) takes
        precedence: nothing is fetched. Fetched keys are never installed
        process-wide; :meth:`optimize` binds them to this run's execution
        context only (see :mod:`traigent.identity.keys`).
        """
        from traigent.identity.keys import installed_content_identity_keys

        if installed_content_identity_keys() is not None:
            return None
        client = self._content_identity_grant_client()
        if client is None:
            return None
        from traigent.identity.grant_fetch import fetch_content_identity_keys

        return await asyncio.to_thread(fetch_content_identity_keys, client)

    def _prepare_content_identity(
        self, func: Callable[..., Any], dataset: Dataset
    ) -> Any:
        """This run's content-identity snapshot, or ``None`` (no grant / failure)."""
        # It lists the dataset's examples, which held-out test data never does.
        if is_held_out(dataset):
            return None
        try:
            from traigent.identity.run import prepare_content_identity_run

            schema = getattr(self, "objective_schema", None)
            return prepare_content_identity_run(
                func,
                dataset,
                agent_key=self._agent_key,
                evaluator=self.evaluator,
                objectives=getattr(schema, "objectives", None),
                evaluator_id=self.evaluator_definition_id,
            )
        except Exception as exc:  # noqa: BLE001 - identity must never fail a run
            logger.warning(
                "Content identity unavailable for this run (%s); no example ids, "
                "roots or versions will be emitted.",
                type(exc).__name__,
            )
            return None

    def _session_code_digest_kwargs(
        self, *, privacy_filter: bool = False
    ) -> dict[str, Any]:
        """``{"evaluator_code_digest": ...}`` for session create, or ``{}``.

        Empty unless the effective scorer is user code, in privacy mode and in
        content-less mode, so the call keeps its exact shape for every other run.
        """
        digest = getattr(self, "evaluator_code_digest", None)
        if not digest:
            return {}
        from traigent.cloud import content_less as _content_less

        options = getattr(self, "_content_less", None)
        # Gate on the RESOLVED mode (explicit flag, else env), never on the mere
        # presence of an options object: content_less=False or an
        # environment-only object still means a standard run.
        if _content_less.is_enabled(
            options if isinstance(options, _content_less.ContentLessOptions) else None
        ):
            return {}
        if privacy_filter and getattr(self.traigent_config, "privacy_enabled", False):
            return {}
        return {"evaluator_code_digest": digest}

    def _session_content_identity_kwargs(
        self, default_config: dict[str, Any] | None, *, privacy_filter: bool = False
    ) -> dict[str, Any]:
        """``{"content_identity": ...}`` for session create, or ``{}`` (nothing new).

        Empty without a snapshot (no grant) so the call -- and the request body
        -- stay exactly as without content identity. ``privacy_filter`` applies
        the privacy-mode withholding on paths that bypass the session manager.
        """
        run = getattr(self, "_content_identity_run", None)
        if run is None:
            return {}
        if privacy_filter and getattr(self.traigent_config, "privacy_enabled", False):
            return {}
        try:
            wire = run.session_wire(default_config)
        except Exception as exc:  # noqa: BLE001 - identity must never block a run
            logger.debug("Session content identity omitted: %s", type(exc).__name__)
            return {}
        self._content_identity_declared = True
        return {"content_identity": wire}

    async def optimize(  # noqa: C901
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        function_name: str | None = None,
    ) -> OptimizationResult:
        """Run the optimization process.

        Args:
            func: Function to optimize
            dataset: Evaluation dataset
            function_name: Agent identity for session tracking. This decides which
                (agent, dataset) cohort the run's history joins, so it must stay
                stable across runs of one agent. The per-run title/description are
                read from ``self._run_title`` / ``self._run_description``, set at
                construction (same pattern as ``warm_start_from``).

        Returns:
            OptimizationResult with all trial results

        Raises:
            OptimizationError: If optimization fails
        """
        # Validate dataset
        self._validate_dataset(dataset)

        # Content identity v1 (opt-in): fetch this tenant's purpose-key grant
        # once, before session create. Any failure leaves no keys (the run
        # proceeds without content identity). The keys are bound to THIS run's
        # execution context (a ContextVar), never process-global: a concurrent
        # run -- another tenant's, or one with the switch off -- never sees
        # them, and this run ending clears nothing another run uses. Binding
        # None when nothing was fetched keeps an enclosing context's keys out.
        from traigent.identity.keys import (
            bind_run_content_identity_keys,
            reset_run_content_identity_keys,
        )

        fetched_identity_keys = await self._fetch_run_content_identity_keys()
        identity_keys_token = bind_run_content_identity_keys(fetched_identity_keys)
        sigterm_scope = sigterm_as_cancellation()  # #2667
        sigterm_scope.__enter__()
        try:
            self._reset_mock_provenance()
            # Content identity v1: one snapshot per run, taken from the rows' and
            # the agent's CURRENT state before the session is created. None without
            # a Backend purpose-key grant -- then nothing new is emitted anywhere.
            self._content_identity_run = self._prepare_content_identity(func, dataset)

            # Perform standard initialization (logging, session creation, callbacks)
            session_id = self._initialize_optimization_run(func, dataset, function_name)

            function_identifier = (
                self._function_descriptor.identifier
                if self._function_descriptor is not None
                else function_name
            )

            # Start tracing span for the optimization session
            with optimization_session_span(
                function_name=function_identifier or func.__name__,
                max_trials=self.max_trials,
                timeout=self.timeout,
                algorithm=getattr(self.optimizer, "name", None),
                objectives=self.objectives,
                config_space=getattr(self.optimizer, "config_space", None),
            ) as session_span:
                return await self._run_optimization_with_tracing(
                    func=func,
                    dataset=dataset,
                    session_id=session_id,
                    function_identifier=function_identifier,
                    session_span=session_span,
                )
        finally:
            self._ensure_optimization_callbacks_closed()
            recorder = getattr(self, "_mock_recorder", None)
            if recorder is not None:
                recorder.deactivate()
            sigterm_scope.__exit__(None, None, None)
            reset_run_content_identity_keys(identity_keys_token)
            token = getattr(self, "_resume_prefill_token", None)
            if token is not None:
                from traigent.evaluators.base import reset_resume_prefill

                self._resume_prefill_token = None
                try:
                    reset_resume_prefill(token)
                except ValueError:  # token from another context: nothing to undo
                    pass

    def _ensure_optimization_callbacks_closed(self) -> None:
        """Guarantee ``on_optimization_complete`` and worker shutdown (#3233).

        The normal and user-cancel paths deliver the completion callback from
        ``_finalize_optimization``. Any other exit (SystemExit from the
        objective, OptimizationError, an unexpected failure) used to skip it,
        leaving callback resources open and the worker thread alive. This is a
        best-effort safety net: it never raises, so it cannot mask the
        original exception.
        """
        manager = getattr(self, "callback_manager", None)
        if manager is None:
            return
        started = getattr(self, "_optimization_start_notified", False)
        notified = getattr(self, "_optimization_complete_notified", False)
        self._optimization_start_notified = False
        try:
            if started and not notified:
                self._optimization_complete_notified = True
                if self._status in (
                    OptimizationStatus.RUNNING,
                    OptimizationStatus.PENDING,
                ):
                    # Abnormal exit before any handler set a terminal status
                    # (e.g. preflight failure): never report an active run.
                    self._status = OptimizationStatus.FAILED
                try:
                    result = self._create_optimization_result()
                except Exception:
                    logger.debug(
                        "Could not build partial result for the completion "
                        "callback after an abnormal exit",
                        exc_info=True,
                    )
                else:
                    manager.on_optimization_complete(result)
        except BaseException:  # noqa: B036 - must not mask the original exit  # NOSONAR(S5754)
            logger.debug("Completion callback failed on abnormal exit", exc_info=True)
        finally:
            try:
                manager.close()
            except BaseException:  # noqa: B036 - must not mask the original exit  # NOSONAR(S5754)
                logger.debug("Callback manager close failed", exc_info=True)

    def _remember_trial_result(self, trial_number: int, result: Any) -> None:
        """Remember a finished trial's real result until its callback fires."""
        if isinstance(result, TrialResult):
            if getattr(self, "_trial_real_results", None) is None:
                self._trial_real_results = {}
            self._trial_real_results[trial_number] = result

    async def _run_and_remember_trial(
        self,
        trial_number: int,
        run: Callable[..., Awaitable[Any]],
        *args: Any,
        **kw: Any,
    ) -> Any:
        result = await run(*args, **kw)
        self._remember_trial_result(trial_number, result)
        return result

    def _notify_interrupted_trial(
        self, trial_number: int, config: dict[str, Any]
    ) -> None:
        """Best-effort on_trial_complete (cancelled) for a started trial that an
        interrupt cut short (#3234). No-op if its completion already fired."""
        dispatched = getattr(self, "_trial_complete_dispatched", None)
        if dispatched is None:
            dispatched = self._trial_complete_dispatched = set()
        if trial_number in dispatched:
            return
        dispatched.add(trial_number)
        real = (getattr(self, "_trial_real_results", None) or {}).pop(
            trial_number, None
        )
        try:
            if real is not None:
                # The trial already finished: callbacks must see its real
                # outcome, never a synthetic cancellation.
                trial = real
                progress = self._get_progress_info(trial_number + 1)
            else:
                trial = TrialResult(
                    trial_id=f"trial_{trial_number}_interrupted",
                    config=dict(config),
                    metrics={},
                    status=TrialStatus.CANCELLED,
                    duration=0.0,
                    timestamp=datetime.now(UTC),
                    error_message="Trial interrupted by user",
                )
                progress = self._get_progress_info(trial_number)
            self.callback_manager.on_trial_complete(trial, progress)
        except BaseException:  # noqa: B036 - must not mask the interrupt  # NOSONAR(S5754)
            logger.debug("Interrupted-trial callback failed", exc_info=True)

    def _check_cost_approval(self, dataset: Dataset) -> None:
        """Check pre-run cost approval before optimization.

        Delegates to CostEstimator, which raises CostLimitExceeded (an
        OptimizationError subclass) when cost approval is declined. Mid-run
        cost limits are handled separately as graceful ``stop_reason="cost_limit"``
        results.
        """
        self._preflight_provider_keys()
        self._cost_estimator.check_cost_approval(dataset)

    def _check_multi_config_cost_approval(
        self,
        dataset: Dataset,
        config_spaces: Sequence[dict[str, Any]],
        repeats: int,
    ) -> None:
        """One approval decision over several fixed configs (``compare()``).

        Each config is estimated with its own pricing / output-token
        assumptions (a one-point space), times ``repeats``. With no global
        example cap the per-config estimates are summed; with a cap the most
        expensive config at the full cap is the conservative bound.
        """
        self._preflight_provider_keys()
        if cost_preflight_mock_exempt():
            return
        input_tokens, output_tokens = self._extract_estimated_tokens_per_example(
            getattr(self.evaluator, "optimization_spec", None)
        )
        estimates: list[tuple[float, CostEstimator]] = []
        for space in config_spaces:
            estimator = CostEstimator(
                cost_enforcer=self.cost_enforcer,
                max_trials=repeats,
                max_total_examples=self._max_total_examples,
                model_name=self.traigent_config.model,
                candidate_models=self._extract_model_candidates_from_config_space(
                    space
                ),
                estimated_input_tokens_per_example=input_tokens,
                estimated_output_tokens_per_example=output_tokens,
                estimated_calls_per_example=self._estimated_calls_per_example,
                configured_max_output_tokens=(
                    self._extract_max_output_tokens_from_config_space(space)
                ),
                max_output_tokens_key=self._max_output_tokens_key(space),
            )
            estimates.append((estimator.estimate_optimization_cost(dataset), estimator))
        if not estimates:
            return
        costs = [cost for cost, _ in estimates]
        total = max(costs) if self._max_total_examples is not None else sum(costs)
        worst = max(estimates, key=lambda pair: pair[0])[1]
        self._cost_estimator._resolved_assumptions = worst._resolved_assumptions
        self._cost_estimator.approve_estimated_cost(total)

    def _preflight_provider_keys(self) -> None:
        """Check provider keys once, before cost approval, for paid runs.

        A run is paid when a cost limit is set or cost is approved (the cost
        enforcer is configured) and mock mode is off. Only providers named by
        the run's model(s) are checked. Honours
        ``TRAIGENT_SKIP_PROVIDER_VALIDATION``. Raises ``ProviderValidationError``
        on a bad key.
        """
        cost_limit = self.config.get("cost_limit")
        cost_approved = normalize_cost_approved(self.config.get("cost_approved", False))
        paid_run = (
            cost_limit is not None or cost_approved or run_cost_limit_env_is_set()
        )
        if not paid_run or skip_provider_validation():
            return
        models = list(
            self._extract_model_candidates_from_config_space(
                getattr(self.optimizer, "config_space", None),
            )
        )
        fixed_model = getattr(self.traigent_config, "model", None)
        if isinstance(fixed_model, str) and fixed_model.strip():
            models.append(fixed_model.strip())
        models = list(dict.fromkeys(models))
        if not models:
            return
        from traigent.providers.validation import preflight_run_providers

        preflight_run_providers(models)

    def _is_cost_limit_reached(self) -> bool:
        """Return whether the shared cost enforcer has hit its run limit."""
        cost_enforcer = getattr(self, "cost_enforcer", None)
        return bool(cost_enforcer is not None and cost_enforcer.is_limit_reached)

    def _describe_budget_gate_block(self, remaining_trials: float) -> str:
        """Build the explicit budget-gate block message (issue #1684 item 3).

        Format: ``budget gate blocked N planned trials (estimated $X > limit $Y)``.
        """
        planned = (
            None if math.isinf(remaining_trials) else max(int(remaining_trials), 0)
        )
        cost_enforcer = getattr(self, "cost_enforcer", None)
        describe = getattr(cost_enforcer, "budget_block_message", None)
        if callable(describe):
            return str(describe(planned))
        blocked = "all remaining" if planned is None else str(planned)
        return f"budget gate blocked {blocked} planned trials (cost limit reached)"

    def _apply_execution_budget(self) -> None:
        """Seed this run's allowances from a shared cumulative ExecutionBudget.

        Additive (issue #1980). When no budget is attached
        (``getattr(self, "execution_budget", None) is None``) this returns
        immediately and every downstream seam is untouched -> byte-identical
        legacy behavior. When a budget is attached it, at run start:

        - starts the budget's wall-clock deadline and counts this run;
        - leaves the per-run cost enforcer's configured limit UNTOUCHED (issue
          #1980, finding #1). Clamping it down to ``remaining_cost`` also fed the
          PRE-RUN cost-approval gate, which — under production defaults (no cost
          approval, non-interactive) — turned the promised graceful
          ``stop_reason == "execution_budget"`` into a hard ``CostLimitExceeded``
          raised before any trial ran. The pre-run gate now keeps estimating
          against the user's own ``cost_limit`` (their gate), while the shared
          cumulative cost is enforced mid-run, at trial granularity, by
          ``_execution_budget_prebatch_reason`` (admission gate) and the
          FRONT-registered ExecutionBudget stop condition — both of which read the
          budget's own ``remaining_cost`` / ``exhausted_dimension``, independent of
          the enforcer's limit;
        - clamps ``self.timeout`` DOWN to ``remaining_seconds`` (feeds both the
          between-trial check and the hung-trial watchdog), recording via
          ``self._timeout_source`` whether the budget deadline was the binding clamp
          so the watchdog can attribute a hung-trial stop to the budget;
        - clamps the physical sample pool DOWN to ``remaining_examples`` as
          defense-in-depth; and
        - FRONT-registers the ExecutionBudget stop condition (see
          ``register_execution_budget_condition``).
        """
        budget: ExecutionBudget | None = getattr(self, "execution_budget", None)
        if budget is None:
            return

        budget.begin_run()
        self._execution_debit_denied = False

        # Cost: intentionally NOT clamped (issue #1980, finding #1). Clamping the
        # enforcer's per-run limit down to the budget remaining also drove the
        # PRE-RUN approval gate (_check_cost_approval -> CostEstimator ->
        # cost_enforcer.check_and_approve), so under production defaults (no
        # TRAIGENT_COST_APPROVED / cost_approved, non-interactive) a token estimate
        # above the clamped remaining raised CostLimitExceeded before a single trial
        # ran — manufacturing a hard decline from what the feature promises as a
        # GRACEFUL execution_budget stop. The cumulative cost is enforced mid-run
        # instead, at trial granularity, by _execution_budget_prebatch_reason and
        # the FRONT-registered ExecutionBudgetStopCondition (both read the budget's
        # own remaining_cost / exhausted_dimension). The pre-run gate keeps
        # estimating against the user's configured cost_limit (their own gate).

        # Time: lower self.timeout to the shared remaining and record whether the
        # budget deadline is the binding clamp (for watchdog reason attribution).
        remaining_seconds = budget.remaining_seconds
        if not math.isinf(remaining_seconds):
            prior_timeout = self.timeout
            if prior_timeout is None or remaining_seconds <= prior_timeout:
                self.timeout = remaining_seconds
                self._timeout_source = "execution_budget"
            # else: the per-run timeout is tighter and stays binding.

        # Examples: clamp the physical sample pool as defense-in-depth. The
        # primary example enforcement is debit + stop condition + pre-batch gate.
        remaining_examples = budget.remaining_examples
        if not math.isinf(remaining_examples):
            current_cap = (
                float("inf")
                if self._max_total_examples is None
                else float(self._max_total_examples)
            )
            clamped = int(min(current_cap, remaining_examples))
            # SampleBudgetManager requires a positive budget; a clamp of 0 means the
            # shared examples are already spent, in which case the pre-batch gate
            # (_execution_budget_prebatch_reason) stops the run before any trial is
            # dispatched, so the pool is never consulted — skip the (invalid) 0-pool.
            if clamped >= 1:
                self._sample_budget_manager = SampleBudgetManager(
                    clamped,
                    include_pruned=self._samples_include_pruned,
                )

        # Stop condition: FRONT-register so the cumulative "execution_budget"
        # reason wins first-match over the user's own cost_limit condition when
        # both fire on the same iteration (the enforcer's limit is NOT clamped).
        self._stop_condition_manager.register_execution_budget_condition(budget)

    def _examples_of(self, trial_result: TrialResult) -> int:
        """Best-effort count of examples a single trial attempted (issue #1980)."""
        attempted = extract_examples_attempted(
            trial_result, default=None, check_example_results=True
        )
        if attempted is None:
            return 0
        return max(0, int(attempted) - self._resumed_reused_count(trial_result))

    def _effective_batch_size(self, remaining_trials: float) -> int:
        """Size of the next dispatched batch, for pre-batch cost admission (#1980).

        In PARALLEL mode up to ``parallel_trials`` trials are dispatched together
        before the optimization loop re-checks the shared budget, so the cost
        admission gate must reserve budget for the *whole batch*, not one trial.
        The batch can never exceed the remaining trial budget, so it is bounded by
        ``remaining_trials`` when that is finite. Sequential mode
        (``parallel_trials == 1``) always yields ``1`` -> the gate reserves exactly
        one trial's estimate, byte-identical to the pre-#1980-fix behaviour.
        """
        batch = max(int(self.parallel_trials), 1)
        if not math.isinf(remaining_trials):
            batch = min(batch, max(int(remaining_trials), 0))
        return batch

    def _execution_budget_prebatch_reason(
        self, remaining_trials: float
    ) -> StopReason | None:
        """Pre-batch admission gate for a shared ExecutionBudget (issue #1980).

        Blocks the next batch loudly (issue #1684 item 3 style) when it cannot fit
        the shared remaining. Returns ``"execution_budget"`` when blocked, else
        ``None``. Absent budget -> ``None`` -> no behavior change.
        """
        budget: ExecutionBudget | None = getattr(self, "execution_budget", None)
        if budget is None:
            return None

        snapshot = budget.snapshot()
        blocked_dimension: str | None = None

        if snapshot.exhausted_dimension is not None:
            blocked_dimension = snapshot.exhausted_dimension
        elif budget.debit_exhausted:
            blocked_dimension = "budget_debit"
        else:
            # "Can't fund the next BATCH" on cost. In PARALLEL mode a batch of up
            # to ``parallel_trials`` trials is dispatched together before the loop
            # re-checks the budget, so the admission gate reserves budget for the
            # whole batch (est_cost_per_trial x effective batch size), not just one
            # trial. Otherwise up to (batch - 1) in-flight trials debit past the
            # cumulative cap before the next stop check (issue #1980 finding #1:
            # F1 removed the per-run enforcer clamp, and — unlike examples — the
            # cost dimension has no per-trial sample-ceiling bound, so nothing else
            # caps a parallel batch's spend). This bounds cost overshoot to under
            # one batch's newly-admitted work. Sequential mode -> batch of 1 ->
            # est_cost_per_trial -> behaviour unchanged.
            #
            # The examples dimension deliberately does NOT get the same look-ahead:
            # a parallel batch's total sampled examples are already bounded to the
            # shared remaining by the sample-pool clamp (``_apply_execution_budget``
            # lowers the physical pool to ``remaining_examples``) plus
            # ``allocate_parallel_ceilings`` (which fans the pool's remaining out as
            # per-trial sample ceilings), so a batch cannot overshoot
            # ``max_examples`` the way an unbounded-per-trial cost can.
            est_per_trial = 0.0
            first_batch = False
            if self.cost_enforcer is not None:
                status = self.cost_enforcer.get_status()
                est_per_trial = float(status.estimated_cost_per_trial)
                # Issue #2203: before ANY trial has completed there is no measured
                # cost, so the estimate is only the configured default guess. A
                # small cap (e.g. $0.01) must not refuse the whole run on that
                # guess: admit the first batch, then enforce on what it really
                # spent (the exhausted-dimension check above) and on the observed
                # mean. The first batch may overshoot a tiny cap; its spend is
                # still debited and nothing is guessed as $0.
                first_batch = status.trial_count == 0 and snapshot.consumed_cost <= 0
            est_next_batch = est_per_trial * self._effective_batch_size(
                remaining_trials
            )
            # Tolerate float rounding so a budget that exactly funds the next
            # batch (e.g. 0.30 - 0.20 = 0.0999... vs a 0.10 mean cost) is not
            # blocked by representation error.
            if (
                not first_batch
                and not math.isinf(snapshot.remaining_cost)
                and snapshot.remaining_cost < est_next_batch - 1e-9
            ):
                blocked_dimension = "cost"

        if blocked_dimension is None:
            return None

        planned = (
            "all remaining"
            if math.isinf(remaining_trials)
            else str(max(int(remaining_trials), 0))
        )
        logger.warning(
            "execution budget gate blocked %s planned trials "
            "(dimension=%s, consumed_cost=$%.2f, consumed_examples=%d, "
            "elapsed=%.1fs)",
            planned,
            blocked_dimension,
            snapshot.consumed_cost,
            snapshot.consumed_examples,
            snapshot.elapsed_seconds,
        )
        return "execution_budget"

    def _check_budget_limits(
        self, trial_count: int
    ) -> tuple[float, float, StopReason | None]:
        """Check trial and sample budget limits.

        Returns:
            Tuple of (remaining_trials, remaining_samples, stop_reason_if_any)
        """
        remaining = (
            float("inf") if self.max_trials is None else self.max_trials - trial_count
        )

        # Cumulative ExecutionBudget admission runs BEFORE the per-run cost gate so
        # the cumulative "execution_budget" reason is reported instead of the
        # user's own per-run cost_limit when the shared cap is the binding one
        # (issue #1980). Absent budget -> None -> falls through unchanged.
        execution_budget_stop = self._execution_budget_prebatch_reason(remaining)
        if execution_budget_stop is not None:
            return remaining, 0, execution_budget_stop

        if self._is_cost_limit_reached():
            # Loud, explicit block: log the exact scope of what the budget
            # gate is cutting off (issue #1684 item 3). The WARNING log is the
            # user-visible surface today; ``_budget_gate_detail`` stages the
            # same string for the run-status/metadata surfacing follow-up
            # (owned by the status-logic unit) and is not read anywhere yet.
            detail = self._describe_budget_gate_block(remaining)
            logger.warning("%s (completed trials so far: %d)", detail, trial_count)
            self._budget_gate_detail = detail
            return remaining, 0, "cost_limit"

        if remaining <= 0:
            logger.info(f"Trial limit reached: {self.max_trials}")
            return remaining, 0, "max_trials_reached"

        remaining_samples = self._remaining_sample_budget()
        if remaining_samples <= 0:
            logger.info(
                "Sample limit reached: max_total_examples=%s", self._max_total_examples
            )
            return remaining, remaining_samples, "max_samples_reached"

        return remaining, remaining_samples, None

    def _apply_budget_stop(self, budget_stop: StopReason | None) -> bool:
        """Record a budget stop reason and return True if the loop should break."""
        if not budget_stop:
            return False
        # "execution_budget" (cumulative) and "cost_limit" both override an
        # existing reason so the cap that actually bound the run is reported.
        if budget_stop in ("cost_limit", "execution_budget") or not self._stop_reason:
            self._stop_reason = budget_stop
        return True

    async def _run_optimization_loop(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
        function_identifier: str | None,
    ) -> int:
        """Run the main optimization loop. Returns final trial count."""
        # Trials reused by resume_from (#1697) already count toward max_trials.
        trial_count = len(self._trials)

        while True:
            remaining, remaining_samples, budget_stop = self._check_budget_limits(
                trial_count
            )
            if self._apply_budget_stop(budget_stop):
                break

            stop_action = await self._check_stop_with_budget_pause(trial_count)
            if stop_action == "break":
                break
            if stop_action == "continue":
                continue

            trial_count, action = await self._dispatch_trial(
                func,
                dataset,
                session_id,
                function_identifier,
                trial_count,
                remaining,
                remaining_samples,
            )

            if action == "break":
                break

        return trial_count

    async def _check_stop_with_budget_pause(self, trial_count: int) -> str | None:
        """Check stop conditions; offer budget pause on cost limit.

        Returns:
            ``"break"`` to stop, ``"continue"`` to retry after raising limit,
            ``None`` to proceed normally.
        """
        if not self._should_stop(trial_count):
            return None
        if self._stop_reason == "cost_limit" and self._prompt_adapter is not None:
            decision = await self._handle_budget_limit_pause()
            if decision == "continue":
                self._stop_reason = None
                return "continue"
        return "break"

    async def _dispatch_trial(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
        function_identifier: str | None,
        trial_count: int,
        remaining: float,
        remaining_samples: float | None,
    ) -> tuple[int, str]:
        """Run a single trial iteration (sequential or parallel) with vendor pause.

        Returns:
            ``(trial_count, action)`` where action is ``"continue"`` or ``"break"``.
        """
        try:
            if self.parallel_trials > 1:
                return await self._run_parallel_batch(
                    func=func,
                    dataset=dataset,
                    session_id=session_id,
                    function_name=function_identifier,
                    trial_count=trial_count,
                    remaining=remaining,
                    remaining_samples=remaining_samples,
                )
            return cast(
                tuple[int, str],
                await self._trial_lifecycle.run_sequential_trial(
                    func=func,
                    dataset=dataset,
                    session_id=session_id,
                    function_name=function_identifier,
                    trial_count=trial_count,
                ),
            )
        except VendorPauseError as e:
            decision = await self._handle_vendor_pause(e)
            if decision == "break":
                self._stop_reason = "vendor_error"
                return trial_count, "break"
            return trial_count, "continue"  # User chose to resume
        except CloudBrainOptimizationComplete as complete:
            self._stop_reason = cast(StopReason, complete.stop_reason)
            logger.info("Cloud brain completed optimization: %s", complete.reason)
            return len(self._trials), "break"

    @staticmethod
    def _vendor_retry_settings() -> tuple[int, float]:
        """Resolve bounded vendor-retry budget and base backoff from env (#1404).

        Returns ``(max_retries, base_backoff_seconds)``. Defaults to ``0``
        (opt-in) so the documented graceful fail-stop contract is unchanged
        unless the operator sets ``TRAIGENT_VENDOR_MAX_RETRIES``. A malformed
        value raises ``ConfigurationError`` (validated at run start).
        """

        from traigent.utils.vendor_retry import resolve_vendor_retry_settings

        settings = resolve_vendor_retry_settings()
        return settings.max_retries, settings.base_backoff_seconds

    async def _maybe_auto_retry_vendor_error(self, exc: VendorPauseError) -> str | None:
        """Bounded auto-retry/backoff for transient vendor errors (#1404).

        For *recoverable* categories (rate limit / service unavailable) a single
        transient ``429``/``503`` should not auto-stop an entire unattended run.
        Sleeps with bounded backoff (honoring ``Retry-After`` when the vendor
        exposes it) and returns ``"continue"`` up to ``TRAIGENT_VENDOR_MAX_RETRIES``
        times per category. Returns ``None`` when no auto-retry applies, so the
        caller falls back to the existing resume/stop prompt path. The budget is
        cumulative per category, guaranteeing the loop always terminates.
        """
        category = exc.category
        recoverable = {
            VendorErrorCategory.RATE_LIMIT,
            VendorErrorCategory.SERVICE_UNAVAILABLE,
        }
        if category not in recoverable:
            return None

        max_retries, base_backoff = self._vendor_retry_settings()
        if max_retries <= 0:
            return None

        used = self._vendor_retry_counts.get(category, 0)
        if used >= max_retries:
            logger.warning(
                "traigent.vendor_auto_retry exhausted category=%s attempts=%s/%s",
                category.value,
                used,
                max_retries,
            )
            return None

        # Honor the vendor's requested wait (all header forms) via the shared
        # helper; a wait beyond its cap is refused: the pause stands.
        from traigent.utils.vendor_retry import compute_delay

        delay = compute_delay(exc.original_error or exc, base_backoff, used)
        if delay is None:
            logger.warning(
                "traigent.vendor_auto_retry refused category=%s: vendor-requested "
                "wait exceeds the retry cap",
                category.value,
            )
            return None
        self._vendor_retry_counts[category] = used + 1
        delay_seconds = float(delay)

        logger.warning(
            "traigent.vendor_auto_retry category=%s attempt=%s/%s backoff=%.2fs "
            "(set TRAIGENT_VENDOR_MAX_RETRIES=0 to disable)",
            category.value,
            used + 1,
            max_retries,
            delay_seconds,
        )
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        return "continue"

    async def _handle_vendor_pause(self, exc: VendorPauseError) -> str:
        """Prompt user to resume or stop after a vendor error.

        Returns:
            ``"continue"`` to retry the trial, ``"break"`` to stop.
        """
        if exc.category is not None:
            auto = await self._maybe_auto_retry_vendor_error(exc)
            if auto is not None:
                return auto
        if self._prompt_adapter is None or exc.category is None:
            return "break"
        decision = self._prompt_adapter.prompt_vendor_pause(
            exc.original_error or exc,
            exc.category,
        )
        if decision == "resume":
            logger.info("User chose to resume after vendor error: %s", exc.category)
            return "continue"
        logger.info("User chose to stop after vendor error: %s", exc.category)
        return "break"

    async def _handle_budget_limit_pause(self) -> str:
        """Prompt user to raise budget limit or stop.

        Returns:
            ``"continue"`` to retry with new limit, ``"break"`` to stop.
        """
        if self._prompt_adapter is None:
            return "break"
        status = self.cost_enforcer.get_status()
        decision = self._prompt_adapter.prompt_budget_pause(
            status.accumulated_cost_usd,
            self.cost_enforcer.config.limit,
        )
        if decision.startswith("raise:"):
            try:
                new_limit = float(decision.split(":")[1])
            except (ValueError, IndexError):
                logger.warning("Malformed budget response: %s", decision)
                return "break"
            self.cost_enforcer.update_limit(new_limit)
            logger.info("User raised cost limit to $%.2f", new_limit)
            return "continue"
        logger.info("User chose to stop at budget limit")
        return "break"

    async def _check_batch_vendor_errors(
        self, results: list[PermittedTrialResult]
    ) -> bool:
        """Check if an entire parallel batch failed with vendor errors.

        When all trials in a batch fail with vendor-like errors (rate limit,
        quota, service unavailable), prompt the user to resume or stop.

        Handles both paths the parallel executor can produce:
        - Raised exceptions (VendorPauseError or vendor-classifiable exceptions)
          carried in ``PermittedTrialResult.result``.
        - Failed ``TrialResult`` objects with a vendor-classifiable
          ``error_message``.

        Returns:
            True if the user chose to stop, False otherwise.
        """
        if not results:
            return False

        vendor_failures = 0
        best_category: VendorErrorCategory | None = None
        for r in results:
            category = _classify_batch_vendor_error(r)
            if category is None:
                continue
            vendor_failures += 1
            if best_category is None or _vendor_category_rank(
                category
            ) < _vendor_category_rank(best_category):
                best_category = category

        if vendor_failures == 0 or vendor_failures < len(results):
            return False

        # Pass a category through so _handle_vendor_pause consults the prompt
        # adapter (when present) or defaults to "break" — matching sequential
        # mode semantics. Without a category the adapter would always be
        # bypassed and the user's "resume" preference ignored.
        exc = VendorPauseError(
            f"All {vendor_failures} parallel trials failed with vendor errors",
            category=best_category,
        )
        decision = await self._handle_vendor_pause(exc)
        return decision == "break"

    def _winner_stability_reps(self) -> int:
        """Requested stability replicates; 0 when unset, malformed or non-positive."""
        try:
            return int(self.config.get("winner_stability_reps", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _winner_stability_primary_objective(
        self, result: OptimizationResult, reps: int
    ) -> str | None:
        """Return the objective to measure, or ``None`` after logging a skip."""
        # #2421: ``no_usage_captured`` is terminal. The run is about to fail
        # closed with UnknownModelError; reruns would add spend and any usage
        # they capture could suppress that error. Keep the partial result.
        if self._stop_reason == "no_usage_captured" or (
            getattr(result, "stop_reason", None) == "no_usage_captured"
        ):
            logger.info(
                "winner_stability_reps=%d skipped: the run stopped with "
                "no_usage_captured.",
                reps,
            )
            return None
        if not result.best_config:
            logger.info(
                "winner_stability_reps=%d requested but the run selected no "
                "winner; skipping the stability rerun.",
                reps,
            )
            return None
        primary_objective: str | None = (
            self.optimizer.objectives[0] if self.optimizer.objectives else None
        )
        if not primary_objective:
            logger.warning(
                "winner_stability_reps=%d requested but the run declares no "
                "primary objective to measure; skipping the stability rerun.",
                reps,
            )
            return None
        return primary_objective

    def _winner_stability_budget_denied(
        self, index: int, reps: int, measured: int
    ) -> bool:
        """True (after logging) when the shared execution budget bars a rerun."""
        budget = getattr(self, "execution_budget", None)
        if budget is None:
            return False
        snapshot = budget.snapshot()
        exhausted_dimension = snapshot.exhausted_dimension
        if (
            exhausted_dimension is None
            and self.cost_enforcer is not None
            and snapshot.remaining_cost
            < self.cost_enforcer.get_status().estimated_cost_per_trial
        ):
            exhausted_dimension = "cost"
        if exhausted_dimension is None:
            return False
        logger.info(
            "Winner-stability rerun %d/%d denied by the "
            "shared execution budget (%s); stopping with "
            "%d measured score(s).",
            index + 1,
            reps,
            exhausted_dimension,
            measured,
        )
        return True

    async def _winner_stability_acquire_permit(
        self,
        attempt: _WinnerStabilityAttempt,
        index: int,
        reps: int,
        measured: int,
    ) -> bool:
        """Acquire the cost permit for a rerun; False (after logging) if denied."""
        if self.cost_enforcer is None:
            return True
        attempt.permit = await self.cost_enforcer.acquire_permit_async()
        if attempt.permit.is_granted:
            return True
        logger.info(
            "Winner-stability rerun %d/%d denied by the "
            "cost limit; stopping with %d measured score(s).",
            index + 1,
            reps,
            measured,
        )
        return False

    def _create_winner_stability_accounting_task(
        self, attempt: _WinnerStabilityAttempt
    ) -> asyncio.Task[float | None]:
        return asyncio.create_task(
            self._account_winner_stability_rerun_attempt(
                rerun_trial=attempt.trial,
                rerun_dispatched=attempt.dispatched,
                permit=attempt.permit,
                trial_id=attempt.trial_id,
            )
        )

    def _ensure_winner_stability_accounting_task(
        self, attempt: _WinnerStabilityAttempt
    ) -> None:
        """Create the accounting task for an attempt that has spent but not booked."""
        if (
            not attempt.accounted
            and attempt.accounting_task is None
            and (attempt.trial is not None or attempt.dispatched)
        ):
            attempt.accounting_task = self._create_winner_stability_accounting_task(
                attempt
            )

    @staticmethod
    async def _finish_winner_stability_accounting_after_cancellation(
        task: asyncio.Task[float | None],
    ) -> float | None:
        """Drain only the accounting task before preserving cancellation."""
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:  # NOSONAR
                # A repeated cancellation must not strand a paid or
                # unknown attempt after the lifecycle has dispatched it.
                # The enclosing handler always re-raises the original
                # cancellation after this accounting task finishes.
                continue

    async def _execute_winner_stability_rerun(
        self,
        attempt: _WinnerStabilityAttempt,
        *,
        index: int,
        result: OptimizationResult,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
    ) -> None:
        """Run one rerun through the trial lifecycle and book its accounting."""
        self._winner_stability_ledger_start = len(
            getattr(self, "_abandoned_vendor_attempts", [])
        )
        attempt.trial = await self._trial_lifecycle.run_trial(
            func=func,
            config=copy.deepcopy(result.best_config),  # type: ignore[arg-type]
            dataset=dataset,
            trial_number=len(self._trials) + index + 1,
            session_id=session_id,
            on_evaluation_dispatch=attempt.mark_dispatched,
        )
        attempt.accounting_task = self._create_winner_stability_accounting_task(attempt)
        await asyncio.shield(attempt.accounting_task)
        attempt.accounted = True

    async def _winner_stability_on_cancelled(
        self,
        attempt: _WinnerStabilityAttempt,
        *,
        index: int,
        reps: int,
        result: OptimizationResult,
    ) -> None:
        """Account a dispatched-but-unbooked rerun before cancellation propagates.

        Once the lifecycle reached the evaluator-dispatch seam, account the
        attempt; pre-dispatch cancellation only releases its reservation and
        never invents an attempt.
        """
        self._ensure_winner_stability_accounting_task(attempt)
        if attempt.accounting_task is None:
            return
        try:
            trial_cost = (
                await self._finish_winner_stability_accounting_after_cancellation(
                    attempt.accounting_task
                )
            )
            attempt.accounted = True
            if trial_cost is not None:
                # The outer cancellation handler constructs a
                # fresh result, but keep this in-flight result
                # consistent too before propagating control flow.
                self._add_winner_stability_cost_to_result(
                    result,
                    self._winner_stability_accounted_cost,
                    getattr(self, "_winner_stability_unmeasured_reruns", 0),
                )
        except Exception:
            logger.warning(
                "Failed to account the cancelled winner-stability attempt %d/%d.",
                index + 1,
                reps,
                exc_info=True,
            )

    async def _winner_stability_on_failed(
        self,
        attempt: _WinnerStabilityAttempt,
        *,
        index: int,
        reps: int,
        measured: int,
    ) -> None:
        """Book a hard execution failure as an untracked attempt, then log it.

        Keeps whatever was already measured, stops spending, and records the
        attempt as an untracked lower bound rather than inventing zero cost.
        """
        self._ensure_winner_stability_accounting_task(attempt)
        if attempt.accounting_task is not None:
            try:
                await asyncio.shield(attempt.accounting_task)
                attempt.accounted = True
            except Exception:
                logger.warning(
                    "Failed to account the untracked winner-stability attempt %d/%d.",
                    index + 1,
                    reps,
                    exc_info=True,
                )
        logger.warning(
            "Winner-stability rerun %d/%d failed to execute; "
            "stopping the rerun with %d measured score(s). "
            "Optimization results are unaffected.",
            index + 1,
            reps,
            measured,
            exc_info=True,
        )

    async def _run_winner_stability_attempt(
        self,
        attempt: _WinnerStabilityAttempt,
        *,
        index: int,
        reps: int,
        measured: int,
        result: OptimizationResult,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
    ) -> bool:
        """Run one guarded rerun; False means stop the rerun loop."""
        try:
            if self._winner_stability_budget_denied(index, reps, measured):
                return False
            if not await self._winner_stability_acquire_permit(
                attempt, index, reps, measured
            ):
                return False
            await self._execute_winner_stability_rerun(
                attempt,
                index=index,
                result=result,
                func=func,
                dataset=dataset,
                session_id=session_id,
            )
            return True
        except asyncio.CancelledError:
            # Cancellation is a control-flow signal and must reach the
            # outer optimize() handler.
            await self._winner_stability_on_cancelled(
                attempt, index=index, reps=reps, result=result
            )
            raise
        except Exception:
            # Hard execution failure (e.g. a vendor pause rethrown
            # before a TrialResult exists).
            await self._winner_stability_on_failed(
                attempt, index=index, reps=reps, measured=measured
            )
            return False
        finally:
            # This is intentionally synchronous: cancellation can
            # interrupt an await in this block, while release_permit
            # mutates the reservation under the same lock immediately.
            permit = attempt.permit
            if permit is not None and permit.active and self.cost_enforcer is not None:
                self.cost_enforcer.release_permit(permit)

    async def _collect_winner_stability_scores(
        self,
        result: OptimizationResult,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
        *,
        primary_objective: str,
        reps: int,
    ) -> list[float]:
        """Run up to ``reps`` reruns and return the finite primary-objective scores.

        Each rerun's per-example pass/fail is also kept, in
        ``self._winner_stability_example_outcomes``: one entry per attempted
        rerun, ``None`` when it crashed or returned no per-example results.
        """
        scores: list[float] = []
        self._winner_stability_example_outcomes = []
        self._winner_stability_example_collision = False
        for index in range(reps):
            attempt = _WinnerStabilityAttempt(
                trial_id=f"winner_stability_{self._optimization_id}_{index + 1}"
            )
            proceed = await self._run_winner_stability_attempt(
                attempt,
                index=index,
                reps=reps,
                measured=len(scores),
                result=result,
                func=func,
                dataset=dataset,
                session_id=session_id,
            )
            rerun_trial = attempt.trial
            if not proceed:
                if attempt.dispatched:
                    # The rerun started and then failed hard: one errored attempt.
                    self._winner_stability_example_outcomes.append(None)
                break
            if rerun_trial is None:
                self._winner_stability_example_outcomes.append(None)
                continue
            try:
                rerun_outcomes = trial_example_outcomes(rerun_trial)
            except ExampleIdCollisionError as exc:
                # The run is not lost: only the per-example view is skipped.
                logger.warning("Per-example consistency not recorded: %s", exc)
                self._winner_stability_example_collision = True
                rerun_outcomes = None
            self._winner_stability_example_outcomes.append(rerun_outcomes)
            score = (
                coerce_finite_objective_score(rerun_trial.get_metric(primary_objective))
                if rerun_trial.is_successful
                else None
            )
            if score is None:
                logger.warning(
                    "Winner-stability rerun %d/%d produced no finite "
                    "'%s' score; skipping it.",
                    index + 1,
                    reps,
                    primary_objective,
                )
                continue
            scores.append(float(score))
        return scores

    def _record_example_consistency(self, result: OptimizationResult) -> None:
        """Store per-example consistency counts for the winner's reruns.

        Kept in the dedicated ``result.example_consistency_report`` attribute,
        not in ``result.metadata``: it carries example ids and is local-only,
        and nothing that serializes metadata ever sees it. Nothing is stored
        unless at least one example has two or more known reruns.
        """
        if getattr(self, "_winner_stability_example_collision", False):
            return
        per_rerun = getattr(self, "_winner_stability_example_outcomes", None) or []
        examples = summarize_example_outcomes(per_rerun)
        if not examples:
            return
        result.example_consistency_report = build_consistency_report(
            examples,
            reps=len(per_rerun),
            config_hash=self._get_config_hash(result.best_config),
            metric=scoring_metric(per_rerun),
            threshold=DEFAULT_PASS_THRESHOLD,
        )

    def _build_winner_stability_block(
        self, result: OptimizationResult, scores: list[float]
    ) -> dict[str, Any]:
        """Assemble the ``winner_stability`` metadata block from measured scores."""
        block: dict[str, Any] = {
            "reps": len(scores),
            "mean": statistics.fmean(scores),
        }
        # SAMPLE standard deviation (ddof=1), shown whenever it is
        # computable — per the C3/C5 rulings there is NO small-replicate
        # suppression (it is undefined for a single replicate, the only
        # case where it is omitted); small-sample values are descriptive
        # only, with the note logged adjacent to the measurement.
        if len(scores) >= 2:
            block["std"] = statistics.stdev(scores)
            if len(scores) < 5:
                logger.info(
                    "winner_stability: sample SD computed from only %d "
                    "replicate(s); descriptive only.",
                    len(scores),
                )
        else:
            logger.info(
                "winner_stability: sample SD is undefined for a single "
                "replicate; recording mean and the one score only."
            )
        block["scores"] = list(scores)
        block["config_hash"] = self._get_config_hash(result.best_config)
        block["evaluated_at"] = datetime.now(UTC).isoformat()
        return block

    async def _maybe_run_winner_stability(
        self,
        result: OptimizationResult,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
    ) -> None:
        """Opt-in post-selection rerun of the winning configuration.

        When ``winner_stability_reps`` (``ExecutionOptions``) is > 0, re-execute
        the already-selected winner that many times on the same evaluation set
        through the normal trial execution path (``TrialLifecycle.run_trial``)
        and attach a ``winner_stability`` block — ``{reps, mean, std, scores,
        config_hash, evaluated_at}`` — to ``result.metadata``, mirroring the
        TraigentSchema best-config ``validation.winner_stability`` contract.

        Measured evidence only: this runs strictly AFTER selection, its rerun
        trials are never appended to ``self._trials`` or ``result.trials``, and
        nothing here re-ranks, gates, or qualifies the winner. Guarded like the
        significance post-processing: a rerun failure must not fail the run.
        """
        prefill = getattr(self, "_resume_prefill", None)
        if prefill is not None:
            # Reruns must re-measure, never replay reused example results.
            prefill.active = False
        reps = self._winner_stability_reps()
        if reps <= 0:
            return
        primary_objective = self._winner_stability_primary_objective(result, reps)
        if not primary_objective:
            return

        try:
            scores = await self._collect_winner_stability_scores(
                result,
                func,
                dataset,
                session_id,
                primary_objective=primary_objective,
                reps=reps,
            )

            self._add_winner_stability_cost_to_result(
                result,
                self._winner_stability_accounted_cost,
                getattr(self, "_winner_stability_unmeasured_reruns", 0),
            )
            self._record_example_consistency(result)

            if not scores:
                logger.warning(
                    "Winner-stability rerun measured no scores in %d "
                    "attempt(s); no winner_stability block recorded.",
                    reps,
                )
                return
            if len(scores) < reps:
                logger.warning(
                    "Winner-stability rerun measured %d of the %d requested "
                    "replicate(s); recording the measured subset only.",
                    len(scores),
                    reps,
                )

            # Measured-only wiring (C3/C5): this block must never feed
            # contrast selection or any noise floor. Its consumer is the S2
            # verdict path — absent stability evidence the affected metric
            # verdict is INDETERMINATE; a single execution may still be
            # reported descriptively.
            result.metadata["winner_stability"] = self._build_winner_stability_block(
                result, scores
            )
        except Exception:
            logger.warning(
                "Winner-stability rerun failed; optimization results are unaffected",
                exc_info=True,
            )

    def _attach_statistical_significance(self, result: OptimizationResult) -> None:
        # Compute statistical significance badges per objective
        # Guarded: significance is post-processing and must not fail the run
        try:
            orientations: dict[str, str] | None = None
            if self.objective_schema and self.objective_schema.objectives:
                orientations = {
                    obj.name: str(obj.orientation)
                    for obj in self.objective_schema.objectives
                }
            significance = compute_significance(
                trials=result.trials,
                objectives=self.optimizer.objectives,
                objective_orientations=orientations,
                alpha=0.05,
            )
            if significance:
                result.metadata["statistical_significance"] = significance
        except Exception:
            logger.warning(
                "Statistical significance computation failed; "
                "optimization results are unaffected",
                exc_info=True,
            )

    async def _persist_run_to_backend(
        self, result: OptimizationResult, session_id: str
    ) -> str:
        persistence_status = "skipped"
        required_cloud_finalize_failed = False
        try:
            persistence_status = await self._finalize_backend_session_record(
                result, session_id
            )
        except Exception as exc:
            persistence_status = "failed"
            required_cloud_finalize_failed = self._record_backend_persistence_failure(
                result, session_id, exc
            )
        if required_cloud_finalize_failed:
            # Raised outside the except block with no chaining so the
            # backend text is unreachable from a formatted traceback.
            raise CloudBrainUnavailableError(
                "session finalization",
                "required cloud tracking could not persist the run",
            ) from None

        # Populate experiment_id and cloud_url from session metadata
        self._populate_experiment_cloud_url(result)
        return persistence_status

    async def _finalize_backend_session_record(
        self, result: OptimizationResult, session_id: str
    ) -> str:
        await self.backend_session_manager.update_weighted_scores(result, session_id)
        # Traigent#1720/#1724 (g2:agg-summary): fold the session-level
        # rollup into the existing finalize request body (mirroring
        # certified_selection) instead of the dead local-only
        # submit_result shim. Build the payload BEFORE finalize so it
        # rides the same request.
        agg_payload = self.backend_session_manager.build_session_aggregation_payload(
            result,
            session_id,
            selection_receipt=self._selection_receipt_for(result),
        )

        session_summary = None
        if not getattr(self, "_session_finalized", False):
            certified_selection = self._build_certified_selection_report()
            try:
                session_summary = self.backend_session_manager.finalize_session(
                    session_id,
                    self._status,
                    certified_selection=certified_selection,
                    session_aggregation=agg_payload,
                    stop_reason=self._stop_reason,
                )
                self._finalize_acknowledged = session_summary is not None
            finally:
                self._session_finalized = True
        self.backend_session_manager.attach_session_metadata(
            result, session_id, session_summary
        )
        if agg_payload is not None and not session_aggregation_echoed(session_summary):
            # A rollup was sent, but the finalize response did not
            # echo it back — either an older backend without this
            # field (safe to merge before the backend deploys) or the
            # backend rejected/dropped it. Trial-level results and
            # session finalize above did succeed, so this is not a
            # full failure; but 'succeeded' must not be reported for
            # a rollup the backend never confirmed.
            persistence_status = "degraded"
            result.metadata["persistence_degraded_reason"] = (
                "session aggregation rollup was sent to the backend "
                "finalize endpoint but was not acknowledged in the "
                "response (the backend may not yet support "
                "session_aggregation); trial-level results and "
                "session finalize were persisted normally."
            )
            logger.warning(
                "Session aggregation rollup for session_id=%s was not "
                "acknowledged by the backend finalize response; "
                "marking persistence_status=degraded (trial results "
                "and finalize succeeded).",
                session_id,
            )
        else:
            # agg_payload is None (nothing to persist — not a
            # degradation) or the backend echoed it back (succeeded).
            persistence_status = "succeeded"
        return persistence_status

    def _record_backend_persistence_failure(
        self, result: OptimizationResult, session_id: str, exc: Exception
    ) -> bool:
        """Record a failed backend finalize; True when required cloud forbids it."""
        if policy_requires_cloud(policy_from_config(self.traigent_config)):
            # Required cloud forbids finishing without the backend
            # record (#2510). The backend error can echo customer
            # content, so metadata and logs carry the class name only.
            result.metadata["persistence_error"] = type(exc).__name__
            logger.error(
                "Backend persistence failed after optimization under "
                "required cloud tracking (%s); backend session left "
                "RUNNING.",
                type(exc).__name__,
            )
            return True
        result.metadata["persistence_error"] = str(exc)
        logger.exception(
            "Backend persistence failed after optimization; backend "
            "session left RUNNING. Check the portal for this session "
            "id to confirm whether it was finalized; do not run "
            "whole-store `traigent sync` to repair it (an offline "
            "sync creates a NEW backend session and can duplicate "
            "the run). Keeping result source=%s, session_id=%s, and "
            "marking persistence_status=failed: %s",
            result.source,
            session_id,
            exc,
        )
        return False

    def _apply_persistence_rejection(
        self, result: OptimizationResult, persistence_status: str
    ) -> str:
        rejection_reason = self.backend_session_manager.backend_rejection_reason
        if rejection_reason:
            if persistence_status in {"skipped", "succeeded"}:
                persistence_status = "degraded"
            result.metadata["persistence_reason"] = "rejected"
            result.metadata["persistence_rejected"] = True
            result.metadata["persistence_rejection_reason"] = rejection_reason
            self.traigent_config.persistence_reason = "rejected"
            self.traigent_config.persistence_rejection_reason = rejection_reason
        return persistence_status

    def _apply_early_complete_tracking(
        self, result: OptimizationResult, persistence_status: str
    ) -> str:
        if self.backend_session_manager.backend_remote_early_complete:
            if persistence_status in {"skipped", "succeeded"}:
                persistence_status = "degraded"
            result.metadata["backend_tracking"] = "partial"
            result.metadata["backend_tracking_partial_reason"] = (
                self.backend_session_manager.backend_remote_early_complete_reason
                or "backend closed the tracking session before the local "
                "enumeration finished"
            )
        return persistence_status

    def _apply_runtime_degradation_tracking(
        self, result: OptimizationResult, persistence_status: str
    ) -> str:
        """A mid-run LOCAL-ONLY fallback leaves the backend with partial trials.

        The session is still finalized once (#2961), but the trials run after
        the fallback never reached it, so a clean "succeeded" would overstate.
        """
        if self.backend_session_manager.backend_degraded:
            if persistence_status in {"skipped", "succeeded"}:
                persistence_status = "degraded"
            result.metadata.setdefault("backend_tracking", "partial")
        return persistence_status

    def _log_local_only_summary(self) -> None:
        # Issue #1265: if a backend-tracking run degraded to local-only, say so
        # prominently at the end (the per-trial warning fired once mid-run; this
        # is the final, unmissable summary tied to the result's source marker).
        if self.backend_session_manager.backend_degraded:
            rejection_reason = self.backend_session_manager.backend_rejection_reason
            if rejection_reason:
                logger.warning(
                    "⚠️  Optimization %s finished in LOCAL-ONLY mode "
                    "(source='local_fallback'): "
                    "the backend rejected persistence of this run's config. "
                    "Results were computed and stored locally and are NOT on the "
                    "cloud backend; metadata includes persistence_reason='rejected'. "
                    "The rejection detail is not logged; read "
                    "result.metadata['persistence_rejection_reason'] on the "
                    "customer side.",
                    self._optimization_id,
                )
            else:
                logger.warning(
                    "⚠️  Optimization %s finished in LOCAL-ONLY mode "
                    "(source='local_fallback'): "
                    "the Traigent backend was unreachable during the run, so results "
                    "were computed and stored locally and are NOT on the cloud "
                    "backend. One finalize of the backend session was attempted "
                    "with the trials it had received (see "
                    "metadata['persistence_status']); the rest exist only in "
                    "local storage.",
                    self._optimization_id,
                )

    #: This run's snapshot capture (``ExecutionOptions.snapshot_store``), if any.
    snapshot_run: Any = None

    async def _link_snapshot_start(self, session_id: str | None) -> None:
        if self.snapshot_run is None:
            return
        began = time.time()
        try:
            manager = self.backend_session_manager
            # The ID the start link is sent with, so that it finds the records.
            server_run_id = (
                manager.get_recorded_experiment_run_id(session_id)
                if manager.snapshot_links_apply(session_id)
                else None
            )
            self.snapshot_run.index_start(self._optimization_id, server_run_id)
            await link_run_start(
                self.snapshot_run, self.backend_session_manager, session_id
            )
        finally:
            if self._start_time:  # the link does not use up the run's timeout
                self._start_time += time.time() - began

    #: This run's identity completion; reset for every run.
    _content_identity_declared = False
    _finalize_acknowledged = False
    _identity_completion_started = False
    _identity_record_state: str | None = None

    def _reset_identity_completion(self) -> None:
        self._content_identity_declared = False
        self._finalize_acknowledged = False
        self._identity_completion_started = False
        self._identity_record_state: str | None = None

    def _note_identity_record_state(self, state: str | None) -> None:
        self._identity_record_state = state

    async def _complete_identity_record(
        self, result: OptimizationResult, session_id: str | None
    ) -> None:
        """Ask for the run's identity record once, after an acknowledged finalize.

        Only for a normally ended run that declared content identity, outside
        privacy mode. The state is kept in ``result.metadata``. The run is
        already finalized here, so a cancel or Ctrl-C only ends this wait: the
        result stays completed and nothing is finalized twice.
        """
        if (
            not self._identity_completion_started
            and self._content_identity_declared
            and self._finalize_acknowledged
            and session_id is not None
            and self._status == OptimizationStatus.COMPLETED
            and self._stop_reason in COMPLETION_STOP_REASONS
            and not getattr(self.traigent_config, "privacy_enabled", False)
        ):
            self._identity_completion_started = True
            try:
                await complete_identity_record(
                    self.backend_session_manager,
                    session_id,
                    self._note_identity_record_state,
                )
            except (asyncio.CancelledError, KeyboardInterrupt):
                logger.warning(
                    "Stopped waiting for the identity record; the run is unaffected."
                )
        if self._identity_record_state is not None:
            result.metadata["identity_record_state"] = self._identity_record_state

    async def _finalize_optimization(
        self,
        result: OptimizationResult,
        session_id: str | None,
        session_span: Any,
    ) -> None:
        """Finalize optimization: record metrics, update backend, notify callbacks."""
        record_optimization_complete(
            session_span,
            trial_count=len(self._trials),
            best_score=result.best_score,
            best_config=result.best_config,
            stop_reason=self._stop_reason,
        )

        merge_run_metrics_into_session_summary(result)

        self._attach_statistical_significance(result)

        # #1939: finalize the LOCAL session record first — offline / degraded
        # runs have no backend finalize path, and sync eligibility requires a
        # terminal local status ("completed"). No-op for connected
        # tracking-enabled runs (their backend finalize owns the local mirror).
        self.backend_session_manager.finalize_local_session(
            session_id,
            self._status,
            best_config=result.best_config,
            best_score=result.best_score,
            apply_best=True,
        )
        # #2020: surface the syncable LOCAL session id on the result so the
        # caller can upload THIS run (`traigent sync r.sync_session_id`)
        # without --all or private-storage archaeology. Covers the runs the
        # #1939 offline-only metadata gate missed — no-key local fallback,
        # tracking-disabled, mid-run degraded, backend-early-complete (#1938),
        # and trials the SDK submitted that the backend did not acknowledge —
        # and it verifies the record exists so a rejected id is never surfaced.
        # The unacknowledged-trials clause counts SUBMISSION ATTEMPTS recorded
        # by the session manager, not entries in `result.trials`: this
        # orchestrator appends trials it never submits (abandoned residuals;
        # configs a pre-eval `constraints=[...]` predicate rejects), and
        # counting those would offer a sync id for a run the portal already
        # holds. Assigned here,
        # before the backend-finalize block, so a finalization failure that
        # still returns a partial result (see
        # _finalize_user_cancelled_optimization) cannot drop it. This is the
        # ONLY assignment: a backend-persistence failure below deliberately
        # does NOT upgrade it, because an exception out of finalize does not
        # prove the backend dropped the run (a timeout or a lost response can
        # follow a committed write), and handing out a sync id for a run the
        # backend already holds would duplicate the experiment. It does not
        # CLEAR it either — a run that already qualified under another locality
        # clause keeps the id it was given even if finalize then fails.
        syncable_id = self.backend_session_manager.syncable_local_session_id(session_id)
        if syncable_id is not None:
            result.sync_session_id = syncable_id
            result.metadata["local_session_id"] = syncable_id

        # The end snapshot and its link must precede the backend finalize.
        if self.snapshot_run is not None:
            await link_run_end(
                self.snapshot_run, self.backend_session_manager, session_id, result
            )

        persistence_status = "skipped"
        if (
            self.backend_session_manager.backend_tracking_enabled
            and self.backend_session_manager.finalize_egress_allowed()
            and session_id is not None
        ):
            persistence_status = await self._persist_run_to_backend(result, session_id)
        persistence_status = self._apply_persistence_rejection(
            result, persistence_status
        )

        # #1938: the backend closed the tracking session while the LOCAL
        # optimizer kept sequencing — the run completed its full local
        # enumeration, but backend tracking is only PARTIAL. Mark it so.
        persistence_status = self._apply_early_complete_tracking(
            result, persistence_status
        )
        persistence_status = self._apply_runtime_degradation_tracking(
            result, persistence_status
        )

        result.metadata["persistence_status"] = persistence_status
        self.traigent_config.persistence_status = persistence_status

        # Submit collected workflow traces and graph to backend
        # (#1938: never to a session the backend already closed server-side)
        if (
            self.backend_session_manager.backend_tracking_enabled
            and not self.backend_session_manager.backend_remote_early_complete
        ):
            await self._submit_workflow_traces(session_id)

        await self._complete_identity_record(result, session_id)

        if not getattr(self, "_optimization_complete_notified", False):
            self._optimization_complete_notified = True
            self.callback_manager.on_optimization_complete(result)

        self._log_local_only_summary()

        self._log_completion_cost(result)

    def _log_completion_cost(self, result: OptimizationResult) -> None:
        """Log the completion line; a floor is printed as a minimum, not exact."""
        cost_status = self.cost_enforcer.get_status()
        cost_text = (
            f"at least ${cost_status.accumulated_cost_usd:.4f} (some cost unmeasured)"
            if cost_status.unmeasured_trial_count > 0
            else f"${cost_status.accumulated_cost_usd:.4f}"
        )
        logger.info(
            f"Optimization {self._optimization_id} completed: "
            f"{len(self._trials)} trials, best score: "
            f"{'N/A' if result.best_score is None else f'{result.best_score:.4f}'}, "
            f"total cost: {cost_text}"
        )

    def _finalize_failed_backend_session(
        self,
        session_id: str | None,
        failure: BaseException,
    ) -> None:
        """Best-effort terminal finalize for exception exits."""
        # #1939: the LOCAL record must go terminal even when the backend
        # finalize below is skipped (offline / tracking disabled).
        self.backend_session_manager.finalize_local_session(
            session_id, OptimizationStatus.FAILED
        )
        if (
            getattr(self, "_session_finalized", False)
            or not self.backend_session_manager.backend_tracking_enabled
            or not self.backend_session_manager.finalize_egress_allowed()
            or session_id is None
        ):
            return

        terminal_reason = self._stop_reason or type(failure).__name__
        try:
            self.backend_session_manager.finalize_session(
                session_id,
                OptimizationStatus.FAILED,
                stop_reason=self._stop_reason,
            )
        except Exception as finalize_error:
            logger.warning(
                "Failed to finalize backend session %s as FAILED after %s: %s",
                session_id,
                terminal_reason,
                finalize_error,
                exc_info=True,
            )
        finally:
            self._session_finalized = True

    def _label_with_sync_session_id(
        self, exc: BaseException, syncable_id: str | None
    ) -> None:
        """Write an ALREADY-RESOLVED syncable id onto ``exc`` (#2029).

        Split out of ``_attach_sync_session_id`` so a second object can be
        labelled with the *same* answer instead of re-probing storage. The
        generic-failure handler labels the original exception and then builds an
        ``OptimizationError`` wrapper around it; probing twice there meant the
        wrapper — the only object the caller ever sees — could end up carrying
        ``None`` (or a different id) because the second probe declined or the
        store had moved on, while the valid id sat on the unreachable-by-default
        ``__cause__``. One probe, one answer, both objects.

        Assignment is unconditional and lands on the INSTANCE, for the reasons
        spelled out on ``_attach_sync_session_id``: the attribute describes THIS
        raise, so ``None`` must overwrite a stale value, and writing to the
        class would poison every other exception object in the process.

        KNOWN BOUNDARY — an exception that refuses attribute assignment cannot
        be labelled. A caller-defined ``OptimizationError`` subclass declared as
        a frozen dataclass, or one with a restrictive ``__setattr__`` / a
        ``__slots__`` without this field, makes the line below raise. There is
        deliberately no fallback for the identity-preserving branches: they must
        re-raise the caller's own object unchanged (for ``ResolutionError``, RFC
        0001 §3.4 typed identity depends on it), so substituting a labelled copy
        is not available and the id simply does not ride along. This is not
        swallowed: the assignment failure escapes into ``_attach_sync_session_id``'s
        guarded handler — the write happens in that method's ``finally``, inside
        its ``try`` — and is reported by its ``logger.warning(..., exc_info=True)``
        rather than replacing the run's real failure. ``OptimizedFunction``'s
        post-orchestrator call site guards it the same way. Ordinary
        ``OptimizationError`` / ``ResolutionError`` carry class-level defaults for
        the field and are unaffected.
        """
        exc.sync_session_id = syncable_id  # type: ignore[attr-defined]

    def _attach_sync_session_id(
        self, exc: BaseException, session_id: str | None
    ) -> str | None:
        """Attach the syncable LOCAL session id to the exception the caller
        receives (#2029), the failure-path twin of the #2020 assignment at
        _finalize_optimization. Returns the id it resolved, so a caller that
        must label a second object (the wrapper branch) can reuse this answer
        via ``_label_with_sync_session_id`` rather than probe storage again.

        Called at each raise site rather than inside
        _finalize_failed_backend_session so the raise-site contract stays
        visible where the object is raised. Ordering note: that finalizer is
        STILL not wholly guarded, so "call it first, then attach" would let a
        failure skip the attach. Every call site therefore pairs the two in
        ``try: finalize … finally: attach``, which is what actually makes the
        attach unskippable.

        What changed (#2048): ``finalize_local_session`` used to be part of the
        unguarded surface and no longer is — it now guards its whole body, not
        just its storage write. The remaining hole is the egress/tracking
        pre-check block BETWEEN it and the backend ``finalize_session``
        (``backend_tracking_enabled`` / ``backend_egress_disabled``), which is
        still bare. So the ``try/finally`` here is not redundant; it is just
        guarding a smaller surface than when this note was written. Attaching after the finalize (not
        before) is deliberate: the id must describe the run in its terminal
        state.

        ALWAYS assigns, including ``None``. The attribute describes THIS raise,
        so a declining predicate must overwrite whatever is there rather than
        leave it. Assigning only on success would let a re-raised exception
        *instance* — the same object raised by an earlier run, or shared by two
        concurrent runs — keep the previous run's id and send the caller off to
        upload the wrong session. Written to the instance, never the class, for
        the same reason. Class-level defaults on ``OptimizationError`` /
        ``ResolutionError`` mean the attribute already reads ``None`` before
        this ever runs.

        Never raises for anything the caller could reasonably continue from.
        ``syncable_local_session_id()`` is documented safe, but only its
        durability half is actually inside a try — the locality clauses are not
        — and neither the probe nor the diagnostic that reports the probe's
        failure may replace the caller's original exception with its own error
        (for a ``ResolutionError`` that would destroy the RFC 0001 §3.4 typed
        identity callers match on). The recovery ``logger.warning`` is
        therefore itself guarded: an application logging handler whose
        ``emit()`` raises is not permitted to become the run's failure.

        BaseException boundary, chosen deliberately: only ``Exception`` is
        absorbed. ``KeyboardInterrupt`` / ``SystemExit`` raised *inside* this
        helper propagate and do replace the original error — accepted, because
        a best-effort diagnostic silently eating the interpreter's or the
        user's request to stop is the worse failure of the two (an
        un-interruptible run). The attribute assignment still happens first, in
        a ``finally``, so even that exit leaves the caller's exception
        correctly labelled.
        """
        syncable_id: str | None = None
        try:
            try:
                syncable_id = self.backend_session_manager.syncable_local_session_id(
                    session_id
                )
            finally:
                # Unconditional, and last-write-wins over any stale value.
                self._label_with_sync_session_id(exc, syncable_id)
        except Exception:
            try:
                logger.warning(
                    "Could not determine a `traigent sync` id for the failed "
                    "optimization %s; the local record may still be on disk — "
                    "run `traigent local list` to look it up.",
                    self._optimization_id,
                    exc_info=True,
                )
            except Exception:
                # A broken logging handler must not become the run's failure.
                pass
        return syncable_id

    async def _finalize_user_cancelled_optimization(
        self,
        session_id: str | None,
        session_span: Any,
        interrupt: BaseException,
    ) -> OptimizationResult:
        """Finalize completed trials after a user interrupt."""
        self._stop_reason = "user_cancelled"
        self._status = OptimizationStatus.CANCELLED
        finished = len(getattr(self, "_trials", None) or ())
        planned = getattr(self, "_max_trials", None)
        progress = (
            f"{finished} of {planned} trials finished"
            if isinstance(planned, int) and planned > 0
            else f"{finished} trial(s) finished"
        )
        logger.warning(
            "Optimization %s was cancelled by the user (%s): %s; the result is "
            "partial (status=cancelled, stop_reason=user_cancelled).",
            self._optimization_id,
            type(interrupt).__name__,
            progress,
        )
        result = self._create_optimization_result()
        self._add_winner_stability_cost_to_result(
            result,
            self._winner_stability_accounted_cost,
            getattr(self, "_winner_stability_unmeasured_reruns", 0),
        )
        try:
            await self._finalize_optimization(result, session_id, session_span)
        except CloudBrainUnavailableError:
            # Required cloud forbids returning a partial result without the
            # backend record (#2510); the best-effort handler below is for
            # optional tracking only.
            raise
        except Exception as finalize_error:
            logger.warning(
                "Finalization failed after user interrupt; returning partial "
                "optimization result with %d completed trial(s): %s",
                len(self._trials),
                finalize_error,
                exc_info=True,
            )
        # asyncio.run() delivers Ctrl-C to the running coroutine as
        # CancelledError before it can re-raise KeyboardInterrupt. This public
        # optimize() boundary intentionally returns the same cancelled partial
        # result as the direct KeyboardInterrupt path; a second cancellation
        # during finalization is not caught above and still propagates.
        return result

    def _fail_closed_on_empty_smart_managed_run(self) -> None:
        """Reject a cloud-required smart run that executed zero *successful*
        trials.

        A smart algorithm (``bayesian``/``tpe``/``cmaes``/``nsga2``/
        ``optuna*``) resolves to a ``CLOUD_REQUIRED`` policy whose managed
        cloud path must either produce a successful trial or raise. When that
        managed path returns with no successful trial — whether because it
        ran zero trials, or because every trial it did run FAILED or was
        PRUNED — the run would otherwise be finalized as a silent
        ``COMPLETED`` result with ``best_config=None`` — the exact
        silent-empty failure of issue #1681 (follow-up: #1703). Surface it as
        an actionable error instead of a hollow success.

        Deliberately narrow so it never hijacks a legitimate empty stop:

        * only fires when no trial in ``self._trials`` is ``is_successful``
          (a non-empty ``self._trials`` whose members are all FAILED/PRUNED
          is the same silent-empty shape as truly zero trials — keying on
          ``bool(self._trials)`` alone missed it, issue #1703);
        * only when the resolved policy is ``CLOUD_REQUIRED`` (a smart
          algorithm), never for local/hybrid/cloud-brain runs;
        * leaves an explicit ``max_trials<=0`` no-op run alone (mirrors the
          ``_try_cloud_execution`` guard for non-positive trial budgets);
        * defers to already-owned stop causes (timeout / user cancel / cost
          limit #1684 / vendor or network error) rather than relabeling them,
          whether or not trials were attempted.
        """

        if any(trial.is_successful for trial in self._trials):
            return
        policy = policy_from_config(self.traigent_config)
        if not policy_is_cloud_required(policy):
            return
        if self._max_trials is not None and self._max_trials <= 0:
            return
        if self._stop_reason in _EMPTY_SMART_RUN_OWNED_STOP_REASONS:
            return

        algorithm = getattr(policy, "algorithm", None) or "the requested algorithm"
        executed = len(self._trials)
        if executed:
            raise OptimizationError(
                f"Smart optimization ('{algorithm}') requires the Traigent "
                "managed cloud service, but the run finished with "
                f"{executed} executed trial(s), none of which succeeded (all "
                "failed or were pruned) -- no best configuration. A "
                "cloud-required run must not silently report success. The "
                "local SDK runs only 'grid' and 'random'; connect to a "
                "Traigent backend that provides smart optimization, or call "
                "optimize(algorithm='grid') / optimize(algorithm='random') to "
                "run locally."
            )
        raise OptimizationError(
            f"Smart optimization ('{algorithm}') requires the Traigent managed "
            "cloud service, but the run finished without executing a single "
            "trial (0 trials, no best configuration). The managed backend "
            "path returned no trial guidance, and a cloud-required run must "
            "not silently report success. The local SDK runs only 'grid' and "
            "'random'; connect to a Traigent backend that provides smart "
            "optimization, or call "
            "optimize(algorithm='grid') / optimize(algorithm='random') to run "
            "locally."
        )

    def _cancel_for_zero_timeout(self) -> OptimizationResult:
        # Attribute to the cumulative budget when its deadline was the
        # binding clamp (issue #1980); else the per-run timeout.
        self._stop_reason = (
            "execution_budget"
            if getattr(self, "_timeout_source", None) == "execution_budget"
            else "timeout"
        )
        self._deadline_hard_stop = True
        self._status = OptimizationStatus.CANCELLED
        return self._create_optimization_result()

    async def _run_loop_under_deadline(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
        function_identifier: str | None,
    ) -> None:
        if self.timeout is not None and self.timeout > 0:
            # Hard wall-clock watchdog (issue #1266). The per-trial
            # _should_stop() timeout is only evaluated *between* trials, so a
            # single hung trial — a deadlocked sampler, a stuck LLM call, or a
            # worker thread aborted by a native (pyo3) panic whose future
            # never resolves — would otherwise hang the run forever despite
            # an explicit timeout. wait_for() enforces the deadline even when
            # control never returns to the loop's own check, turning an
            # indefinite deadlock into a clean, catchable stop that still
            # finalizes with the best trial found so far. A bounded grace
            # margin (25% of the budget, floored at 1s and capped at 5min)
            # lets the normal between-trial check stop cleanly first, while
            # still capping wasted LLM spend on a true hang.
            grace = min(max(self.timeout * 0.25, 1.0), 300.0)
            watchdog_deadline = self.timeout + grace
            self.backend_session_manager.ensure_run_id_recorded(session_id)
            try:
                await asyncio.wait_for(
                    self._run_optimization_loop(
                        func, dataset, session_id, function_identifier
                    ),
                    timeout=watchdog_deadline,
                )
            except TimeoutError:
                # Attribute the hung-trial deadline to the cumulative budget
                # when its deadline was the binding clamp (issue #1980); else
                # the per-run timeout, unchanged.
                self._stop_reason = (
                    "execution_budget"
                    if getattr(self, "_timeout_source", None) == "execution_budget"
                    else "timeout"
                )
                self._deadline_hard_stop = True
                logger.warning(
                    "Optimization %s exceeded its wall-clock deadline "
                    "(%.1fs incl. grace); a trial appears to have hung. "
                    "Stopping and finalizing with %d completed trial(s).",
                    self._optimization_id,
                    watchdog_deadline,
                    len(self._trials),
                )
        else:
            self.backend_session_manager.ensure_run_id_recorded(session_id)
            await self._run_optimization_loop(
                func, dataset, session_id, function_identifier
            )

    def _record_unexpected_run_failure(
        self, session_id: str | None, e: Exception
    ) -> str | None:
        self._status = OptimizationStatus.FAILED
        if not self._stop_reason:
            self._stop_reason = "error"
        # #2029: recovery FIRST, diagnostics second. The log line below
        # renders `e`, which calls user-controlled `__str__`; when that
        # raises, doing it first meant the local session was never
        # finalized FAILED, no id was attached, and the caller received the
        # formatting error instead of the real failure. Both renderings now
        # go through _safe_exception_text, AND both happen after the
        # recovery work, so neither ordering nor `__str__` can strand a run.
        try:
            self._finalize_failed_backend_session(session_id, e)
        finally:
            syncable_id = self._attach_sync_session_id(e, session_id)
        try:
            logger.error(
                "Optimization %s failed: %s",
                self._optimization_id,
                _safe_exception_text(e),
            )
        except Exception:
            # #2029: this diagnostic is a call into application code —
            # a logging handler whose emit() raises (a misconfigured
            # Sentry/Datadog transport is the usual culprit) would
            # otherwise propagate from here and REPLACE the caller's
            # failure with a logging error, costing them both the
            # ResolutionError's RFC 0001 §3.4 typed identity and the
            # sync id just attached. Same boundary as
            # _attach_sync_session_id / _safe_exception_text: only
            # Exception is absorbed, so a KeyboardInterrupt/SystemExit
            # raised in a handler still stops the run.
            pass
        return syncable_id

    async def _run_optimization_with_tracing(
        self,
        func: Callable[..., Any],
        dataset: Dataset,
        session_id: str | None,
        function_identifier: str | None,
        session_span: Any,
    ) -> OptimizationResult:
        """Run optimization with tracing enabled."""
        # Cost approval already ran in _initialize_optimization_run, before
        # the backend session was created (#2960).
        self._apply_resume(dataset)

        try:
            await self._link_snapshot_start(session_id)

            # Check for immediate timeout
            if self.timeout is not None and self.timeout == 0:
                zero_timeout_result = self._cancel_for_zero_timeout()
                # The session already exists: finalize it once with the reason
                # instead of stranding it RUNNING (#2508).
                await self._finalize_optimization(
                    zero_timeout_result, session_id, session_span
                )
                return zero_timeout_result

            await self._run_loop_under_deadline(
                func, dataset, session_id, function_identifier
            )

            # A cloud-required (smart) run that executed zero trials must not be
            # reported as a silent COMPLETED with best_config=None: fail closed
            # with an actionable error instead (issue #1681).
            self._fail_closed_on_empty_smart_managed_run()

            # Set final status. A hard wall-clock cutoff (per-run timeout OR a
            # binding ExecutionBudget deadline via the watchdog, issue #1980) is
            # CANCELLED; a graceful mid-loop budget stop is COMPLETED like
            # cost_limit / max_samples.
            self._status = (
                OptimizationStatus.CANCELLED
                if self._stop_reason == "timeout"
                or getattr(self, "_deadline_hard_stop", False)
                else OptimizationStatus.COMPLETED
            )

            result = self._create_optimization_result()
            # Opt-in measured winner rerun (winner_stability_reps > 0). Runs
            # only on this normally-completed path — never after a
            # cancellation, timeout, or failure — and before finalize so the
            # recorded block rides the same persistence pass as the result.
            await self._maybe_run_winner_stability(result, func, dataset, session_id)
            # Reruns serve LLM calls too: provenance is final only now (#2516).
            self._refresh_mock_provenance(result)
            await self._finalize_optimization(result, session_id, session_span)
            return result

        except (KeyboardInterrupt, asyncio.CancelledError) as interrupt:
            return await self._finalize_user_cancelled_optimization(
                session_id, session_span, interrupt
            )

        except OptimizationError as e:
            self._status = OptimizationStatus.FAILED
            if not self._stop_reason:
                self._stop_reason = "error"
            # #2029: `finally`, not a plain next statement — only the *backend*
            # finalize inside _finalize_failed_backend_session is guarded, so a
            # local-storage-handle failure would otherwise skip the attach and
            # cost the caller the only handle to the stranded trials.
            try:
                self._finalize_failed_backend_session(session_id, e)
            finally:
                self._attach_sync_session_id(e, session_id)
            raise
        except Exception as e:
            from traigent.knobs import ResolutionError

            syncable_id = self._record_unexpected_run_failure(session_id, e)
            if isinstance(e, ResolutionError):
                # RFC 0001 §3.4: the typed fail-closed governance rejection
                # IS the public contract — callers distinguish a stale
                # certificate / evidence leak from a generic optimization
                # failure. Never dilute it into OptimizationError. Attaching an
                # attribute does not change its type identity.
                raise
            wrapped = OptimizationError(
                f"Optimization failed: {_safe_exception_text(e)}"
            )
            # #2029: reuse the id already resolved above rather than probing
            # storage a second time. A second probe that declines or throws
            # would leave the WRAPPER — the only object the caller sees —
            # carrying None while the valid id hides on __cause__.
            self._label_with_sync_session_id(wrapped, syncable_id)
            raise wrapped from e
        except BaseException as e:
            # #2029: a BaseException that is neither Exception nor the
            # KeyboardInterrupt/CancelledError pair handled above — SystemExit,
            # GeneratorExit, pytest's outcome exceptions — used to escape past
            # every handler: the run was never marked FAILED and no id was
            # attached, while the docs promised the id unqualifiedly. Handled
            # here so code and docs agree, deliberately as the *narrowest*
            # possible handler: same recovery work as the Exception branch, no
            # wrapping (an exit must keep its exact type), and an unconditional
            # bare `raise`. Nothing is swallowed — the exit still exits, it just
            # leaves a finalized session and a named id behind it.
            self._status = OptimizationStatus.FAILED
            # `_stop_reason` is left alone on purpose: unset, the finalizer's
            # terminal reason becomes `type(failure).__name__` ("SystemExit"),
            # which describes this exit far better than a generic "error".
            try:
                self._finalize_failed_backend_session(session_id, e)
            finally:
                self._attach_sync_session_id(e, session_id)
            raise
        finally:
            await self._cleanup_backend_client()
            await self._cleanup_hybrid_lifecycle()

    def _abandon_optuna_trial(
        self,
        optuna_trial_id: int | None,
        *,
        reason: str,
        config: dict[str, Any] | None = None,
        status: TrialStatus = TrialStatus.PRUNED,
        pruned_step: int = 0,
    ) -> None:
        """Finalize an asked Optuna trial that will never be executed.

        Deferred cleanup: this ask/tell residual is guarded for local execution
        and should be genericized or removed with the parallel path follow-up.

        Creates a TrialResult for the abandoned trial and:
        1. Appends it to self._trials so it appears in OptimizationResult
        2. Logs the trial via the logger facade
        3. Notifies the optimizer so it can update its internal state

        Args:
            optuna_trial_id: The Optuna trial ID to abandon.
            reason: Human-readable reason for abandonment.
            config: The configuration that was to be evaluated (if available).
            status: Trial status (default PRUNED).
            pruned_step: Step at which pruning occurred.
        """

        if optuna_trial_id is None:
            return
        if not isinstance(optuna_trial_id, int):
            logger.debug(
                "Skipping abandon for non-int optuna_trial_id=%r", optuna_trial_id
            )
            return

        trial_result = TrialResult(
            trial_id=f"optuna_{optuna_trial_id}",
            config=config or {},
            metrics={},
            status=status,
            duration=0.0,
            timestamp=datetime.now(UTC),
            error_message=reason,
            metadata={
                "pruned_step": pruned_step,
                "stop_reason": reason,
                _ABANDONED_TRIAL_METADATA_KEY: True,
            },
        )

        # Record the abandoned trial in the trials list and log it
        self._trials.append(trial_result)
        self._log_trial(trial_result)

        self._notify_optimizer_of_result(trial_result, optuna_trial_id)

    def _extract_prune_step(self, metadata: dict[str, Any] | None) -> int:
        """Extract prune step from trial metadata."""
        if not metadata:
            return 0
        for key in ("pruned_step", "pruned_at_step", "step"):
            raw_value = metadata.get(key)
            if raw_value is not None:
                try:
                    return int(raw_value)
                except (TypeError, ValueError):
                    continue
        return 0

    def _extract_objective_values(self, metrics: dict[str, Any]) -> list[float]:
        """Extract objective values from trial metrics."""
        values: list[float] = []
        for objective in self.optimizer.objectives:
            metric_value = _resolve_objective_metric(objective, metrics)
            values.append(float(metric_value if metric_value is not None else 0.0))
        return values

    def _notify_pruned_trial(
        self, trial_result: TrialResult, optuna_trial_id: int
    ) -> bool:
        """Notify optimizer of pruned/cancelled trial. Returns True if handled."""
        metadata = trial_result.metadata or {}
        prune_step = self._extract_prune_step(metadata)
        reason = (
            trial_result.error_message or metadata.get("stop_reason") or "trial_pruned"
        )

        if hasattr(self.optimizer, "report_trial_pruned"):
            self.optimizer.report_trial_pruned(optuna_trial_id, prune_step)  # type: ignore[attr-defined]
            return True

        if hasattr(self.optimizer, "report_trial_result"):
            self.optimizer.report_trial_result(  # type: ignore[arg-type, attr-defined]
                optuna_trial_id,
                None,
                metadata={
                    "state": "pruned",
                    "pruned_at_step": prune_step,
                    "reason": reason,
                },
            )
            return True

        if hasattr(self.optimizer, "report_trial_failure"):
            self.optimizer.report_trial_failure(optuna_trial_id, reason)  # type: ignore[attr-defined]
            return True

        return False

    def _notify_completed_trial(
        self, trial_result: TrialResult, optuna_trial_id: int
    ) -> bool:
        """Notify optimizer of completed trial. Returns True if handled."""
        if not hasattr(self.optimizer, "report_trial_result"):
            return False

        metrics = trial_result.metrics or {}
        if self._cost_objective_unmeasured(metrics):
            # The trial's cost objective is UNKNOWN. Telling the optimizer 0.0
            # would teach its sampler that this configuration is free (#2517);
            # an unknown objective value is reported as no result instead, the
            # same way the ranking and Pareto code leave such a trial out.
            reporter = getattr(self.optimizer, "report_trial_failure", None)
            if callable(reporter):
                reporter(
                    optuna_trial_id,
                    "cost objective unmeasured: no cost was captured for this trial",
                )
                return True
            return False
        values = self._extract_objective_values(metrics)
        payload: float | list[float] = values if len(values) > 1 else values[0]
        self.optimizer.report_trial_result(optuna_trial_id, payload)
        return True

    def _cost_objective_unmeasured(self, metrics: dict[str, Any]) -> bool:
        """True when a declared cost objective has no measured value (#2517).

        A trial flagged ``cost_unmeasured``, or one that carries no cost under a
        declared cost objective, has an unknown cost objective: it must not be
        reported to the optimizer as a measured value.
        """
        objectives = [
            name
            for name in (getattr(self.optimizer, "objectives", None) or [])
            if isinstance(name, str) and name in MEASURED_ONLY_METRICS
        ]
        if not objectives:
            return False
        if is_cost_unmeasured(metrics):
            return True
        for name in objectives:
            value = metrics.get(name)
            if value is None and name == "cost":
                value = metrics.get("total_cost")
            if value is None or isinstance(value, bool):
                return True
            try:
                if not math.isfinite(float(value)):
                    return True
            except (TypeError, ValueError):
                return True
        return False

    def _notify_failed_trial(
        self, trial_result: TrialResult, optuna_trial_id: int
    ) -> bool:
        """Notify optimizer of failed trial. Returns True if handled."""
        if not hasattr(self.optimizer, "report_trial_failure"):
            return False

        self.optimizer.report_trial_failure(
            optuna_trial_id, trial_result.error_message or "Unknown error"
        )
        return True

    def _notify_optimizer_of_result(
        self, trial_result: TrialResult, optuna_trial_id: int | None
    ) -> None:
        """Notify optimizers that support ask/tell about trial outcomes."""
        if optuna_trial_id is None or not isinstance(optuna_trial_id, int):
            if optuna_trial_id is not None:
                logger.debug(
                    "Skipping optimizer notification for non-int optuna_trial_id=%r",
                    optuna_trial_id,
                )
            return

        status = trial_result.status
        if status in {TrialStatus.PRUNED, TrialStatus.CANCELLED}:
            self._notify_pruned_trial(trial_result, optuna_trial_id)
        elif status == TrialStatus.COMPLETED:
            self._notify_completed_trial(trial_result, optuna_trial_id)
        elif status == TrialStatus.FAILED:
            self._notify_failed_trial(trial_result, optuna_trial_id)

    def mark_max_trials_sdk_default(self) -> None:
        """Record that ``max_trials`` is the SDK default, not the user's choice."""
        self._max_trials_is_sdk_default = True

    @staticmethod
    def _describe_unmeasured_cost_stop(enforcer: Any, trials: int) -> str | None:
        if enforcer is not None and not enforcer.unknown_cost_cap_waived:
            status = enforcer.get_status()
            if status.unknown_cost_mode and _spend_reached_limit(
                status.accumulated_cost_usd, status.limit_usd
            ):
                return (
                    f"Stopped at {trials} trials: the cost limit "
                    f"({format_usd(status.limit_usd)}) was reached by known spend "
                    f"of at least {format_usd(status.accumulated_cost_usd)} (a "
                    f"minimum: cost is unmeasured for "
                    f"{status.unmeasured_trial_count} of "
                    f"{status.trial_count} trials)."
                )
            if status.unknown_cost_mode:
                return (
                    f"Stopped at {trials} trials: cost is unmeasured for "
                    f"{status.unmeasured_trial_count} of {status.trial_count} "
                    "trials, so the cost limit cannot bound spend and the "
                    f"default safety limit of "
                    f"{enforcer.config.fallback_trial_limit} trials applied "
                    "(TRAIGENT_FALLBACK_TRIAL_LIMIT). In a local run, pass "
                    "max_trials=... to run more; a managed run keeps this limit."
                )
        return None

    def _describe_stop(self) -> str | None:
        """One sentence saying why this run was cut short, or None.

        Recorded as ``metadata["stop_detail"]`` and printed under the results
        table, so a run cut by a limit the user never set (the SDK default
        ``max_trials``, or the unmeasured-cost safety limit) says so instead of
        ending silently (Traigent#2518).
        """
        reason = self._stop_reason
        trials = len(self._trials)
        if reason == "max_trials_reached":
            if getattr(self, "_max_trials_is_sdk_default", False):
                return (
                    f"Stopped at {trials} trials: the SDK default max_trials="
                    f"{self.max_trials} applied because none was passed. Pass "
                    "max_trials=... to run more."
                )
            return f"Stopped at {trials} trials: max_trials={self.max_trials} reached."
        if reason == "cost_limit":
            enforcer = getattr(self, "cost_enforcer", None)
            unmeasured_detail = OptimizationOrchestrator._describe_unmeasured_cost_stop(
                enforcer, trials
            )
            if unmeasured_detail is not None:
                return unmeasured_detail
            zero_trial = getattr(enforcer, "zero_trial_stop_detail", None)
            if callable(zero_trial) and (detail := zero_trial(trials)):
                return str(detail)
            return f"Stopped at {trials} trials: the cost limit was reached."
        if reason == "max_samples_reached":
            return f"Stopped at {trials} trials: max_total_examples reached."
        if reason == "timeout":
            return f"Stopped at {trials} trials: the timeout elapsed."
        return None

    def waive_unknown_cost_trial_cap(self) -> None:
        """The user sized this run explicitly; see CostEnforcer (#2441)."""
        cost_enforcer = getattr(self, "cost_enforcer", None)
        if cost_enforcer is not None:
            cost_enforcer.waive_unknown_cost_trial_cap()

    def set_snapshot_g1_required(self, deadline_days: int | None = None) -> None:
        """Send the closed ``snapshot_g1_required`` flag (and deadline) at run registration."""
        self.backend_session_manager.set_snapshot_g1_required(deadline_days)

    def set_snapshot_g1_pending(self, deadline_days: int | None = None) -> None:
        """Mark the offline local session as carrying pending G1 intent."""
        self.backend_session_manager.set_snapshot_g1_pending(deadline_days)

    def add_stop_condition(self, condition: StopCondition) -> None:
        """Register an extra stop condition (e.g. the strict cost-usage guard)."""
        self._stop_condition_manager.add_condition(condition)

    def _should_stop(self, trial_count: int) -> bool:
        """Check if optimization should stop.

        Args:
            trial_count: Current number of trials completed

        Returns:
            True if optimization should stop
        """
        # Evaluate reusable stop conditions first
        stop_triggered, reason = self._stop_condition_manager.should_stop(self._trials)
        if stop_triggered:
            # Map stop condition reasons to StopReason literals
            reason_mapping: dict[str | None, StopReason] = {
                "max_samples": "max_samples_reached",
                "max_trials": "max_trials_reached",
                "plateau": "plateau",
                "cost_limit": "cost_limit",
                "execution_budget": "execution_budget",
                "timeout": "timeout",
                "metric_limit": "metric_limit",
                "convergence": "convergence",
                "semantic_saturation": "semantic_saturation",
                "safety_constraint": "safety_constraint",
                "safety_constraint_insufficient_evidence": (
                    "safety_constraint_insufficient_evidence"
                ),
                "no_usage_captured": "no_usage_captured",
            }
            mapped_reason = reason_mapping.get(reason, "condition")
            if (
                mapped_reason in ("cost_limit", "execution_budget")
                or not self._stop_reason
            ):
                self._stop_reason = mapped_reason
            logger.info("Stopping: %s condition triggered", self._stop_reason)
            return True

        elapsed = 0.0
        if self.timeout and self._start_time:
            elapsed = time.time() - self._start_time

        logger.debug(
            "Stop check: trials=%s elapsed=%.2fs best_score=%s",
            trial_count,
            elapsed,
            getattr(self.optimizer, "_best_score", None),
        )

        if self.timeout and self._start_time and elapsed >= self.timeout:
            logger.info(f"Stopping: reached timeout ({self.timeout}s)")
            self._stop_reason = "timeout"
            return True

        optimizer_stop = self.optimizer.should_stop(self._trials)
        logger.debug("Optimizer should_stop returned %s", optimizer_stop)
        if optimizer_stop:
            logger.info("Stopping: optimizer requested stop")
            self._stop_reason = "optimizer"
            return True

        return False

    def _log_progress(self, trial_count: int) -> None:
        """Log optimization progress.

        Args:
            trial_count: Current number of trials
        """
        total_trials = len(self._trials)
        success_count = self._successful_trials

        best_score: float | None = None
        best_trial = self.best_result
        if best_trial and self.optimizer.objectives:
            primary_objective = self.optimizer.objectives[0]
            best_score = best_trial.get_metric(primary_objective)

        success_rate = (success_count / total_trials) if total_trials else 0.0

        elapsed = time.time() - self._start_time if self._start_time else 0.0

        logger.info(
            f"Progress: {trial_count} trials, "
            f"best score: {'N/A' if best_score is None else f'{best_score:.4f}'}, "
            f"success rate: {success_rate:.2%}, "
            f"elapsed: {elapsed:.1f}s"
        )

    def register_metric(self, spec: MetricSpec) -> None:
        """Register or override a metric specification for aggregation."""
        self.metric_registry.register(spec)

    def set_resume_source(self, prior: OptimizationResult | None) -> None:
        """Set the validated prior result whose matching trials this run reuses.

        Same seam as ``knob_resolver``/``execution_budget``: set after
        construction, applied at run start by :meth:`_apply_resume`. Local runs
        only; the caller (``OptimizedFunction``) enforces that (#1697).
        """
        self._resume_source = prior

    @staticmethod
    def _resume_dataset_example_ids(dataset: Dataset | None) -> list[str] | None:
        """Stable example ids of ``dataset`` for resume matching (None when empty)."""
        if dataset is None or not dataset.examples:
            return None
        from traigent.identity.examples import result_identity_fields

        return [
            str(result_identity_fields(ex, f"example_{i}")["example_id"])
            for i, ex in enumerate(dataset.examples)
        ]

    def _exclude_blocked_resume_configs(self, blocked_configs: Any) -> None:
        """Tell the optimizer never to retry in-flight prior trials (unknown outcome)."""
        mark = getattr(self.optimizer, "mark_config_evaluated", None)
        if not callable(mark):
            return
        for config in blocked_configs:
            try:
                mark(config)
            except (ValueError, TypeError, KeyError, AttributeError):
                logger.warning("resume_from: optimizer could not exclude a config")

    @staticmethod
    def _baseline_already_covered(
        baseline: dict[str, Any], reusable: Any, blocked_configs: Any
    ) -> bool:
        """True when the baseline config is among reused or blocked prior configs."""
        return any(
            all(c.get(k) == v for k, v in baseline.items())
            for c in [t.config for t in reusable] + list(blocked_configs)
        )

    def _drop_seeds_covered_by_resume(
        self, reusable: Any, blocked_configs: Any
    ) -> None:
        """Drop seeds already evaluated (reused) or in flight (never retried)."""
        if not self._seed_configs:
            return
        kept = [
            seed
            for seed in self._seed_configs
            if not self._baseline_already_covered(seed, reusable, blocked_configs)
        ]
        dropped = len(self._seed_configs) - len(kept)
        if dropped:
            logger.info(
                "resume_from: skipped %d seed config(s) already covered by prior trials.",
                dropped,
            )
        self._seed_configs = kept

    def _adopt_reusable_trials(self, reusable: Any) -> tuple[float, int]:
        """Adopt prior trials into this run; return (known reused cost, unknown-cost count)."""
        reused_cost = 0.0
        unknown_cost_trials = 0
        mark_reused = getattr(self.optimizer, "mark_config_evaluated", None)
        for trial in reusable:
            self._trials.append(trial)
            if is_cost_unmeasured(trial.metrics):
                unknown_cost_trials += 1
            cost = self._extract_trial_cost(trial)
            if cost is not None:
                reused_cost += cost
            if trial.is_successful:
                self._successful_trials += 1
                self.optimizer.update_best(trial)
                self._update_best_trial_cache(trial)
            if callable(mark_reused):
                try:
                    mark_reused(trial.config)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    logger.warning(
                        "resume_from: optimizer could not record a reused "
                        "configuration (%s)",
                        type(exc).__name__,
                    )
        return reused_cost, unknown_cost_trials

    def _apply_resume(self, dataset: Dataset | None = None) -> int:
        """Seed this run with reusable trials from the resume source (#1697).

        Reused trials count toward ``max_trials`` and the result, are marked in
        trial metadata, and are told to the optimizer so it does not propose the
        same configuration again. Their cost is reported in the result totals but
        is NOT charged to this run's cost enforcer (this run did not spend it).
        Unfinished or unknown-status prior trials are neither reused nor retried.
        Returns the number of trials reused.
        """
        prior = getattr(self, "_resume_source", None)
        if prior is None:
            return 0
        from traigent.core.resume import (
            plan_resume,
            warn_if_not_reusable,
        )

        example_ids = self._resume_dataset_example_ids(dataset)
        space_keys = tuple(getattr(self.optimizer, "config_space", {}) or {})
        plan = plan_resume(
            prior,
            self.artifact_fingerprints,
            max_trials=self.max_trials,
            dataset_example_ids=example_ids,
            config_keys=space_keys,
        )
        self._resume_prefill = plan.prefill
        if plan.prefill is not None:
            from traigent.evaluators.base import bind_resume_prefill

            self._resume_prefill_token = bind_resume_prefill(plan.prefill)
        warn_if_not_reusable(plan)
        reused_cost, unknown_cost_trials = self._adopt_reusable_trials(plan.reusable)
        self._exclude_blocked_resume_configs(plan.blocked_configs)
        baseline = getattr(self, "_default_config", None)
        if baseline and self._baseline_already_covered(
            baseline, plan.reusable, plan.blocked_configs
        ):
            # The baseline was already evaluated (reused) or is in flight with an
            # unknown outcome (never retried); do not spend a trial on it.
            self._default_config_used = True
        self._drop_seeds_covered_by_resume(plan.reusable, plan.blocked_configs)
        self._resume_summary = {
            "reused_trials": len(plan.reusable),
            "unfinished_prior_trials_not_reused": plan.not_reusable_unfinished,
            "other_prior_trials_not_reused": plan.not_reusable_other,
            "prior_trials_dropped_over_max_trials": plan.dropped_over_max_trials,
            "identity_mismatch": list(plan.mismatched_components),
            "reused_known_cost": reused_cost,
            "reused_unknown_cost_trials": unknown_cost_trials,
            "partial_trials_with_reusable_examples": plan.partial_trials,
            "cost_charged_to_this_run_limit": False,
        }
        logger.info(
            "resume_from: reused %d prior trial(s); %d unfinished prior trial(s) "
            "not reused or retried.",
            len(plan.reusable),
            plan.not_reusable_unfinished,
        )
        return len(plan.reusable)

    def _log_trial(self, trial_result: TrialResult) -> None:
        """Legacy hook for logging trial results."""
        if self._logger_facade.logger is not self._logger:
            self._logger_facade.attach(self._logger)
        self._logger_facade.log_trial_result(trial_result)

    def _estimate_optimization_cost(self, dataset: Dataset) -> float:
        """Estimate optimization cost. Delegates to CostEstimator."""
        return cast(float, self._cost_estimator.estimate_optimization_cost(dataset))

    def _extract_trial_cost(self, trial_result: TrialResult) -> float | None:
        """Extract cost from trial result. Delegates to CostEstimator."""
        return cast(float | None, CostEstimator.extract_trial_cost(trial_result))

    def _log_checkpoint(
        self,
        optimizer_state: dict[str, Any],
        trials_history: list[TrialResult],
        trial_count: int,
    ) -> None:
        """Legacy hook for saving checkpoints."""
        if self._logger_facade.logger is not self._logger:
            self._logger_facade.attach(self._logger)
        self._logger_facade.save_checkpoint(
            optimizer_state=optimizer_state,
            trials_history=trials_history,
            trial_count=trial_count,
        )

    @staticmethod
    def _promotion_precondition_from(session_context: Any) -> dict[str, Any] | None:
        """The agent head generation captured at step start, or None.

        A content-less session always yields a precondition (protected path): either the
        captured ``agent_ref`` + generation, or the closed ``capture_refusal`` code that
        makes a later publish refuse locally. It never degrades to "no precondition".
        """
        if getattr(session_context, "content_less", False) is True:
            precondition: dict[str, Any] = {"protected": True}
            agent_ref = getattr(session_context, "agent_ref", None)
            generation = getattr(session_context, "head_generation", None)
            environment = getattr(session_context, "head_environment", None)
            # The Backend resolves the authoritative binding from this id
            # (spec.provenance.source_session_id); it is a Backend-issued lookup key.
            session_id = getattr(session_context, "session_id", None)
            if (
                isinstance(session_id, str)
                and 0 < len(session_id) <= 128
                and isinstance(agent_ref, str)
                and agent_ref
                and isinstance(generation, int)
                and not isinstance(generation, bool)
                and isinstance(environment, str)
                and environment
            ):
                precondition.update(
                    agent_ref=agent_ref,
                    environment=environment,
                    generation=generation,
                    session_id=session_id,
                )
            else:
                refusal = getattr(session_context, "head_capture_refusal", None)
                precondition["capture_refusal"] = (
                    refusal
                    if isinstance(refusal, str) and refusal
                    else "capture_missing"
                )
            return precondition
        agent_id = getattr(session_context, "agent_id", None)
        generation = getattr(session_context, "head_generation", None)
        environment = getattr(session_context, "head_environment", None)
        if (
            not isinstance(agent_id, str)
            or not agent_id
            or isinstance(generation, bool)
            or not isinstance(generation, int)
            or not isinstance(environment, str)
            or not environment
        ):
            return None
        return {
            "agent_id": agent_id,
            "environment": environment,
            "generation": generation,
        }

    def _reset_mock_provenance(self) -> None:
        """Start a run's mock provenance: the state now, and no trials seen (#2516)."""
        self._mock_states_seen: set[bool] = set()
        self._mock_state_at_run_start = bool(is_mock_llm())
        recorder = getattr(self, "_mock_recorder", None)
        if recorder is not None:
            recorder.deactivate()
        self._mock_recorder = MockProvenanceRecorder()
        self._mock_recorder.activate()

    def record_trial_mock_state(self) -> None:
        """Record whether mock mode is on as a trial is dispatched (#2516)."""
        if not hasattr(self, "_mock_states_seen"):
            self._mock_states_seen = set()
            self._mock_state_at_run_start = bool(is_mock_llm())
        self._mock_states_seen.add(bool(is_mock_llm()))

    def _mock_provenance_metadata(self) -> dict[str, bool]:
        """Per-run mock provenance, from where responses were actually served.

        The run's recorder counts mock responses served (every MockAdapter
        interception) and non-mock LLM calls observed (LiteLLM wrappers).
        ``mock_llm_run`` is True if any mock response was served; both kinds
        observed also set ``mock_llm_mixed``. Only when no call was observed at
        all does it fall back to the per-trial dispatch record, and then to the
        state at run start for a run with no trials (fail closed: any mocked
        trial counts).
        """
        recorder = getattr(self, "_mock_recorder", None)
        served = recorder.mock_responses_served if recorder is not None else 0
        real = recorder.real_calls_observed if recorder is not None else 0
        if served or real:
            meta = {"mock_llm_run": served > 0}
            if served and real:
                meta["mock_llm_mixed"] = True
            return meta
        seen = getattr(self, "_mock_states_seen", None)
        if not seen:
            start = getattr(self, "_mock_state_at_run_start", None)
            return {"mock_llm_run": bool(is_mock_llm() if start is None else start)}
        meta = {"mock_llm_run": True in seen}
        if len(seen) > 1:
            meta["mock_llm_mixed"] = True
        return meta

    def _refresh_mock_provenance(self, result: OptimizationResult) -> None:
        """Re-derive mock provenance after winner verification (#2516)."""
        metadata = getattr(result, "metadata", None)
        if not isinstance(metadata, dict):
            return
        metadata.pop("mock_llm_run", None)
        metadata.pop("mock_llm_mixed", None)
        metadata.update(self._mock_provenance_metadata())

    def _build_result_metadata(
        self,
        session_summary: dict[str, Any] | None,
        safeguards_telemetry: dict[str, Any],
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            **({} if session_summary is None else {"session_summary": session_summary}),
            "safeguards": safeguards_telemetry,
            # Mock provenance is what each trial executed under, not process
            # state at build time (#2516). It says LLM mocking was enabled,
            # not that every call was mocked.
            **OptimizationOrchestrator._mock_provenance_metadata(self),
        }

        if self._function_descriptor is not None:
            descriptor = self._function_descriptor
            metadata.update(
                {
                    "function_identifier": descriptor.identifier,
                    "function_name": descriptor.display_name,
                    "function_module": descriptor.module,
                    "function_relative_path": descriptor.relative_path,
                    "function_slug": descriptor.slug,
                }
            )

        # Value-free run identity, so a later run can resume from this result
        # (#1697). Hashes only; absent when fingerprints were not computed.
        artifact_fingerprints = getattr(self, "artifact_fingerprints", None)
        if artifact_fingerprints:
            metadata["artifact_fingerprints"] = dict(artifact_fingerprints)
        if getattr(self, "_resume_summary", None) is not None:
            metadata["resume"] = dict(self._resume_summary or {})
        metadata.update(self._vendor_attempt_totals())

        # Flag offline mode so callbacks can show appropriate hints
        if is_offline_requested(policy_from_config(self.traigent_config)):
            metadata["offline_mode"] = True

        # Warm-start provenance: surface the prior experiment id that seeded
        # this run so users can query result.metadata["warm_start_from"].
        # Only present for warm-started runs; absent otherwise.
        if self._warm_start_from:
            metadata["warm_start_from"] = self._warm_start_from

        # Per-example timeouts across the run (``example_timeout``): count only
        # what trials recorded; absent when no example timed out.
        timed_out_total = OptimizationOrchestrator._timed_out_examples_total(self)
        if timed_out_total:
            metadata["timed_out_examples"] = timed_out_total

        describe_stop = getattr(self, "_describe_stop", None)
        stop_detail = describe_stop() if callable(describe_stop) else None
        if stop_detail:
            metadata["stop_detail"] = stop_detail

        # Agent head generation read when this run's step started. A later
        # publish sends this value, not a fresh read, so a head that moved in
        # the meantime is refused instead of overwritten.
        precondition = getattr(self, "_promotion_precondition", None)
        if precondition:
            metadata["promotion_precondition"] = dict(precondition)

        return metadata

    def _timed_out_examples_total(self) -> int:
        """Sum the per-example timeouts the trials recorded (0 when none)."""
        total = 0
        for trial in getattr(self, "_trials", None) or ():
            trial_meta = getattr(trial, "metadata", None)
            value = (
                trial_meta.get("timed_out_examples")
                if isinstance(trial_meta, dict)
                else None
            )
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                total += value
        return total

    def _apply_abandoned_attempts_cost(self, result: OptimizationResult) -> None:
        """Abandoned vendor attempts (no usable usage) make the run cost unknown.

        Same mechanism as an unmeasured winner-stability rerun: ``total_cost``
        becomes ``None``, the known spend is kept as ``cost_floor_usd`` and each
        abandoned attempt counts once in ``cost_unmeasured_trials``.
        """
        unmeasured = sum(
            1
            for entry in getattr(self, "_abandoned_vendor_attempts", [])
            if int(entry.get("vendor_call_unmeasured_attempts") or 0) > 0
            and not entry.get("counted_as_winner_stability")
        )
        if unmeasured:
            OptimizationOrchestrator._add_winner_stability_cost_to_result(
                result, 0.0, unmeasured
            )

    def _vendor_attempt_totals(self) -> dict[str, Any]:
        """Run-level provider-call attempt totals; empty when none."""
        attempts = retries = unknown = incomplete = 0
        truncated = False
        records: list[dict[str, Any]] = []
        sources = [
            (getattr(trial, "trial_id", None), getattr(trial, "metadata", None) or {})
            for trial in self._trials
        ]
        sources += [
            (entry.get("trial_id"), entry)
            for entry in getattr(self, "_abandoned_vendor_attempts", [])
        ]
        for trial_id, meta in sources:
            trial_attempts = meta.get("vendor_call_attempts")
            if not isinstance(trial_attempts, int):
                continue
            attempts += trial_attempts
            retries += int(meta.get("vendor_call_retries") or 0)
            unknown += int(meta.get("vendor_call_unknown_usage_attempts") or 0)
            incomplete += int(meta.get("vendor_call_incomplete_attempts") or 0)
            truncated = truncated or bool(
                meta.get("vendor_call_attempt_records_truncated")
            )
            for record in meta.get("vendor_call_attempt_records") or []:
                records.append({"trial_id": trial_id, **record})
        if not attempts:
            return {}
        return {
            "vendor_call_attempts": attempts,
            "vendor_call_retries": retries,
            "vendor_call_unknown_usage_attempts": unknown,
            "vendor_call_incomplete_attempts": incomplete,
            "vendor_call_attempt_records": records,
            "vendor_call_attempt_records_truncated": truncated,
        }

    def _certified_selection_inputs(
        self, strict_mode: bool
    ) -> tuple[dict[str, Any] | None, float | None]:
        """Return the (certified_config, certified_score) pair for strict runs."""
        if not (
            strict_mode
            and self._best_trial_cached is not None
            and self._certified_promotions > 0
        ):
            return None, None
        # Only an incumbent that won at least one explicit gate
        # promotion is a certified winner. The FIRST trial seeds the
        # incumbent as comparison initialization, NOT as certification —
        # a strict run with zero gate promotions returns
        # NO_CERTIFIED_SELECTION (review finding: first-incumbent
        # overclaim).
        config_space_keys = set(getattr(self.optimizer, "config_space", {}).keys())
        incumbent = self._best_trial_cached
        certified_config = {
            key: value
            for key, value in (incumbent.config or {}).items()
            if not config_space_keys or key in config_space_keys
        }
        primary = self.optimizer.objectives[0] if self.optimizer.objectives else None
        certified_score = (
            incumbent.get_metric(primary)
            if primary and hasattr(incumbent, "get_metric")
            else None
        )
        return certified_config, certified_score

    def _declared_objective_orientations(self) -> dict[str, str] | None:
        """Build objective orientation map from ObjectiveSchema when available.

        (F-B fix: honour declared orientation, not name-pattern heuristics).
        """
        if self.objective_schema and self.objective_schema.objectives:
            return {
                obj.name: str(obj.orientation)
                for obj in self.objective_schema.objectives
            }
        return None

    @staticmethod
    def _log_statistical_tie(selection: Any, best_config_margin: Any) -> None:
        """Surface a statistical-tie winner once per run (issue #1866).

        When the winner-vs-runner-up margin is not significant, the "adopt
        best_config" action is being taken on noise — name both configs, the
        objective, and the p-value so the user can prefer the cheaper/faster
        config or add examples. Additive: best_config itself is unchanged.
        """
        if not (
            isinstance(best_config_margin, dict)
            and best_config_margin.get("verdict") == "statistical_tie"
        ):
            return
        logger.warning(
            "best_config is a STATISTICAL TIE on '%s': winner (trial %s) vs "
            "runner-up (trial %s) delta=%.4g, p=%.4g (alpha=%s). The winner "
            "is statistically interchangeable with the runner-up on the "
            "primary objective; prefer the cheaper/faster config or add "
            "examples rather than treating the margin as a decision.",
            best_config_margin.get("primary_objective"),
            selection.best_trial_id,
            best_config_margin.get("runner_up_trial_id"),
            best_config_margin.get("delta"),
            best_config_margin.get("p_value"),
            best_config_margin.get("alpha"),
        )

    @staticmethod
    def _copy_session_summary(
        session_summary: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Return a fresh mutable copy of the session summary."""
        if session_summary is None:
            return {}
        return dict(session_summary)

    def _apply_mock_transport_blocked(
        self, result_warnings: list[str], result_warning_codes: list[str]
    ) -> None:
        """Say that mock mode blocked the raw calls behind an all-failed run (#2812).

        Vendor SDKs wrap the guard's error into a bare "Connection error.", so
        the per-trial text reads like an outage. The run-scoped recorder knows
        the guard blocked provider calls; host names are named, and a pattern host
        can carry a customer's resource label.
        """
        recorder = getattr(self, "_mock_recorder", None)
        blocked = getattr(recorder, "blocked_hosts", None)
        if (
            not isinstance(blocked, dict)
            or not blocked
            or any(t.is_successful for t in self._trials)
        ):
            return
        blocked = dict(blocked)
        from traigent.utils.mock_transport_guard import MOCK_SCOPE_SUMMARY

        hosts = ", ".join(sorted(blocked))
        result_warnings.append(
            f"Mock mode blocked {sum(blocked.values())} raw provider call(s) "
            f"to {hosts}; the per-trial 'Connection error.' is that block, not "
            f"a network outage. {MOCK_SCOPE_SUMMARY} Route the call through a "
            "mocked path, or turn mock mode off for a real run."
        )
        result_warning_codes.append(_MOCK_TRANSPORT_BLOCKED_WARNING_CODE)

    def _fail_if_completed(
        self, result_status: OptimizationStatus
    ) -> OptimizationStatus:
        """Downgrade COMPLETED to FAILED (also on self); keep other statuses."""
        if result_status == OptimizationStatus.COMPLETED:
            result_status = OptimizationStatus.FAILED
            self._status = result_status
        return result_status

    def _apply_unmatched_objective(
        self,
        selection: Any,
        primary_objective: str | None,
        session_summary: dict[str, Any] | None,
        result_status: OptimizationStatus,
        result_warnings: list[str],
        result_warning_codes: list[str],
    ) -> tuple[dict[str, Any] | None, OptimizationStatus]:
        """Record the unmatched-objective warning, summary and status downgrade."""
        if not (
            primary_objective
            and selection.reason_code == NO_RANKING_ELIGIBLE_TRIALS
            and _objective_metric_never_measured(self._trials, primary_objective)
        ):
            return session_summary, result_status
        available_metric_names = _successful_trial_metric_names(self._trials)
        warning, suggestion = _format_unmatched_objective_warning(
            primary_objective,
            available_metric_names,
        )
        result_warnings.append(warning)
        result_warning_codes.append(_OBJECTIVE_UNMATCHED_WARNING_CODE)
        session_summary = self._copy_session_summary(session_summary)
        session_summary["reason"] = warning
        session_summary["reason_code"] = selection.reason_code
        session_summary["unmatched_objective"] = primary_objective
        session_summary["available_metrics"] = list(available_metric_names)
        if suggestion:
            session_summary["did_you_mean"] = suggestion
        return session_summary, self._fail_if_completed(result_status)

    def _apply_all_trials_failed(
        self,
        result_status: OptimizationStatus,
        result_warnings: list[str],
        result_warning_codes: list[str],
    ) -> OptimizationStatus:
        """Downgrade a run whose executed trials all failed (issue #2477).

        Mirrors the #1691 downgrade: a run that executed trials where none
        succeeded is not COMPLETED, whatever the stop reason (budget stops
        included; the stop_reason value itself is unchanged). Statuses already
        set by a stop cause (e.g. CANCELLED) are kept; no exception is raised.
        """
        if not (
            self._trials
            and not any(t.is_successful for t in self._trials)
            and any(t.status == TrialStatus.FAILED for t in self._trials)
        ):
            return result_status
        failed_count = sum(1 for t in self._trials if t.status == TrialStatus.FAILED)
        warning = (
            f"All trials failed: {failed_count} of {len(self._trials)} trial(s) "
            "failed and none succeeded; no best_config was selected. See "
            "per-trial error messages."
        )
        if not is_mock_llm() and any(
            _is_connection_failure(text)
            for t in self._trials
            if t.status == TrialStatus.FAILED
            for text in _trial_error_texts(t)
        ):
            warning += (
                " The failures look like a network/connection problem. To try "
                "Traigent without calling a provider, set TRAIGENT_MOCK_LLM=true "
                "(mock mode replaces provider calls only). To also keep Traigent "
                "offline, set TRAIGENT_OFFLINE_MODE=true, or run the packaged "
                "quickstart (python -m traigent.examples.quickstart), which "
                "forces offline mode when TRAIGENT_API_KEY is unset."
            )
        result_warnings.append(warning)
        result_warning_codes.append(_ALL_TRIALS_FAILED_WARNING_CODE)
        return self._fail_if_completed(result_status)

    def _apply_partial_coverage(
        self,
        selection: Any,
        primary_objective: str | None,
        result_warnings: list[str],
        result_warning_codes: list[str],
    ) -> None:
        """Append the partial-metric-coverage warning when applicable."""
        if not primary_objective:
            return
        partial = _partial_coverage_trials(self._trials, primary_objective)
        if partial:
            result_warnings.append(
                _format_partial_coverage_warning(
                    partial,
                    primary_objective,
                    selection.reason_code,
                    selection.best_config,
                    selection.ranking_eligible_trial_ids,
                )
            )
            result_warning_codes.append(_METRIC_PARTIAL_COVERAGE_WARNING_CODE)

    def _apply_custom_evaluator_failed_rows(
        self,
        session_summary: dict[str, Any] | None,
        result_warnings: list[str],
        result_warning_codes: list[str],
    ) -> dict[str, Any] | None:
        """Warn about trials whose custom evaluator raised on some rows."""
        failed_row_counts = {
            str(trial.trial_id): int(count)
            for trial in self._trials
            if isinstance(
                count := (getattr(trial, "metadata", None) or {}).get(
                    "custom_evaluator_failed_rows"
                ),
                int,
            )
            and not isinstance(count, bool)
            and count > 0
        }
        if not failed_row_counts:
            return session_summary
        result_warnings.append(
            f"{len(failed_row_counts)} trial(s) had rows where the "
            "custom_evaluator raised; those rows scored 0.0 on quality "
            "metrics. See trial metadata 'custom_evaluator_failed_rows'."
        )
        result_warning_codes.append(_CUSTOM_EVALUATOR_ROWS_FAILED_WARNING_CODE)
        session_summary = self._copy_session_summary(session_summary)
        session_summary["custom_evaluator_failed_rows_by_trial"] = failed_row_counts
        return session_summary

    def _apply_inert_constant_objectives(
        self,
        selection: Any,
        session_summary: dict[str, Any] | None,
        result_warnings: list[str],
        result_warning_codes: list[str],
    ) -> dict[str, Any] | None:
        """Warn when a weighted, matched objective is uniformly constant.

        Issue #1832 (sibling of #1691): the declared, weighted, matched
        objective is constant across the ranking-eligible trials so its weight
        is a silent no-op. Warning-only — selection math, status, and
        cost/latency binding are untouched; real priced runs with varying
        cost/latency never trigger this.
        """
        weighted_selection_schema = resolve_weighted_selection_schema(
            self.objective_schema
        )
        if not (
            weighted_selection_schema is not None
            and selection.ranking_eligible_trial_ids
        ):
            return session_summary
        eligible_ids = set(selection.ranking_eligible_trial_ids)
        eligible_trials = [
            trial for trial in self._trials if trial.trial_id in eligible_ids
        ]
        inert_objectives = _detect_inert_constant_objectives(
            eligible_trials, weighted_selection_schema
        )
        if not inert_objectives:
            return session_summary
        all_objective_names = [obj.name for obj in weighted_selection_schema.objectives]
        constant_value = (
            coerce_finite_objective_score(
                eligible_trials[0].get_metric(inert_objectives[0])
            )
            or 0.0
        )
        inert_warning = _format_inert_objective_warning(
            inert_objectives, all_objective_names, constant_value
        )
        result_warnings.append(inert_warning)
        result_warning_codes.append(_OBJECTIVE_INERT_CONSTANT_WARNING_CODE)
        logger.warning(inert_warning)
        session_summary = self._copy_session_summary(session_summary)
        session_summary["inert_constant_objectives"] = list(inert_objectives)
        return session_summary

    def _run_label_func_name(self) -> str:
        """Return the function name used to generate the run label."""
        func_name = "run"
        if self._function_descriptor is not None:
            func_name = (
                self._function_descriptor.display_name
                or self._function_descriptor.identifier
                or "run"
            )
        return func_name

    def _add_provenance_metadata(
        self, result_metadata: dict[str, Any], source: str
    ) -> None:
        """Record source, fallback and persistence provenance in the metadata."""
        result_metadata["source"] = source
        fallback_reason = (
            getattr(self.traigent_config, "fallback_reason", None)
            or self.backend_session_manager.fallback_reason
        )
        if source == SOURCE_LOCAL_FALLBACK and fallback_reason:
            result_metadata["fallback_reason"] = fallback_reason
            # Typed counterpart, so reporting can pick the right remedy without
            # pattern-matching the backend-controlled reason text (#2024).
            # Same two sources as the reason above: the run's config may be a
            # different object from the one the session manager stamped.
            fallback_reason_code = (
                getattr(self.traigent_config, "fallback_reason_code", None)
                or self.backend_session_manager.fallback_reason_code
            )
            if fallback_reason_code:
                result_metadata["fallback_reason_code"] = fallback_reason_code
        rejection_reason = (
            self.backend_session_manager.backend_rejection_reason
            or getattr(self.traigent_config, "persistence_rejection_reason", None)
        )
        if rejection_reason:
            result_metadata["persistence_reason"] = "rejected"
            result_metadata["persistence_rejected"] = True
            result_metadata["persistence_rejection_reason"] = rejection_reason
        if getattr(self.traigent_config, "persistence_status", None):
            result_metadata["persistence_status"] = (
                self.traigent_config.persistence_status
            )

    def _log_session_end_for_result(
        self, optimization_result: OptimizationResult
    ) -> None:
        """Log optimization completion when a run logger is attached."""
        if not self._logger:
            return
        weighted_results = None
        if len(self.optimizer.objectives) > 1:
            # Thread the declared schema (same reason as
            # BackendSessionManager.update_weighted_scores): without it,
            # minimize orientations fall back to name-pattern autodetect
            # and the logged weighted results can contradict terminal
            # best_config (#1846 follow-up).
            weighted_results = optimization_result.calculate_weighted_scores(
                objective_schema=self.objective_schema
            )

        self._logger_facade.log_session_end(
            optimization_result=optimization_result,
            weighted_results=weighted_results,
        )

    def _create_optimization_result(self) -> OptimizationResult:
        """Create final optimization result.

        Returns:
            OptimizationResult with all trial data
        """
        strict_mode = self._is_strict_evidence_mode()
        certified_config, certified_score = self._certified_selection_inputs(
            strict_mode
        )
        _obj_orientations = self._declared_objective_orientations()
        primary_objective = (
            self.optimizer.objectives[0] if self.optimizer.objectives else None
        )
        selection = select_best_configuration(
            trials=self._trials,
            # Objectives-free runs are supported (weighted scoring disabled,
            # see BaseOptimizer); every sibling objectives[0] site in this
            # module guards this and the terminal selection must too (#1108
            # review NB). None ⇒ the selector's honest no-eligible shape;
            # strict mode is certificate-driven and never reads it.
            primary_objective=primary_objective,
            config_space_keys=set(getattr(self.optimizer, "config_space", {}).keys()),
            # Repeats of a configuration are ranked by their mean, and the
            # per-configuration rollup is built, for every tracked run; the
            # search algorithm (which sets the local mode) is not the question.
            aggregate_configs=(
                not self.traigent_config.is_local_mode()
                or self.backend_session_manager.tracks_runs()
            ),
            tie_breakers=self._tie_breakers or None,
            band_target=self._band_target,
            objective_order=self.optimizer.objectives,
            comparability_mode=self.traigent_config.get_comparability_mode(),
            require_certified=strict_mode,
            certified_config=certified_config,
            certified_score=certified_score,
            objective_orientations=_obj_orientations,
            # Weighted-selection gating happens inside the selector: any
            # >1-objective non-banded schema — uniform/default weights
            # included — selects by the weighted aggregate (#1682, #1846);
            # single-objective and banded schemas keep legacy ranking.
            objective_schema=self.objective_schema,
        )
        best_config = selection.best_config
        best_score = selection.best_score
        best_config_margin = selection.best_config_margin
        # R3: the finalize selection receipt is projected from THIS selection
        # (never a recomputed ranking) and bound to the result built below.
        selection_receipt = build_selection_receipt(selection)
        self._log_statistical_tie(selection, best_config_margin)
        session_summary = selection.session_summary
        result_status = self._status
        result_warnings: list[str] = []
        result_warning_codes: list[str] = []
        session_summary, result_status = self._apply_unmatched_objective(
            selection,
            primary_objective,
            session_summary,
            result_status,
            result_warnings,
            result_warning_codes,
        )
        result_status = self._apply_all_trials_failed(
            result_status, result_warnings, result_warning_codes
        )
        self._apply_mock_transport_blocked(result_warnings, result_warning_codes)
        self._apply_partial_coverage(
            selection, primary_objective, result_warnings, result_warning_codes
        )
        session_summary = self._apply_custom_evaluator_failed_rows(
            session_summary, result_warnings, result_warning_codes
        )
        session_summary = self._apply_inert_constant_objectives(
            selection, session_summary, result_warnings, result_warning_codes
        )

        # Calculate duration
        duration = time.time() - self._start_time if self._start_time else 0.0

        # Create convergence info
        successful_trials = [t for t in self._trials if t.is_successful]
        if (
            _OBJECTIVE_UNMATCHED_WARNING_CODE in result_warning_codes
            or not self._trials
        ):
            success_rate = 0.0
        else:
            success_rate = len(successful_trials) / len(self._trials)
        convergence_info = {
            "total_trials": len(self._trials),
            "successful_trials": len(successful_trials),
            "success_rate": success_rate,
            "algorithm": self.optimizer.__class__.__name__,
        }

        aggregated_metrics = aggregate_metrics(
            self._trials,
            self.metric_registry,
        )
        processed_metrics = aggregated_metrics.processed_metrics
        total_cost = aggregated_metrics.total_cost
        total_tokens = aggregated_metrics.total_tokens

        safeguards_telemetry = build_safeguards_telemetry(
            trials_prevented=self._trials_prevented,
            configs_deduplicated=self.cache_policy_handler.configs_deduplicated,
            examples_capped=self._examples_capped,
            cached_results_reused=self._cached_results_reused,
            ci_blocks=self._ci_blocks,
            cache_policy_used=self.cache_policy_handler.cache_policy_used,
        )

        # Generate human-readable run label
        func_name = self._run_label_func_name()
        now = datetime.now(UTC)
        run_label = generate_run_label(func_name, self._optimization_id, now)

        result_metadata = self._build_result_metadata(
            session_summary,
            safeguards_telemetry,
        )
        if self.objective_schema is not None:
            result_metadata["objective_schema"] = self.objective_schema.to_dict()
            result_metadata["objective_orientations"] = {
                objective.name: str(objective.orientation)
                for objective in self.objective_schema.objectives
            }
        semantic_saturation = (
            self._stop_condition_manager.semantic_saturation_diagnostics(self._trials)
        )
        if semantic_saturation is not None:
            result_metadata["semantic_saturation"] = semantic_saturation

        if selection.best_trial_id:
            result_metadata["best_trial_id"] = selection.best_trial_id

        # Provenance marker (issue #1265): "backend" only when remote tracking
        # stayed healthy; "local" when an intentionally-local mode ran or a
        # backend-tracking run degraded to local-only mid-flight.
        source = self.backend_session_manager.result_source(len(self._trials))
        self._add_provenance_metadata(result_metadata, source)

        # Create optimization result
        optimization_result = OptimizationResult(
            trials=self._trials.copy(),
            best_config=best_config,
            best_score=best_score,
            optimization_id=self._optimization_id,
            duration=duration,
            convergence_info=convergence_info,
            status=result_status,
            objectives=self.optimizer.objectives,
            algorithm=self.optimizer.__class__.__name__,
            timestamp=now,
            total_cost=(
                total_cost if total_cost is not None and total_cost > 0 else None
            ),
            total_tokens=total_tokens if total_tokens > 0 else None,
            metrics=processed_metrics,
            metadata=result_metadata,
            stop_reason=self._stop_reason,
            reason_code=selection.reason_code,
            run_label=run_label,
            warnings=result_warnings,
            warning_codes=result_warning_codes,
            source=source,
            best_config_margin=best_config_margin,
            # Thread the terminal selector's exact eligible set through so
            # post-hoc range normalization shares its basis (issue #1704).
            ranking_eligible_trial_ids=selection.ranking_eligible_trial_ids,
            promotion_decisions=dict(getattr(self, "_promotion_decisions", {})),
        )
        OptimizationOrchestrator._apply_abandoned_attempts_cost(
            self, optimization_result
        )
        self._selection_receipt_binding = (optimization_result, selection_receipt)

        self._log_session_end_for_result(optimization_result)

        return optimization_result
