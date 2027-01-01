"""Core optimized function implementation.
# Traceability: CONC-Layer-Core CONC-Quality-Usability CONC-Quality-Maintainability FUNC-ORCH-LIFECYCLE REQ-ORCH-003 SYNC-OptimizationFlow

Custom Evaluator Interface:
    Custom evaluation functions should have the signature:

    def custom_evaluate(func: Callable, config: dict[str, Any], example: EvaluationExample) -> ExampleResult

    Where:
    - func: The function being optimized
    - config: Configuration parameters to test
    - example: EvaluationExample from the dataset (contains input_data, expected_output, metadata)

    The function should return an ExampleResult with:
    - example_id: Unique identifier for this example
    - input_data: The input data used
    - expected_output: Expected output from the dataset
    - actual_output: Actual output from the function
    - metrics: Dict of metric names to float values
    - execution_time: Time taken to execute
    - success: Boolean indicating if evaluation succeeded
    - error_message: Optional error message if evaluation failed
"""

# Traceability: CONC-Layer-Core FUNC-ORCH-LIFECYCLE REQ-ORCH-003 SYNC-OptimizationFlow

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import math
import os
import sys
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from traigent.api.types import OptimizationResult, OptimizationStatus
from traigent.cloud import content_less, example_upload
from traigent.config import SeamlessParameterProvider, get_provider
from traigent.config.parallel import coerce_parallel_config, merge_parallel_configs
from traigent.config.types import (
    ExecutionIntent,
    ExecutionMode,
    ResolvedExecutionPolicy,
    TraigentConfig,
    normalize_algorithm_name,
    resolve_execution_policy,
    validate_execution_mode,
)
from traigent.core.best_config_runtime import function_ref_for
from traigent.core.ci_approval import check_ci_approval
from traigent.core.config_state_manager import (
    ConfigStateManager,  # Per-function configuration manager.
)
from traigent.core.config_state_manager import (
    OptimizationState,  # Lifecycle state owned by that manager.
)
from traigent.core.cost_enforcement import (
    CostTrackingRequiredError,
    is_cost_preapproved,
    normalize_cost_approved,
)
from traigent.core.execution_budget import ExecutionBudget
from traigent.core.execution_policy_runtime import (
    SOURCE_CLOUD_BRAIN,
    SOURCE_EXPLICIT_LOCAL,
    SOURCE_LOCAL_FALLBACK,
    SOURCE_OFFLINE,
    CloudBrainUnavailableError,
    backend_egress_disabled,
    backend_optimization_strategy_for_algorithm,
    exception_is_connectivity,
    initial_result_source,
    is_offline_requested,
    local_fallback_notice,
    mark_local_fallback,
    policy_allows_cloud_fallback,
    policy_from_config,
    policy_is_cloud_brain,
    policy_is_cloud_required,
    policy_requires_cloud,
    unsupported_backend_smart_algorithm_message,
)
from traigent.core.holdout import refuse_held_out
from traigent.core.model_config_keys import is_model_config_key, is_model_suffix_key
from traigent.core.objectives import (
    ObjectiveSchema,
    create_default_objectives,
    normalize_objectives,
    schema_to_objective_names,
)
from traigent.core.optimization_pipeline import (
    HybridAPIEvaluatorOptions,
    collect_orchestrator_kwargs,
    create_effective_evaluator,
    create_traigent_config,
    create_workflow_traces_tracker,
    prepare_optimization_dataset,
    resolve_effective_parallel_config,
    resolve_execution_parameters,
)
from traigent.core.orchestrator import OptimizationOrchestrator, _safe_exception_text
from traigent.core.seed_configs import validate_seed_configs
from traigent.core.stop_conditions import NoUsageCapturedStopCondition
from traigent.defaults import DEFAULT_MAX_TRIALS
from traigent.evaluators.base import (
    BaseEvaluator,
    Dataset,
    EvaluationExample,
    load_inline_dataset,
)
from traigent.identity.agent_scope import (
    open_scope,
    record_failed_boundary,
    run_in_scope,
)
from traigent.identity.workload import AgentBinding, classify_python_registration
from traigent.integrations.framework_override import override_context
from traigent.optimizers import get_optimizer
from traigent.tvl.options import TVLOptions
from traigent.tvl.spec_loader import load_tvl_spec
from traigent.utils.artifact_fingerprints import (
    build_artifact_fingerprints,
    config_space_digest,
    effective_evaluator_code_identity,
)
from traigent.utils.cost_calculator import (
    UnknownModelError,
    find_models_missing_price_coverage,
    get_pricing_provenance,
)
from traigent.utils.env_config import (
    cost_preflight_mock_exempt,
    is_mock_llm,
    is_strict_cost_accounting,
    is_truthy,
    mock_cost_preflight_guidance,
    offline_run_scope,
    strict_cost_accounting_origin,
    strict_cost_accounting_run_default,
)
from traigent.utils.example_manifest import is_held_out
from traigent.utils.exceptions import (
    AuthenticationError,
    ConfigurationError,
    CostLimitExceeded,
    OptimizationError,
    OverlappingOptimizationError,
    TraigentWarning,
    TVLValidationError,
    ValidationError,
)
from traigent.utils.function_identity import is_coroutine_callable
from traigent.utils.incentives import show_upgrade_hint
from traigent.utils.logging import get_logger
from traigent.utils.removed_params import (
    REMOVED_MOCK_PARAMETERS,
    reject_removed_mock_parameters,
    removed_mock_parameter_message,
)
from traigent.utils.snapshot_default import default_snapshots_enabled
from traigent.utils.static_read import static_attr
from traigent.utils.validation import (
    validate_config_space,
    validate_dataset_path,
    validate_max_trials_value,
    validate_metric_names,
    validate_objectives,
    validate_timeout_value,
)

_NAME_WITH_DETAIL_FMT = "%s (%s)"


#: The installed traigent package directory, for warnings that should name the
#: caller's frame rather than an SDK frame.
_SDK_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
logger = get_logger(__name__)

# Guards every wrapper's exclusive slot (check-and-set of ``_exclusive_slot``
# plus the at-rest snapshot). Held only for those few attribute reads/writes,
# never across a run or a commit -- the SLOT is what is held across those -- so
# one process-wide lock suffices and needs no per-instance initialisation.
_RUN_GUARD_LOCK = threading.Lock()

# Type parameters for the @optimize decorator's generic return type.

# The named strategy presets that used to be accepted by ``strategy=``. They are
# listed only so that passing one still produces a message naming the removal,
# rather than the generic "unknown algorithm" error a bare removal would give —
# the same shape as the budget_limit removal in core/optimization_pipeline.py.
_REMOVED_STRATEGY_PRESETS = frozenset(
    (
        "max_accuracy_then_cheapest_within_epsilon",
        "quality_floor_min_cost",
        "pareto_frontier",
    )
)


def _removed_strategy_preset_message(value: str, parameter: str = "strategy") -> str:
    """The single wording every route uses to refuse a retired preset name."""
    return (
        f"{parameter}={value!r} was a named strategy preset; named strategy "
        "presets were removed in 0.27.0 and are not coming back. Use "
        "algorithm=<optimizer> to choose a search algorithm and "
        "objectives=[...] to declare what to optimize."
    )


def _reject_removed_strategy_preset(
    strategy: str | None, parameter: str = "strategy"
) -> None:
    """Raise if ``strategy`` names one of the removed strategy presets.

    Matched by **exact** string, deliberately. Case folding here would not be
    a harmless generosity: ``register_optimizer`` accepts any casing
    (optimizers/registry.py) and ``get_optimizer`` looks names up
    case-sensitively, so a caller who registers their own optimizer as
    ``"PARETO_FRONTIER"`` owns a working, unrelated name. A folded refusal
    would tell them their own optimizer is a retired preset and refuse to run
    it. Folding cannot distinguish the two, so only the exact retired spelling
    is refused; a case variant that is *not* registered still fails, just via
    the pre-existing unknown-optimizer path.
    """
    if isinstance(strategy, str) and strategy in _REMOVED_STRATEGY_PRESETS:
        raise TypeError(_removed_strategy_preset_message(strategy, parameter))


_REMOVED_MOCK_PARAMETERS = REMOVED_MOCK_PARAMETERS
_removed_mock_parameter_message = removed_mock_parameter_message
_reject_removed_mock_parameters = reject_removed_mock_parameters

# Traigent#1370 Item 9: hard-removed aliases, each refused with a message that
# names its replacement (no deprecation window). The budget_* aliases went in
# 0.13.0; strategy= (the deprecated alias for algorithm=) is removed now.
_REMOVED_ALIAS_MESSAGES: dict[str, str] = {
    "budget_limit": (
        "budget_limit parameter was removed in 0.13.0. Use cost_limit=<USD> for "
        "spend control, or metric_limit=<value> with metric_name=<name> "
        "instead."
    ),
    "budget_metric": (
        "budget_metric parameter was removed in 0.13.0. Use metric_name=<name> instead."
    ),
    "budget_include_pruned": (
        "budget_include_pruned parameter was removed in 0.13.0. Use "
        "metric_include_pruned=<bool> instead."
    ),
    "strategy": (
        "strategy parameter was removed. Use algorithm=<optimizer> to select the "
        "optimizer instead."
    ),
}


def _removed_alias_message(parameter_name: str) -> str:
    """The single wording every route uses to refuse a removed alias."""
    return _REMOVED_ALIAS_MESSAGES[parameter_name]


def _reject_removed_aliases(arguments: Mapping[str, Any]) -> None:
    """Raise ``TypeError`` naming the first removed alias passed a real value.

    ``None`` is not a selector: ``strategy=None`` is the same as not passing it.
    """
    passed = {
        name
        for name, value in arguments.items()
        if value is not None and name in _REMOVED_ALIAS_MESSAGES
    }
    for name in sorted(passed):
        raise TypeError(_removed_alias_message(name))


def _without_none_removed_aliases(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``arguments`` without removed-alias keys whose value is ``None``.

    ``None`` means "not passed", so ``strategy=None`` or ``budget_limit=None``
    must behave exactly as if the key were absent. Stripping happens before any
    downstream check, because the unknown-keyword check would otherwise refuse
    the key on its name alone.
    """
    return {
        name: value
        for name, value in arguments.items()
        if not (value is None and name in _REMOVED_ALIAS_MESSAGES)
    }


def _reject_removed_strategy_constructor_kwargs(kwargs: Mapping[str, Any]) -> None:
    """Refuse the retired preset arguments passed to ``OptimizedFunction(...)``.

    The public constructor accepts ``**kwargs``, so ``strategy=``,
    ``strategy_params=`` and the former internal ``strategy_preset=`` are not
    signature errors here: they land in ``_decorator_runtime_overrides``, are
    merged into the optimizer's ``algorithm_config``, and are then never read.
    The run returns an ordinary result for a call that asked for a preset —
    #2100's silent-substitution shape through a public door. The decorator and
    the runtime ``optimize()`` already refuse these; the constructor is the
    third door onto the same removed feature.

    Only the retired *names* are refused for ``strategy``: every other value
    keeps whatever behaviour it already had, so legitimate ``**kwargs``
    consumers are untouched.
    """
    _reject_removed_strategy_preset(kwargs.get("strategy"))
    _reject_removed_aliases(kwargs)
    if "use_cloud_service" in kwargs:
        raise TypeError(
            "use_cloud_service was removed; remote cloud execution is not "
            "available. Use execution_mode='local' or 'hybrid_api'."
        )
    if "framework_target" in kwargs:
        raise TypeError(
            "framework_target is not a parameter; did you mean framework_targets?"
        )
    for parameter in ("strategy_params", "strategy_preset"):
        value = kwargs.get(parameter)
        if value is None:
            continue
        # A retired name passed under either key still gets the by-name message.
        _reject_removed_strategy_preset(value, parameter)
        raise TypeError(
            f"{parameter} is no longer supported; named strategy presets were "
            "removed in 0.27.0 and are not coming back. Use "
            "algorithm=<optimizer> to choose a search algorithm and "
            "objectives=[...] to declare what to optimize."
        )


#: Hooks the CallbackManager invokes unconditionally; these are exactly the
#: abstract methods of ``OptimizationCallback`` (``on_run_settings`` is optional).
_CALLBACK_HOOKS = (
    "on_optimization_start",
    "on_trial_start",
    "on_trial_complete",
    "on_optimization_complete",
)


def _coerce_callbacks(value: Any, name: str = "callbacks") -> list[Any] | None:
    """Normalize a ``callbacks`` argument to a list, rejecting non-callbacks.

    Shared by the decoration-time and call-time paths so both name the argument
    instead of failing later with "'int' object is not iterable" (#2922).
    """
    if value is None:
        return None
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    for index, item in enumerate(items):
        missing = [
            hook for hook in _CALLBACK_HOOKS if not callable(getattr(item, hook, None))
        ]
        if missing:
            raise TypeError(
                f"{name} must be an OptimizationCallback or a list of them; "
                f"{name}[{index}] is {type(item).__name__} and lacks "
                f"{', '.join(missing)}"
            )
    return items


def _has_user_callbacks(callbacks: list[Any] | None) -> bool:
    """True when a callback other than the SDK's own progress display is in use."""
    from traigent.utils import callbacks as sdk

    display = (
        sdk.DetailedProgressCallback,
        sdk.ManagedProgressCallback,
        sdk.ProgressBarCallback,
        sdk.ResultsTableCallback,
        sdk.SimpleProgressCallback,
    )
    # Exact types: a subclass can do anything.
    return any(type(callback) not in display for callback in callbacks or ())


def _resolve_callbacks(
    explicit_callbacks: list[Any] | None,
    decorator_callbacks: list[Any] | None,
    progress_bar: bool | None,
    execution_mode: str = ExecutionMode.LOCAL.value,
) -> list[Any]:
    """Resolve callbacks with optional auto-injection of ProgressBarCallback.

    Used by both ``optimize()`` and ``optimize_sync()`` to keep behavior
    consistent. Auto-enables a progress bar in interactive terminals unless
    the caller explicitly disables it.

    A lightweight :class:`ResultsTableCallback` is always appended (unless
    the full ``ProgressBarCallback`` is active, which already renders the
    table) so that users see a results summary even in non-interactive
    environments.

    On the managed (non-local: ``ExecutionMode.HYBRID`` or ``HYBRID_API``)
    path, ``ProgressBarCallback`` alone is not enough: managed runs are
    commonly launched non-interactively (``sys.stdin.isatty()`` is False),
    where it never auto-injects, and the non-interactive fallback
    (``ResultsTableCallback``) only prints once, at the very end -- so a
    managed run gave zero client-side signal between start and finish
    (Traigent#1601). Unless a progress-capable callback is already present, a
    line-based :class:`ManagedProgressCallback` heartbeat is appended for
    managed runs -- it is not gated on ``isatty()`` the way the progress bar
    is, since it never redraws in place.

    Args:
        explicit_callbacks: Callbacks passed directly to optimize().
        decorator_callbacks: Callbacks stored on the decorator/OptimizedFunction.
        progress_bar: ``True`` to force, ``False`` to suppress, ``None`` for auto.
        execution_mode: The ``ExecutionMode`` value for *this call*, used only to
            decide managed-heartbeat injection. Callers must pass the per-call
            resolved mode (see ``OptimizedFunction._resolve_runtime_execution_mode``),
            not the construction-time ``self.execution_mode`` -- a per-call
            ``algorithm`` override can flip cloud-vs-local routing (#1421) or add
            an external evaluator (HYBRID_API) after construction. "Managed" here
            matches ``_log_execution_mode_warnings``'s own definition: anything
            other than ``ExecutionMode.LOCAL``.

    Returns:
        Resolved list of callback instances.
    """
    from traigent.utils.callbacks import (
        DetailedProgressCallback,
        ManagedProgressCallback,
        ProgressBarCallback,
        ResultsTableCallback,
    )

    # The heartbeat exists to fill a SILENCE, so it defers only to a callback
    # that is KNOWN to emit on every trial completion.
    #
    # The two answers are not symmetric. A false "yes" suppresses the heartbeat
    # and leaves a long managed run printing nothing -- the exact problem this
    # feature exists to solve. A false "no" costs one duplicated line. So
    # anything not positively known to report must answer False.
    #
    # Measured against each on_trial_complete, on a successful AND a failed
    # trial (tests/unit/core/optimized_function_tests/test_resolve_callbacks.py):
    #
    #   ManagedProgressCallback   emits on both, flushed        -> reporter
    #   DetailedProgressCallback  emits on both, toggles do not
    #                             gate the trial line           -> reporter
    #   SimpleProgressCallback    silent on a FAILED trial, and
    #                             silent on a completed trial
    #                             with no recognized score and
    #                             no best score yet; also silent
    #                             with show_details=False, and
    #                             invisible with output="log"
    #                             (the CLI's own default level
    #                             is WARNING, cli/main.py)       -> NOT a reporter
    #
    # SimpleProgressCallback is therefore excluded outright rather than
    # inspected: a run whose trials all fail is precisely when the user most
    # needs a heartbeat, and that is exactly when this callback goes quiet.
    # Excluding it also means we never read attributes off a user object here,
    # so a subclass whose `show_details` is a property that raises can no
    # longer take down callback resolution.
    #
    # Exact type rather than isinstance: a subclass may override
    # on_trial_complete to filter or stay silent, which is invisible from here.
    # An unrecognized subclass gets a heartbeat it may not need, which is the
    # harmless direction.
    #
    # (ProgressBarCallback is listed for completeness; its presence is already
    # handled by `has_progress` below, which short-circuits the heartbeat
    # before this predicate can matter.)
    _per_trial_reporters = (
        ManagedProgressCallback,
        DetailedProgressCallback,
        ProgressBarCallback,
    )

    def _reports_per_trial(callback: Any) -> bool:
        return type(callback) in _per_trial_reporters

    callbacks = list(
        _coerce_callbacks(explicit_callbacks)
        or _coerce_callbacks(decorator_callbacks)
        or []
    )
    has_progress = any(isinstance(cb, ProgressBarCallback) for cb in callbacks)

    if progress_bar is not False and not has_progress:
        # True = always inject; None = inject only in interactive terminals
        if progress_bar is True or sys.stdin.isatty():
            callbacks.insert(0, ProgressBarCallback())
            has_progress = True

    # The heartbeat decision reads ONLY _reports_per_trial, never has_progress.
    # has_progress is an isinstance check, and it must stay one -- it answers
    # "is a progress bar already present, so do not inject a second one", where
    # a subclass genuinely counts. But routing the heartbeat through it
    # reintroduced the bug this predicate exists to prevent: a silent
    # ProgressBarCallback SUBCLASS sets has_progress, which suppressed the
    # heartbeat regardless of the exact-type rule below it.
    has_managed_progress = any(_reports_per_trial(cb) for cb in callbacks)
    # "Managed" mirrors _log_execution_mode_warnings' own definition (Traigent
    # #2352 review): anything other than LOCAL, so HYBRID_API (an external
    # evaluator) gets a heartbeat too, not only HYBRID.
    if (
        progress_bar is not False
        and execution_mode != ExecutionMode.LOCAL.value
        and not has_managed_progress
    ):
        callbacks.append(ManagedProgressCallback())
        has_managed_progress = True

    has_table = any(isinstance(cb, ResultsTableCallback) for cb in callbacks)

    # ProgressBarCallback already renders the table, so avoid duplicate table
    # output when a standalone ResultsTableCallback is also present.
    if has_progress and has_table:
        callbacks = [cb for cb in callbacks if not isinstance(cb, ResultsTableCallback)]
        has_table = False

    # Always ensure a results table is rendered on completion.
    # ProgressBarCallback already does this, so only add the standalone
    # ResultsTableCallback when the progress bar is absent.
    if not has_progress and not has_table:
        callbacks.append(ResultsTableCallback())

    return callbacks


# Module-level flag to ensure cost warning is emitted only once per process
_COST_WARNING_EMITTED = False

# Error message for invalid configuration space type
_CONFIG_SPACE_TYPE_ERROR = "Configuration space must be a dictionary"

_CLOUD_FALLBACK_POLICIES = frozenset({"auto", "warn", "never"})
_is_model_config_key = is_model_config_key


def _iter_config_model_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]

    if isinstance(value, Mapping):
        choices = value.get("values") or value.get("choices")
        if choices is not None:
            return _iter_config_model_values(choices)
        fixed_value = value.get("value")
        if isinstance(fixed_value, str):
            return [fixed_value]
        return []

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [item for item in value if isinstance(item, str) and item.strip()]

    range_values = getattr(value, "values", None)
    if isinstance(range_values, Sequence) and not isinstance(
        range_values, (str, bytes, bytearray)
    ):
        return [item for item in range_values if isinstance(item, str) and item.strip()]

    return []


def _unpriced_non_interactive_guidance() -> str:
    """How to proceed when unpriced models meet a non-interactive shell."""
    if is_mock_llm():
        # Simulated run: name the dry-run route, not spend approval (#2795).
        return (
            "Set TRAIGENT_CUSTOM_MODEL_PRICING_JSON or "
            "TRAIGENT_CUSTOM_MODEL_PRICING_FILE with explicit per-token "
            f"pricing. {mock_cost_preflight_guidance()}"
        )
    return (
        "Set TRAIGENT_CUSTOM_MODEL_PRICING_JSON "
        "or TRAIGENT_CUSTOM_MODEL_PRICING_FILE with explicit per-token "
        "pricing, set TRAIGENT_COST_APPROVED=true to acknowledge this "
        "cost concern, or run interactively."
    )


def _dedupe_model_ids(model_ids: list[str]) -> list[str]:
    return list(dict.fromkeys(model_ids))


def _extract_config_space_model_ids(config_space: Mapping[str, Any]) -> list[str]:
    model_ids: list[str] = []
    suffix_ids: list[str] = []
    for key, value in config_space.items():
        # The fixed keys (model, model_name, model_id, engine) are always
        # checked, so an unpriced value is refused before any trial.
        if _is_model_config_key(key):
            model_ids.extend(_iter_config_model_values(value))
        elif is_model_suffix_key(key):
            suffix_ids.extend(_iter_config_model_values(value))
    if suffix_ids:
        # A user ``*_model`` knob (``expert_model``) may hold a non-LLM model
        # (an embedding or reranker); only values with a known price are
        # treated as LLMs here, so such a knob cannot fail the preflight (#2807).
        unpriced = set(
            find_models_missing_price_coverage(_dedupe_model_ids(suffix_ids))
        )
        model_ids.extend(v for v in suffix_ids if v not in unpriced)
    return _dedupe_model_ids(model_ids)


def _extract_config_model_ids(config: Mapping[str, Any]) -> list[str]:
    model_ids: list[str] = []
    for key, value in config.items():
        if _is_model_config_key(key) and isinstance(value, str) and value.strip():
            model_ids.append(value)
    return _dedupe_model_ids(model_ids)


def _format_model_id_list(model_ids: Sequence[str]) -> str:
    return ", ".join(f"`{model_id}`" for model_id in model_ids)


def _format_unpriced_model_warning(
    model_ids: Sequence[str], occurrences: Mapping[str, int] | None = None
) -> str:
    formatted = _format_model_id_list(model_ids)
    # When occurrence counts are available (the runtime path, #1597), make the
    # warning quantitative and explicit that $0 means UNKNOWN spend — not
    # verified-free — so a reported total_cost is understood as a lower bound.
    total_calls = sum(occurrences.get(m, 0) for m in model_ids) if occurrences else 0
    call_plural = "" if total_calls == 1 else "s"
    call_note = f" across {total_calls} call{call_plural}" if total_calls else ""
    unknown_spend_note = (
        " These are recorded as $0 because pricing is UNKNOWN, not because "
        "usage was free — any reported total_cost is a lower bound on actual "
        "spend."
        if total_calls
        else ""
    )
    if len(model_ids) == 1:
        return (
            f"Cost for {formatted} is unavailable{call_note} — results will "
            f"report $0 for it.{unknown_spend_note} Set "
            "TRAIGENT_CUSTOM_MODEL_PRICING_JSON, or contact "
            "Traigent to add coverage."
        )
    return (
        f"Costs for {formatted} are unavailable{call_note} — results will "
        f"report $0 for them.{unknown_spend_note} Set "
        "TRAIGENT_CUSTOM_MODEL_PRICING_JSON, or contact "
        "Traigent to add coverage."
    )


def _emit_cost_warning_once() -> None:
    """Emit cost warning once per process when optimization starts.

    This warning informs users that optimization will make multiple LLM API calls
    and that cost estimates are approximations. The warning is suppressed in mock mode.
    """
    global _COST_WARNING_EMITTED
    if _COST_WARNING_EMITTED:
        return
    if is_mock_llm():
        return

    _COST_WARNING_EMITTED = True

    # ANSI color codes for terminal styling
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    # Check if terminal supports colors (not redirected to file)
    use_colors = sys.stderr.isatty()

    if use_colors:
        msg = (
            f"\n{YELLOW}{BOLD}[!] COST WARNING{RESET}\n"
            f"{YELLOW}Traigent optimization will make multiple LLM API calls.{RESET}\n"
            f"Cost estimates are approximations based on {CYAN}litellm{RESET} library pricing.\n"
            f"Traigent limits are best-effort local guardrails, not provider billing caps.\n"
            f"Actual billing is determined by your LLM provider.\n\n"
            f"{BOLD}Configuration:{RESET}\n"
            f"  - Custom pricing file:   {CYAN}TRAIGENT_CUSTOM_MODEL_PRICING_FILE{RESET}\n"
            f"  - Custom pricing JSON:   {CYAN}TRAIGENT_CUSTOM_MODEL_PRICING_JSON{RESET}\n"
            f"  - Local mock helper:     {CYAN}from traigent.testing import enable_mock_mode_for_quickstart{RESET}\n"
            f"  - Then call:            {CYAN}enable_mock_mode_for_quickstart(){RESET}\n"
            f"  - Legacy env mock:       {CYAN}TRAIGENT_MOCK_LLM=true{RESET} (non-production only)\n"
            f"  - Set provider caps:     billing limits in your LLM/cloud provider account\n"
            f"  - Full details:          {CYAN}DISCLAIMER.md{RESET}\n"
        )
    else:
        msg = (
            "\n[!] COST WARNING\n"
            "Traigent optimization will make multiple LLM API calls.\n"
            "Cost estimates are approximations based on litellm library pricing.\n"
            "Traigent limits are best-effort local guardrails, not provider billing caps.\n"
            "Actual billing is determined by your LLM provider.\n\n"
            "Configuration:\n"
            "  - Custom pricing file:   TRAIGENT_CUSTOM_MODEL_PRICING_FILE\n"
            "  - Custom pricing JSON:   TRAIGENT_CUSTOM_MODEL_PRICING_JSON\n"
            "  - Local mock helper:     from traigent.testing import enable_mock_mode_for_quickstart\n"
            "  - Then call:             enable_mock_mode_for_quickstart()\n"
            "  - Legacy env mock:       TRAIGENT_MOCK_LLM=true (non-production only)\n"
            "  - Set provider caps:     billing limits in your LLM/cloud provider account\n"
            "  - Full details:          DISCLAIMER.md\n"
        )

    # Use warnings module for filterability; fallback to stderr on encoding errors
    import warnings

    try:
        warnings.warn(msg, UserWarning, stacklevel=2)
    except UnicodeEncodeError:
        # Fallback for ASCII-only locales
        try:
            print(msg, file=sys.stderr)
        except UnicodeEncodeError:
            print(msg.encode("ascii", errors="replace").decode(), file=sys.stderr)
    sys.stderr.flush()


def _fallback_reason_text(exc: Exception) -> str:
    """Render the cloud-fallback reason without re-entering user ``__str__``.

    A plain non-empty string ``reason`` is used as-is (no user code runs);
    anything else goes through the #2029-safe renderer so an exception whose
    ``__str__`` raises cannot replace the connectivity diagnosis it labels
    (#2050 — the un-ported sibling of the handler at the optimize() boundary).
    """
    reason_attr = getattr(exc, "reason", None)
    if isinstance(reason_attr, str) and reason_attr:
        return reason_attr
    return _safe_exception_text(exc)


_COST_OBJECTIVE_NAMES = frozenset({"cost", "total_cost", "cost_per_1k"})


def _objectives_include_cost(objective_names: Sequence[str] | None) -> bool:
    """Return True when any objective is a cost objective."""
    return any(
        str(name).strip().lower() in _COST_OBJECTIVE_NAMES
        for name in (objective_names or [])
    )


# Cost keys a completed trial carries in ``metrics`` (the evaluator's
# ``format_for_backend`` keys, copied verbatim by
# ``trial_result_factory.build_success_result``). The token keys are NOT usable
# for this question: ``LocalEvaluator._estimate_string_tokens`` fills them from
# character counts when the function returns a plain string, so a run that made
# no LLM call still shows non-zero tokens. Measured spend is the one signal a
# trial cannot fabricate.
_TRIAL_COST_METRIC_KEYS = ("cost", "total_cost")

COST_OBJECTIVE_NO_USAGE_WARNING_CODE = "COST_OBJECTIVE_NO_USAGE_CAPTURED"

_NO_USAGE_CAPTURED_MESSAGE = (
    "A cost objective was declared but no LLM usage was captured on any "
    "trial: no trial has a measured cost, so the cost column is UNMEASURED "
    "rather than zero, and any cost ranking over these trials is meaningless. "
    "Traigent captures usage from the response object the optimized function "
    "returns and from `litellm.completion` calls it intercepts; calls made "
    "through a client object the interceptor does not wrap (a provider SDK "
    "client you constructed yourself, an HTTP call, a framework that hides "
    "the response) are not captured. Return the provider response object "
    "from the optimized function, or route the call through "
    "`litellm.completion`."
)


def _metrics_report_positive_cost(metrics: dict[Any, Any]) -> bool:
    """Return True when a metrics mapping carries a positive cost value."""
    for key in _TRIAL_COST_METRIC_KEYS:
        value = metrics.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            if float(value) > 0.0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _any_trial_reported_cost(result: Any) -> bool:
    """Return True when at least one trial recorded non-zero spend."""
    for trial in getattr(result, "trials", None) or []:
        metrics = getattr(trial, "metrics", None)
        if not isinstance(metrics, dict):
            continue
        if _metrics_report_positive_cost(metrics):
            return True
    return False


def _run_captured_usage(result: Any) -> bool:
    """Return True when this run measured LLM usage or real spend.

    Two independent signals, either sufficient: the extraction sites recorded
    a real token count or reported cost for at least one example (see
    ``cost_calculator.record_captured_usage``), or some trial came back with
    non-zero spend — which covers lanes that assemble trials without going
    through the local extraction path.
    """
    try:
        from traigent.utils.cost_calculator import any_usage_captured

        if any_usage_captured():
            return True
    except Exception:  # pragma: no cover - defensive; never break a run
        logger.debug("Usage-capture registry unreadable", exc_info=True)
        return True
    return _any_trial_reported_cost(result)


COST_OBJECTIVE_PARTIAL_USAGE_WARNING_CODE = "COST_OBJECTIVE_PARTIAL_USAGE_CAPTURED"


def _trial_cost_measured(trial: Any) -> bool:
    """True when a trial carries a finite ``cost`` or ``total_cost``."""
    metrics = getattr(trial, "metrics", None)
    if not isinstance(metrics, dict):
        return False
    for key in _TRIAL_COST_METRIC_KEYS:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            return True
    return False


def _warn_cost_objective_partial_coverage(
    result: Any, objective_names: Sequence[str] | None
) -> None:
    """Warn when a cost objective ranked measured and unmeasured trials together.

    ``_guard_cost_objective_without_usage`` only speaks when NO trial measured
    usage. When some successful trials carry a cost and others do not, the
    unmeasured ones have an UNKNOWN cost: selection scores that objective as
    their worst value, so they cannot win on cost, but the comparison is
    still incomplete and the caller should know which trials it covers
    (Traigent#2441 review, F1).
    """
    if not _objectives_include_cost(objective_names):
        return
    successful = [
        trial
        for trial in getattr(result, "trials", None) or []
        if getattr(trial, "is_successful", False)
    ]
    unmeasured = [trial for trial in successful if not _trial_cost_measured(trial)]
    if not unmeasured or len(unmeasured) == len(successful):
        return

    message = (
        f"A cost objective was declared but {len(unmeasured)} of "
        f"{len(successful)} successful trials captured no LLM usage, so their "
        "cost is UNKNOWN, not $0. They are ranked with their cost objective "
        "at its worst value. Capture usage for every configuration (for a raw "
        "OpenAI client, enable the openai.OpenAI override and make sure the "
        "gateway returns `usage`) to compare them on cost."
    )
    warning_codes = getattr(result, "warning_codes", None)
    if isinstance(warning_codes, list):
        if COST_OBJECTIVE_PARTIAL_USAGE_WARNING_CODE not in warning_codes:
            warning_codes.append(COST_OBJECTIVE_PARTIAL_USAGE_WARNING_CODE)
    result_warnings = getattr(result, "warnings", None)
    if isinstance(result_warnings, list) and message not in result_warnings:
        result_warnings.append(message)
    logger.warning(
        _NAME_WITH_DETAIL_FMT, message, COST_OBJECTIVE_PARTIAL_USAGE_WARNING_CODE
    )


def _no_usage_is_fatal() -> bool:
    """True when a cost run with no captured usage must fail, not warn.

    Shared by the post-run guard and the early stop rule so both fire under
    exactly the same conditions (strict accounting on, mock LLM mode off).
    """
    return is_strict_cost_accounting() and not is_mock_llm()


def _make_no_usage_stop_condition(
    objective_names: Sequence[str] | None,
) -> NoUsageCapturedStopCondition | None:
    """Early stop rule for a strict cost run whose first success has no usage.

    Returns ``None`` when no cost objective is declared. Strictness and mock
    mode are read at check time (they are scoped to the running optimization).
    Uses ``_run_captured_usage``, the same predicate as the post-run guard.
    """
    if not _objectives_include_cost(objective_names):
        return None

    def _usage_captured(trials: Sequence[Any]) -> bool:
        return _run_captured_usage(SimpleNamespace(trials=list(trials)))

    return NoUsageCapturedStopCondition(_usage_captured, _no_usage_is_fatal)


def _guard_cost_objective_without_usage(
    result: Any, objective_names: Sequence[str] | None
) -> None:
    """Fail (or warn) when a cost objective ran with no measured usage at all.

    A run that captured no tokens on any trial records $0 everywhere. That $0
    is the absence of a measurement, not a cheap configuration, so stamping
    the run as strictly cost-accounted would make an unmeasured $0 look
    audited. Under strict accounting this fails the run; otherwise it attaches
    ``COST_OBJECTIVE_NO_USAGE_CAPTURED`` so the caller can see the cost column
    is unmeasured.

    A run where no trial ran at all is left alone — other guards own that.
    Mock-LLM runs warn instead of failing: there is no spend to measure in the
    first place, which is why the pre-run cost preflight already skips them
    (``cost_estimator``: "Skipping optimized-function pricing preflight in mock
    LLM mode"), and the shipped mock walkthroughs would otherwise stop with
    remediation advice about intercepting calls that were never made.
    """
    if not _objectives_include_cost(objective_names):
        return
    if not (getattr(result, "trials", None) or []):
        return
    if _run_captured_usage(result):
        return

    if _no_usage_is_fatal():
        message = (
            _NO_USAGE_CAPTURED_MESSAGE
            + " Set TRAIGENT_STRICT_COST_ACCOUNTING=false to accept an "
            "unmeasured $0 cost column."
        )
        if getattr(result, "stop_reason", None) == "no_usage_captured":
            message += (
                " The run was stopped after the first successful trial "
                "without usage: no further trials were scheduled, but "
                "already-dispatched trials may have completed and incurred "
                "charges."
            )
        error = UnknownModelError(message)
        # Keep the trials that did run: the caller can still inspect them.
        error.result = result  # type: ignore[attr-defined]
        raise error

    warning_codes = getattr(result, "warning_codes", None)
    if isinstance(warning_codes, list):
        if COST_OBJECTIVE_NO_USAGE_WARNING_CODE not in warning_codes:
            warning_codes.append(COST_OBJECTIVE_NO_USAGE_WARNING_CODE)
    result_warnings = getattr(result, "warnings", None)
    if isinstance(result_warnings, list):
        if _NO_USAGE_CAPTURED_MESSAGE not in result_warnings:
            result_warnings.append(_NO_USAGE_CAPTURED_MESSAGE)
    logger.warning(
        _NAME_WITH_DETAIL_FMT,
        _NO_USAGE_CAPTURED_MESSAGE,
        COST_OBJECTIVE_NO_USAGE_WARNING_CODE,
    )


def _preflight_save_to(save_to: object) -> None:
    """Reject an unusable ``save_to`` before any trial runs (#3195).

    ``save_to`` is only written after the last trial, so a typo would otherwise
    discard a fully paid run. Checks the type, that the target is not an
    existing directory, and that the parent directory exists and is writable
    (the writer does not create directories). Never reads file contents.
    ``None`` and ``""`` mean "no save" and pass.
    """
    if save_to is None or save_to == "":
        return
    if not isinstance(save_to, (str, os.PathLike)):
        raise ConfigurationError(
            f"save_to must be a str or path-like, got {type(save_to).__name__}"
        )
    given = os.fspath(save_to)
    if not isinstance(given, str):
        raise ConfigurationError("save_to must be a text path, not bytes")
    target = Path(given).expanduser()
    if not target.is_absolute():
        target = Path.cwd() / target
    # The path is customer-controlled text: it stays out of every rendering
    # (exception, log, warning), per the best-config leak-class contract.
    if target.is_dir():
        raise ConfigurationError(
            "save_to is a directory; give a file path (for example <dir>/results.json)"
        )
    parent = target.parent
    if not parent.is_dir():
        raise ConfigurationError(
            "save_to: the parent directory of the save_to path does not exist; "
            "create it before optimizing"
        )
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ConfigurationError(
            "save_to: the parent directory of the save_to path is not writable"
        )
    # Same containment rule as the writer (relative paths stay under the cwd).
    from traigent.utils.secure_path import validate_path

    base_dir = target.parent if Path(given).expanduser().is_absolute() else Path.cwd()
    try:
        validate_path(target, base_dir, must_exist=False)
    except Exception:
        raise ConfigurationError(
            "save_to is not an allowed location (relative paths must stay "
            "inside the current directory)"
        ) from None


def _record_pricing_provenance(
    result: Any, *, strict_effective: bool, strict_origin: str
) -> None:
    """Attach price-table provenance to the returned result's metadata.

    Local only: this runs after the run (and any backend sync) has finished,
    so it adds nothing to what crosses the wire.
    """
    metadata = getattr(result, "metadata", None)
    if not isinstance(metadata, dict):
        return
    provenance = get_pricing_provenance()
    provenance["strict_cost_accounting"] = strict_effective
    provenance["strict_cost_accounting_origin"] = strict_origin
    # Whether the run measured any LLM usage at all. Without it, a strict $0
    # is indistinguishable from an audited $0 (see
    # ``_guard_cost_objective_without_usage``).
    provenance["usage_captured"] = _run_captured_usage(result)
    metadata["pricing"] = provenance
    snapshot_models = provenance.get("sdk_snapshot_models") or 0
    snapshot_note = (
        f"; {snapshot_models} OpenRouter prices from SDK snapshot "
        f"{provenance.get('sdk_snapshot_version')}"
        if snapshot_models
        else ""
    )
    logger.info(
        "Pricing provenance: price table=%s%s, strict cost accounting=%s (%s), "
        "usage captured=%s",
        provenance.get("price_table_source"),
        snapshot_note,
        strict_effective,
        strict_origin,
        provenance["usage_captured"],
    )


# Optimizer constructor parameters the orchestrator supplies itself. They are
# real ``__init__`` parameters, so the derived allowlist above would admit them
# -- and then ``get_optimizer(algorithm, config_space, objectives, **kwargs)``
# passes them positionally and Python raises
# ``InteractiveOptimizer.__init__() got multiple values for argument
# 'config_space'``: an internal TypeError naming a class the caller never
# mentioned, three frames below the API they called. They get a dedicated
# message instead.
_ORCHESTRATOR_SUPPLIED_OPTIMIZER_PARAMS: frozenset[str] = frozenset(
    {"config_space", "objectives"}
)


def _registered_optimizer_init_params() -> frozenset[str]:
    """Every explicit ``__init__`` parameter of every REGISTERED optimizer.

    These are, by definition, consumed at call time: ``.optimize()`` forwards
    ``**algorithm_kwargs`` into the chosen optimizer's constructor, so a name
    in one of those signatures is a real option, not a typo.

    Derived rather than curated, because the curated version was wrong. The
    hand-written allowlist missed ``batch_config``, ``pareto_frontier_size``,
    ``base_optimizer`` and ``remote_enabled`` -- all constructor parameters of
    the batch and remote optimizers, all reachable today. Review proved the
    break by running ``f.optimize(algorithm="multi_objective_batch",
    pareto_frontier_size=7)``: it works on develop and the value reaches the
    optimizer, and it raised ``TypeError`` on this branch with a message
    claiming the kwarg is "not consumed by any optimizer at call time" -- which
    was simply false. Deriving the set means registering a new optimizer, or
    adding a parameter to an existing one, cannot silently break its callers.

    NOT cached: the registry is mutable (``register_optimizer`` supports
    plugins), so a cache here would pin whatever happened to be registered at
    the first ``.optimize()`` call and reject a later plugin's options.
    """
    # Local import for the same circular-import reason as below.
    from traigent.optimizers.registry import _OPTIMIZER_REGISTRY

    names: set[str] = set()
    for optimizer_cls in _OPTIMIZER_REGISTRY.values():
        try:
            parameters = inspect.signature(optimizer_cls.__init__).parameters
        except (TypeError, ValueError):  # pragma: no cover - exotic callables
            continue
        names.update(
            name
            for name, parameter in parameters.items()
            if name != "self"
            and parameter.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )
    return frozenset(names) - _ORCHESTRATOR_SUPPLIED_OPTIMIZER_PARAMS


def _explicit_optimize_signature_params() -> frozenset[str]:
    """``.optimize()``'s own named parameters, read from the real signature.

    These can never reach ``**algorithm_kwargs`` -- Python binds them first --
    so they are not decorator-only no matter what ``_OPTIMIZE_DEFAULTS`` says.

    Read rather than curated, for the same reason as
    :func:`_registered_optimizer_init_params`: the hand-written version was
    already nine names behind the signature it claimed to mirror (``budget``,
    ``callbacks``, ``progress_bar``, ``save_to``, ``strategy``,
    ``strategy_params``, ``surrogate_evaluator``,
    ``surrogate_evaluator_name``, ``timeout``). That drift happened to be
    inert -- measured: deriving the set changes the rejected set by nothing at
    all today -- because a name is only misclassified when it appears in BOTH
    the signature and ``_OPTIMIZE_DEFAULTS``, and none of the nine did. The
    next parameter added to both would have been rejected at call time as a
    decorator-only option while sitting in the signature, and curating a list
    is what a PR titled "derive the allowlist" exists to stop doing.

    ``optimize_sync`` is included because it is a separate public entry point;
    the two signatures agree today and this keeps them honest if they diverge.
    """
    names: set[str] = set()
    for method in (OptimizedFunction.optimize, OptimizedFunction.optimize_sync):
        for name, parameter in inspect.signature(method).parameters.items():
            if name == "self":
                continue
            if parameter.kind in (
                inspect.Parameter.VAR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            ):
                continue
            names.add(name)
    return frozenset(names)


@lru_cache(maxsize=1)
def _decorator_only_optimize_params() -> frozenset[str]:
    """Decorator-only ``@traigent.optimize`` options, derived (issue #1705).

    Every ``_OPTIMIZE_DEFAULTS`` (decorator) key is decorator-only *unless*
    it is one of ``.optimize()``'s own explicit signature parameters (which
    can never reach ``**algorithm_kwargs``) or is on the call-time
    allowlist. This makes the set self-updating: adding a new decorator-only
    default to ``_OPTIMIZE_DEFAULTS`` gets it rejected at call time
    automatically, with nothing else to remember to change.
    """
    # Local import: traigent.api.decorators imports OptimizedFunction at
    # module scope, so importing it back at module scope here would be a
    # circular import. Safe at call time -- both modules are fully loaded
    # long before any .optimize() call happens.
    from traigent.api.decorators import _OPTIMIZE_DEFAULTS

    return (
        frozenset(_OPTIMIZE_DEFAULTS)
        - _explicit_optimize_signature_params()
        - OptimizedFunction._CALL_TIME_ALGORITHM_KWARGS_ALLOWLIST
    )


# Candidate runs (optimize(apply=False)) are withdrawn pending a redesign of
# their config isolation under concurrent config changes (see optimize()'s
# docstring). Every entry point that can carry an `apply` value through to a
# run -- optimize(), optimize_sync(), and optimize_with_guidance() -- must
# raise this before doing any work, so the message and wording never drift
# between them.
_APPLY_FALSE_WITHDRAWN_MESSAGE = (
    "optimize(apply=False) (candidate runs) is temporarily unavailable; it "
    "will return in a future release. Use apply=True (the default)."
)


# Counting saturates here: any grid this large already exceeds every max_trials.
_GRID_SIZE_COUNT_CAP = 10**12


def _finite_grid_size(config_space: Any) -> int | None:
    """Number of grid combinations, or None when the space is not a finite grid.

    Lists are categorical axes, scalars are fixed values, and dict domains are
    counted exactly as the grid optimizer enumerates them (stepped ranges,
    categorical, fixed). Any other shape (for example a continuous range)
    means the size is unknown and is never guessed.
    """
    from traigent.utils.discrete_domains import discrete_cardinality_for_config_param

    if not isinstance(config_space, dict) or not config_space:
        return None
    size = 1
    for definition in config_space.values():
        if isinstance(definition, list):
            # Repeated list values are enumerated once by the grid (#2954).
            count = discrete_cardinality_for_config_param(definition)
            size = min(size * max(count or 0, 1), _GRID_SIZE_COUNT_CAP)
        elif isinstance(definition, dict):
            # Arithmetic count: never materializes the domain (a huge IntRange
            # must not allocate before the grid optimizer's size guard runs).
            count = discrete_cardinality_for_config_param(definition)
            if count is None:
                return None
            size = min(size * max(count, 1), _GRID_SIZE_COUNT_CAP)
        elif isinstance(definition, (tuple, set, frozenset)):
            return None
    return size


def _wrapped_optimized_function(func: Any) -> Any:
    """The optimized function that ``func`` is or wraps, else ``None``."""
    seen: set[int] = set()
    while func is not None and id(func) not in seen:
        if issubclass(type(func), OptimizedFunction):
            return func
        seen.add(id(func))
        inner = static_attr(func, "__wrapped__")
        if inner is None and issubclass(type(func), functools.partial):
            inner = func.func
        func = inner
    return None


class OptimizedFunction[**P, R]:
    """Wrapper for functions decorated with @traigent.optimize.

    This class provides the optimization interface for decorated functions,
    including methods to run optimization, get results, and analyze performance.

    The class is generic over the wrapped function's parameter spec (*P*) and
    return type (*R*), so static type-checkers can preserve the original
    function signature through the decorator and still expose the
    :meth:`optimize` / :meth:`optimize_sync` method surface.
    """

    _csm: ConfigStateManager
    #: Declarations from ``@traigent.requirement`` below ``@optimize``; set by the
    #: decorator only when present, so absence stays absence (read via getattr).
    requirements: Any
    #: ``CrewDeclaration`` from ``optimize(crew=..., role=...)`` (content: never logged).
    crew_declaration: Any = None
    #: Closed ``CrewBinding`` (status and ids, no names) from the last run's session
    #: create; None until a run with a declared crew has created its session.
    crew_binding: Any = None

    def __init__(
        self,
        func: Callable[..., Any],
        eval_dataset: (
            str | list[str | dict[str, Any] | EvaluationExample] | Dataset | None
        ) = None,
        objectives: list[str] | ObjectiveSchema | None = None,
        configuration_space: dict[str, Any] | None = None,
        default_config: dict[str, Any] | None = None,
        constraints: list[Callable[..., bool]] | None = None,
        injection_mode: str = "context",
        config_param: str | None = None,
        auto_override_frameworks: bool = False,
        framework_targets: list[str] | None = None,
        execution_mode: str = "local",
        local_storage_path: str | None = None,
        minimal_logging: bool = True,
        custom_evaluator: Callable[..., Any] | None = None,
        scoring_function: Callable[..., Any] | None = None,
        metric_functions: dict[str, Callable[..., Any]] | None = None,
        evaluator_definition_id: str | None = None,
        effectuation: bool = False,
        task_type: str | None = None,
        dataset_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize optimized function wrapper.

        Args:
            func: Original function to optimize
            eval_dataset: Evaluation dataset path(s), inline examples, or Dataset object
            objectives: List of objectives to optimize or ObjectiveSchema
            configuration_space: Parameter search space
            default_config: Default configuration values
            constraints: List of constraint functions
            injection_mode: How to inject configuration ("context", "parameter", "decorator")
            config_param: Parameter name for injection_mode="parameter"
            auto_override_frameworks: Enable automatic framework parameter overrides
            framework_targets: List of framework class names to override (e.g., ["openai.OpenAI"])
            execution_mode: Execution mode ("local", "hybrid", "hybrid_api"; the removed "edge_analytics" selector raises, and "privacy" fails closed)
            local_storage_path: Custom path for local storage (local mode only)
            minimal_logging: Use minimal logging in local mode
            custom_evaluator: Custom evaluation function for advanced use cases
            scoring_function: Simple scoring function that returns a score or dict of scores
            metric_functions: Dict of metric name to scoring function
            effectuation: Opt-in executable TVAR effectuation.
            **kwargs: Additional configuration
        """
        # Refused before anything is stored: **kwargs would otherwise swallow
        # the removed preset arguments into _decorator_runtime_overrides and
        # run as if they had not been passed.
        # A removed alias passed as None means "not passed": drop it before the
        # refusals and before anything is stored.
        kwargs = _without_none_removed_aliases(kwargs)
        _reject_removed_strategy_constructor_kwargs(kwargs)
        _reject_removed_mock_parameters(kwargs)

        # Extract decorator-provided metadata before core storage
        max_trials_explicit = kwargs.pop("_max_trials_explicit", None)
        # ``max_trials=None`` means "not set", on every path: it is not consent
        # to an unbounded run (Traigent#2441 review of #2447, F1).
        self._max_trials_uses_sdk_default = (
            kwargs.get("max_trials") is None
            if max_trials_explicit is None
            else not bool(max_trials_explicit)
        )
        self._max_trials_default_notice_logged = False
        self._requested_execution_mode = kwargs.pop("requested_execution_mode", None)
        provided_execution_policy = kwargs.pop("execution_policy", None)
        self.execution_policy = (
            provided_execution_policy
            if isinstance(provided_execution_policy, ResolvedExecutionPolicy)
            else None
        )
        self.external_service_evaluator: Any = None
        self.hybrid_api_options: Any = None
        self.offline: bool = False
        # Surrogate (pre-screen) scorer; set post-construction by the optimize
        # decorator and read by _create_effective_evaluator. None when unconfigured.
        self._surrogate_evaluator: Callable[..., Any] | None = None
        # Explicit surrogate descriptor id; set post-construction by the optimize
        # decorator (``surrogate_evaluator_name``). None -> id derived from the
        # callable. A runtime optimize() name overrides this decorator value.
        self._surrogate_evaluator_name: str | None = None
        # Config persistence parameters
        self._auto_load_best = kwargs.pop("auto_load_best", False)
        self._load_from = kwargs.pop("load_from", None)
        self._config_id = kwargs.pop("config_id", None)
        self._best_config_source = kwargs.pop("best_config_source", "off")
        self._best_config_strict = kwargs.pop("best_config_strict", False)
        self._best_config_cache_dir = kwargs.pop("best_config_cache_dir", None)
        self._best_config_cache_ttl_seconds = kwargs.pop(
            "best_config_cache_ttl_seconds", 24 * 60 * 60
        )
        self._best_config_stale_ok_ttl_seconds = kwargs.pop(
            "best_config_stale_ok_ttl_seconds", None
        )
        self._best_config_environment = kwargs.pop("best_config_environment", None)
        self._enable_auto_load_dev_logs = kwargs.pop("enable_auto_load_dev_logs", None)
        # Guided-generation defaults configured at decoration time; consumed by
        # optimize_with_guidance when not overridden at the call site.
        self.prompt_rewrite_options = kwargs.pop("prompt_rewrite", None)
        self.grow_dataset_options = kwargs.pop("grow_dataset", None)
        self.skill_train_options = kwargs.pop("skill_train", None)
        # Store core parameters
        self._store_core_parameters(
            func,
            eval_dataset,
            objectives,
            default_config,
            constraints,
            injection_mode,
            config_param,
            auto_override_frameworks,
            framework_targets,
            execution_mode,
            local_storage_path,
            minimal_logging,
            custom_evaluator,
            scoring_function,
            metric_functions,
            evaluator_definition_id,
            effectuation,
            task_type,
            dataset_id,
        )

        # Handle configuration space
        self._setup_configuration_space(configuration_space)

        # Store additional parameters from kwargs
        self._store_additional_parameters(kwargs)

        # Initialize provider and validate configuration
        self._initialize_provider_and_validate()

        # Initialize state and function wrapper
        self._initialize_state_and_wrapper()

        # Auto-load config if requested
        self._maybe_auto_load_config()

        logger.debug(
            f"Created OptimizedFunction for {getattr(func, '__name__', str(func))}"
        )

    def _store_core_parameters(
        self,
        func,
        eval_dataset,
        objectives,
        default_config,
        constraints,
        injection_mode,
        config_param,
        auto_override_frameworks,
        framework_targets,
        execution_mode,
        local_storage_path,
        minimal_logging,
        custom_evaluator,
        scoring_function,
        metric_functions,
        evaluator_definition_id,
        effectuation,
        task_type=None,
        dataset_id=None,
    ) -> None:
        """Store core initialization parameters."""
        self.func = func
        self.eval_dataset = eval_dataset
        # Guided generation may swap in a grown dataset that must persist across
        # rounds (see set_eval_dataset_override / optimize_with_guidance).
        self._dataset_override: Dataset | None = None
        # The split the skill trainer is scoring now, the one dataset whose
        # declared-test rows optimize() accepts.
        self._skill_rollout_dataset: Dataset | None = None
        # Rows optimize() has run on (by object id, digested only when a holdout
        # is scored) and the results whose rows are all among them.
        self._searched_rows: dict[int, EvaluationExample] = {}
        self._searched_result_ids: set[str] = set()
        # optimization_id -> digest of the space that run searched (report_decision).
        self._searched_space_digests: dict[str, str | None] = {}

        # Handle ObjectiveSchema creation
        resolved_schema = normalize_objectives(objectives)
        if resolved_schema is None:
            resolved_schema = create_default_objectives(["accuracy"])

        self.objective_schema = resolved_schema

        self.default_config = default_config or {}
        self.constraints = constraints or []
        self.injection_mode = injection_mode
        self.config_param = config_param
        self.auto_override_frameworks = auto_override_frameworks
        self.framework_targets = framework_targets or []
        # Every route (flat kwarg, InjectionOptions, injection dict, direct
        # construction) reaches here, so a bare name fails at construction
        # with ConfigurationError, not at run time (#2927). Imported here:
        # api.decorators imports this module at load time.
        from traigent.api.decorators import _validate_framework_targets

        _validate_framework_targets(self.framework_targets)
        if self.auto_override_frameworks and not self.framework_targets:
            warnings.warn(
                "auto_override_frameworks=True has no effect without "
                "framework_targets: the override only runs when both are set, "
                "so no framework calls will receive the tuned values. Pass "
                "framework_targets=['module.ClassName', ...] "
                "(e.g. ['openai.OpenAI']).",
                TraigentWarning,
                # Attribute it to the first frame outside the SDK: the user's
                # @traigent.optimize line or their OptimizedFunction(...) call.
                skip_file_prefixes=(_SDK_PACKAGE_DIR,),
            )
        if "pydantic_ai.Agent" in self.framework_targets:
            warnings.warn(
                "Tuned parameters are not injected through framework_targets "
                "for PydanticAI (pydantic_ai.Agent): Agent.run() takes them "
                "inside model_settings, which this path does not build, so the "
                "model never receives the tuned values. Read the trial values "
                "with traigent.get_trial_config() and pass model_settings=... "
                "to agent.run() yourself.",
                TraigentWarning,
                skip_file_prefixes=(_SDK_PACKAGE_DIR,),
            )

        # Execution mode configuration
        if self.execution_policy is None:
            self.execution_policy = resolve_execution_policy(
                execution_mode=execution_mode,
                source_hint="optimized_function",
            )

        try:
            effective_mode_enum = validate_execution_mode(execution_mode)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from None

        privacy_alias_requested = any(
            isinstance(value, str) and value.strip().lower() == "privacy"
            for value in (execution_mode, self._requested_execution_mode)
        )

        self._effective_execution_mode = effective_mode_enum
        self.execution_mode = effective_mode_enum.value
        self.offline = self.execution_policy.offline
        self._privacy_alias_requested = privacy_alias_requested
        self._privacy_alias_enabled = False
        self.local_storage_path = local_storage_path
        self.minimal_logging = minimal_logging

        # Evaluation configuration
        self.custom_evaluator = custom_evaluator
        self.scoring_function = scoring_function
        self.metric_functions = metric_functions
        self.evaluator_definition_id = (
            evaluator_definition_id.strip()
            if isinstance(evaluator_definition_id, str)
            and evaluator_definition_id.strip()
            else None
        )
        self.effectuation = bool(effectuation)
        # Coarse task hint for the service's anchor policy (see EvaluationOptions).
        self.task_type = (
            task_type.strip()
            if isinstance(task_type, str) and task_type.strip()
            else None
        )
        # Explicit, stable dataset identity for portal history (see
        # EvaluationOptions.dataset_id). Validated here too so a direct
        # OptimizedFunction caller fails loudly at construction, never mid-run.
        from traigent.cloud.models import normalize_declared_dataset_id

        try:
            self.dataset_id: str | None = normalize_declared_dataset_id(dataset_id)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def _setup_configuration_space(self, configuration_space) -> None:
        """Setup configuration space."""
        try:
            self.configuration_space = configuration_space or {}
        except ValidationError as e:
            if _CONFIG_SPACE_TYPE_ERROR in str(e):
                raise TypeError(str(e)) from None
            else:
                raise

    def _store_callbacks(self, kwargs: dict[str, Any], sentinel: object) -> None:
        """Store callbacks parameter, normalizing to a list."""
        callbacks_value = kwargs.pop("callbacks", sentinel)
        if callbacks_value is sentinel or callbacks_value is None:
            self.callbacks = None
            return

        normalized_callbacks = _coerce_callbacks(callbacks_value) or []
        # Keep list identity when the caller passed a list (existing behaviour).
        self.callbacks = (
            callbacks_value
            if isinstance(callbacks_value, list)
            else normalized_callbacks
        )
        kwargs["callbacks"] = list(normalized_callbacks)

    def _config_privacy_enabled(self, run_is_private: bool = False) -> bool | None:
        """Privacy value to forward to TraigentConfig, or None when unset.

        The SDK's internal default is not a user-supplied setting, so it is
        withheld; forwarding it would surface a deprecation the user never
        triggered (#2966). Privacy switched on after construction
        (``fn.privacy_enabled = True``) is the user's setting and is forwarded.
        ``run_is_private`` keeps a run that started private from becoming
        public when the setting is cleared while the run is being prepared.
        """
        enabled = (
            run_is_private or bool(getattr(self, "privacy_enabled", False))
        ) and not bool(getattr(self, "_privacy_alias_enabled", False))
        if not enabled and not getattr(self, "_privacy_enabled_supplied", False):
            return None
        return enabled

    def _store_optional_param(
        self,
        kwargs: dict[str, Any],
        sentinel: object,
        key: str,
        default: Any,
        as_bool: bool = False,
    ) -> Any:
        """Store an optional parameter with sentinel-based defaults.

        Args:
            kwargs: The kwargs dict to read from and update.
            sentinel: Sentinel object for detecting missing values.
            key: The parameter key name.
            default: Default value when sentinel is detected.
            as_bool: If True, coerce the value to bool.

        Returns:
            The resolved value.
        """
        value = kwargs.pop(key, sentinel)
        if value is sentinel:
            resolved = default
        elif as_bool:
            resolved = bool(value)
            kwargs[key] = resolved
        else:
            resolved = value
            kwargs[key] = value
        return resolved

    def _store_additional_parameters(self, kwargs) -> None:
        """Store additional parameters from kwargs."""
        sentinel = object()

        # Decorator-provided runtime defaults
        self.algorithm = kwargs.pop("algorithm", "random")
        kwargs["algorithm"] = self.algorithm

        self.max_trials = validate_max_trials_value(
            kwargs.pop("max_trials", DEFAULT_MAX_TRIALS)
        )
        kwargs["max_trials"] = self.max_trials

        # Experiment display name: decorator param > TRAIGENT_EXPERIMENT_NAME > self-describing default > func.__name__
        # _experiment_name holds ONLY the explicit decorator value (None when absent).
        # _default_experiment_name holds the precomputed self-describing default string
        # (func name + objectives + knobs) that decorators.py computed at decoration time.
        # The experiment_name getter resolves lazily so TRAIGENT_EXPERIMENT_NAME can be
        # changed AFTER decoration and still take effect.
        self._experiment_name: str | None = kwargs.pop("experiment_name", None)
        self._default_experiment_name: str | None = kwargs.pop(
            "_default_experiment_name", None
        )
        # Per-run narrative. `agent_name` is already collapsed into
        # `experiment_name` by decorators.py (they are two spellings of one concept:
        # the AGENT's identity, which decides the (agent, dataset) cohort whose
        # history a run joins). These two are deliberately kept OUT of that
        # resolution — they vary per run by design, and folding a per-run label into
        # identity is exactly what fragments an agent's history into one-run cohorts.
        self._run_title: str | None = kwargs.pop("run_title", None)
        self._run_description: str | None = kwargs.pop("run_description", None)
        # Content-less session options (``ContentLessOptions`` or None = legacy/env).
        self._content_less: Any = kwargs.pop("content_less", None)
        self.upload_examples: Any = kwargs.pop("upload_examples", None)

        self.timeout = kwargs.pop("timeout", None)
        kwargs["timeout"] = self.timeout

        save_to_value = kwargs.pop("save_to", sentinel)
        self.save_to = (
            None
            if save_to_value is sentinel or save_to_value is None
            else save_to_value
        )
        if self.save_to is not None:
            kwargs["save_to"] = self.save_to

        self._store_callbacks(kwargs, sentinel)

        raw_cloud_fallback_policy = kwargs.pop("cloud_fallback_policy", sentinel)
        if (
            raw_cloud_fallback_policy is not sentinel
            and raw_cloud_fallback_policy is not None
        ):
            import warnings

            warnings.warn(
                "cloud_fallback_policy is deprecated and has no effect. "
                "Remote cloud execution has been removed.",
                DeprecationWarning,
                stacklevel=6,
            )
        self.cloud_fallback_policy = "auto"
        kwargs["cloud_fallback_policy"] = self.cloud_fallback_policy

        # Hybrid API evaluator configuration (execution_mode="hybrid_api")
        self.hybrid_api_endpoint = kwargs.pop("hybrid_api_endpoint", None)
        self.hybrid_api_tunable_id = kwargs.pop("tunable_id", None)
        self.hybrid_api_transport = kwargs.pop("hybrid_api_transport", None)
        self.hybrid_api_transport_type = kwargs.pop("hybrid_api_transport_type", "auto")
        self.hybrid_api_batch_size = kwargs.pop("hybrid_api_batch_size", 1)
        self.hybrid_api_batch_parallelism = kwargs.pop(
            "hybrid_api_batch_parallelism", 1
        )
        self.hybrid_api_keep_alive = bool(kwargs.pop("hybrid_api_keep_alive", True))
        self.hybrid_api_heartbeat_interval = kwargs.pop(
            "hybrid_api_heartbeat_interval", 30.0
        )
        self.hybrid_api_timeout = kwargs.pop("hybrid_api_timeout", None)
        self.hybrid_api_auth_header = kwargs.pop("hybrid_api_auth_header", None)
        self.hybrid_api_auto_discover_tvars = bool(
            kwargs.pop("hybrid_api_auto_discover_tvars", False)
        )
        # Validate the flat values with the same rules as the decorator route
        # (sibling of #2900); a direct constructor call must not bypass them.
        _flat_hybrid_values = {
            option_key: value
            for option_key, value in (
                ("endpoint", self.hybrid_api_endpoint),
                ("tunable_id", self.hybrid_api_tunable_id),
                ("transport_type", self.hybrid_api_transport_type),
                ("batch_size", self.hybrid_api_batch_size),
                ("batch_parallelism", self.hybrid_api_batch_parallelism),
                ("heartbeat_interval", self.hybrid_api_heartbeat_interval),
                ("timeout", self.hybrid_api_timeout),
                ("auth_header", self.hybrid_api_auth_header),
            )
            if value is not None
        }
        # Imported here: api.decorators imports this module at load time.
        from traigent.api.decorators import HybridAPIOptions

        HybridAPIOptions.model_validate(_flat_hybrid_values)

        # Execution knobs
        provided_parallel = coerce_parallel_config(kwargs.pop("parallel_config", None))
        combined_parallel, _sources = merge_parallel_configs(
            [(provided_parallel, "decorator")]
        )
        self.parallel_config = combined_parallel
        kwargs["parallel_config"] = combined_parallel

        self._privacy_enabled_supplied = "privacy_enabled" in kwargs
        self.privacy_enabled = self._store_optional_param(
            kwargs, sentinel, "privacy_enabled", False, as_bool=True
        )
        if getattr(self, "_privacy_alias_requested", False):
            self.privacy_enabled = True
            self._privacy_alias_enabled = True
            kwargs["privacy_enabled"] = True
            self._privacy_alias_requested = False

        self.max_examples = self._store_optional_param(
            kwargs, sentinel, "max_examples", None
        )
        self.max_total_examples = self._store_optional_param(
            kwargs, sentinel, "max_total_examples", None
        )
        self.samples_include_pruned = self._store_optional_param(
            kwargs, sentinel, "samples_include_pruned", True, as_bool=True
        )
        # Opt-in post-selection winner rerun count (0 = off). Validated at
        # ExecutionOptions construction; measured-only — never affects selection.
        self.winner_stability_reps = self._store_optional_param(
            kwargs, sentinel, "winner_stability_reps", 0
        )
        # Per-example evaluation limit in seconds (None = 60 s default);
        # independent of the run-level ``timeout``.
        self.example_timeout = self._store_optional_param(
            kwargs, sentinel, "example_timeout", None
        )
        self.smart_pruning = self._store_optional_param(
            kwargs, sentinel, "smart_pruning", None
        )
        # G1 v1.0.1 (g): explicit True forces the early RunIdMissingError
        # regardless of TRAIGENT_REQUIRE_RUN_ID; explicit False forces it
        # off regardless of TRAIGENT_REQUIRE_RUN_ID (see
        # _build_optimization_orchestrator). Tri-state, stored directly
        # rather than via _store_optional_param(as_bool=True): that helper's
        # bool() coercion would collapse "unspecified" and explicit False to
        # the same False, making an explicit False indistinguishable from
        # "defer to the environment" (G1 v1.0.1 (g), F2).
        require_run_id_raw = kwargs.pop("require_run_id", sentinel)
        if require_run_id_raw is sentinel or require_run_id_raw is None:
            self.require_run_id = None
        else:
            self.require_run_id = bool(require_run_id_raw)
            kwargs["require_run_id"] = self.require_run_id
        # The caller asked for ``privacy_enabled`` through the public options.
        self._privacy_requested = bool(kwargs.pop("privacy_requested", False))

        # Execution snapshot store: ``None`` (the default) is the default local
        # folder, ``False`` is off (no snapshot code is imported or run).
        # ``snapshot_certificate`` adds G1 client evidence. Not runtime overrides
        # of the wrapped call.
        self.snapshot_store = kwargs.pop("snapshot_store", None)
        uncommitted = kwargs.pop("snapshot_uncommitted_files", None)
        certificate = kwargs.pop("snapshot_certificate", None)
        deadline = kwargs.pop("snapshot_g1_deadline_days", None)
        #: True: the store is the wrapped function's, not one given here.
        self._snapshot_store_inherited = False
        self._snapshot_inherited_veto = False
        # Wrapping an optimized function again keeps what it said about
        # snapshots, unless this layer says otherwise.
        inner = _wrapped_optimized_function(self.func)
        if inner is not None:
            if uncommitted is None:
                uncommitted = inner.snapshot_uncommitted_files
            if self.snapshot_store is None:
                self.snapshot_store = inner.snapshot_store
                if self.snapshot_store is None:
                    self._privacy_requested = (
                        self._privacy_requested or inner._asks_for_privacy()
                    )
                else:
                    self._snapshot_store_inherited = True
                    self._snapshot_inherited_veto = inner._snapshot_vetoed()
                    if certificate is None:
                        certificate = inner.snapshot_certificate
                    if certificate and deadline is None:
                        deadline = inner.snapshot_g1_deadline_days
        self.snapshot_uncommitted_files = True if uncommitted is None else uncommitted
        self.snapshot_certificate = bool(certificate)
        self.snapshot_g1_deadline_days = deadline
        self.optimization_history_limit = kwargs.pop("optimization_history_limit", 100)
        if (
            not isinstance(self.optimization_history_limit, int)
            or self.optimization_history_limit < 1
        ):
            raise ValueError("optimization_history_limit must be >= 1")

        # Multi-agent configuration
        self.agents = self._store_optional_param(kwargs, sentinel, "agents", None)
        self.agent_prefixes = self._store_optional_param(
            kwargs, sentinel, "agent_prefixes", None
        )
        self.agent_measures = self._store_optional_param(
            kwargs, sentinel, "agent_measures", None
        )
        self.global_measures = self._store_optional_param(
            kwargs, sentinel, "global_measures", None
        )

        # Safety constraints
        self.safety_constraints = self._store_optional_param(
            kwargs, sentinel, "safety_constraints", None
        )

        # TVL promotion gate for statistical best-config selection
        self.promotion_gate = self._store_optional_param(
            kwargs, sentinel, "promotion_gate", None
        )

        # Warm-start: seed a new run from a prior experiment's learned configs.
        self.warm_start_from = self._store_optional_param(
            kwargs, sentinel, "warm_start_from", None
        )

        self.kwargs = kwargs
        excluded_runtime_keys = {
            "algorithm",
            "max_trials",
            "timeout",
            "save_to",
            "callbacks",
            "parallel_config",
            "cloud_fallback_policy",
            "privacy_enabled",
            "max_total_examples",
            "samples_include_pruned",
            "winner_stability_reps",
            "example_timeout",
            "smart_pruning",
            "require_run_id",
            "snapshot_store",
            "snapshot_certificate",
            "snapshot_uncommitted_files",
            "snapshot_g1_deadline_days",
            # Multi-agent configuration
            "agents",
            "agent_prefixes",
            "agent_measures",
            "global_measures",
            # Safety constraints
            "safety_constraints",
            "warm_start_from",
        }
        self._decorator_runtime_overrides = {
            key: value
            for key, value in kwargs.items()
            if key not in excluded_runtime_keys
        }

    def _initialize_provider_and_validate(self) -> None:
        """Initialize configuration provider and validate inputs."""
        # Validate basic inputs first
        self._validate_basic_inputs()

        # Get configuration provider
        # Convert enum to string value if needed
        injection_mode_str = (
            self.injection_mode.value
            if hasattr(self.injection_mode, "value")
            else self.injection_mode
        )
        try:
            self._provider = get_provider(
                injection_mode_str, config_param=self.config_param
            )
        except ConfigurationError as e:
            # Normalize provider/config errors to ValueError for decorator tests
            raise ValueError(str(e)) from None

        # Validate inputs
        self._validate_configuration()

    def _initialize_state_and_wrapper(self) -> None:
        """Initialize optimization state and function wrapper."""
        self._csm = ConfigStateManager(
            func=self.func,
            default_config=self.default_config,
            local_storage_path=getattr(self, "local_storage_path", None),
            configuration_space=getattr(self, "configuration_space", None),
            auto_load_best=getattr(self, "_auto_load_best", False),
            load_from=getattr(self, "_load_from", None),
            setup_wrapper_callback=self._setup_function_wrapper,
            config_id=getattr(self, "_config_id", None),
            best_config_source=getattr(self, "_best_config_source", "off"),
            best_config_strict=getattr(self, "_best_config_strict", False),
            best_config_cache_dir=getattr(self, "_best_config_cache_dir", None),
            best_config_cache_ttl_seconds=getattr(
                self, "_best_config_cache_ttl_seconds", 24 * 60 * 60
            ),
            best_config_stale_ok_ttl_seconds=getattr(
                self, "_best_config_stale_ok_ttl_seconds", None
            ),
            best_config_environment=getattr(self, "_best_config_environment", None),
            enable_auto_load_dev_logs=getattr(self, "_enable_auto_load_dev_logs", None),
            optimization_history_limit=self.optimization_history_limit,
        )

        # Make function callable with current config
        self._setup_function_wrapper()

    # Backward-compatible proxy properties for state managed by ConfigStateManager.
    # Tests and internal optimization flow access these directly.
    @property  # noqa: F811
    def _state(self) -> OptimizationState:  # type: ignore[override]
        return self._csm._state

    @_state.setter
    def _state(self, value: OptimizationState) -> None:
        self._csm._state = value

    @property
    def _state_lock(self) -> threading.RLock:
        return self._csm._state_lock  # type: ignore[no-any-return]

    @property  # noqa: F811
    def _optimization_results(self) -> OptimizationResult | None:  # type: ignore[override]
        return self._csm._optimization_results  # type: ignore[no-any-return]

    @_optimization_results.setter
    def _optimization_results(self, value: OptimizationResult | None) -> None:
        self._csm._optimization_results = value

    @property  # noqa: F811
    def _optimization_history(self) -> list[OptimizationResult]:  # type: ignore[override]
        return self._csm._optimization_history  # type: ignore[no-any-return]

    @_optimization_history.setter
    def _optimization_history(self, value: list[OptimizationResult]) -> None:
        self._csm._optimization_history = value

    @property  # noqa: F811
    def _current_config(self) -> dict[str, Any]:  # type: ignore[override]
        return self._csm._current_config  # type: ignore[no-any-return]

    @_current_config.setter
    def _current_config(self, value: dict[str, Any]) -> None:
        self._csm._current_config = value

    @property  # noqa: F811
    def _best_config(self) -> dict[str, Any] | None:  # type: ignore[override]
        return self._csm._best_config  # type: ignore[no-any-return]

    @_best_config.setter
    def _best_config(self, value: dict[str, Any] | None) -> None:
        self._csm.best_config = value

    def _representative_seamless_config(
        self, configuration_space: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """A representative config for the once-per-run seamless check.

        Prefers ``default_config`` (a real, user-provided config); otherwise
        the first value of each ``configuration_space`` dimension, which is
        what a real trial's config looks like.
        """
        if self.default_config:
            return dict(self.default_config)
        space = configuration_space or getattr(self, "configuration_space", None) or {}
        if not isinstance(space, dict):
            return {}
        sample: dict[str, Any] = {}
        for key, values in space.items():
            if isinstance(values, (list, tuple)) and values:
                sample[key] = values[0]
            elif not isinstance(values, (list, tuple, set)):
                sample[key] = values
        return sample

    def _estimate_search_space_size(self) -> int:
        """Best-effort estimation of configuration combinations."""

        space = getattr(self, "configuration_space", {}) or {}
        if not isinstance(space, dict) or not space:
            return 0

        total = 1
        for values in space.values():
            if isinstance(values, (list, tuple, set)):
                total *= max(len(values), 1)
            else:
                return 0
        return total

    @property
    def objectives(self) -> list[str]:
        """Objective names derived from the active objective schema."""
        result: list[str] = schema_to_objective_names(self.objective_schema)
        return result

    def _validate_basic_inputs(self) -> None:
        """Validate basic inputs and raise appropriate exceptions."""
        # Validate function
        if not callable(self.func):
            raise TypeError("func must be callable") from None

        validate_timeout_value(self.timeout)

    def _validate_configuration(self) -> None:
        """Validate optimization configuration."""
        self._validate_objectives()
        self._validate_config_space()
        self._validate_dataset()

    def _validate_objectives(self) -> None:
        """Validate objectives configuration."""
        try:
            validate_objectives(self.objectives)
        except ValidationError as e:
            if "At least one objective must be specified" in str(e):
                raise ValueError(str(e)) from None
            elif "Objectives must be a list" in str(e):
                raise TypeError(str(e)) from e
            else:
                raise

    def _validate_config_space(self) -> None:
        """Validate configuration space."""
        if self.configuration_space:
            try:
                validate_config_space(
                    self.configuration_space, default_config=self.default_config
                )
            except ValidationError as e:
                if _CONFIG_SPACE_TYPE_ERROR in str(e):
                    raise TypeError(str(e)) from None
                else:
                    raise
        elif self.configuration_space == {}:
            if self._allows_empty_configuration_space():
                logger.debug(
                    "Allowing empty local configuration_space because "
                    "hybrid_api_auto_discover_tvars is enabled"
                )
                return
            # Empty config space should raise ValueError with helpful message
            raise ValueError(
                "Configuration space cannot be empty. Please specify at least one parameter to optimize "
                "in the @traigent.optimize decorator. Example: configuration_space={'temperature': [0.0, 0.5, 1.0], "
                "'model': ['gpt-5.6-terra', 'gpt-5.6-sol']}"
            )

    def _allows_empty_configuration_space(self) -> bool:
        """Whether empty config space is allowed for this function."""
        effective_mode = getattr(self, "_effective_execution_mode", None)
        return bool(
            effective_mode is ExecutionMode.HYBRID_API
            and self.hybrid_api_auto_discover_tvars
        )

    def _validate_dataset(self) -> None:
        """Validate dataset configuration."""
        self._validate_dataset_spec(self.eval_dataset)

    def _validate_dataset_spec(self, spec: Any) -> None:
        """Validate one dataset spec (the decorator's or a per-call one)."""
        if isinstance(spec, str):
            # Skip dataset validation in tests when the file doesn't exist
            if not (
                os.environ.get("PYTEST_CURRENT_TEST")
                or spec in ["test.jsonl", "data.jsonl"]
            ):
                validate_dataset_path(spec)
            return

        if isinstance(spec, list):
            if all(isinstance(item, str) for item in spec):
                if not os.environ.get("PYTEST_CURRENT_TEST"):
                    validate_dataset_path(spec)
                return

            if all(isinstance(item, (dict, EvaluationExample)) for item in spec):
                load_inline_dataset(spec)
                return

            raise ConfigurationError(
                "eval_dataset list must contain only dataset paths or inline examples"
            )

    def _setup_function_wrapper(self) -> None:
        """Setup function wrapper that uses current configuration."""
        # Use provider to inject configuration
        self._wrapped_func = self._provider.inject_config(
            self.func, self._current_config, self.config_param
        )

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Make the optimized function callable.

        The signature is typed generically so that a decorated function
        preserves its original parameter / return types under mypy/pyright.
        """
        wrapped_func = self._wrapped_func

        def invoke() -> R:
            # If framework overrides are enabled, use them during function call
            if self.auto_override_frameworks and self.framework_targets:
                with override_context(self.framework_targets):
                    return cast(R, wrapped_func(*args, **kwargs))
            return cast(R, wrapped_func(*args, **kwargs))

        # Each call opens an agent scope so traces recorded inside it can carry
        # the agent key (see traigent.identity.agent_scope). Never let identity
        # bookkeeping break the user's call.
        try:
            scope = open_scope(self.agent_binding())
        except Exception:
            logger.debug("agent scope could not be opened", exc_info=True)
            # Run the user's function, but never let the boundary
            # vanish -- record it as ineligible in the active trace ledger.
            record_failed_boundary()
            return invoke()
        return cast(R, run_in_scope(scope, invoke))

    def agent_binding(self) -> AgentBinding:
        """Registration identity, provenance and canonical trace key of this agent."""
        # Identity and provenance come from ONE read of the inputs.
        registration, declared = self._identity_inputs()
        return classify_python_registration(
            registration_identity=registration,
            function_name=getattr(self.func, "__name__", None),
            declared_name=declared,
        )

    def _identity_inputs(self) -> tuple[str, str | None]:
        """(registration identity, explicit declared name) from a single read."""
        explicit = self._experiment_name
        if explicit is not None:
            return explicit, explicit
        env_name = os.environ.get("TRAIGENT_EXPERIMENT_NAME")
        if env_name:
            return env_name, env_name
        if self._default_experiment_name is not None:
            return self._default_experiment_name, None
        return self.__name__, None

    def _trial_callable_for_config_space(
        self,
        effective_config_space: dict[str, Any],
    ) -> Callable[..., Any]:
        if not getattr(self, "effectuation", False):
            return cast(Callable[..., Any], self._wrapped_func)

        from traigent.effectuation import compile_effectuation

        application = compile_effectuation(
            self._wrapped_func,
            effective_config_space,
            enabled=True,
        )
        return cast(Callable[..., Any], application.wrapped_callable)

    # ------------------------------------------------------------------
    # Call-time ``.optimize(**algorithm_kwargs)`` validation (issue #1705).
    #
    # Source of truth is now an ALLOWLIST, not a hand-maintained denylist.
    # Every name below is grep-verified as actually read from
    # ``algorithm_kwargs``/``kwargs`` at call time somewhere downstream
    # (this module, ``core/optimization_pipeline.py``,
    # ``optimizers/grid.py``, ``optimizers/random.py``, ``optimizers/remote.py``,
    # ``optimizers/interactive_optimizer.py``, ``api/decorators.py``'s
    # ``_ALLOWED_RUNTIME_OVERRIDE_KEYS``). Everything else that used to reach
    # ``.optimize()`` only because ``BaseOptimizer.__init__(**kwargs)``
    # swallows unknown keys into ``algorithm_config`` with zero effect
    # (issue #1683's root cause) is now rejected -- both a decorator-only
    # option leaking to call time (the #1683/#1694 fix) and a plain typo of
    # a real key (the general fix #1683 deferred, done here).
    #
    # Scope note (not fixed here): a cloud/"smart" algorithm (Bayesian,
    # Optuna, ...) runs server-side and may accept algorithm-specific
    # hyperparameters this repo has no local schema for (verified: no such
    # hyperparameter name appears anywhere under ``traigent/``). ``seed`` is
    # kept on the allowlist for exactly that reason (local ``random`` treats it as
    # an alias of ``random_seed``; local optimizers that cannot honour it warn,
    # Traigent#2947), and because rejecting it
    # would break the pre-existing call-time contract pinned by
    # ``tests/unit/core/optimized_function_tests/test_optimize_calltime_kwarg_rejection.py``.
    # A general schema for smart-algorithm kwargs is a further follow-up.
    _CALL_TIME_ALGORITHM_KWARGS_ALLOWLIST: frozenset[str] = frozenset(
        {
            # Runtime overrides -- collect_orchestrator_kwargs() /
            # api.decorators._ALLOWED_RUNTIME_OVERRIDE_KEYS.
            "metric_limit",
            "metric_name",
            "metric_include_pruned",
            "plateau_window",
            "plateau_epsilon",
            "semantic_saturation",
            "cost_limit",
            "cost_approved",
            "estimated_calls_per_example",
            "tie_breakers",
            "tvl_parameter_agents",
            # Decorator defaults that are ALSO legitimately re-applied at
            # call time (dual-mode; must stay off the decorator-only set).
            "parallel_config",
            "max_total_examples",
            "max_examples",  # optimization_pipeline.py: algorithm_kwargs.get("max_examples")
            "samples_include_pruned",
            # Algorithm-specific, call-time-only -- never a decorator default.
            "cache_policy",  # collect_orchestrator_kwargs()
            "invocations_per_example",  # popped before optimizer creation
            "parameter_order",  # grid search iteration order
            "order",  # alias of parameter_order
            "max_grid_combinations",  # grid search
            "random_seed",  # RandomSearchOptimizer
            "seed",  # see scope note above
            "objective_weights",  # BaseOptimizer; also the legacy call-time
            # key _validate_objectives_input() pops and rejects with its own
            # ValueError ("no longer supported") -- must reach that check,
            # not be rejected here first.
            "objective_orientations",  # legacy sibling of objective_weights,
            # same pop-and-reject-downstream treatment.
            "remote_client",  # RemoteOptimizer
            "optimizer_ready_timeout",  # InteractiveOptimizer
            "cloud_optimizer_ready_timeout",  # InteractiveOptimizer
        }
    )

    # ``.optimize()``'s own explicit signature parameters that also happen to
    # be ``_OPTIMIZE_DEFAULTS`` decorator options. Python routes these to the
    # named parameter, so they can never actually reach
    # ``**algorithm_kwargs`` -- listed only so the derived decorator-only set
    # below is provably exact (see ``_decorator_only_optimize_params``).

    # Keys with their own dedicated rejection message below (not "unknown" --
    # a removed/never-valid name with a specific, more helpful error).
    # Excluded from the general allowlist check so that check fires.
    _ALGORITHM_KWARGS_WITH_DEDICATED_REJECTION: frozenset[str] = frozenset(
        {"parallel_trials"}
    )

    def _prepare_algorithm_kwargs(
        self, algorithm_kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge decorator overrides into algorithm kwargs and validate."""
        # Hard-fail on decorator-only params passed at call time (issue #1683
        # Bug A). Previously these were silently swallowed into the
        # optimizer's algorithm_config and had no effect. The rejected set is
        # now derived from the allowlist above, not hand-maintained (#1705).
        _reject_removed_mock_parameters(algorithm_kwargs)
        # A retired preset name keeps its own message; only then the alias.
        _reject_removed_strategy_preset(algorithm_kwargs.get("strategy"))
        _reject_removed_aliases(algorithm_kwargs)
        decorator_only = _decorator_only_optimize_params()
        rejected = decorator_only.intersection(algorithm_kwargs)
        if rejected:
            rejected_names = ", ".join(sorted(rejected))
            raise TypeError(
                f"{rejected_names} is a @traigent.optimize decorator argument "
                "and is not accepted by .optimize() at call time; move it to "
                f"the decorator: @traigent.optimize({sorted(rejected)[0]}=...). "
                "Previously this was silently ignored (issue #1683)."
            )

        supplied_by_us = _ORCHESTRATOR_SUPPLIED_OPTIMIZER_PARAMS.intersection(
            algorithm_kwargs
        )
        if supplied_by_us:
            names = ", ".join(sorted(supplied_by_us))
            raise TypeError(
                f"{names} is supplied to the optimizer by Traigent and cannot be "
                "passed to .optimize(); use configuration_space=... and "
                "objectives=... instead. Previously this reached the optimizer "
                "constructor twice and surfaced as an internal "
                '"got multiple values for argument" TypeError (issue #1705).'
            )

        # General allowlist validation (issue #1705): a key that is neither a
        # decorator option (handled above) nor on the call-time allowlist is
        # unknown -- most likely a typo -- and must not be silently absorbed
        # into BaseOptimizer.algorithm_config with zero effect.
        # The curated set covers orchestrator/runtime overrides; the derived set
        # covers every registered optimizer's own constructor parameters. The
        # curated half alone was wrong -- it rejected batch_config,
        # pareto_frontier_size, base_optimizer and remote_enabled, which the
        # batch and remote optimizers genuinely accept.
        accepted = (
            self._CALL_TIME_ALGORITHM_KWARGS_ALLOWLIST
            | _registered_optimizer_init_params()
        )
        unknown = (set(algorithm_kwargs) - decorator_only) - accepted
        unknown -= self._ALGORITHM_KWARGS_WITH_DEDICATED_REJECTION
        if unknown:
            unknown_names = ", ".join(sorted(unknown))
            raise TypeError(
                f"Unknown keyword argument(s) to .optimize(): {unknown_names}. "
                "Not a recognized @traigent.optimize decorator argument, not an "
                "orchestrator runtime override, and not a constructor parameter "
                "of any registered optimizer; check for a typo "
                "(issue #1705 -- previously silently ignored)."
            )

        decorator_overrides = getattr(self, "_decorator_runtime_overrides", {})
        if decorator_overrides:
            merged = {**decorator_overrides, **algorithm_kwargs}
        else:
            merged = dict(algorithm_kwargs)

        if "parallel_trials" in merged:
            raise ValueError(
                "parallel_trials is not a valid parameter for optimize(). "
                "Use parallel_config={'trial_concurrency': N} instead."
            )
        return merged

    def _validate_objectives_input(
        self,
        objectives: ObjectiveSchema | Sequence[str] | None,
        algorithm_kwargs: dict[str, Any],
    ) -> tuple[
        ObjectiveSchema | Sequence[str] | None, ObjectiveSchema | Sequence[str] | None
    ]:
        """Validate and extract objectives from inputs.

        Returns:
            Tuple of (objectives, legacy_objectives) after validation.
        """
        legacy_objectives = algorithm_kwargs.pop("objectives", None)
        legacy_orientations = algorithm_kwargs.pop("objective_orientations", None)
        legacy_weights = algorithm_kwargs.pop("objective_weights", None)

        if legacy_orientations is not None or legacy_weights is not None:
            raise ValueError(
                "objective_orientations/objective_weights are no longer supported. "
                "Provide an ObjectiveSchema instead."
            )
        if objectives is not None and legacy_objectives is not None:
            raise ValueError(
                "objectives provided both via parameter and inside algorithm_kwargs"
            )
        return objectives, legacy_objectives

    def _process_tvl_options(
        self,
        tvl_spec: str | Path | None,
        tvl: TVLOptions | dict[str, Any] | None,
        algorithm_kwargs: dict[str, Any],
        algorithm: str | None,
        max_trials: int | None,
        timeout: float | None,
        configuration_space: dict[str, Any] | None,
        objectives: ObjectiveSchema | Sequence[str] | None,
    ) -> tuple[
        str | None,
        int | None,
        float | None,
        dict[str, Any] | None,
        ObjectiveSchema | Sequence[str] | None,
        dict[str, Any] | None,
    ]:
        """Process TVL options and return updated values.

        Returns:
            Tuple of (algorithm, max_trials, timeout, configuration_space, objectives, tvl_state)
        """
        runtime_tvl_spec_kw = algorithm_kwargs.pop("tvl_spec", None)
        runtime_tvl_bundle_kw = algorithm_kwargs.pop("tvl", None)

        tvl_options_runtime = self._resolve_runtime_tvl_options(
            tvl_spec if tvl_spec is not None else runtime_tvl_spec_kw,
            tvl if tvl is not None else runtime_tvl_bundle_kw,
        )

        if not tvl_options_runtime:
            return algorithm, max_trials, timeout, configuration_space, objectives, None

        try:
            tvl_artifact = load_tvl_spec(**tvl_options_runtime.to_kwargs())  # type: ignore[arg-type]
        except TVLValidationError as exc:
            raise ValidationError(exc.message) from exc

        if configuration_space is None:
            configuration_space = tvl_artifact.configuration_space
        if objectives is None and tvl_artifact.objective_schema is not None:
            objectives = tvl_artifact.objective_schema

        tvl_state = self._apply_runtime_tvl_artifact(tvl_artifact)
        algorithm, max_trials, timeout = self._apply_tvl_runtime_overrides(
            algorithm,
            max_trials,
            timeout,
            algorithm_kwargs,
            tvl_artifact.runtime_overrides(),
        )
        return (
            algorithm,
            max_trials,
            timeout,
            configuration_space,
            objectives,
            tvl_state,
        )

    def _restore_tvl_state(self, tvl_state: dict[str, Any] | None) -> None:
        """Restore state modified by TVL processing."""
        if not tvl_state:
            return
        if "constraints" in tvl_state:
            self.constraints = tvl_state["constraints"]
        if "default_config" in tvl_state:
            self.default_config = tvl_state["default_config"]

    def _apply_discovered_objective_schema(
        self, state: dict[str, Any], discovered_spec: dict[str, Any]
    ) -> None:
        """Apply discovered objective schema and preserve prior state."""
        discovered_schema = discovered_spec.get("objective_schema")
        if discovered_schema is None:
            return
        state["objective_schema"] = self.objective_schema
        self.objective_schema = discovered_schema

    def _apply_discovered_constraints(
        self, state: dict[str, Any], discovered_spec: dict[str, Any]
    ) -> None:
        """Merge discovered constraints into the current optimization state."""
        discovered_constraints = discovered_spec.get("constraints")
        if not (isinstance(discovered_constraints, list) and discovered_constraints):
            return
        state["constraints"] = list(self.constraints or [])
        self.constraints = list(self.constraints or []) + discovered_constraints

    def _apply_discovered_default_config(
        self, state: dict[str, Any], discovered_spec: dict[str, Any]
    ) -> None:
        """Replace default config from discovery results when provided."""
        discovered_defaults = discovered_spec.get("default_config")
        if not (isinstance(discovered_defaults, dict) and discovered_defaults):
            return
        state["default_config"] = copy.deepcopy(self.default_config)
        self.default_config = discovered_defaults.copy()

    def _apply_discovered_runtime_overrides(
        self,
        algorithm: str | None,
        max_trials: int | None,
        evaluation_timeout: float | None,
        algorithm_kwargs: dict[str, Any],
        discovered_spec: dict[str, Any],
    ) -> tuple[str | None, int | None, float | None]:
        """Apply runtime overrides returned by hybrid discovery."""
        runtime_overrides = discovered_spec.get("runtime_overrides")
        if not (isinstance(runtime_overrides, dict) and runtime_overrides):
            return algorithm, max_trials, evaluation_timeout
        return self._apply_tvl_runtime_overrides(
            algorithm,
            max_trials,
            evaluation_timeout,
            algorithm_kwargs,
            runtime_overrides,
        )

    def _apply_discovered_promotion_policy(
        self, state: dict[str, Any], discovered_spec: dict[str, Any]
    ) -> None:
        """Apply discovered promotion policy if present."""
        promotion_policy = discovered_spec.get("promotion_policy")
        if promotion_policy is None:
            return

        from traigent.tvl.promotion_gate import PromotionGate

        # Normalize discovered dict payloads into the typed PromotionPolicy —
        # a raw dict would read as NON-strict in _is_strict_evidence_mode and
        # then fail OPEN on gate exceptions (FR-SDK-FAIL-CLOSED-PROMOTION-V1).
        if isinstance(promotion_policy, dict):
            from traigent.tvl.models import PromotionPolicy

            promotion_policy = PromotionPolicy.from_dict(promotion_policy)

        state["promotion_gate"] = getattr(self, "promotion_gate", None)
        self.promotion_gate = PromotionGate.from_policy(
            promotion_policy=promotion_policy,
            objective_schema=self.objective_schema,
        )

    @staticmethod
    def _merge_discovered_metrics(
        objectives: Sequence[str], discovered_measures: Sequence[Any]
    ) -> list[str]:
        """Build a unique evaluator metric list preserving existing order."""
        merged_metrics: list[str] = []
        for metric_name in [*objectives, *discovered_measures]:
            if isinstance(metric_name, str) and metric_name not in merged_metrics:
                merged_metrics.append(metric_name)
        return merged_metrics

    def _apply_discovered_measures(
        self,
        state: dict[str, Any],
        evaluator: BaseEvaluator,
        discovered_spec: dict[str, Any],
    ) -> None:
        """Update evaluator metrics from discovered measures."""
        discovered_measures = discovered_spec.get("measures")
        if not isinstance(discovered_measures, list):
            return
        if not (
            hasattr(evaluator, "metrics")
            and isinstance(getattr(evaluator, "metrics", None), list)
        ):
            return

        state["evaluator_metrics"] = list(evaluator.metrics)
        merged_metrics = self._merge_discovered_metrics(
            self.objectives, discovered_measures
        )
        if merged_metrics:
            evaluator.metrics = merged_metrics

    async def _apply_hybrid_discovery_overrides(
        self,
        evaluator: BaseEvaluator,
        *,
        algorithm: str | None,
        max_trials: int | None,
        evaluation_timeout: float | None,
        effective_config_space: dict[str, Any],
        algorithm_kwargs: dict[str, Any],
    ) -> tuple[str | None, int | None, float | None, dict[str, Any], dict[str, Any]]:
        """Apply hybrid config-space discovery data to runtime settings."""
        from traigent.hybrid.discovery import merge_config_spaces

        state: dict[str, Any] = {}

        discover = getattr(evaluator, "discover_config_space", None)
        if not callable(discover):
            return (
                algorithm,
                max_trials,
                evaluation_timeout,
                effective_config_space,
                state,
            )

        discovered_config_space = await discover()
        if not discovered_config_space:
            raise ValueError(
                "Hybrid API config-space discovery returned no tunables. "
                "Verify GET /traigent/v1/config-space."
            )

        effective_config_space = merge_config_spaces(
            discovered_config_space,
            effective_config_space if effective_config_space else None,
        )

        discovered_spec = getattr(evaluator, "optimization_spec", None) or {}
        if not isinstance(discovered_spec, dict):
            return (
                algorithm,
                max_trials,
                evaluation_timeout,
                effective_config_space,
                state,
            )

        self._apply_discovered_objective_schema(state, discovered_spec)
        self._apply_discovered_constraints(state, discovered_spec)
        self._apply_discovered_default_config(state, discovered_spec)
        algorithm, max_trials, evaluation_timeout = (
            self._apply_discovered_runtime_overrides(
                algorithm,
                max_trials,
                evaluation_timeout,
                algorithm_kwargs,
                discovered_spec,
            )
        )
        self._apply_discovered_promotion_policy(state, discovered_spec)
        self._apply_discovered_measures(state, evaluator, discovered_spec)

        return (
            algorithm,
            max_trials,
            evaluation_timeout,
            effective_config_space,
            state,
        )

    def _restore_hybrid_discovery_state(
        self,
        state: dict[str, Any] | None,
        evaluator: BaseEvaluator | None = None,
    ) -> None:
        """Restore state mutated by hybrid discovery application."""
        if not state:
            return
        if "constraints" in state:
            self.constraints = state["constraints"]
        if "default_config" in state:
            self.default_config = state["default_config"]
        if "objective_schema" in state:
            self.objective_schema = state["objective_schema"]
        if "promotion_gate" in state:
            self.promotion_gate = state["promotion_gate"]
        if (
            evaluator is not None
            and "evaluator_metrics" in state
            and hasattr(evaluator, "metrics")
        ):
            evaluator.metrics = state["evaluator_metrics"]

    @staticmethod
    def _resolve_runtime_strategy_argument(
        *,
        strategy_params: Mapping[str, Any] | None,
        algorithm: str | None,
    ) -> str | None:
        """Refuse the retired ``strategy_params`` and normalise ``algorithm``.

        ``algorithm`` gets the decorator's normalisation (case and spacing; an
        empty name becomes ``"auto"``) unless it is a name registered verbatim.
        ``strategy`` is no longer a parameter; see ``_REMOVED_ALIAS_MESSAGES``.
        """
        if strategy_params is not None:
            raise TypeError(
                "strategy_params is no longer supported; use algorithm or objectives."
            )
        if algorithm is None:
            return None
        # Same strip/lower normalisation as the decorator path, so 'RANDOM' and
        # ' random ' resolve identically at decoration and at call time. A name
        # a user registered verbatim is kept as-is; unknown names still reach the
        # registry, which lists the available optimizers.
        from traigent.optimizers.registry import list_optimizers

        if algorithm in list_optimizers():
            return algorithm
        return str(normalize_algorithm_name(algorithm))

    async def optimize(
        self,
        algorithm: str | None = None,
        max_trials: int | None = None,
        timeout: float | None = None,
        save_to: str | None = None,
        custom_evaluator: Callable[..., Any] | None = None,
        surrogate_evaluator: Callable[..., Any] | None = None,
        surrogate_evaluator_name: str | None = None,
        callbacks: list[Callable[..., Any]] | None = None,
        configuration_space: dict[str, Any] | None = None,
        objectives: ObjectiveSchema | Sequence[str] | None = None,
        tvl_spec: str | Path | None = None,
        tvl: TVLOptions | dict[str, Any] | None = None,
        strategy_params: Mapping[str, Any] | None = None,
        progress_bar: bool | None = None,
        budget: ExecutionBudget | None = None,
        apply: bool = True,
        resume_from: OptimizationResult | str | os.PathLike[str] | None = None,
        allow_unverified_resume: bool = False,
        eval_dataset: (
            str | list[str | dict[str, Any] | EvaluationExample] | Dataset | None
        ) = None,
        seed_configs: Sequence[Mapping[str, Any]] | None = None,
        **algorithm_kwargs: Any,
    ) -> OptimizationResult:
        """Run optimization on the function.

        Args:
            algorithm: Optimization algorithm to use. If None, uses the
                algorithm specified in the decorator (self.algorithm).
            max_trials: Maximum number of trials
            timeout: Maximum optimization time in seconds
            save_to: Path to save results
            custom_evaluator: Custom evaluation function that takes (func, config, input_data)
                            and returns metrics dict. If provided, overrides default evaluation.
            surrogate_evaluator: Optional cheap pre-screen scorer over captured
                outputs. When provided, overrides any decorator-level surrogate
                (same runtime-over-decorator precedence as ``custom_evaluator``).
            surrogate_evaluator_name: Optional explicit id for the surrogate
                descriptor's ``evaluator_id``. Overrides a decorator-level name;
                when omitted the id is derived from the callable.
            callbacks: List of callback objects for progress tracking
            configuration_space: Override configuration space for this optimization run.
                                Takes precedence over decorator configuration_space.
            objectives: Optional override objectives (list of names or ObjectiveSchema)
            tvl_spec: Optional TVL spec path to load at runtime.
            tvl: Structured TVL options (dict or TVLOptions) for runtime overrides.
            strategy_params: Retained only for signature compatibility; a non-``None``
                value raises ``TypeError``.
            progress_bar: Controls the live progress bar during optimization.
                ``True`` forces a progress bar even in non-interactive mode,
                ``False`` suppresses it, ``None`` (default) auto-enables in
                interactive terminals (``sys.stdin.isatty()``).
            budget: Optional **experimental** shared cumulative ``ExecutionBudget``
                (issue #1980). Pass the *same* instance to several ``optimize()``
                calls (e.g. baseline -> search -> holdout) to cap the *total*
                cost / examples / wall-clock across all of them; per-operation
                limits still apply alongside the shared cap. A first batch of
                spend can exceed the remaining budget, and the deadline allows
                the watchdog grace for a hung trial. Examples are counted when a run
                reports an example count (a result without one can debit zero),
                and overlapping calls are not guaranteed to hold the cap.
                The recorded spend is a lower bound when cost is unobservable (see ``ExecutionBudget`` docs). ``None``
                (default) leaves behavior unchanged.
            apply: ``True`` (default, the only supported value right now)
                makes this an *advancing* run: when it finishes, its winner is
                applied to this wrapper (``apply_best_config``) and the run is
                recorded in the wrapper's results history. Only one advancing
                run per wrapper may be in flight; a second one raises
                :class:`~traigent.utils.exceptions.OverlappingOptimizationError`.
                ``False`` (*candidate* runs, which return a result without
                applying it) is temporarily unavailable; see ``Raises`` below.
            resume_from: Resume a **local** run from a prior result (#1697): an
                ``OptimizationResult``, or the name/path of a result saved with
                ``PersistenceManager.save_result`` (the sha256 integrity manifest
                is verified; a corrupted or tampered result raises
                ``ValueError``). Prior trials are reused only if the dataset,
                scorer, agent and configuration-space fingerprints all match and
                the trial completed with a measured or properly-unknown cost;
                unfinished trials are never reused or retried. Reused trials
                count toward ``max_trials`` and the result; their cost is
                reported but not charged to this run's cost limit. Cloud and
                hybrid runs raise ``ValueError``.
            allow_unverified_resume: UNSAFE. By default a saved result passed to
                ``resume_from`` must have a verifying integrity manifest; set
                ``True`` to resume from a legacy result without one (its trials
                are then trusted unverified). Ignored for in-memory results.
            eval_dataset: Evaluate on this dataset for this call only; the
                decorator's dataset is used when omitted. Loaded and validated the
                same way as the decorator's ``eval_dataset``. Not forwarded to
                ``algorithm_kwargs``. With ``resume_from``, prior trials are reused
                only when their dataset fingerprint matches this dataset.
            seed_configs: Known-good starting configurations (issue #1665),
                e.g. ``[{"model": "m1", "top_k": 15}]``. Each seed is run as a
                trial before the optimizer suggests anything, in the order
                given (after the decorator's ``default_config`` baseline, if
                any), so with no ``default_config`` trial 1 is the first seed.
                Seeds count toward ``max_trials`` and are recorded and
                submitted like any other trial. Local optimizers (grid,
                random) never re-propose a seed; for backend-guided
                algorithms such as ``bayesian`` the seeds are evaluated first
                but are not guaranteed to inform the remote surrogate.
                A seed already seen under a ``cache_policy`` that filters
                repeats is skipped, and the run continues. Every seed must name each declared parameter and hold
                an in-space value; unknown keys, out-of-space values and
                duplicates raise ``ValueError`` (the message names the seed's
                position and the declared parameter names, never the supplied
                values). To warm-start from a previous run's trials, see
                ``resume_from``.
            **algorithm_kwargs: Additional algorithm-specific parameters.
                For grid search (algorithm="grid"):
                    - parameter_order: dict[str, int | float] controlling iteration order.
                      Lower values = varies slowest, higher values = varies fastest.
                      Alias: ``order``.
                      Example: ``parameter_order={"model": 0, "temperature": 1}``

        Returns:
            OptimizationResult with trial results and best configuration

        Raises:
            OptimizationError: If optimization fails
            OverlappingOptimizationError: If ``apply=True`` and another
                advancing run is already in flight on this wrapper.
            ConfigurationError: If ``apply=False``. Candidate runs are
                temporarily unavailable pending a redesign of their config
                isolation under concurrent config changes; use ``apply=True``
                (the default).
        """
        if not apply:
            raise ConfigurationError(_APPLY_FALSE_WITHDRAWN_MESSAGE)
        algorithm_kwargs = _without_none_removed_aliases(algorithm_kwargs)
        run_kwargs: dict[str, Any] = {
            "algorithm": algorithm,
            "max_trials": max_trials,
            "timeout": timeout,
            "save_to": save_to,
            "custom_evaluator": custom_evaluator,
            "surrogate_evaluator": surrogate_evaluator,
            "surrogate_evaluator_name": surrogate_evaluator_name,
            "callbacks": callbacks,
            "configuration_space": configuration_space,
            "objectives": objectives,
            "tvl_spec": tvl_spec,
            "tvl": tvl,
            "strategy_params": strategy_params,
            "progress_bar": progress_bar,
            "budget": budget,
            "resume_from": resume_from,
            "allow_unverified_resume": allow_unverified_resume,
            "eval_dataset": eval_dataset,
            "seed_configs": seed_configs,
            "algorithm_kwargs": algorithm_kwargs,
        }
        from traigent.utils.cost_calculator import cost_run_scope

        self._begin_advancing_run()
        try:
            with cost_run_scope():
                return await self._optimize_run(**run_kwargs)
        finally:
            self._end_advancing_run()

    def _assert_seamless_injectable(self, configuration_space: Any) -> None:
        injection_mode_name = getattr(self.injection_mode, "value", self.injection_mode)
        if injection_mode_name == "seamless" and isinstance(
            self._provider, SeamlessParameterProvider
        ):
            sample_config = self._representative_seamless_config(configuration_space)
            if sample_config:
                self._provider.assert_injectable(self.func, sample_config)

    def _refuse_exclusive_framework_names(self, configuration_space: Any) -> None:
        """Refuse tuned names that overwrite each other, before the first trial."""
        if not (self.auto_override_frameworks and self.framework_targets):
            return
        from traigent.integrations.framework_override import (
            refuse_exclusive_parameter_names,
        )

        refuse_exclusive_parameter_names(
            self.framework_targets, configuration_space or {}
        )

    def _snapshot_run_options(self, **resolved: Any) -> dict[str, Any]:
        """The options this run uses, ``None`` where unused. Stored locally only."""
        mode = getattr(self.injection_mode, "value", self.injection_mode)
        options: dict[str, Any] = {
            name: getattr(self, name, None) or None
            for name in (
                "agent_measures",
                "agent_prefixes",
                "agents",
                "auto_override_frameworks",
                "constraints",
                "default_config",
                "effectuation",
                "framework_targets",
                "global_measures",
                "safety_constraints",
                "winner_stability_reps",
            )
        }
        for name in (
            "config_param",
            "example_timeout",
            "max_examples",
            "promotion_gate",
            "smart_pruning",
            "task_type",
            "warm_start_from",
        ):
            options[name] = getattr(self, name, None)
        options["injection_mode"] = None if mode == "context" else mode
        options.update(resolved)
        options["callbacks"] = _has_user_callbacks(options.get("callbacks")) or None
        return options

    def _asks_for_privacy(self) -> bool:
        return bool(
            getattr(self, "privacy_enabled", False)
            or getattr(self, "_privacy_requested", False)
        )

    def _snapshot_vetoed(self) -> bool:
        """Privacy asked for above an inherited store: that store is not used."""
        return bool(
            getattr(self, "_snapshot_store_inherited", False)
            and (self._snapshot_inherited_veto or self._asks_for_privacy())
        )

    def _new_snapshot_run(self) -> Any:
        store = getattr(self, "snapshot_store", None)
        if store is False:
            return None
        if self._snapshot_vetoed():
            if getattr(self, "snapshot_certificate", False):
                logger.warning(  # no-echo-ok: a constant text
                    "Privacy mode: the inherited snapshot store is not used, so "
                    "this run makes no certificate evidence."
                )
            return None
        if getattr(self, "snapshot_certificate", False):
            if store is None:  # certificate mode needs a store that was given
                return None
            from traigent.certification.snapshot_binding import SnapshotRun

            return SnapshotRun(store, self.snapshot_uncommitted_files)
        if store is None:
            # Privacy mode keeps content off the disk unless a store is given.
            if self._asks_for_privacy() or not default_snapshots_enabled():
                return None
            from traigent.snapshot.run_capture import default_snapshot_run

            return default_snapshot_run(
                getattr(self, "local_storage_path", None),
                self.snapshot_uncommitted_files,
            )
        from traigent.snapshot.run_capture import PlainSnapshotRun

        return PlainSnapshotRun(store, self.snapshot_uncommitted_files)

    async def _optimize_run(
        self,
        *,
        algorithm: str | None,
        max_trials: int | None,
        timeout: float | None,
        save_to: str | None,
        custom_evaluator: Callable[..., Any] | None,
        surrogate_evaluator: Callable[..., Any] | None,
        surrogate_evaluator_name: str | None,
        callbacks: list[Callable[..., Any]] | None,
        configuration_space: dict[str, Any] | None,
        objectives: ObjectiveSchema | Sequence[str] | None,
        tvl_spec: str | Path | None,
        tvl: TVLOptions | dict[str, Any] | None,
        strategy_params: Mapping[str, Any] | None,
        progress_bar: bool | None,
        budget: ExecutionBudget | None,
        resume_from: OptimizationResult | str | os.PathLike[str] | None = None,
        allow_unverified_resume: bool = False,
        eval_dataset: Any = None,
        seed_configs: Sequence[Mapping[str, Any]] | None = None,
        algorithm_kwargs: dict[str, Any],
    ) -> OptimizationResult:
        """Body of :meth:`optimize` for one advancing run."""
        # #3195: fail before the first trial, not after the last one, and before
        # any per-call state (objective schema, TVL options) is installed.
        _preflight_save_to(
            save_to if save_to is not None else getattr(self, "save_to", None)
        )
        logger.info(f"Starting optimization of {self.func.__name__}")
        # Per-call overrides: fail at the call with the field named, before cost
        # estimation can turn a NaN into an unrelated cost error.
        max_trials = validate_max_trials_value(max_trials)
        validate_timeout_value(timeout)
        _emit_cost_warning_once()
        # Per-call dataset (#2541): resolved before any run state changes, so a bad
        # dataset fails the same way it does at decoration time.
        per_call_dataset = (
            None if eval_dataset is None else self._dataset_for_call(eval_dataset)
        )

        # A retired preset name keeps its own message, ahead of strategy_params.
        _reject_removed_strategy_preset(algorithm_kwargs.get("strategy"))
        algorithm = self._resolve_runtime_strategy_argument(
            strategy_params=strategy_params,
            algorithm=algorithm,
        )
        algorithm_kwargs = self._prepare_algorithm_kwargs(algorithm_kwargs)
        objectives, legacy_objectives = self._validate_objectives_input(
            objectives, algorithm_kwargs
        )

        # Process TVL options
        algorithm, max_trials, timeout, configuration_space, objectives, tvl_state = (
            self._process_tvl_options(
                tvl_spec,
                tvl,
                algorithm_kwargs,
                algorithm,
                max_trials,
                timeout,
                configuration_space,
                objectives,
            )
        )

        # Normalize configuration_space to handle Range/IntRange/LogRange/Choices objects
        if configuration_space is not None:
            from traigent.api.parameter_ranges import normalize_configuration_space

            configuration_space, _ = normalize_configuration_space(configuration_space)

        # Issue #2298 direction 1: for seamless injection, fail closed ONCE,
        # before the first trial. A structural probe (AST compile + parameter
        # name match; never runs the body) aborts the run with zero trials when
        # nothing in a representative config could be injected, instead of
        # every trial recording FAILED and the run completing with
        # `best_config: None`. It runs here, not at decoration, so a decorated
        # function that is only ever called directly is unaffected; the
        # per-call checks in providers.py remain as defence in depth.
        self._assert_seamless_injectable(configuration_space)
        self._refuse_exclusive_framework_names(
            self.configuration_space
            if configuration_space is None
            else configuration_space
        )

        original_schema = self.objective_schema
        runtime_objective_input = (
            objectives if objectives is not None else legacy_objectives
        )
        try:
            runtime_schema = normalize_objectives(runtime_objective_input)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

        if runtime_schema is not None:
            self.objective_schema = runtime_schema

        timeout = timeout if timeout is not None else getattr(self, "timeout", None)
        save_to = save_to if save_to is not None else getattr(self, "save_to", None)
        # Per-call resolved mode, not the stale construction-time
        # self.execution_mode -- see _resolve_runtime_execution_mode (#2352).
        callbacks = _resolve_callbacks(
            callbacks,
            getattr(self, "callbacks", None),
            progress_bar,
            execution_mode=self._resolve_runtime_execution_mode(algorithm).value,
        )

        snapshot_run = self._new_snapshot_run()
        try:
            validate_objectives(self.objectives)
            validate_metric_names(self.objectives, self.metric_functions)
            # When cost is an objective, a model with no price must not be
            # recorded as free: the optimizer would rank it cheapest. Make
            # runtime cost accounting strict for this run unless the user set
            # TRAIGENT_STRICT_COST_ACCOUNTING explicitly (``false`` opts out).
            with (
                offline_run_scope(
                    is_offline_requested(getattr(self, "execution_policy", None))
                ),
                strict_cost_accounting_run_default(
                    _objectives_include_cost(self.objectives)
                ),
            ):
                strict_origin = strict_cost_accounting_origin()
                strict_effective = is_strict_cost_accounting()
                result = await self._execute_optimization(
                    algorithm=algorithm,
                    max_trials=max_trials,
                    timeout=timeout,
                    save_to=save_to,
                    custom_evaluator=custom_evaluator,
                    surrogate_evaluator=surrogate_evaluator,
                    surrogate_evaluator_name=surrogate_evaluator_name,
                    callbacks=callbacks,
                    configuration_space=configuration_space,
                    algorithm_kwargs=algorithm_kwargs,
                    execution_budget=budget,
                    resume_source=self._load_resume_source_for_local_run(
                        resume_from, algorithm, allow_unverified_resume
                    ),
                    call_dataset=per_call_dataset,
                    seed_configs=seed_configs,
                    **({} if snapshot_run is None else {"snapshot_run": snapshot_run}),
                )
                # Inside the run scope: a cost objective that measured no
                # usage at all recorded $0 everywhere, which is an absent
                # measurement, not a cheap run.
                _guard_cost_objective_without_usage(result, self.objectives)
                _warn_cost_objective_partial_coverage(result, self.objectives)
            _record_pricing_provenance(
                result, strict_effective=strict_effective, strict_origin=strict_origin
            )
            if snapshot_run is not None:
                # S1 from the terminal result on every completion path (local,
                # cloud, offline); a plain snapshot captured it before finalize
                # and only attaches it here. Only certificate mode raises here: its
                # SnapshotBindingError carries the finished result and is an
                # OptimizationError, so it is never re-wrapped.
                snapshot_run.capture_s1(result)
        finally:
            if runtime_schema is not None:
                self.objective_schema = original_schema
            self._restore_tvl_state(tvl_state)

        return result

    def optimize_sync(
        self,
        algorithm: str | None = None,
        max_trials: int | None = None,
        timeout: float | None = None,
        save_to: str | None = None,
        custom_evaluator: Callable[..., Any] | None = None,
        surrogate_evaluator: Callable[..., Any] | None = None,
        surrogate_evaluator_name: str | None = None,
        callbacks: list[Callable[..., Any]] | None = None,
        configuration_space: dict[str, Any] | None = None,
        objectives: ObjectiveSchema | Sequence[str] | None = None,
        tvl_spec: str | Path | None = None,
        tvl: TVLOptions | dict[str, Any] | None = None,
        strategy_params: Mapping[str, Any] | None = None,
        progress_bar: bool | None = None,
        budget: ExecutionBudget | None = None,
        apply: bool = True,
        resume_from: OptimizationResult | str | os.PathLike[str] | None = None,
        allow_unverified_resume: bool = False,
        eval_dataset: (
            str | list[str | dict[str, Any] | EvaluationExample] | Dataset | None
        ) = None,
        seed_configs: Sequence[Mapping[str, Any]] | None = None,
        **algorithm_kwargs: Any,
    ) -> OptimizationResult:
        """Run optimization synchronously (convenience wrapper).

        This is a synchronous wrapper around optimize() for users who don't need
        async functionality. It handles the event loop creation internally.

        For async code, use the async optimize() method directly:
            result = await func.optimize(...)

        Args:
            algorithm: Optimization algorithm to use
            max_trials: Maximum number of trials
            timeout: Maximum optimization time in seconds
            save_to: Path to save results
            custom_evaluator: Custom evaluation function
            callbacks: List of callback objects for progress tracking
            configuration_space: Override configuration space
            objectives: Optional override objectives
            tvl_spec: Optional TVL spec path
            tvl: Structured TVL options
            strategy_params: Retained only for signature compatibility; a non-``None``
                value raises ``TypeError``.
            progress_bar: ``True`` to force, ``False`` to suppress, ``None``
                (default) auto-enables in interactive terminals.
            apply: ``True`` (default, the only supported value right now)
                applies the winner to this wrapper. See :meth:`optimize`.
            resume_from: Resume a local run from a prior result; see
                :meth:`optimize`.
            allow_unverified_resume: Unsafe opt-in; see :meth:`optimize`.
            seed_configs: Starting configurations evaluated first; see
                :meth:`optimize`.
            **algorithm_kwargs: Additional algorithm parameters

        Returns:
            OptimizationResult with trial results and best configuration

        Raises:
            ConfigurationError: If ``apply=False``. Checked here, before any
                event loop, coroutine or thread is created -- not deferred to
                the underlying :meth:`optimize` call.

        Example:
            # Simple synchronous usage (no asyncio.run needed)
            result = my_function.optimize_sync(max_trials=10)
            print(result.best_config)

            # Equivalent async usage
            result = asyncio.run(my_function.optimize(max_trials=10))
        """
        if not apply:
            raise ConfigurationError(_APPLY_FALSE_WITHDRAWN_MESSAGE)
        algorithm_kwargs = _without_none_removed_aliases(algorithm_kwargs)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        coro = self.optimize(
            algorithm=algorithm,
            max_trials=max_trials,
            timeout=timeout,
            save_to=save_to,
            custom_evaluator=custom_evaluator,
            surrogate_evaluator=surrogate_evaluator,
            surrogate_evaluator_name=surrogate_evaluator_name,
            callbacks=callbacks,
            configuration_space=configuration_space,
            objectives=objectives,
            tvl_spec=tvl_spec,
            tvl=tvl,
            strategy_params=strategy_params,
            progress_bar=progress_bar,
            budget=budget,
            apply=apply,
            resume_from=resume_from,
            allow_unverified_resume=allow_unverified_resume,
            eval_dataset=eval_dataset,
            seed_configs=seed_configs,
            **algorithm_kwargs,
        )

        if loop is not None and loop.is_running():
            # Already in an async context - can't use asyncio.run
            # Create a new thread to run the coroutine
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(asyncio.run, coro)
                return future.result()
        else:
            # No event loop running - safe to use asyncio.run
            return asyncio.run(coro)

    # ------------------------------------------------------------------
    # compare(): fixed configs as ONE experiment (issue #1952)
    # ------------------------------------------------------------------

    @property
    def comparison_history(self) -> list[Any]:
        """``ComparisonResult`` objects recorded by :meth:`compare`, oldest first."""
        return list(self.__dict__.get("_comparison_history", []))

    def compare(
        self,
        configs: Sequence[Mapping[str, Any]],
        *,
        eval_dataset: Any = None,
        repeats: int = 1,
        budget: ExecutionBudget | None = None,
    ) -> Any:
        """Evaluate fixed configurations head-to-head and record ONE experiment.

        Local fixed-config evaluation, no search. Each config is evaluated
        ``repeats`` times on the SAME example list through the evaluator that
        ``optimize()`` builds and its trial lifecycle, inside one hold of this
        wrapper's exclusive slot. Cost, CI-approval, timeout,
        ``max_total_examples`` and shared-``ExecutionBudget`` controls apply as
        in ``optimize()``, over the whole comparison: a pre-run estimate for
        configs x repeats x examples, one cumulative cost enforcer, and a
        graceful partial result (``stop_reason``) when a limit is reached;
        strict-cost and unknown-cost policy errors propagate. There is no
        backend session, trial submission or ``save_to`` persistence; the
        comparison is recorded only in the returned object and
        ``comparison_history``. This is not a no-network guarantee: the
        function's own LLM calls, or a configured hybrid API evaluator, still
        reach their providers. Mirrors :meth:`optimize_sync`; use
        :meth:`compare_async` from async code.

        Args:
            configs: Fully specified configs; each must name every declared
                parameter with a value inside the declared configuration space
                (``ValueError`` otherwise; messages never echo values).
            eval_dataset: Optional dataset (Dataset, JSONL path, paths, or
                inline examples) used for this comparison only, e.g. a held-out
                set. Unlike ``optimize()`` (which rejects a call-time
                ``eval_dataset``) it is honored here, never ignored. Default:
                the decorated dataset. ``result.holdout`` records whether the
                data is disjoint from the decorated (tuning) dataset.
            repeats: Evaluations per config (default 1); the result carries the
                per-config mean and spread across repeats.
            budget: Optional shared ``ExecutionBudget`` (as for ``optimize()``)
                admitting and debiting every repeat.

        Returns:
            ``traigent.core.comparison.ComparisonResult``. Per-config cost is
            ``None`` plus ``cost_lower_bound`` when any repeat's cost could not
            be measured, never ``0.0``. The wrapper's applied config and
            optimization history are left unchanged.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        coro = self.compare_async(
            configs, eval_dataset=eval_dataset, repeats=repeats, budget=budget
        )
        if loop is not None and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                return executor.submit(asyncio.run, coro).result()
        return asyncio.run(coro)

    async def compare_async(
        self,
        configs: Sequence[Mapping[str, Any]],
        *,
        eval_dataset: Any = None,
        repeats: int = 1,
        budget: ExecutionBudget | None = None,
    ) -> Any:
        """Async form of :meth:`compare`."""
        from traigent.api.parameter_ranges import normalize_configuration_space
        from traigent.core import comparison as cmp

        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("compare() requires repeats to be an integer >= 1.")
        space, _ = normalize_configuration_space(self.configuration_space or {})
        fixed = cmp.validate_comparison_configs(configs, space)
        result = await self._run_fixed_comparison(
            fixed,
            space,
            resolve_dataset=lambda: self._unreserved_comparison_dataset(eval_dataset),
            repeats=repeats,
            budget=budget,
        )
        self.__dict__.setdefault("_comparison_history", []).append(result)
        return result

    def _unreserved_comparison_dataset(
        self, eval_dataset: Any
    ) -> tuple[Dataset, int, Any, int | None, bool]:
        """``compare``'s dataset, refused when it holds reserved holdout rows."""
        resolved = self._resolve_comparison_dataset(eval_dataset)
        refuse_held_out(resolved[0], declared_split_allowed=True)
        return resolved

    async def _evaluate_on_holdout(
        self,
        configs: Sequence[dict[str, Any]],
        dataset: Dataset,
        *,
        before_dispatch: Callable[[], None],
    ) -> Any:
        """``score_holdout``'s evaluation: every row, no search, no history."""
        from traigent.api.parameter_ranges import normalize_configuration_space

        # A baseline may lie outside the searched space, so configs are not
        # validated against it.
        space, _ = normalize_configuration_space(
            self.configuration_space
            or {name: [value] for name, value in configs[0].items()}
        )
        size = len(dataset.examples)
        return await self._run_fixed_comparison(
            list(configs),
            space,
            resolve_dataset=lambda: (dataset, size, None, None, True),
            repeats=1,
            budget=None,
            before_dispatch=before_dispatch,
        )

    async def _run_fixed_comparison(
        self,
        fixed: list[dict[str, Any]],
        space: dict[str, Any],
        *,
        resolve_dataset: Callable[[], tuple[Dataset, int, Any, int | None, bool]],
        repeats: int,
        budget: ExecutionBudget | None,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Any:
        """Evaluate fixed configs on one dataset (the body of ``compare``)."""
        from traigent.config.context import ConfigurationSpaceContext
        from traigent.core import comparison as cmp
        from traigent.utils.cost_calculator import (
            cost_run_scope,
            reset_captured_usage,
            reset_unpriced_runtime_models,
        )

        primary_metric, orientation, band = self._comparison_primary_objective()
        validate_objectives(self.objectives)
        validate_metric_names(self.objectives, self.metric_functions)
        self._refuse_exclusive_framework_names(space)

        # ONE acquisition of the wrapper's exclusive slot for the whole
        # comparison: nothing else may advance or promote this wrapper while
        # configs are being evaluated, and it is released exactly once.
        self._acquire_exclusive_slot("run")
        evaluator: BaseEvaluator | None = None
        orchestrator: OptimizationOrchestrator | None = None
        try:
            (
                dataset,
                n_source,
                holdout,
                max_total_examples_value,
                samples_include_pruned,
            ) = resolve_dataset()

            # Same policy surface as optimize(): local-only routing for the
            # resolved policy, and the CI approval gate before any evaluation.
            stored_policy = getattr(self, "execution_policy", None)
            if not isinstance(stored_policy, ResolvedExecutionPolicy):
                stored_policy = None
            execution_policy = self._policy_for_runtime_algorithm(stored_policy, "grid")
            result_source = initial_result_source(
                execution_policy,
                external_evaluator=(
                    getattr(self, "external_service_evaluator", None) is not None
                    or self.execution_mode == ExecutionMode.HYBRID_API.value
                ),
            )
            traigent_config = create_traigent_config(
                execution_mode=self.execution_mode,
                local_storage_path=self.local_storage_path,
                minimal_logging=self.minimal_logging,
                privacy_enabled=self._config_privacy_enabled(),
                execution_policy=execution_policy,
                # compare() never opens a backend session or client: no backend
                # construction, hostname resolution or Redis ping. Provider calls
                # and a configured hybrid-API evaluator are unaffected (this flag
                # only gates backend transport).
                no_egress=True,
                result_source=result_source,
            )
            self.traigent_config = traigent_config
            self._check_ci_approval()

            with (
                offline_run_scope(is_offline_requested(execution_policy)),
                strict_cost_accounting_run_default(
                    _objectives_include_cost(self.objectives)
                ),
                ConfigurationSpaceContext(space),
                cost_run_scope(),
            ):
                total_runs = len(fixed) * repeats
                algorithm_kwargs = self._prepare_algorithm_kwargs({})
                evaluator = self._create_effective_evaluator(
                    timeout=None,
                    custom_evaluator=self._resolve_effective_custom_evaluator(None),
                    effective_batch_size=None,
                    effective_thread_workers=None,
                    effective_privacy_enabled=bool(
                        getattr(self, "privacy_enabled", False)
                    ),
                )
                first_cell = {k: [v] for k, v in fixed[0].items()}
                optimizer_kwargs: dict[str, Any] = {"max_trials": total_runs}
                if self.objective_schema is not None:
                    optimizer_kwargs["objective_schema"] = self.objective_schema
                optimizer = get_optimizer(
                    "grid", first_cell, self.objectives, **optimizer_kwargs
                )
                # The orchestrator is used ONLY for its cost / budget / stop /
                # accounting components and trial lifecycle. optimize() is never
                # called: no backend session, no trial submission, no save_to.
                orchestrator = self._build_optimization_orchestrator(
                    optimizer=optimizer,
                    evaluator=evaluator,
                    max_trials=total_runs,
                    max_total_examples_value=max_total_examples_value,
                    timeout=getattr(self, "timeout", None),
                    callbacks=None,
                    traigent_config=traigent_config,
                    effective_parallel_trials=None,
                    samples_include_pruned_value=samples_include_pruned,
                    algorithm_kwargs=algorithm_kwargs,
                    artifact_fingerprint_payload={},
                    requested_algorithm="grid",
                    execution_budget=budget,
                )
                # The number of runs is explicit user sizing (configs x repeats):
                # consent to run them even when cost is unmeasured, as for an
                # explicit max_trials in optimize().
                orchestrator.waive_unknown_cost_trial_cap()

                comparison_id = cmp.new_comparison_id()
                reset_unpriced_runtime_models()
                reset_captured_usage()
                strict_origin = strict_cost_accounting_origin()
                strict_effective = is_strict_cost_accounting()
                orchestrator._start_time = time.time()
                orchestrator._reset_mock_provenance()
                orchestrator._apply_execution_budget()
                # Whole-comparison estimate (configs x repeats x examples)
                # against the cost limit; raises CostLimitExceeded if declined.
                orchestrator._check_multi_config_cost_approval(
                    dataset,
                    [{k: [v] for k, v in cfg.items()} for cfg in fixed],
                    repeats,
                )
                if before_dispatch is not None:
                    before_dispatch()

                (
                    rows,
                    all_runs_ids,
                    all_trials,
                    stop_reason,
                ) = await self._run_comparison_grid(
                    orchestrator,
                    fixed,
                    repeats,
                    total_runs,
                    dataset,
                    comparison_id,
                    primary_metric,
                )

                # Same end-of-run guards as optimize(): a cost objective that
                # measured no usage at all must not read as a cheap run.
                self._apply_comparison_end_guards(all_trials, stop_reason)
            mock_meta = orchestrator._mock_provenance_metadata()
        finally:
            recorder = getattr(orchestrator, "_mock_recorder", None)
            if recorder is not None:
                recorder.deactivate()
            await self._close_comparison_evaluator(evaluator)
            self._release_exclusive_slot()

        first = all_runs_ids[0] if all_runs_ids else ()
        result = cmp.ComparisonResult(
            comparison_id=comparison_id,
            primary_metric=primary_metric,
            orientation=orientation,
            band=band,
            objectives=list(self.objectives),
            repeats=repeats,
            n_examples=len(dataset.examples),
            n_source_examples=n_source,
            max_examples_applied=(
                len(dataset.examples) if n_source > len(dataset.examples) else None
            ),
            example_ids=first,
            same_examples_across_configs=bool(first)
            and all(ids == first for ids in all_runs_ids),
            coverage_complete=bool(all_runs_ids)
            and all(len(set(ids)) == len(dataset.examples) for ids in all_runs_ids),
            holdout=holdout,
            configs=rows,
            stop_reason=stop_reason,
            n_configs_requested=len(fixed),
            n_runs_completed=len(all_trials),
            n_runs_requested=total_runs,
            mock_llm_run=bool(mock_meta.get("mock_llm_run", False)),
            mock_llm_mixed=bool(mock_meta.get("mock_llm_mixed", False)),
            strict_cost_accounting=bool(strict_effective),
            strict_cost_accounting_origin=strict_origin,
        )
        return result

    def _resolve_comparison_dataset(
        self, eval_dataset: Any
    ) -> tuple[Dataset, int, Any, int | None, bool]:
        """Resolve and cap the comparison dataset; also build the holdout check."""
        from traigent.core import comparison as cmp

        tuning_full = self._load_dataset()
        tuning_dataset, max_total_examples_value, samples_include_pruned = (
            self._capped_comparison_dataset(tuning_full)
        )
        if eval_dataset is None:
            source_dataset = tuning_full
            dataset = tuning_dataset
        else:
            source_dataset = self._dataset_from_source(eval_dataset)
            dataset = self._capped_comparison_dataset(source_dataset)[0]
        n_source = len(source_dataset.examples)
        if not dataset.examples:
            raise ValueError("compare() requires a non-empty evaluation dataset.")
        holdout = cmp.build_holdout_check(
            [cmp.example_fingerprint(e) for e in dataset.examples],
            [cmp.example_fingerprint(e) for e in tuning_dataset.examples],
            eval_dataset_supplied=eval_dataset is not None,
        )
        if holdout.holdout_valid is False and eval_dataset is not None:
            logger.warning("compare(): %s", holdout.note)
        return (
            dataset,
            n_source,
            holdout,
            max_total_examples_value,
            samples_include_pruned,
        )

    async def _run_comparison_grid(
        self,
        orchestrator: OptimizationOrchestrator,
        fixed: Sequence[dict[str, Any]],
        repeats: int,
        total_runs: int,
        dataset: Dataset,
        comparison_id: str,
        primary_metric: str,
    ) -> tuple[list[Any], list[tuple[str, ...]], list[Any], str | None]:
        """Run every config ``repeats`` times; return (rows, run ids, trials, stop)."""
        from traigent.core import comparison as cmp

        rows: list[Any] = []
        all_runs_ids: list[tuple[str, ...]] = []
        all_trials: list[Any] = []
        stop_reason: str | None = None
        for ci, config in enumerate(fixed):
            one_cell = {k: [v] for k, v in config.items()}
            self._preflight_model_cost_coverage(one_cell)
            trial_func = self._trial_callable_for_config_space(one_cell)
            runs: list[Any] = []
            run_ids: list[tuple[str, ...]] = []
            for rep in range(repeats):
                stop_reason = self._comparison_stop_reason(
                    orchestrator, total_runs - len(orchestrator._trials)
                )
                if stop_reason is not None:
                    break
                trial = await self._run_compare_trial(
                    orchestrator,
                    trial_func,
                    config,
                    dataset,
                    trial_number=len(orchestrator._trials),
                    trial_id=f"{comparison_id}_c{ci}_r{rep}",
                )
                if trial is None:
                    stop_reason = orchestrator._stop_reason or "cost_limit"
                    break
                orchestrator._trials.append(trial)
                all_trials.append(trial)
                runs.append(self._single_trial_result(trial))
                run_ids.append(self._trial_example_ids(trial))
            if runs:
                all_runs_ids.extend(run_ids)
                rows.append(
                    cmp.aggregate_config(config, runs, primary_metric, run_ids[0])
                )
            if stop_reason is not None:
                break
        return rows, all_runs_ids, all_trials, stop_reason

    def _apply_comparison_end_guards(
        self, all_trials: list[Any], stop_reason: str | None
    ) -> None:
        """Same end-of-run guards as optimize(): unmeasured cost is not cheap."""
        if not all_trials:
            return
        guard_view = self._single_trial_result(all_trials[0])
        guard_view.trials = list(all_trials)
        if stop_reason == "no_usage_captured":
            guard_view.stop_reason = "no_usage_captured"
        _guard_cost_objective_without_usage(guard_view, self.objectives)
        _warn_cost_objective_partial_coverage(guard_view, self.objectives)

    @staticmethod
    async def _close_comparison_evaluator(evaluator: BaseEvaluator | None) -> None:
        """Best-effort close of the comparison evaluator (sync or async)."""
        if evaluator is None:
            return
        close = getattr(evaluator, "close", None)
        if not callable(close):
            return
        try:
            maybe = close()
            if inspect.isawaitable(maybe):
                await maybe
        except Exception:  # pragma: no cover - best effort
            logger.debug("compare(): evaluator close failed", exc_info=True)

    def _comparison_stop_reason(
        self, orchestrator: OptimizationOrchestrator, remaining_runs: int
    ) -> str | None:
        """Pre-run admission: shared budget, stop conditions, timeout."""
        reason = orchestrator._execution_budget_prebatch_reason(float(remaining_runs))
        if reason is not None:
            return str(reason)
        triggered, why = orchestrator._stop_condition_manager.should_stop(
            orchestrator._trials
        )
        if triggered:
            mapped = {"max_samples": "max_samples_reached"}
            return mapped.get(why or "", why or "condition")
        timeout = orchestrator.timeout
        start = orchestrator._start_time
        if timeout and start and time.time() - start >= timeout:
            return "timeout"
        return None

    @staticmethod
    async def _account_untracked_compare_attempt(
        orchestrator: OptimizationOrchestrator,
        permit: Any,
        trial_id: str,
        *,
        only_if: bool = True,
    ) -> None:
        """Debit a dispatched attempt that produced no result (shielded task).

        ``only_if`` is False for an attempt that never reached the evaluator,
        which spent nothing and so is not debited.
        """
        if not only_if:
            return
        await asyncio.shield(
            asyncio.create_task(
                orchestrator._account_winner_stability_rerun_attempt(
                    rerun_trial=None,
                    rerun_dispatched=True,
                    permit=permit,
                    trial_id=trial_id,
                )
            )
        )

    @staticmethod
    def _release_compare_permit(
        orchestrator: OptimizationOrchestrator, permit: Any
    ) -> None:
        """Release a still-active cost permit."""
        if (
            permit is not None
            and permit.active
            and orchestrator.cost_enforcer is not None
        ):
            orchestrator.cost_enforcer.release_permit(permit)

    async def _account_orphaned_compare_attempt(
        self,
        orchestrator: OptimizationOrchestrator,
        original: BaseException,
        permit: Any,
        trial_id: str,
    ) -> None:
        """Debit a dispatched attempt that failed without a result.

        Records an untracked attempt so the ledgers carry a lower bound rather
        than a fabricated zero. Policy errors from the accounting surface,
        chained to the original failure so neither is lost; other accounting
        failures never mask the real error.
        """
        try:
            await self._account_untracked_compare_attempt(
                orchestrator, permit, trial_id
            )
        except (CostTrackingRequiredError, CostLimitExceeded) as policy_exc:
            raise policy_exc from original
        except Exception:  # pragma: no cover - never mask the real error
            logger.warning("compare(): could not account an attempt")

    async def _run_compare_trial(
        self,
        orchestrator: OptimizationOrchestrator,
        trial_func: Callable[..., Any],
        config: dict[str, Any],
        dataset: Dataset,
        *,
        trial_number: int,
        trial_id: str,
    ) -> Any:
        """One evaluation through the orchestrator's permit/lifecycle/accounting.

        Mirrors the winner-stability rerun sequence: acquire a cost permit,
        run the trial through ``TrialLifecycle`` (same evaluator, capture and
        honest-cost flags), then account the spend (cost enforcer, shared
        budget, example ledger) -- failed attempts included. Policy errors
        (strict cost, unknown cost under a cap) propagate and stop the
        comparison. Returns ``None`` when the cost limit denied the permit.
        """
        permit = None
        trial = None
        dispatched = False
        # Set BEFORE the untracked-attempt accounting call so an attempt is
        # debited once even if that call raises (strict cost tracking).
        accounted = False

        def mark_dispatched() -> None:
            nonlocal dispatched
            dispatched = True

        try:
            if orchestrator.cost_enforcer is not None:
                permit = await orchestrator.cost_enforcer.acquire_permit_async()
                if not permit.is_granted:
                    orchestrator._stop_reason = "cost_limit"
                    return None
            timeout = orchestrator.timeout
            coro = orchestrator._trial_lifecycle.run_trial(
                func=trial_func,
                config=copy.deepcopy(config),
                dataset=dataset,
                trial_number=trial_number,
                session_id=None,
                on_evaluation_dispatch=mark_dispatched,
            )
            if timeout and timeout > 0:
                remaining = max(
                    timeout - (time.time() - (orchestrator._start_time or 0)), 0.0
                )
                grace = min(max(timeout * 0.25, 1.0), 300.0)
                try:
                    trial = await asyncio.wait_for(coro, timeout=remaining + grace)
                except TimeoutError:
                    orchestrator._stop_reason = "timeout"
                    # The watchdog cancelled the attempt: a dispatched attempt
                    # still debits the shared budget and marks spend untracked.
                    accounted = dispatched
                    await self._account_untracked_compare_attempt(
                        orchestrator, permit, trial_id, only_if=dispatched
                    )
                    return None
            else:
                trial = await coro
            task = asyncio.create_task(
                orchestrator._account_winner_stability_rerun_attempt(
                    rerun_trial=trial,
                    rerun_dispatched=dispatched,
                    permit=permit,
                    trial_id=trial_id,
                )
            )
            await asyncio.shield(task)
            return trial
        except BaseException as original:
            if trial is None and dispatched and not accounted:
                await self._account_orphaned_compare_attempt(
                    orchestrator, original, permit, trial_id
                )
            raise
        finally:
            self._release_compare_permit(orchestrator, permit)

    def _single_trial_result(self, trial: Any) -> OptimizationResult:
        """In-memory single-trial result (cost/score aggregation view only)."""
        return OptimizationResult(
            trials=[trial],
            best_config=None,
            best_score=None,
            optimization_id=str(getattr(trial, "trial_id", "compare")),
            duration=float(getattr(trial, "duration", 0.0) or 0.0),
            convergence_info={},
            status=OptimizationStatus.COMPLETED,
            objectives=list(self.objectives),
            algorithm="compare",
            timestamp=datetime.now(UTC),
        )

    @staticmethod
    def _trial_example_ids(trial: Any) -> tuple[str, ...]:
        """Ids of the example rows the evaluator actually returned."""
        entries = (getattr(trial, "metadata", None) or {}).get("example_results")
        ids: list[str] = []
        for entry in entries or []:
            value = (
                entry.get("example_id")
                if isinstance(entry, Mapping)
                else getattr(entry, "example_id", None)
            )
            if value is not None:
                ids.append(str(value))
        return tuple(ids)

    def _comparison_primary_objective(self) -> tuple[str, str, tuple[Any, Any] | None]:
        """Primary objective name, declared orientation and band (fail closed)."""
        from traigent.core.objective_directions import resolve_objective_orientation

        objectives = list(self.objectives)
        if not objectives:
            raise ValueError("compare() requires at least one declared objective.")
        name = objectives[0]
        schema = getattr(self, "objective_schema", None)
        definition = schema.get_objective(name) if schema is not None else None
        if definition is not None:
            band = definition.band
            band_pair = (band.low, band.high) if band is not None else None
            return name, definition.orientation, band_pair
        return name, resolve_objective_orientation(name), None

    def _capped_comparison_dataset(
        self, dataset: Dataset
    ) -> tuple[Dataset, int | None, bool]:
        """Apply optimize()'s dataset caps; also return its example/sample limits."""
        overrides = getattr(self, "_decorator_runtime_overrides", None) or {}
        kwargs = {
            key: overrides[key]
            for key in ("max_examples", "max_total_examples", "samples_include_pruned")
            if key in overrides
        }
        return prepare_optimization_dataset(
            dataset,
            kwargs,
            max_examples=getattr(self, "max_examples", None),
            max_total_examples=getattr(self, "max_total_examples", None),
            samples_include_pruned=getattr(self, "samples_include_pruned", True),
        )

    def _resolve_runtime_tvl_options(
        self,
        spec: str | Path | None,
        bundle: TVLOptions | dict[str, Any] | None,
    ) -> TVLOptions | None:
        if bundle is None and spec is None:
            return None

        options: TVLOptions | None
        if isinstance(bundle, TVLOptions):
            options = bundle
        elif isinstance(bundle, dict):
            options = TVLOptions.model_validate(bundle)
        else:
            options = None

        if options is None and spec is None:
            raise ValueError("tvl options require a spec path")

        if options is None and spec is not None:
            options = TVLOptions(spec_path=str(spec))
            return options

        if options is None:
            raise ValueError("TVL options could not be resolved")
        if spec is not None and Path(options.spec_path) != Path(spec):
            raise ValueError("Conflicting TVL specs provided at runtime")
        return options

    def _apply_runtime_tvl_artifact(self, artifact) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if artifact.constraints:
            state["constraints"] = list(self.constraints or [])
            self.constraints = list(self.constraints or []) + artifact.constraints
        if artifact.default_config:
            state["default_config"] = copy.deepcopy(self.default_config)
            self.default_config = artifact.default_config.copy()
        return state

    @staticmethod
    def _apply_tvl_runtime_overrides(
        algorithm: str | None,
        max_trials: int | None,
        timeout: float | None,
        algorithm_kwargs: dict[str, Any],
        overrides: dict[str, Any],
    ) -> tuple[str | None, int | None, float | None]:
        updated_algorithm = algorithm or overrides.get("algorithm")
        updated_max_trials = (
            max_trials if max_trials is not None else overrides.get("max_trials")
        )
        updated_timeout = timeout if timeout is not None else overrides.get("timeout")

        for key in (
            "parallel_config",
            "max_total_examples",
            "samples_include_pruned",
            "plateau_window",
            "plateau_epsilon",
            "semantic_saturation",
            "tie_breakers",
            "tvl_parameter_agents",
        ):
            if key in overrides and key not in algorithm_kwargs:
                algorithm_kwargs[key] = overrides[key]

        # Fail fast on invalid parallel_trials usage - users must use parallel_config
        if "parallel_trials" in overrides or "parallel_trials" in algorithm_kwargs:
            raise ValueError(
                "parallel_trials is not a valid parameter for optimize(). "
                "Use parallel_config={'trial_concurrency': N} instead."
            )

        return updated_algorithm, updated_max_trials, updated_timeout

    def _hybrid_api_evaluator_kwargs(
        self,
        *,
        force_auto_discover_tvars: bool | None = None,
    ) -> dict[str, Any]:
        """Build hybrid API kwargs for evaluator construction."""
        auto_discover = (
            force_auto_discover_tvars
            if force_auto_discover_tvars is not None
            else self.hybrid_api_auto_discover_tvars
        )
        return {
            "hybrid_api_options": HybridAPIEvaluatorOptions(
                endpoint=self.hybrid_api_endpoint,
                tunable_id=self.hybrid_api_tunable_id,
                transport=self.hybrid_api_transport,
                transport_type=self.hybrid_api_transport_type,
                batch_size=self.hybrid_api_batch_size,
                batch_parallelism=self.hybrid_api_batch_parallelism,
                keep_alive=self.hybrid_api_keep_alive,
                heartbeat_interval=self.hybrid_api_heartbeat_interval,
                timeout=self.hybrid_api_timeout,
                auth_header=self.hybrid_api_auth_header,
                auto_discover_tvars=auto_discover,
            ),
        }

    def _resolve_effective_custom_evaluator(
        self, runtime_custom_evaluator: Callable[..., Any] | None
    ) -> Callable[..., Any] | None:
        """The ONE custom evaluator this run uses: runtime override over decorator.

        Called once per optimize() entry; the result feeds both the evaluator
        that executes (``_create_effective_evaluator``) and the code identity
        sent to the backend, so identity can never name code that does not run.
        """
        return runtime_custom_evaluator or self.custom_evaluator

    def _evaluator_code_digest_for_wire(
        self, artifact_fingerprint_payload: Mapping[str, Any]
    ) -> str | None:
        """The ``evaluator_code_digest`` to send, or None.

        Sent only for origin ``code`` and never next to a declared evaluator id
        (the schema makes the two mutually exclusive: an id could carry a
        customer label beside a code identity).
        """
        if self.evaluator_definition_id:
            return None
        identity = artifact_fingerprint_payload.get("evaluator_code_identity")
        if not isinstance(identity, Mapping) or identity.get("origin") != "code":
            return None
        digest = identity.get("digest")
        return digest if isinstance(digest, str) else None

    def _create_effective_evaluator(
        self,
        timeout: float | None,
        custom_evaluator: Callable[..., Any] | None,
        effective_batch_size: int | None,
        effective_thread_workers: int | None,
        effective_privacy_enabled: bool,
        *,
        surrogate_evaluator: Callable[..., Any] | None = None,
        surrogate_evaluator_name: str | None = None,
        force_auto_discover_tvars: bool | None = None,
    ) -> BaseEvaluator:
        """Create the appropriate evaluator. Delegates to optimization_pipeline."""
        evaluator, _auxiliary_resource = create_effective_evaluator(
            timeout=timeout,
            custom_evaluator=custom_evaluator,
            example_timeout=getattr(self, "example_timeout", None),
            effective_batch_size=effective_batch_size,
            effective_thread_workers=effective_thread_workers,
            effective_privacy_enabled=effective_privacy_enabled,
            objectives=self.objectives,
            execution_mode=self.execution_mode,
            metric_functions=self.metric_functions,
            scoring_function=self.scoring_function,
            decorator_custom_evaluator=self.custom_evaluator,
            # Surrogate (pre-screen) scorer: runtime optimize()-arg overrides the
            # decorator value (same precedence as custom_evaluator); stashed on the
            # evaluator so the trial lifecycle can score captured outputs.
            surrogate_evaluator=surrogate_evaluator,
            decorator_surrogate_evaluator=self._surrogate_evaluator,
            surrogate_evaluator_name=surrogate_evaluator_name,
            decorator_surrogate_evaluator_name=self._surrogate_evaluator_name,
            **self._hybrid_api_evaluator_kwargs(
                force_auto_discover_tvars=force_auto_discover_tvars
            ),
        )
        return cast(BaseEvaluator, evaluator)

    def _snapshot_capture_inputs(
        self, custom_evaluator: Callable[..., Any] | None
    ) -> dict[str, Any]:
        """Agent and evaluator inputs for the snapshot capture."""
        from traigent.snapshot import EvaluatorInputs

        external: Any = None
        if self.execution_mode == ExecutionMode.HYBRID_API.value:
            external = {
                "kind": "hybrid_api",
                "endpoint": getattr(self, "hybrid_api_endpoint", None),
            }
        elif getattr(self, "external_service_evaluator", None) is not None:
            external = getattr(self, "external_service_evaluator", None)
        return {
            "agent": self.func,
            "evaluator": EvaluatorInputs(
                custom_evaluator=custom_evaluator or self.custom_evaluator,
                scoring_function=self.scoring_function,
                metric_functions=self.metric_functions,
                objectives=self.objectives,
                external=external,
            ),
        }

    def _build_artifact_fingerprint_payload(
        self,
        *,
        dataset: Dataset,
        configuration_space: dict[str, Any],
        custom_evaluator: Callable[..., Any] | None,
    ) -> dict[str, dict[str, Any]]:
        """Build privacy-safe artifact fingerprints for session creation."""
        external: Any = None
        if self.execution_mode == ExecutionMode.HYBRID_API.value:
            external = {
                "kind": "hybrid_api",
                "endpoint": getattr(self, "hybrid_api_endpoint", None),
            }
        elif getattr(self, "external_service_evaluator", None) is not None:
            external = getattr(self, "external_service_evaluator", None)

        payload = cast(
            dict[str, dict[str, Any]],
            build_artifact_fingerprints(
                dataset=dataset,
                func=self.func,
                custom_evaluator=custom_evaluator or self.custom_evaluator,
                scoring_function=self.scoring_function,
                metric_functions=self.metric_functions,
                external=external,
                configuration_space=configuration_space,
            ),
        )
        # Separate from fp1 (which stays byte-identical): identity of the
        # scorer that actually runs. ``custom_evaluator`` is the already
        # resolved single value; nothing here re-reads decorator state.
        payload["evaluator_code_identity"] = effective_evaluator_code_identity(
            custom_evaluator=custom_evaluator,
            scoring_function=self.scoring_function,
            metric_functions=self.metric_functions,
            objectives=self.objectives,
            external=external,
        )
        return payload

    def _check_upload_settings(self) -> bool:
        """Whether this run uploads its examples; refuses settings that forbid it."""
        if not example_upload.upload_requested(getattr(self, "upload_examples", None)):
            return False
        options = getattr(self, "_content_less", None)
        example_upload.check_settings(
            dataset_id=self.dataset_id,
            content_less=content_less.is_enabled(
                options
                if isinstance(options, content_less.ContentLessOptions)
                else None
            ),
            privacy=bool(getattr(self, "privacy_enabled", False))
            or bool(getattr(self, "_privacy_alias_enabled", False))
            or is_truthy(os.getenv("TRAIGENT_PRIVACY_MODE")),
        )
        return True

    def _build_optimization_orchestrator(
        self,
        optimizer: Any,
        evaluator: BaseEvaluator,
        max_trials: int | None,
        max_total_examples_value: int | None,
        timeout: float | None,
        callbacks: list[Callable[..., Any]] | None,
        traigent_config: TraigentConfig,
        effective_parallel_trials: int | None,
        samples_include_pruned_value: bool,
        algorithm_kwargs: dict[str, Any],
        artifact_fingerprint_payload: dict[str, dict[str, Any]],
        requested_algorithm: str | None = None,
        execution_budget: ExecutionBudget | None = None,
        snapshot_g1_required: bool = False,
        snapshot_g1_pending: bool = False,
        snapshot_run: Any = None,
        upload: example_upload.ExampleUpload | None = None,
    ) -> OptimizationOrchestrator:
        """Build the optimization orchestrator with all configuration."""
        orchestrator_kwargs = collect_orchestrator_kwargs(
            algorithm_kwargs,
            samples_include_pruned_value,
            default_config=getattr(self, "default_config", None),
            constraints=getattr(self, "constraints", None),
            agents=getattr(self, "agents", None),
            agent_prefixes=getattr(self, "agent_prefixes", None),
            agent_measures=getattr(self, "agent_measures", None),
            global_measures=getattr(self, "global_measures", None),
            promotion_gate=getattr(self, "promotion_gate", None),
            safety_constraints=getattr(self, "safety_constraints", None),
            warm_start_from=getattr(self, "warm_start_from", None),
            run_title=self._run_title,
            run_description=self._run_description,
            content_less=self._content_less,
        )
        orchestrator_kwargs["agent_key"] = self.declared_agent_name
        orchestrator_kwargs["requested_algorithm"] = requested_algorithm
        # Opt-in post-selection winner rerun (0 = off). Read by the
        # orchestrator from its config dict after selection completes;
        # measured-only, never consulted by selection.
        orchestrator_kwargs["winner_stability_reps"] = int(
            getattr(self, "winner_stability_reps", 0) or 0
        )
        # G1 v1.0.1 (g), F2: only set the key when explicitly True or False.
        # Leaving it unset for None (unspecified) lets BackendSessionManager's
        # tri-state require_run_id default fall back to
        # TRAIGENT_REQUIRE_RUN_ID, exactly as before this option existed. An
        # explicit False must still be forwarded (not just True) -- omitting
        # it collapsed explicit False into "unspecified", so it lost to the
        # environment instead of overriding it.
        require_run_id_value = getattr(self, "require_run_id", None)
        if require_run_id_value is not None:
            orchestrator_kwargs["require_run_id"] = require_run_id_value

        # Auto-initialize workflow traces tracker if backend is configured
        workflow_traces_tracker = create_workflow_traces_tracker(traigent_config)

        orchestrator = OptimizationOrchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=max_trials,
            max_total_examples=max_total_examples_value,
            timeout=timeout,
            callbacks=callbacks or [],
            config=traigent_config,
            parallel_trials=effective_parallel_trials,
            objectives=self.objectives,
            objective_schema=self.objective_schema,
            workflow_traces_tracker=workflow_traces_tracker,
            smart_pruning=getattr(self, "smart_pruning", None),
            **orchestrator_kwargs,
        )

        if snapshot_run is not None:
            orchestrator.snapshot_run = snapshot_run
        deadline_days = getattr(self, "snapshot_g1_deadline_days", None)
        if snapshot_g1_required:
            orchestrator.set_snapshot_g1_required(deadline_days)
        if snapshot_g1_pending:
            orchestrator.set_snapshot_g1_pending(deadline_days)

        no_usage_stop = _make_no_usage_stop_condition(self.objectives)
        if no_usage_stop is not None:
            orchestrator.add_stop_condition(no_usage_stop)

        orchestrator.samples_include_pruned = samples_include_pruned_value
        orchestrator.artifact_fingerprints = artifact_fingerprint_payload.get(
            "artifact_fingerprints"
        )
        orchestrator.fingerprint_meta = artifact_fingerprint_payload.get(
            "fingerprint_meta"
        )
        orchestrator.evaluator_definition_id = self.evaluator_definition_id
        orchestrator.evaluator_code_digest = self._evaluator_code_digest_for_wire(
            artifact_fingerprint_payload
        )
        orchestrator.task_type = self.task_type
        orchestrator.dataset_id = self.dataset_id
        orchestrator.example_upload = upload
        orchestrator.head_environment = self._csm.best_config_environment
        orchestrator.crew_declaration = self.crew_declaration
        # The identity the SDK's own development log is stamped with, so that
        # auto-discovery can later load only an artifact that is ours.
        orchestrator.head_function_ref = function_ref_for(self._csm.func)
        orchestrator.head_config_id = self._csm.config_id
        orchestrator.head_environment_explicit = bool(
            getattr(self._csm, "best_config_environment_explicit", False)
        )
        # RFC 0001 §3.4: forward the user-attached knob resolver so the
        # public optimize() path resolves Fixed/CVAR bindings in-trial.
        # Attribute seam (like promotion_gate): set
        # ``wrapped.knob_resolver = KnobResolver(...)`` before optimizing;
        # absent ⇒ byte-identical legacy behavior.
        knob_resolver = getattr(self, "knob_resolver", None)
        if knob_resolver is not None:
            orchestrator.knob_resolver = knob_resolver
        # Cumulative ExecutionBudget attribute seam (issue #1980), same pattern as
        # knob_resolver: set AFTER construction (never an __init__ param, which
        # would run _configure_stop_conditions/_setup_cost_enforcer before the
        # budget could act). Absent ⇒ byte-identical legacy behavior — every
        # orchestrator seam reads it via getattr(self, "execution_budget", None).
        if execution_budget is not None:
            orchestrator.execution_budget = execution_budget
        return orchestrator

    async def _run_and_finalize_optimization(
        self,
        orchestrator: OptimizationOrchestrator,
        dataset: Dataset,
        effective_config_space: dict[str, Any],
        save_to: str | None,
    ) -> OptimizationResult:
        """Run optimization with context managers and finalize results."""
        from traigent.config.context import ConfigurationSpaceContext

        trial_func = self._trial_callable_for_config_space(effective_config_space)

        # Reset the unpriced-at-runtime model registry so this run starts clean.
        # The runtime cost path records models that priced to $0 despite non-zero
        # tokens (e.g. a model hard-coded in the optimized function body that no
        # pricing table covers, invisible to the config-space preflight); we drain
        # it onto the result below to surface a user-visible warning (#1407).
        from traigent.utils.cost_calculator import (
            reset_captured_usage,
            reset_unpriced_runtime_models,
        )

        reset_unpriced_runtime_models()
        # Same lifetime, opposite question: did this run measure ANY usage at
        # all? Drained by ``_guard_cost_objective_without_usage`` below.
        reset_captured_usage()

        # Set state to OPTIMIZING before starting
        self._state = OptimizationState.OPTIMIZING

        # #2029: pre-bound so the post-orchestrator handler at the bottom of this
        # method can tell the two failure eras apart. Still ``None`` => the
        # orchestrator never returned, so ITS handlers own the labelling. Bound
        # => ``optimize()`` completed and the id is on the result, which is the
        # only place left to read it from once this frame unwinds.
        result: OptimizationResult | None = None
        try:
            try:
                with ConfigurationSpaceContext(effective_config_space):
                    if self.auto_override_frameworks and self.framework_targets:
                        with override_context(self.framework_targets):
                            result = await orchestrator.optimize(
                                func=trial_func,
                                dataset=dataset,
                                function_name=self.experiment_name,
                            )
                    else:
                        result = await orchestrator.optimize(
                            func=trial_func,
                            dataset=dataset,
                            function_name=self.experiment_name,
                        )

                self._adopt_crew_binding(orchestrator)

                # Store results
                self._optimization_results = result
                self._csm.append_optimization_result(result)

                # Update current config to best found.
                if result.best_config:
                    self._commit_best_config(result)

                # Set state to OPTIMIZED on success
                self._state = OptimizationState.OPTIMIZED

            except BaseException:
                self._adopt_crew_binding(orchestrator)
                # Set state to ERROR on failure -- including CancelledError and
                # KeyboardInterrupt (BaseException), which used to leave the
                # wrapper stuck in OPTIMIZING, where current_config raises.
                self._state = OptimizationState.ERROR
                raise
            # Surface any models that priced to $0 at runtime despite non-zero tokens
            # (#1407). Strict accounting already raised mid-run via
            # ``cost_from_tokens(strict=True)`` (fail-closed), so anything collected
            # here is the non-strict warn-and-continue case — make it visible on the
            # result instead of leaving only a buried log.
            self._attach_unpriced_model_warning(result)

            # Surface the shared cumulative ExecutionBudget's consumed/remaining state
            # onto the result via metadata (issue #1980). No-op when no budget was
            # attached -> result shape unchanged.
            self._attach_execution_budget_snapshot(result, orchestrator)

            # A run stopped by the unknown-cost trial fallback says why, and
            # how to continue (Traigent#2441 review, F2).
            self._attach_unmeasured_cost_stop_warning(result, orchestrator)

            # Save results if requested
            if save_to:
                self._save_results_best_effort(result, save_to)

            logger.info(
                f"Optimization completed: {len(result.trials)} trials, "
                f"best score: {'N/A' if result.best_score is None else f'{result.best_score:.4f}'}"
            )

            # Show upgrade hints after optimization completion (Edge Analytics mode only)
            if self.traigent_config.is_local_mode():  # type: ignore[has-type]
                try:
                    show_upgrade_hint(
                        "session_complete",
                        config=self.traigent_config,
                        trial_count=len(result.trials),
                        best_score=result.best_score,
                    )
                except Exception as e:
                    logger.debug(f"Failed to show upgrade hint: {e}")

            return result  # type: ignore[no-any-return,return-value]
        except BaseException as post_orchestrator_failure:
            # #2029: everything above from ``self._optimization_results = result``
            # onwards — the context-manager exits, ``append_optimization_result``,
            # ``apply_best_config`` (which reaches user framework targets),
            # ``save_to`` — runs OUTSIDE ``orchestrator.optimize``'s own try, so
            # the orchestrator's labelling handlers never see these failures. The
            # run nonetheless completed and its trials are on disk under an id the
            # returned result already names. Carry that id onto the exception here,
            # while ``result`` is still in scope; ``_execute_optimization``'s
            # wrapper then copies it off this object instead of re-probing storage.
            self._carry_result_sync_session_id(
                orchestrator, post_orchestrator_failure, result
            )
            raise

    def _save_results_best_effort(
        self, result: OptimizationResult, save_to: str | os.PathLike[str]
    ) -> None:
        """Persist ``result`` to ``save_to`` without discarding a finished run (#3195).

        The path was validated before the first trial, so a failure here is a
        late environmental one (disk full, directory removed mid-run). The
        completed result is still returned; the failure is logged, warned about
        and recorded on ``result.metadata["save_to_error"]``. The explicit
        ``save_optimization_results`` method still raises.
        """
        try:
            self.save_optimization_results(save_to)  # type: ignore[arg-type]
        except Exception as exc:
            reason = type(exc).__name__
            message = (
                "Optimization finished but its results could not be saved to the "
                f"save_to path ({reason}). The result is still returned; call "
                "save_optimization_results(<path>) to retry."
            )
            if isinstance(result.metadata, dict):
                result.metadata["save_to_error"] = {"error_type": reason}
            logger.warning(message)
            try:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            except Warning:
                # ``-W error`` turns the warning into an exception; the
                # finished result must still be returned.
                pass

    def _carry_result_sync_session_id(
        self,
        orchestrator: OptimizationOrchestrator,
        exc: BaseException,
        result: OptimizationResult | None,
    ) -> None:
        """Label a POST-orchestrator failure with the completed run's id (#2029).

        Delegates the write to the orchestrator's ``_label_with_sync_session_id``
        rather than assigning here, so both layers share one definition of what
        labelling means (instance-level, unconditional, last-write-wins).

        No storage probe: ``result.sync_session_id`` is the answer the #2020
        success path already resolved for THIS run through the same locality +
        durability predicate. Re-probing would risk a second, differing answer —
        the exact defect ``_label_with_sync_session_id`` exists to avoid.

        ``result is None`` means ``optimize()`` never returned, so the
        orchestrator's own handlers already labelled this exception (or decided
        there is nothing syncable). Returning early leaves their answer intact
        instead of overwriting it with a guess. When the result IS bound but its
        ``sync_session_id`` is ``None`` — no durable local record — that ``None``
        is itself this run's answer and is written, not skipped.

        Never raises: this runs on a path whose only job is to re-raise the
        caller's real failure, and a diagnostic label may not replace it. That
        includes the frozen-dataclass / restrictive-``__setattr__`` boundary
        documented on ``_label_with_sync_session_id`` — such an exception
        propagates unlabelled, with the reason logged, rather than reaching the
        caller as an ``AttributeError`` about labelling.
        """
        if result is None:
            return
        try:
            orchestrator._label_with_sync_session_id(exc, result.sync_session_id)
        except Exception:
            try:
                logger.warning(
                    "Could not label the post-optimization failure with the "
                    "`traigent sync` id for session %s; the local record may "
                    "still be on disk — run `traigent local list` to look it up.",
                    result.sync_session_id,
                    exc_info=True,
                )
            except Exception:
                # A broken logging handler must not become the run's failure.
                pass

    def _attach_unpriced_model_warning(self, result: OptimizationResult) -> None:
        """Attach a user-visible warning for models that priced to $0 at runtime.

        Closes the runtime half of the cost-coverage gap (#1407): the pre-run
        preflight only inspects config-space model ids, so a model HARD-CODED in
        the optimized function body is invisible to it. When such a model is
        unpriced, the non-strict runtime cost path records $0 with only a buried
        log. Here we lift the collected ids onto the result (``warnings`` /
        ``warning_codes`` and ``metadata``) using the SAME remediation surface as
        the preflight, so the user can opt into custom pricing or acknowledge the
        gap. Strict accounting never reaches this surface — it fails closed
        mid-run via ``cost_from_tokens(strict=True)``.
        """
        try:
            from traigent.utils.cost_calculator import (
                get_unpriced_runtime_models,
                get_unpriced_runtime_occurrences,
            )

            unpriced = get_unpriced_runtime_models()
            occurrences = get_unpriced_runtime_occurrences()
        except Exception:  # pragma: no cover - defensive; never break a run
            return

        if not unpriced:
            return

        message = _format_unpriced_model_warning(unpriced, occurrences)
        if message not in result.warnings:
            result.warnings.append(message)
        if "UNPRICED_MODEL_RUNTIME" not in result.warning_codes:
            result.warning_codes.append("UNPRICED_MODEL_RUNTIME")
        if isinstance(result.metadata, dict):
            result.metadata.setdefault("unpriced_models_runtime", list(unpriced))
            # Quantified detail (#1597): how many calls per model recorded $0
            # because pricing was UNKNOWN, not because usage was free — so any
            # consumer of result.total_cost knows it is a lower bound, not
            # verified spend, whenever this is non-empty.
            result.metadata.setdefault(
                "unpriced_models_runtime_call_counts", dict(occurrences)
            )

        warnings.warn(message, UserWarning, stacklevel=2)
        logger.warning(
            "Models priced at $0 at runtime (real spend under-reported): %s. %s",
            ", ".join(unpriced),
            message,
        )

    def _attach_unmeasured_cost_stop_warning(
        self,
        result: OptimizationResult,
        orchestrator: OptimizationOrchestrator,
    ) -> None:
        """Explain unmeasured trial cost on the result (Traigent#2441).

        A run the user did not size explicitly stops at the default safety
        limit once any trial's cost is unknown; that stop used to read only
        ``stop_reason == "cost_limit"``, which looks like a spent budget.
        It now carries ``COST_UNMEASURED_TRIAL_LIMIT_REACHED`` and says how to
        continue. An explicitly sized run is not stopped, but when it ran
        unmeasured trials it carries ``COST_UNMEASURED_TRIALS_RAN``.
        """
        cost_enforcer = getattr(orchestrator, "cost_enforcer", None)
        if cost_enforcer is None:
            return
        try:
            status = cost_enforcer.get_status()
            fallback_limit = int(cost_enforcer.config.fallback_trial_limit)
            waived = bool(cost_enforcer.unknown_cost_cap_waived)
        except Exception:  # pragma: no cover - defensive; never break finalize
            logger.debug("Cost enforcer status unreadable", exc_info=True)
            return
        if not status.unknown_cost_mode:
            return

        from traigent.core.cost_enforcement import (
            UNMEASURED_COST_TRIAL_LIMIT_WARNING_CODE,
            UNMEASURED_COST_TRIALS_RAN_WARNING_CODE,
            unmeasured_cost_ran_message,
            unmeasured_cost_stop_message,
        )

        if waived:
            code = UNMEASURED_COST_TRIALS_RAN_WARNING_CODE
            message = unmeasured_cost_ran_message(
                status.trial_count,
                status.unmeasured_trial_count,
                known_spend=status.accumulated_cost_usd,
                cost_limit=status.limit_usd,
                missing_examples=status.unmeasured_missing_examples,
                attempted_examples=status.unmeasured_attempted_examples,
            )
        elif (
            getattr(result, "stop_reason", None) == "cost_limit"
            and status.limit_reached
        ):
            code = UNMEASURED_COST_TRIAL_LIMIT_WARNING_CODE
            message = unmeasured_cost_stop_message(
                status.trial_count,
                fallback_limit,
                status.limit_usd,
                status.unmeasured_trial_count,
                status.accumulated_cost_usd,
                status.unmeasured_missing_examples,
                status.unmeasured_attempted_examples,
            )
        else:
            return
        if code not in result.warning_codes:
            result.warning_codes.append(code)
        if message not in result.warnings:
            result.warnings.append(message)
        logger.warning(_NAME_WITH_DETAIL_FMT, message, code)

    def _attach_execution_budget_snapshot(
        self,
        result: OptimizationResult,
        orchestrator: OptimizationOrchestrator,
    ) -> None:
        """Surface a shared cumulative ExecutionBudget's state onto the result.

        Additive (issue #1980), beside :meth:`_attach_unpriced_model_warning`:
        writes ``result.metadata["execution_budget"]`` (consumed / remaining per
        dimension, ``untracked_trials``, ``cost_tracking``) and appends the
        ``"EXECUTION_BUDGET_UNTRACKED_COST"`` warning code when cost tracking is
        incomplete — so a caller reading the monetary cap knows the recorded
        spend is a lower bound. No-op when no budget was attached, keeping the
        result shape byte-identical for the absent path.
        """
        budget: ExecutionBudget | None = getattr(orchestrator, "execution_budget", None)
        if budget is None:
            return

        # Fold the enforcer's unknown-cost mode and any unpriced-runtime models
        # into the budget's honesty flag, so cost_tracking reflects every silent
        # $0 path, not only per-trial ``cost is None`` debits.
        try:
            cost_enforcer = getattr(orchestrator, "cost_enforcer", None)
            if (
                cost_enforcer is not None
                and cost_enforcer.get_status().unknown_cost_mode
            ):
                budget.mark_cost_untracked()
        except Exception:  # never break finalize, but degrade the verdict
            logger.warning(
                "ExecutionBudget unknown-cost fold-in failed; "
                "marking cost tracking incomplete",
                exc_info=True,
            )
            budget.mark_cost_untracked()
        if "UNPRICED_MODEL_RUNTIME" in result.warning_codes:
            budget.mark_cost_untracked()

        snapshot = budget.snapshot()
        if isinstance(result.metadata, dict):
            result.metadata["execution_budget"] = snapshot.as_dict()

        if snapshot.cost_tracking != "complete":
            if "EXECUTION_BUDGET_UNTRACKED_COST" not in result.warning_codes:
                result.warning_codes.append("EXECUTION_BUDGET_UNTRACKED_COST")
            message = (
                "ExecutionBudget: cost tracking was "
                f"{snapshot.cost_tracking!r} ({snapshot.untracked_trials} of "
                f"{snapshot.trials} trial(s) had unobservable cost). The recorded "
                "spend may be lower than the real spend."
            )
            if message not in result.warnings:
                result.warnings.append(message)

    @staticmethod
    def _cloud_optimizer_kwargs(
        algorithm_kwargs: dict[str, Any],
        max_trials: int | None,
        objective_schema: ObjectiveSchema | None,
    ) -> dict[str, Any]:
        optimizer_kwargs = dict(algorithm_kwargs)
        optimizer_kwargs.pop("cost_approved", None)
        optimizer_kwargs.pop("invocations_per_example", None)
        if max_trials:
            optimizer_kwargs["max_trials"] = max_trials
        # Forward the declared schema exactly as the local path does: from
        # names alone the base optimizer cannot orient a custom objective
        # and refuses to build (#2514).
        if objective_schema is not None:
            optimizer_kwargs["objective_schema"] = objective_schema
        return optimizer_kwargs

    async def _try_cloud_execution(
        self,
        dataset: Dataset,
        max_trials: int | None,
        timeout: float | None,
        effective_config_space: dict[str, Any],
        algorithm_kwargs: dict[str, Any],
        traigent_config: TraigentConfig,
        artifact_fingerprint_payload: dict[str, dict[str, Any]],
        effective_privacy_enabled: bool,
        effective_parallel_trials: int | None,
        samples_include_pruned_value: bool,
        callbacks: list[Callable[..., Any]] | None,
        save_to: str | None,
        requested_algorithm: str | None = None,
        execution_budget: ExecutionBudget | None = None,
        custom_evaluator: Callable[..., Any] | None = None,
        snapshot_g1_required: bool = False,
        seed_configs: list[dict[str, Any]] | None = None,
        snapshot_run: Any = None,
        upload: example_upload.ExampleUpload | None = None,
    ) -> OptimizationResult | None:
        """Try cloud-brain execution, returning None for allowed local fallback."""

        policy = policy_from_config(traigent_config)
        should_execute, backend_optimization_strategy = (
            OptimizedFunction._cloud_execution_strategy(self, policy, max_trials)
        )
        if not should_execute:
            return None

        try:
            from traigent.cloud.client import TraigentCloudClient
            from traigent.cloud.remote_guidance import (
                TraigentCloudRemoteGuidanceAdapter,
            )
            from traigent.config.backend_config import BackendConfig
            from traigent.optimizers.interactive_optimizer import InteractiveOptimizer

            cloud_client = TraigentCloudClient(
                api_key=BackendConfig.get_api_key(),
                base_url=BackendConfig.get_backend_url(),
                enable_fallback=False,
                no_egress=backend_egress_disabled(traigent_config),
            )
            remote_service = TraigentCloudRemoteGuidanceAdapter(cloud_client)
            optimizer_kwargs = OptimizedFunction._cloud_optimizer_kwargs(
                algorithm_kwargs, max_trials, self.objective_schema
            )

            optimizer = InteractiveOptimizer(
                effective_config_space,
                self.objectives,
                remote_service=remote_service,
                dataset_metadata={
                    "size": len(dataset),
                    "name": getattr(dataset, "name", "dataset"),
                },
                optimization_strategy=backend_optimization_strategy
                or {
                    # policy is non-None here: _cloud_execution_strategy
                    # returns should_execute=False for a None policy.
                    "algorithm": cast(Any, policy).algorithm,
                    "source": SOURCE_CLOUD_BRAIN,
                },
                artifact_fingerprints=artifact_fingerprint_payload.get(
                    "artifact_fingerprints"
                ),
                fingerprint_meta=artifact_fingerprint_payload.get("fingerprint_meta"),
                evaluator_definition_id=self.evaluator_definition_id,
                # Withheld in privacy mode, like content identity.
                evaluator_code_digest=(
                    None
                    if effective_privacy_enabled
                    else self._evaluator_code_digest_for_wire(
                        artifact_fingerprint_payload
                    )
                ),
                task_type=self.task_type,
                dataset_id=self.dataset_id,
                context=traigent_config,
                **optimizer_kwargs,
            )
            evaluator = self._create_effective_evaluator(
                timeout=timeout,
                custom_evaluator=custom_evaluator,
                effective_batch_size=None,
                effective_thread_workers=None,
                effective_privacy_enabled=effective_privacy_enabled,
            )
            orchestrator = self._build_optimization_orchestrator(
                optimizer=optimizer,
                evaluator=evaluator,
                max_trials=max_trials,
                max_total_examples_value=getattr(self, "max_total_examples", None),
                timeout=timeout,
                callbacks=callbacks,
                traigent_config=traigent_config,
                effective_parallel_trials=effective_parallel_trials,
                samples_include_pruned_value=samples_include_pruned_value,
                algorithm_kwargs=algorithm_kwargs,
                artifact_fingerprint_payload=artifact_fingerprint_payload,
                requested_algorithm=requested_algorithm,
                execution_budget=execution_budget,
                snapshot_g1_required=snapshot_g1_required,
                **({} if snapshot_run is None else {"snapshot_run": snapshot_run}),
                upload=upload,
            )
            orchestrator._cloud_guidance_client = cloud_client
            if seed_configs:
                orchestrator.set_seed_configs(seed_configs)
            return await self._run_and_finalize_optimization(
                orchestrator=orchestrator,
                dataset=dataset,
                effective_config_space=effective_config_space,
                save_to=save_to,
            )
        except (
            AuthenticationError,
            ConfigurationError,
            ValidationError,
            example_upload.ExampleUploadError,
        ):
            raise
        except Exception as e:
            if policy_requires_cloud(policy) or not policy_allows_cloud_fallback(
                policy
            ):
                raise
            if not exception_is_connectivity(e):
                raise
            reason = _fallback_reason_text(e)
            # Re-stamping the run must not lose the typed classification the
            # raiser already established: this handler re-records the SAME
            # fallback event, and the run that finally reports is built from
            # this config. Without the enum a no-key run would degrade to the
            # reason-agnostic notice and the user would never be told their key
            # was missing (issue #2024). It stays None for any raiser that had
            # no typed classification — we never invent one from the text.
            failure_reason = (
                e.failure_reason if isinstance(e, CloudBrainUnavailableError) else None
            )
            mark_local_fallback(traigent_config, reason, failure_reason=failure_reason)
            OptimizedFunction._log_cloud_fallback(e, reason, failure_reason)
            return None

    @staticmethod
    def _log_cloud_fallback(e: Exception, reason: str, failure_reason: Any) -> None:
        if not (
            isinstance(e, CloudBrainUnavailableError) and e.stage == "session-create"
        ):
            logger.warning(
                "⚠️  %s traigent.cloud_brain_fallback source=%s "
                "fallback_reason=%s stage=next-trial",
                local_fallback_notice(reason, failure_reason),
                SOURCE_LOCAL_FALLBACK,
                reason,
            )

    def _cloud_execution_strategy(
        self, policy: Any, max_trials: int | None
    ) -> tuple[bool, Any]:
        if (
            policy is None
            or getattr(self, "external_service_evaluator", None) is not None
            or self.execution_mode == ExecutionMode.HYBRID_API.value
            or is_offline_requested(policy)
        ):
            if policy_is_cloud_required(policy) and is_offline_requested(policy):
                requested = getattr(policy, "algorithm", None) or "smart"
                raise ConfigurationError(
                    f"Smart optimization ('{requested}') requires the Traigent "
                    "managed cloud service, but offline mode is set "
                    "(offline=True or TRAIGENT_OFFLINE/TRAIGENT_OFFLINE_MODE). "
                    "The local SDK runs only 'grid' and 'random'. Either drop "
                    "offline mode and connect to a Traigent backend that "
                    "provides smart optimization, or use algorithm='grid' / "
                    "algorithm='random' to run locally."
                )
            return False, None

        if not (policy_is_cloud_brain(policy) or policy_is_cloud_required(policy)):
            return False, None

        if max_trials is not None and max_trials <= 0:
            return False, None

        backend_optimization_strategy = None
        if policy_is_cloud_required(policy):
            backend_optimization_strategy = backend_optimization_strategy_for_algorithm(
                policy.algorithm
            )
            if backend_optimization_strategy is None:
                raise ConfigurationError(
                    unsupported_backend_smart_algorithm_message(policy.algorithm)
                )

        return True, backend_optimization_strategy

    def _preflight_model_ids(
        self, effective_config_space: Mapping[str, Any]
    ) -> list[str]:
        """Model ids the cost preflight must cover (config space, else defaults)."""
        model_ids = _extract_config_space_model_ids(effective_config_space)
        if not model_ids:
            model_ids = _dedupe_model_ids(
                _extract_config_model_ids(getattr(self, "_current_config", {}))
                + _extract_config_model_ids(getattr(self, "default_config", {}))
            )
        return model_ids

    def _drop_admitted_unpriced_models(self, missing: list[str]) -> list[str]:
        """Remove models a caller admitted by name from the unpriced list."""
        exempt = getattr(self, "_unpriced_models_allowed", None) or ()
        if exempt:
            allowed = [m for m in missing if m in exempt]
            if allowed:
                logger.info(
                    "Running admitted unpriced models with cost unknown: %s",
                    ", ".join(allowed),
                )
            missing = [m for m in missing if m not in exempt]
        return missing

    def _preflight_model_cost_coverage(
        self,
        effective_config_space: Mapping[str, Any],
        *,
        cost_approved: bool = False,
    ) -> None:
        """Warn or fail before trials when a run includes unpriced models."""
        if cost_preflight_mock_exempt():
            return

        model_ids = self._preflight_model_ids(effective_config_space)
        if not model_ids:
            return

        missing = find_models_missing_price_coverage(model_ids)
        # Explicit strict accounting is decided BEFORE any exemption: it refuses every
        # unpriced model, admitted by name or not (docs/features/safety-gates.md).
        if missing and is_strict_cost_accounting(include_run_default=False):
            raise UnknownModelError(
                "Cost coverage preflight failed before any optimization trial "
                f"started: pricing is unavailable for {_format_model_id_list(missing)}. "
                "Set TRAIGENT_CUSTOM_MODEL_PRICING_JSON or "
                "TRAIGENT_CUSTOM_MODEL_PRICING_FILE with explicit per-token "
                "pricing, or contact Traigent to add coverage."
            )
        # Models a caller admitted by name (Continuous Tuning's ``admit``: a model
        # released after the price table shipped) may run with their cost unknown.
        # Only those exact ids are exempt; every other unpriced model still fails
        # the guards below.  The exemption is a private, instance-scoped set on an
        # isolated candidate copy, never a call-time option.
        missing = self._drop_admitted_unpriced_models(missing)
        if not missing:
            return

        formatted = _format_model_id_list(missing)
        # Explicit setting only. The run-scoped cost-objective default is
        # deliberately ignored here: this check runs before any response
        # exists, so it cannot see provider-reported costs (e.g. OpenRouter)
        # and would block models whose trials would be priced correctly.
        # Runtime cost paths still fail fast on a truly unpriced call.
        if is_strict_cost_accounting(include_run_default=False):
            raise UnknownModelError(
                "Cost coverage preflight failed before any optimization trial "
                f"started: pricing is unavailable for {formatted}. "
                "Set TRAIGENT_CUSTOM_MODEL_PRICING_JSON or "
                "TRAIGENT_CUSTOM_MODEL_PRICING_FILE with explicit per-token "
                "pricing, or contact Traigent to add coverage."
            )

        message = _format_unpriced_model_warning(missing)

        if is_cost_preapproved(cost_approved):
            warnings.warn(message, UserWarning, stacklevel=3)
            logger.info(
                "Proceeding with unpriced models because cost execution was "
                "pre-approved: %s",
                ", ".join(missing),
            )
            return

        if not sys.stdin.isatty():
            how_to_proceed = _unpriced_non_interactive_guidance()
            raise UnknownModelError(
                "Cost coverage preflight failed before any optimization trial "
                "started: pricing is unavailable for "
                f"{formatted}. Cannot prompt for confirmation in a "
                f"non-interactive shell. {how_to_proceed}"
            )

        plural = "model has" if len(missing) == 1 else "models have"
        approve_line = (
            "Set TRAIGENT_COST_APPROVED=true to skip this prompt after acknowledging\n"
            "    this cost concern"
        )
        if is_mock_llm():
            # Simulated run: approval would also cover the later real run (#2795).
            approve_line = (
                "Mock mode is on: use a smaller dataset slice, or set\n"
                "    TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT=true with ENVIRONMENT=development\n"
                "    (not TRAIGENT_COST_APPROVED, which also approves the later real run)"
            )
        print(
            f"""
================================================================================
Traigent Unpriced Model Warning
================================================================================

The following {len(missing)} {plural} NO known pricing:
  {formatted}

Their optimization results will report $0 cost for those calls, but your LLM
provider may still bill you.

Remediation:
  - Set TRAIGENT_CUSTOM_MODEL_PRICING_JSON with explicit per-token pricing
  - Contact Traigent to add model pricing coverage
  - {approve_line}

================================================================================
""",
            file=sys.stderr,
        )

        try:
            print(
                "Proceed despite unpriced models? [y/N]: ",
                end="",
                file=sys.stderr,
                flush=True,
            )
            choice = input().strip().lower()
        except (EOFError, KeyboardInterrupt) as exc:
            raise UnknownModelError(
                "Cost coverage preflight failed before any optimization trial "
                "started: user confirmation was interrupted for unpriced "
                f"models {formatted}."
            ) from exc

        if choice not in {"y", "yes"}:
            raise UnknownModelError(
                "Cost coverage preflight failed before any optimization trial "
                "started: user declined to proceed with unpriced models "
                f"{formatted}."
            )

        warnings.warn(message, UserWarning, stacklevel=3)
        logger.info(
            "Proceeding with unpriced models after interactive user confirmation: %s",
            ", ".join(missing),
        )

    def _policy_for_runtime_algorithm(
        self,
        stored_policy: ResolvedExecutionPolicy | None,
        runtime_algorithm: str | None,
    ) -> ResolvedExecutionPolicy | None:
        """Re-derive cloud-vs-local routing from the resolved runtime algorithm.

        The policy stored on the instance is resolved at construction time
        *without* knowing the algorithm that ``optimize(...)`` is finally called
        with. A runtime override such as ``optimize(algorithm="grid")`` (or
        ``optimize(algorithm="bayesian")``) must route from that resolved runtime
        algorithm, exactly like the decorator path
        (``decorators._resolve_execution_policy_from_options``). Otherwise a stale
        ``auto`` policy (intent ``CLOUD_BRAIN``) keeps the runtime algorithm on
        the backend-guided/typed cloud session:

        * a local override (``grid``/``random``) samples one config per trial on
          the cloud session instead of running the exhaustive local
          ``GridSearchOptimizer`` (#1421);
        * a smart override (``bayesian``/``tpe``/``cmaes``/``nsga2``/``optuna*``)
          silently reuses the laxer ``CLOUD_BRAIN`` policy, which either runs the
          *auto* strategy under a different name or falls back to local — instead
          of the fallback-forbidden ``CLOUD_REQUIRED`` semantics a smart algorithm
          demands (#1681).

        The override — not the construction-time default — decides cloud-vs-local
        so that:

        * a local override flips a cloud-capable policy to ``LOCAL_ONLY``;
        * a smart override yields ``CLOUD_REQUIRED`` (no silent local fallback);
        * ``auto`` (or an unchanged algorithm) keeps its stored cloud routing;
        * ``offline`` / ``require_cloud`` / ``HYBRID_API`` intent is preserved;
        * unknown algorithm names still fail through the existing optimizer
          lookup (``get_optimizer``) rather than being rejected early here,
          keeping error semantics unchanged.
        """

        if stored_policy is None:
            return None

        # Already local (offline or explicit grid/random decorator): nothing to
        # flip — and never silently relax an offline/no-egress guarantee. A smart
        # runtime override on an offline wrapper still fails closed downstream via
        # get_optimizer(), which rejects smart algorithms for local execution.
        if stored_policy.intent is ExecutionIntent.LOCAL_ONLY:
            return stored_policy

        normalized_runtime = normalize_algorithm_name(runtime_algorithm)

        # No effective override: the runtime algorithm already matches the policy
        # the wrapper resolved at construction. Keep the stored object (identity)
        # so genuinely cloud algorithms keep their exact cloud routing untouched.
        if normalized_runtime == stored_policy.algorithm:
            return stored_policy

        legacy_mode = (
            ExecutionMode.HYBRID_API
            if stored_policy.legacy_execution_mode is ExecutionMode.HYBRID_API
            else None
        )
        try:
            return resolve_execution_policy(
                algorithm=normalized_runtime,
                offline=stored_policy.offline,
                require_cloud=stored_policy.require_cloud,
                execution_mode=legacy_mode,
                source_hint="optimize_runtime",
            )
        except ValueError:
            # Unknown/unvalidated runtime algorithm name: preserve the stored
            # policy so the downstream optimizer lookup (get_optimizer) raises the
            # canonical "Unknown optimizer" error instead of a policy-resolution
            # ValueError leaking from here (error semantics unchanged, #1421).
            return stored_policy

    def _load_resume_source_for_local_run(
        self,
        resume_from: OptimizationResult | str | os.PathLike[str] | None,
        algorithm: str | None,
        allow_unverified_resume: bool = False,
    ) -> OptimizationResult | None:
        """Validate ``resume_from`` (#1697): local runs only, integrity-checked.

        Raises ``ValueError`` when the run would be cloud/hybrid or the saved
        result is corrupted or tampered; ``TypeError`` for a wrong argument type.
        """
        if resume_from is None:
            return None
        from traigent.core.resume import LOCAL_ONLY_MESSAGE, load_resume_source

        stored_policy = getattr(self, "execution_policy", None)
        if not isinstance(stored_policy, ResolvedExecutionPolicy):
            stored_policy = None
        policy = self._policy_for_runtime_algorithm(stored_policy, algorithm)
        external_evaluator = (
            getattr(self, "external_service_evaluator", None) is not None
            or self.execution_mode == ExecutionMode.HYBRID_API.value
        )
        source = initial_result_source(policy, external_evaluator=external_evaluator)
        if external_evaluator or source not in {
            SOURCE_OFFLINE,
            SOURCE_EXPLICIT_LOCAL,
        }:
            raise ValueError(LOCAL_ONLY_MESSAGE)
        return load_resume_source(
            resume_from, allow_unverified_resume=allow_unverified_resume
        )

    def _runtime_routing(
        self, algorithm: str | None
    ) -> tuple[ResolvedExecutionPolicy | None, bool]:
        """The policy for this call's algorithm, and whether a service evaluates."""
        stored_policy = getattr(self, "execution_policy", None)
        if not isinstance(stored_policy, ResolvedExecutionPolicy):
            stored_policy = None
        policy = self._policy_for_runtime_algorithm(stored_policy, algorithm)
        external_evaluator = (
            getattr(self, "external_service_evaluator", None) is not None
            or self.execution_mode == ExecutionMode.HYBRID_API.value
        )
        return policy, external_evaluator

    def _resolve_runtime_execution_mode(self, algorithm: str | None) -> ExecutionMode:
        """Re-derive the effective ``ExecutionMode`` for THIS call (Traigent#2352).

        ``self.execution_mode`` is a construction-time string; it is never
        refreshed for a per-call ``algorithm`` override. Two things can flip
        the *actual* execution mode after construction, and callers that need
        to know "is this call really managed right now" -- e.g. the managed-run
        heartbeat (Traigent#1601) -- must read the resolved value, not the
        stale attribute:

        * a local override (``optimize(algorithm="grid")`` on a cloud-capable
          ``auto`` policy) flips routing to ``LOCAL_ONLY`` (#1421) -- the
          construction-time mode would still read ``"hybrid"``, a false
          positive for "managed";
        * an external evaluator resolves to ``HYBRID_API``, which the previous
          gate (``== ExecutionMode.HYBRID.value``) excluded outright -- a false
          negative for the exact managed path #1601 is about.

        Mirrors ``decorators._runtime_execution_mode_for_policy`` exactly, using
        the same per-call policy re-derivation (``_policy_for_runtime_algorithm``)
        ``_execute_optimization`` already performs for cloud-vs-local routing.
        """
        resolved_policy, external_evaluator = self._runtime_routing(algorithm)
        if external_evaluator:
            return ExecutionMode.HYBRID_API
        if (
            resolved_policy is not None
            and resolved_policy.intent is ExecutionIntent.LOCAL_ONLY
        ):
            return ExecutionMode.LOCAL
        return ExecutionMode.HYBRID

    async def _execute_optimization(
        self,
        *,
        algorithm: str | None,
        max_trials: int | None,
        timeout: float | None,
        save_to: str | None,
        custom_evaluator: Callable[..., Any] | None,
        surrogate_evaluator: Callable[..., Any] | None = None,
        surrogate_evaluator_name: str | None = None,
        callbacks: list[Callable[..., Any]] | None,
        configuration_space: dict[str, Any] | None,
        algorithm_kwargs: dict[str, Any],
        execution_budget: ExecutionBudget | None = None,
        resume_source: OptimizationResult | None = None,
        call_dataset: Dataset | None = None,
        snapshot_run: Any = None,
        seed_configs: Sequence[Mapping[str, Any]] | None = None,
    ) -> OptimizationResult:
        """Execute optimization assuming objective schema is already resolved.

        This method orchestrates the optimization process by delegating to
        specialized helper methods for each phase of execution.
        """
        # Single resolution point (runtime override over decorator), shared by
        # execution and code identity on every path below.
        custom_evaluator = self._resolve_effective_custom_evaluator(custom_evaluator)
        hybrid_auto_discovery_enabled = self._allows_empty_configuration_space()
        effective_privacy_enabled = bool(getattr(self, "privacy_enabled", False))
        # Refused before any discovery, dataset load or egress.
        upload_requested = OptimizedFunction._check_upload_settings(self)
        (
            algorithm,
            max_trials,
            timeout,
            configuration_space,
            hybrid_discovery_state,
            precreated_evaluator,
        ) = await OptimizedFunction._discover_execution_overrides(
            self,
            hybrid_auto_discovery_enabled,
            timeout,
            custom_evaluator,
            surrogate_evaluator,
            surrogate_evaluator_name,
            effective_privacy_enabled,
            configuration_space,
            algorithm,
            max_trials,
            algorithm_kwargs,
        )

        # Phase 1: Resolve and validate parameters
        requested_max_trials = max_trials
        algorithm, max_trials, effective_config_space = resolve_execution_parameters(
            algorithm,
            max_trials,
            configuration_space,
            fallback_config_space=self.configuration_space,
            fallback_algorithm=cast(str, getattr(self, "algorithm", "grid")),
            fallback_max_trials=getattr(self, "max_trials", None),
            default_config=self.default_config,
        )
        # Fail before any dataset load, egress or trial (issue #1665).
        validated_seed_configs = validate_seed_configs(
            seed_configs, effective_config_space
        )
        used_implicit_default_max_trials = (
            requested_max_trials is None
            and getattr(self, "_max_trials_uses_sdk_default", False)
            and max_trials == DEFAULT_MAX_TRIALS
        )
        OptimizedFunction._log_default_max_trials_notice(
            self,
            effective_config_space,
            algorithm,
            max_trials,
            used_implicit_default_max_trials,
        )

        # Re-derive cloud-vs-local routing from the *resolved runtime* algorithm
        # so a runtime override such as optimize(algorithm="grid") stays local
        # and exhaustive even when the construction-time policy was a
        # cloud-capable ``auto`` (issue #1421).
        execution_policy, external_evaluator = self._runtime_routing(algorithm)
        result_source = initial_result_source(
            execution_policy,
            external_evaluator=external_evaluator,
        )
        no_egress = result_source == SOURCE_OFFLINE

        # Phase 2: Create TraigentConfig and check CI approval
        traigent_config = create_traigent_config(
            execution_mode=self.execution_mode,
            local_storage_path=self.local_storage_path,
            minimal_logging=self.minimal_logging,
            privacy_enabled=self._config_privacy_enabled(effective_privacy_enabled),
            execution_policy=execution_policy,
            no_egress=no_egress,
            result_source=result_source,
        )
        self.traigent_config = traigent_config
        self._check_ci_approval()

        # Phase 3: Prepare dataset. ``call_dataset`` is this call's per-call
        # override (#2541), passed explicitly rather than through shared state.
        full_dataset = self._load_dataset(call_dataset)
        # Held-out rows are refused here, before any agent call.
        refuse_held_out(
            full_dataset,
            declared_split_allowed=full_dataset
            is getattr(self, "_skill_rollout_dataset", None),
        )
        # getattr: some tests drive this method on a stand-in wrapper.
        getattr(self, "_searched_rows", {}).update(
            (id(example), example) for example in full_dataset.examples
        )
        dataset, max_total_examples_value, samples_include_pruned_value = (
            prepare_optimization_dataset(
                full_dataset,
                algorithm_kwargs,
                max_examples=getattr(self, "max_examples", None),
                max_total_examples=getattr(self, "max_total_examples", None),
                samples_include_pruned=getattr(self, "samples_include_pruned", True),
            )
        )
        if max_total_examples_value is not None:
            self.max_total_examples = max_total_examples_value
        # Built from the dataset before the cap: the reports number its rows.
        upload_argument: dict[str, Any] = {}
        if upload_requested and (no_egress or example_upload.nothing_leaves()):
            example_upload.log_nothing_uploaded()
        elif upload_requested:
            api_base = example_upload.run_api_base()
            example_upload.check_backend(api_base)
            upload_argument["upload"] = example_upload.build_upload(
                full_dataset, self.upload_examples, api_base
            )

        # Phase 3.5: cost coverage preflight before any cloud or local trial dispatch.
        self._preflight_model_cost_coverage(
            effective_config_space,
            cost_approved=normalize_cost_approved(
                algorithm_kwargs.get("cost_approved", False)
            ),
        )

        artifact_fingerprint_payload = self._build_artifact_fingerprint_payload(
            dataset=dataset,
            configuration_space=effective_config_space,
            custom_evaluator=custom_evaluator,
        )

        # Phase 4: Resolve parallel configuration
        effective_parallel_trials, effective_batch_size, effective_thread_workers = (
            resolve_effective_parallel_config(
                algorithm_kwargs,
                decorator_parallel_config=self.parallel_config,
                config_space_size=self._estimate_search_space_size(),
                is_async_func=is_coroutine_callable(self.func),
            )
        )

        # S0 (``snapshot_store``): capture before any dispatch, including
        # the cloud return below. Certificate mode also gates the run here and
        # raises SnapshotBindingError; a plain snapshot never raises.
        if snapshot_run is not None:
            snapshot_run.capture_s0(
                dataset=dataset,
                configuration_space=effective_config_space,
                offline=no_egress,
                agent_key=self.declared_agent_name,
                settings={
                    "algorithm": algorithm,
                    "max_trials": max_trials,
                    "max_trials_explicit": requested_max_trials is not None
                    or not getattr(self, "_max_trials_uses_sdk_default", True),
                    "timeout": timeout,
                    "objectives": self.objectives,
                    "objective_schema": self.objective_schema,
                    "algorithm_kwargs": algorithm_kwargs,
                    "options": self._snapshot_run_options(
                        budget=execution_budget,
                        callbacks=callbacks,
                        execution_mode=self.execution_mode,
                        external_evaluator=external_evaluator or None,
                        max_total_examples=max_total_examples_value,
                        offline=no_egress,
                        resume_from=resume_source,
                        samples_include_pruned=samples_include_pruned_value,
                        seed_configs=validated_seed_configs or None,
                        surrogate_evaluator=surrogate_evaluator
                        or self._surrogate_evaluator,
                    ),
                    "parallel": {
                        "trial_concurrency": effective_parallel_trials,
                        "example_concurrency": effective_batch_size,
                        "thread_workers": effective_thread_workers,
                    },
                },
                **self._snapshot_capture_inputs(custom_evaluator),
            )

        # G1 intent for run registration: online run whose readiness probe passed.
        # Offline capture: mark the local session so a later sync keeps the intent.
        g1_required, g1_pending = OptimizedFunction._g1_intent(snapshot_run)
        snapshot_argument = (
            {} if snapshot_run is None else {"snapshot_run": snapshot_run}
        )

        # Phase 5: Try cloud execution if applicable
        cloud_result = await self._try_cloud_execution(
            dataset,
            max_trials,
            timeout,
            effective_config_space,
            algorithm_kwargs,
            traigent_config,
            artifact_fingerprint_payload,
            effective_privacy_enabled,
            effective_parallel_trials,
            samples_include_pruned_value,
            callbacks,
            save_to,
            requested_algorithm=algorithm,
            execution_budget=execution_budget,
            custom_evaluator=custom_evaluator,
            snapshot_g1_required=g1_required,
            seed_configs=validated_seed_configs,
            **snapshot_argument,
            **upload_argument,
        )
        if cloud_result is not None:
            getattr(self, "_searched_space_digests", {})[
                cloud_result.optimization_id
            ] = config_space_digest(effective_config_space)
            return cloud_result

        algorithm = OptimizedFunction._local_algorithm(
            algorithm, traigent_config.result_source
        )

        # Phase 5.5: Pop legacy cost-estimation param before optimizer creation.
        # It is not consumed by orchestrator and should not leak into optimizer kwargs.
        algorithm_kwargs.pop("invocations_per_example", None)

        # Phase 6: Determine privacy and create evaluator
        if precreated_evaluator is not None:
            evaluator = precreated_evaluator
        else:
            evaluator = self._create_effective_evaluator(
                timeout=timeout,
                custom_evaluator=custom_evaluator,
                effective_batch_size=effective_batch_size,
                effective_thread_workers=effective_thread_workers,
                effective_privacy_enabled=effective_privacy_enabled,
                surrogate_evaluator=surrogate_evaluator,
                surrogate_evaluator_name=surrogate_evaluator_name,
            )

        # Phase 7: Create optimizer
        optimizer_kwargs = OptimizedFunction._local_optimizer_kwargs(
            self, algorithm_kwargs, max_trials
        )

        optimizer = get_optimizer(
            algorithm, effective_config_space, self.objectives, **optimizer_kwargs
        )

        # Phase 8: Build orchestrator
        orchestrator = self._build_optimization_orchestrator(
            optimizer=optimizer,
            evaluator=evaluator,
            max_trials=max_trials,
            max_total_examples_value=max_total_examples_value,
            timeout=timeout,
            callbacks=callbacks,
            traigent_config=traigent_config,
            effective_parallel_trials=effective_parallel_trials,
            samples_include_pruned_value=samples_include_pruned_value,
            algorithm_kwargs=algorithm_kwargs,
            artifact_fingerprint_payload=artifact_fingerprint_payload,
            requested_algorithm=algorithm,
            execution_budget=execution_budget,
            snapshot_g1_required=g1_required,
            snapshot_g1_pending=g1_pending,
            **snapshot_argument,
            **upload_argument,
        )

        if validated_seed_configs:
            orchestrator.set_seed_configs(validated_seed_configs)

        OptimizedFunction._prepare_orchestrator_run(
            self,
            orchestrator,
            resume_source,
            requested_max_trials,
            max_total_examples_value,
            used_implicit_default_max_trials,
        )

        result = await OptimizedFunction._run_prepared_optimization(
            self,
            orchestrator,
            dataset,
            effective_config_space,
            save_to,
            hybrid_discovery_state,
            evaluator,
        )
        # A resumed result also holds trials whose rows were not seen here.
        if resume_source is None:
            known: set[str] = getattr(self, "_searched_result_ids", set())
            known.add(result.optimization_id)
        getattr(self, "_searched_space_digests", {})[result.optimization_id] = (
            config_space_digest(effective_config_space)
        )
        return result

    @staticmethod
    def _g1_intent(snapshot_run: Any) -> tuple[bool, bool]:
        """``(required, pending)`` of the run's snapshot; neither without one."""
        if snapshot_run is None:
            return False, False
        return snapshot_run.g1_required, snapshot_run.g1_pending

    @staticmethod
    def _local_algorithm(algorithm: str, result_source: str | None) -> str:
        """The algorithm of a run without the service, which alone knows "auto"."""
        if (
            result_source
            in {SOURCE_LOCAL_FALLBACK, SOURCE_OFFLINE, SOURCE_EXPLICIT_LOCAL}
            and algorithm == "auto"
        ):
            return "random"
        return algorithm

    def _local_optimizer_kwargs(
        self, algorithm_kwargs: dict[str, Any], max_trials: int | None
    ) -> dict[str, Any]:
        optimizer_kwargs = algorithm_kwargs.copy()
        if max_trials:
            optimizer_kwargs["max_trials"] = max_trials
        if self.objective_schema is not None:
            optimizer_kwargs["objective_schema"] = self.objective_schema

        return optimizer_kwargs

    def _prepare_orchestrator_run(
        self,
        orchestrator: OptimizationOrchestrator,
        resume_source: OptimizationResult | None,
        requested_max_trials: int | None,
        max_total_examples_value: int | None,
        used_implicit_default_max_trials: bool,
    ) -> None:
        if resume_source is not None:
            orchestrator.set_resume_source(resume_source)

        # An explicitly sized run (max_trials or max_total_examples set by the
        # user, not the SDK default) is consent to run that many trials even
        # when their cost cannot be measured, so the default unknown-cost
        # safety cap is waived (Traigent#2441). Explicitness comes from
        # sentinels, never from comparing values with the default: call-time
        # max_trials is None unless passed; ``_max_trials_uses_sdk_default``
        # records whether the decorator/constructor received max_trials
        # (``_max_trials_explicit``, api/decorators.py); max_total_examples is
        # None unless set (prepare_optimization_dataset).
        if (
            requested_max_trials is not None
            or not getattr(self, "_max_trials_uses_sdk_default", True)
            or max_total_examples_value is not None
        ):
            orchestrator.waive_unknown_cost_trial_cap()
        if used_implicit_default_max_trials:
            orchestrator.mark_max_trials_sdk_default()

    async def _run_prepared_optimization(
        self,
        orchestrator: OptimizationOrchestrator,
        dataset: Dataset,
        effective_config_space: dict[str, Any],
        save_to: str | None,
        hybrid_discovery_state: dict[str, Any] | None,
        evaluator: BaseEvaluator,
    ) -> OptimizationResult:
        # Phase 9: Run optimization and finalize
        from traigent.cloud.client import SessionContractError

        try:
            return await self._run_and_finalize_optimization(
                orchestrator=orchestrator,
                dataset=dataset,
                effective_config_space=effective_config_space,
                save_to=save_to,
            )
        except OptimizationError:
            raise
        except SessionContractError:
            # G1 v1.0.1 (g), F1: RunIdMissingError / SessionContractError ARE
            # the public contract (session-create-time refusal to proceed
            # without an authoritative run id) -- never dilute them into a
            # generic OptimizationError the way an ordinary failure is below.
            # Same rule as the ResolutionError branch a few lines down.
            raise
        except Exception as e:
            from traigent.knobs import ResolutionError

            # #2029: both renderings of `e` are calls into user-controlled
            # `__str__`. This handler catches what escapes
            # _run_and_finalize_optimization OUTSIDE orchestrator.optimize's own
            # try — the ConfigurationSpaceContext/override_context exit,
            # _csm.append_optimization_result, apply_best_config, save_to — so
            # the orchestrator's guarded handler never sees these, and an eager
            # f-string here raised the formatting error IN PLACE OF the real
            # failure. Shared helper, deliberately not re-implemented: the two
            # layers must degrade identically.
            safe_text = _safe_exception_text(e)
            logger.error("Optimization failed: %s", safe_text)
            if isinstance(e, ResolutionError):
                # RFC 0001 §3.4: the typed fail-closed governance rejection
                # IS the public contract — never dilute it into a generic
                # OptimizationError.
                raise
            wrapped = OptimizationError(f"Optimization failed: {safe_text}")
            # #2029: `e` escaped a run whose orchestrator may already have
            # RETURNED a result, in which case _run_and_finalize_optimization
            # labelled it with that result's syncable id on the way out. This
            # wrapper is the only object the caller ever sees, so the id has to
            # be copied across or the PR's headline contract reads None one
            # frame after a perfectly good id existed. Read off `e` rather than
            # probing storage again — same single-answer rule as the
            # orchestrator's wrapper branch. `getattr` because `e` is any
            # exception type at all, and an absent attribute means the same
            # thing an explicit None does: nothing syncable for this run.
            orchestrator._label_with_sync_session_id(
                wrapped, getattr(e, "sync_session_id", None)
            )
            raise wrapped from e
        finally:
            self._restore_hybrid_discovery_state(hybrid_discovery_state, evaluator)

    async def _discover_execution_overrides(
        self,
        hybrid_auto_discovery_enabled: bool,
        timeout: float | None,
        custom_evaluator: Callable[..., Any] | None,
        surrogate_evaluator: Callable[..., Any] | None,
        surrogate_evaluator_name: str | None,
        effective_privacy_enabled: bool,
        configuration_space: dict[str, Any] | None,
        algorithm: str | None,
        max_trials: int | None,
        algorithm_kwargs: dict[str, Any],
    ) -> tuple[
        str | None,
        int | None,
        float | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
        BaseEvaluator | None,
    ]:
        hybrid_discovery_state: dict[str, Any] | None = None
        precreated_evaluator: BaseEvaluator | None = None

        if hybrid_auto_discovery_enabled:
            # Discovery must happen before we resolve parallel settings because
            # the remote config-space can override optimizer/runtime parameters.
            # Use neutral worker settings for this bootstrap evaluator instance.
            precreated_evaluator = self._create_effective_evaluator(
                timeout=timeout,
                custom_evaluator=custom_evaluator,
                effective_batch_size=None,
                effective_thread_workers=None,
                effective_privacy_enabled=effective_privacy_enabled,
                surrogate_evaluator=surrogate_evaluator,
                surrogate_evaluator_name=surrogate_evaluator_name,
                force_auto_discover_tvars=True,
            )

            pre_discovery_space = (
                configuration_space
                if configuration_space is not None
                else self.configuration_space
            )
            try:
                (
                    algorithm,
                    max_trials,
                    timeout,
                    discovered_config_space,
                    hybrid_discovery_state,
                ) = await self._apply_hybrid_discovery_overrides(
                    evaluator=precreated_evaluator,
                    algorithm=algorithm,
                    max_trials=max_trials,
                    evaluation_timeout=timeout,
                    effective_config_space=pre_discovery_space or {},
                    algorithm_kwargs=algorithm_kwargs,
                )
            except Exception:
                close = getattr(precreated_evaluator, "close", None)
                if callable(close):
                    await close()
                raise
            configuration_space = discovered_config_space

        return (
            algorithm,
            max_trials,
            timeout,
            configuration_space,
            hybrid_discovery_state,
            precreated_evaluator,
        )

    def _log_default_max_trials_notice(
        self,
        effective_config_space: dict[str, Any],
        algorithm: str,
        max_trials: int | None,
        used_implicit_default_max_trials: bool,
    ) -> None:
        grid_size = (
            _finite_grid_size(effective_config_space)
            if used_implicit_default_max_trials and algorithm == "grid"
            else None
        )
        if grid_size is not None and max_trials is not None and grid_size > max_trials:
            # Issue #2058: the implicit cap silently truncates an exhaustive
            # grid. Counts only; no user content is echoed.
            if grid_size >= _GRID_SIZE_COUNT_CAP:
                # Counting saturated: the true size is unknown beyond the cap,
                # so never present it as exact or recommend it as max_trials.
                logger.warning(
                    "max_trials was not set, so the SDK default cap of %d applies: "
                    "only %d of at least %d grid combinations will be evaluated "
                    "and the reported best configuration is the best of those, "
                    "not of the whole space. The grid is too large to evaluate "
                    "exhaustively; narrow the configuration space or set "
                    "max_trials explicitly.",
                    max_trials,
                    max_trials,
                    grid_size,
                )
            else:
                logger.warning(
                    "max_trials was not set, so the SDK default cap of %d applies: "
                    "only %d of %d grid combinations will be evaluated and the "
                    "reported best configuration is the best of those, not of the "
                    "whole space. Pass max_trials=%d (or higher) to evaluate the "
                    "full grid.",
                    max_trials,
                    max_trials,
                    grid_size,
                    grid_size,
                )
            self._max_trials_default_notice_logged = True
        elif (
            used_implicit_default_max_trials
            and not self._max_trials_default_notice_logged
        ):
            logger.info(
                "Using default max_trials=%d; pass max_trials=... to change.",
                max_trials,
            )
            self._max_trials_default_notice_logged = True

    def optimize_with_guidance(
        self,
        provider: Any,
        *,
        plan_kind: Any = "benchmark_guide",
        rewrite_llm: Any = None,
        prompt_rewrite: Any = None,
        grow_dataset: Any = None,
        prompt_param: str | None = None,
        weak_examples: Sequence[tuple[Any, Any, Any]] = (),
        **optimize_kwargs: Any,
    ) -> Any:
        """Run guided generation: optimize, fetch an opaque backend GuidancePlan,
        generate locally with the user's own LLM, and re-optimize across rounds.

        ``provider`` supplies the GuidancePlan (a ``GuidancePlanProvider``);
        generation runs on ``rewrite_llm`` (a callable ``fn(prompt) -> str`` or an
        already-constructed client). Content never leaves the client. Returns the
        best ``OptimizationResult`` across rounds.

        Raises:
            ConfigurationError: If ``apply=False`` is forwarded through
                ``**optimize_kwargs``. Checked here, first, before resolving
                ``rewrite_llm``, loading the dataset, or touching any dataset
                override -- not deferred to the ``optimize_sync`` call each
                round makes internally.
        """
        if not optimize_kwargs.get("apply", True):
            raise ConfigurationError(_APPLY_FALSE_WITHDRAWN_MESSAGE)
        # #2541: a per-call dataset is the SEED dataset for guidance (seeds and
        # generated examples come from it). It is not forwarded into the rounds:
        # each round passes its own grown dataset explicitly instead.
        guided_seed_source = optimize_kwargs.pop("eval_dataset", None)

        from traigent.generation import (
            DatasetGrowthOptions,
            ExampleSynthesizer,
            GuidanceLoop,
            PromptRewriteOptions,
            PromptRewriter,
            resolve_rewrite_llm,
        )
        from traigent.generation.models import PlanKind
        from traigent.utils.example_id import (
            compute_dataset_hash,
            generate_stable_example_id,
        )

        kind = plan_kind if isinstance(plan_kind, PlanKind) else PlanKind(plan_kind)
        llm = resolve_rewrite_llm(rewrite_llm)

        def _coerce(spec: Any, cls: type) -> Any:
            if spec is None:
                return cls()
            if isinstance(spec, cls):
                return spec
            return cls(**spec)

        prompt_opts = _coerce(
            (
                prompt_rewrite
                if prompt_rewrite is not None
                else self.prompt_rewrite_options
            ),
            PromptRewriteOptions,
        )
        growth_opts = _coerce(
            grow_dataset if grow_dataset is not None else self.grow_dataset_options,
            DatasetGrowthOptions,
        )

        config_space = dict(self.configuration_space or {})
        dataset = (
            self._dataset_for_call(guided_seed_source)
            if guided_seed_source is not None
            else self._load_dataset()
        )
        # Generation shows these rows to the rewrite model: check before that.
        refuse_held_out(dataset)

        is_rewrite = kind is PlanKind.PROMPT_REWRITE
        rewriter = PromptRewriter(llm, prompt_opts) if is_rewrite else None
        synthesizer = ExampleSynthesizer(llm, growth_opts) if not is_rewrite else None

        # Best-effort stable-id -> example map for resolving plan seeds locally.
        ds_hash = compute_dataset_hash(getattr(dataset, "name", "dataset"))
        id_to_example = {
            generate_stable_example_id(ds_hash, i): ex
            for i, ex in enumerate(getattr(dataset, "examples", []))
        }

        def _seed_resolver(seed_ref: str) -> Any:
            return id_to_example.get(seed_ref)

        def _optimize_round(cs: dict[str, Any], ds: Any) -> Any:
            # Each round evaluates its own current (grown) dataset, passed
            # explicitly for this call only; no shared override is written.
            return self.optimize_sync(
                configuration_space=cs, eval_dataset=ds, **optimize_kwargs
            )

        loop = GuidanceLoop(
            provider=provider,
            rewriter=rewriter,
            synthesizer=synthesizer,
            prompt_options=prompt_opts,
            growth_options=growth_opts,
        )
        try:
            outcome = loop.run(
                optimize_round=_optimize_round,
                config_space=config_space,
                dataset=dataset,
                plan_kind=kind,
                prompt_param=prompt_param,
                seed_resolver=None if is_rewrite else _seed_resolver,
                weak_examples=weak_examples,
            )
        finally:
            self.set_eval_dataset_override(None)
        return outcome.best_result

    def train_skill(
        self,
        *,
        document: str,
        optimizer_llm: Any = None,
        skill_train: Any = None,
        doc_param: str | None = None,
        selection_dataset: Dataset | None = None,
        test_dataset: Dataset | None = None,
        **fixed_config: Any,
    ) -> Any:
        """Train a text skill document behind a strict selection gate.

        Privacy semantics, precisely: no Traigent-managed optimizer is invoked —
        optimizer calls go only to the caller-supplied ``optimizer_llm``, which
        RECEIVES ROLLOUT CONTENTS (inputs, expected/actual outputs, metrics) in
        its reflection prompts. Candidate evaluation runs through this
        function's configured execution path; end-to-end local training is
        guaranteed only when ``execution_mode`` is local/edge. Under hybrid
        modes, trial payloads (including the candidate document as a
        configuration value) may be submitted to the backend; a warning is
        emitted in that case.
        """

        from traigent.api.parameter_ranges import Choices
        from traigent.generation import (
            SkillTrainOptions,
            merge_prompt_candidates,
            resolve_rewrite_llm,
        )
        from traigent.generation.skill_train.reflection import Reflector
        from traigent.generation.skill_train.trainer import RolloutRecord, SkillTrainer

        def _coerce(spec: Any) -> SkillTrainOptions:
            if spec is None:
                return SkillTrainOptions()
            if isinstance(spec, SkillTrainOptions):
                return spec
            return SkillTrainOptions(**spec)

        options = _coerce(
            skill_train if skill_train is not None else self.skill_train_options
        )
        llm = resolve_rewrite_llm(optimizer_llm)
        reflector = Reflector(llm, model_hint=options.optimizer_model)
        effective_mode = getattr(self, "execution_mode", None)
        if effective_mode and effective_mode != "local":
            logger.warning(
                "train_skill candidate evaluation follows this function's "
                "execution mode (%s): trial payloads, including the candidate "
                "document as a configuration value, may reach the backend. "
                "End-to-end local training requires local mode.",
                effective_mode,
            )
        config_space = dict(self.configuration_space or {})
        resolved_doc_param = self._resolve_skill_doc_param(
            config_space, explicit=doc_param or options.doc_param
        )
        pinned = self._preflight_skill_fixed_config(
            config_space,
            doc_param=resolved_doc_param,
            fixed_config=fixed_config,
        )
        dataset = self._load_dataset()
        # Before any model call: neither training data nor a caller's split may
        # be a holdout. The trainer's own test split is declared later.
        refuse_held_out(dataset, declared_split_allowed=not is_held_out(dataset))
        for split in (selection_dataset, test_dataset):
            if split is not None:
                refuse_held_out(split, declared_split_allowed=True)

        def _evaluate_document(
            text: str, split_dataset: Dataset
        ) -> tuple[float, list[RolloutRecord]]:
            evaluation_space: dict[str, Any] = {
                name: Choices([value]) for name, value in pinned.items()
            }
            evaluation_space[resolved_doc_param] = Choices([text])
            self.set_eval_dataset_override(split_dataset)
            self._skill_rollout_dataset = split_dataset
            try:
                result = self.optimize_sync(
                    configuration_space=evaluation_space,
                    max_trials=1,
                )
            finally:
                self.set_eval_dataset_override(None)
                self._skill_rollout_dataset = None
            return self._skill_result_to_rollouts(result, options)

        trainer = SkillTrainer(
            dataset=dataset,
            evaluate_fn=_evaluate_document,
            reflector=reflector,
            options=options,
            selection_dataset=selection_dataset,
            test_dataset=test_dataset,
            artifacts_root=self.local_storage_path,
        )
        result = trainer.run(document)
        result.summary = {
            **result.summary,
            "doc_param": resolved_doc_param,
            "evaluation_basis": result.evaluation_basis,
        }
        if resolved_doc_param in config_space:
            merged = merge_prompt_candidates(
                config_space, resolved_doc_param, [result.best_document]
            )
            result.summary["merged_config_space"] = {
                **config_space,
                resolved_doc_param: merged,
            }
        return result

    def set_eval_dataset_override(self, dataset: Dataset | None) -> None:
        """Pin the dataset returned by ``_load_dataset``.

        Used by guided generation so a grown dataset persists across
        re-optimization rounds. Pass ``None`` to clear.
        """
        self._dataset_override = dataset

    def _resolve_skill_doc_param(
        self,
        config_space: dict[str, Any],
        *,
        explicit: str | None,
    ) -> str:
        from traigent.api.parameter_ranges import TextDocument

        if explicit:
            if explicit not in config_space:
                available = ", ".join(sorted(config_space)) or "<empty>"
                raise ValueError(
                    f"train_skill doc_param {explicit!r} is not a configuration-space "
                    f"parameter (available: {available}). Add it to the config space "
                    "(e.g. as a TextDocument) so the trained document is actually "
                    "wired into the function."
                )
            return explicit

        candidates: list[str] = []
        for name, value in config_space.items():
            if isinstance(value, TextDocument):
                candidates.append(name)

        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise ValueError(
                "train_skill requires doc_param because the config space has no "
                "TextDocument parameter to train."
            )
        raise ValueError(
            "train_skill requires doc_param because multiple TextDocument "
            f"parameters could hold the document: {sorted(candidates)}"
        )

    def _preflight_skill_fixed_config(
        self,
        config_space: dict[str, Any],
        *,
        doc_param: str,
        fixed_config: dict[str, Any],
    ) -> dict[str, Any]:
        pinned: dict[str, Any] = {}
        unpinned: list[str] = []
        default_config = dict(getattr(self, "default_config", {}) or {})

        for name, spec in config_space.items():
            if name == doc_param:
                continue
            OptimizedFunction._pin_skill_parameter(
                name, spec, fixed_config, default_config, pinned, unpinned
            )

        if unpinned:
            raise ValueError(
                "train_skill requires every non-document config parameter to be "
                "pinned. Provide fixed_config values or single defaults for: "
                + ", ".join(sorted(unpinned))
            )
        return pinned

    @staticmethod
    def _pin_skill_parameter(
        name: str,
        spec: Any,
        fixed_config: dict[str, Any],
        default_config: dict[str, Any],
        pinned: dict[str, Any],
        unpinned: list[str],
    ) -> None:
        if name in fixed_config:
            pinned[name] = fixed_config[name]
            return
        if name in default_config:
            pinned[name] = default_config[name]
            return

        default_getter = getattr(spec, "get_default", None)
        if callable(default_getter):
            default_value = default_getter()
            if default_value is not None:
                pinned[name] = default_value
                return

        values = getattr(spec, "values", None)
        if values is not None and len(values) == 1:
            pinned[name] = next(iter(values))
            return
        if isinstance(spec, (list, tuple)) and len(spec) == 1:
            pinned[name] = spec[0]
            return
        if not isinstance(spec, (list, tuple, dict)) and values is None:
            pinned[name] = spec
            return
        unpinned.append(name)

    def _skill_result_to_rollouts(
        self, result: Any, options: Any
    ) -> tuple[float, list[Any]]:
        if not getattr(result, "trials", None):
            raise RuntimeError("train_skill optimization produced no trials")
        trial = result.trials[0]
        score = self._skill_extract_score(result, trial, options.score_metric)
        entries: Any = []
        metadata = getattr(trial, "metadata", None)
        if isinstance(metadata, dict):
            entries = metadata.get("example_results") or []
        rollouts = [
            self._skill_entry_to_rollout(
                entry, options.score_metric, options.failure_threshold
            )
            for entry in entries
        ]
        return score, rollouts

    def _skill_extract_score(
        self, result: Any, trial: Any, score_metric: str | None
    ) -> float:
        metrics = dict(getattr(trial, "metrics", {}) or {})
        result_metrics = dict(getattr(result, "metrics", {}) or {})
        if score_metric is not None:
            for source in (metrics, result_metrics):
                value = source.get(score_metric)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return float(value)

        best_score = getattr(result, "best_score", None)
        if isinstance(best_score, (int, float)) and not isinstance(best_score, bool):
            return float(best_score)

        objective_names = list(getattr(result, "objectives", []) or [])
        fallback_score = OptimizedFunction._skill_fallback_score(
            metrics, result_metrics, objective_names
        )
        if fallback_score is not None:
            return fallback_score
        raise RuntimeError("train_skill could not resolve a numeric trial score")

    @staticmethod
    def _skill_fallback_score(
        metrics: dict[str, Any],
        result_metrics: dict[str, Any],
        objective_names: list[Any],
    ) -> float | None:
        for name in [*(objective_names[:1]), "accuracy", "score"]:
            value = metrics.get(name, result_metrics.get(name))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)

        for source in (metrics, result_metrics):
            for value in source.values():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return float(value)
        return None

    def _skill_entry_to_rollout(
        self,
        entry: Any,
        score_metric: str | None,
        failure_threshold: float,
    ) -> Any:
        from traigent.generation.skill_train.trainer import RolloutRecord

        def _get(name: str, default: Any = None) -> Any:
            if isinstance(entry, Mapping):
                return entry.get(name, default)
            return getattr(entry, name, default)

        metrics_raw = _get("metrics", {}) or {}
        metrics = {
            key: float(value)
            for key, value in dict(metrics_raw).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        success_value = _get("success", None)
        if success_value is None:
            success_value = bool(getattr(entry, "is_successful", False))
        success = bool(success_value)
        metric = score_metric or self._skill_resolve_metric_name(metrics)
        metric_value = metrics.get(metric) if metric else None
        is_failure = not success or (
            isinstance(metric_value, (int, float))
            and float(metric_value) < failure_threshold
        )
        return RolloutRecord(
            example_id=str(_get("example_id", "")),
            input_data=_get("input_data", {}),
            expected=_get("expected_output", _get("expected")),
            actual=_get("actual_output", _get("actual")),
            metrics=metrics,
            success=success,
            is_failure=is_failure,
        )

    @staticmethod
    def _skill_resolve_metric_name(metrics: dict[str, float]) -> str | None:
        for preferred in ("accuracy", "score", "primary"):
            if preferred in metrics:
                return preferred
        if metrics:
            return sorted(metrics)[0]
        return None

    def _load_dataset(self, call_dataset: Dataset | None = None) -> Dataset:
        """Load evaluation dataset.

        Args:
            call_dataset: Per-call dataset (#2541) for this run only. Takes
                precedence over every other source.

        Returns:
            Dataset object for evaluation

        Raises:
            ConfigurationError: If dataset cannot be loaded
        """
        if call_dataset is not None:
            return call_dataset
        # A guided-generation round may have grown the dataset; the override takes
        # precedence so synthesized examples persist across re-optimization rounds.
        if self._dataset_override is not None:
            return self._dataset_override
        return self._dataset_from_source(self.eval_dataset)

    def _dataset_for_call(self, source: Any) -> Dataset:
        """Resolve a per-call ``eval_dataset`` with the decorator path's checks."""
        self._validate_dataset_spec(source)
        return self._dataset_from_source(source)

    @staticmethod
    def _combine_dataset_paths(paths: list[str]) -> Dataset:
        """Load every JSONL path and combine the examples into one dataset."""
        all_examples = []
        for path in paths:
            try:
                dataset = Dataset.from_jsonl(path)
                all_examples.extend(dataset.examples)
            except Exception as e:
                raise ConfigurationError(
                    f"Failed to load dataset from {path}: {e}"
                ) from e

        return Dataset(
            examples=all_examples,
            name="combined_dataset",
            description=f"Combined dataset from {len(paths)} files",
        )

    def _dataset_from_source(self, source: Any) -> Dataset:
        """Resolve a dataset spec (Dataset, path, paths, inline examples)."""
        if isinstance(source, Dataset):
            return source

        elif isinstance(source, (str, os.PathLike)):
            source = os.fspath(source)
            try:
                return Dataset.from_jsonl(source)
            except Exception as e:
                raise ConfigurationError(
                    f"Failed to load dataset from {source}: {e}"
                ) from e

        elif isinstance(source, list):
            if all(isinstance(item, str) for item in source):
                # Multiple datasets - combine them
                return self._combine_dataset_paths(source)

            if all(isinstance(item, (dict, EvaluationExample)) for item in source):
                try:
                    return load_inline_dataset(source)
                except Exception as e:
                    raise ConfigurationError(
                        f"Failed to load inline dataset: {e}"
                    ) from e

            raise ConfigurationError(
                "eval_dataset list must contain only dataset paths or inline examples"
            )

        elif source is None:
            raise ConfigurationError(
                "Invalid dataset type: eval_dataset was not provided (None). "
                'Pass eval_dataset="data.jsonl" to @traigent.optimize, or '
                "EvaluationOptions(eval_dataset=...). Each JSONL line looks like "
                '{"input": {"question": "..."}, "expected_output": "..."}.'
            )

        else:
            error = ConfigurationError(
                "Invalid dataset type: eval_dataset must be a Dataset, a JSONL "
                "file path, a list of JSONL paths, or a list of inline example dicts."
            )
            error.add_note(f"Received type: {type(source).__name__}")
            raise error

    def _build_empty_result(self, algorithm: str) -> OptimizationResult:
        """Create a result representing a skipped optimization run."""

        best_config = (
            self._current_config.copy() if hasattr(self, "_current_config") else {}
        )
        now = datetime.now(UTC)

        return OptimizationResult(
            trials=[],
            best_config=best_config,
            best_score=None,
            optimization_id=f"no_trials_{int(time.time())}",
            duration=0.0,
            convergence_info={},
            status=OptimizationStatus.COMPLETED,
            objectives=self.objectives,
            algorithm=algorithm,
            timestamp=now,
            metadata={"reason": "max_trials=0"},
        )

    def _check_ci_approval(self) -> None:
        """Check if approval is required and granted for CI runs."""
        check_ci_approval(self.traigent_config)

    def get_best_config(self) -> dict[str, Any] | None:
        """Get the best configuration found during optimization."""
        return self._csm.get_best_config()  # type: ignore[no-any-return]

    def get_optimization_results(self) -> OptimizationResult | None:
        """Get the latest optimization results."""
        return self._csm.get_optimization_results()  # type: ignore[no-any-return]

    def get_optimization_history(self) -> list[OptimizationResult]:
        """Get history of all optimization runs."""
        return self._csm.get_optimization_history()  # type: ignore[no-any-return]

    def is_optimization_complete(self) -> bool:
        """Check if optimization has been completed."""
        return self._csm.is_optimization_complete()  # type: ignore[no-any-return]

    def reset_optimization(self) -> None:
        """Reset optimization state and restore default configuration."""
        self._csm.reset_optimization()

    def save_optimization_results(self, path: str) -> None:
        """Save optimization results to file."""
        self._csm.save_optimization_results(path)

    def load_optimization_results(self, path: str) -> None:
        """Load optimization results from file.

        An explicit user call with a saved result in hand: it does not verify the
        stored identity (``config_id`` / ``function_ref`` / environment) of the file.
        """
        self._csm.load_optimization_results(path)

    @property
    def state(self) -> OptimizationState:
        """Get the current lifecycle state of this optimized function."""
        return self._csm.state

    @property
    def best_config(self) -> dict[str, Any] | None:
        """Get the best configuration found during optimization."""
        return self._csm.best_config  # type: ignore[no-any-return]

    @property
    def current_config(self) -> dict[str, Any]:
        """Get the configuration this function uses when called."""
        return self._csm.current_config  # type: ignore[no-any-return]

    def _maybe_auto_load_config(self) -> None:
        """Auto-load configuration if requested. Delegates to ConfigStateManager."""
        self._csm.maybe_auto_load_config()

    def set_config(self, config: dict[str, Any]) -> None:
        """Set current configuration manually.

        An explicit user call with the values in hand: it does not verify stored
        identity (``config_id`` / ``function_ref`` / environment) of anything.
        """
        self._csm.set_config(config)

    def clear_override(self) -> bool:
        """Clear a sticky set_config/apply_best_config override."""
        return self._csm.clear_override()  # type: ignore[no-any-return]

    @property
    def best_config_snapshot(self):
        """Return the active immutable best-config snapshot."""
        return self._csm.best_config_snapshot

    def apply_best_config(self, results: OptimizationResult | None = None) -> bool:
        """Apply best configuration from optimization results.

        An explicit user call with the result in hand: it does not verify the stored
        identity (``config_id`` / ``function_ref`` / environment) of ``results``.

        Promotion takes the same exclusive per-wrapper slot as an
        ``optimize(apply=True)`` run and holds it across the commit, so it is
        atomic with run admission: while an applying run or another promotion
        holds the slot it raises
        :class:`~traigent.utils.exceptions.OverlappingOptimizationError`, and
        no applying run is admitted until this commit has returned.
        """
        self._acquire_exclusive_slot("promotion")
        try:
            return self._commit_best_config(results)
        finally:
            self._release_exclusive_slot()

    def _commit_best_config(self, results: OptimizationResult | None = None) -> bool:
        """Apply ``results`` to this wrapper without the advancing-run guard.

        Used by the advancing run itself, which owns the guard.
        """
        return self._csm.apply_best_config(  # type: ignore[no-any-return]
            results,
            get_wrapped_func=lambda: self._wrapped_func,
            set_wrapped_func=lambda f: setattr(self, "_wrapped_func", f),
        )

    # ------------------------------------------------------------------
    # Advancing run / promotion exclusivity: at most one of an
    # ``optimize(apply=True)`` run or an ``apply_best_config`` promotion may
    # hold a wrapper's exclusive slot at a time -- the one that changes what
    # the wrapper serves.
    # ------------------------------------------------------------------

    def _acquire_exclusive_slot(self, holder: str) -> None:
        """Claim this wrapper's single exclusive slot, or refuse.

        ``holder`` is ``"run"`` (an ``optimize(apply=True)`` run) or
        ``"promotion"`` (an ``apply_best_config`` commit). Both change what the
        wrapper serves, so at most one of them may hold the slot at a time.
        """
        name = self.func.__name__
        with _RUN_GUARD_LOCK:
            current = self.__dict__.get("_exclusive_slot")
            if current is not None:
                if current == "run":
                    what = "an optimize(apply=True) run is already in flight on it"
                else:
                    what = "a promotion (apply_best_config) is being committed to it"
                if holder == "run":
                    message = (
                        f"Cannot start optimize() on {name!r}: {what}. Two runs or "
                        "promotions that both apply a winner to the same wrapper race "
                        "(the last to finish silently replaces the first), so only one "
                        "may hold the wrapper at a time. Wait for it to finish."
                    )
                else:
                    message = (
                        f"Cannot apply a configuration to {name!r}: {what}, and it "
                        "would overwrite this one. Wait for it to finish, then call "
                        "apply_best_config(result)."
                    )
                raise OverlappingOptimizationError(
                    message,
                    current_state=OptimizationState.OPTIMIZING.name,
                    expected_states=[
                        OptimizationState.UNOPTIMIZED.name,
                        OptimizationState.OPTIMIZED.name,
                        OptimizationState.ERROR.name,
                    ],
                    details={"slot_holder": current, "requested_by": holder},
                )
            self.__dict__["_exclusive_slot"] = holder

    def _release_exclusive_slot(self) -> None:
        with _RUN_GUARD_LOCK:
            self.__dict__["_exclusive_slot"] = None

    def _begin_advancing_run(self) -> None:
        """Claim the exclusive slot for an ``optimize(apply=True)`` run."""
        self._acquire_exclusive_slot("run")

    def _end_advancing_run(self) -> None:
        self._release_exclusive_slot()

    def export_config(
        self,
        path: str | Path,
        *,
        format: str = "slim",  # noqa: A002
        include_metadata: bool = True,
    ) -> Path:
        """Export the best configuration to a file."""
        return self._csm.export_config(  # type: ignore[no-any-return]
            path, format=format, include_metadata=include_metadata
        )

    def export_best_config(
        self,
        directory: str | Path = ".traigent/best-configs",
        *,
        config_id: str | None = None,
        include_metadata: bool = True,
    ) -> Path:
        """Export the best configuration as a canonical repo runtime spec."""
        return self._csm.export_best_config(  # type: ignore[no-any-return]
            directory, config_id=config_id, include_metadata=include_metadata
        )

    def publish_best_config(self, *, target: str = "cloud") -> dict[str, Any]:
        """Publish the best config to a durable remote target when supported."""
        return self._csm.publish_best_config(target=target)  # type: ignore[no-any-return]

    def _load_config_from_path(self, path: str) -> dict[str, Any] | None:
        """Load config from a file path. Delegates to ConfigStateManager."""
        return self._csm._load_config_from_path(path)  # type: ignore[no-any-return]

    def _find_latest_config_path(self) -> str | None:
        """Find the latest saved config path. Delegates to ConfigStateManager."""
        return self._csm._find_latest_config_path()  # type: ignore[no-any-return]

    def cleanup(self, *, preserve_config: bool = True) -> None:
        """Clean up optimization artifacts to free memory.

        Call this after you're done analyzing optimization results
        and no longer need the trial history. This is useful for
        long-running services to prevent memory leaks.

        Args:
            preserve_config: If True (default), keeps the best_config applied.
                If False, reverts to default_config.

        Example:
            # After optimization and analysis
            result = my_func.optimize(...)
            analyze_results(result)

            # Clean up to free memory, but keep best config
            my_func.cleanup()

            # Or reset completely
            my_func.cleanup(preserve_config=False)
        """
        # Clear optimization history
        self._optimization_history.clear()
        self._optimization_results = None

        # Clear any accumulated stats
        if hasattr(self, "_stats"):
            self._stats.clear()

        # Clear metrics cache if present
        if hasattr(self, "_metrics_cache"):
            self._metrics_cache.clear()

        # Optionally revert config
        if not preserve_config:
            self._current_config = self.default_config.copy()
            self._best_config = None
            self._state = OptimizationState.UNOPTIMIZED
            self._setup_function_wrapper()

        # Clean provider state if provider supports it
        if hasattr(self, "_config_provider") and self._config_provider:
            if hasattr(self._config_provider, "cleanup"):
                self._config_provider.cleanup()

        logger.debug(f"Cleaned up optimization artifacts for {self.func.__name__}")

    def reset(self) -> None:
        """Fully reset the function to its initial state.

        This clears all optimization history, reverts to default_config,
        and sets state to UNOPTIMIZED. Use this to run a fresh optimization.

        Equivalent to calling cleanup(preserve_config=False).

        Example:
            # Run optimization
            result1 = my_func.optimize(...)

            # Reset for a new optimization run
            my_func.reset()

            # Run fresh optimization
            result2 = my_func.optimize(...)
        """
        self.cleanup(preserve_config=False)
        logger.info(f"Reset {self.func.__name__} to initial state")

    @property
    def configuration_space(self) -> dict[str, Any]:
        """Get configuration space."""
        return self._configuration_space

    @configuration_space.setter
    def configuration_space(self, value: dict[str, Any]) -> None:
        """Set configuration space with validation."""
        if value:
            validate_config_space(value)
        self._configuration_space = value or {}

    def __repr__(self) -> str:
        """String representation of optimized function."""
        return (
            f"OptimizedFunction({self.func.__name__}, "
            f"objectives={self.objectives}, "
            f"config_space_size={len(self.configuration_space)}, "
            f"optimized={self._optimization_results is not None})"
        )

    @property
    def __name__(self) -> str:
        """Get function name."""
        return getattr(self.func, "__name__", "OptimizedFunction")

    @property
    def experiment_name(self) -> str:
        """Resolved AGENT identity used for portal/storage and cohort grouping.

        Despite the name (kept for back-compatibility), this identifies the agent,
        not an individual run: the portal groups optimization history by
        (agent, evaluation dataset), so this value decides which runs share a
        history. Per-run intent belongs in ``run_title`` / ``run_description``.

        Resolution order (highest to lowest priority):
        1. ``agent_name`` (preferred) or ``experiment_name`` (deprecated alias) passed
           to ``@traigent.optimize()`` — collapsed to one value by decorators.py and
           stored in ``_experiment_name``; ``agent_name`` wins if both are given.
        2. ``TRAIGENT_EXPERIMENT_NAME`` environment variable — checked at access time, so
           setting it after decoration still takes effect.
        3. Self-describing default precomputed at decoration time (func name + objectives + knobs)
           — stored in ``_default_experiment_name``.
        4. Decorated function's ``__name__`` (bare fallback when no objectives/knobs exist).
        """
        return self._identity_inputs()[0]

    @property
    def agent_name(self) -> str:
        """Preferred alias of :pyattr:`experiment_name` — the agent's stable identity."""
        return self.experiment_name

    def _adopt_crew_binding(self, orchestrator: Any) -> None:
        """Expose the session's closed crew binding as ``crew_binding`` (``unknown``
        when the run was offline or the backend sent none)."""
        if self.crew_declaration is None:
            return
        from traigent.utils.crew_declaration import UNKNOWN_BINDING

        binding = getattr(orchestrator, "crew_binding", None)
        self.crew_binding = binding if binding is not None else UNKNOWN_BINDING

    @property
    def declared_agent_name(self) -> str | None:
        """Return only an explicit decorator or environment agent identity."""
        return self._identity_inputs()[1]

    @property
    def run_title(self) -> str | None:
        """Author-supplied title for this run ("Check best router model"), if any.

        A label only: it never participates in agent identity or cohort grouping.
        """
        return self._run_title

    @property
    def run_description(self) -> str | None:
        """Author-supplied description of what this run is testing and why, if any."""
        return self._run_description

    @property
    def __doc__(self) -> str | None:  # type: ignore[override]
        """Get function docstring."""
        return getattr(self.func, "__doc__", None)

    def get_doc(self) -> str | None:
        """Get function docstring."""
        return getattr(self.func, "__doc__", None)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Run the function with current configuration."""
        return self(*args, **kwargs)
