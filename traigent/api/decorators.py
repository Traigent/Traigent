"""Main decorator for Traigent SDK.

This module provides the primary @optimize decorator that enables zero-code-change
optimization for any function containing LLM invocations. The decorator automatically
detects and optimizes LLM parameters without requiring any changes to the existing code.
Traceability: CONC-Layer-API CONC-Quality-Usability CONC-Quality-Maintainability CONC-Quality-Compatibility FUNC-API-ENTRY FUNC-INVOKERS REQ-API-001 REQ-INJ-002 SYNC-OptimizationFlow

Examples:
    Basic usage with seamless optimization:

    >>> @traigent.optimize(
    ...     eval_dataset="qa_test.jsonl",
    ...     objectives=["accuracy"],
    ...     configuration_space={
    ...         "model": ["gpt-5.6-terra", "gpt-5.6-sol"],
    ...         "temperature": [0.1, 0.5, 0.9]
    ...     }
    ... )
    ... def answer_question(question: str) -> str:
    ...     llm = OpenAI()  # Parameters will be auto-optimized
    ...     return llm.complete(question)

    Multi-objective optimization with constraints:

    >>> @traigent.optimize(
    ...     eval_dataset="customer_support.jsonl",
    ...     objectives=["accuracy", "cost", "latency"],
    ...     configuration_space={
    ...         "model": ["gpt-5.6-terra", "gpt-5.6-sol", "claude-haiku-4-5-20251001"],
    ...         "temperature": [0.1, 0.3, 0.5, 0.7, 0.9],
    ...         "max_tokens": [100, 500, 1000]
    ...     },
    ...     constraints=[
    ...         lambda config: config["temperature"] < 0.8 if config["model"] == "gpt-5.6-sol" else True,
    ...         lambda config, metrics: metrics.get("cost") is not None
    ...         and metrics["cost"] <= 0.10
    ...     ]
    ... )
    ... def process_ticket(ticket: str) -> str:
    ...     # Your existing code remains unchanged
    ...     return llm_chain.process(ticket)
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import os
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeGuard, TypeVar, cast

if TYPE_CHECKING:
    from traigent.api.config_space import ConfigSpace
    from traigent.api.constraints import BoolExpr, Constraint
    from traigent.api.safety import CompoundSafetyConstraint, SafetyConstraint

# Aliased on purpose. This module imports Traigent's own ``ValidationError`` from
# ``traigent.utils.exceptions`` below, which binds that name for the rest of the
# file, so a bare ``except ValidationError`` here would never catch a pydantic
# failure. There are currently zero ``except ValidationError`` sites in this
# module, so the shadowing is a latent trap for future code rather than a live
# bug; the alias keeps the pydantic class reachable under an unambiguous name.
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictBool
from pydantic import ValidationError as PydanticValidationError
from pydantic import field_validator, model_validator

from traigent.api.functions import _GLOBAL_CONFIG
from traigent.api.parameter_ranges import (
    ParameterRange,
    TextDocument,
    is_inline_param_definition,
    normalize_configuration_space,
)
from traigent.api.types import AgentDefinition
from traigent.cloud.smart_pruning import (
    SmartPruningOptions,  # Public decorator option type.
)
from traigent.cloud.smart_pruning import (
    normalize_smart_pruning_options as _normalize_smart_pruning_options,
)
from traigent.config.parallel import (
    ParallelConfig,
    coerce_parallel_config,
    merge_parallel_configs,
)
from traigent.config.types import (
    ExecutionIntent,
    ExecutionMode,
    InjectionMode,
    ResolvedExecutionPolicy,
    _warn_deprecated_once,
    is_traigent_disabled,
    resolve_execution_policy,
    validate_algorithm_name,
)
from traigent.core.objectives import (
    ObjectiveSchema,
    create_default_objectives,
    normalize_objectives,
)
from traigent.core.optimized_function import (
    _REMOVED_ALIAS_MESSAGES,
    _REMOVED_MOCK_PARAMETERS,
    OptimizedFunction,
    _reject_removed_aliases,
    _reject_removed_strategy_preset,
    _removed_alias_message,
    _removed_mock_parameter_message,
    _without_none_removed_aliases,
)
from traigent.defaults import DEFAULT_MAX_TRIALS
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.security.redaction import redact_mapping_for_log
from traigent.tvl.options import TVLOptions
from traigent.tvl.promotion_gate import PromotionGate
from traigent.tvl.spec_loader import TVLSpecArtifact, load_tvl_spec
from traigent.utils.crew_declaration import validate_crew_declaration
from traigent.utils.exceptions import (
    ConfigurationError,
    TraigentWarning,
    TVLValidationError,
    ValidationError,
)
from traigent.utils.logging import get_logger
from traigent.utils.numeric_validation import validate_positive_int
from traigent.utils.validation import validate_max_trials_value

_OFFLINE_MUST_BE_BOOL = "offline must be a bool"

logger = get_logger(__name__)


__all__ = [
    "EvaluationOptions",
    "InjectionOptions",
    "HybridAPIOptions",
    "ExternalServiceEvaluator",
    "ExecutionOptions",
    "SmartPruningOptions",
    "optimize",
]


class EvaluationOptions(BaseModel):
    """Grouped evaluation settings used by the optimize decorator."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True, extra="forbid", hide_input_in_errors=True
    )

    eval_dataset: (
        str | list[str | dict[str, Any] | EvaluationExample] | Dataset | None
    ) = None
    custom_evaluator: Callable[..., Any] | None = None
    scoring_function: Callable[..., Any] | None = None
    metric_functions: dict[str, Callable[..., Any]] | None = None
    #: Optional identity of an evaluator definition already registered with the
    #: backend. ``evaluator_id`` is a compatibility alias; provide only one of
    #: the two names. Unregistered callable evaluators should omit both and
    #: remain content-addressed by their evaluator fingerprint.
    evaluator_id: str | None = None
    evaluator_definition_id: str | None = None
    #: Coarse task category for the run -- ``multiple_choice``, ``exact_match``,
    #: ``text2sql``, ``code_generation``, ``summarization``, ... The Traigent
    #: service maps it to an evaluator-quality anchor policy (which verifiable
    #: ground truth, if any, an audit of your evaluator may use). You never name
    #: an anchor; unknown values simply resolve to "no anchor". Without this,
    #: the evaluator-quality audit abstains on every run.
    task_type: str | None = None
    #: Optional stable dataset identity for portal history, which groups runs by
    #: (agent, dataset). Keep it the same across content edits and renames of
    #: ``Dataset.name`` (the display label). When omitted, a real
    #: ``Dataset(name=...)`` label is used; anonymous inline examples declare no
    #: identity and show as "Dataset not linked". Stripped; 1-255 characters.
    dataset_id: str | None = None
    #: Optional cheap "surrogate" (pre-screen) scorer applied to the SAME outputs
    #: the primary evaluator already produced, per example. It scores captured
    #: outputs only and NEVER re-executes the decorated function. Same calling
    #: convention as ``scoring_function`` — ``(output, expected_output=None,
    #: example=None)`` — returning a float in [0, 1] (or a dict with
    #: ``surrogate_score``/``score``). Results ride alongside primary metrics as
    #: ``surrogate_score`` and feed the backend's per-evaluator score tensor.
    surrogate_evaluator: Callable[..., Any] | None = None
    #: Optional explicit id for the surrogate descriptor's ``evaluator_id`` (the
    #: key the backend tensor uses for this scorer). When omitted, the id is
    #: derived from the callable's ``__name__``/class name (or ``"surrogate"`` for
    #: anonymous scorers). A runtime ``optimize(surrogate_evaluator_name=...)``
    #: overrides this decorator value.
    surrogate_evaluator_name: str | None = None

    @field_validator("eval_dataset", mode="before")
    @classmethod
    def _eval_dataset_path_to_str(cls, value: Any) -> Any:
        """Accept ``pathlib.Path`` (any ``os.PathLike``) like a str path (#3199)."""
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        return value

    @field_validator("dataset_id", mode="before")
    @classmethod
    def validate_dataset_id(cls, value: Any) -> str | None:
        """Normalize a declared dataset id: stripped, non-blank, at most 255 characters.

        The value is never truncated; an invalid value is rejected instead.

        Args:
            value: The raw ``dataset_id`` supplied by the caller, or ``None``.

        Returns:
            The normalized dataset id, or ``None`` when no id was declared.
        """
        from traigent.cloud.models import normalize_declared_dataset_id

        return normalize_declared_dataset_id(value)

    @model_validator(mode="after")
    def validate_evaluator_identity(self) -> EvaluationOptions:
        """Validate the evaluator identity fields after model construction.

        Returns:
            This ``EvaluationOptions`` instance, unchanged.

        Raises:
            ValueError: If an identity is blank or longer than 200 characters,
                or if both ``evaluator_id`` and ``evaluator_definition_id``
                (aliases of each other) are provided.
        """
        values = [self.evaluator_id, self.evaluator_definition_id]
        for value in values:
            if value is not None and not value.strip():
                raise ValueError("evaluator identity must be a non-blank string")
            if value is not None and len(value.strip()) > 200:
                raise ValueError("evaluator identity must be at most 200 characters")
        if all(values):
            raise ValueError(
                "evaluator_id and evaluator_definition_id are aliases; provide only one"
            )
        return self


class InjectionOptions(BaseModel):
    """Configuration bundle controlling how optimized configs are injected.

    Attributes:
        injection_mode: How to inject config ("context", "parameter", "seamless").
            - "context" (default): Thread-safe contextvars, access via get_config()
            - "parameter": Explicit config param in function signature
            - "seamless": Zero code change, AST transformation
        config_param: Parameter name for injection_mode="parameter".
        auto_override_frameworks: Whether to auto-override framework calls.
        framework_targets: Explicit list of framework classes as dotted
            ``module.ClassName`` paths (for example ``"openai.OpenAI"``). Bare
            names such as ``"OpenAI"`` raise ``ConfigurationError``.
        effectuation: Opt-in executable TVAR effectuation. Defaults to False,
            preserving existing trial-call behavior.

    Note:
        ATTRIBUTE mode was removed in v2.x due to thread-safety issues.
        Use "context" (recommended) or "seamless" instead.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True, extra="forbid", hide_input_in_errors=True
    )

    injection_mode: str | InjectionMode = InjectionMode.CONTEXT
    config_param: str | None = None
    # Default to False - requires traigent-integrations plugin for framework overrides
    # Set to True explicitly when using framework integrations
    auto_override_frameworks: bool = False
    framework_targets: list[str] | None = None
    effectuation: bool = False

    @field_validator("injection_mode", mode="before")
    @classmethod
    def validate_injection_mode(cls, v: str | InjectionMode) -> str | InjectionMode:
        """Validate injection_mode and reject removed modes.

        Args:
            v: The ``injection_mode`` supplied by the caller, as a string or
                an ``InjectionMode`` member.

        Returns:
            The value unchanged when it is not a removed mode.

        Raises:
            ValueError: If ``v`` is a mode removed in v2.x (``"attribute"`` or
                ``"decorator"``).
        """
        if isinstance(v, str) and v in ("attribute", "decorator"):
            raise ValueError(
                f"injection_mode='{v}' has been removed in v2.x. "
                'Use "context" (recommended), "parameter", or "seamless" instead.'
            )
        return v


class HybridAPIOptions(BaseModel):
    """Deprecated compatibility bundle for external-service evaluators."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True, extra="forbid", hide_input_in_errors=True
    )

    endpoint: str | None = None
    tunable_id: str | None = None
    transport: Any | None = None
    transport_type: str = "auto"
    batch_size: int = Field(default=1, ge=1)
    batch_parallelism: int = Field(default=1, ge=1)
    keep_alive: bool = True
    heartbeat_interval: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    auth_header: str | None = Field(default=None, repr=False)
    auto_discover_tvars: bool = False

    @field_validator(
        "batch_size",
        "batch_parallelism",
        "heartbeat_interval",
        "timeout",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric(cls, v: Any) -> Any:
        # Pydantic lax mode accepts True as 1 and '5' as 5; both are typos here.
        if isinstance(v, (bool, str)):
            # Pydantic puts the field name in front of this text.
            raise ValueError("must be a number, not a bool or a string")
        return v


class ExternalServiceEvaluator(BaseModel):
    """Evaluator bundle for external services used by optimization."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True, extra="forbid", hide_input_in_errors=True
    )

    kind: Literal["hybrid_api"] = "hybrid_api"
    hybrid_api: HybridAPIOptions = Field(default_factory=HybridAPIOptions)


def _coerce_winner_stability_reps(value: Any) -> int:
    """Validate the opt-in post-selection winner rerun count (0 = off).

    Shared by the ``ExecutionOptions`` field validator and the direct
    ``@optimize(winner_stability_reps=...)`` path so both spellings enforce the
    same bounds. Bounded to the same ceiling as the TraigentSchema
    ``winner_stability`` contract so a recorded block always fits the wire
    shape.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("winner_stability_reps must be an int")
    if value < 0 or value > 1000:
        raise ValueError("winner_stability_reps must be between 0 (off) and 1000")
    return cast(int, value)


def _coerce_example_timeout(value: Any) -> float | None:
    """Validate the per-example evaluation timeout (``None`` = 60 s default).

    Shared by the ``ExecutionOptions`` field validator and the direct
    ``@optimize(example_timeout=...)`` path. Must be a finite positive number.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("example_timeout must be a positive number or None")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("example_timeout must be a positive number or None")
    return float(value)


class ExecutionOptions(BaseModel):
    """Execution and orchestration preferences for optimization runs.

    Note:
        ``runtime`` and ``js_*`` execution fields were removed with the
        temporary Python-orchestrated JS bridge. The JavaScript SDK is not
        published to npm yet; see docs/guides/js-bridge.md.

    Attributes:
        algorithm: Optimizer selector. ``auto`` (default) resolves to the
            managed optimizer policy, ``grid``/``random`` stay local, and known
            smart algorithms require managed orchestration.
        offline: Force local-only, zero-egress resolution.
        local_storage_path: Path for local result storage.
        minimal_logging: Whether to minimize logging output.
        parallel_config: Configuration for parallel execution.
        max_total_examples: Maximum total examples across all trials.
        samples_include_pruned: Whether to include pruned trials in sample count.
        smart_pruning: Optional cloud-side pruning profile. When configured on a
            managed/cloud run, the SDK reports content-free per-example progress
            to the backend and honors prune decisions.
        reps_per_trial: Number of repetitions per configuration for statistical
            stability. Only the default ``1`` (no repetition) is available in the
            OSS SDK; passing any other value raises ``pydantic.ValidationError`` at
            construction time. Per-configuration repetition requires Traigent
            Enterprise (contact ``sales@traigent.ai``).
        reps_aggregation: How to aggregate metrics across repetitions. Only the
            default ``"mean"`` is available in the OSS SDK; passing any other
            value raises ``pydantic.ValidationError`` at
            construction time. Per-configuration repetition aggregation
            requires Traigent Enterprise (contact ``sales@traigent.ai``).
        example_timeout: Per-example evaluation time limit in seconds (a
            positive number). ``None`` (default) means 60 seconds. It is
            independent of the run-level ``timeout``. An example that exceeds
            it is recorded as a failed example with a "timed out" error
            (quality metrics 0.0, no fabricated cost); timed-out counts are
            shown in the progress line and in trial metadata
            (``timed_out_examples``).
        winner_stability_reps: Opt-in post-selection rerun count for the winning
            configuration. ``0`` (default) is off. When ``> 0``, after selection
            completes the winning config is re-executed that many times on the
            same evaluation set through the normal trial execution path, and a
            ``winner_stability`` block (reps, mean, std, scores, config_hash,
            evaluated_at) is attached to the result metadata. The count you
            choose is a cost choice, not an evidence-derived default; ``3`` is
            accepted only as a low-cost descriptive rerun, and no replicate
            count establishes stability. Measured evidence only — the rerun
            never changes which config wins, adds no gating, must not feed
            contrast selection or any noise floor, and carries no stability
            guarantee. Distinct from the enterprise-gated ``reps_per_trial``
            (which repeats every trial during search); this reruns only the
            already-selected winner.
        require_run_id: Fail session creation early with a ``RunIdMissingError``
            when the backend returns no authoritative ``experiment_run_id``.
            Tri-state: ``None`` (default) leaves the choice to
            ``TRAIGENT_REQUIRE_RUN_ID`` for this run. An explicit ``True`` or
            ``False`` always overrides the environment variable, including
            explicit ``False`` against an environment set to ``true``.
        snapshot_store: Where execution snapshots go. ``None`` (default) is the
            folder ``execution-snapshots`` under the local storage path (by default
            ``~/.traigent/execution-snapshots``), unless the ``TRAIGENT_SNAPSHOTS``
            environment variable or a turned-off ``TRAIGENT_LOG_EXAMPLE_CONTENT``
            turns the default off. ``False`` turns
            snapshots off for this function. A
            :class:`~traigent.snapshot.SnapshotStore` in storage you own is
            always used. The run captures its inputs, including dataset rows,
            prompts and source, in clear text before the first trial and again
            after the last one. The content stays in that storage; a run
            connected to Traigent sends only each snapshot ID with its status
            and reason codes (and, for a rerun, the parent run reference), and
            an offline run sends nothing. A failed or incomplete capture never
            blocks or fails the run: see ``result.snapshot_status`` and
            ``result.snapshot_reasons``. Nothing is deleted automatically.
        snapshot_uncommitted_files: ``True`` (default) stores the project files
            a run loaded exactly as they are, committed or not, in the snapshot
            store. ``False`` leaves out every file git does not track or that
            differs from the commit; the snapshot is then partial.
        snapshot_certificate: Also produce G1 client evidence from the
            snapshots. Requires an explicit ``snapshot_store``. The run is then
            refused with
            :class:`~traigent.utils.exceptions.SnapshotBindingError` before any
            trial if the dataset, evaluator or config space cannot be captured
            or (online) the certificate service is not ready. Besides the start
            snapshot's link (see ``snapshot_store``), only blinded commitments
            are sent to Traigent, and only when you later bind.
        snapshot_g1_deadline_days: Optional co-sign deadline for the G1
            certificate, an integer from 1 to 30 days (the Backend default is 7
            when unset). Requires ``snapshot_certificate=True``.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        hide_input_in_errors=True,
        validate_assignment=True,
    )

    #: Legacy execution option values (``execution_mode``, ``privacy_enabled``,
    #: ``cloud_fallback_policy``, ``hybrid_api_*``) captured by
    #: ``_split_legacy_execution_options`` before the ``extra="forbid"`` check
    #: runs, so they keep working without reopening the door to silently
    #: swallowing genuinely misspelled/unknown keys. Populated only via that
    #: validator; not a public constructor argument.
    _legacy_options: dict[str, Any] = PrivateAttr(default_factory=dict)

    @property
    def legacy_option_values(self) -> dict[str, Any]:
        """Read-only view of the captured legacy execution option values.

        Returns:
            A shallow copy of the legacy option values captured at construction
            time. Adding, removing or replacing top-level entries does not affect
            this object; mutable values inside the copy remain shared with it.
        """
        return dict(self._legacy_options)

    algorithm: str = "auto"
    offline: bool = False
    evaluator: ExternalServiceEvaluator | dict[str, Any] | None = None
    local_storage_path: str | None = None
    minimal_logging: bool = True
    parallel_config: ParallelConfig | dict[str, Any] | None = None
    max_total_examples: int | None = None
    samples_include_pruned: bool = True
    smart_pruning: SmartPruningOptions | dict[str, Any] | None = None
    reps_per_trial: int = 1
    reps_aggregation: str = "mean"
    winner_stability_reps: int = 0
    example_timeout: float | None = None
    require_run_id: bool | None = None
    snapshot_store: Any = None
    snapshot_certificate: StrictBool = False
    snapshot_uncommitted_files: StrictBool = True
    snapshot_g1_deadline_days: int | None = None

    @field_validator("max_total_examples", mode="before")
    @classmethod
    def _validate_max_total_examples(cls, value: Any) -> Any:
        """Reject bool/NaN/inf/non-integral/non-positive before pydantic coerces."""
        if value is None:
            return None
        return validate_positive_int("max_total_examples", value)

    @model_validator(mode="wrap")
    @classmethod
    def _split_legacy_execution_options(
        cls, data: Any, handler: Any
    ) -> ExecutionOptions:
        """Pop tolerated legacy keys before pydantic's ``extra="forbid"`` check.

        ``execution_mode``, ``privacy_enabled``, ``cloud_fallback_policy``, and
        the flat ``hybrid_api_*`` keys are deprecated-but-supported spellings
        that are handled by dedicated resolution logic elsewhere (see
        ``_resolve_execution_bundle_options`` /
        ``_resolve_execution_policy_from_options``). They are removed from the
        payload here — and stashed on ``_legacy_options`` — so that they never
        reach the model's normal field validation. Any other unrecognized key
        is left in place so ``extra="forbid"`` raises a clear
        ``pydantic.ValidationError`` naming the bad key instead of silently
        discarding it.

        Only a Mapping input carries legacy keys (initial construction /
        ``model_validate``). With ``validate_assignment=True`` this wrap
        validator also re-runs on every field assignment with a non-Mapping
        ``data`` (the model instance) — in that case there is nothing new to
        split out, so the existing stash is carried forward instead of being
        clobbered to ``{}`` (which would silently drop the tolerated legacy
        keys the caller already supplied).
        """
        carried_stash: dict[str, Any] | None = getattr(data, "_legacy_options", None)
        legacy_options: dict[str, Any] = {}
        is_mapping_input = isinstance(data, Mapping)
        if is_mapping_input:
            data = dict(data)
            _reject_removed_js_bridge_options(data)
            _warn_for_legacy_execution_options(set(data))
            if isinstance(data.get("evaluator"), HybridAPIOptions):
                import warnings

                warnings.warn(
                    "HybridAPIOptions as an evaluator is deprecated. Pass an "
                    "ExternalServiceEvaluator or evaluator options dict instead.",
                    DeprecationWarning,
                    stacklevel=4,
                )
                data["evaluator"] = ExternalServiceEvaluator(
                    hybrid_api=data["evaluator"]
                )
            legacy_hybrid_values = {
                option_key: data[legacy_key]
                for legacy_key, option_key in _LEGACY_HYBRID_API_OPTION_MAP.items()
                if legacy_key in data
            }
            if legacy_hybrid_values:
                HybridAPIOptions.model_validate(legacy_hybrid_values)
            for key in _LEGACY_EXECUTION_OPTION_KEYS:
                if key in data:
                    legacy_options[key] = data.pop(key)
        model = handler(data)
        if is_mapping_input:
            model._legacy_options = legacy_options
        elif carried_stash:
            # Field-assignment path (validate_assignment=True): preserve the
            # legacy keys captured at construction time.
            model._legacy_options = dict(carried_stash)
        return cast(ExecutionOptions, model)

    @field_validator("reps_per_trial")
    @classmethod
    def _reject_non_default_reps_per_trial(cls, v: int) -> int:
        # Per-configuration repetition is enterprise-gated; fail at the contract
        # boundary (construction) instead of late at runtime so callers see the
        # gate before the @optimize decorator is applied.
        if v != 1:
            raise ValueError(
                "reps_per_trial != 1 is not available in this version. "
                "Per-configuration repetitions for statistical stability "
                "require Traigent Enterprise. Contact sales@traigent.ai."
            )
        return v

    @field_validator("example_timeout", mode="before")
    @classmethod
    def _validate_example_timeout(cls, v: Any) -> float | None:
        return _coerce_example_timeout(v)

    @field_validator("winner_stability_reps")
    @classmethod
    def _validate_winner_stability_reps(cls, v: int) -> int:
        # Post-selection winner rerun count. 0 = off (default). NOT
        # enterprise-gated: unlike reps_per_trial (per-trial repetition during
        # search), this reruns only the already-selected winner and never
        # affects selection.
        return _coerce_winner_stability_reps(v)

    @field_validator("algorithm")
    @classmethod
    def _validate_algorithm(cls, v: str) -> str:
        return cast(str, validate_algorithm_name(v))

    @field_validator("snapshot_store")
    @classmethod
    def _validate_snapshot_store(cls, v: Any) -> Any:
        if v is None or v is False:
            return v
        # Imported late: only a run that is given a store needs the package.
        from traigent.snapshot.store import require_store

        return require_store(v)

    @field_validator("snapshot_g1_deadline_days", mode="before")
    @classmethod
    def _validate_snapshot_g1_deadline_days(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 30:
            raise ValueError(
                "snapshot_g1_deadline_days must be an integer from 1 to 30"
            )
        return v

    @model_validator(mode="after")
    def _validate_snapshot_certificate_options(self) -> ExecutionOptions:
        if self.snapshot_certificate and (
            self.snapshot_store is None or self.snapshot_store is False
        ):
            raise ValueError("snapshot_certificate requires snapshot_store")
        if self.snapshot_g1_deadline_days is not None and not self.snapshot_certificate:
            raise ValueError(
                "snapshot_g1_deadline_days requires snapshot_certificate=True"
            )
        return self

    @field_validator("offline")
    @classmethod
    def _validate_offline(cls, v: bool) -> bool:
        if not isinstance(v, bool):
            raise ValueError(_OFFLINE_MUST_BE_BOOL)
        return v

    @field_validator("reps_aggregation")
    @classmethod
    def _reject_non_default_reps_aggregation(cls, v: str) -> str:
        if v != "mean":
            raise ValueError(
                "reps_aggregation != 'mean' is not available in this version. "
                "Per-configuration repetition aggregation requires Traigent "
                "Enterprise. Contact sales@traigent.ai."
            )
        return v


BundleModel = TypeVar("BundleModel", bound=BaseModel)
# ParamSpec / TypeVar for the @optimize decorator's generic return type.
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _is_same_named_twin[BundleModel: BaseModel](
    value: Any, model_cls: type[BundleModel]
) -> bool:
    """Is ``value`` an instance of a *same-named twin* of ``model_cls``?

    A twin is a second class object built from the same source class statement:
    identical ``__qualname__``, identical defining module name, but a different
    object, so ``isinstance(value, model_cls)`` is ``False``. The producer is
    ``importlib.reload`` — reload re-executes the module body in the *same*
    module object, minting brand-new class objects and rebinding the module
    attributes, while every caller that already did ``from
    traigent.api.decorators import ExecutionOptions`` keeps the pre-reload class.
    A notebook running ``%autoreload``, a plugin that reloads SDK modules, and
    the "reimport the module to pick up the env-var change" pattern all land a
    user here holding a perfectly valid bundle object, with nothing in the
    message to tell them what went wrong.

    Deliberately narrow: the value must still be a pydantic model, and the name
    and module basename must match exactly. Duck-typed objects, unrelated
    models, ``str`` and ``list`` are NOT twins and must keep raising
    ``TypeError``.
    """
    if not isinstance(value, BaseModel):
        return False
    value_cls = type(value)
    if value_cls.__qualname__ != model_cls.__qualname__:
        return False
    return (
        value_cls.__module__.rsplit(".", 1)[-1]
        == model_cls.__module__.rsplit(".", 1)[-1]
    )


def _replayable_legacy_inputs[BundleModel: BaseModel](
    value: BaseModel, model_cls: type[BundleModel]
) -> dict[str, Any]:
    """The deprecated *inputs* a twin recorded, for the live model to re-validate.

    ``ExecutionOptions`` keeps the tolerated legacy spellings
    (``execution_mode``, ``privacy_enabled``, ``cloud_fallback_policy``, the flat
    ``hybrid_api_*`` keys) in the ``_legacy_options`` ``PrivateAttr``, filled by
    the ``_split_legacy_execution_options`` wrap validator and read back through
    ``legacy_option_values``. They are constructor *inputs*, not derived state,
    so a rebuild can put them back in the payload and let the live wrap
    validator populate the stash itself. That is the point: the rebuilt object's
    private state is *derived* by the live validators from the original inputs —
    including ``HybridAPIOptions.model_validate``, which rejects e.g.
    ``hybrid_api_batch_size=0`` — instead of being transplanted out of the old
    object's ``__dict__``/``__pydantic_private__``. Nothing private is copied,
    no unknown private key is imported, and the two instances share no mutable
    state.

    Only this one documented stash is replayed. A model without the
    ``_legacy_options`` private attribute contributes nothing.
    """
    if "_legacy_options" not in getattr(model_cls, "__private_attributes__", {}):
        return {}
    recorded = getattr(value, "legacy_option_values", None)
    if not isinstance(recorded, Mapping):
        return {}
    return dict(recorded)


def _revalidate_same_named_twin[BundleModel: BaseModel](
    value: BaseModel, model_cls: type[BundleModel], parameter_name: str
) -> BundleModel:
    """Rebuild a twin instance as a real ``model_cls``, or raise ``TypeError``.

    The name/module match alone is not enough to trust the object — a twin from
    a genuinely different version of the class could carry different fields. So
    the inputs are re-validated through the live ``model_cls``, which re-runs
    every validator and the models' ``extra="forbid"``: a structurally wrong
    twin still fails, an out-of-range legacy value still fails, and what is
    returned is an instance of the class the rest of the decorator actually uses.

    Field values are taken from ``__dict__`` rather than ``model_dump()`` on
    purpose: these bundles set ``arbitrary_types_allowed=True`` and hold live
    objects (``ParallelConfig``, an evaluator instance, callables), which
    ``model_dump()`` would try to serialize.

    Known limits, both of them pre-existing gaps in this tolerance rather than
    regressions. Only the *outer* model is rebuilt, so a nested value that is
    itself an instance of a reloaded type (an evaluator instance, say) keeps its
    old class identity and is still unsupported. And raw field names are not a
    general answer for models that rely on validation aliases, computed fields,
    or non-default serialization settings; none of the bundles coerced here use
    those today.
    """
    payload: dict[str, Any] = dict(value.__dict__)
    extra = getattr(value, "__pydantic_extra__", None)
    if extra:
        payload.update(extra)
    for key, legacy_value in _replayable_legacy_inputs(value, model_cls).items():
        # A real field of the live class always wins over a replayed legacy
        # spelling of the same name (they are disjoint in every bundle today).
        payload.setdefault(key, legacy_value)
    try:
        rebuilt = cast(BundleModel, model_cls.model_validate(payload))
    except PydanticValidationError as exc:
        raise TypeError(
            f"{parameter_name} was given an instance of "
            f"{type(value).__qualname__} that came from a different import of "
            f"{model_cls.__module__} (a reloaded module), and its values "
            f"do not validate against this one: {exc}"
        ) from exc
    # The rebuild passed every field, so pydantic marked all of them as set.
    # Restore the twin's own explicitness: ``_explicit_bundle_value`` relies on
    # ``model_fields_set`` to tell a caller-set value from a default (#2540).
    live_fields = set(model_cls.model_fields)
    rebuilt.__pydantic_fields_set__ = {
        name for name in value.model_fields_set if name in live_fields
    }
    return rebuilt


def _coerce_bundle[BundleModel: BaseModel](
    value: Any, model_cls: type[BundleModel], parameter_name: str
) -> BundleModel | None:
    if value is None:
        return None
    if isinstance(value, model_cls):
        return value
    if isinstance(value, dict):
        if model_cls is ExecutionOptions:
            _reject_removed_js_bridge_options(value)
        return cast(BundleModel, model_cls.model_validate(value))
    if _is_same_named_twin(value, model_cls):
        return _revalidate_same_named_twin(value, model_cls, parameter_name)
    raise TypeError(
        f"{parameter_name} must be a dict or {model_cls.__name__}, got {type(value).__name__}"
    )


def _validate_custom_evaluator_signature(evaluator: Callable[..., Any]) -> None:
    """Validate that custom_evaluator has the expected signature.

    The custom_evaluator must accept (func, config, example) and return ExampleResult.
    This catches interface mismatches early at decoration time.

    Args:
        evaluator: The custom evaluator callable to validate.

    Raises:
        ValidationError: If the evaluator signature doesn't match expectations.
    """
    # Get the callable to inspect (handle both functions and class instances)
    if callable(evaluator) and not inspect.isfunction(evaluator):
        # It's a class instance with __call__, inspect the __call__ method
        # Note: We're accessing __call__ for signature inspection, not testing callability
        callable_to_check = getattr(evaluator, "__call__", evaluator)  # noqa: B004
    else:
        callable_to_check = evaluator

    try:
        sig = inspect.signature(callable_to_check)
    except (ValueError, TypeError):
        # Can't inspect signature (e.g., built-in), skip validation
        logger.debug(
            "Could not inspect custom_evaluator signature, skipping validation"
        )
        return

    params = list(sig.parameters.values())

    # Filter out 'self' for bound methods
    if params and params[0].name == "self":
        params = params[1:]

    # Check parameter count (must accept at least 3: func, config, example)
    required_params = [
        p
        for p in params
        if p.default is inspect.Parameter.empty
        and p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]

    param_names = [p.name for p in params]
    metric_evaluator_params = {"prediction", "expected", "input_data"}
    has_metric_evaluator_signature = metric_evaluator_params <= set(param_names)

    # Error if signature looks like metric evaluator (has prediction, expected, input_data)
    if has_metric_evaluator_signature:
        raise ValidationError(
            f"custom_evaluator signature mismatch.\n\n"
            f"Expected: custom_evaluator(func, config, example) -> ExampleResult\n"
            f"Got:      {evaluator.__class__.__name__}({', '.join(param_names)})\n\n"
            f"This looks like a metric evaluator. Did you mean to use:\n"
            f"    evaluation=EvaluationOptions(\n"
            f"        metric_functions={{'accuracy': my_evaluator}}\n"
            f"    )\n"
            f"instead of:\n"
            f"    evaluation=EvaluationOptions(\n"
            f"        custom_evaluator=my_evaluator\n"
            f"    )"
        )

    if len(required_params) < 3:
        raise ValidationError(
            f"custom_evaluator must accept (func, config, example), "
            f"got {len(required_params)} required parameters: {param_names}"
        )

    # Warn if parameter names suggest wrong interface (but don't error)
    suspicious_names = {"prediction", "expected", "input_data", "output", "response"}
    found_suspicious = suspicious_names & set(param_names)
    if found_suspicious:
        logger.warning(
            "custom_evaluator parameter names %s suggest metric evaluator interface. "
            "custom_evaluator expects (func, config, example), not (prediction, expected, input_data). "
            "Did you mean to use metric_functions instead?",
            found_suspicious,
        )


def _validate_surrogate_evaluator_signature(surrogate: Callable[..., Any]) -> None:
    """Validate a surrogate (pre-screen) evaluator at decoration time.

    A surrogate SCORES already-captured outputs — it must accept the output as
    its first argument (like ``scoring_function``), and must NOT look like a
    func-executor (``func, config, example``) which would imply re-execution.

    Raises:
        ValidationError: If not callable, or the signature looks like a
            func-executor / cannot accept the captured output.
    """
    if not callable(surrogate):
        raise ValidationError("surrogate_evaluator must be callable")

    if inspect.isfunction(surrogate) or inspect.ismethod(surrogate):
        callable_to_check: Any = surrogate
    else:
        callable_to_check = getattr(surrogate, "__call__", surrogate)  # noqa: B004

    try:
        sig = inspect.signature(callable_to_check)
    except (ValueError, TypeError):
        logger.debug(
            "Could not inspect surrogate_evaluator signature, skipping validation"
        )
        return

    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        params = params[1:]

    param_names = {p.name for p in params}
    if {"func", "config"} <= param_names:
        raise ValidationError(
            "surrogate_evaluator scores already-captured outputs and must not "
            "re-execute the decorated function.\n\n"
            "Expected: surrogate_evaluator(output, expected_output=None, example=None) "
            "-> float in [0, 1]\n"
            f"Got:      ({', '.join(p.name for p in params)})\n\n"
            "This looks like a custom_evaluator (func, config, example). A "
            "surrogate is a cheap scorer of outputs, like scoring_function."
        )

    accepts_output = any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
        for p in params
    )
    if not accepts_output:
        raise ValidationError(
            "surrogate_evaluator must accept the captured output as its first "
            "argument, e.g. surrogate_evaluator(output, expected_output=None, "
            "example=None)."
        )


def _warn_context_mode_param_shadowing(
    func: Callable[..., Any],
    configuration_space: Any,
    injection_mode: Any,
    config_param: str | None,
) -> None:
    """Warn when a CONTEXT-mode config space can never affect the wrapped function.

    In the default ``injection_mode=InjectionMode.CONTEXT`` the optimizer does
    **not** override function parameters — the per-trial config lives in
    contextvars and must be read via ``traigent.get_config()``. Two shapes make
    the sweep a silent no-op, so the optimizer reports a confident "best config"
    for knobs that never actually varied (a phantom best_config):

    1. **Param shadowing (issue #1372):** the function already declares the tuned
       knobs as parameters (the common "wrap a pre-existing agent function" shape)
       and never reads ``get_config()`` — every trial receives the signature
       defaults.
    2. **Naive default (no overlap):** a knob (e.g. ``temperature``) is hardcoded
       in the body and is neither a parameter nor read via ``get_config()`` — every
       trial runs identically.

    Both emit a loud warning so the no-op is not silent. It is advisory (never
    raises): a function that reads ``get_config()``/``get_trial_config()``/
    ``current_config`` is detected and skipped (substring scan: an aliased import
    such as ``from traigent import get_trial_config as gtc`` is not recognised).
    When the source is unintrospectable (lambda / C-extension /
    notebook), the naive-default case is skipped rather than warned to avoid false
    positives (best-effort — noted limitation).
    """
    # Only CONTEXT mode shadows parameters; PARAMETER/SEAMLESS inject explicitly.
    if injection_mode not in (InjectionMode.CONTEXT, "context"):
        return
    if not configuration_space:
        return
    try:
        config_keys = set(configuration_space.keys())
    except AttributeError:
        return
    if not config_keys:
        return

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - unintrospectable callable
        return

    param_names = {
        name
        for name, p in sig.parameters.items()
        if p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    if config_param:
        param_names.discard(config_param)

    # Best-effort source scan (lifted out of the param-overlap gate so it also
    # covers the no-overlap phantom case below). If the body reads the per-trial
    # config, CONTEXT injection is working as intended and no warning applies —
    # regardless of whether the knobs also shadow parameters. When the source is
    # unavailable (lambda / C-extension / notebook / frozen), we cannot tell, so
    # ``source_available`` gates the phantom warning to avoid false positives.
    reads_config = False
    source_available = True
    try:
        source = inspect.getsource(func)
        # Public in-trial accessors: get_config(), get_trial_config() (#2476),
        # get_current_config() / .current_config (matched by "current_config").
        # Substring match, so an aliased import (``as gtc``) is not recognised.
        reads_config = any(
            accessor in source
            for accessor in ("get_config", "get_trial_config", "current_config")
        )
    except (OSError, TypeError):  # pragma: no cover - source unavailable
        source_available = False

    if reads_config:
        return

    import warnings

    func_name = getattr(func, "__name__", repr(func))

    shadowed = sorted(config_keys & param_names)
    if shadowed:
        # #1372: knobs are declared as parameters but CONTEXT never overrides
        # them, so every trial gets the signature defaults.
        message = (
            f"@traigent.optimize: the tuned variable(s) {shadowed} are declared as "
            f"parameters of '{func_name}', but injection_mode is CONTEXT (the default), "
            f"which does NOT override function parameters. Unless the body reads "
            f"traigent.get_config() or traigent.get_trial_config(), every trial will "
            f"run with the signature defaults and the optimization will silently sweep "
            f"nothing (a false-positive 'best config'). To actually vary {shadowed}: "
            f"read them via traigent.get_config() or traigent.get_trial_config() "
            f'inside the function, or use injection_mode="seamless" (zero code change) / '
            f'injection_mode="parameter".'
        )
        warnings.warn(message, UserWarning, stacklevel=3)
        logger.warning("%s", message)
        return

    # Phantom best_config (issue #1372 sibling): the tuned knobs are NEITHER
    # function parameters NOR read via get_config()/get_trial_config()/
    # current_config, yet a non-empty configuration_space was provided under
    # CONTEXT mode. In CONTEXT mode the per-trial config is delivered only
    # through those accessors;
    # a body that never reads it runs every trial identically, so the optimizer
    # reports a confident "best config" for a sweep that never varied anything.
    # Only warn when we could actually confirm the body reads no config — if the
    # source was unavailable we cannot know, so stay silent (graceful degrade).
    if not source_available:
        return
    all_knobs = sorted(config_keys)
    message = (
        f"@traigent.optimize: injection_mode is CONTEXT (the default) and a "
        f"configuration_space was provided ({all_knobs}), but '{func_name}' neither "
        f"reads traigent.get_config() / traigent.get_trial_config() nor accepts the "
        f"tuned variable(s) as parameters. In CONTEXT mode the per-trial config is "
        f"delivered only through those accessors; since the body never reads it, "
        f"every trial runs identically and the optimizer will report a confident "
        f"'best config' for a sweep that never varied anything (a phantom "
        f"best_config). To actually apply the config: read the knob(s) via "
        f"traigent.get_config() or traigent.get_trial_config() inside the function, "
        f'or use injection_mode="seamless" (zero code change) / '
        f'injection_mode="parameter".'
    )
    warnings.warn(message, UserWarning, stacklevel=3)
    logger.warning("%s", message)


def _count_configurations(configuration_space: Any) -> int:
    """Count the configurations a space enumerates, or 0 when unknowable.

    Companion to ``OptimizedFunction._estimate_search_space_size``. Only sized
    collections (list / tuple / set) are countable; a typed-dict parameter is
    deliberately reported as 0 ("unknown") so callers stay silent rather than
    guess. An empty collection is likewise 0 rather than 1 - it is invalid, not
    degenerate, and ``validate_config_space`` raises on it a moment later.
    """
    if not isinstance(configuration_space, dict) or not configuration_space:
        return 0

    total = 1
    for values in configuration_space.values():
        if isinstance(values, (list, tuple, set)) and values:
            total *= len(values)
        else:
            return 0
    return total


def _warn_degenerate_configuration_space(
    func: Callable[..., Any], configuration_space: Any
) -> None:
    """Warn when the whole space enumerates exactly one configuration (#2021).

    The predicate is deliberately about the space *as a whole*, not about any
    individual knob. Pinning one knob while sweeping others ("pin one, sweep
    another") is a documented, supported pattern - e.g.
    ``examples/core/rag-optimization/run.py`` pins ``temperature`` and still
    enumerates 12 real configurations - so a per-knob check would nag on correct
    code. Only when *no* parameter offers a second value does the run become a
    no-op: exactly one configuration exists, and the "best" it reports was never
    compared against anything.

    Advisory only (never raises). The message names the wrapped function so that
    Python's default warning filter - which dedups on
    ``(message, category, module, lineno)`` - cannot collapse the warnings of
    two different decorated functions into one.
    """
    if _count_configurations(configuration_space) != 1:
        return

    import warnings

    func_name = getattr(func, "__name__", repr(func))
    # Sort by ``str`` so a non-string parameter name cannot raise here; that is
    # the validator's error to report, not this advisory warning's.
    pinned = redact_mapping_for_log(
        {
            name: next(iter(values))
            for name, values in sorted(
                configuration_space.items(), key=lambda kv: str(kv[0])
            )
        }
    )
    message = (
        f"@traigent.optimize: the configuration_space for '{func_name}' pins every "
        f"tuned variable to a single value ({pinned}), so it enumerates exactly one "
        f"configuration. There is nothing to compare: the run will report that lone "
        f"configuration as the 'best' one by construction, not by measurement. Give "
        f"at least one parameter a second value to make this a real search - for "
        f"example {{'{next(iter(pinned))}': [...two or more values...]}}."
    )
    warnings.warn(message, TraigentWarning, stacklevel=3)
    logger.warning("%s", message)


# A numeric knob whose whole span is under this fraction of its canonical
# range (or, for knobs without a preset, of its own magnitude) offers no
# distinguishable choice (#2025).
_NEAR_IDENTICAL_SPAN_FRACTION = 0.01
_NEAR_IDENTICAL_RELATIVE_FALLBACK = 0.001
_NEAR_IDENTICAL_FLOAT_TOLERANCE = 1e-9


def _plain_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _canonical_span(name: Any) -> float | None:
    """Span of the canonical preset range for knob *name*, if one exists."""
    from traigent.config_generator.presets.range_presets import get_preset_range

    if not isinstance(name, str):
        return None
    preset = get_preset_range(name)
    kwargs = (preset or {}).get("kwargs") or {}
    low, high = kwargs.get("low"), kwargs.get("high")
    if (
        preset
        and preset.get("range_type") == "Range"
        and _plain_number(low)
        and _plain_number(high)
        and high > low
    ):
        return float(high - low)
    return None


def _distinct_knob_values(values: Any) -> list[Any]:
    distinct: list[Any] = []
    for value in values:
        if not any(
            isinstance(value, bool) == isinstance(seen, bool) and value == seen
            for seen in distinct
        ):
            distinct.append(value)
    return distinct


def _near_identical_gap_problem(name: Any, distinct: list[Any]) -> str | None:
    """Describe the first pair of numeric values too close to separate trials."""
    floats = sorted(float(v) for v in distinct)
    canonical = _canonical_span(name)
    for low, high in zip(floats, floats[1:], strict=False):
        if canonical is not None:
            floor = canonical * _NEAR_IDENTICAL_SPAN_FRACTION
        else:
            floor = max(abs(low), abs(high)) * _NEAR_IDENTICAL_RELATIVE_FALLBACK
        # Tolerance absorbs float error (0.71 - 0.70 is 0.010000000000000009).
        if high - low <= floor * (1 + _NEAR_IDENTICAL_FLOAT_TOLERANCE):
            return (
                f"'{name}' has values only {high - low:g} apart, a very "
                f"narrow gap that may not separate the trials"
            )
    return None


def _knob_variation_problems(name: Any, values: Any) -> list[str]:
    """Closed-form descriptions of why a list knob cannot vary usefully."""
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        return []
    problems: list[str] = []
    distinct = _distinct_knob_values(values)
    if len(distinct) < len(values):
        problems.append(
            f"'{name}' lists {len(values)} values but only {len(distinct)} are "
            f"distinct, so the space claims more configurations than it has"
        )
    if len(distinct) >= 2 and all(_plain_number(v) for v in distinct):
        gap_problem = _near_identical_gap_problem(name, distinct)
        if gap_problem is not None:
            problems.append(gap_problem)
    return problems


def _warn_degenerate_knob_variation(
    func: Callable[..., Any], configuration_space: Any
) -> None:
    """Warn about list knobs whose values cannot give a meaningful comparison (#2025).

    Covers duplicate values within one knob and numeric values clustered inside
    a negligible span (1% of the knob's canonical preset range, or 0.1% of the
    magnitude when no preset exists). Advisory only; each message states what it
    costs the user. Complements ``_warn_degenerate_configuration_space``.
    """
    if not isinstance(configuration_space, dict):
        return
    problems: list[str] = []
    for name, values in sorted(configuration_space.items(), key=lambda kv: str(kv[0])):
        try:
            problems.extend(_knob_variation_problems(name, values))
        except Exception:  # advisory only; never block decoration
            logger.debug("knob variation check skipped for %r", name, exc_info=True)
    if not problems:
        return

    import warnings

    func_name = getattr(func, "__name__", repr(func))
    message = (
        f"@traigent.optimize: the configuration_space for '{func_name}' has "
        f"knobs whose values may not differ enough to compare: "
        + "; ".join(problems)
        + ". "
        "Trials built from such values may be indistinguishable; check that "
        "each value is intended, remove duplicates, or widen the span."
    )
    warnings.warn(message, TraigentWarning, stacklevel=3)
    logger.warning("%s", message)


_DEFAULT_SENTINEL = object()


class _AutoAlgorithmDefault(str):
    """The ``algorithm`` default; identity distinguishes "not passed" from "auto"."""

    __slots__ = ()


_AUTO_ALGORITHM_DEFAULT = _AutoAlgorithmDefault("auto")
_AUTO_DETECT_TVARS_MODES = frozenset({"off", "suggest", "apply"})

_OPTIMIZE_DEFAULTS: dict[str, Any] = {
    "eval_dataset": None,
    "objectives": None,
    "configuration_space": None,
    "experiment_name": None,
    "agent_name": None,
    "run_title": None,
    "run_description": None,
    "content_less": None,
    "upload_examples": None,
    "agent_ref": None,
    "environment": None,
    "default_config": None,
    "warm_start_from": None,
    "constraints": None,
    "safety_constraints": None,
    "tvl_spec": None,
    "tvl": None,
    "injection_mode": InjectionMode.CONTEXT,
    "config_param": None,
    "auto_override_frameworks": False,  # Requires traigent-integrations plugin
    "framework_targets": None,
    "effectuation": False,
    "algorithm": "auto",
    "offline": False,
    "evaluator": None,
    "local_storage_path": None,
    "minimal_logging": True,
    "parallel_config": None,
    "max_total_examples": None,
    "samples_include_pruned": True,
    "winner_stability_reps": 0,
    "example_timeout": None,
    "smart_pruning": None,
    "custom_evaluator": None,
    "scoring_function": None,
    "metric_functions": None,
    "evaluation": None,
    "injection": None,
    "execution": None,
    "max_trials": DEFAULT_MAX_TRIALS,
    # NOTE: plateau_window / plateau_epsilon / semantic_saturation are
    # intentionally NOT listed here (issue #1692). They are early-stop
    # runtime-override keys (see _ALLOWED_RUNTIME_OVERRIDE_KEYS) that must
    # flow through `combined_runtime_overrides` -> `_decorator_runtime_overrides`
    # -> the orchestrator's stop-condition config, both at decoration time and
    # at call time. Adding them to _OPTIMIZE_DEFAULTS pulls them into
    # _DIRECT_OPTION_KEYS, which reroutes decorator-time values into the dead
    # `combined_settings` bucket (nothing ever reads combined_settings[...]
    # for these keys) instead of `combined_runtime_overrides`, silently
    # no-op'ing early stopping when configured on the decorator.
    # Multi-agent configuration
    "agents": None,  # Explicit agent definitions
    "agent_prefixes": None,  # Prefix-based agent inference
    "agent_measures": None,  # Agent-to-measures mapping
    "global_measures": None,  # Global (non-agent) measures
    # Config persistence (Phase 1 of optimization-persistency feature)
    "auto_load_best": False,  # Auto-load best config on decoration
    "load_from": None,  # Explicit path to load config from
    "config_id": None,  # Stable best-config identifier
    "best_config_source": "off",  # off|repo|cloud|repo_then_cloud|cloud_then_repo
    "best_config_strict": False,  # Fail startup/refresh on invalid active source
    "best_config_cache_dir": None,  # Local cloud best-config cache
    "best_config_cache_ttl_seconds": 24 * 60 * 60,  # Fresh cache window
    "best_config_stale_ok_ttl_seconds": None,  # Offline stale-cache reuse window
    "enable_auto_load_dev_logs": None,  # Back-compat dev-log auto-load toggle
    # Tuned variable auto-detection
    "auto_detect_tvars": False,  # Log suggestions when no configuration_space is set
    "auto_detect_tvars_mode": None,  # "off" | "suggest" | "apply"
    "auto_detect_tvars_min_confidence": "medium",  # "high" | "medium" | "low"
    "auto_detect_tvars_include": None,  # Optional names to include
    "auto_detect_tvars_exclude": None,  # Optional names to exclude
}

_LEGACY_HYBRID_API_OPTION_MAP = {
    "hybrid_api_endpoint": "endpoint",
    "tunable_id": "tunable_id",
    "hybrid_api_transport": "transport",
    "hybrid_api_transport_type": "transport_type",
    "hybrid_api_batch_size": "batch_size",
    "hybrid_api_batch_parallelism": "batch_parallelism",
    "hybrid_api_keep_alive": "keep_alive",
    "hybrid_api_heartbeat_interval": "heartbeat_interval",
    "hybrid_api_timeout": "timeout",
    "hybrid_api_auth_header": "auth_header",
    "hybrid_api_auto_discover_tvars": "auto_discover_tvars",
}
_LEGACY_EXECUTION_OPTION_KEYS = frozenset(
    {
        "execution_mode",
        "privacy_enabled",
        "cloud_fallback_policy",
        *_LEGACY_HYBRID_API_OPTION_MAP.keys(),
    }
)
_DIRECT_OPTION_KEYS = (
    frozenset(_OPTIMIZE_DEFAULTS.keys()) | _LEGACY_EXECUTION_OPTION_KEYS
)
_JS_BRIDGE_REMOVED_MESSAGE = (
    "JS bridge removed. The JavaScript SDK is not published to npm yet; "
    "see https://github.com/Traigent/Traigent/blob/main/docs/guides/js-bridge.md"
)
_JS_BRIDGE_REMOVED_PARAMETERS = frozenset(
    (
        "runtime",
        "js_module",
        "js_function",
        "js_timeout",
        "js_parallel_workers",
        "js_use_npx",
        "js_runner_path",
        "js_node_executable",
    )
)
_REMOVED_PARAMETERS = frozenset(
    (
        "auto_optimize",
        "trigger",
        "batch_size",
        "parallel_trials",
        *_REMOVED_MOCK_PARAMETERS,
        *_REMOVED_ALIAS_MESSAGES,
        *_JS_BRIDGE_REMOVED_PARAMETERS,
    )
)
_ALLOWED_RUNTIME_OVERRIDE_KEYS = frozenset(
    (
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
    )
)


def _warn_for_legacy_execution_options(keys: set[str]) -> None:
    """Emit coarse deprecation warnings for legacy execution option names."""
    if keys & {"privacy_enabled"}:
        _warn_deprecated_once(
            "optimize.privacy_enabled",
            "privacy_enabled is deprecated and has no effect. Use offline=True "
            "for no egress. This compatibility option will be removed in a "
            "future major release.",
            stacklevel=4,
        )
    if keys & {"cloud_fallback_policy"}:
        _warn_deprecated_once(
            "optimize.cloud_fallback_policy",
            "cloud_fallback_policy is deprecated and has no effect. Set "
            "TRAIGENT_REQUIRE_CLOUD=1 to disable fallback. This compatibility "
            "option will be removed in a future major release.",
            stacklevel=4,
        )
    if keys & set(_LEGACY_HYBRID_API_OPTION_MAP):
        _warn_deprecated_once(
            "optimize.hybrid_api_flat_options",
            "Flat hybrid_api_* optimize options are deprecated. Pass an "
            "ExternalServiceEvaluator or evaluator options dict instead. This "
            "compatibility option will be removed in a future major release.",
            stacklevel=4,
        )


def _removed_parameter_message(parameter_name: str) -> str:
    if parameter_name in _JS_BRIDGE_REMOVED_PARAMETERS:
        return _JS_BRIDGE_REMOVED_MESSAGE
    if parameter_name in _REMOVED_MOCK_PARAMETERS:
        return _removed_mock_parameter_message(parameter_name)
    if parameter_name in _REMOVED_ALIAS_MESSAGES:
        return _removed_alias_message(parameter_name)
    return (
        f"{parameter_name} parameter has been removed. Use supported arguments such as "
        "parallel_config or ExecutionOptions instead."
    )


def _reject_removed_js_bridge_options(options: Mapping[str, Any]) -> None:
    if set(options) & _JS_BRIDGE_REMOVED_PARAMETERS:
        raise TypeError(_JS_BRIDGE_REMOVED_MESSAGE)


def get_optimize_default(parameter_name: str) -> Any:
    """Return the optimize() default for a parameter.

    Args:
        parameter_name: Name of the optimize() parameter.

    Returns:
        The default value configured for the requested parameter.
    """
    if parameter_name not in _OPTIMIZE_DEFAULTS:
        raise KeyError(f"{parameter_name!r} is not a recognized optimize() parameter.")
    return _OPTIMIZE_DEFAULTS[parameter_name]


@dataclass
class LegacyOptimizeArgs:
    """Container for legacy optimize() arguments."""

    eval_dataset: (
        str | list[str | dict[str, Any] | EvaluationExample] | Dataset | None
    ) = None
    objectives: list[str] | ObjectiveSchema | None = None
    experiment_name: str | None = None
    configuration_space: dict[str, Any] | None = None
    default_config: dict[str, Any] | None = None
    warm_start_from: str | None = None
    constraints: list[Callable[..., Any]] | None = None
    safety_constraints: list[Any] | None = (
        None  # SafetyConstraint | CompoundSafetyConstraint
    )
    tvl_spec: str | None = None
    tvl: TVLOptions | dict[str, Any] | None = None
    injection_mode: str | InjectionMode | None = None
    config_param: str | None = None
    auto_override_frameworks: bool | None = None
    framework_targets: list[str] | None = None
    effectuation: bool | None = None
    execution_mode: str | None = None
    hybrid_api_endpoint: str | None = None
    tunable_id: str | None = None
    hybrid_api_transport: Any | None = None
    hybrid_api_transport_type: str | None = None
    hybrid_api_batch_size: int | None = None
    hybrid_api_batch_parallelism: int | None = None
    hybrid_api_keep_alive: bool | None = None
    hybrid_api_heartbeat_interval: float | None = None
    hybrid_api_timeout: float | None = None
    hybrid_api_auth_header: str | None = field(default=None, repr=False)
    hybrid_api_auto_discover_tvars: bool | None = None
    cloud_fallback_policy: str | None = None
    local_storage_path: str | None = None
    minimal_logging: bool | None = None
    parallel_config: ParallelConfig | dict[str, Any] | None = None
    privacy_enabled: bool | None = None
    max_total_examples: int | None = None
    samples_include_pruned: bool | None = None
    winner_stability_reps: int | None = None
    example_timeout: float | None = None
    custom_evaluator: Callable[..., Any] | None = None
    scoring_function: Callable[..., Any] | None = None
    metric_functions: dict[str, Callable[..., Any]] | None = None
    evaluation: EvaluationOptions | dict[str, Any] | None = None
    injection: InjectionOptions | dict[str, Any] | None = None
    execution: ExecutionOptions | dict[str, Any] | None = None
    evaluator: ExternalServiceEvaluator | dict[str, Any] | None = None
    algorithm: str | None = None
    offline: bool | None = None
    max_trials: int | None = None
    # Multi-agent configuration
    agents: dict[str, AgentDefinition] | None = None
    agent_prefixes: list[str] | None = None
    agent_measures: dict[str, list[str]] | None = None
    global_measures: list[str] | None = None
    # Config persistence
    auto_load_best: bool | None = None
    load_from: str | None = None
    config_id: str | None = None
    best_config_source: str | None = None
    best_config_strict: bool | None = None
    best_config_cache_dir: str | None = None
    best_config_cache_ttl_seconds: int | None = None
    best_config_stale_ok_ttl_seconds: int | None = None
    enable_auto_load_dev_logs: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> LegacyOptimizeArgs:
        """Build a legacy arguments bundle from raw values.

        Args:
            values: Mapping of optimize keyword names to values captured from
                legacy call sites.

        Returns:
            A populated ``LegacyOptimizeArgs`` instance with extras separated.
        """
        recognized: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for key, value in values.items():
            if key in _DIRECT_OPTION_KEYS:
                recognized[key] = value
            else:
                extra[key] = value
        init_kwargs: dict[str, Any] = {**recognized, "extra": extra}
        return cls(**init_kwargs)

    def iter_known_values(self) -> list[tuple[str, Any]]:
        """Return key/value pairs for supported optimize parameters.

        Returns:
            List of ``(parameter_name, value)`` tuples including None entries
            for unset parameters.
        """
        return [
            ("eval_dataset", self.eval_dataset),
            ("objectives", self.objectives),
            ("experiment_name", self.experiment_name),
            ("configuration_space", self.configuration_space),
            ("default_config", self.default_config),
            ("warm_start_from", self.warm_start_from),
            ("constraints", self.constraints),
            ("safety_constraints", self.safety_constraints),
            ("tvl_spec", self.tvl_spec),
            ("tvl", self.tvl),
            ("injection_mode", self.injection_mode),
            ("config_param", self.config_param),
            ("auto_override_frameworks", self.auto_override_frameworks),
            ("framework_targets", self.framework_targets),
            ("effectuation", self.effectuation),
            ("execution_mode", self.execution_mode),
            ("hybrid_api_endpoint", self.hybrid_api_endpoint),
            ("tunable_id", self.tunable_id),
            ("hybrid_api_transport", self.hybrid_api_transport),
            ("hybrid_api_transport_type", self.hybrid_api_transport_type),
            ("hybrid_api_batch_size", self.hybrid_api_batch_size),
            ("hybrid_api_batch_parallelism", self.hybrid_api_batch_parallelism),
            ("hybrid_api_keep_alive", self.hybrid_api_keep_alive),
            ("hybrid_api_heartbeat_interval", self.hybrid_api_heartbeat_interval),
            ("hybrid_api_timeout", self.hybrid_api_timeout),
            ("hybrid_api_auth_header", self.hybrid_api_auth_header),
            ("hybrid_api_auto_discover_tvars", self.hybrid_api_auto_discover_tvars),
            ("cloud_fallback_policy", self.cloud_fallback_policy),
            ("local_storage_path", self.local_storage_path),
            ("minimal_logging", self.minimal_logging),
            ("parallel_config", self.parallel_config),
            ("privacy_enabled", self.privacy_enabled),
            ("max_total_examples", self.max_total_examples),
            ("samples_include_pruned", self.samples_include_pruned),
            ("winner_stability_reps", self.winner_stability_reps),
            ("example_timeout", self.example_timeout),
            ("custom_evaluator", self.custom_evaluator),
            ("scoring_function", self.scoring_function),
            ("metric_functions", self.metric_functions),
            ("evaluation", self.evaluation),
            ("injection", self.injection),
            ("execution", self.execution),
            ("evaluator", self.evaluator),
            ("algorithm", self.algorithm),
            ("offline", self.offline),
            ("max_trials", self.max_trials),
            ("agents", self.agents),
            ("agent_prefixes", self.agent_prefixes),
            ("agent_measures", self.agent_measures),
            ("global_measures", self.global_measures),
            ("auto_load_best", self.auto_load_best),
            ("load_from", self.load_from),
            ("config_id", self.config_id),
            ("best_config_source", self.best_config_source),
            ("best_config_strict", self.best_config_strict),
            ("best_config_cache_dir", self.best_config_cache_dir),
            ("best_config_cache_ttl_seconds", self.best_config_cache_ttl_seconds),
            ("best_config_stale_ok_ttl_seconds", self.best_config_stale_ok_ttl_seconds),
            ("enable_auto_load_dev_logs", self.enable_auto_load_dev_logs),
        ]


def _explicit_bundle_value(bundle: Any, field_name: str) -> Any:
    """Return a bundle field only if the caller set it explicitly.

    Pydantic defaults (e.g. ``ExecutionOptions.algorithm == "auto"``) must not
    be mistaken for explicit values that conflict with direct arguments.
    """
    if field_name not in bundle.model_fields_set:
        return None
    return getattr(bundle, field_name)


def _resolve_option(
    parameter_name: str,
    current_value: Any,
    bundle_value: Any,
    defaults: dict[str, Any],
) -> Any:
    if bundle_value is None:
        return current_value

    default_value = defaults.get(parameter_name, _DEFAULT_SENTINEL)
    if default_value is _DEFAULT_SENTINEL:
        if current_value is not None and current_value != bundle_value:
            raise TypeError(
                f"Conflicting values for {parameter_name!r} supplied via both direct "
                "arguments and grouped options. Remove one of the definitions."
            )
        return current_value if current_value is not None else bundle_value

    if current_value != default_value:
        if current_value != bundle_value:
            raise TypeError(
                f"Conflicting values for {parameter_name!r} supplied via both direct "
                "arguments and grouped options. Remove one of the definitions."
            )
        return current_value

    return bundle_value


def _resolve_tvl_options(
    tvl_spec_value: str | Path | None,
    tvl_bundle: TVLOptions | None,
) -> TVLOptions | None:
    if tvl_bundle is None and tvl_spec_value is None:
        return None

    if tvl_bundle is not None:
        bundle = tvl_bundle
        if tvl_spec_value and Path(bundle.spec_path) != Path(tvl_spec_value):
            raise TypeError("Conflicting tvl_spec definitions provided.")
        return bundle

    return TVLOptions(spec_path=str(tvl_spec_value))


def _apply_tvl_artifact(
    *,
    artifact: TVLSpecArtifact,
    options: TVLOptions,
    configuration_space: dict[str, Any] | None,
    objectives: list[str] | ObjectiveSchema | None,
    constraints: list[Constraint | BoolExpr | Callable[..., Any]] | None,
    default_config: dict[str, Any] | None,
    runtime_overrides: dict[str, Any],
) -> tuple[
    dict[str, Any] | None,
    list[str] | ObjectiveSchema | None,
    list[Constraint | BoolExpr | Callable[..., Any]] | None,
    dict[str, Any] | None,
]:
    if options.apply_configuration_space:
        if configuration_space is not None:
            raise TypeError(
                "Provide configuration_space or tvl_spec (with apply_configuration_space), not both."
            )
        configuration_space = artifact.configuration_space

    if options.apply_objectives and artifact.objective_schema is not None:
        objectives = artifact.objective_schema

    if options.apply_constraints and artifact.constraints:
        # artifact.constraints are already callables from TVL; cast for type compatibility
        # Use string annotation since Constraint/BoolExpr are TYPE_CHECKING imports
        tvl_constraints: list[Constraint | BoolExpr | Callable[..., Any]] = cast(
            "list[Constraint | BoolExpr | Callable[..., Any]]", artifact.constraints
        )
        constraints = list(constraints or []) + tvl_constraints

    if options.apply_budget:
        overrides = artifact.runtime_overrides()
        for key, value in overrides.items():
            runtime_overrides.setdefault(key, value)

    if not default_config and artifact.default_config:
        default_config = artifact.default_config

    return configuration_space, objectives, constraints, default_config


def _reject_removed_names_early(
    runtime_overrides: Mapping[str, Any],
    legacy: LegacyOptimizeArgs | dict[str, Any] | None,
) -> None:
    """Reject removed mock, budget_* and strategy parameters before shortcuts skip them."""
    # A retired preset name keeps its own message, ahead of the alias message.
    _reject_removed_strategy_preset(runtime_overrides.get("strategy"))
    names = set(runtime_overrides)
    if isinstance(legacy, LegacyOptimizeArgs):
        names |= set(legacy.extra)
    elif isinstance(legacy, dict):
        names |= set(legacy)
    for name in sorted(names & _REMOVED_MOCK_PARAMETERS):
        raise TypeError(_removed_parameter_message(name))
    legacy_values: Mapping[str, Any]
    if isinstance(legacy, LegacyOptimizeArgs):
        legacy_values = legacy.extra
    elif isinstance(legacy, dict):
        legacy_values = legacy
    else:
        legacy_values = {}
    _reject_removed_aliases(runtime_overrides)
    _reject_removed_aliases(legacy_values)


def _parse_legacy_args(
    legacy: LegacyOptimizeArgs | dict[str, Any] | None,
) -> LegacyOptimizeArgs | None:
    """Parse legacy arguments into LegacyOptimizeArgs if provided."""
    if legacy is None:
        return None
    if isinstance(legacy, LegacyOptimizeArgs):
        return legacy
    if isinstance(legacy, dict):
        return LegacyOptimizeArgs.from_mapping(legacy)
    raise TypeError("legacy must be a LegacyOptimizeArgs instance or dict")


def _build_settings_recorder(
    combined_settings: dict[str, Any],
    provided_sources: dict[str, str],
) -> Callable[[str, Any, str], None]:
    """Build a recorder function for merging optimize options."""

    def record_option(key: str, value: Any, source: str) -> None:
        """Record a resolved option and track its configuration source.

        Args:
            key: The option name.
            value: The resolved value; ``None`` is ignored.
            source: Where the value came from (for example
                ``"optimize parameter"``), used to detect conflicting settings.

        Returns:
            None. The shared settings and source maps are updated in place.

        Raises:
            TypeError: If ``key`` is a removed parameter, or if ``key`` was
                already supplied from another source with a different value.
        """
        if key in _REMOVED_PARAMETERS:
            raise TypeError(_removed_parameter_message(key))
        if value is None:
            return
        existing_source = provided_sources.get(key)
        if existing_source is not None:
            existing_value = combined_settings[key]
            default_value = _OPTIMIZE_DEFAULTS.get(key, _DEFAULT_SENTINEL)
            if (
                source == "optimize parameter"
                and default_value is not _DEFAULT_SENTINEL
                and value == default_value
                # An explicit algorithm="auto" is a real choice, not the default.
                and not (key == "algorithm" and value is not _AUTO_ALGORITHM_DEFAULT)
            ):
                return
            if existing_value != value:
                raise TypeError(
                    f"Conflicting values for {key!r} supplied via both {existing_source} "
                    f"and {source}. Remove one of the definitions."
                )
            return
        combined_settings[key] = value
        provided_sources[key] = source

    return record_option


def _extract_inline_params(
    combined_runtime_overrides: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract inline parameter definitions from runtime overrides.

    Returns:
        Tuple of (inline_params, remaining_overrides).
    """
    inline_params: dict[str, Any] = {}
    remaining_overrides: dict[str, Any] = {}
    for key, value in combined_runtime_overrides.items():
        if is_inline_param_definition(value):
            inline_params[key] = value
        else:
            remaining_overrides[key] = value
    return inline_params, remaining_overrides


def _normalize_runtime_override_aliases(
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Normalize runtime override keys."""
    return dict(overrides)


def _validate_runtime_overrides(remaining_overrides: dict[str, Any]) -> None:
    """Validate that runtime overrides don't contain unknown keys."""
    if remaining_overrides.get("plateau_window") is not None:
        from traigent.core.stop_conditions import validate_plateau_window

        validate_plateau_window(remaining_overrides["plateau_window"])
    unknown_keys = (
        set(remaining_overrides.keys())
        - _DIRECT_OPTION_KEYS
        - _ALLOWED_RUNTIME_OVERRIDE_KEYS
    )
    if unknown_keys:
        raise TypeError(
            f"Unknown keyword arguments: {sorted(unknown_keys)}. "
            f"If you meant to define parameter ranges, use Range(), IntRange(), "
            f"Choices(), or tuple syntax. Example: temperature=Range(0.0, 1.0)"
        )


def _ensure_scope_name(scope_var_names: dict[int, str], name: str) -> None:
    """Ensure a parameter name appears in scope even without a live object id."""
    if name in scope_var_names.values():
        return

    synthetic_id = -1
    while synthetic_id in scope_var_names:
        synthetic_id -= 1
    scope_var_names[synthetic_id] = name


def _iter_constraint_scope_sources(
    raw_configuration_space: dict[str, Any] | ConfigSpace | None,
    inline_params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect configuration mappings that contribute names to constraint scope."""
    sources: list[dict[str, Any]] = []
    if isinstance(raw_configuration_space, dict):
        sources.append(raw_configuration_space)
    else:
        tvars = getattr(raw_configuration_space, "tvars", None)
        if isinstance(tvars, Mapping):
            sources.append(dict(tvars))
    if inline_params:
        sources.append(inline_params)
    return sources


def _build_constraint_scope_var_names(
    raw_configuration_space: dict[str, Any] | ConfigSpace | None,
    inline_params: dict[str, Any],
    config_space_var_names: dict[int, str] | None,
) -> dict[int, str] | None:
    """Build var-name scope used for compile-time constraint validation."""
    scope_var_names: dict[int, str] = dict(config_space_var_names or {})

    for source in _iter_constraint_scope_sources(
        raw_configuration_space, inline_params
    ):
        for name, value in source.items():
            if not isinstance(name, str):
                continue
            _ensure_scope_name(scope_var_names, name)
            if isinstance(value, ParameterRange):
                scope_var_names[id(value)] = name

    return scope_var_names or None


def _augment_constraint_scope_var_names(
    scope_var_names: dict[int, str] | None,
    configuration_space: dict[str, Any] | None,
) -> dict[int, str] | None:
    """Augment scope map with normalized configuration-space keys."""
    if scope_var_names is None and not configuration_space:
        return None

    merged = dict(scope_var_names or {})
    for name in configuration_space or {}:
        if isinstance(name, str):
            _ensure_scope_name(merged, name)
    return merged


def _resolve_evaluation_bundle_options(
    evaluation_bundle: EvaluationOptions | None,
    eval_dataset: Any,
    custom_evaluator: Any,
    scoring_function: Any,
    metric_functions: Any,
    defaults: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Resolve evaluation options from bundle."""
    if evaluation_bundle is None:
        return eval_dataset, custom_evaluator, scoring_function, metric_functions

    return (
        _resolve_option(
            "eval_dataset", eval_dataset, evaluation_bundle.eval_dataset, defaults
        ),
        _resolve_option(
            "custom_evaluator",
            custom_evaluator,
            evaluation_bundle.custom_evaluator,
            defaults,
        ),
        _resolve_option(
            "scoring_function",
            scoring_function,
            evaluation_bundle.scoring_function,
            defaults,
        ),
        _resolve_option(
            "metric_functions",
            metric_functions,
            evaluation_bundle.metric_functions,
            defaults,
        ),
    )


def _resolve_injection_bundle_options(
    injection_bundle: InjectionOptions | None,
    injection_mode: Any,
    config_param: Any,
    auto_override_frameworks: Any,
    framework_targets: Any,
    effectuation: Any,
    defaults: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any]:
    """Resolve injection options from bundle."""
    if injection_bundle is None:
        return (
            injection_mode,
            config_param,
            auto_override_frameworks,
            framework_targets,
            effectuation,
        )

    return (
        _resolve_option(
            "injection_mode", injection_mode, injection_bundle.injection_mode, defaults
        ),
        _resolve_option(
            "config_param", config_param, injection_bundle.config_param, defaults
        ),
        _resolve_option(
            "auto_override_frameworks",
            auto_override_frameworks,
            injection_bundle.auto_override_frameworks,
            defaults,
        ),
        _resolve_option(
            "framework_targets",
            framework_targets,
            injection_bundle.framework_targets,
            defaults,
        ),
        _resolve_option(
            "effectuation", effectuation, injection_bundle.effectuation, defaults
        ),
    )


@dataclass(slots=True)
class ResolvedExecutionOptions:
    """Resolved execution options after merging direct and bundled settings."""

    algorithm: Any
    offline: Any
    evaluator: Any
    local_storage_path: Any
    minimal_logging: Any
    parallel_config: Any
    max_total_examples: Any
    samples_include_pruned: Any
    smart_pruning: Any
    winner_stability_reps: int = 0
    example_timeout: float | None = None
    legacy_options: dict[str, Any] = field(default_factory=dict)


def _resolve_execution_bundle_options(
    execution_bundle: ExecutionOptions | None,
    base_options: ResolvedExecutionOptions,
    defaults: dict[str, Any],
) -> ResolvedExecutionOptions:
    """Resolve execution options from bundle.

    Enterprise-gated fields (``reps_per_trial``, ``reps_aggregation``) are
    rejected at ``ExecutionOptions`` construction time via field validators
    (see the tracked fix), so this resolver only handles option merging.
    """
    if execution_bundle is None:
        return base_options

    # Defense in depth: pydantic field_validator on ExecutionOptions already
    # rejects non-default values at construction time. This runtime check
    # catches any path that constructs the bundle through a different route.
    if execution_bundle.reps_per_trial != 1:
        raise NotImplementedError(
            "reps_per_trial is not available in this version. "
            "This feature requires Traigent Enterprise. "
            "Contact sales@traigent.ai for more information."
        )
    if execution_bundle.reps_aggregation != "mean":
        raise NotImplementedError(
            "reps_aggregation is not available in this version. "
            "This feature requires Traigent Enterprise. "
            "Contact sales@traigent.ai for more information."
        )

    extra = execution_bundle.legacy_option_values
    legacy_options = {**base_options.legacy_options}
    for key in _LEGACY_EXECUTION_OPTION_KEYS:
        if key in extra:
            existing = legacy_options.get(key, _DEFAULT_SENTINEL)
            if existing is not _DEFAULT_SENTINEL and existing != extra[key]:
                raise TypeError(
                    f"Conflicting values for {key!r} supplied via both direct "
                    "arguments and ExecutionOptions. Remove one of the definitions."
                )
            legacy_options[key] = extra[key]

    return ResolvedExecutionOptions(
        algorithm=_resolve_option(
            "algorithm",
            base_options.algorithm,
            _explicit_bundle_value(execution_bundle, "algorithm"),
            defaults,
        ),
        offline=_resolve_option(
            "offline",
            base_options.offline,
            _explicit_bundle_value(execution_bundle, "offline"),
            defaults,
        ),
        evaluator=_resolve_option(
            "evaluator",
            base_options.evaluator,
            _explicit_bundle_value(execution_bundle, "evaluator"),
            defaults,
        ),
        local_storage_path=_resolve_option(
            "local_storage_path",
            base_options.local_storage_path,
            _explicit_bundle_value(execution_bundle, "local_storage_path"),
            defaults,
        ),
        minimal_logging=_resolve_option(
            "minimal_logging",
            base_options.minimal_logging,
            _explicit_bundle_value(execution_bundle, "minimal_logging"),
            defaults,
        ),
        parallel_config=_resolve_option(
            "parallel_config",
            base_options.parallel_config,
            _explicit_bundle_value(execution_bundle, "parallel_config"),
            defaults,
        ),
        max_total_examples=_resolve_option(
            "max_total_examples",
            base_options.max_total_examples,
            _explicit_bundle_value(execution_bundle, "max_total_examples"),
            defaults,
        ),
        samples_include_pruned=_resolve_option(
            "samples_include_pruned",
            base_options.samples_include_pruned,
            _explicit_bundle_value(execution_bundle, "samples_include_pruned"),
            defaults,
        ),
        smart_pruning=_resolve_option(
            "smart_pruning",
            base_options.smart_pruning,
            _explicit_bundle_value(execution_bundle, "smart_pruning"),
            defaults,
        ),
        winner_stability_reps=_resolve_option(
            "winner_stability_reps",
            base_options.winner_stability_reps,
            _explicit_bundle_value(execution_bundle, "winner_stability_reps"),
            defaults,
        ),
        example_timeout=_resolve_option(
            "example_timeout",
            base_options.example_timeout,
            _explicit_bundle_value(execution_bundle, "example_timeout"),
            defaults,
        ),
        legacy_options=legacy_options,
    )


def _resolve_injection_mode_enum(
    injection_mode: str | InjectionMode,
) -> str | InjectionMode:
    """Convert string injection mode to enum, handling removed modes."""
    if not isinstance(injection_mode, str):
        return injection_mode

    # Handle removed injection modes with helpful migration message
    if injection_mode in ("attribute", "decorator"):
        from traigent.utils.exceptions import ConfigurationError

        raise ConfigurationError(
            f"injection_mode='{injection_mode}' has been removed in v2.x.\n\n"
            "Migration guide:\n"
            '  Before: @traigent.optimize(injection_mode="attribute")\n'
            "          config = my_func.current_config\n\n"
            '  After:  @traigent.optimize(injection_mode="context")\n'
            "          config = traigent.get_config()\n\n"
            'For zero code changes, use injection_mode="seamless" instead.'
        )

    try:
        return InjectionMode(injection_mode)
    except ValueError:
        return injection_mode


def _resolve_execution_policy_from_options(
    *,
    algorithm: str,
    offline: bool,
    legacy_options: Mapping[str, Any],
    source_hint: str,
) -> ResolvedExecutionPolicy:
    """Resolve public and legacy execution controls into a policy object."""
    try:
        return resolve_execution_policy(
            algorithm=algorithm,
            offline=offline,
            execution_mode=legacy_options.get("execution_mode"),
            privacy_enabled=legacy_options.get("privacy_enabled"),
            cloud_fallback_policy=legacy_options.get("cloud_fallback_policy"),
            source_hint=source_hint,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(str(exc)) from None


def _coerce_external_service_evaluator(
    value: Any,
) -> ExternalServiceEvaluator | None:
    """Normalize evaluator/external-service config to a typed bundle."""

    if value is None:
        return None
    if isinstance(value, ExternalServiceEvaluator):
        return value
    if isinstance(value, HybridAPIOptions):
        import warnings

        warnings.warn(
            "HybridAPIOptions as an evaluator is deprecated. Pass an "
            "ExternalServiceEvaluator or evaluator options dict instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return ExternalServiceEvaluator(hybrid_api=value)
    if isinstance(value, dict):
        if "hybrid_api" in value or "kind" in value:
            return cast(
                ExternalServiceEvaluator, ExternalServiceEvaluator.model_validate(value)
            )
        return ExternalServiceEvaluator(
            hybrid_api=HybridAPIOptions.model_validate(value)
        )

    coerced = _coerce_duck_typed_evaluator(value)
    if coerced is not None:
        return coerced

    raise TypeError(
        "evaluator must be an ExternalServiceEvaluator, external-service options dict, or None"
    )


def _coerce_evaluator_from_model_dump(value: Any) -> ExternalServiceEvaluator | None:
    # Some full-suite reload paths can hand us a pydantic model instance from a
    # previous import of this module. Accept the current public shape rather
    # than relying only on class identity.
    model_dump = getattr(value, "model_dump", None)
    if not callable(model_dump):
        return None
    payload = model_dump()
    hybrid_payload = payload.get("hybrid_api") if isinstance(payload, dict) else None
    hybrid_dump = getattr(hybrid_payload, "model_dump", None)
    if callable(hybrid_dump):
        payload["hybrid_api"] = hybrid_dump()
    if isinstance(payload, dict) and ("hybrid_api" in payload or "kind" in payload):
        return cast(
            ExternalServiceEvaluator,
            ExternalServiceEvaluator.model_validate(payload),
        )
    return None


def _coerce_duck_typed_evaluator(value: Any) -> ExternalServiceEvaluator | None:
    from_dump = _coerce_evaluator_from_model_dump(value)
    if from_dump is not None:
        return from_dump

    if hasattr(value, "hybrid_api"):
        hybrid_value = value.hybrid_api
        hybrid_dump = getattr(hybrid_value, "model_dump", None)
        hybrid_payload = hybrid_dump() if callable(hybrid_dump) else hybrid_value
        return cast(
            ExternalServiceEvaluator,
            ExternalServiceEvaluator.model_validate(
                {
                    "kind": getattr(value, "kind", "hybrid_api"),
                    "hybrid_api": hybrid_payload,
                }
            ),
        )

    if any(hasattr(value, field) for field in ("endpoint", "transport", "tunable_id")):
        hybrid_payload = {
            field: getattr(value, field)
            for field in HybridAPIOptions.model_fields
            if hasattr(value, field)
        }
        return ExternalServiceEvaluator(
            hybrid_api=HybridAPIOptions.model_validate(hybrid_payload)
        )
    return None


def _merge_hybrid_api_options(
    current: HybridAPIOptions | None,
    legacy_values: dict[str, Any],
) -> HybridAPIOptions | None:
    """Merge deprecated flat evaluator kwargs into a typed option bundle."""

    if not legacy_values:
        return current

    import warnings

    warnings.warn(
        "Flat hybrid_api_* optimize options are deprecated. Pass an "
        "ExternalServiceEvaluator or evaluator options dict instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    current_data = current.model_dump() if current is not None else {}
    merged = dict(current_data)
    for legacy_key, option_key in _LEGACY_HYBRID_API_OPTION_MAP.items():
        if legacy_key not in legacy_values:
            continue
        value = legacy_values[legacy_key]
        if value is None:
            continue
        existing = merged.get(option_key)
        default = HybridAPIOptions.model_fields[option_key].default
        if existing not in (None, default) and existing != value:
            raise TypeError(
                f"Conflicting values for external-service option {option_key!r} "
                "supplied via both evaluator and deprecated flat arguments."
            )
        merged[option_key] = value
    return cast(HybridAPIOptions, HybridAPIOptions.model_validate(merged))


def _resolve_external_service_evaluator(
    evaluator: Any,
    legacy_options: Mapping[str, Any],
) -> ExternalServiceEvaluator | None:
    """Resolve evaluator config plus deprecated flat external-service kwargs."""

    resolved = _coerce_external_service_evaluator(evaluator)
    legacy_hybrid_values = {
        key: value
        for key, value in legacy_options.items()
        if key in _LEGACY_HYBRID_API_OPTION_MAP
    }
    hybrid_api_options = _merge_hybrid_api_options(
        resolved.hybrid_api if resolved is not None else None,
        legacy_hybrid_values,
    )
    if hybrid_api_options is None:
        return resolved
    return ExternalServiceEvaluator(hybrid_api=hybrid_api_options)


def _runtime_algorithm_for_policy(
    policy: ResolvedExecutionPolicy,
    external_evaluator: ExternalServiceEvaluator | None,
) -> str:
    """Map public algorithm policy to the runtime optimizer selector."""

    if policy.algorithm == "auto" and (
        policy.intent is ExecutionIntent.LOCAL_ONLY or external_evaluator is not None
    ):
        return "random"
    return cast(str, policy.algorithm)


def _runtime_execution_mode_for_policy(
    policy: ResolvedExecutionPolicy,
    external_evaluator: ExternalServiceEvaluator | None,
) -> ExecutionMode:
    """Compatibility mode for the current runtime constructor."""

    if external_evaluator is not None:
        return ExecutionMode.HYBRID_API
    if policy.intent is ExecutionIntent.LOCAL_ONLY:
        return ExecutionMode.LOCAL
    return ExecutionMode.HYBRID


_OBJECTIVES_TYPE_ERROR = (
    "objectives must be a sequence of strings or an ObjectiveSchema"
)


def _validate_objectives(
    objectives: list[str] | ObjectiveSchema | None,
) -> None:
    """Validate objectives format."""
    if objectives is None or isinstance(objectives, ObjectiveSchema):
        return

    if isinstance(objectives, (str, bytes)):
        raise ValidationError(_OBJECTIVES_TYPE_ERROR)
    try:
        iter(objectives)
    except TypeError as exc:
        raise ValidationError(_OBJECTIVES_TYPE_ERROR) from exc
    if not all(isinstance(obj, str) for obj in objectives):
        raise ValidationError(
            "All objectives must be strings when provided as a sequence"
        )


def _resolve_objective_schema(
    objectives: list[str] | ObjectiveSchema | None,
) -> ObjectiveSchema:
    """Resolve objective schema from objectives or global config."""
    resolved_schema = normalize_objectives(objectives)
    if resolved_schema is not None:
        return resolved_schema

    global_schema = _GLOBAL_CONFIG.get("objective_schema")
    if isinstance(global_schema, ObjectiveSchema):
        return global_schema

    global_names = _GLOBAL_CONFIG.get("objectives") or []
    if global_names:
        return create_default_objectives(list(global_names))

    return create_default_objectives(["accuracy"])


def _resolve_actual_execution_mode(
    execution_mode: str,
) -> str:
    """Resolve legacy execution mode from provided or global config."""
    if (
        execution_mode == ExecutionMode.LOCAL.value
        and "execution_mode" in _GLOBAL_CONFIG
    ):
        result: str = str(_GLOBAL_CONFIG["execution_mode"])
        logger.debug(f"Using execution mode from global config: {result}")
        return result
    logger.debug(f"Using explicitly provided execution mode: {execution_mode}")
    return execution_mode


def _is_minimal_logging_explicit(
    runtime_overrides: dict[str, Any],
    legacy_args: Any,
    execution_bundle: ExecutionOptions | None,
) -> bool:
    """Return True only when the caller supplied ``minimal_logging`` themselves."""
    if runtime_overrides.get("minimal_logging") is not None:
        return True
    if legacy_args and getattr(legacy_args, "minimal_logging", None) is not None:
        return True
    return (
        execution_bundle is not None
        and _explicit_bundle_value(execution_bundle, "minimal_logging") is not None
    )


def _log_execution_mode_warnings(
    execution_mode_enum: ExecutionMode,
    actual_execution_mode: str,
    local_storage_path: str | None,
    minimal_logging: bool,
    minimal_logging_explicit: bool = False,
) -> None:
    """Log warnings for incompatible runtime settings.

    ``minimal_logging`` defaults to True, so the warning is only meaningful
    when the caller actually asked for it (``minimal_logging_explicit``);
    otherwise every default-configured user would be told a setting they never
    wrote is being ignored (#2790).
    """
    if (
        minimal_logging
        and minimal_logging_explicit
        and execution_mode_enum is not ExecutionMode.LOCAL
    ):
        logger.warning(
            "minimal_logging is only effective for offline local runs. "
            "It will be ignored for the selected managed execution path."
        )


def _check_deprecated_objective_kwargs(
    combined_runtime_overrides: dict[str, Any],
) -> None:
    """Check for and reject deprecated objective kwargs."""
    deprecated_objective_kwargs = {
        key
        for key in ("objective_orientations", "objective_weights")
        if key in combined_runtime_overrides
    }
    if deprecated_objective_kwargs:
        raise TypeError(
            "objective_orientations/objective_weights are no longer supported. "
            "Provide an ObjectiveSchema when you need explicit orientations or weights."
        )


def _apply_tvl_options_if_present(
    tvl_options: TVLOptions | None,
    configuration_space: dict[str, Any] | None,
    objectives: list[str] | ObjectiveSchema | None,
    constraints: list[Any] | None,
    default_config: dict[str, Any] | None,
    eval_dataset: Any,
    combined_runtime_overrides: dict[str, Any],
) -> tuple[
    dict[str, Any] | None,
    list[str] | ObjectiveSchema | None,
    list[Any] | None,
    dict[str, Any] | None,
    Any,
    PromotionGate | None,
]:
    """Apply TVL options if present, returning updated values.

    Returns:
        Tuple of (configuration_space, objectives, constraints, default_config,
        eval_dataset, promotion_gate).
    """
    if tvl_options is None:
        return (
            configuration_space,
            objectives,
            constraints,
            default_config,
            eval_dataset,
            None,  # promotion_gate
        )

    try:
        tvl_artifact = load_tvl_spec(**tvl_options.to_kwargs())  # type: ignore[arg-type]
    except TVLValidationError as exc:
        raise ValidationError(exc.message) from exc

    configuration_space, objectives, constraints, default_config = _apply_tvl_artifact(
        artifact=tvl_artifact,
        options=tvl_options,
        configuration_space=configuration_space,
        objectives=objectives,
        constraints=constraints,
        default_config=default_config,
        runtime_overrides=combined_runtime_overrides,
    )

    if (
        tvl_options.apply_evaluation_set
        and eval_dataset is None
        and tvl_artifact.evaluation_set is not None
    ):
        eval_dataset = tvl_artifact.evaluation_set.dataset

    # Create PromotionGate from TVL spec if promotion_policy is defined
    promotion_gate = PromotionGate.from_spec_artifact(tvl_artifact)
    if promotion_gate is not None:
        logger.debug("PromotionGate created from TVL spec promotion_policy")

    logger.info("TVL spec applied")

    return (
        configuration_space,
        objectives,
        constraints,
        default_config,
        eval_dataset,
        promotion_gate,
    )


def _process_runtime_overrides(
    runtime_overrides: dict[str, Any],
    legacy_args: LegacyOptimizeArgs | None,
    record_option: Callable[[str, Any, str], None],
) -> dict[str, Any]:
    """Process runtime overrides, handling removed parameters."""
    combined_runtime_overrides: dict[str, Any] = {}
    if legacy_args:
        combined_runtime_overrides.update(
            _normalize_runtime_override_aliases(legacy_args.extra)
        )

    normalized_runtime_overrides = _normalize_runtime_override_aliases(
        runtime_overrides
    )
    _warn_for_legacy_execution_options(set(normalized_runtime_overrides))

    for key, value in normalized_runtime_overrides.items():
        if key in _REMOVED_PARAMETERS:
            raise TypeError(_removed_parameter_message(key))
        if key in _DIRECT_OPTION_KEYS:
            record_option(key, value, "keyword argument")
        else:
            combined_runtime_overrides[key] = value

    removed_in_runtime = set(combined_runtime_overrides) & _REMOVED_PARAMETERS
    if removed_in_runtime:
        if removed_in_runtime & _JS_BRIDGE_REMOVED_PARAMETERS:
            raise TypeError(_JS_BRIDGE_REMOVED_MESSAGE)
        raise TypeError(
            "The following optimize() parameters have been removed: "
            f"{sorted(removed_in_runtime)}. Use supported arguments such as parallel_config "
            "or ExecutionOptions instead."
        )

    return combined_runtime_overrides


def _process_config_space_constraints(
    configuration_space: dict[str, Any] | ConfigSpace | None,
    constraints: list[Any] | None,
) -> tuple[Any, Any, Any]:
    """Process ConfigSpace constraints, returning constraints and var_names."""
    config_space_constraints_attr = getattr(configuration_space, "constraints", None)
    config_space_has_constraints = bool(config_space_constraints_attr)
    if config_space_has_constraints and constraints:
        raise TypeError(
            "Cannot provide both ConfigSpace with constraints and explicit constraints. "
            "Either include constraints in your ConfigSpace or pass them separately."
        )

    config_space_constraints = None
    config_space_var_names = None
    if config_space_has_constraints:
        config_space_constraints = getattr(configuration_space, "constraints", None)
        config_space_var_names = getattr(configuration_space, "var_names", None)

    return (
        config_space_constraints,
        config_space_var_names,
        config_space_has_constraints,
    )


def _normalize_config_space_and_defaults(
    configuration_space: dict[str, Any] | ConfigSpace | None,
    inline_params: dict[str, Any],
    default_config: dict[str, Any] | None,
    config_space_constraints: Any,
    constraints: list[Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[Any] | None]:
    """Normalize configuration space and merge defaults."""
    normalized_space: dict[str, Any] | None = None
    if inline_params or configuration_space:
        normalized_space, param_defaults = normalize_configuration_space(
            configuration_space, inline_params
        )
        _restore_text_document_markers(
            normalized_space, configuration_space, inline_params
        )
        if param_defaults:
            default_config = {**param_defaults, **(default_config or {})}

    if config_space_constraints and not constraints:
        constraints = config_space_constraints

    return normalized_space, default_config, constraints


def _constraints_for_satisfiability(
    constraints: list[Any] | None,
    scope_var_names: dict[int, str] | None = None,
) -> list[Any]:
    """Return structural constraints that the satisfiability checker can evaluate.

    Constraints that reference a parameter outside ``scope_var_names`` are left
    out: with three-valued evaluation a missing parameter is unknown and never
    passes, so they would read as unsatisfiable. They are reported as a
    ``ConstraintScopeError`` when constraints are normalized, which is the
    accurate diagnosis.
    """
    if not constraints:
        return []

    from traigent.api.constraints import BoolExpr, Constraint, ConstraintScopeError

    satisfiability_constraints: list[Constraint] = []
    for constraint in constraints:
        if isinstance(constraint, BoolExpr):
            constraint = Constraint(expr=constraint)
        if not isinstance(constraint, Constraint):
            continue
        if scope_var_names:
            try:
                constraint._validate_scope(scope_var_names)
            except ConstraintScopeError:
                continue
        satisfiability_constraints.append(constraint)
    return satisfiability_constraints


def _validate_constraint_satisfiability(
    raw_configuration_space: dict[str, Any] | ConfigSpace | None,
    inline_params: dict[str, Any],
    constraints: list[Any] | None,
    scope_var_names: dict[int, str] | None = None,
) -> None:
    """Fail fast when structural constraints make a finite space impossible."""
    satisfiability_constraints = _constraints_for_satisfiability(
        constraints, scope_var_names
    )
    if not satisfiability_constraints:
        return

    from traigent.api.config_space import ConfigSpace
    from traigent.api.validation_protocol import SatStatus

    if isinstance(raw_configuration_space, ConfigSpace):
        tvars = dict(raw_configuration_space.tvars)
        if inline_params:
            tvars.update(
                ConfigSpace.from_decorator_args(inline_params=inline_params).tvars
            )
        space = ConfigSpace(
            tvars=tvars,
            constraints=tuple(satisfiability_constraints),
            strict_names=False,
        )
    else:
        space = ConfigSpace.from_decorator_args(
            configuration_space=raw_configuration_space,
            inline_params=inline_params,
            constraints=satisfiability_constraints,
        )

    if not space.tvars:
        return

    result = space.check_satisfiability()
    if result.status == SatStatus.UNSAT:
        detail = result.message or "no valid configuration satisfies all constraints"
        raise ValueError(f"constraints are unsatisfiable: {detail}")


def _restore_text_document_markers(
    normalized_space: dict[str, Any],
    raw_configuration_space: dict[str, Any] | ConfigSpace | None,
    inline_params: dict[str, Any],
) -> None:
    """Keep train_skill auto-discovery markers after decorator normalization."""

    for source in _iter_constraint_scope_sources(
        raw_configuration_space, inline_params
    ):
        for name, value in source.items():
            if isinstance(value, TextDocument):
                normalized_space[name] = value


def _resolve_auto_detect_tvars_mode(
    auto_detect_tvars: Any, auto_detect_tvars_mode: Any
) -> str:
    """Resolve effective auto-detection mode with backward compatibility."""
    if not isinstance(auto_detect_tvars, bool):
        raise TypeError(
            "auto_detect_tvars must be a bool. "
            f"Received {type(auto_detect_tvars).__name__}."
        )
    if auto_detect_tvars_mode is None:
        return "suggest" if auto_detect_tvars else "off"
    if not isinstance(auto_detect_tvars_mode, str):
        raise TypeError(
            "auto_detect_tvars_mode must be one of "
            f"{sorted(_AUTO_DETECT_TVARS_MODES)}, got "
            f"{type(auto_detect_tvars_mode).__name__}."
        )
    mode = auto_detect_tvars_mode.strip().lower()
    if mode not in _AUTO_DETECT_TVARS_MODES:
        raise TypeError(
            "auto_detect_tvars_mode must be one of "
            f"{sorted(_AUTO_DETECT_TVARS_MODES)}, got {auto_detect_tvars_mode!r}."
        )
    return mode


def _coerce_auto_detect_tvars_min_confidence(value: Any) -> str:
    """Validate and normalize auto-detection minimum confidence."""
    from traigent.tuned_variables.detection_types import DetectionConfidence

    if isinstance(value, DetectionConfidence):
        return str(value.value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return str(DetectionConfidence(normalized).value)
        except ValueError as exc:
            raise TypeError(
                "auto_detect_tvars_min_confidence must be one of "
                "['high', 'medium', 'low']."
            ) from exc
    raise TypeError(
        "auto_detect_tvars_min_confidence must be a string ('high'|'medium'|'low')."
    )


def _coerce_auto_detect_tvars_name_filter(
    value: Any, option_name: str
) -> set[str] | None:
    """Validate include/exclude name filters for auto-detection."""
    if value is None:
        return None
    if isinstance(value, str):
        return {value}
    if isinstance(value, Collection):
        values = list(value)
        if any(not isinstance(v, str) for v in values):
            raise TypeError(f"{option_name} must contain only strings.")
        return set(values)
    raise TypeError(
        f"{option_name} must be None, a string, or a collection of strings."
    )


def _suggest_detected_tvars(
    func: Callable[..., Any],
    *,
    mode: str,
    min_confidence: str,
    include: Collection[str] | None = None,
    exclude: Collection[str] | None = None,
) -> dict[str, Any] | None:
    """Run detection on ``func`` and return filtered configuration candidates.

    Logs suggestion or auto-apply messages at INFO level.
    """
    try:
        from traigent.tuned_variables.detector import TunedVariableDetector

        detector = TunedVariableDetector()
        result = detector.detect_from_callable(func)
        if result.count == 0:
            return None

        config_space = result.to_configuration_space(
            format="ranges",
            min_confidence=min_confidence,
            include=include,
            exclude=exclude,
        )
        if not config_space:
            logger.info(
                "auto_detect_tvars: no candidates met filters in '%s' "
                "(min_confidence=%s, include=%s, exclude=%s).",
                func.__name__,
                min_confidence,
                sorted(include) if include is not None else None,
                sorted(exclude) if exclude is not None else None,
            )
            return None

        suggestions = [
            f"{c.name} ({c.candidate_type.value}, {c.confidence.value} confidence)"
            + (
                f" → {c.suggested_range.to_parameter_range_code()}"
                if c.suggested_range
                else ""
            )
            for c in result.candidates
            if c.name in config_space
        ]

        if mode == "apply":
            logger.info(
                "auto_detect_tvars: auto-applied %d tunable variable(s) to "
                "configuration_space in '%s': %s",
                len(config_space),
                func.__name__,
                suggestions,
            )
        else:
            logger.info(
                "auto_detect_tvars: detected %d tunable variable(s) in '%s'. "
                "Consider adding to configuration_space: %s",
                len(config_space),
                func.__name__,
                suggestions,
            )
        return cast("dict[str, Any]", config_space)
    except Exception:
        logger.debug("auto_detect_tvars: detection failed", exc_info=True)
        return None


def _build_default_experiment_name(
    func_name: str,
    resolved_schema: ObjectiveSchema | None,
    resolved_configuration_space: dict[str, Any] | None,
    *,
    max_knobs: int = 4,
    max_total_length: int = 120,
) -> str:
    """Build a self-describing default experiment name when none is provided.

    Combines the function name, objective names, and tuned-variable (knob) names
    into a concise, deterministic, human-meaningful string.  Format::

        <func_name>[<obj1>,<obj2>,...][<knob1>,<knob2>,...]

    Args:
        func_name: The decorated function's ``__name__``.
        resolved_schema: Resolved objective schema (from ``_resolve_objective_schema``).
        resolved_configuration_space: Normalized configuration-space dict whose keys
            are the tuned-variable names.
        max_knobs: Maximum number of knob names to display before appending ``,...``.
        max_total_length: Hard cap on the final string length (excess is truncated).

    Returns:
        A deterministic, human-readable default experiment name.
    """
    # Build the objective suffix — always preserved in the output.
    obj_suffix = ""
    if resolved_schema is not None:
        obj_names = [obj.name for obj in resolved_schema.objectives]
        obj_suffix = f"[{','.join(obj_names)}]"

    # Build the knob suffix; cap list length to avoid excessively long names.
    knob_suffix = ""
    if resolved_configuration_space:
        knob_names = list(resolved_configuration_space.keys())
        if len(knob_names) > max_knobs:
            displayed = knob_names[:max_knobs]
            knob_suffix = f"[{','.join(displayed)},...]"
        else:
            knob_suffix = f"[{','.join(knob_names)}]"

    # Invariant: the objectives + knob sections are the self-describing payload
    # and must never be sacrificed to the length cap.  Truncate only the
    # function-name prefix (appending "~" to signal the cut), never the suffix.
    suffix = obj_suffix + knob_suffix
    func_budget = max_total_length - len(suffix)

    if func_budget <= 0:
        # Suffix alone meets or exceeds the cap — omit the function-name prefix.
        if len(suffix) <= max_total_length:
            return suffix
        # Extreme edge case: even the suffix is over budget.  Preserve at least
        # the objectives and one knob name by trimming the knob list.
        if resolved_configuration_space:
            knob_names_list = list(resolved_configuration_space.keys())
            min_knob_suffix = f"[{knob_names_list[0]}]"
            combined = obj_suffix + min_knob_suffix
            if len(combined) <= max_total_length:
                return combined
        return obj_suffix[:max_total_length]

    func_part = _fit_default_experiment_name_prefix(func_name, func_budget)
    return func_part + suffix


def _fit_default_experiment_name_prefix(func_name: str, func_budget: int) -> str:
    """Fit a function name into a positive budget, marking cuts with ``~``."""
    if len(func_name) <= func_budget:
        return func_name
    if func_budget >= 2:
        return func_name[: func_budget - 1] + "~"
    return func_name[:func_budget]


def _strip_none_removed_aliases(
    runtime_overrides: dict[str, Any], legacy: Any
) -> tuple[dict[str, Any], Any]:
    """Drop removed aliases passed as ``None`` from overrides and legacy args."""
    runtime_overrides = _without_none_removed_aliases(runtime_overrides)
    if isinstance(legacy, dict):
        legacy = _without_none_removed_aliases(legacy)
    elif isinstance(legacy, LegacyOptimizeArgs):
        legacy = dataclasses.replace(
            legacy, extra=_without_none_removed_aliases(legacy.extra)
        )
    return runtime_overrides, legacy


def _validate_custom_evaluator_if_present(custom_evaluator: Any) -> None:
    if custom_evaluator is not None:
        _validate_custom_evaluator_signature(custom_evaluator)


def _validate_surrogate_evaluator_if_present(surrogate_evaluator: Any) -> None:
    if surrogate_evaluator is not None:
        _validate_surrogate_evaluator_signature(surrogate_evaluator)


def _algorithm_is_explicit(algorithm: Any, legacy_args: Any) -> bool:
    return algorithm is not _AUTO_ALGORITHM_DEFAULT or (
        legacy_args is not None and legacy_args.algorithm is not None
    )


def _execution_bundle_sets_algorithm(execution_bundle: Any) -> bool:
    return (
        execution_bundle is not None
        and "algorithm" in execution_bundle.model_fields_set
    )


def _validated_max_total_examples(max_total_examples: Any) -> Any:
    if max_total_examples is not None:
        return validate_positive_int("max_total_examples", max_total_examples)
    return max_total_examples


def _prefer_flat_validated(
    resolved: Any, flat_value: Any, flat_validated: dict[str, Any], key: str
) -> Any:
    """Keep a flat-validated value when bundle resolution left it untouched."""
    if resolved is flat_value:
        return flat_validated.get(key, resolved)
    return resolved


def _apply_tvl_budget_overrides(
    combined_runtime_overrides: dict[str, Any],
    *,
    algorithm_value: str,
    algorithm_explicit: bool,
    max_trials_value: Any,
    max_trials_explicit: bool,
) -> tuple[str, Any, bool]:
    """Apply a TVL spec's algorithm / trial budget unless the decorator set them."""
    tvl_algorithm = combined_runtime_overrides.pop("algorithm", None)
    tvl_max_trials = combined_runtime_overrides.pop("max_trials", None)
    if tvl_algorithm is not None and not algorithm_explicit:
        algorithm_value = validate_algorithm_name(tvl_algorithm)
    if tvl_max_trials is not None and not max_trials_explicit:
        _validate_max_trials(tvl_max_trials)
        max_trials_value = tvl_max_trials
        max_trials_explicit = True
    return algorithm_value, max_trials_value, max_trials_explicit


def _explicit_runtime_override_kwargs(
    combined_runtime_overrides: dict[str, Any],
) -> dict[str, Any]:
    return {
        key: value
        for key, value in combined_runtime_overrides.items()
        if key != "parallel_config"
    }


def _passthrough_decorator(func: Any) -> Any:
    """No-op decorator that returns the function unchanged when Traigent is disabled.

    Args:
        func: The function being decorated.

    Returns:
        ``func`` itself, unwrapped.
    """
    # Cast so the disabled path satisfies the declared return type without
    # wrapping: the caller only cares that the result is callable with the
    # same signature and exposes .optimize().
    return func


def _collect_optimize_settings(
    direct_inputs: dict[str, Any],
    strategy_params: Mapping[str, Any] | None,
    runtime_overrides: dict[str, Any],
    legacy_args: Any,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Merge defaults, legacy args, direct parameters and runtime overrides."""
    combined_settings = dict(_OPTIMIZE_DEFAULTS)
    if "execution_mode" in _GLOBAL_CONFIG:
        combined_settings["execution_mode"] = _GLOBAL_CONFIG["execution_mode"]
    provided_sources: dict[str, str] = {}
    record_option = _build_settings_recorder(combined_settings, provided_sources)

    if legacy_args:
        for key, value in legacy_args.iter_known_values():
            record_option(key, value, "legacy arguments")

    if strategy_params is not None:
        raise TypeError(
            "strategy presets are no longer supported; use algorithm or objectives."
        )

    for key, value in direct_inputs.items():
        record_option(key, value, "optimize parameter")

    combined_runtime_overrides = _process_runtime_overrides(
        runtime_overrides, legacy_args, record_option
    )

    # Extract inline parameter definitions and validate remaining overrides
    inline_params, remaining_overrides = _extract_inline_params(
        combined_runtime_overrides
    )
    _validate_runtime_overrides(remaining_overrides)
    return combined_settings, remaining_overrides, inline_params


def _validate_flat_bundle_options(
    *,
    eval_dataset: Any,
    custom_evaluator: Any,
    scoring_function: Any,
    metric_functions: Any,
    config_param: Any,
    auto_override_frameworks: Any,
    framework_targets: Any,
    effectuation: Any,
) -> dict[str, Any]:
    """Run flat ``@optimize`` kwargs through the grouped-bundle models.

    ``evaluation=`` / ``injection=`` bundles are validated by pydantic at
    decoration time; the same options passed flat used to skip that and fail
    later (or never). Validating the flat values with the very same models keeps
    one source of truth, so both spellings reject a bad value identically and
    the error names the argument (#2922).

    Returns:
        The model-validated value for every flat option that was given, keyed by
        option name, so a flat value behaves exactly like its bundled form
        (tuple dataset -> list, ``"no"`` -> ``False``). Options left ``None`` are
        absent from the result.
    """
    # Materialise a one-shot iterable so validation does not consume it; a bare
    # string is left alone so the model rejects it by name.
    if framework_targets is not None and not isinstance(
        framework_targets, (str, bytes, dict, list)
    ):
        try:
            framework_targets = list(framework_targets)
        except TypeError:
            pass
    evaluation_fields = {
        name: value
        for name, value in (
            ("eval_dataset", eval_dataset),
            ("custom_evaluator", custom_evaluator),
            ("scoring_function", scoring_function),
            ("metric_functions", metric_functions),
        )
        if value is not None
    }
    injection_fields = {
        name: value
        for name, value in (
            ("config_param", config_param),
            ("auto_override_frameworks", auto_override_frameworks),
            ("framework_targets", framework_targets),
            ("effectuation", effectuation),
        )
        if value is not None
    }
    validated: dict[str, Any] = {}
    if evaluation_fields:
        evaluation = EvaluationOptions.model_validate(evaluation_fields)
        validated.update({k: getattr(evaluation, k) for k in evaluation_fields})
    if injection_fields:
        injection = InjectionOptions.model_validate(injection_fields)
        validated.update({k: getattr(injection, k) for k in injection_fields})
    return validated


def _validate_default_config(default_config: Any) -> None:
    """Fail at decoration when ``default_config`` is not a finite-valued dict."""
    if default_config is None:
        return
    if not isinstance(default_config, dict):
        raise TypeError(
            f"default_config must be a dict or None, got {type(default_config).__name__}"
        )
    for key, value in default_config.items():
        if not isinstance(key, str):
            raise TypeError(
                f"default_config keys must be strings, got {type(key).__name__}"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(
                f"default_config[{key!r}] cannot be NaN or Infinity (got {value})"
            )


def _validate_framework_targets(framework_targets: Any) -> None:
    if not framework_targets:
        return
    # Fail at decoration, not on the first call: a bare name such as
    # "langchain" can never be patched (#2299).
    #
    # Exempt targets the override registry already knows, exactly as
    # FrameworkOverrideManager.activate_overrides does: a name registered
    # via register_framework_mapping() + apply_mock_overrides() has had its
    # shape accepted already, and validating it here would reject a
    # registration the manager itself honours.
    from traigent.integrations.framework_override import (
        _framework_override_manager,
        _validate_framework_target,
    )

    for framework_target in framework_targets:
        if _framework_override_manager.is_override_registered(framework_target):
            continue
        _validate_framework_target(framework_target)


def _is_max_trials_explicit(
    runtime_overrides: dict[str, Any], legacy_args: Any
) -> bool:
    if runtime_overrides.get("max_trials") is not None:
        return True
    return legacy_args is not None and legacy_args.max_trials is not None


def _require_bool_offline(offline_value: Any) -> bool:
    if not isinstance(offline_value, bool):
        raise TypeError(_OFFLINE_MUST_BE_BOOL)
    return offline_value


def _resolve_agent_identity(combined_settings: dict[str, Any]) -> Any:
    """`agent_name` is the preferred spelling; `experiment_name` is the deprecated
    alias for the same concept, so the explicit value is whichever was supplied."""
    experiment_name_value = combined_settings["experiment_name"]
    agent_name_value = combined_settings.get("agent_name")
    if agent_name_value is not None and experiment_name_value is not None:
        _warn_deprecated_once(
            "optimize.experiment_name_with_agent_name",
            "Both agent_name and experiment_name were supplied; agent_name wins. "
            "experiment_name is a deprecated alias for the agent's identity — drop it.",
            stacklevel=5,
        )
    if agent_name_value is not None:
        experiment_name_value = agent_name_value
    return experiment_name_value


def _validate_max_trials(max_trials_value: Any) -> None:
    validate_max_trials_value(max_trials_value)


def _content_less_from_settings(combined_settings: dict[str, Any]) -> Any:
    """Content-less session options: None unless the caller set one."""
    if any(
        combined_settings.get(key) is not None
        for key in ("content_less", "agent_ref", "environment")
    ):
        from traigent.cloud.content_less import ContentLessOptions

        return ContentLessOptions(
            enabled=combined_settings.get("content_less"),
            agent_ref=combined_settings.get("agent_ref"),
            environment=combined_settings.get("environment"),
        )
    return None


def _evaluation_bundle_extras(
    evaluation_bundle: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Optional surrogate/definition/task/dataset fields of the evaluation bundle."""
    if evaluation_bundle is None:
        return None, None, None, None, None
    return (
        evaluation_bundle.surrogate_evaluator,
        evaluation_bundle.surrogate_evaluator_name,
        evaluation_bundle.evaluator_definition_id or evaluation_bundle.evaluator_id,
        evaluation_bundle.task_type,
        evaluation_bundle.dataset_id,
    )


def _execution_bundle_extras(
    execution_bundle: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Bundle-only execution options (no direct ``@optimize`` kwarg exists).

    No direct @optimize(require_run_id=...) kwarg exists (execution-bundle-only
    option), so this reads straight from the bundle rather than going through
    _resolve_execution_bundle_options's direct-kwarg merge. Tri-state:
    ``None`` (no bundle, or a bundle that left the field unset) means
    "unspecified" and must stay distinguishable from an explicit ``False``
    all the way through (G1 v1.0.1 (g), F2) -- collapsing both to ``False``
    here would make an explicit ``False`` indistinguishable from "defer to
    TRAIGENT_REQUIRE_RUN_ID" downstream.
    """
    if execution_bundle is None:
        return None, None, None, None, None
    return (
        execution_bundle.require_run_id,
        execution_bundle.snapshot_store,
        execution_bundle.snapshot_certificate
        if "snapshot_certificate" in execution_bundle.model_fields_set
        else None,
        execution_bundle.snapshot_g1_deadline_days,
        execution_bundle.snapshot_uncommitted_files
        if "snapshot_uncommitted_files" in execution_bundle.model_fields_set
        else None,
    )


def _hybrid_api_kwargs(hybrid_api_options: Any) -> dict[str, Any]:
    """OptimizedFunction hybrid-API keyword arguments (defaults when unset)."""
    if not hybrid_api_options:
        return {
            "hybrid_api_endpoint": None,
            "tunable_id": None,
            "hybrid_api_transport": None,
            "hybrid_api_transport_type": "auto",
            "hybrid_api_batch_size": 1,
            "hybrid_api_batch_parallelism": 1,
            "hybrid_api_keep_alive": True,
            "hybrid_api_heartbeat_interval": 30.0,
            "hybrid_api_timeout": None,
            "hybrid_api_auth_header": None,
            "hybrid_api_auto_discover_tvars": False,
        }
    return {
        "hybrid_api_endpoint": hybrid_api_options.endpoint,
        "tunable_id": hybrid_api_options.tunable_id,
        "hybrid_api_transport": hybrid_api_options.transport,
        "hybrid_api_transport_type": hybrid_api_options.transport_type,
        "hybrid_api_batch_size": hybrid_api_options.batch_size,
        "hybrid_api_batch_parallelism": hybrid_api_options.batch_parallelism,
        "hybrid_api_keep_alive": hybrid_api_options.keep_alive,
        "hybrid_api_heartbeat_interval": hybrid_api_options.heartbeat_interval,
        "hybrid_api_timeout": hybrid_api_options.timeout,
        "hybrid_api_auth_header": hybrid_api_options.auth_header,
        "hybrid_api_auto_discover_tvars": hybrid_api_options.auto_discover_tvars,
    }


def _snapshot_kwargs(
    snapshot_store: Any,
    snapshot_certificate: bool | None,
    snapshot_g1_deadline_days: Any,
    snapshot_uncommitted_files: bool | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if snapshot_store is not None:
        kwargs["snapshot_store"] = snapshot_store
    if snapshot_certificate is not None:
        kwargs["snapshot_certificate"] = snapshot_certificate
    if snapshot_g1_deadline_days is not None:
        kwargs["snapshot_g1_deadline_days"] = snapshot_g1_deadline_days
    if snapshot_uncommitted_files is not None:
        kwargs["snapshot_uncommitted_files"] = snapshot_uncommitted_files
    return kwargs


def _normalize_decorator_constraints(
    constraints: Any, constraint_scope_var_names: Any
) -> list[Callable[..., bool]] | None:
    if not constraints:
        return None
    from traigent.api.constraints import normalize_constraints

    return normalize_constraints(constraints, constraint_scope_var_names)


def _resolve_auto_detected_configuration_space(
    func: Callable[..., Any],
    configuration_space: Any,
    default_config: Any,
    *,
    mode: str,
    min_confidence: Any,
    include: Any,
    exclude: Any,
) -> tuple[Any, Any]:
    resolved_configuration_space = configuration_space
    resolved_default_config = default_config
    if mode != "off" and not resolved_configuration_space:
        detected_config = _suggest_detected_tvars(
            func,
            mode=mode,
            min_confidence=min_confidence,
            include=include,
            exclude=exclude,
        )
        if mode == "apply" and detected_config:
            resolved_configuration_space, detected_defaults = (
                normalize_configuration_space(detected_config)
            )
            if detected_defaults:
                resolved_default_config = {
                    **detected_defaults,
                    **(resolved_default_config or {}),
                }
    return resolved_configuration_space, resolved_default_config


def _attach_optimized_function_extras(
    optimized_func: Any,
    func: Callable[..., Any],
    *,
    execution_policy: Any,
    external_service_evaluator: Any,
    hybrid_api_options: Any,
    surrogate_evaluator: Any,
    surrogate_evaluator_name: Any,
) -> None:
    optimized_func.execution_policy = execution_policy
    optimized_func.external_service_evaluator = external_service_evaluator
    optimized_func.hybrid_api_options = hybrid_api_options
    optimized_func.offline = execution_policy.offline
    # ``@traigent.requirement`` applied below ``@optimize`` stores its
    # declarations on the raw function; carry them to the wrapper.
    _declared_requirements = getattr(func, "requirements", None)
    if _declared_requirements is not None:
        optimized_func.requirements = _declared_requirements
    # Surrogate (pre-screen) scorer: read via getattr by the evaluator
    # factory (_create_effective_evaluator). Absent when unconfigured, so the
    # no-surrogate path stays byte-identical.
    if surrogate_evaluator is not None:
        optimized_func._surrogate_evaluator = surrogate_evaluator
        if isinstance(surrogate_evaluator_name, str) and surrogate_evaluator_name:
            optimized_func._surrogate_evaluator_name = surrogate_evaluator_name


def _validate_crew_declaration_args(crew: Any, role: Any, agents: Any) -> Any:
    """Validate ``crew`` / ``role`` (both or neither, backend key rules, no ``agents=``).

    Errors are fixed strings: the supplied keys are content and are never echoed.
    """
    declaration = validate_crew_declaration(crew, role)
    if declaration is not None and agents:
        raise ValueError(
            "crew and role cannot be combined with agents=; declare the crew on "
            "single-agent functions only."
        )
    return declaration


def optimize(  # NOSONAR(S107)
    *,
    objectives: list[str] | ObjectiveSchema | None = None,
    configuration_space: dict[str, Any] | ConfigSpace | None = None,
    experiment_name: str | None = None,
    agent_name: str | None = None,
    crew: str | None = None,
    role: str | None = None,
    run_title: str | None = None,
    run_description: str | None = None,
    content_less: bool | None = None,
    upload_examples: bool | None = None,
    agent_ref: str | None = None,
    environment: str | None = None,
    default_config: dict[str, Any] | None = None,
    warm_start_from: str | None = None,
    constraints: list[Constraint | BoolExpr | Callable[..., Any]] | None = None,
    safety_constraints: list[SafetyConstraint | CompoundSafetyConstraint] | None = None,
    tvl_spec: str | Path | None = None,
    tvl: TVLOptions | dict[str, Any] | None = None,
    evaluation: EvaluationOptions | dict[str, Any] | None = None,
    injection: InjectionOptions | dict[str, Any] | None = None,
    effectuation: bool = False,
    execution: ExecutionOptions | dict[str, Any] | None = None,
    evaluator: ExternalServiceEvaluator | dict[str, Any] | None = None,
    algorithm: str = _AUTO_ALGORITHM_DEFAULT,
    offline: bool = False,
    strategy_params: Mapping[str, Any] | None = None,
    smart_pruning: SmartPruningOptions | dict[str, Any] | None = None,
    # Multi-agent configuration
    agents: dict[str, AgentDefinition] | None = None,
    agent_prefixes: list[str] | None = None,
    agent_measures: dict[str, list[str]] | None = None,
    global_measures: list[str] | None = None,
    # Config persistence
    auto_load_best: bool = False,
    load_from: str | None = None,
    config_id: str | None = None,
    best_config_source: str = "off",
    best_config_strict: bool = False,
    best_config_cache_dir: str | None = None,
    best_config_cache_ttl_seconds: int = 24 * 60 * 60,
    best_config_stale_ok_ttl_seconds: int | None = None,
    enable_auto_load_dev_logs: bool | None = None,
    # Guided generation: configure here, then run via fn.optimize_with_guidance(provider)
    prompt_rewrite: dict[str, Any] | None = None,
    grow_dataset: dict[str, Any] | None = None,
    skill_train: dict[str, Any] | None = None,
    legacy: LegacyOptimizeArgs | dict[str, Any] | None = None,
    **runtime_overrides: Any,
) -> Callable[
    [Callable[_P, _R]], OptimizedFunction[_P, _R]
]:  # NOSONAR - stable public API intentionally exposes broad options
    """Decorator to make functions optimizable with Traigent.

    This is the main entry point for Traigent optimization. Decorate any function
    with @traigent.optimize to add zero-code-change optimization capabilities.
    The decorator automatically detects and optimizes LLM invocations without
    requiring any modifications to your existing code. Use the grouped bundles
    for structured parameters and the ``legacy`` argument to bridge the previous
    expansive signature when needed.

    Args:
        objectives: Target metrics to optimize. A bare name receives a direction
            only when it exactly names an SDK-owned metric; custom names require
            an ObjectiveSchema with explicit orientation and weight. Omitted values
            fall back to ``traigent.configure(objectives=...)`` or ``["accuracy"]``.
        strategy_params: Retained only for signature compatibility; a non-``None``
            value now raises ``TypeError``.
        configuration_space: Dictionary describing the search space. Keys are
            parameter names; values can be discrete lists, numeric tuples, or nested
            dicts for composite parameters.
        experiment_name: Deprecated alias of ``agent_name`` — it names the AGENT,
            not an individual run, and is kept only for back-compatibility. Prefer
            ``agent_name``; if both are given, ``agent_name`` wins.
        agent_name: Stable identity of the agent being optimized. The portal groups
            optimization history by (agent, evaluation dataset), so this string
            decides which runs share a history. **Keep it identical across every run
            of the same agent** — do not encode a variant, hypothesis, weighting,
            permutation count, or date into it, or each run becomes a separate agent
            and the history fragments into one-run pieces. To say what a particular
            run is testing, use ``run_title``. Resolution order: ``agent_name`` →
            ``experiment_name`` → the ``TRAIGENT_EXPERIMENT_NAME`` environment
            variable (read at access time) → a self-describing default derived from
            the function name, objectives, and knobs. Note the derived default
            changes when knobs or objectives change, so set this explicitly to hold
            one history across a changing search space.
        crew: Name of the crew this agent belongs to (1-128 characters from
            ``A-Z a-z 0-9 _ -``). Declare it together with ``role``; either alone raises
            ``ValueError``, as does an invalid key. Not allowed with ``agents=``. The crew
            and role keys are sent only as session metadata ``crew_declaration`` when the
            session is created; they are never written to spans, logs, telemetry or local
            result files. The backend confirms the membership only when the portal already
            agrees, otherwise it records a proposal for a portal editor. After a connected
            run, ``func.crew_binding`` holds the closed result (``status`` in ``bound``,
            ``pending_portal``, ``conflict``, ``disabled``, ``unknown``, plus ids, never
            names). Offline runs and older backends report ``unknown``.
        role: The role this agent plays in ``crew`` (1-128 characters). See ``crew``.
        run_title: Optional title for THIS run, stating what it is testing — e.g.
            ``"Check best router model"``. Free to differ on every run; it never
            affects agent identity, cohorting, scoring, or recommendations. Trimmed
            to 512 characters.
        run_description: Optional description of what this run is testing and why —
            the hypothesis or intent, recorded before results are known. Trimmed to
            4000 characters. Like ``run_title`` it is a label only.
        upload_examples: Store this run's examples with the server so the portal
            can show them (default off; env ``TRAIGENT_UPLOAD_EXAMPLES``). Without
            it the SDK does not upload the evaluation examples' texts (what a
            connected run sends: docs/api-reference/telemetry.md). When
            on, the start of a connected run sends each row's position, input and
            expected output (nothing else: no ids, metadata or tags). A run capped
            with ``max_examples`` still uploads the whole dataset, so the limits
            and refusals below apply to all of its rows. Any place
            that says off wins: ``False`` here, or a false environment value. It needs an explicit
            ``EvaluationOptions(dataset_id=...)`` and is refused with
            ``content_less``, privacy mode, ``optimization_only``, held-out test
            rows, more than 1,000 rows, or a selection of a larger dataset. The run
            starts only when the server confirms it stored every row (about 1 MiB
            per request at most). A test set
            you never declared as one cannot be recognised. A value that is not a
            string is sent as JSON text (sorted keys, no spaces, UTF-8 not escaped).
        content_less: Opt in to content-less session create (default off; env
            ``TRAIGENT_CONTENT_LESS=1`` does the same process-wide). The session
            declares capability ``content_less_v1``, a closed ``environment`` and opaque
            references instead of customer-chosen names; a Backend that does not
            advertise the capability is refused locally with ``backend_upgrade_required``
            (no plaintext fallback). ``agent_name`` is not sent in this mode.
        agent_ref: Opaque agent reference (``agentref_<32 hex>``, copied from the portal)
            that names the agent independent of code. Also read from
            ``TRAIGENT_AGENT_REF``. Only used with ``content_less``; an invalid value is
            refused locally. Without it the function-derived code identifier is used.
        environment: Run environment for a content-less session, one of
            ``production|staging|development|test|default``. Precedence: this argument >
            ``TRAIGENT_ENVIRONMENT`` > OpenTelemetry ``deployment.environment.name`` >
            ``ENVIRONMENT`` > ``TRAIGENT_ENV`` > ``default``. Production is never guessed.
        default_config: Baseline configuration materialized before the first trial.
            In seamless/attribute modes these override literal values during the
            initial run. In parameter mode the dict is converted to a TraigentConfig
            and provided as the ``config`` argument.

            Default Value Precedence (highest to lowest):
                1. Explicit ``default_config`` dict values
                2. ``ParameterRange.default`` values (e.g., ``Range(0.0, 1.0, default=0.7)``)
                3. Optimizer-suggested defaults (e.g., Optuna's suggest_* midpoint)

            Example showing precedence::

                >>> @traigent.optimize(
                ...     temperature=Range(0.0, 1.0, default=0.5),  # Precedence 2
                ...     default_config={"temperature": 0.7},      # Precedence 1 (wins)
                ... )
                ... def my_func(): ...

        constraints: Optional validators receiving ``config`` and ``metrics``. Return
            True to accept a configuration or False to skip it. These are hard,
            per-trial constraints: a config that fails one is rejected outright.
        safety_constraints: Soft, statistical safety constraints built from
            ``traigent.api.safety`` metrics (e.g. ``hallucination_rate().below(0.1)``).
            Unlike ``constraints``, each one is validated with a Clopper-Pearson
            statistical bound accumulated across completed trials; once a
            constraint's ``min_samples`` evidence floor is reached and it is
            statistically violated, the run halts with
            ``OptimizationResult.stop_reason == "safety_constraint"``. If the
            observed compliance meets the required rate but the confidence bound
            cannot yet prove it, the run still halts (fail closed) with
            ``stop_reason == "safety_constraint_insufficient_evidence"``. Below
            the evidence floor, or when satisfied, the run continues normally. See
            ``traigent.api.safety`` for the available metrics.

        TVL integration:
            tvl_spec: Path to a TVL spec. When provided (and ``tvl`` opts allow it)
                the spec becomes the authoritative configuration space/objective
                source.
            tvl: Structured ``TVLOptions`` (or dict) controlling how the spec is
                applied (configuration/objectives/budgets/constraints).

        Evaluation options:
            evaluation: Grouped evaluation settings (EvaluationOptions or dict). Use
                this bundle to supply datasets and evaluators together. When present
                it replaces the individual arguments historically passed directly.
            eval_dataset: Dataset input accepted as a JSONL path, list of paths,
                inline example dicts, or a Dataset instance with ``input`` and
                ``expected_output`` columns.
            custom_evaluator: Callback ``(func, config, example) -> ExampleResult``.
            scoring_function: Evaluator ``(output, expected, llm_metrics)``.
            metric_functions: Mapping of metric name to evaluator functions.

        Injection options:
            injection: Grouped injection settings (InjectionOptions or dict) covering
                how optimized parameters are applied.
            injection_mode: Selector for the injection mechanism (context, parameter,
                seamless). "context" (default) uses thread-safe contextvars,
                "parameter" adds explicit config param, "seamless" uses AST
                transformation for zero code changes.
            config_param: Parameter name used when ``injection_mode="parameter"``.
            auto_override_frameworks: Enables the framework override. It does not
                auto-detect classes: it only takes effect together with
                ``framework_targets``, and with no targets it overrides nothing
                (a warning is emitted).
            framework_targets: Explicit list of framework classes as dotted
                ``module.ClassName`` paths (for example ``"openai.OpenAI"``). Bare
                names such as ``"OpenAI"`` raise ``ConfigurationError``.
            effectuation: Opt-in executable TVAR effectuation. Defaults to False.

        Execution options:
            execution: Grouped execution settings (ExecutionOptions or dict) spanning
                orchestration, storage, and parallelism.
            algorithm: Optimizer selector. ``auto`` (default) uses managed
                orchestration with local fallback, ``grid``/``random`` stay
                local, and known smart optimizers require managed orchestration.
            offline: Force local-only, zero-egress resolution.
            local_storage_path: Location for local result storage. Falls back
                to ``TRAIGENT_RESULTS_FOLDER`` or ``~/.traigent/`` when omitted.
            minimal_logging: Toggle for reduced logging noise in offline local runs.
            parallel_config: Consolidated parallel configuration (ParallelConfig
                or dict). Preferred path for controlling concurrency.
            max_total_examples: Global sample budget across all trials.
                In a local run, setting it explicitly also counts as consent
                to run trials whose cost cannot be measured (see "Cost
                safeguards"), but it
                does not raise ``max_trials``. When passed to ``.optimize()``
                it is kept on the function object for later calls.
            samples_include_pruned: Whether pruned trials count toward the sample budget.
            smart_pruning: Optional cloud smart-pruning profile. Accepts a dict or
                ``SmartPruningOptions`` matching
                ``optimization/smart_pruning_schema.json``. The SDK sends it on
                session creation and emits content-free intermediate reports only
                for managed/cloud runs.

        Cost safeguards:
            cost_limit: Planned maximum USD spend per optimization run (actual
                spend can exceed it). Defaults to
                TRAIGENT_RUN_COST_LIMIT env var or $2.00. Passing
                ``cost_approved=True`` without a Python ``cost_limit`` uses
                $2.00 even if TRAIGENT_RUN_COST_LIMIT is set (a nonempty
                TRAIGENT_RUN_COST_LIMIT still makes the cap explicit). It
                cannot bound spend it cannot see. If a trial's cost cannot
                be measured, the run may fail (``OptimizationError`` caused by
                ``CostTrackingRequiredError``) or stop early; see
                docs/user-guide/cost_capture.md for when each applies. Explicit ``max_trials`` or ``max_total_examples`` can
                change that early stop in a local run. ``max_trials=None`` does
                not count.
                The limit is enforced between trials, not inside one: a
                single expensive trial can overshoot it by roughly that
                trial's cost (plus in-flight parallel trials) before the next
                admission check stops new work.
            cost_approved: Skip cost approval prompt. Use with caution in production.
            estimated_calls_per_example: Expected LLM calls per evaluated
                example (self-consistency voting, repair passes, model
                cascades). Multiplies the per-example base cost in the
                pre-run estimate and scales the runtime cost-divergence EMA
                seed by the same factor, so per-trial actuals for a
                multi-call agent are compared against a calibrated baseline
                instead of a single-call default. Defaults to 1.
            metric_limit: Soft cumulative stop for a named completed-trial metric.
                Requires metric_name. Use for counters such as total tokens or
                cumulative latency, not spend control (use cost_limit for that).
            metric_name: Metric summed by metric_limit.
            semantic_saturation: Opt-in stop condition config matching
                TraigentSchema
                ``optimization/semantic_saturation_schema.json``. When provided,
                the SDK evaluates per-example metric-vector churn and continuous
                objective improvement using sanitized diagnostics only.

        Additional controls:
            legacy: Adapter for the legacy decorator signature. Accepts either a
                LegacyOptimizeArgs instance or a dict with the historic keyword
                arguments. Values provided here merge with the explicit parameters.
            **runtime_overrides: Stop-condition and budget knobs accepted by
                the decorator. The currently supported keys are:
                ``metric_limit``, ``metric_name``,
                ``metric_include_pruned``, ``plateau_window``,
                ``plateau_epsilon``, ``semantic_saturation``, ``cost_limit``,
                ``cost_approved``, ``estimated_calls_per_example``,
                ``tie_breakers``, and ``tvl_parameter_agents``.
                Note: ``algorithm`` and ``max_trials`` are first-class
                parameters of this decorator (not in ``**runtime_overrides``);
                ``timeout`` is supported on
                ``OptimizedFunction.optimize(timeout=...)`` at call time,
                not on the decorator. Tuned-variable detection controls
                (``auto_detect_tvars`` and friends) are available as
                first-class parameters.

    Warning:
        Optimization runs multiple LLM calls. Use
        ``traigent.testing.enable_mock_mode_for_quickstart()`` for local testing.
        Cost estimates are approximations; actual billing is determined by your LLM provider.
        Traigent cost limits, alerts, thresholds, and stop conditions are best-effort
        local guardrails, not provider-side billing caps.
        See DISCLAIMER.md for full liability terms.

    Important - Configuration Access:
        Traigent does NOT automatically override function parameters. The default
        injection_mode="context" stores trial configuration in context variables.
        To access trial config, use ``traigent.get_trial_config()`` or the simpler
        ``traigent.get_config()`` which works both during and after optimization.

        WRONG - relying on parameter defaults to be overridden::

            @traigent.optimize(configuration_space={"model": ["gpt-5.6-sol", "gpt-3.5"]})
            def my_func(model: str = "gpt-5.6-sol"):  # model will stay "gpt-5.6-sol"!
                return call_llm(model=model)

        CORRECT - explicitly fetch trial config::

            @traigent.optimize(configuration_space={"model": ["gpt-5.6-sol", "gpt-3.5"]})
            def my_func():
                cfg = traigent.get_config()  # Works during trials and after apply_best_config
                return call_llm(model=cfg["model"])

        Note: ``get_trial_config()`` raises ``OptimizationStateError`` if called
        outside an active trial - use it when you want strict validation.
        ``get_config()`` is the recommended approach for most use cases.

    Returns:
        OptimizedFunction: Wrapper that adds optimization methods to your function:
            - optimize(): Run optimization and return results
            - get_best_config(): Get current best configuration
            - set_config(): Manually set configuration
            - reset(): Reset to default configuration

    Raises:
        ConfigurationError: If configuration is invalid or incompatible, or a
            framework override target is invalid.
        ValidationError: If the evaluation dataset path cannot be loaded (for
            example, the file does not exist). Raised at decoration time.
            ``ValidationError`` is not a subclass of ``ConfigurationError``;
            import it from ``traigent.utils.exceptions``.

    Examples:
        Basic usage with automatic framework override:

        >>> @traigent.optimize(
        ...     objectives=["accuracy"],
        ...     evaluation={"eval_dataset": "qa_test.jsonl"},
        ...     configuration_space={
        ...         "model": ["gpt-5.6-terra", "gpt-5.6-sol"],
        ...         "temperature": [0.1, 0.5, 0.9]
        ...     }
        ... )
        ... def answer_question(question: str) -> str:
        ...     # Your existing code - no changes needed!
        ...     llm = OpenAI(model="gpt-5.6-terra", temperature=0.7)
        ...     return llm.complete(question)

        Multi-objective optimization with constraints:

        >>> @traigent.optimize(
        ...     objectives=["accuracy", "cost"],
        ...     evaluation={"eval_dataset": "support_tickets.jsonl"},
        ...     configuration_space={
        ...         "model": ["gpt-5.6-terra", "gpt-5.6-sol"],
        ...         "temperature": (0.0, 1.0),
        ...         "max_tokens": [100, 500, 1000]
        ...     },
        ...     constraints=[
        ...         lambda cfg: cfg["max_tokens"] <= 500 if cfg["model"] == "gpt-5.6-sol" else True,
        ...         lambda cfg, metrics: metrics.get("cost") is not None
        ...         and metrics["cost"] <= 0.10
        ...     ]
        ... )
        ... def handle_ticket(ticket: str) -> str:
        ...     return support_chain.run(ticket)

        Offline local optimization:

        >>> from traigent.core.objectives import create_default_objectives
        >>> medical_objectives = create_default_objectives(
        ...     ["accuracy", "safety"],
        ...     orientations={"safety": "maximize"},
        ... )
        >>> @traigent.optimize(
        ...     objectives=medical_objectives,
        ...     evaluation={"eval_dataset": "medical_qa.jsonl"},
        ...     execution={
        ...         "offline": True,
        ...         "local_storage_path": "./my_optimizations",
        ...         "minimal_logging": True,
        ...     },
        ...     configuration_space={
        ...         "model": ["gpt-5.6-sol", "claude-haiku-4-5-20251001"],
        ...         "temperature": [0.1, 0.3, 0.5],
        ...         "safety_filter": ["strict", "moderate"]
        ...     }
        ... )
        ... def medical_assistant(patient_query: str) -> str:  # doctest: +SKIP
        ...     # Data never leaves your infrastructure
        ...     return process_medical_query(patient_query)

    Note:
        Set TRAIGENT_DISABLED=1 environment variable to disable all optimization.
        The decorator becomes a pass-through that returns the original function.
    """
    # A removed alias passed as None means "not passed": strip it before any
    # check, so @optimize(strategy=None) behaves as if the key were absent.
    runtime_overrides, legacy = _strip_none_removed_aliases(runtime_overrides, legacy)

    # Explicitly supplied removed parameters are rejected before any shortcut
    # (including the TRAIGENT_DISABLED pass-through below).
    _reject_removed_names_early(runtime_overrides, legacy)

    # Check if Traigent is disabled via environment variable
    # When disabled, @optimize becomes a no-op that returns the original function
    if is_traigent_disabled():
        logger.debug("Traigent disabled via TRAIGENT_DISABLED env var, returning no-op")

        return _passthrough_decorator

    crew_declaration_value = _validate_crew_declaration_args(crew, role, agents)

    legacy_args = _parse_legacy_args(legacy)
    max_trials_explicit = _is_max_trials_explicit(runtime_overrides, legacy_args)
    algorithm_explicit = _algorithm_is_explicit(algorithm, legacy_args)

    direct_inputs = {
        "objectives": objectives,
        "configuration_space": configuration_space,
        "experiment_name": experiment_name,
        "agent_name": agent_name,
        "run_title": run_title,
        "run_description": run_description,
        "content_less": content_less,
        "upload_examples": upload_examples,
        "agent_ref": agent_ref,
        "environment": environment,
        "default_config": default_config,
        "warm_start_from": warm_start_from,
        "constraints": constraints,
        "safety_constraints": safety_constraints,
        "tvl_spec": tvl_spec,
        "tvl": tvl,
        "evaluation": evaluation,
        "injection": injection,
        "effectuation": effectuation,
        "execution": execution,
        "evaluator": evaluator,
        "algorithm": algorithm,
        "offline": offline,
        "smart_pruning": smart_pruning,
        "agents": agents,
        "agent_prefixes": agent_prefixes,
        "agent_measures": agent_measures,
        "global_measures": global_measures,
        "auto_load_best": auto_load_best,
        "load_from": load_from,
        "config_id": config_id,
        "best_config_source": best_config_source,
        "best_config_strict": best_config_strict,
        "best_config_cache_dir": best_config_cache_dir,
        "best_config_cache_ttl_seconds": best_config_cache_ttl_seconds,
        "best_config_stale_ok_ttl_seconds": best_config_stale_ok_ttl_seconds,
        "enable_auto_load_dev_logs": enable_auto_load_dev_logs,
    }
    combined_settings, combined_runtime_overrides, inline_params = (
        _collect_optimize_settings(
            direct_inputs, strategy_params, runtime_overrides, legacy_args
        )
    )

    eval_dataset = combined_settings["eval_dataset"]
    objectives = combined_settings["objectives"]
    configuration_space = combined_settings["configuration_space"]
    default_config = combined_settings["default_config"]
    _validate_default_config(default_config)
    constraints = combined_settings["constraints"]
    safety_constraints = combined_settings["safety_constraints"]

    # Process ConfigSpace constraints
    config_space_constraints, config_space_var_names, _ = (
        _process_config_space_constraints(configuration_space, constraints)
    )
    constraint_scope_var_names = _build_constraint_scope_var_names(
        configuration_space,
        inline_params,
        config_space_var_names,
    )

    raw_configuration_space = configuration_space

    # Normalize configuration_space and merge defaults
    configuration_space, default_config, constraints = (
        _normalize_config_space_and_defaults(
            configuration_space,
            inline_params,
            default_config,
            config_space_constraints,
            constraints,
        )
    )
    _validate_constraint_satisfiability(
        raw_configuration_space,
        inline_params,
        constraints,
        constraint_scope_var_names,
    )

    # Note: Constraint normalization is deferred until after TVL artifact application
    # to allow merging of user constraints with TVL constraints
    injection_mode = combined_settings["injection_mode"]
    config_param = combined_settings["config_param"]
    auto_override_frameworks = combined_settings["auto_override_frameworks"]
    framework_targets = combined_settings["framework_targets"]
    effectuation = combined_settings["effectuation"]
    algorithm_value = validate_algorithm_name(combined_settings["algorithm"])
    offline_value = _require_bool_offline(combined_settings["offline"])
    evaluator_value = combined_settings["evaluator"]
    legacy_execution_options = {
        key: combined_settings[key]
        for key in _LEGACY_EXECUTION_OPTION_KEYS
        if key in combined_settings
    }
    local_storage_path = combined_settings["local_storage_path"]
    minimal_logging = combined_settings["minimal_logging"]
    parallel_config = combined_settings["parallel_config"]
    max_total_examples = _validated_max_total_examples(
        combined_settings["max_total_examples"]
    )
    samples_include_pruned = combined_settings["samples_include_pruned"]
    winner_stability_reps = _coerce_winner_stability_reps(
        combined_settings["winner_stability_reps"]
    )
    example_timeout = _coerce_example_timeout(combined_settings["example_timeout"])
    smart_pruning_value = combined_settings["smart_pruning"]
    custom_evaluator = combined_settings["custom_evaluator"]
    scoring_function = combined_settings["scoring_function"]
    metric_functions = combined_settings["metric_functions"]
    flat_validated = _validate_flat_bundle_options(
        eval_dataset=eval_dataset,
        custom_evaluator=custom_evaluator,
        scoring_function=scoring_function,
        metric_functions=metric_functions,
        config_param=config_param,
        auto_override_frameworks=auto_override_frameworks,
        framework_targets=framework_targets,
        effectuation=effectuation,
    )
    eval_dataset = flat_validated.get("eval_dataset", eval_dataset)
    custom_evaluator = flat_validated.get("custom_evaluator", custom_evaluator)
    scoring_function = flat_validated.get("scoring_function", scoring_function)
    metric_functions = flat_validated.get("metric_functions", metric_functions)
    config_param = flat_validated.get("config_param", config_param)
    framework_targets = flat_validated.get("framework_targets", framework_targets)
    # The boolean flags are coerced only AFTER bundle resolution: coercing first
    # would turn a flat "no" into the default False and let a conflicting
    # injection= bundle win silently instead of raising the conflict error.
    flat_auto_override = auto_override_frameworks
    flat_effectuation = effectuation
    tvl_spec_value = combined_settings["tvl_spec"]
    # Multi-agent configuration
    agents_config = combined_settings["agents"]
    agent_prefixes_config = combined_settings["agent_prefixes"]
    agent_measures_config = combined_settings["agent_measures"]
    global_measures_config = combined_settings["global_measures"]
    # Config persistence
    auto_load_best_config = combined_settings["auto_load_best"]
    load_from_config = combined_settings["load_from"]
    config_id_value = combined_settings["config_id"]
    best_config_source_value = combined_settings["best_config_source"]
    best_config_strict_value = combined_settings["best_config_strict"]
    best_config_cache_dir_value = combined_settings["best_config_cache_dir"]
    best_config_cache_ttl_seconds_value = combined_settings[
        "best_config_cache_ttl_seconds"
    ]
    best_config_stale_ok_ttl_seconds_value = combined_settings[
        "best_config_stale_ok_ttl_seconds"
    ]
    enable_auto_load_dev_logs_value = combined_settings["enable_auto_load_dev_logs"]
    # Optimizer limits
    max_trials_value = combined_settings["max_trials"]
    _validate_max_trials(max_trials_value)
    # Agent identity (decorator > env var > func.__name__ at decoration time).
    experiment_name_value = _resolve_agent_identity(combined_settings)
    # Per-run narrative. Deliberately NOT part of identity resolution above: these
    # vary per run by design, and folding them into identity is exactly what
    # fragments an agent's optimization history into one-run cohorts.
    run_title_value: str | None = combined_settings.get("run_title") or None
    run_description_value: str | None = combined_settings.get("run_description") or None
    # Content-less session options: None unless the caller set one (legacy/env then).
    content_less_value = _content_less_from_settings(combined_settings)
    # Warm-start: prior experiment id to seed this run (empty string -> None).
    warm_start_from_value: str | None = combined_settings.get("warm_start_from") or None
    # Tuned variable auto-detection
    auto_detect_tvars_value = combined_settings["auto_detect_tvars"]
    auto_detect_tvars_mode_value = combined_settings["auto_detect_tvars_mode"]
    auto_detect_tvars_min_confidence_value = combined_settings[
        "auto_detect_tvars_min_confidence"
    ]
    auto_detect_tvars_include_value = combined_settings["auto_detect_tvars_include"]
    auto_detect_tvars_exclude_value = combined_settings["auto_detect_tvars_exclude"]

    effective_auto_detect_tvars_mode = _resolve_auto_detect_tvars_mode(
        auto_detect_tvars_value, auto_detect_tvars_mode_value
    )
    auto_detect_tvars_min_confidence = _coerce_auto_detect_tvars_min_confidence(
        auto_detect_tvars_min_confidence_value
    )
    auto_detect_tvars_include = _coerce_auto_detect_tvars_name_filter(
        auto_detect_tvars_include_value, "auto_detect_tvars_include"
    )
    auto_detect_tvars_exclude = _coerce_auto_detect_tvars_name_filter(
        auto_detect_tvars_exclude_value, "auto_detect_tvars_exclude"
    )

    defaults = dict(_OPTIMIZE_DEFAULTS)

    evaluation_bundle = _coerce_bundle(
        combined_settings["evaluation"], EvaluationOptions, "evaluation"
    )
    injection_bundle = _coerce_bundle(
        combined_settings["injection"], InjectionOptions, "injection"
    )
    execution_bundle = _coerce_bundle(
        combined_settings["execution"], ExecutionOptions, "execution"
    )
    tvl_bundle = _coerce_bundle(combined_settings["tvl"], TVLOptions, "tvl")
    if _execution_bundle_sets_algorithm(execution_bundle):
        algorithm_explicit = True

    # Resolve options from bundles
    eval_dataset, custom_evaluator, scoring_function, metric_functions = (
        _resolve_evaluation_bundle_options(
            evaluation_bundle,
            eval_dataset,
            custom_evaluator,
            scoring_function,
            metric_functions,
            defaults,
        )
    )

    # Validate custom_evaluator signature early to catch interface mismatches
    _validate_custom_evaluator_if_present(custom_evaluator)

    # Optional surrogate (pre-screen) scorer from the evaluation bundle. Resolved
    # here (decorator source only) and validated early; stashed on the
    # OptimizedFunction below so the evaluator factory can attach it.
    (
        surrogate_evaluator,
        surrogate_evaluator_name,
        evaluator_definition_id,
        task_type,
        dataset_id,
    ) = _evaluation_bundle_extras(evaluation_bundle)
    _validate_surrogate_evaluator_if_present(surrogate_evaluator)

    (
        injection_mode,
        config_param,
        auto_override_frameworks,
        framework_targets,
        effectuation,
    ) = _resolve_injection_bundle_options(
        injection_bundle,
        injection_mode,
        config_param,
        auto_override_frameworks,
        framework_targets,
        effectuation,
        defaults,
    )
    auto_override_frameworks = _prefer_flat_validated(
        auto_override_frameworks,
        flat_auto_override,
        flat_validated,
        "auto_override_frameworks",
    )
    effectuation = _prefer_flat_validated(
        effectuation, flat_effectuation, flat_validated, "effectuation"
    )
    # Validate the effective targets (flat or bundled) once, at decoration.
    _validate_framework_targets(framework_targets)

    base_execution_options = ResolvedExecutionOptions(
        algorithm=algorithm_value,
        offline=offline_value,
        evaluator=evaluator_value,
        local_storage_path=local_storage_path,
        minimal_logging=minimal_logging,
        parallel_config=parallel_config,
        max_total_examples=max_total_examples,
        samples_include_pruned=samples_include_pruned,
        smart_pruning=smart_pruning_value,
        winner_stability_reps=winner_stability_reps,
        example_timeout=example_timeout,
        legacy_options=legacy_execution_options,
    )
    resolved_execution = _resolve_execution_bundle_options(
        execution_bundle,
        base_execution_options,
        defaults,
    )
    algorithm_value = validate_algorithm_name(resolved_execution.algorithm)
    offline_value = _require_bool_offline(resolved_execution.offline)
    evaluator_value = resolved_execution.evaluator
    local_storage_path = resolved_execution.local_storage_path
    minimal_logging = resolved_execution.minimal_logging
    minimal_logging_explicit = _is_minimal_logging_explicit(
        runtime_overrides, legacy_args, execution_bundle
    )
    parallel_config = resolved_execution.parallel_config
    max_total_examples = _validated_max_total_examples(
        resolved_execution.max_total_examples
    )
    samples_include_pruned = resolved_execution.samples_include_pruned
    smart_pruning_value = resolved_execution.smart_pruning
    winner_stability_reps_value = resolved_execution.winner_stability_reps
    example_timeout_value = _coerce_example_timeout(resolved_execution.example_timeout)
    legacy_execution_options = resolved_execution.legacy_options
    # No direct @optimize(require_run_id=...) kwarg exists (execution-bundle-only
    # option), so this reads straight from the bundle rather than going through
    # _resolve_execution_bundle_options's direct-kwarg merge. Tri-state:
    # ``None`` (no bundle, or a bundle that left the field unset) means
    # "unspecified" and must stay distinguishable from an explicit ``False``
    # all the way through (G1 v1.0.1 (g), F2) -- collapsing both to ``False``
    # here would make an explicit ``False`` indistinguishable from "defer to
    # TRAIGENT_REQUIRE_RUN_ID" downstream.
    (
        require_run_id_value,
        snapshot_store_value,
        snapshot_certificate_value,
        snapshot_g1_deadline_value,
        snapshot_uncommitted_value,
    ) = _execution_bundle_extras(execution_bundle)
    smart_pruning_config = _normalize_smart_pruning_options(smart_pruning_value)
    external_service_evaluator = _resolve_external_service_evaluator(
        evaluator_value,
        legacy_execution_options,
    )
    hybrid_api_options = (
        external_service_evaluator.hybrid_api
        if external_service_evaluator is not None
        else None
    )
    hybrid_api_kwargs = _hybrid_api_kwargs(hybrid_api_options)

    tvl_options = _resolve_tvl_options(tvl_spec_value, tvl_bundle)
    (
        configuration_space,
        objectives,
        constraints,
        default_config,
        eval_dataset,
        promotion_gate,
    ) = _apply_tvl_options_if_present(
        tvl_options,
        configuration_space,
        objectives,
        constraints,
        default_config,
        eval_dataset,
        combined_runtime_overrides,
    )
    constraint_scope_var_names = _augment_constraint_scope_var_names(
        constraint_scope_var_names, configuration_space
    )

    # A TVL spec's exploration budget/strategy applies unless the decorator
    # supplied an explicit value (explicit arguments win).
    algorithm_value, max_trials_value, max_trials_explicit = (
        _apply_tvl_budget_overrides(
            combined_runtime_overrides,
            algorithm_value=algorithm_value,
            algorithm_explicit=algorithm_explicit,
            max_trials_value=max_trials_value,
            max_trials_explicit=max_trials_explicit,
        )
    )

    if samples_include_pruned is None:
        samples_include_pruned = True

    _validate_objectives(objectives)
    execution_policy = _resolve_execution_policy_from_options(
        algorithm=algorithm_value,
        offline=offline_value,
        legacy_options=legacy_execution_options,
        source_hint="optimize",
    )
    runtime_execution_mode = _runtime_execution_mode_for_policy(
        execution_policy,
        external_service_evaluator,
    )
    runtime_algorithm_value = _runtime_algorithm_for_policy(
        execution_policy,
        external_service_evaluator,
    )

    optimized_function_kwargs: dict[str, Any] = {
        "eval_dataset": eval_dataset,
        "algorithm": runtime_algorithm_value,
        "safety_constraints": safety_constraints,
        "config_param": config_param,
        "auto_override_frameworks": auto_override_frameworks,
        "framework_targets": framework_targets,
        "effectuation": bool(effectuation),
        "execution_mode": runtime_execution_mode,
        **hybrid_api_kwargs,
        "local_storage_path": local_storage_path,
        "minimal_logging": minimal_logging,
        "max_total_examples": max_total_examples,
        "samples_include_pruned": samples_include_pruned,
        "winner_stability_reps": winner_stability_reps_value,
        "example_timeout": example_timeout_value,
        "require_run_id": require_run_id_value,
        # Only the default snapshot reads this: it stays off in privacy mode.
        "privacy_requested": bool(legacy_execution_options.get("privacy_enabled")),
        **_snapshot_kwargs(
            snapshot_store_value,
            snapshot_certificate_value,
            snapshot_g1_deadline_value,
            snapshot_uncommitted_value,
        ),
        "smart_pruning": smart_pruning_config,
        "custom_evaluator": custom_evaluator,
        "scoring_function": scoring_function,
        "metric_functions": metric_functions,
        "evaluator_definition_id": evaluator_definition_id,
        "task_type": task_type,
        "dataset_id": dataset_id,
        "execution_policy": execution_policy,
        # Multi-agent configuration
        "agents": agents_config,
        "agent_prefixes": agent_prefixes_config,
        "agent_measures": agent_measures_config,
        "global_measures": global_measures_config,
        # Config persistence
        "auto_load_best": auto_load_best_config,
        "load_from": load_from_config,
        "config_id": config_id_value,
        "best_config_source": best_config_source_value,
        "best_config_strict": best_config_strict_value,
        "best_config_cache_dir": best_config_cache_dir_value,
        "best_config_cache_ttl_seconds": best_config_cache_ttl_seconds_value,
        "best_config_stale_ok_ttl_seconds": best_config_stale_ok_ttl_seconds_value,
        "enable_auto_load_dev_logs": enable_auto_load_dev_logs_value,
        # TVL promotion gate for statistical best-config selection
        "promotion_gate": promotion_gate,
        # Optimizer limits (extracted from combined_settings)
        "max_trials": max_trials_value,
        "_max_trials_explicit": max_trials_explicit,
        # Per-run narrative — labels only, never identity.
        "run_title": run_title_value,
        "run_description": run_description_value,
        "content_less": content_less_value,
        "upload_examples": combined_settings["upload_examples"],
        # Warm-start: seed this run from a prior experiment's learned configs.
        "warm_start_from": warm_start_from_value,
        # Guided-generation defaults (consumed by optimize_with_guidance)
        "prompt_rewrite": prompt_rewrite,
        "grow_dataset": grow_dataset,
        "skill_train": skill_train,
    }

    def decorator(func: Callable[_P, _R]) -> OptimizedFunction[_P, _R]:
        """Actual decorator function.

        Args:
            func: Function to optimize

        Returns:
            OptimizedFunction wrapper
        """
        _check_deprecated_objective_kwargs(combined_runtime_overrides)

        logger.debug(f"Decorating function {func.__name__} with @traigent.optimize")

        resolved_schema = _resolve_objective_schema(objectives)

        requested_execution_mode = legacy_execution_options.get("execution_mode")
        actual_execution_mode = runtime_execution_mode.value

        actual_injection_mode = _resolve_injection_mode_enum(injection_mode)

        _log_execution_mode_warnings(
            runtime_execution_mode,
            actual_execution_mode,
            local_storage_path,
            minimal_logging,
            minimal_logging_explicit=minimal_logging_explicit,
        )

        user_parallel_config = coerce_parallel_config(parallel_config)
        # A TVL spec can inject ``parallel_config`` into the runtime overrides
        # (``parallel_trials`` -> ``ParallelConfig``). It is merged here, below
        # the decorator's own value, because it is also passed explicitly to
        # ``OptimizedFunction`` and would otherwise raise "got multiple values
        # for keyword argument 'parallel_config'".
        tvl_parallel_config = combined_runtime_overrides.get("parallel_config")
        combined_parallel_config, parallel_sources = merge_parallel_configs(
            [
                (coerce_parallel_config(tvl_parallel_config), "tvl"),
                (user_parallel_config, "decorator"),
            ]
        )
        if parallel_sources:
            logger.debug(
                "Decorator parallel configuration sources: %s", parallel_sources
            )

        # Normalize Constraint/BoolExpr objects to callables for the optimizer
        # This is done after TVL artifact application to include all constraints
        normalized_constraints = _normalize_decorator_constraints(
            constraints, constraint_scope_var_names
        )

        # Remove keys from runtime overrides that are passed explicitly below
        # to avoid "got multiple values for keyword argument" errors.
        # TVL budget application can inject max_trials into runtime_overrides
        # (via _apply_tvl_artifact), but we pass it explicitly as well.
        combined_runtime_overrides.pop("algorithm", None)
        combined_runtime_overrides.pop("max_trials", None)

        # Tuned variable auto-detection:
        # - suggest mode logs candidates
        # - apply mode auto-materializes configuration_space
        resolved_configuration_space, resolved_default_config = (
            _resolve_auto_detected_configuration_space(
                func,
                configuration_space,
                default_config,
                mode=effective_auto_detect_tvars_mode,
                min_confidence=auto_detect_tvars_min_confidence,
                include=auto_detect_tvars_include,
                exclude=auto_detect_tvars_exclude,
            )
        )

        # #1372: loudly warn if CONTEXT-mode tuned knobs shadow the wrapped
        # function's own parameters (silent no-op sweep otherwise).
        _warn_context_mode_param_shadowing(
            func,
            resolved_configuration_space,
            actual_injection_mode,
            config_param,
        )

        # #2021: loudly warn if the space enumerates exactly one configuration
        # (every knob pinned), so the reported "best" is the only candidate.
        _warn_degenerate_configuration_space(func, resolved_configuration_space)
        _warn_degenerate_knob_variation(func, resolved_configuration_space)  # #2025

        # Experiment name resolution (#1422).
        #
        # _experiment_name on OptimizedFunction stores ONLY the explicit decorator value
        # so the getter can lazily check TRAIGENT_EXPERIMENT_NAME at each access —
        # callers that set the env var AFTER decoration must see it take effect.
        #
        # The self-describing default (func name + objectives + knobs) is precomputed
        # here because the inputs are fully resolved at decoration time; it is stored
        # in _default_experiment_name and used by the getter as the last resort, after
        # the explicit value and the env var are both absent.
        #
        # Priority resolved in OptimizedFunction.experiment_name getter (highest → lowest):
        #   1. Explicit experiment_name decorator argument → _experiment_name (not None).
        #   2. TRAIGENT_EXPERIMENT_NAME env var — checked at ACCESS time (not decoration time).
        #   3. Self-describing default → _default_experiment_name.
        #   4. Bare func.__name__ (if no objectives/knobs were registered).
        default_experiment_name: str | None = None
        if experiment_name_value is None:
            default_experiment_name = _build_default_experiment_name(
                func.__name__, resolved_schema, resolved_configuration_space
            )

        # Approximate resolved name for the creation log (decoration-time snapshot only).
        effective_experiment_name = (
            experiment_name_value
            or os.environ.get("TRAIGENT_EXPERIMENT_NAME")
            or default_experiment_name
            or func.__name__
        )

        optimized_func: OptimizedFunction[_P, _R] = OptimizedFunction(  # type: ignore[assignment]
            func=func,
            objectives=resolved_schema,
            configuration_space=resolved_configuration_space,
            default_config=resolved_default_config,
            constraints=normalized_constraints,
            injection_mode=actual_injection_mode,
            parallel_config=combined_parallel_config,
            requested_execution_mode=requested_execution_mode,
            # Experiment display name: only the explicit value goes into _experiment_name
            # so that TRAIGENT_EXPERIMENT_NAME is checked lazily at access time.
            # The precomputed self-describing default is stored separately.
            experiment_name=experiment_name_value,
            _default_experiment_name=default_experiment_name,
            **optimized_function_kwargs,
            **_explicit_runtime_override_kwargs(combined_runtime_overrides),
        )
        if crew_declaration_value is not None:
            optimized_func.crew_declaration = crew_declaration_value
        _attach_optimized_function_extras(
            optimized_func,
            func,
            execution_policy=execution_policy,
            external_service_evaluator=external_service_evaluator,
            hybrid_api_options=hybrid_api_options,
            surrogate_evaluator=surrogate_evaluator,
            surrogate_evaluator_name=surrogate_evaluator_name,
        )

        logger.info(
            f"Created optimizable function: {func.__name__} (experiment_name={effective_experiment_name!r})"
        )

        # cast so mypy sees OptimizedFunction[_P, _R] rather than
        # OptimizedFunction[Any, Any] (the constructor takes Callable[..., Any]
        # to stay compatible with diverse callers; the generic parameters are
        # threaded through the factory, not the __init__ signature).
        return cast(OptimizedFunction[_P, _R], optimized_func)

    return decorator
