"""Custom exceptions for Traigent SDK."""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability CONC-Quality-Security FUNC-ORCH-LIFECYCLE FUNC-CLOUD-HYBRID FUNC-SECURITY REQ-ORCH-003 REQ-CLOUD-009 REQ-SEC-010 SYNC-OptimizationFlow SYNC-CloudHybrid

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any, ClassVar

from traigent.utils.exception_pickling import PicklableExceptionMixin
from traigent.utils.money import format_usd

if TYPE_CHECKING:
    from traigent.core.exception_handler import VendorErrorCategory


def _traigent_excepthook(exc_type, exc_value, exc_tb):
    """Custom exception hook for clean ConfigurationError output.

    Shows just the error message without full traceback for ConfigurationError,
    unless TRAIGENT_DEBUG is set.
    """
    if issubclass(exc_type, ConfigurationError) and not os.getenv("TRAIGENT_DEBUG"):
        # Clean output: just the exception type and message
        print(
            f"{exc_type.__module__}.{exc_type.__name__}: {exc_value}", file=sys.stderr
        )
        sys.exit(1)
    else:
        # Default behavior for other exceptions
        sys.__excepthook__(exc_type, exc_value, exc_tb)


# Install custom hook (only if not already customized)
if sys.excepthook is sys.__excepthook__:
    sys.excepthook = _traigent_excepthook


class TraigentError(PicklableExceptionMixin, Exception):
    """Base exception for all Traigent-related errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(TraigentError):
    """Error in optimization configuration.

    This error is raised when:
    - Configuration values are invalid or malformed
    - Configuration features are not yet supported (e.g., cloud remote execution)
    - Required configuration is missing

    Set TRAIGENT_DEBUG=1 to see full tracebacks.
    """


class ProviderValidationError(ConfigurationError):
    """Error type for reporting failed provider API key validation.

    Raised before the first trial of a paid run (a cost limit is set or cost
    is approved, mock mode off) when a provider key the run will use is missing,
    invalid or out of funds. The message names the provider and error type,
    never key material. Set ``TRAIGENT_SKIP_PROVIDER_VALIDATION=true`` to skip
    the check. You can also call :func:`traigent.providers.validate_providers`
    yourself and raise this exception from your own code.

    Attributes:
        failed_providers: List of (provider, error_type) tuples that failed.
        details: Dict with additional error context.

    Example:
        >>> from traigent.providers import get_failed_providers, validate_providers
        >>> from traigent.utils.exceptions import ProviderValidationError
        >>> results = validate_providers(["gpt-4o-mini", "claude-haiku-4-5-20251001"])
        >>> failed = get_failed_providers(results)
        >>> if failed:
        ...     raise ProviderValidationError(
        ...         f"Provider validation failed: {failed}", failed_providers=failed
        ...     )
    """

    def __init__(
        self,
        message: str,
        failed_providers: list[tuple[str, str]] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.failed_providers = failed_providers or []


class ValidationError(TraigentError):
    """Error in input validation."""


class TraigentValidationError(ValidationError):
    """Enhanced validation error with helpful suggestions."""


class TVLValidationError(ValidationError):
    """Raised when a TVL specification or constraint is invalid."""


class TVLConstraintError(TVLValidationError):
    """Raised when a TVL constraint fails at runtime."""


class ClientError(TraigentError):
    """Error in client communication or configuration."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.status_code = status_code


class StandardizedClientError(ClientError):
    """Standardized client error with consistent format."""


class ContentDisabledError(ClientError):
    """Raised when a caller asks to send content the active `content_mode` forbids.

    Reserved for entry points that have no non-content way to express "no
    content" (e.g. `ObservabilityClient.add_comment`, whose entire payload
    *is* content) -- unlike `record_observation`/`end_trace`, which simply
    withhold the content field and still send the call. Raised locally,
    before anything is sent.
    """


class AuthenticationError(TraigentError):
    """Error in authentication or authorization."""


class JWTValidationError(ValidationError):
    """Error in JWT token validation."""


class ConfigurationSpaceError(ConfigurationError):
    """Error in configuration space definition."""


class DatasetValidationError(ValidationError):
    """Error in dataset validation."""


class ObjectiveValidationError(ValidationError):
    """Error in objective validation."""


class InvocationError(TraigentError):
    """Error during function invocation."""

    def __init__(
        self,
        message: str,
        config: dict[str, Any] | None = None,
        input_data: dict[str, Any] | None = None,
        original_error: Exception | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.config = config
        self.input_data = input_data
        self.original_error = original_error


class EvaluationError(TraigentError):
    """Error during function evaluation.

    ``measured_spend`` carries the spend an evaluation measured before it
    failed (cost keys only, #2852) so the failed trial still reports it;
    ``row_metric`` is the evaluator-internal metrics object of the row whose
    metric raised, used to meter that row. Both default to ``None``.
    """

    def __init__(
        self,
        message: str,
        config: dict[str, Any] | None = None,
        original_error: Exception | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.config = config
        self.original_error = original_error
        self.measured_spend: dict[str, Any] | None = None
        self.row_metric: Any = None


class OptimizationError(TraigentError):
    """Error in optimization process.

    Attributes:
        sync_session_id: Id of this run's record in **this run's local session
            store** when the run failed mid-flight and the local store holds the
            authoritative record for the trials that completed (#2029) — the
            argument ``traigent sync <SESSION_ID>`` accepts against that store.
            ``None`` when the backend tracked the run end-to-end (nothing to
            upload), when no local record can be read, or when the failure
            happened before a session existed. Same locality + durability
            predicate as ``OptimizationResult.sync_session_id`` (#2020); the id
            is store-relative in exactly the same way. Note that
            ``traigent sync --all`` skips failed sessions, so this id is the
            supported route for a failed run.

            The class-level ``None`` below is what makes an unguarded
            ``exc.sync_session_id`` safe, and it covers this type and its
            subclasses only. Non-``Exception`` exits (``SystemExit`` and
            friends) also get the id attached before they propagate, but have
            no such default — read those with ``getattr``. Subclasses raised
            *outside* the orchestrator's failure handler never carry an id; see
            ``CostLimitExceeded``.
    """

    sync_session_id: str | None = None


class SnapshotBindingError(OptimizationError):
    """A ``snapshot_certificate`` run could not produce its G1 client evidence.

    Raised before any trial when the snapshot or the readiness check refuses
    (``result`` is ``None``), or after the run when the terminal capture refuses
    (``result`` then carries the finished run so paid work is not lost).
    ``code`` is a closed token; the message never contains dataset, config, code
    or evaluator content.

    Attributes:
        code: One of :attr:`CODES`.
        result: The finished :class:`~traigent.api.types.OptimizationResult`
            when the refusal came after the run, else ``None``.
        evidence_path: Local evidence file written before the refusal, if any.
    """

    CODES: ClassVar[frozenset[str]] = frozenset(
        {
            "SNAPSHOT_INCOMPLETE",
            "SNAPSHOT_CAPTURE_FAILED",
            "SNAPSHOT_INPUT_DRIFT",
            "NO_ELIGIBLE_WINNER",
            "EVIDENCE_PERSIST_FAILED",
            "READINESS_UNAVAILABLE",
        }
    )

    def __init__(
        self,
        code: str,
        *,
        result: Any = None,
        evidence_path: str | None = None,
    ) -> None:
        if code not in self.CODES:
            raise ValueError("unknown snapshot binding error code")
        self.code = code
        self.result = result
        self.evidence_path = evidence_path
        super().__init__(f"Snapshot binding refused: {code}")


class PluginError(TraigentError):
    """Error in plugin system."""


class PluginVersionError(PluginError):
    """Error raised when plugin version is incompatible with Traigent version.

    Example:
        raise PluginVersionError(
            plugin_name="my-plugin",
            plugin_version="1.0.0",
            required_traigent_version="2.0.0",
            current_traigent_version="1.5.0"
        )
    """

    def __init__(
        self,
        plugin_name: str,
        plugin_version: str,
        required_traigent_version: str,
        current_traigent_version: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        message = (
            f"Plugin '{plugin_name}' v{plugin_version} requires Traigent >= "
            f"{required_traigent_version}, but current version is {current_traigent_version}. "
            f"Please upgrade Traigent: pip install --upgrade traigent"
        )
        super().__init__(message, details)
        self.plugin_name = plugin_name
        self.plugin_version = plugin_version
        self.required_traigent_version = required_traigent_version
        self.current_traigent_version = current_traigent_version


class StorageError(TraigentError):
    """Error in storage operations."""


class TraigentStorageError(StorageError):
    """Specific storage error for Traigent Edge Analytics mode."""


class ServiceError(TraigentError):
    """Error in remote service operations."""

    def __init__(
        self,
        message: str,
        service_name: str | None = None,
        endpoint: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.service_name = service_name
        self.endpoint = endpoint
        self.status_code = status_code


class TraigentConnectionError(ServiceError):
    """Error connecting to remote service."""


class ServiceUnavailableError(ServiceError):
    """Remote service is temporarily unavailable."""


class QuotaExceededError(ServiceError):
    """Service quota or rate limit exceeded."""


class InsufficientFundsError(ServiceError):
    """LLM provider account has insufficient credits.

    Raised on HTTP 402 / billing errors from providers.
    This is non-retryable — the user must top up their account.
    """


class SessionError(TraigentError):
    """Error in session management."""


class AgentExecutionError(TraigentError):
    """Error during agent execution."""


class PlatformCapabilityError(TraigentError):
    """Raised when a platform doesn't support a requested capability."""


class RetryError(TraigentError):
    """Error in retry operations."""


class RetryableError(TraigentError):
    """Error that should trigger a retry.

    This is the canonical definition - use this instead of local definitions
    in retry.py or resilient_client.py.
    """

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.retry_after = retry_after


class NonRetryableError(TraigentError):
    """Error that should not trigger a retry.

    This is the canonical definition - use this instead of local definitions
    in retry.py or resilient_client.py.
    """


class ProjectRequiredError(ClientError, NonRetryableError):
    """A call that is scoped to a project was made without one.

    Raised before any request is built, so nothing is sent. It is never
    retried. Set ``project_id`` on the client config or ``TRAIGENT_PROJECT_ID``.
    """


class RateLimitError(RetryableError):
    """Rate limit exceeded error."""

    def __init__(
        self, message: str = "Rate limit exceeded", retry_after: float | None = None
    ) -> None:
        super().__init__(message, retry_after=retry_after)


class CostLimitExceeded(OptimizationError):
    """Raised when a pre-run cost approval decline prevents optimization.

    The mid-run cost-limit contract is intentionally graceful: optimization
    returns a partial result and callers should inspect
    ``result.stop_reason == "cost_limit"``.

    Inherits ``sync_session_id`` from ``OptimizationError`` but ALWAYS reads
    ``None`` (#2029): the pre-run approval gate (``_check_cost_approval``)
    raises this ahead of the orchestrator's try block, before a session exists
    and before any attach site — and there is nothing to sync anyway, because
    no trial has run. The graceful mid-run stop above is the case that has
    trials, and that one returns a result carrying ``sync_session_id`` (#2020).
    """

    def __init__(
        self,
        accumulated: float,
        limit: float,
        *,
        estimated: float | None = None,
        message: str | None = None,
    ) -> None:
        spent = accumulated
        if message is None:
            message = (
                f"Cost limit exceeded: {format_usd(spent)} >= {format_usd(limit)} USD"
            )
            if estimated is not None:
                message = (
                    f"Cost limit exceeded: estimated {format_usd(estimated)} >= "
                    f"{format_usd(limit)} USD; spent {format_usd(spent)}"
                )
        details: dict[str, Any] = {
            "accumulated": accumulated,
            "spent": spent,
            "limit": limit,
        }
        if estimated is not None:
            details["estimated"] = estimated
        super().__init__(message, details=details)
        self.accumulated = accumulated
        self.spent = spent
        self.limit = limit
        self.estimated = estimated


class VendorPauseError(TraigentError):
    """Raised when a vendor error is classified as pause-worthy.

    Re-raised from TrialLifecycle._execute_trial_with_tracing to signal the
    orchestrator that the user should be prompted before continuing.

    Attributes:
        original_error: The underlying vendor exception.
        category: The VendorErrorCategory enum value (or None).
    """

    def __init__(
        self,
        message: str,
        original_error: Exception | None = None,
        category: VendorErrorCategory | None = None,
    ) -> None:
        super().__init__(message)
        self.original_error = original_error
        self.category = category
        #: Trial id whose abandoned vendor attempts have unknown spend (set by
        #: the trial lifecycle; the caller accounts it as unmeasured cost).
        self.unmeasured_trial_id: str | None = None


class NetworkError(RetryableError):
    """Network-related error."""


class TraigentTimeoutError(TraigentError):
    """Operation timed out."""


class TrialPrunedError(TraigentError):
    """Signal that a trial has been pruned early.

    Attributes:
        step: The evaluation step at which pruning occurred.
        example_results: Partial example results collected before pruning.
            This allows capturing metrics from examples that were evaluated
            before the trial was pruned.
    """

    def __init__(
        self,
        message: str = "Trial pruned",
        step: int | None = None,
        example_results: list | None = None,
    ) -> None:
        super().__init__(message)
        self.step = step
        self.example_results = example_results or []


class FeatureNotAvailableError(TraigentError):
    """Error raised when a feature requires an uninstalled plugin.

    This error provides helpful guidance on which plugin to install
    to enable the requested feature.

    Example:
        raise FeatureNotAvailableError(
            "Parallel execution",
            plugin_name="traigent-parallel",
            install_hint="pip install traigent[ml]"
        )
    """

    def __init__(
        self,
        feature_name: str,
        plugin_name: str | None = None,
        install_hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        # Build helpful error message
        message = f"Feature '{feature_name}' is not available."
        if plugin_name:
            message += f" Requires the '{plugin_name}' plugin."
        if install_hint:
            message += f" Install with: {install_hint}"

        super().__init__(message, details)
        self.feature_name = feature_name
        self.plugin_name = plugin_name
        self.install_hint = install_hint


# =============================================================================
# Data Integrity and Validation Errors
# =============================================================================


class DataIntegrityError(TraigentError):
    """Data corruption or invalid conversion detected.

    Raised when data validation fails or conversion produces invalid results.
    Unlike silent failures that default to 0.0, this exception ensures data
    corruption is caught immediately.

    Attributes:
        message: Error description
        field: Optional field name that failed validation
        value: Optional invalid value that caused the error
        details: Additional context about the error
    """

    def __init__(
        self,
        message: str,
        field: str | None = None,
        value: Any = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context)
        self.field = field
        self.value = value


class MetricExtractionError(DataIntegrityError):
    """Metric extraction or conversion failed.

    Raised when extracting metrics from function outputs fails due to:
    - Invalid types (non-numeric values)
    - NaN or Inf values
    - Missing required fields
    - Type conversion failures

    This prevents silent data corruption where invalid metrics are converted
    to 0.0 and corrupt optimization results.

    Attributes:
        message: Error description
        field: Metric field name that failed
        value: Invalid value that caused the error
        trial_id: Optional trial identifier
        example_id: Optional example identifier
        original_error: Optional underlying exception

    Example:
        raise MetricExtractionError(
            "Cannot convert metric 'accuracy' to numeric",
            field="accuracy",
            value="invalid",
            trial_id="trial-123",
            example_id="example-456",
        )
    """

    def __init__(
        self,
        message: str,
        field: str,
        value: Any,
        trial_id: str | None = None,
        example_id: str | None = None,
        original_error: Exception | None = None,
    ) -> None:
        context = {
            "trial_id": trial_id,
            "example_id": example_id,
            "original_error": str(original_error) if original_error else None,
        }
        super().__init__(message, field, value, context)
        self.trial_id = trial_id
        self.example_id = example_id
        self.original_error = original_error


class DTOSerializationError(DataIntegrityError):
    """DTO serialization or validation failed.

    Raised when a Data Transfer Object fails validation or produces invalid
    serialized data. This ensures DTOs maintain data integrity before sending
    to the backend.

    Attributes:
        message: Error description
        dto_class: Name of the DTO class that failed
        dto_id: Optional DTO identifier
        invalid_fields: Optional dict of field names to invalid values

    Example:
        raise DTOSerializationError(
            "ConfigurationRunDTO validation failed",
            dto_class="ConfigurationRunDTO",
            dto_id="config-run-123",
            invalid_fields={"measures": ["invalid", "types"]},
        )
    """

    def __init__(
        self,
        message: str,
        dto_class: str,
        dto_id: str | None = None,
        invalid_fields: dict[str, Any] | None = None,
    ) -> None:
        context = {
            "dto_class": dto_class,
            "dto_id": dto_id,
            "invalid_fields": invalid_fields,
        }
        super().__init__(message, context=context)
        self.dto_class = dto_class
        self.dto_id = dto_id
        self.invalid_fields = invalid_fields


# =============================================================================
# Warnings (for deprecation and discouraged patterns)
# =============================================================================


class TraigentWarning(UserWarning):
    """Base warning class for all Traigent-specific warnings.

    Use this as the base for warnings about deprecated features,
    discouraged patterns, or other non-fatal issues.
    """


class ConfigAccessWarning(TraigentWarning):
    """Warning for deprecated or discouraged configuration access patterns.

    Raised when using deprecated config access methods like get_current_config().
    Use traigent.get_config() instead, which works both during optimization
    trials and after apply_best_config().
    """


class TraigentDeprecationWarning(TraigentWarning):
    """Warning for deprecated Traigent features.

    Named TraigentDeprecationWarning to avoid shadowing Python's built-in
    DeprecationWarning. This is a Traigent-specific deprecation warning
    that won't be filtered by Python's default warning filters.
    """


class ObjectiveDirectionOverrideWarning(TraigentWarning):
    """An explicit direction reverses a reserved keyword's built-in direction.

    Raised when a caller declares ``orientation`` for a metric name this SDK
    owns (e.g. ``total_cost``) that disagrees with that name's canonical
    default (e.g. declaring ``total_cost`` as ``maximize`` when the canonical
    default is ``minimize``). The SDK still honors the explicit direction --
    this is a warning, not a validation error -- but the Traigent Backend
    certificate refuses to assert a comparison claim for an objective whose
    declared direction contradicts its reserved-keyword preset (see
    TraigentBackend ``front_claim_producer.check_preset_direction``), so a
    run declared this way cannot get a comparison claim on its certificate.
    """


# =============================================================================
# Lifecycle and State Errors
# =============================================================================


class OptimizationStateError(TraigentError):
    """Raised when accessing configuration in an invalid lifecycle state.

    This error is raised when:
    - Accessing current_config during an active optimization trial
    - Calling get_trial_config() outside of an active optimization trial
    - Calling get_config() when no trial or applied config is available
    - Attempting operations that are invalid for the current state

    Example:
        @traigent.optimize(configuration_space={"model": ["a", "b"]})
        def my_func():
            # Use get_config() - works during and after optimization
            cfg = traigent.get_config()
            return cfg["model"]

        # Run optimization
        result = my_func.optimize(...)
        print(result.best_config)  # Best config from optimization

        # Apply best config for production use
        my_func.apply_best_config()
        my_func("query")  # get_config() now returns applied config
    """

    def __init__(
        self,
        message: str,
        current_state: str | None = None,
        expected_states: list[str] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.current_state = current_state
        self.expected_states = expected_states or []


class OverlappingOptimizationError(OptimizationStateError):
    """Raised when a second advancing run targets a wrapper that already has one.

    ``optimize()`` with ``apply=True`` (the default) applies its winner to the
    wrapper when it finishes, so two such runs on one ``OptimizedFunction``
    race: the last finisher silently replaces the first winner. Only one
    advancing run per wrapper may be in flight; the second is refused with
    this error. Promotion with ``apply_best_config()`` is refused the same way
    while an advancing run is in flight.
    """


class HoldoutError(TraigentError):
    """A locked final test (holdout) could not be reserved, protected or scored.

    Messages carry positions and counts, never row content or user-given ids.
    """


class HoldoutLeakageError(HoldoutError, ConfigurationError):
    """Held-out rows would be used for something other than the final scoring."""


class HoldoutAlreadyOpenedError(HoldoutError):
    """This holdout was already scored and no reason to reopen it was given."""


class HoldoutRecordError(HoldoutError):
    """The local record of holdout openings could not be read or written."""


class ReleaseCandidateError(TraigentError):
    """A gate decision could not be reported as a release candidate.

    ``code`` is a closed word: the server's refusal code, or ``holdout_reopened``
    for a score of a reopened holdout; else ``None``. Messages never carry server
    text.
    """

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class ReleaseCandidateConflictError(ReleaseCandidateError):
    """This best-config version already has a different release candidate."""


class HoldoutEvaluationError(HoldoutError):
    """Scoring failed after the holdout was recorded as opened."""
