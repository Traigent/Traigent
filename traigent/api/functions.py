"""Standalone API functions for Traigent SDK."""

# Traceability: CONC-Layer-API CONC-Quality-Usability CONC-Quality-Maintainability FUNC-API-ENTRY REQ-API-001 SYNC-OptimizationFlow

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from traigent.api.types import OptimizationResult, StrategyConfig
from traigent.config.api_keys import _API_KEY_MANAGER
from traigent.config.context import get_applied_config
from traigent.config.context import get_config as _get_context_config
from traigent.config.context import get_trial_context
from traigent.config.feature_flags import flag_registry
from traigent.config.parallel import (
    ParallelConfig,
    coerce_parallel_config,
    merge_parallel_configs,
    validate_parallel_config_fields,
    validate_parallel_workers,
)
from traigent.config.types import TraigentConfig, validate_execution_mode
from traigent.core.cache_usage import normalize_cache_usage
from traigent.core.utils import set_configured_strict_metrics_nulls
from traigent.optimizers import list_optimizers
from traigent.optimizers.registry import _is_smart_algorithm
from traigent.security.redaction import is_secret_key_name
from traigent.utils.exceptions import (
    ConfigAccessWarning,
    OptimizationError,
    OptimizationStateError,
)
from traigent.utils.insights import (
    get_optimization_insights as _get_optimization_insights,
)
from traigent.utils.logging import get_logger, setup_logging
from traigent.utils.numeric_validation import (
    MAX_TOKEN_COUNT,
    validate_positive_int,
    validate_token_count,
)
from traigent.utils.validation import Validators, validate_or_raise

logger = get_logger(__name__)


def _default_global_config() -> dict[str, Any]:
    """Fresh default global configuration."""
    return {
        "default_storage_backend": "local",
        "parallel_workers": 1,
        "cache_policy": "memory",
        "logging_level": "INFO",
        "api_keys": {},  # Kept for backward compatibility
        "parallel_config": ParallelConfig(),
    }


# Global configuration: the single source of truth. traigent.api.config_builder
# reads and writes this same dict (#3162); do not create a second store.
_GLOBAL_CONFIG: dict[str, Any] = _default_global_config()

_CONFIGURED_KEY_PLACEHOLDER = "***"


def _mask_api_keys(api_keys: Any) -> Any:
    """Names-only view of ``api_keys``.

    A non-mapping value would otherwise be iterated (a string would leak its
    characters as "names"), so anything that is not a mapping is replaced whole.
    """
    if isinstance(api_keys, Mapping):
        return dict.fromkeys(api_keys, _CONFIGURED_KEY_PLACEHOLDER)
    return _CONFIGURED_KEY_PLACEHOLDER


def _public_global_config() -> dict[str, Any]:
    """Copy of the global config that is safe to print or paste into a report.

    ``api_keys`` values are always masked, even if something wrote a real key
    into the mirror directly, and so is the value of any other top-level key whose
    name is credential-like (``openai_api_key``, ``backend_token``: ``initialize``
    keeps unknown keyword arguments here); callers needing a key use
    :func:`get_api_key`.
    """
    config = _GLOBAL_CONFIG.copy()
    for name, value in list(config.items()):
        if isinstance(name, str) and value is not None and is_secret_key_name(name):
            config[name] = _CONFIGURED_KEY_PLACEHOLDER
    config["api_keys"] = _mask_api_keys(_GLOBAL_CONFIG.get("api_keys", {}))
    return config


if TYPE_CHECKING:
    from traigent.core.objectives import ObjectiveSchema


__all__ = [
    "configure",
    "initialize",
    "get_global_config",
    "get_api_key",
    "get_config",
    "get_trial_config",
    "get_current_config",
    "override_config",
    "configure_for_budget",
    "set_strategy",
    "get_available_strategies",
    "get_version_info",
    "get_optimization_insights",
    "get_global_parallel_config",
    "with_usage",
]


def configure(
    default_storage_backend: str | None = None,
    parallel_workers: int | None = None,
    cache_policy: str | None = None,
    logging_level: str | None = None,
    api_keys: dict[str, str] | None = None,
    feature_flags: dict[str, Any] | None = None,
    parallel_config: ParallelConfig | dict[str, Any] | None = None,
    objectives: ObjectiveSchema | Sequence[str] | None = None,
) -> bool:
    """Configure global Traigent SDK settings.

    Args:
        default_storage_backend: Deprecated and has no effect. Nothing in the SDK
            reads it; a ``DeprecationWarning`` is emitted and the value is ignored.
        parallel_workers: Default number of parallel workers
        cache_policy: Deprecated and has no effect. The per-run cache policy is
            the ``cache_policy`` argument of ``.optimize()`` (e.g.
            ``"allow_repeats"``). Valid legacy values are still checked, then a
            ``DeprecationWarning`` is emitted and the value is ignored.
        logging_level: Logging verbosity ("DEBUG", "INFO", "WARNING", "ERROR")
        api_keys: API keys for external services
        objectives: Default objectives (list of names or ObjectiveSchema)

    Returns:
        True if configuration successful

    Example:
        >>> traigent.configure(
        ...     logging_level="DEBUG",
        ...     parallel_workers=4,
        ...     api_keys={"openai": "sk-..."}
        ... )
        True
    """
    if default_storage_backend is not None:
        warnings.warn(
            "configure(default_storage_backend=...) has no effect: no SDK "
            "component reads it, so the value is ignored.",
            DeprecationWarning,
            stacklevel=2,
        )

    # Validate every parallel input before storing any of it, so a rejected call
    # leaves global state untouched.
    if parallel_config is not None:
        _coerced_parallel = coerce_parallel_config(parallel_config)
        if _coerced_parallel is not None:
            validate_parallel_config_fields(_coerced_parallel)

    if parallel_workers is not None:
        result = Validators.validate_positive_int(parallel_workers, "parallel_workers")
        validate_or_raise(result)
        validate_parallel_workers(parallel_workers)
        _GLOBAL_CONFIG["parallel_workers"] = parallel_workers

    if cache_policy is not None:
        valid_policies = ["memory", "disk", "distributed"]
        result = Validators.validate_choices(
            cache_policy, "cache_policy", valid_policies
        )
        validate_or_raise(result)
        warnings.warn(
            "configure(cache_policy=...) has no effect: the run cache policy is "
            "set per run via .optimize(cache_policy=...), so the value is ignored.",
            DeprecationWarning,
            stacklevel=2,
        )

    if logging_level is not None:
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        result = Validators.validate_choices(
            logging_level, "logging_level", valid_levels
        )
        validate_or_raise(result)
        _GLOBAL_CONFIG["logging_level"] = logging_level
        setup_logging(level=logging_level)

    if api_keys is not None:
        result = Validators.validate_type(api_keys, dict, "api_keys")
        validate_or_raise(result)
        # The secure manager is the only holder of key material. The public
        # ``api_keys`` mirror records WHICH providers were configured, never
        # the values, so printing the global config cannot disclose a key.
        for provider, key in api_keys.items():
            _API_KEY_MANAGER.set_api_key(provider, key, source="code")
            _GLOBAL_CONFIG["api_keys"][provider] = _CONFIGURED_KEY_PLACEHOLDER

    if feature_flags is not None:
        result = Validators.validate_type(feature_flags, dict, "feature_flags")
        validate_or_raise(result)
        flag_registry.apply_config(feature_flags)

    _apply_parallel_config(parallel_config, parallel_workers=parallel_workers)
    _apply_objectives(objectives)

    logger.info("Updated global configuration")
    return True


def _apply_parallel_config(
    parallel_config: ParallelConfig | dict[str, Any] | None,
    *,
    parallel_workers: int | None,
) -> None:
    if parallel_config is None:
        return

    coerced = coerce_parallel_config(parallel_config)
    if coerced is None:
        logger.debug(
            "parallel_config explicitly set to None; leaving existing value unchanged"
        )
        return

    validate_parallel_config_fields(coerced)
    existing_config = _GLOBAL_CONFIG.get("parallel_config", ParallelConfig())
    merged_config, _ = merge_parallel_configs(
        [
            (existing_config, "global-default"),
            (coerced, "configure"),
        ]
    )
    _GLOBAL_CONFIG["parallel_config"] = merged_config
    if coerced.thread_workers is not None and parallel_workers is None:
        # Keep legacy parallel_workers in sync for components still reading it
        result = Validators.validate_positive_int(
            coerced.thread_workers, "parallel_config.thread_workers"
        )
        validate_or_raise(result)
        _GLOBAL_CONFIG["parallel_workers"] = coerced.thread_workers


def _apply_objectives(objectives: ObjectiveSchema | Sequence[str] | None) -> None:
    if objectives is None:
        return

    from traigent.core.objectives import normalize_objectives, schema_to_objective_names

    schema = normalize_objectives(objectives)
    _GLOBAL_CONFIG["objective_schema"] = schema
    _GLOBAL_CONFIG["objectives"] = schema_to_objective_names(schema)


def initialize(  # noqa: C901
    api_key: str | None = None,
    api_url: str | None = None,
    config: TraigentConfig | None = None,
    **kwargs: Any,
) -> bool:
    """Initialize Traigent SDK for local or cloud operation.

    This function configures the SDK for integration with the Traigent backend,
    enabling seamless optimization with experiment tracking and storage.

    Args:
        api_key: API key for Traigent backend authentication (defaults to env var)
        api_url: Traigent backend URL (defaults to centralized config)
        config: TraigentConfig object with execution mode and settings
        **kwargs: Additional configuration parameters. ``offline`` is not
            one of them (it raises ``TypeError``): pass ``offline=True`` to
            ``@traigent.optimize`` or ``TraigentConfig`` instead.

    Returns:
        True if initialization successful

    Raises:
        TypeError: If ``offline`` is passed.

    Example::

        # Edge Analytics mode initialization (backend URL from env or config)
        # Set TRAIGENT_API_KEY environment variable for security
        config = traigent.TraigentConfig.local_mode()
        traigent.initialize(config=config)

        # Cloud mode with explicit URL
        traigent.initialize(
            api_key=os.getenv("TRAIGENT_API_KEY"),  # Use env var
            api_url="https://portal.traigent.ai"
        )

        # Using environment variables (recommended)
        # export TRAIGENT_BACKEND_URL="https://portal.traigent.ai"
        # export TRAIGENT_API_KEY="your-key-here"  # pragma: allowlist secret
        traigent.initialize()
    """

    _reject_unsupported_overrides(kwargs)

    from traigent.config.backend_config import BackendConfig

    _configure_api_keys(api_key, BackendConfig)

    # Apply local configuration first: it does not need a backend endpoint.
    if config:
        _apply_config_settings(config)

    _configure_backend_url(
        api_url,
        BackendConfig,
        endpoint_optional=_local_only_requested(config),
    )

    _apply_additional_overrides(kwargs)
    _configure_logging_settings(config)

    logger.info("Traigent SDK initialized successfully")
    return True


def _reject_unsupported_overrides(overrides: dict[str, Any]) -> None:
    """Fail fast on keyword arguments that look like settings but do nothing.

    ``initialize`` stores unrecognised keyword arguments verbatim, which is
    harmless for a free-form custom value but misleading for ``offline``: no
    code reads it from the global configuration, so ``initialize(offline=True)``
    left the decorated function on its cloud-brain execution policy (#2837).
    """

    if "upload_examples" in overrides:
        raise TypeError(
            "initialize() does not accept 'upload_examples'. Set it on the "
            "decorator (@traigent.optimize(upload_examples=...)) or with "
            "TRAIGENT_UPLOAD_EXAMPLES."
        )
    if "offline" in overrides:
        raise TypeError(
            "initialize() does not accept 'offline': the global configuration "
            "never reads it, so it would not stop any backend traffic. Set "
            "offline=True on the decorator (@traigent.optimize(offline=True, "
            "...)) or on TraigentConfig(offline=True), or set "
            "TRAIGENT_OFFLINE_MODE=true for the whole process."
        )


def _configure_api_keys(api_key: str | None, backend_config: Any) -> None:
    """Configure API keys from explicit value or environment."""

    if api_key:
        _API_KEY_MANAGER.set_api_key("traigent", api_key, source="initialization")
        logger.info("Traigent API key configured")
        return

    env_key = backend_config.get_api_key()
    if env_key:
        _API_KEY_MANAGER.set_api_key("traigent", env_key, source="environment")
        logger.info("Traigent API key configured from environment")


def _local_only_requested(config: TraigentConfig | None) -> bool:
    """True when the caller asked for a mode that never talks to a backend."""
    from traigent.utils.env_config import is_backend_offline

    if is_backend_offline():
        return True
    return bool(config is not None and config.is_local_mode())


def _configure_backend_url(
    api_url: str | None, backend_config: Any, *, endpoint_optional: bool = False
) -> None:
    """Resolve and store the backend API URL.

    In strict-endpoint (self-hosted) mode with no endpoint configured, a
    local/offline initialization skips the backend URL instead of failing; any
    other initialization still raises ``EndpointNotConfiguredError``.
    """

    if api_url:
        origin, path = backend_config.split_api_url(api_url)
        if origin:
            resolved_api_url = (
                f"{origin}{path or backend_config.get_default_api_path()}"
            )
        else:
            resolved_api_url = api_url.rstrip("/")
        _GLOBAL_CONFIG["traigent_api_url"] = resolved_api_url
        logger.info(f"Traigent backend API set to: {resolved_api_url}")
        return

    from traigent.config.backend_config import EndpointNotConfiguredError

    try:
        backend_api_url = backend_config.get_backend_api_url()
    except EndpointNotConfiguredError:
        if not endpoint_optional:
            raise
        _GLOBAL_CONFIG.pop("traigent_api_url", None)
        logger.info("No backend endpoint configured; running local/offline only")
        return
    _GLOBAL_CONFIG["traigent_api_url"] = backend_api_url
    logger.info(f"Traigent backend API configured: {backend_api_url}")


def _apply_config_settings(config: TraigentConfig) -> None:
    """Merge TraigentConfig values into the global configuration."""

    # Read by upload_examples: an offline global configuration uploads nothing.
    _GLOBAL_CONFIG["offline"] = bool(getattr(config, "offline", False))

    if config.execution_mode:
        _GLOBAL_CONFIG["execution_mode"] = config.execution_mode

    if config.local_storage_path:
        _GLOBAL_CONFIG["local_storage_path"] = config.local_storage_path

    if config.minimal_logging is not None:
        _GLOBAL_CONFIG["minimal_logging"] = config.minimal_logging

    if config.auto_sync is not None:
        _GLOBAL_CONFIG["auto_sync"] = config.auto_sync

    set_configured_strict_metrics_nulls(config.is_strict_metrics_nulls_enabled())

    _GLOBAL_CONFIG["default_storage_backend"] = (
        "local" if config.is_local_mode() else "cloud"
    )

    logger.info(f"Traigent configured for {config.execution_mode} mode")


def _apply_additional_overrides(overrides: dict[str, Any]) -> None:
    """Merge arbitrary keyword overrides into the global configuration."""

    for key, value in overrides.items():
        if key == "execution_mode" and value is not None:
            value = validate_execution_mode(value).value
        _GLOBAL_CONFIG[key] = value


def _configure_logging_settings(config: TraigentConfig | None) -> None:
    """Configure logging level based on provided configuration."""

    if config and config.minimal_logging:
        setup_logging(level="WARNING")
        return

    setup_logging(level=_GLOBAL_CONFIG.get("logging_level", "INFO"))


def get_global_config() -> dict[str, Any]:
    """Get current global configuration.

    Returns:
        Dictionary with current global settings
    """
    return _public_global_config()


def get_api_key(provider: str) -> str | None:
    """Get API key for a provider, checking environment variables first.

    Args:
        provider: The provider name (e.g., 'openai', 'anthropic')

    Returns:
        The API key if found, None otherwise
    """
    return cast(str | None, _API_KEY_MANAGER.get_api_key(provider))


def _coerce_config_dict(
    config: object,
    *,
    source: str,
    current_state: str,
    expected_states: list[str],
) -> dict[str, Any]:
    """Normalize config objects to a plain dict and raise on invalid types."""
    if isinstance(config, TraigentConfig):
        return cast(dict[str, Any], config.to_dict())
    if isinstance(config, dict):
        return cast(dict[str, Any], dict(config))

    raise OptimizationStateError(
        f"{source} config has invalid type: {type(config).__name__}. "
        "Expected TraigentConfig or dict. This may indicate corrupted context state.",
        current_state=current_state,
        expected_states=expected_states,
    )


def get_config() -> dict[str, Any]:
    """Get the active configuration in any lifecycle context.

    This unified accessor works both during optimization trials and after
    applying the best configuration to your function.

    Important - When to use get_config() vs get_trial_config():
        - **get_config()** (recommended): Works in all contexts - during optimization
          trials and after calling ``apply_best_config()``. Use this for most cases.
        - **get_trial_config()**: Strict validation - raises ``OptimizationStateError``
          if called outside an active trial. Use when you need explicit trial context.

    .. warning::
        Traigent does NOT automatically inject config into function parameters.
        Function parameters like ``model: str = "gpt-5.6-sol"`` will NOT be overridden
        by Traigent during optimization. Use ``get_config()`` to access trial values.

    Returns:
        Dictionary with the currently active configuration.

    Raises:
        OptimizationStateError: If no configuration is available (e.g., called
            outside an optimized function without apply_best_config()).

    Example::

        @traigent.optimize(configuration_space={"model": ["gpt-3.5", "gpt-5.6-sol"]})
        def my_func(query: str):
            cfg = traigent.get_config()  # Works during trials and after apply_best_config
            return call_llm(model=cfg["model"])
    """
    trial_ctx = get_trial_context()
    if trial_ctx is not None:
        return _coerce_config_dict(
            _get_context_config(),
            source="Trial",
            current_state="OPTIMIZING",
            expected_states=["OPTIMIZING"],
        )

    # Check applied config first, then fall back to context config
    applied_config = get_applied_config()
    if applied_config is not None:
        return _coerce_config_dict(
            applied_config,
            source="Applied",
            current_state="CONFIG_APPLIED",
            expected_states=["CONFIG_APPLIED", "UNOPTIMIZED"],
        )

    # Fall back to context config (set by ConfigurationContext in wrappers)
    context_config = cast(object, _get_context_config())
    if isinstance(context_config, dict) and context_config:
        return _coerce_config_dict(
            context_config,
            source="Context",
            current_state="CONFIG_APPLIED",
            expected_states=["CONFIG_APPLIED", "UNOPTIMIZED"],
        )
    if isinstance(context_config, TraigentConfig):
        config_dict = cast(dict[str, Any], context_config.to_dict())
        # Check if config has any meaningful values (not just defaults)
        if any(v is not None for k, v in config_dict.items() if k != "execution_mode"):
            return config_dict

    raise OptimizationStateError(
        "No config available. Run optimize() and apply_best_config(), "
        "or call this inside an optimized function during an active trial.",
        current_state="NO_ACTIVE_CONFIG",
        expected_states=["UNOPTIMIZED", "CONFIG_APPLIED", "OPTIMIZING"],
    )


def get_trial_config() -> dict[str, Any]:
    """Get the configuration for the current optimization trial.

    This function should ONLY be called from within an optimized function
    during an active optimization run. It returns the trial-specific
    configuration values being tested.

    Raises:
        OptimizationStateError: If called outside an active optimization trial.
            This ensures you're accessing the right configuration at the right time.

    Returns:
        Dictionary with the current trial's configuration parameters.

    Example::

        @traigent.optimize(
            eval_dataset="evals.jsonl",
            configuration_space={"model": ["gpt-5.6-terra", "gpt-5.6-sol"], "temperature": [0.5, 0.8]}
        )
        def my_function(query: str) -> str:
            config = traigent.get_trial_config()  # Gets trial-specific config
            return call_llm(model=config["model"], temperature=config["temperature"])

        # Run optimization - get_trial_config() works inside the function
        result = my_function.optimize_sync(max_trials=10)
        # Access best config via result
        print(result.best_config)
    """
    # Check if we're in an active trial context
    trial_ctx = get_trial_context()
    if trial_ctx is None:
        raise OptimizationStateError(
            "get_trial_config() can only be called during an active optimization trial. "
            "For post-optimization access, call traigent.get_config() inside your "
            "function or use my_function.current_config / OptimizationResult.best_config.",
            current_state="NO_ACTIVE_TRIAL",
            expected_states=["OPTIMIZING"],
        )

    # Validate trial context has required fields
    if not isinstance(trial_ctx, dict):
        raise OptimizationStateError(
            f"Trial context is corrupted - expected dict but got {type(trial_ctx).__name__}.",
            current_state="INVALID_TRIAL_CONTEXT",
            expected_states=["OPTIMIZING"],
        )

    if "trial_id" not in trial_ctx:
        raise OptimizationStateError(
            "Trial context is missing 'trial_id'. This may indicate the context "
            "was not properly initialized via TrialContext.",
            current_state="INCOMPLETE_TRIAL_CONTEXT",
            expected_states=["OPTIMIZING"],
        )

    # Get the actual config from context
    config = cast(object, _get_context_config())
    return _coerce_config_dict(
        config,
        source="Trial",
        current_state="INVALID_CONFIG_TYPE",
        expected_states=["OPTIMIZING"],
    )


def get_current_config() -> dict[str, Any]:
    """Get the current optimization configuration.

    .. deprecated::
        Use :func:`get_config` for lifecycle-safe access. This function is
        deprecated because "current" is ambiguous - it could mean the trial
        config during optimization or the applied config after optimization.

        - During/after optimization: Use ``traigent.get_config()``
        - After optimization: Use ``result.best_config`` or ``func.current_config``

    Returns:
        Dictionary with current configuration parameters.

    Note:
        This function will emit a deprecation warning. Unlike get_trial_config(),
        it returns an empty dict instead of raising an error when called outside
        an optimization trial (for backward compatibility).
    """
    warnings.warn(
        "get_current_config() is deprecated. Use traigent.get_config() for active "
        "configs (during and after optimization), or access func.current_config / "
        "result.best_config directly.",
        ConfigAccessWarning,
        stacklevel=2,
    )

    config = _get_context_config()

    # Convert TraigentConfig to dict if needed
    if isinstance(config, TraigentConfig):
        return cast(dict[str, Any], config.to_dict())
    if isinstance(config, dict):
        return cast(dict[str, Any], dict(config))

    # Fallback for unexpected config types
    # This branch handles edge cases where config is neither TraigentConfig nor dict
    return {}


def override_config(
    objectives: list[str] | None = None,
    configuration_space: dict[str, Any] | None = None,
    constraints: list[Callable[..., Any]] | None = None,
    max_trials: int | None = None,
    timeout: int | None = None,
    max_total_examples: int | None = None,
    samples_include_pruned: bool | None = None,
) -> dict[str, Any]:
    """Create configuration override for optimization runs.

    Args:
        objectives: New objectives to optimize for
        configuration_space: Modified parameter space
        constraints: Additional or replacement constraints
        max_trials: Override number of optimization trials
        timeout: Override optimization timeout
        max_total_examples: Global sample budget across all trials
        samples_include_pruned: Whether pruned trials count toward the sample budget

    Returns:
        Configuration override dict for use with .optimize()

    Example::

        # Override to focus on cost efficiency
        cost_config = traigent.override_config(
            objectives=["cost", "accuracy"],
            configuration_space={"model": ["gpt-4o-mini"]},
            max_trials=20
        )
        results = my_agent.optimize(config_override=cost_config)
    """
    override: dict[str, Any] = {}

    if objectives is not None:
        override["objectives"] = objectives

    if configuration_space is not None:
        override["configuration_space"] = configuration_space

    if constraints is not None:
        override["constraints"] = constraints

    if max_trials is not None:
        if max_trials <= 0:
            raise ValueError("max_trials must be a positive integer")
        override["max_trials"] = max_trials

    if timeout is not None:
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        override["timeout"] = timeout

    if max_total_examples is not None:
        override["max_total_examples"] = validate_positive_int(
            "max_total_examples", max_total_examples
        )

    if samples_include_pruned is not None:
        override["samples_include_pruned"] = bool(samples_include_pruned)

    return override


def _validate_budget_configuration_inputs(
    budget_usd: float,
    min_instances: int,
    reserve_ratio: float,
    max_parallel_workers: int | None,
    model_pricing: Mapping[str, float],
) -> None:
    """Validate inputs for budget-aware optimization configuration."""
    if budget_usd <= 0:
        raise ValueError("budget_usd must be > 0")
    if min_instances < 1:
        raise ValueError("min_instances must be >= 1")
    if not 0 <= reserve_ratio < 1:
        raise ValueError("reserve_ratio must be in [0, 1)")
    if max_parallel_workers is not None and max_parallel_workers < 1:
        raise ValueError("max_parallel_workers must be >= 1 when provided")
    if not model_pricing:
        raise ValueError("model_pricing must not be empty")


def _normalize_model_pricing(model_pricing: Mapping[str, float]) -> dict[str, float]:
    """Normalize model pricing inputs to validated positive floats."""
    normalized_pricing: dict[str, float] = {}
    for model, raw_cost in model_pricing.items():
        if not model:
            raise ValueError("model_pricing keys must be non-empty model names")
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"model_pricing['{model}'] must be numeric, got {raw_cost!r}"
            ) from exc
        if cost <= 0:
            raise ValueError(f"model_pricing['{model}'] must be > 0")
        normalized_pricing[model] = cost
    return normalized_pricing


def configure_for_budget(
    *,
    budget_usd: float,
    model_pricing: Mapping[str, float],
    min_instances: int = 1,
    reserve_ratio: float = 0.10,
    max_parallel_workers: int | None = None,
    return_diagnostics: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Build budget-aware optimization overrides from model pricing.

    This helper pre-filters candidate models to those that can run at least
    ``min_instances`` evaluations within budget, then derives trial/parallel
    limits sized to the budget.

    Args:
        budget_usd: Total spend budget in USD.
        model_pricing: Mapping of model name to estimated cost per evaluation.
        min_instances: Minimum evaluations each selected model should support.
        reserve_ratio: Fraction of budget to reserve as safety headroom.
        max_parallel_workers: Optional upper bound for parallel workers.
        return_diagnostics: When True, also return a diagnostics mapping as
            ``(overrides, diagnostics)``.

    Returns:
        Recommended ``@optimize`` keyword overrides. The returned mapping is
        intentionally safe to pass directly as ``@optimize(**overrides)``.
        When ``return_diagnostics=True``, returns ``(overrides, diagnostics)``.
    """
    _validate_budget_configuration_inputs(
        budget_usd,
        min_instances,
        reserve_ratio,
        max_parallel_workers,
        model_pricing,
    )
    normalized_pricing = _normalize_model_pricing(model_pricing)

    effective_budget = budget_usd * (1.0 - reserve_ratio)
    affordable_items = sorted(
        (
            (model, cost)
            for model, cost in normalized_pricing.items()
            if cost * min_instances <= effective_budget
        ),
        key=lambda item: (item[1], item[0]),
    )

    if not affordable_items:
        cheapest_model, cheapest_cost = min(
            normalized_pricing.items(), key=lambda item: item[1]
        )
        raise ValueError(
            "No models can satisfy the requested minimum coverage within budget. "
            f"Cheapest model '{cheapest_model}' needs ${cheapest_cost * min_instances:.4f} "
            f"for {min_instances} evaluations, but effective budget is ${effective_budget:.4f}."
        )

    affordable_models = [model for model, _cost in affordable_items]
    cheapest_affordable_cost = affordable_items[0][1]
    max_instances = max(
        min_instances, int(effective_budget // cheapest_affordable_cost)
    )

    default_workers = int(_GLOBAL_CONFIG.get("parallel_workers", 1))
    worker_cap = (
        max_parallel_workers if max_parallel_workers is not None else default_workers
    )
    parallel_workers = max(1, min(max_instances, worker_cap))
    parallel_config = ParallelConfig.from_legacy(
        parallel_trials=parallel_workers,
        parallel_workers=parallel_workers,
    )

    overrides: dict[str, Any] = {
        "configuration_space": {"model": affordable_models},
        "max_trials": max_instances,
        "parallel_config": parallel_config,
        "cost_limit": float(budget_usd),
    }
    diagnostics = {
        "max_instances": max_instances,
        "parallel_workers": parallel_workers,
        "budget_usd": float(budget_usd),
        "effective_budget_usd": effective_budget,
        "selected_model_pricing": dict(affordable_items),
    }
    if return_diagnostics:
        return overrides, diagnostics
    return overrides


def set_strategy(
    algorithm: str = "random",
    algorithm_config: dict[str, Any] | None = None,
    parallel_workers: int | None = None,
    resource_limits: dict[str, Any] | None = None,
) -> StrategyConfig:
    """Build a validated ``StrategyConfig`` container.

    .. warning::
        This helper currently only **constructs and validates** a
        ``StrategyConfig`` object — the returned config is not yet
        consumed by the optimization runtime. To configure runtime
        behavior today, use the supported entry points:

        - algorithm: pass directly as
          ``@traigent.optimize(algorithm=...)`` or
          ``OptimizedFunction.optimize(algorithm=...)``.
        - parallel_workers: pass via
          ``traigent.configure(parallel_workers=...)`` (and use
          ``parallel_config=`` for mode / trial_concurrency /
          example_concurrency / thread_workers).
        - resource_limits: no supported runtime equivalent yet for
          structured limits. For coarse cost/time bounds, use
          ``cost_limit=...`` / ``TRAIGENT_RUN_COST_LIMIT`` on the
          decorator and ``OptimizedFunction.optimize(timeout=...)``
          at call time. Structured ``resource_limits`` are not wired
          into the runtime yet.

        Future first-party wiring would need to connect
        ``StrategyConfig`` to the optimization pipeline.

    Args:
        algorithm: Optimization algorithm ("grid" or "random").
            Smart algorithms (Bayesian, Optuna TPE/CMA-ES/NSGA-II, etc.) run in
            the Traigent cloud and are not available in the local SDK.
        algorithm_config: Algorithm-specific parameters.
        parallel_workers: Number of parallel evaluation workers.
        resource_limits: Memory, time, and compute constraints.

    Returns:
        Validated ``StrategyConfig``. Holding this object does not change
        optimization behavior; see the warning above for runtime entry points.
    """
    # Validate algorithm
    if _is_smart_algorithm(algorithm):
        raise OptimizationError(
            f"Smart optimization ('{algorithm}') runs in the Traigent cloud and is not "
            f"available in the local SDK (which supports 'grid' and 'random'). "
            f"Connect to the Traigent backend to use smart algorithms."
        )
    available_algorithms = get_available_strategies()
    if algorithm not in available_algorithms:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Available: {list(available_algorithms.keys())}"
        )

    # Use global default if not specified
    workers = (
        parallel_workers
        if parallel_workers is not None
        else int(_GLOBAL_CONFIG["parallel_workers"])
    )

    strategy = StrategyConfig(
        algorithm=algorithm,
        algorithm_config=algorithm_config or {},
        parallel_workers=workers,
        resource_limits=resource_limits or {},
    )

    # Validate the strategy
    strategy.validate()

    logger.debug(f"Created strategy config: {algorithm}")

    return strategy


def get_available_strategies() -> dict[str, dict[str, Any]]:
    """Get information about available optimization strategies.

    Returns:
        Dict mapping strategy names to their capabilities and parameters

    Example:
        >>> strategies = traigent.get_available_strategies()
        >>> strategies["random"]["description"]
        'Random sampling from parameter space'
    """
    algorithms = list_optimizers()

    strategies = {}

    for algorithm in algorithms:
        if algorithm == "grid":
            strategies[algorithm] = {
                "name": "Grid Search",
                "description": "Exhaustive search over parameter combinations",
                "supports_continuous": False,
                "supports_categorical": True,
                "deterministic": True,
                "parameters": {
                    "parameter_order": (
                        "Map parameter names to numeric priorities. Lower values "
                        "vary slowest; higher values vary fastest."
                    ),
                    "order": "Alias for parameter_order.",
                },
                "best_for": "Small parameter spaces, exhaustive evaluation",
            }

        elif algorithm == "random":
            strategies[algorithm] = {
                "name": "Random Search",
                "description": "Random sampling from parameter space",
                "supports_continuous": True,
                "supports_categorical": True,
                "deterministic": False,
                "parameters": {
                    "max_trials": "Maximum number of trials (default: 100)",
                    "random_seed": "Random seed for reproducibility",
                },
                "best_for": "Quick exploration, continuous parameters",
            }

        # Smart algorithms (bayesian, optuna family) are not registered locally;
        # they run in the Traigent cloud.  If they somehow appear in the registry
        # list (e.g. via a plugin), render them as custom rather than crashing.

        else:
            strategies[algorithm] = {
                "name": algorithm.title(),
                "description": "Custom optimization algorithm",
                "supports_continuous": True,
                "supports_categorical": True,
                "deterministic": False,
                "parameters": {},
                "best_for": "Custom use cases",
            }

    return strategies


def _check_integration(module_path: str, vendor_package: str | None = None) -> bool:
    """Check if an integration is usable.

    The SDK's own ``traigent.integrations...`` module imports fine without the
    vendor package, so availability also requires ``vendor_package`` (when
    given) to be installed (#2835).
    """
    try:
        import importlib
        import importlib.util

        importlib.import_module(module_path)
        if vendor_package is not None and (
            importlib.util.find_spec(vendor_package) is None
        ):
            return False
        return True
    except (ImportError, ValueError):
        return False


def get_version_info() -> dict[str, Any]:
    """Get Traigent SDK version and capability information.

    Returns:
        Dict with version, supported features, and system info

    Example:
        >>> info = traigent.get_version_info()
        >>> 'version' in info
        True
    """
    import platform
    import sys

    from traigent import __version__

    algorithms = list_optimizers()
    if not algorithms:
        try:
            from traigent.optimizers.registry import _register_builtin_optimizers

            _register_builtin_optimizers()
            algorithms = list_optimizers()
        except Exception:
            algorithms = []

    # Query plugin registry for available features
    from traigent.plugins import (
        FEATURE_ANALYTICS,
        FEATURE_CLOUD,
        FEATURE_MULTI_OBJECTIVE,
        FEATURE_PARALLEL,
        FEATURE_SEAMLESS,
        FEATURE_TRACING,
        get_plugin_registry,
    )

    registry = get_plugin_registry()

    return {
        "version": __version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "algorithms": algorithms,
        "features": {
            # Base features (always available)
            "grid_search": True,
            "random_search": True,
            # Smart algorithms (TPE, Bayesian, Optuna family) run in the Traigent cloud
            "tpe_optimization": False,
            "constraint_handling": True,
            "async_evaluation": True,
            "result_persistence": True,
            # Plugin-provided features (query registry)
            # bayesian_optimization is cloud-only; local SDK always reports False
            "bayesian_optimization": False,
            # Batch 2 fix: removed `or True` bypasses. These three features
            # were unconditionally advertised as available regardless of
            # whether the registry actually registered them. If a downstream
            # user needs them to always report True, the registry should
            # declare them at base-SDK init time, NOT a presentation-layer
            # bypass.
            "multi_objective": registry.has_feature(FEATURE_MULTI_OBJECTIVE),
            "parallel_evaluation": registry.has_feature(FEATURE_PARALLEL),
            "seamless_injection": registry.has_feature(FEATURE_SEAMLESS),
            "cloud_execution": registry.has_feature(FEATURE_CLOUD),
            "tracing": registry.has_feature(FEATURE_TRACING),
            "analytics": registry.has_feature(FEATURE_ANALYTICS),
            "visualization": True,  # Basic visualization in base
        },
        "integrations": {
            "langchain": _check_integration(
                "traigent.integrations.llms.langchain", "langchain_core"
            ),
            "openai": _check_integration("traigent.integrations.llms.openai", "openai"),
            "mlflow": _check_integration(
                "traigent.integrations.observability.mlflow", "mlflow"
            ),
            "wandb": _check_integration(
                "traigent.integrations.observability.wandb", "wandb"
            ),
        },
        "plugins": registry.list_plugins(),  # List installed plugins
        "global_config": _public_global_config(),
    }


def get_optimization_insights(results: OptimizationResult) -> dict[str, Any]:
    """Generate comprehensive insights from optimization results.

    Analyzes optimization results to provide business intelligence about parameter
    performance, configuration trade-offs, and optimization effectiveness.

    Args:
        results: OptimizationResult from completed optimization

    Returns:
        Dictionary containing structured insights with:
        - top_configurations: Ranked list of best configurations with trade-off analysis
        - performance_summary: Overall optimization statistics and improvements
        - parameter_insights: Analysis of parameter importance and impact
        - recommendations: Actionable recommendations based on analysis

    Example::

        results = my_function.optimize()
        insights = traigent.get_optimization_insights(results)
        print("Top 3 configurations discovered:")
        for i, config in enumerate(insights['top_configurations'][:3]):
            print(f"{i+1}. {config['config']} -> {config['score']:.2%} accuracy")
    """
    return cast(dict[str, Any], _get_optimization_insights(results))


def get_global_parallel_config() -> ParallelConfig:
    """Return the globally configured parallel settings."""

    raw_config = _GLOBAL_CONFIG.get("parallel_config")
    if isinstance(raw_config, ParallelConfig):
        return raw_config
    coerced = coerce_parallel_config(raw_config)
    if coerced is None:
        coerced = ParallelConfig()
    _GLOBAL_CONFIG["parallel_config"] = coerced
    return coerced


def _normalize_total_cost(total_cost: Any) -> float:
    """Validate and normalise the billed ``total_cost`` argument."""
    if isinstance(total_cost, bool) or not isinstance(total_cost, (int, float, str)):
        raise TypeError(
            "with_usage() requires total_cost to be a number, got "
            f"{type(total_cost).__name__}."
        )
    try:
        normalized_total_cost = float(total_cost)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"with_usage() requires total_cost to be a number, got {total_cost!r}."
        ) from exc
    if not math.isfinite(normalized_total_cost) or normalized_total_cost < 0:
        raise ValueError(
            "with_usage() requires total_cost to be finite and non-negative, got "
            f"{total_cost!r}."
        )
    return normalized_total_cost


def _build_usage_dict(
    input_tokens: int | None,
    output_tokens: int | None,
    response_time_ms: float | None,
) -> dict[str, Any] | None:
    # Only include usage metadata if any field is explicitly provided (not None)
    # This avoids overwriting existing extracted values with zeros
    if input_tokens is None and output_tokens is None and response_time_ms is None:
        return None
    usage: dict[str, Any] = {}
    for name, declared in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
    ):
        if declared is None:
            continue
        valid = validate_token_count(declared)
        if valid is None:
            # Unknown, never clamped to a fake measured zero (Traigent#3252).
            # The value is deliberately not echoed.
            logger.warning(
                "with_usage(): ignoring invalid %s (expected a non-negative "
                "int up to %d); token usage is unknown",
                name,
                MAX_TOKEN_COUNT,
            )
            usage["tokens_invalid"] = True
        else:
            usage[name] = valid
    if response_time_ms is not None:
        _add_response_time(usage, response_time_ms)
    return usage


def _add_response_time(usage: dict[str, Any], declared: Any) -> None:
    """Keep a finite number; ignore anything else and leave latency to the SDK."""
    if not isinstance(declared, (bool, str, bytes)):
        try:
            value = float(declared)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if math.isfinite(value):
            usage["response_time_ms"] = value
            return
    logger.warning(
        "with_usage(): ignoring invalid response_time_ms (expected a finite "
        "number); the SDK's own timing is recorded"
    )


def _apply_cache_usage(meta: dict[str, Any], provider_usage: dict[str, Any]) -> None:
    cache_usage = normalize_cache_usage(provider_usage)
    meta["cache_usage"] = cache_usage.as_metadata()
    if cache_usage.input_tokens is not None:
        # The NORMALIZED figure wins, even over an explicit caller value.
        #
        # TraigentSchema's contract defines input_tokens as EXCLUDING
        # cache_read_tokens (the disjoint convention). A caller passing the
        # provider's own number is usually passing a cache-INCLUSIVE one --
        # OpenAI's prompt_tokens counts cached tokens inside it -- so storing
        # that verbatim alongside cache_read_tokens double-counts: a natural
        # OpenAI call recorded input_tokens=2006 next to cache_read_tokens=1920,
        # and anything summing them got 3926 against a truth of 2006.
        #
        # Preferring the normalized value is also what the JS SDK does
        # (integrations/shared.ts). The two SDKs previously disagreed on exactly
        # the question this feature exists to settle, each with a green test
        # asserting its own answer. Where a provider already reports disjointly
        # (Bedrock), the two values are equal and this changes nothing.
        meta.setdefault("usage", {})["input_tokens"] = cache_usage.input_tokens


def _validate_model_cost_token_field(
    index: int, field_name: str, field_value: Any
) -> None:
    if field_value is None:
        return
    if (
        isinstance(field_value, bool)
        or not isinstance(field_value, (int, float))
        or not math.isfinite(field_value)
        or field_value < 0
    ):
        raise TypeError(
            f"with_usage() model_costs[{index}] requires a finite, "
            f"non-negative numeric '{field_name}' key, got "
            f"{field_value!r}."
        )


def _normalize_model_cost_call(i: int, call: Any) -> dict[str, Any]:
    if not isinstance(call, dict):
        raise TypeError(
            f"with_usage() model_costs[{i}] must be a dict, got {type(call).__name__}."
        )
    model = call.get("model")
    if not isinstance(model, str) or not model:
        raise TypeError(
            f"with_usage() model_costs[{i}] requires a non-empty string 'model' key."
        )
    # `bool` is a subclass of `int`, so a bare isinstance(..., (int, float))
    # admits True/False and float(True) is 1.0 -- a boolean would land in
    # the ledger as a $1.00 charge. The meta-side validator in
    # traigent/core/meta_types.py rejects bools explicitly, but it never
    # sees them from this path: we normalise to float here first, so the
    # bool is already gone by the time it runs. Reject at the entry point.
    cost = call.get("cost")
    if (
        "cost" not in call
        or isinstance(cost, bool)
        or not isinstance(cost, (int, float))
        or not math.isfinite(cost)
        or cost < 0
    ):
        raise TypeError(
            f"with_usage() model_costs[{i}] requires a finite, "
            f"non-negative numeric 'cost' key."
        )
    # Validate the RAW values, before any `or 0` coercion: `False or 0`
    # evaluates to 0, so a coerced value can no longer be recognised as
    # a bool and the check below would never fire for it. Measured
    # before this ordering: `input_tokens=False` was accepted.
    raw_tokens = (
        ("input_tokens", call.get("input_tokens", 0)),
        ("output_tokens", call.get("output_tokens", 0)),
    )
    for field_name, field_value in raw_tokens:
        _validate_model_cost_token_field(i, field_name, field_value)
    input_tokens = call.get("input_tokens", 0) or 0
    output_tokens = call.get("output_tokens", 0) or 0
    return {
        "model": model,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cost": float(cost),
    }


def _normalize_model_costs(model_costs: Any) -> list[dict[str, Any]]:
    if not isinstance(model_costs, list):
        raise TypeError(
            f"with_usage() requires model_costs to be a list of dicts, "
            f"got {type(model_costs).__name__}."
        )
    return [_normalize_model_cost_call(i, call) for i, call in enumerate(model_costs)]


def with_usage(
    text: Any,
    total_cost: float,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    response_time_ms: float | None = None,
    provider_usage: dict[str, Any] | None = None,
    model_costs: list[dict[str, Any]] | None = None,
) -> Any:
    """Wrap a response with usage metadata if in optimization mode.

    Returns the output unchanged in production, or a dict with metadata
    during optimization. The metadata is extracted and injected into
    metrics after cost calculation.

    Args:
        text: The function's output, of any type -- a string, a dict, a
            number, a list or any other value. It is returned unchanged in
            production and carried unchanged under ``"text"`` during
            optimization; built-in accuracy compares that value, not the
            wrapper (Traigent#2522).
        total_cost: Pre-computed cost in USD (REQUIRED - not recalculated from tokens)
        input_tokens: Number of input tokens consumed (informational, for UI display).
            If only one token count is provided, the other defaults to 0.
        output_tokens: Number of output tokens generated (informational, for UI display).
        response_time_ms: Response time in milliseconds (optional). A finite,
            non-negative value (``0`` included) is recorded as the example's
            latency instead of the SDK's own timing; ``execution_time_ms`` stays
            the SDK's timing. Any other value is ignored.
        model_costs: Optional per-call/per-model cost breakdown for multi-model
            and multi-step agents (Traigent#1598) -- e.g. a cheap model that
            decomposes a query and a strong model that generates the answer,
            or a router that sends easy/hard queries to different models. Each
            entry is ``{"model": str, "input_tokens": int, "output_tokens":
            int, "cost": float}``. ``total_cost`` above stays the required,
            authoritative blended total; this is additive attribution on top
            of it, surfaced on the trial as ``metadata["model_costs"]``
            (summed per model across the trial's examples) so downstream cost
            analysis can attribute spend to the model that actually made each
            call instead of falling back to a single dominant model.

    Returns:
        In production: text unchanged
        During optimization: dict with structure:
            {
                "text": <the output, unchanged>,
                "__traigent_meta__": {
                    "total_cost": float,
                    "usage": {  # Optional
                        "input_tokens": int,
                        "output_tokens": int,
                        "response_time_ms": float
                    }
                }
            }

    Raises:
        TypeError: If total_cost is not numeric

    Validation:
        The returned __traigent_meta__ structure is validated at runtime using
        type guards from traigent.core.meta_types.TraigentMetadata:
        - total_cost must be numeric (raises TypeError)
        - tokens must be integers if provided
        - negative values are clamped to 0 with warning

    Type Safety:
        See traigent.core.meta_types.TraigentMetadata for the canonical TypedDict
        definition. The structure is validated using is_traigent_metadata() type guard.

    Note:
        - `total_cost` is REQUIRED because cost is not recalculated from tokens
        - Token counts are informational only (for UI display)
        - Cost is injected AFTER SDK's cost calculation, overriding any calculated value
        - Scoring and metric functions receive the value you passed as ``text``,
          not the wrapper dict
        - `__traigent_meta__` is a reserved key. If your function output already contains
          this key for other purposes, it will be treated as usage metadata.

    Example:
        @traigent.optimize(...)
        def my_workflow(question: str):
            # Accumulate usage from internal LLM calls
            total_in = total_out = total_cost = 0
            for step in workflow:
                response = llm.call(...)
                total_in += response.usage.prompt_tokens
                total_out += response.usage.completion_tokens
                total_cost += calculate_cost(response)  # User must calculate

            return traigent.with_usage(
                text=answer,
                total_cost=total_cost,
                input_tokens=total_in,
                output_tokens=total_out,
            )

    Multi-Agent Workflows:
        If the optional cloud workflow DTOs are installed, you can use
        AgentCostBreakdown and WorkflowCostSummary for per-agent cost tracking:

        >>> from traigent.cloud.agent_dtos import AgentCostBreakdown, WorkflowCostSummary
        >>> agent1 = AgentCostBreakdown(
        ...     agent_id="researcher",
        ...     agent_name="Research Agent",
        ...     input_tokens=100, output_tokens=50, total_tokens=150,
        ...     input_cost=0.001, output_cost=0.002, total_cost=0.003,
        ...     model_used="gpt-4o-mini"
        ... )
        >>> workflow = WorkflowCostSummary.from_agents(
        ...     workflow_id="workflow-001",
        ...     workflow_name="Research",
        ...     agent_breakdowns=[agent1]
        ... )
        >>> return traigent.with_usage(
        ...     text=result,
        ...     total_cost=workflow.total_cost,
        ...     input_tokens=workflow.total_input_tokens,
        ...     output_tokens=workflow.total_output_tokens
        ... )

        In OSS-only builds, compute the aggregate totals directly and pass the
        numeric values to ``with_usage()`` without importing cloud DTOs.

        To keep the SDK's trial measures attributable per model instead of
        only a single blended total (Traigent#1598), also pass
        ``model_costs``:

        >>> return traigent.with_usage(
        ...     text=answer,
        ...     total_cost=cheap_cost + strong_cost,
        ...     model_costs=[
        ...         {"model": "gpt-4o-mini", "input_tokens": 200,
        ...          "output_tokens": 40, "cost": cheap_cost},
        ...         {"model": "gpt-4o", "input_tokens": 500,
        ...          "output_tokens": 300, "cost": strong_cost},
        ...     ],
        ... )
    """
    # Any output type is accepted (Traigent#2522). An earlier string-only
    # check made extractors (dict), classifiers (number) and tool agents
    # (structured results) change their output contract to report cost, and it
    # ran before the production passthrough, so it broke them outside
    # optimization too. The wrapper below is recognised by its reserved
    # ``__traigent_meta__`` key, not by the type of ``text``, so a structured
    # value survives it intact for accuracy and metric functions.

    # Only wrap in dict during optimization
    if get_trial_context() is None:
        return text

    result: dict[str, Any] = {"text": text}

    # Build metadata - always include total_cost (required).
    #
    # Validate the BILLED field at least as hard as the attribution below it.
    # Measured before this guard: `total_cost=True` was recorded as $1.00
    # (bool subclasses int), and nan / inf / -1.0 all reached the ledger as-is.
    # A negative total is a credit against a run's spend, which is the same
    # defect class as the usage.cost regression fixed in #2342.
    normalized_total_cost = _normalize_total_cost(total_cost)
    meta: dict[str, Any] = {"total_cost": normalized_total_cost}

    # Only include usage metadata if any field is explicitly provided (not None)
    # This avoids overwriting existing extracted values with zeros
    usage = _build_usage_dict(input_tokens, output_tokens, response_time_ms)
    if usage is not None:
        meta["usage"] = usage

    # Prompt-cache dimensions (Traigent#2068). Passing the provider's raw usage
    # payload is preferred over hand-extracting counts: normalize_cache_usage knows
    # each provider's field names AND whether that provider counts cached tokens
    # inside its input total, which is the part callers get wrong. It also keeps
    # "the provider did not report this" distinct from "zero", so a cached workload
    # is never silently priced as if it had no cache.
    if provider_usage is not None:
        _apply_cache_usage(meta, provider_usage)

    # Per-call/per-model breakdown for multi-model/multi-step agents (#1598).
    # Validated eagerly (TypeError on the caller's own line) rather than
    # deferred to the evaluator's best-effort extraction, so a malformed
    # breakdown fails loudly at the call site instead of being silently
    # dropped several layers downstream.
    if model_costs is not None:
        meta["calls"] = _normalize_model_costs(model_costs)

    result["__traigent_meta__"] = meta

    return result
