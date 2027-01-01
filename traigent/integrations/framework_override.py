"""Automatic Framework Parameter Override System.

This module provides the core functionality for seamless framework optimization
where Traigent automatically overrides framework parameters during optimization
without requiring any changes to user code.
# Traceability: CONC-Layer-Integration CONC-Quality-Compatibility CONC-Quality-Maintainability FUNC-INTEGRATIONS FUNC-INVOKERS REQ-INT-008 REQ-INJ-002 SYNC-IntegrationHook

Key Features:
- Automatic monkey patching of framework constructors and methods
- Parameter mapping from Traigent config to framework parameters
- Support for multiple frameworks (OpenAI, LangChain, Anthropic, Cohere, HuggingFace)
- Streaming and tool/function calling support
- Method-level parameter injection for completion calls
- Nested framework call handling
- Context-aware override management
- Dynamic parameter discovery and validation (when available)
- Version compatibility management
- Resilient override strategies with fallbacks
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from types import SimpleNamespace
from typing import Any, cast, get_type_hints

from ..config.context import get_config
from ..config.types import TraigentConfig
from ..utils.exceptions import ConfigurationError
from ..utils.logging import get_logger
from ..utils.openai_params import adapt_openai_params

# Import BaseOverrideManager from the canonical location
from .base import BaseOverrideManager

# Import static mappings from dedicated module
from .mappings import METHOD_MAPPINGS, METHOD_PARAMETER_TRANSLATIONS, PARAMETER_MAPPINGS

_OPENAI_ASYNC_CLIENT_PATH = "openai.AsyncOpenAI"

_OPENAI_CLIENT_PATH = "openai.OpenAI"
_ANTHROPIC_CLIENT_PATH = "anthropic.Anthropic"
_ANTHROPIC_ASYNC_CLIENT_PATH = "anthropic.AsyncAnthropic"

logger = get_logger(__name__)

# Backwards compatibility alias
LegacyBaseOverrideManager = BaseOverrideManager

# Names handled internally as built-in mock classes (never resolved via import).
_LANGCHAIN_CHAT_OPENAI_PATH = "langchain_openai.ChatOpenAI"

_BUILTIN_MOCK_TARGETS = frozenset({"MockOpenAI", "MockLangChainOpenAI"})


def _is_dotted_class_path(target: str) -> bool:
    """True for a dotted ``module.ClassName`` path whose parts are identifiers.

    ``str.isidentifier`` (not an ASCII regex) so non-ASCII identifiers are
    accepted and a trailing newline is rejected.
    """
    parts = target.split(".")
    return len(parts) >= 2 and all(part.isidentifier() for part in parts)


class _UnsupportedFrameworkTargetError(Exception):
    """Target imports but is a non-class or has no registered mapping (#2940)."""


def _validate_framework_target(target: str) -> None:
    """Validate a single ``framework_targets`` entry before it is patched.

    A bare framework name (e.g. ``"langchain"``) has no module to import and no
    class to patch: ``target.rsplit(".", 1)`` on it raises ``ValueError``, which
    previously fell through to a broad ``except Exception`` and was reported as
    a generic "could not override" warning while the caller's manager object was
    still returned as if configured. That made a bare name a silent no-op.

    Args:
        target: The raw ``framework_targets`` entry.

    Raises:
        ConfigurationError: If ``target`` is not a dotted ``module.ClassName``
            path (and not one of the built-in mock target names).
    """
    if not isinstance(target, str) or not target:
        raise ConfigurationError(
            f"Invalid framework target {target!r}: expected a dotted "
            "'module.ClassName' path such as 'langchain_openai.ChatOpenAI'."
        )
    if target in _BUILTIN_MOCK_TARGETS:
        return
    if not _is_dotted_class_path(target):
        raise ConfigurationError(
            f"Invalid framework target '{target}': expected a dotted "
            "'module.ClassName' path (e.g. 'langchain_openai.ChatOpenAI'), "
            "not a bare framework name. A bare name like 'langchain' cannot "
            "be resolved to an importable class, so it would otherwise be "
            "silently skipped."
        )


# Import enhanced capabilities if available
try:
    from .utils.discovery import ParameterDiscovery
    from .utils.validation import ParameterValidator
    from .utils.version_compat import VersionCompatibilityManager

    ENHANCED_FEATURES_AVAILABLE = True
except ImportError:
    ENHANCED_FEATURES_AVAILABLE = False


#: Framework targets whose patched methods return OpenAI SDK objects that
#: carry ``usage`` (Traigent#2441).
_OPENAI_USAGE_TARGETS = frozenset({_OPENAI_CLIENT_PATH, _OPENAI_ASYNC_CLIENT_PATH})

#: Raw Anthropic clients: ``messages.create`` returns a ``Message`` carrying
#: ``usage`` (Traigent#3250).
_ANTHROPIC_USAGE_TARGETS = frozenset(
    {_ANTHROPIC_CLIENT_PATH, _ANTHROPIC_ASYNC_CLIENT_PATH}
)

#: Provider name handed to the capture hook, per usage-bearing framework target.
_USAGE_PROVIDER_BY_TARGET: dict[str, str] = {
    **dict.fromkeys(_OPENAI_USAGE_TARGETS, "openai"),
    **dict.fromkeys(_ANTHROPIC_USAGE_TARGETS, "anthropic"),
}


def _unwrap_raw_openai_response(response: Any) -> Any:
    """Return the parsed object behind a ``with_raw_response`` result.

    ``client.chat.completions.with_raw_response.create(...)`` (and ``parse``)
    return a ``LegacyAPIResponse``. Its ``parse()`` caches the parsed object,
    so the caller's own later ``parse()`` gets the same instance and the body
    is not consumed twice. Anything else is returned unchanged.
    """
    try:
        from openai._legacy_response import LegacyAPIResponse
    except ImportError:  # pragma: no cover - openai always ships this module
        return response
    if isinstance(response, LegacyAPIResponse):
        return response.parse()
    return response


def _capture_openai_usage(response: Any, call_kwargs: dict[str, Any]) -> None:
    """Record a raw OpenAI SDK response so the trial is charged for it."""
    _capture_provider_usage(response, call_kwargs, "openai")


def _capture_provider_usage(
    response: Any,
    call_kwargs: dict[str, Any],
    provider: str,
    *,
    record_unmeasured: bool = False,
) -> None:
    """Record a raw provider SDK response so the trial is charged for it.

    Shared by the raw OpenAI and raw Anthropic (``messages.create``) paths.

    Only a response that carries ``usage`` is recorded: without it there is
    nothing to measure, and recording it would let the legacy text-length
    estimator invent a cost. A streaming call returns a ``Stream`` whose
    usage arrives (if at all, only with ``stream_options={"include_usage":
    True}``) after the caller consumes it, so it is not recorded and the
    example stays unmeasured. A call made underneath an instrumented wrapper
    (LangChain ``ChatOpenAI.invoke``, ``litellm.completion``) is skipped
    because that wrapper records the same usage itself. Covers
    ``chat.completions.create``/``parse`` (also reached through
    ``beta.chat.completions`` and ``with_raw_response``) and
    ``responses.create``/``parse``. Never raises into the caller's LLM call.

    With ``record_unmeasured`` (raw Anthropic) a call that has no usage, or a
    streaming call, is still recorded as a usage-less marker: the evaluator
    then knows the example contains an unknown spend and keeps its cost
    unknown even when another call in the same example was measured. The
    marker carries no tokens, so nothing is estimated from text length.
    """
    streaming = bool(call_kwargs.get("stream"))
    if streaming and not record_unmeasured:
        return
    try:
        response = _unwrap_raw_openai_response(response)
        if streaming or getattr(response, "usage", None) is None:
            if not record_unmeasured:
                return
            response = SimpleNamespace(usage=None)
        from traigent.utils.langchain_interceptor import (
            capture_observed_response,
            inside_instrumented_provider_call,
        )

        if inside_instrumented_provider_call():
            return
        capture_observed_response(
            response,
            provider=provider,
            requested_model=call_kwargs.get("model"),
        )
    except Exception:  # noqa: BLE001 - capture is best-effort metadata
        logger.debug("Could not capture %s response usage", provider, exc_info=True)


def _finished_stream_message(stream: Any) -> Any | None:
    """The accumulated Anthropic message of a stream that ran to completion.

    ``stop_reason`` is set by the final ``message_delta`` event, the same event
    that carries the final ``usage``; before it the snapshot holds partial
    token counts, which must not be charged. Reads the snapshot only: it never
    pulls more bytes off the wire (``get_final_message`` would).
    """
    try:
        message = stream.current_message_snapshot
    except Exception:  # noqa: BLE001 - no snapshot yet: nothing was streamed
        return None
    if getattr(message, "stop_reason", None) is None:
        return None
    return message


class _AnthropicStreamManagerCapture:
    """Proxy for ``messages.stream(...)``'s context manager that records usage.

    The usage of a streamed message is only known once the stream is consumed,
    so it is recorded when the ``with`` block exits, from the final message.
    A stream abandoned part-way (no ``stop_reason``) stays unmeasured.
    """

    def __init__(self, manager: Any, call_kwargs: dict[str, Any]) -> None:
        self._manager = manager
        self._call_kwargs = call_kwargs
        self._stream: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)

    def _record(self) -> None:
        if self._stream is None:
            return
        # An unfinished stream is billed for what was generated but its final
        # usage never arrived: record it as an unmeasured call.
        message = _finished_stream_message(self._stream)
        _capture_provider_usage(
            message,
            self._call_kwargs,
            "anthropic",
            record_unmeasured=True,
        )

    def __enter__(self) -> Any:
        self._stream = self._manager.__enter__()
        return self._stream

    def __exit__(self, *exc_info: Any) -> Any:
        try:
            return self._manager.__exit__(*exc_info)
        finally:
            self._record()

    async def __aenter__(self) -> Any:
        self._stream = await self._manager.__aenter__()
        return self._stream

    async def __aexit__(self, *exc_info: Any) -> Any:
        try:
            return await self._manager.__aexit__(*exc_info)
        finally:
            self._record()


def _constructor_keyword_names(
    constructor: Callable[..., Any],
) -> frozenset[str] | None:
    """Keyword names a constructor accepts, or None when it takes ``**kwargs``.

    None also covers an unreadable signature: the override then behaves as it
    always has.
    """
    try:
        parameters = inspect.signature(constructor).parameters.values()
    except (TypeError, ValueError):
        return None
    names = set()
    for parameter in parameters:
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return None
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(parameter.name)
    return frozenset(names)


def _record_usage(response: Any, call_kwargs: dict[str, Any], provider: str) -> None:
    if provider == "openai":
        _capture_openai_usage(response, call_kwargs)
    else:
        _capture_provider_usage(response, call_kwargs, provider, record_unmeasured=True)


async def _capture_openai_usage_when_awaited(
    pending: Any, call_kwargs: dict[str, Any], provider: str = "openai"
) -> Any:
    """Await an async provider call, then record its usage like the sync path."""
    response = await pending
    _record_usage(response, call_kwargs, provider)
    return response


def _finish_with_usage_capture(
    response: Any,
    call_kwargs: dict[str, Any],
    usage_provider: str | None,
    stream_manager_method: bool,
) -> Any:
    """Wrap or record a method response so its provider usage is captured."""
    if usage_provider is None:
        return response
    if stream_manager_method:
        # ``messages.stream`` returns a context manager; usage is read
        # from its final message when the ``with`` block exits.
        return _AnthropicStreamManagerCapture(response, call_kwargs)
    if inspect.isawaitable(response):
        # ``AsyncCompletions.create`` is a plain function (wrapped by
        # the SDK's ``required_args``) that returns a coroutine, so
        # the sync wrapper sees the coroutine, not the completion.
        return _capture_openai_usage_when_awaited(response, call_kwargs, usage_provider)
    _record_usage(response, call_kwargs, usage_provider)
    return response


def _apply_constructor_mapping(
    parameter_mapping: dict[str, str],
    accepted: frozenset[str] | None,
    config_dict: dict[str, Any],
    config_space: Any,
    overridden_kwargs: dict[str, Any],
    overrides_applied: list[str],
    applied: list[str],
) -> None:
    for traigent_param, framework_param in parameter_mapping.items():
        if accepted is not None and framework_param not in accepted:
            # e.g. ``openai.OpenAI(model=...)``: the mapping lists
            # call-time params, which the client constructor rejects
            # with a TypeError. They are injected at the method call.
            continue
        if traigent_param in config_dict:
            # Only override if parameter is in configuration space (being optimized)
            # or if no configuration space is set (not in optimization)
            if config_space is None or traigent_param in config_space:
                override_value = config_dict[traigent_param]
                original_value = overridden_kwargs.get(framework_param, "not_set")
                overridden_kwargs[framework_param] = override_value
                applied.append(framework_param)
                overrides_applied.append(
                    f"{framework_param}: {original_value} -> {override_value}"
                )


def _tuned_effort(config_dict: dict[str, Any], config_space: Any) -> Any:
    """The trial's reasoning effort, under the same rule as other tuned values."""
    if config_space is not None and "reasoning_effort" not in config_space:
        return None
    return config_dict.get("reasoning_effort")


class FrameworkOverrideManager(BaseOverrideManager):
    """Manages automatic framework parameter overrides during optimization."""

    def __init__(self) -> None:
        """Initialize the framework override manager."""
        # Initialize base class if available
        super().__init__()
        self._use_enhanced_features = ENHANCED_FEATURES_AVAILABLE

        # Declare types for optional enhanced components
        self.discovery: ParameterDiscovery | None
        self.validator: ParameterValidator | None
        self.version_manager: VersionCompatibilityManager | None
        self._discovered_mappings: dict[str, Any] = {}

        if ENHANCED_FEATURES_AVAILABLE:
            # Initialize enhanced components
            self.discovery = ParameterDiscovery()
            self.validator = ParameterValidator()
            self.version_manager = VersionCompatibilityManager()
        else:
            self.discovery = None
            self.validator = None
            self.version_manager = None

        self._parameter_mappings = self._init_parameter_mappings()
        self._method_mappings = self._init_method_mappings()
        self._method_parameter_translations = self._init_method_parameter_translations()

    def _init_parameter_mappings(self) -> dict[str, dict[str, str]]:
        """Initialize parameter mappings for different frameworks.

        Uses static mappings from mappings.py as the single source of truth.
        Every class registered in get_target_classes() of any plugin must have
        a corresponding entry here for overrides to inject params at call sites.
        """
        # Deep copy to allow instance-level modifications without affecting global mappings
        return {k: dict(v) for k, v in PARAMETER_MAPPINGS.items()}

    def _init_method_mappings(self) -> dict[str, dict[str, list[str]]]:
        """Initialize method mappings for different frameworks.

        Uses static mappings from mappings.py as the single active source of truth.
        Maps class names to methods and the Traigent canonical param names each method
        accepts. The method override injects only params listed here (combined with
        METHOD_PARAMETER_TRANSLATIONS for non-identity name translations).
        """
        # Deep copy to allow instance-level modifications without affecting global mappings
        # Inner lists also need to be copied
        return {
            k: {method: list(params) for method, params in v.items()}
            for k, v in METHOD_MAPPINGS.items()
        }

    def _init_method_parameter_translations(
        self,
    ) -> dict[str, dict[str, dict[str, str]]]:
        """Initialize method-level parameter name translations.

        Used when a method's framework param name differs from the Traigent canonical
        name but the param is intentionally absent from the class-level PARAMETER_MAPPINGS
        (because it is not a valid constructor arg). Deep-copied for instance isolation.
        """
        return {
            k: {method: dict(trans) for method, trans in v.items()}
            for k, v in METHOD_PARAMETER_TRANSLATIONS.items()
        }

    def register_framework_target(
        self, target_class: str | type, parameter_mapping: dict[str, str] | None = None
    ) -> None:
        """Register a framework class for automatic parameter override.

        Args:
            target_class: Framework class name or class object to override
            parameter_mapping: Optional custom parameter mapping
        """
        if isinstance(target_class, type):
            class_name = f"{target_class.__module__}.{target_class.__name__}"
        else:
            class_name = target_class

        if parameter_mapping:
            self._parameter_mappings[class_name] = parameter_mapping

    def _create_override_constructor(
        self, original_constructor: Callable[..., Any], class_name: str
    ) -> Callable[..., Any]:
        """Create an overridden constructor that injects Traigent parameters.

        Args:
            original_constructor: Original class constructor
            class_name: Name of the class being overridden

        Returns:
            Overridden constructor with parameter injection
        """
        parameter_mapping = self._parameter_mappings.get(class_name, {})
        override_active = self._override_active  # Capture in closure
        accepted = _constructor_keyword_names(original_constructor)

        @functools.wraps(original_constructor)
        def override_constructor(*args, **kwargs):
            # Check if we're in an optimization context
            if not getattr(override_active, "enabled", False):
                return original_constructor(*args, **kwargs)

            # Get current Traigent configuration
            config = get_config()
            if not config:
                return original_constructor(*args, **kwargs)

            # Extract configuration values
            config_dict = {}
            if isinstance(config, TraigentConfig):
                config_dict = config.to_dict()
                config_dict.update(config.custom_params)
            elif isinstance(config, dict):
                config_dict = config
            else:
                return original_constructor(*args, **kwargs)

            # Get current configuration space from context to determine what to override
            from traigent.config.context import get_config_space

            config_space = get_config_space()

            # Override parameters based on mapping
            overridden_kwargs = kwargs.copy()
            overrides_applied: list[str] = []
            applied: list[str] = []

            _apply_constructor_mapping(
                parameter_mapping,
                accepted,
                config_dict,
                config_space,
                overridden_kwargs,
                overrides_applied,
                applied,
            )

            if class_name == _LANGCHAIN_CHAT_OPENAI_PATH:
                overridden_kwargs = adapt_openai_params(
                    overridden_kwargs,
                    overridden_kwargs.get("model")
                    or overridden_kwargs.get("model_name"),
                    applied,
                    tuned_effort=_tuned_effort(config_dict, config_space),
                )

            # Record what overrides were applied
            # (logging handled separately if needed)

            # Call original constructor with overridden parameters
            return original_constructor(*args, **overridden_kwargs)

        return override_constructor

    def _create_override_method(
        self, original_method: Callable[..., Any], class_name: str, method_name: str
    ) -> Callable[..., Any]:
        """Create an overridden method that injects Traigent parameters.

        Args:
            original_method: Original method
            class_name: Name of the class being overridden
            method_name: Name of the method being overridden

        Returns:
            Overridden method with parameter injection
        """
        # supported_params: the Traigent canonical names this method accepts.
        supported_params = self._method_mappings.get(class_name, {}).get(
            method_name, []
        )

        # Build the effective parameter name translation for this method.
        # Priority (highest to lowest):
        #   1. Method-specific translations from METHOD_PARAMETER_TRANSLATIONS
        #      (e.g. HF text_generation: max_tokens → max_new_tokens).
        #      These cover generation params intentionally excluded from the class-level
        #      PARAMETER_MAPPINGS to avoid TypeError on __init__.
        #   2. Class-level PARAMETER_MAPPINGS (constructor-valid params, e.g. model).
        #   3. Identity: for any supported param not covered above, the framework param
        #      name equals the Traigent canonical name (e.g. temperature → temperature).
        effective_mapping = self._effective_method_mapping(
            class_name, method_name, supported_params
        )

        override_active = self._override_active  # Capture in closure
        # Raw OpenAI SDK responses carry ``usage``; record it for the trial's
        # cost/token metrics (Traigent#2441). Other frameworks are captured
        # by their own interceptors, or not at all.
        usage_provider = _USAGE_PROVIDER_BY_TARGET.get(class_name)
        stream_manager_method = (
            usage_provider == "anthropic" and method_name == "messages.stream"
        )

        def finish(response: Any, call_kwargs: dict[str, Any]) -> Any:
            return _finish_with_usage_capture(
                response, call_kwargs, usage_provider, stream_manager_method
            )

        # The legacy completions endpoint takes no reasoning setting.
        # Methods without supported params are wrapped for usage capture only.
        openai_chat_call = (
            bool(supported_params)
            and method_name != "completions.create"
            and (
                usage_provider == "openai" or class_name == _LANGCHAIN_CHAT_OPENAI_PATH
            )
        )

        def call_kwargs_for(instance: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
            return self._method_call_kwargs(
                kwargs,
                supported_params,
                effective_mapping,
                instance=instance,
                openai_chat_call=openai_chat_call,
            )

        @functools.wraps(original_method)
        def override_method(instance, *args, **kwargs):
            # Check if we're in an optimization context
            if not getattr(override_active, "enabled", False):
                return original_method(instance, *args, **kwargs)

            call_kwargs = call_kwargs_for(instance, kwargs)
            return finish(original_method(instance, *args, **call_kwargs), call_kwargs)

        @functools.wraps(original_method)
        async def async_override_method(instance, *args, **kwargs):
            # Check if we're in an optimization context
            if not getattr(override_active, "enabled", False):
                return await original_method(instance, *args, **kwargs)

            call_kwargs = call_kwargs_for(instance, kwargs)
            return finish(
                await original_method(instance, *args, **call_kwargs), call_kwargs
            )

        # Return async version if original is async
        if inspect.iscoroutinefunction(original_method):
            return async_override_method
        else:
            return override_method

    def _effective_method_mapping(
        self, class_name: str, method_name: str, supported_params: list[str]
    ) -> dict[str, str]:
        method_translations = self._method_parameter_translations.get(
            class_name, {}
        ).get(method_name, {})
        class_mapping = self._parameter_mappings.get(class_name, {})
        effective_mapping: dict[str, str] = dict(class_mapping)
        effective_mapping.update(method_translations)  # method translations win
        for sp in supported_params:
            if sp not in effective_mapping:
                effective_mapping[sp] = sp  # identity fallback
        return effective_mapping

    @staticmethod
    def _method_call_kwargs(
        kwargs: dict[str, Any],
        supported_params: list[str],
        effective_mapping: dict[str, str],
        *,
        instance: Any = None,
        openai_chat_call: bool = False,
    ) -> dict[str, Any]:
        """Return the kwargs a wrapped method should be called with.

        ``kwargs`` itself is returned when there is no usable Traigent
        configuration; otherwise a copy with the configured overrides applied.
        """
        config = get_config()
        if not config:
            return kwargs

        if isinstance(config, TraigentConfig):
            config_dict = config.to_dict()
            config_dict.update(config.custom_params)
        elif isinstance(config, dict):
            config_dict = config
        else:
            return kwargs

        # Get current configuration space from context to determine what to override
        from traigent.config.context import get_config_space

        config_space = get_config_space()

        # Iterating supported_params (not parameter_mapping) ensures we inject all
        # method-accepted generation params even when they are absent from the
        # class-level PARAMETER_MAPPINGS (e.g. temperature for HF InferenceClient).
        overridden_kwargs = kwargs.copy()
        applied: list[str] = []
        for traigent_param in supported_params:
            if traigent_param not in config_dict:
                continue
            # Only override if parameter is in configuration space (being optimized)
            # or if no configuration space is set (not in optimization)
            if config_space is not None and traigent_param not in config_space:
                continue
            framework_param = effective_mapping.get(traigent_param, traigent_param)
            overridden_kwargs[framework_param] = config_dict[traigent_param]
            applied.append(framework_param)
        if not openai_chat_call:
            return overridden_kwargs
        return adapt_openai_params(
            overridden_kwargs,
            overridden_kwargs.get("model") or getattr(instance, "model_name", None),
            applied,
            client=instance,
            tuned_effort=_tuned_effort(config_dict, config_space),
        )

    def _apply_method_override(
        self, target_class: type, class_name: str, method_path: str
    ) -> None:
        """Apply method override to a specific method path.

        Args:
            target_class: The class to override
            class_name: Name of the class
            method_path: Dot-separated path to the method (e.g., "messages.create")
        """
        try:
            path_parts = method_path.split(".")
            current_obj = self._resolve_method_parent(target_class, path_parts[:-1])
            method_name = path_parts[-1]
            original_method = getattr(current_obj, method_name)

            # Store original method
            original_key = f"_traigent_original_{method_path.replace('.', '_')}"
            if not hasattr(current_obj, original_key):
                setattr(current_obj, original_key, original_method)

            # Create and apply override
            override_method = self._create_override_method(
                original_method, class_name, method_path
            )
            setattr(current_obj, method_name, override_method)

            # Track for cleanup
            method_key = f"{class_name}.{method_path}"
            self.store_original_method(
                method_key,
                original_method,
                target=current_obj,
                attribute=method_name,
            )

        except (AttributeError, TypeError) as exc:
            logger.warning(
                "Skipping override for %s because %s.%s is unavailable: %s",
                method_path,
                class_name,
                method_path,
                exc,
            )

    def _resolve_method_parent(self, target_class: type, path_parts: list[str]) -> Any:
        """Resolve a dotted method parent, including cached-property resources."""

        current_obj: Any = target_class
        for part in path_parts:
            descriptor = inspect.getattr_static(current_obj, part, None)
            if isinstance(descriptor, functools.cached_property):
                resource_class = self._cached_property_return_class(descriptor)
                if resource_class is None:
                    raise AttributeError(
                        f"cached property '{part}' has no resolvable return class"
                    )
                current_obj = resource_class
                continue
            current_obj = getattr(current_obj, part)
        return current_obj

    def _cached_property_return_class(
        self, descriptor: functools.cached_property[Any]
    ) -> type | None:
        """Resolve a cached_property resource accessor's annotated return class."""

        func = getattr(descriptor, "func", None)
        if func is None:
            return None
        try:
            return_type = get_type_hints(func).get("return")
        except (NameError, TypeError, AttributeError):
            return_type = getattr(func, "__annotations__", {}).get("return")
        return self._annotation_to_class(return_type, func)

    @staticmethod
    def _add_annotation_resource_module(
        annotation_name: str, func: Callable[..., Any], candidate_modules: list[str]
    ) -> None:
        package_name = getattr(func, "__module__", "").split(".", 1)[0]
        if package_name and annotation_name.isidentifier():
            # SDKs such as openai declare ``def responses(self) -> Responses``
            # but only import ``Responses`` under TYPE_CHECKING and do not
            # re-export it from ``<pkg>.resources``; the class lives in
            # ``<pkg>.resources.<lowercased name without Async>`` (Traigent#2444).
            module_stem = annotation_name.lower().removeprefix("async")
            sub_module = f"{package_name}.resources.{module_stem}"
            if sub_module not in candidate_modules:
                candidate_modules.append(sub_module)

    def _annotation_to_class(
        self, annotation: Any, func: Callable[..., Any]
    ) -> type | None:
        """Resolve a direct class annotation, including SDK string annotations."""

        if isinstance(annotation, type):
            return annotation
        if not isinstance(annotation, str):
            return None

        annotation_name = self._normalize_annotation_string(annotation)
        if not annotation_name:
            return None

        raw_globalns = getattr(func, "__globals__", {})
        globalns = (
            cast(dict[str, Any], raw_globalns) if isinstance(raw_globalns, dict) else {}
        )
        resolved = self._resolve_annotation_name(annotation_name, globalns)
        if isinstance(resolved, type):
            return cast(type, resolved)
        candidate_modules = self._annotation_candidate_modules(func)
        FrameworkOverrideManager._add_annotation_resource_module(
            annotation_name, func, candidate_modules
        )
        for module_name in candidate_modules:
            found = self._annotation_class_from_module(
                annotation_name, module_name, globalns
            )
            if found is not None:
                return found
        return None

    def _annotation_class_from_module(
        self, annotation_name: str, module_name: str, globalns: dict[str, Any]
    ) -> type | None:
        try:
            module = importlib.import_module(module_name)
        except (ImportError, ValueError):
            return None
        module_globals = vars(module)
        if module_globals is globalns:
            return None
        # openai>=3 lazily exposes ``openai.resources.Chat`` (etc.) through a
        # module ``__getattr__``, so the name is absent from ``vars(module)``.
        lazy = (
            getattr(module, annotation_name, None)
            if annotation_name.isidentifier()
            else None
        )
        if isinstance(lazy, type):
            return cast(type, lazy)
        resolved = self._resolve_annotation_name(annotation_name, module_globals)
        if isinstance(resolved, type):
            return cast(type, resolved)
        return None

    def _annotation_candidate_modules(self, func: Callable[..., Any]) -> list[str]:
        """Return modules that commonly expose SDK resource annotation names."""

        module_name = getattr(func, "__module__", "")
        if not module_name:
            return []

        candidate_names = [module_name]
        package_name = module_name.split(".", 1)[0]
        if package_name:
            candidate_names.append(f"{package_name}.resources")

        seen: set[str] = set()
        unique_candidate_names = []
        for candidate_name in candidate_names:
            if candidate_name and candidate_name not in seen:
                seen.add(candidate_name)
                unique_candidate_names.append(candidate_name)
        return unique_candidate_names

    def _normalize_annotation_string(self, annotation: str) -> str:
        """Normalize quoted forward-reference annotation strings."""

        annotation = annotation.strip()
        try:
            literal_value = ast.literal_eval(annotation)
        except (SyntaxError, ValueError):
            return annotation
        if isinstance(literal_value, str):
            return literal_value.strip()
        return annotation

    @staticmethod
    def _resolve_global_annotation(parts: list[str], globalns: dict[str, Any]) -> Any:
        resolved = globalns[parts[0]]
        for part in parts[1:]:
            resolved = getattr(resolved, part, None)
            if resolved is None:
                return None
        return resolved

    def _resolve_annotation_name(
        self, annotation_name: str, globalns: dict[str, Any]
    ) -> Any:
        """Resolve an identifier or dotted annotation name without broad eval."""

        parts = annotation_name.split(".")
        if not parts or not all(part.isidentifier() for part in parts):
            return None

        if parts[0] in globalns:
            return FrameworkOverrideManager._resolve_global_annotation(parts, globalns)

        for module_end in range(len(parts) - 1, 0, -1):
            module_name = ".".join(parts[:module_end])
            try:
                resolved: Any = importlib.import_module(module_name)
            except (ImportError, ValueError):
                continue
            for part in parts[module_end:]:
                resolved = getattr(resolved, part, None)
                if resolved is None:
                    break
            else:
                return resolved
        return None

    def activate_overrides(self, framework_targets: list[str]) -> None:
        """Activate framework overrides for specified targets.

        Args:
            framework_targets: List of framework class names to override

        Raises:
            ConfigurationError: If any entry in ``framework_targets`` is not a
                dotted ``module.ClassName`` path (e.g. a bare name like
                ``"langchain"``). Every new entry is validated up front, before
                any override is applied, so a bad entry never results in a
                partially-applied, silently-degraded configuration. An entry
                that is already registered (e.g. pre-applied via
                ``override_mock_classes`` for demos/tests) is left alone and
                is not re-validated.
        """
        for target in framework_targets:
            if self.is_override_registered(target):
                continue  # Already overridden; shape was accepted previously.
            _validate_framework_target(target)

        self._override_active.enabled = True

        for target in framework_targets:
            if self.is_override_registered(target):
                continue  # Already overridden

            override_applied, failure_detail = self._try_activate_target(target)

            if not override_applied:
                detail = f": {failure_detail}" if failure_detail else ""
                logger.warning(f"Could not override framework target: {target}{detail}")

    def _try_activate_target(self, target: str) -> tuple[bool, str]:
        """Try to override one target; return ``(applied, failure_detail)``."""
        # Handle built-in mock classes
        if target in _BUILTIN_MOCK_TARGETS:
            # These are handled at the module level when demo is run
            return True, ""

        # Try to import and override real framework classes
        try:
            self._override_target_class(target)
            return True, ""
        except _UnsupportedFrameworkTargetError as e:
            # Importable but cannot receive injected parameters (#2940):
            # report as not applied rather than as a silent no-op.
            return False, str(e)
        except (ImportError, AttributeError) as e:
            # Framework not available; reported once by the caller
            return False, self._describe_import_failure(target, str(e))
        except Exception as e:
            # Catch any other errors (including PydanticUserError)
            self._log_unexpected_activation_error(target, e)
            # Skip silently to avoid breaking optimization
            return False, ""

    def _override_target_class(self, target: str) -> None:
        module_path, class_name = target.rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        resolved = getattr(module, class_name)

        # A target that cannot receive parameters must never be reported as
        # applied (#2940): patching it would inject nothing.
        if not isinstance(resolved, type):
            raise _UnsupportedFrameworkTargetError(
                f"{target} is a {type(resolved).__name__}, not a class; "
                "only classes can be overridden"
                f"{self._supported_targets_hint()}"
            )
        if not (
            self._parameter_mappings.get(target) or self._method_mappings.get(target)
        ):
            raise _UnsupportedFrameworkTargetError(
                f"{target} has no parameter or method mapping, so no tuned "
                f"parameters would reach it{self._supported_targets_hint()}"
            )

        target_class: Any = resolved

        # Store original constructor
        if not hasattr(target_class, "_traigent_original_init"):
            target_class._traigent_original_init = target_class.__init__

        # Apply constructor override
        override_constructor = self._create_override_constructor(
            target_class._traigent_original_init, target
        )
        target_class.__init__ = override_constructor

        # Apply method overrides
        method_mappings = self._method_mappings.get(target, {})
        for method_path in method_mappings.keys():
            self._apply_method_override(target_class, target, method_path)

        self.register_active_override(target, target_class)

    def _supported_targets_hint(self) -> str:
        supported = sorted(
            t
            for t in {*self._parameter_mappings, *self._method_mappings}
            if t not in _BUILTIN_MOCK_TARGETS
        )
        return f". Supported targets: {', '.join(supported)}"

    @staticmethod
    def _describe_import_failure(target: str, error_msg: str) -> str:
        """Log Pydantic compatibility issues; return failure detail otherwise."""
        if "PydanticUserError" in error_msg or "__modify_schema__" in error_msg:
            logger.warning(f"Pydantic compatibility issue with {target}: {error_msg}")
            logger.info(
                f"Consider upgrading {target.split('.')[0]} package for Pydantic v2 compatibility"
            )
            return ""
        return error_msg

    @staticmethod
    def _log_unexpected_activation_error(target: str, error: Exception) -> None:
        error_msg = str(error)
        error_type = type(error).__name__
        if "PydanticUserError" in error_type or "pydantic" in error_msg.lower():
            logger.warning(
                f"Pydantic compatibility issue with {target}: {error_type}: {error_msg}"
            )
            logger.info(
                f"Skipping {target} due to Pydantic v2 compatibility issues. Consider upgrading the package."
            )
        else:
            logger.warning(
                f"Unexpected error loading {target}: {error_type}: {error_msg}"
            )

    @property
    def applied_targets(self) -> list[str]:
        """Names of the ``framework_targets`` entries currently patched.

        Reuses the existing active-override registry (``register_active_override``
        / ``get_active_overrides_copy``) rather than tracking a second, parallel
        set of "applied" state, so callers can assert their configuration was
        actually applied instead of trusting a return value alone.
        """
        return list(self.get_active_overrides_copy().keys())

    def deactivate_overrides(self) -> None:
        """Deactivate all framework overrides and restore original constructors and methods."""
        self._override_active.enabled = False

        # Restore original constructors
        for _target, target_class in self.get_active_overrides_copy().items():
            if hasattr(target_class, "_traigent_original_init"):
                target_class.__init__ = target_class._traigent_original_init

        # Restore original methods
        for _method_key, (
            obj,
            method_name,
            original_method,
        ) in self._original_methods.items():
            try:
                setattr(obj, method_name, original_method)
            except (AttributeError, TypeError):
                # Ignore if object no longer exists or method can't be restored
                logger.debug(
                    "Could not restore method %s on %s during deactivation",
                    method_name,
                    obj,
                )

        self.clear_active_overrides()
        self._original_methods.clear()

    @contextmanager
    def override_context(
        self,
        framework_key: str | list[str] | None = None,
        config: TraigentConfig | None = None,
    ) -> Generator[None, None, None]:
        """Context manager for temporary framework overrides.

        Args:
            framework_key: List of framework class names to override (or single name)
            config: Optional config (ignored in this implementation but kept for compatibility)

        Usage:
            with manager.override_context(['openai.OpenAI']):
                # Framework calls will be automatically overridden
                llm = OpenAI(model="gpt-4o-mini")  # Parameters auto-injected
        """
        targets: list[str] = []
        if isinstance(framework_key, list):
            targets = framework_key
        elif isinstance(framework_key, str):
            targets = [framework_key]

        if targets:
            self.activate_overrides(targets)

        try:
            yield
        finally:
            if targets:
                self.deactivate_overrides()

    def override_mock_classes(self, mock_classes: dict[str, type]) -> None:
        """Apply overrides to mock classes directly (for demos/testing).

        Args:
            mock_classes: Dictionary mapping class names to mock class objects
        """
        for class_name, mock_class in mock_classes.items():
            if class_name in self._parameter_mappings:
                # Store original if not already stored
                # Cast to Any to allow setting arbitrary attributes and accessing __init__
                mock_cls_any = cast(Any, mock_class)
                if not hasattr(mock_cls_any, "_traigent_original_init"):
                    mock_cls_any._traigent_original_init = mock_cls_any.__init__

                # Apply override
                override_constructor = self._create_override_constructor(
                    mock_cls_any._traigent_original_init, class_name
                )
                mock_cls_any.__init__ = override_constructor
                self.register_active_override(class_name, mock_class)

    def create_intelligent_override(
        self, target_class: type, method_name: str | None = None
    ) -> Callable[..., Any]:
        """Create override with automatic parameter discovery and validation.

        This method provides enhanced override capabilities when the enhanced features
        are available, otherwise falls back to standard override creation.

        Args:
            target_class: Target class to override
            method_name: Optional method name (None for constructor)

        Returns:
            Override wrapper function
        """
        if not self._use_enhanced_features:
            # Fallback to standard override
            class_name = f"{target_class.__module__}.{target_class.__name__}"
            if method_name:
                return self._create_override_method(
                    getattr(target_class, method_name), class_name, method_name
                )
            else:
                return self._create_override_constructor(
                    cast(Callable[..., Any], target_class.__init__),  # type: ignore[misc]
                    class_name,
                )

        # Enhanced override with discovery and validation
        class_name = f"{target_class.__module__}.{target_class.__name__}"

        # Check for existing or discover new parameter mapping
        if class_name not in self._discovered_mappings:
            package = target_class.__module__.split(".")[0]
            version = (
                self.version_manager.get_package_version(package)
                if self.version_manager is not None
                else None
            )
            self._discovered_mappings[class_name] = self._discover_mapping(
                target_class, version
            )

        parameter_mapping = self._discovered_mappings[class_name]

        # Get the method to override
        if method_name:
            original_method = self._get_method(target_class, method_name)
        else:
            original_method = cast(
                Callable[..., Any],
                target_class.__init__,  # type: ignore[misc]
            )

        # Create the intelligent wrapper
        return self._create_resilient_override(
            original_method, class_name, parameter_mapping
        )

    def _discover_mapping(
        self, target_class: type, version: str | None
    ) -> dict[str, str]:
        """Discover parameter mapping for a class using enhanced discovery.

        Args:
            target_class: Target class
            version: Package version

        Returns:
            Parameter mapping dictionary
        """
        if not self._use_enhanced_features:
            # Return empty mapping if enhanced features not available
            return {}

        package = target_class.__module__.split(".")[0]

        # Try version-specific mapping first
        if version and self.version_manager is not None:
            version_mapping = self.version_manager.get_compatible_mapping(
                package, version
            )
            if version_mapping:
                return cast(dict[str, str], version_mapping)

        # Discover parameters dynamically
        if self.discovery is not None:
            params = self.discovery.discover_init_parameters(target_class)
            param_names = list(params.keys())

            # Create mapping using universal patterns
            universal_mapping = self.discovery.create_universal_mapping()
            discovered_mapping = {}

            for traigent_param, variations in universal_mapping.items():
                for variation in variations:
                    if variation in param_names:
                        discovered_mapping[traigent_param] = variation
                        break

            return discovered_mapping

        return {}

    def _get_method(self, target_class: type, method_path: str) -> Callable[..., Any]:
        """Get method from class using dot-separated path.

        Args:
            target_class: The class containing the method
            method_path: Dot-separated path to the method

        Returns:
            The method callable
        """
        current_obj = target_class
        parts = method_path.split(".")

        for part in parts[:-1]:
            current_obj = getattr(current_obj, part)

        return cast(Callable[..., Any], getattr(current_obj, parts[-1]))

    def _create_resilient_override(
        self,
        original_method: Callable[..., Any],
        class_name: str,
        parameter_mapping: dict[str, str],
    ) -> Callable[..., Any]:
        """Create a resilient override with multiple fallback strategies.

        Args:
            original_method: The original method to wrap
            class_name: Name of the class being overridden
            parameter_mapping: Parameter mapping dictionary

        Returns:
            Resilient override wrapper
        """
        override_active = self._override_active  # Capture in closure

        @functools.wraps(original_method)
        def resilient_wrapper(*args, **kwargs):
            overridden_kwargs = self._resilient_kwargs(
                override_active, kwargs, parameter_mapping
            )
            if overridden_kwargs is None:
                return original_method(*args, **kwargs)
            return original_method(*args, **overridden_kwargs)

        @functools.wraps(original_method)
        async def async_resilient_wrapper(*args, **kwargs):
            # Async version of the resilient wrapper
            overridden_kwargs = self._resilient_kwargs(
                override_active, kwargs, parameter_mapping
            )
            if overridden_kwargs is None:
                return await original_method(*args, **kwargs)
            return await original_method(*args, **overridden_kwargs)

        # Return async version if original is async
        if inspect.iscoroutinefunction(original_method):
            return async_resilient_wrapper
        else:
            return resilient_wrapper

    def _resilient_kwargs(
        self,
        override_active: Any,
        kwargs: dict[str, Any],
        parameter_mapping: dict[str, str],
    ) -> dict[str, Any] | None:
        """Merged kwargs for a resilient override, or None to pass through."""
        # Check if we're in an optimization context
        if not getattr(override_active, "enabled", False):
            return None

        # Get current Traigent configuration
        config = get_config()
        if not config:
            return None

        # Extract configuration values
        config_dict = self._extract_config_dict(config)
        if not config_dict:
            return None

        # Apply overrides with fallback strategies
        overridden_kwargs = kwargs.copy()

        # Strategy 1: Direct mapping
        applied: set[str] = set()
        for traigent_param, framework_param in parameter_mapping.items():
            if traigent_param in config_dict:
                overridden_kwargs[framework_param] = config_dict[traigent_param]
                applied.add(framework_param)

        # Strategy 2: Try exact parameter names if not already mapped
        for param_name, param_value in config_dict.items():
            if param_name not in overridden_kwargs:
                overridden_kwargs[param_name] = param_value
                applied.add(param_name)

        return adapt_openai_params(
            overridden_kwargs,
            overridden_kwargs.get("model") or overridden_kwargs.get("model_name"),
            applied,
        )

    def _extract_config_dict(
        self, config: TraigentConfig | dict[str, Any]
    ) -> dict[str, Any] | None:
        """Extract configuration dictionary from TraigentConfig or dict.

        Args:
            config: Configuration object

        Returns:
            Configuration dictionary or None
        """
        if isinstance(config, TraigentConfig):
            config_dict = cast(dict[Any, Any], config.to_dict())
            config_dict.update(config.custom_params)
            return config_dict
        elif isinstance(config, dict):
            return config
        return None


# Global instance
_framework_override_manager = FrameworkOverrideManager()


def enable_framework_overrides(
    framework_targets: list[str],
) -> FrameworkOverrideManager:
    """Enable automatic framework parameter overrides.

    Args:
        framework_targets: List of framework class names to override

    Returns:
        The framework override manager
    """
    _framework_override_manager.activate_overrides(framework_targets)
    return _framework_override_manager


def disable_framework_overrides() -> None:
    """Disable automatic framework parameter overrides."""
    _framework_override_manager.deactivate_overrides()


def override_context(framework_targets: list[str]) -> AbstractContextManager[None]:
    """Context manager for temporary framework overrides.

    Args:
        framework_targets: List of framework class names to override

    Returns:
        Context manager that activates overrides temporarily
    """
    return _framework_override_manager.override_context(framework_targets)


def register_framework_mapping(
    target_class: str | type, parameter_mapping: dict[str, str]
) -> None:
    """Register a custom parameter mapping for a framework class.

    Args:
        target_class: Framework class name or class object
        parameter_mapping: Mapping from Traigent parameters to framework parameters
    """
    _framework_override_manager.register_framework_target(
        target_class, parameter_mapping
    )


def apply_mock_overrides(mock_classes: dict[str, type]) -> None:
    """Apply framework overrides to mock classes (for demos/testing).

    Args:
        mock_classes: Dictionary mapping class names to mock class objects
    """
    _framework_override_manager.override_mock_classes(mock_classes)


# Convenience functions for common frameworks
def override_openai_sdk() -> None:
    """Enable overrides for OpenAI SDK classes."""
    enable_framework_overrides([_OPENAI_CLIENT_PATH, _OPENAI_ASYNC_CLIENT_PATH])


def override_langchain() -> None:
    """Enable overrides for LangChain classes."""
    enable_framework_overrides(
        [
            "langchain.llms.OpenAI",
            "langchain_openai.OpenAI",
            "langchain_openai.ChatOpenAI",
        ]
    )


def override_anthropic() -> None:
    """Enable overrides for Anthropic classes."""
    enable_framework_overrides(
        [
            _ANTHROPIC_CLIENT_PATH,
            _ANTHROPIC_ASYNC_CLIENT_PATH,
            "langchain_anthropic.ChatAnthropic",
        ]
    )


def override_cohere() -> None:
    """Enable overrides for Cohere classes."""
    enable_framework_overrides(["cohere.Client", "cohere.AsyncClient"])


def override_huggingface() -> None:
    """Enable overrides for HuggingFace Hub InferenceClient classes."""
    enable_framework_overrides(
        [
            "huggingface_hub.InferenceClient",
            "huggingface_hub.AsyncInferenceClient",
        ]
    )


def override_all_platforms() -> None:
    """Enable overrides for all supported platforms."""
    enable_framework_overrides(
        [
            # OpenAI
            _OPENAI_CLIENT_PATH,
            _OPENAI_ASYNC_CLIENT_PATH,
            # LangChain OpenAI
            "langchain.llms.OpenAI",
            "langchain_openai.OpenAI",
            "langchain_openai.ChatOpenAI",
            # Anthropic
            _ANTHROPIC_CLIENT_PATH,
            _ANTHROPIC_ASYNC_CLIENT_PATH,
            "langchain_anthropic.ChatAnthropic",
            # Cohere
            "cohere.Client",
            "cohere.AsyncClient",
            # HuggingFace Hub
            "huggingface_hub.InferenceClient",
            "huggingface_hub.AsyncInferenceClient",
        ]
    )


# Enhanced features convenience functions
def enable_intelligent_overrides(targets: str | list[str]) -> None:
    """Enable intelligent framework overrides with auto-discovery.

    This function provides the same interface as the v2 version but uses
    the consolidated implementation.

    Args:
        targets: Framework name(s) or class name(s) to override
    """
    if isinstance(targets, str):
        targets = [targets]

    # Check if enhanced features are available
    if not ENHANCED_FEATURES_AVAILABLE:
        # Fallback to standard override
        enable_framework_overrides(targets)
        return

    # Use enhanced auto-discovery for package patterns
    package_patterns = []
    class_names = []

    for target in targets:
        if "." in target and target.count(".") >= 2:
            # Likely a specific class name
            class_names.append(target)
        else:
            # Package pattern
            package_patterns.append(target)

    # Auto-discover packages if supported
    if package_patterns and hasattr(_framework_override_manager, "discovery"):
        for pattern in package_patterns:
            # Use discovery to find classes
            logger.info(f"Auto-discovering classes in {pattern}")
            # Note: Full auto-discovery requires additional implementation
            logger.debug("Discovery is not yet implemented for pattern %s", pattern)

    # Override specific classes
    enable_framework_overrides(class_names)


# Alias for backward compatibility
def enable_enhanced_overrides(targets: str | list[str]):
    """Alias for enable_intelligent_overrides for backward compatibility."""
    return enable_intelligent_overrides(targets)
