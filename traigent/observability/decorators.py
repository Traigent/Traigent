"""Decorator and context-manager helpers for observability instrumentation."""

from __future__ import annotations

import contextvars
import functools
import inspect
import itertools
import os
import threading
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

from traigent.config.context import (
    applied_config_context,
    config_context,
    get_trial_context,
)
from traigent.identity.agent_scope import (
    ScopeLedger,
    reset_trace_ledger,
    set_trace_ledger,
)
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import validate_content_mode_override
from traigent.observability.dtos import (
    ExecutionContextDTO,
    ObservationType,
    to_jsonable,
    utc_now,
)
from traigent.security.redaction import is_credential_key_name
from traigent.utils.logging import get_logger

logger = get_logger(__name__)

_ACTIVE_CONFIG_METADATA_KEY = "traigent_active_config"
_OPTIMIZATION_CONTEXT_METADATA_KEY = "traigent_optimization_context"

_current_client: contextvars.ContextVar[ObservabilityClient | None] = (
    contextvars.ContextVar(
        "traigent_observability_client",
        default=None,
    )
)
_current_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "traigent_observability_trace_id",
    default=None,
)
_current_observation_stack: contextvars.ContextVar[tuple[str, ...]] = (
    contextvars.ContextVar(
        "traigent_observability_observation_stack",
        default=(),
    )
)
_followed_head: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "traigent_followed_head", default=None
)
_default_client: ObservabilityClient | None = None
_default_client_lock = threading.Lock()


def _is_sensitive_key(key: str) -> bool:
    """Delegates to the canonical `traigent.security.redaction` credential set.

    Deliberately credential-only: this sanitizer also processes tuned
    configuration values (`traigent_active_config` / optimization context),
    where a key literally named "prompt" is a variant label the portal must
    display, not free-form content.
    """
    return is_credential_key_name(key)


def _coerce_mapping_payload(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        candidate = to_dict()
        if isinstance(candidate, dict):
            return candidate
    return None


def _sanitize_metadata_value(value: Any, *, key: str | None = None) -> Any:
    if key is not None and _is_sensitive_key(key):
        return "[REDACTED]"

    mapping = _coerce_mapping_payload(value)
    if mapping is not None:
        sanitized: dict[str, Any] = {}
        for raw_key, raw_value in mapping.items():
            normalized_key = str(raw_key)
            if normalized_key.startswith("_"):
                continue
            sanitized_value = _sanitize_metadata_value(raw_value, key=normalized_key)
            sanitized[normalized_key] = sanitized_value
        return sanitized

    if isinstance(value, (list, tuple, set)):
        return [_sanitize_metadata_value(item) for item in value]

    return to_jsonable(value)


def _active_observe_config(
    raw_applied_config: Any, raw_active_config: Any
) -> tuple[Any, str | None]:
    active_config_source: str | None = None

    active_config = _sanitize_metadata_value(raw_applied_config)
    if isinstance(active_config, dict) and active_config:
        active_config_source = "applied-config"
    else:
        fallback_config = _sanitize_metadata_value(raw_active_config)
        if isinstance(fallback_config, dict) and fallback_config:
            active_config = fallback_config
            active_config_source = "context-config"
        else:
            active_config = None

    return active_config, active_config_source


def _sanitize_trial_context(raw_trial_context: Any) -> dict[str, Any]:
    optimization_context: dict[str, Any] = {}
    if isinstance(raw_trial_context, dict):
        for raw_key, raw_value in raw_trial_context.items():
            normalized_key = str(raw_key)
            if normalized_key.startswith("_") or raw_value is None:
                continue
            optimization_context[normalized_key] = _sanitize_metadata_value(
                raw_value, key=normalized_key
            )

    return optimization_context


def _build_observe_enrichment_metadata() -> dict[str, Any]:
    if _followed_head.get() is not None:
        # A followed agent's configuration may carry prompt text: trace metadata
        # gets only the closed stamps of ``_call_metadata`` (agent ref, head
        # state), never the config or trial context.
        return {}
    raw_applied_config = applied_config_context.get(None)
    raw_active_config = config_context.get(None)
    active_config, active_config_source = _active_observe_config(
        raw_applied_config, raw_active_config
    )

    raw_trial_context = get_trial_context()
    optimization_context = _sanitize_trial_context(raw_trial_context)

    if isinstance(active_config, dict) and active_config:
        config_snapshot = optimization_context.get("config_snapshot")
        if config_snapshot == active_config:
            optimization_context.pop("config_snapshot", None)

    if raw_trial_context is not None:
        optimization_context["config_source"] = "trial-config"
    elif active_config_source is not None:
        optimization_context["config_source"] = active_config_source

    enriched: dict[str, Any] = {}
    if isinstance(active_config, dict) and active_config:
        enriched[_ACTIVE_CONFIG_METADATA_KEY] = active_config
    if optimization_context:
        enriched[_OPTIMIZATION_CONTEXT_METADATA_KEY] = optimization_context
    return enriched


class _DefaultObservabilityClient(ObservabilityClient):
    """The client ``observe`` creates itself: tracing must not fail the caller."""

    _raises_for_unusable_key = False


def _reset_lock_in_forked_child() -> None:
    # A lock held at fork time stays locked in the child.
    global _default_client_lock
    _default_client_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lock_in_forked_child)


def get_default_observability_client() -> ObservabilityClient:
    global _default_client
    if _default_client is None:
        with _default_client_lock:
            if _default_client is None:
                _default_client = _DefaultObservabilityClient()
    return _default_client


def set_default_observability_client(client: ObservabilityClient) -> None:
    global _default_client
    with _default_client_lock:
        _default_client = client


class ObserveContext:
    """Context manager used by the `observe` helper."""

    def __init__(
        self,
        *,
        name: str,
        client: ObservabilityClient | None = None,
        observation_type: ObservationType | str = ObservationType.SPAN,
        tool_name: str | None = None,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        custom_trace_id: str | None = None,
        environment: str | None = None,
        release: str | None = None,
        execution_context: ExecutionContextDTO | dict[str, Any] | None = None,
        tags: list[str] | None = None,
        redact_input: bool = False,
        redact_output: bool = False,
        content_mode: str | None = None,
    ) -> None:
        self.name = name
        self.client = client
        self.observation_type = (
            observation_type
            if isinstance(observation_type, ObservationType)
            else ObservationType(observation_type)
        )
        self.tool_name = tool_name
        self.input_data = input_data
        self.metadata = dict(metadata or {})
        self.session_id = session_id
        self.user_id = user_id
        self.custom_trace_id = custom_trace_id
        self.environment = environment
        self.release = release
        self.execution_context = execution_context
        self.tags = list(tags or [])
        self.redact_input = redact_input
        self.redact_output = redact_output
        # M2/M3 fix: validate (and normalize) BEFORE any context variable or
        # other state is mutated -- `__enter__` used to set `_current_client`
        # first and only discover an invalid override later, deep inside
        # `client.start_trace`, leaving that context var stuck on a failed
        # attempt (the `with` statement never calls `__exit__` when
        # `__enter__` itself raises). Doing it here, in `__init__`, also
        # means a raw `ObserveContext(...)` construction raises immediately,
        # before `__enter__` is ever called. `content_mode=""` must raise
        # like any other invalid value -- the previous `if content_mode else
        # None` used Python truthiness, which silently turned `""` into
        # `None` (falling back to the client's default) instead of raising.
        self.content_mode = validate_content_mode_override(content_mode)

        self._started_at: datetime | None = None
        self._trace_id: str | None = None
        self._observation_id: str | None = None
        self._created_trace = False
        self._trace_token: contextvars.Token[str | None] | None = None
        self._stack_token: contextvars.Token[tuple[str, ...]] | None = None
        self._client_token: contextvars.Token[ObservabilityClient | None] | None = None
        self._ledger_token: contextvars.Token[ScopeLedger | None] | None = None
        self._finished = False
        self._result: Any = None
        self._enriched_metadata = _build_observe_enrichment_metadata()

    def __enter__(self) -> ObserveContext:
        client = (
            self.client or _current_client.get() or get_default_observability_client()
        )
        # Content-mode gating (including the `redact_input`/`redact_output`
        # force flags) is applied by `client.start_trace`/`record_observation`/
        # `end_trace` themselves, not here -- this is the single enforcement
        # point shared with direct client callers who never go through
        # `observe`. `self.content_mode` was already validated (and
        # normalized, or left `None`) in `__init__`, before this method ever
        # ran, so an invalid override never reaches this point at all.
        self._client_token = _current_client.set(client)
        try:
            setup_started_at = utc_now()

            trace_id = _current_trace_id.get()
            if trace_id is None:
                trace_metadata = {"source": "observe"}
                trace_metadata.update(self.metadata)
                trace_metadata.update(self._enriched_metadata)
                trace_id = client.start_trace(
                    self.name,
                    session_id=self.session_id,
                    user_id=self.user_id,
                    environment=self.environment,
                    release=self.release,
                    execution_context=self.execution_context,
                    tags=self.tags,
                    metadata=trace_metadata,
                    started_at=setup_started_at,
                    input_data=self.input_data,
                    custom_trace_id=self.custom_trace_id,
                    content_mode=self.content_mode,
                    redact_input=self.redact_input,
                )
                self._created_trace = True
                self._trace_token = _current_trace_id.set(trace_id)
                # Scopes opened below this root register with this trace's
                # ledger. start_trace already recorded the scopes that enclosed
                # the root, so decorator order does not matter.
                self._ledger_token = set_trace_ledger(client.scope_ledger(trace_id))

            observation_metadata = dict(self.metadata)
            observation_metadata.update(self._enriched_metadata)
            stack = _current_observation_stack.get()
            parent_observation_id = stack[-1] if stack else None
            self._observation_id = client.record_observation(
                trace_id,
                observation_id=self._observation_id,
                name=self.name,
                observation_type=self.observation_type,
                parent_observation_id=parent_observation_id,
                status="running",
                tool_name=self.tool_name,
                started_at=setup_started_at,
                input_data=self.input_data,
                metadata=observation_metadata,
                content_mode=self.content_mode,
                redact_input=self.redact_input,
            )
            self._trace_id = trace_id
            self._stack_token = _current_observation_stack.set(
                stack + (self._observation_id,)
            )
            self._started_at = utc_now()
            return self
        except BaseException:
            # M4: a setup failure (e.g. an unknown trace_id, a malformed
            # session) must restore every context variable this `__enter__`
            # attempt managed to mutate -- exactly like the `content_mode`
            # validation in `__init__` prevents in the first place. Without
            # this, a failed `__enter__` leaves `_current_client` (and
            # possibly `_current_trace_id`) pointing at a client/trace this
            # attempt never actually completed, corrupting subsequent
            # `observe()` calls in the same thread/task -- `__exit__` is
            # never invoked when `__enter__` raises, so nothing else resets
            # it.
            self._restore_context_after_setup_failure()
            raise

    def _restore_context_after_setup_failure(self) -> None:
        if self._stack_token is not None:
            _current_observation_stack.reset(self._stack_token)
            self._stack_token = None
        if self._ledger_token is not None:
            reset_trace_ledger(self._ledger_token)
            self._ledger_token = None
        if self._trace_token is not None:
            _current_trace_id.reset(self._trace_token)
            self._trace_token = None
            self._created_trace = False
        if self._client_token is not None:
            _current_client.reset(self._client_token)
            self._client_token = None

    def __exit__(self, exc_type, exc, exc_tb) -> Literal[False]:
        self._finish(result=self._result, error=exc)
        return False

    async def __aenter__(self) -> ObserveContext:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, exc_tb) -> Literal[False]:
        self._finish(result=self._result, error=exc)
        return False

    def _finish(self, *, result: Any = None, error: Exception | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        client = (
            self.client or _current_client.get() or get_default_observability_client()
        )
        ended_at = utc_now()
        started_at = self._started_at or ended_at
        latency_ms = max(0, int((ended_at - started_at).total_seconds() * 1000))
        status = "failed" if error is not None else "completed"
        metadata = dict(self.metadata)
        metadata.update(self._enriched_metadata)
        # error_message is free-form content: exception strings routinely
        # interpolate the very inputs the content gate withholds (prompts,
        # records, PII), so it must honor `content_mode` exactly like
        # input_data/output_data. `client.record_observation` derives
        # error_type/error_message from `error` itself (the same gate direct
        # callers get), so it is passed through rather than built here.
        try:
            if self._trace_id and self._observation_id:
                # M8/A5: a failure HERE (recording/ending) must never
                # replace the traced call's own result/exception -- log and
                # continue rather than letting a NEW exception propagate out
                # of `_finish`/`__exit__`/`__aexit__`, which would otherwise
                # mask a successful call's return value (or a different
                # exception the caller's own code raised) with an unrelated
                # observability-internal failure. `__enter__`'s own setup
                # failures are a different case (see
                # `_restore_context_after_setup_failure`) and still
                # propagate -- there `__exit__` is never invoked at all, so
                # nothing else would ever surface that failure.
                try:
                    client.record_observation(
                        self._trace_id,
                        observation_id=self._observation_id,
                        name=self.name,
                        observation_type=self.observation_type,
                        status=status,
                        tool_name=self.tool_name,
                        started_at=started_at,
                        ended_at=ended_at,
                        latency_ms=latency_ms,
                        input_data=self.input_data,
                        output_data=result,
                        metadata=metadata,
                        content_mode=self.content_mode,
                        redact_input=self.redact_input,
                        redact_output=self.redact_output,
                        error=error,
                    )
                    if self._created_trace:
                        client.end_trace(
                            self._trace_id,
                            status=status,
                            output_data=result,
                            started_at=started_at,
                            ended_at=ended_at,
                            content_mode=self.content_mode,
                            redact_output=self.redact_output,
                        )
                except Exception:
                    logger.exception(
                        "Observability decorator finish failed for trace "
                        "'%s'; the traced call's own result/exception is "
                        "unaffected.",
                        self._trace_id,
                    )
        finally:
            # M4: restore context on finish failure too -- without this
            # `finally`, a `record_observation`/`end_trace` call raising here
            # would propagate straight out of `_finish` and skip every reset
            # below, leaving `_current_client`/`_current_trace_id`/
            # `_current_observation_stack` stuck on this (finished) context
            # for whatever code runs next in this thread/task.
            if self._stack_token is not None:
                _current_observation_stack.reset(self._stack_token)
            if self._ledger_token is not None:
                reset_trace_ledger(self._ledger_token)
            if self._trace_token is not None:
                _current_trace_id.reset(self._trace_token)
            if self._client_token is not None:
                _current_client.reset(self._client_token)


def _is_async_callable(func: Callable[..., Any]) -> bool:
    """True for async functions, including an ``@optimize`` wrapper around one.

    An ``OptimizedFunction`` is a callable object, so ``iscoroutinefunction``
    cannot see that it returns a coroutine; without this, ``@observe`` over
    ``@optimize`` would close its span before the body is awaited.
    """
    if inspect.iscoroutinefunction(func):
        return True
    return hasattr(func, "agent_binding") and inspect.iscoroutinefunction(
        getattr(func, "func", None)
    )


# Contexts entered through a shared ``observe(...)`` factory, per execution
# context and factory. Keeping them on the factory instance made a second
# concurrent ``with`` overwrite the first, so the first exit ended the wrong one.
_FACTORY_KEYS = itertools.count()
_ENTERED_CONTEXTS: contextvars.ContextVar[dict[int, tuple[Any, ...]] | None] = (
    contextvars.ContextVar("traigent_observe_entered_contexts", default=None)
)


class _ObserveFactory:
    """Object that acts as both decorator factory and context manager."""

    def __init__(
        self,
        *,
        name: str | None,
        client: ObservabilityClient | None,
        observation_type: ObservationType | str,
        tool_name: str | None = None,
        metadata: dict[str, Any] | None,
        session_id: str | None = None,
        user_id: str | None = None,
        custom_trace_id: str | None = None,
        environment: str | None = None,
        release: str | None = None,
        execution_context: ExecutionContextDTO | dict[str, Any] | None = None,
        tags: list[str] | None = None,
        redact_input: bool = False,
        redact_output: bool = False,
        content_mode: str | None = None,
        agent: str | None = None,
        tune: Any = None,
        follow: str | None = None,
        tuning_store: Any = None,
    ) -> None:
        if follow not in (None, "head"):
            raise ValueError("follow must be None or 'head'")
        if follow == "head" and agent is None and tuning_store is None:
            raise ValueError("follow='head' needs an agent (or a tuning_store)")
        self.name = name
        self.agent = agent
        self.tune = tune
        self.follow = follow
        self.tuning_store = tuning_store
        self.client = client
        self.observation_type = observation_type
        self.tool_name = tool_name
        self.metadata = metadata
        self.session_id = session_id
        self.user_id = user_id
        self.custom_trace_id = custom_trace_id
        self.environment = environment
        self.release = release
        self.execution_context = execution_context
        self.tags = tags
        self.redact_input = redact_input
        self.redact_output = redact_output
        # M2: raise at decorator CREATION -- i.e. right here, when `observe(
        # content_mode=...)` is called -- rather than waiting for the
        # decorated function to actually run (or the context manager to be
        # entered). `observe()` itself only builds this factory; the
        # `ObserveContext` that re-validates this value is not constructed
        # until the decorated function is called (or `__enter__`/
        # `__aenter__` below), which could be long after `observe(...)` ran.
        validate_content_mode_override(content_mode)
        self.content_mode = content_mode
        self._factory_key = next(_FACTORY_KEYS)

    def _push_context(self, ctx: ObserveContext) -> None:
        entered = _ENTERED_CONTEXTS.get() or {}
        stack = entered.get(self._factory_key, ())
        _ENTERED_CONTEXTS.set({**entered, self._factory_key: (*stack, ctx)})

    def _pop_context(self) -> ObserveContext:
        entered = _ENTERED_CONTEXTS.get() or {}
        stack = entered.get(self._factory_key, ())
        if not stack:
            raise RuntimeError(
                "observe context has not been entered; __exit__ called before __enter__"
            )
        remaining = {k: v for k, v in entered.items() if k != self._factory_key}
        if stack[:-1]:
            remaining[self._factory_key] = stack[:-1]
        _ENTERED_CONTEXTS.set(remaining)
        popped: ObserveContext = stack[-1]
        return popped

    def __call__(self, func: Callable[..., Any]):
        wrapped = self._wrap(func)
        if self.follow == "head":
            wrapped = self._follow_head(wrapped)
        if self.tune is not None:
            # Continuous Tuning: compile + validate locally (no network) and
            # expose the result as ``fn.tuning``; calls themselves are unchanged.
            from traigent.tuning.state import attach_tuning

            wrapped.tuning = attach_tuning(  # type: ignore[attr-defined]
                wrapped,
                self.agent,
                self.tune,
                source=func,
                environment=self.environment,
            )
        return wrapped

    def _follow_head(self, inner: Callable[..., Any]):
        """Run ``inner`` on its in-code default and stamp the trace with the head state."""
        from pathlib import Path

        from traigent.tuning.controller import (
            DEFAULT_ENVIRONMENT,
            HeadLoader,
            default_store_dir,
        )
        from traigent.utils.env_config import resolve_environment_name

        # the same environment the controller and the CLI resolve: the declared one,
        # else the process's, else production
        environment = (
            self.environment
            or resolve_environment_name(default=None)
            or DEFAULT_ENVIRONMENT
        )
        store = (
            Path(self.tuning_store)
            if self.tuning_store is not None
            else default_store_dir(str(self.agent), environment)
        )
        loader = HeadLoader(store, environment)

        warned: list[bool] = []

        def _enter() -> tuple[Any, None]:
            # No head.json configuration is servable until a platform-signed head
            # exists: the call runs on the function's own in-code configuration and
            # the trace says so.  The head is only inspected, never applied, and a
            # failure to read it never reaches the agent call.
            state = "unreleased"
            try:
                loader.head()
            except Exception as exc:  # noqa: BLE001 - never crash the agent call
                state = "unreadable"
                if not warned:
                    warned.append(True)
                    logger.warning(
                        "tuning head is unreadable (%s); serving the in-code default",
                        type(exc).__name__,
                    )
            return _followed_head.set({"agent": self.agent, "head_state": state}), None

        def _exit(tokens: tuple[Any, None]) -> None:
            _followed_head.reset(tokens[0])

        if _is_async_callable(inner):

            @functools.wraps(inner)
            async def async_follow(*args, **kwargs):
                tokens = _enter()
                try:
                    return await inner(*args, **kwargs)
                finally:
                    _exit(tokens)

            return async_follow

        @functools.wraps(inner)
        def sync_follow(*args, **kwargs):
            tokens = _enter()
            try:
                return inner(*args, **kwargs)
            finally:
                _exit(tokens)

        return sync_follow

    def _call_metadata(self) -> dict[str, Any] | None:
        """Per-call trace metadata: the factory's, plus closed head stamps."""
        stamp = _followed_head.get() if self.follow == "head" else None
        if stamp is None:
            return self.metadata
        merged = dict(self.metadata or {})
        if stamp["agent"] is not None:
            merged["agent"] = str(stamp["agent"])
        merged["head_state"] = str(stamp["head_state"])  # closed: unreleased|unreadable
        return merged

    def _wrap(self, func: Callable[..., Any]):
        observation_name = self.name or func.__name__

        if _is_async_callable(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                # Force-redaction (`redact_input`) and content_mode gating are
                # applied downstream by ObserveContext/the client, the single
                # shared enforcement point -- pass the raw call arguments
                # through unconditionally.
                input_data = {"args": args, "kwargs": kwargs}
                async with ObserveContext(
                    name=observation_name,
                    client=self.client,
                    observation_type=self.observation_type,
                    tool_name=self.tool_name,
                    input_data=input_data,
                    metadata=self._call_metadata(),
                    session_id=self.session_id,
                    user_id=self.user_id,
                    custom_trace_id=self.custom_trace_id,
                    environment=self.environment,
                    release=self.release,
                    execution_context=self.execution_context,
                    tags=self.tags,
                    redact_input=self.redact_input,
                    redact_output=self.redact_output,
                    content_mode=self.content_mode,
                ) as ctx:
                    result = await func(*args, **kwargs)
                    ctx._result = result
                    return result

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Force-redaction (`redact_input`) and content_mode gating are
            # applied downstream by ObserveContext/the client, the single
            # shared enforcement point -- pass the raw call arguments through
            # unconditionally.
            input_data = {"args": args, "kwargs": kwargs}
            with ObserveContext(
                name=observation_name,
                client=self.client,
                observation_type=self.observation_type,
                tool_name=self.tool_name,
                input_data=input_data,
                metadata=self._call_metadata(),
                session_id=self.session_id,
                user_id=self.user_id,
                custom_trace_id=self.custom_trace_id,
                environment=self.environment,
                release=self.release,
                execution_context=self.execution_context,
                tags=self.tags,
                redact_input=self.redact_input,
                redact_output=self.redact_output,
                content_mode=self.content_mode,
            ) as ctx:
                result = func(*args, **kwargs)
                ctx._result = result
                return result

        return wrapper

    def __enter__(self) -> ObserveContext:
        ctx = ObserveContext(
            name=self.name or "observation",
            client=self.client,
            observation_type=self.observation_type,
            tool_name=self.tool_name,
            metadata=self.metadata,
            session_id=self.session_id,
            user_id=self.user_id,
            custom_trace_id=self.custom_trace_id,
            environment=self.environment,
            release=self.release,
            execution_context=self.execution_context,
            tags=self.tags,
            redact_input=self.redact_input,
            redact_output=self.redact_output,
            content_mode=self.content_mode,
        )
        entered = ctx.__enter__()
        self._push_context(ctx)
        return entered

    def __exit__(self, exc_type, exc, exc_tb) -> bool:
        return self._pop_context().__exit__(exc_type, exc, exc_tb)

    async def __aenter__(self) -> ObserveContext:
        ctx = ObserveContext(
            name=self.name or "observation",
            client=self.client,
            observation_type=self.observation_type,
            tool_name=self.tool_name,
            metadata=self.metadata,
            session_id=self.session_id,
            user_id=self.user_id,
            custom_trace_id=self.custom_trace_id,
            environment=self.environment,
            release=self.release,
            execution_context=self.execution_context,
            tags=self.tags,
            redact_input=self.redact_input,
            redact_output=self.redact_output,
            content_mode=self.content_mode,
        )
        entered = await ctx.__aenter__()
        self._push_context(ctx)
        return entered

    async def __aexit__(self, exc_type, exc, exc_tb) -> bool:
        return await self._pop_context().__aexit__(exc_type, exc, exc_tb)


def observe(
    name: str | None = None,
    *,
    client: ObservabilityClient | None = None,
    observation_type: ObservationType | str = ObservationType.SPAN,
    tool_name: str | None = None,
    metadata: dict[str, Any] | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
    custom_trace_id: str | None = None,
    environment: str | None = None,
    release: str | None = None,
    execution_context: ExecutionContextDTO | dict[str, Any] | None = None,
    tags: list[str] | None = None,
    redact_input: bool = False,
    redact_output: bool = False,
    content_mode: str | None = None,
    agent: str | None = None,
    tune: Any = None,
    follow: str | None = None,
    tuning_store: Any = None,
):
    """Create a decorator or context manager for observability instrumentation.

    By default the decorator records metadata only and does not send function
    arguments or return values. Set `content_mode="record"` to opt into raw
    input/output capture, or `content_mode="redacted"` to emit redaction
    placeholders. `redact_input=True` and `redact_output=True` force placeholders
    for the corresponding side. The transport still applies pattern-based
    secret scrubbing before send.

    ``agent`` and ``tune`` (a ``traigent.tuning.Tuning``) declare a Continuous
    Tuning policy: decoration compiles it to a TVL 1.7 module, validates it with
    the TVL toolchain when available, and attaches the result as ``fn.tuning``.
    Calls are unaffected and nothing is sent anywhere.

    ``follow="head"`` serves the function's in-code default until a signed release
    exists (no stored configuration is applied), and stamps the call's trace with
    ``agent`` and ``head_state`` (``unreleased`` or ``unreadable``; a reference and
    a closed state, nothing else). The store is ``tuning_store`` or
    ``.traigent/tuning/<agent>/``.
    """

    if callable(name):
        func = name
        return observe()(func)

    return _ObserveFactory(
        name=name,
        client=client,
        observation_type=observation_type,
        tool_name=tool_name,
        metadata=metadata,
        session_id=session_id,
        user_id=user_id,
        custom_trace_id=custom_trace_id,
        environment=environment,
        release=release,
        execution_context=execution_context,
        tags=tags,
        redact_input=redact_input,
        redact_output=redact_output,
        content_mode=content_mode,
        agent=agent,
        tune=tune,
        follow=follow,
        tuning_store=tuning_store,
    )
