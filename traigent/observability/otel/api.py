"""Public API of the OpenTelemetry observability layer.

``init`` attaches Traigent's processor/exporter to a tracer provider (yours or
one it creates), ``observe`` / ``attributes`` create and enrich spans,
``instrument`` installs third-party instrumentors behind an exposure gate.

Environment: ``OTEL_EXPORTER_OTLP_*`` variables are deliberately ignored - an
environment variable must not be able to redirect the Traigent API key.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, use_span

from traigent.cloud.url_security import validate_cloud_base_url
from traigent.config.backend_config import BackendConfig
from traigent.observability.config import (
    most_restrictive_content_mode,
    resolve_client_content_mode,
    validate_content_mode_override,
)
from traigent.observability.otel import contract as C
from traigent.observability.otel.exporter import TraigentOTLPExporter
from traigent.observability.otel.instrument import install
from traigent.observability.otel.lineage import (
    _CallerAttributes,
    activate,
)
from traigent.observability.otel.lineage import attributes as attributes  # re-export
from traigent.observability.otel.lineage import merged_attributes, set_current
from traigent.observability.otel.policy import ContentPolicy
from traigent.observability.otel.processor import FlushOutcome, TraigentSpanProcessor
from traigent.observability.otel.sampling import (
    parent_based_ratio_sampler,
    validate_rate,
)
from traigent.observability.otel.transport import Transport, UrllibTransport
from traigent.security.redaction import redact_sensitive_data
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.env_config import is_backend_offline, is_truthy
from traigent.utils.logging import get_logger
from traigent.utils.send_policy import may_send_telemetry

logger = get_logger(__name__)

OTLP_PATH = "/api/v1beta/observability/otlp"
SAMPLE_RATE_ENV = "TRAIGENT_OBSERVABILITY_SAMPLE_RATE"


class ObservabilityHandle:
    """A live initialisation: provider, processor, exporter and helpers."""

    def __init__(
        self,
        *,
        provider: Any,
        processor: TraigentSpanProcessor | None,
        exporter: TraigentOTLPExporter | None,
        content_mode: str,
        created_provider: bool,
        allow_unverified_exporters: bool,
    ) -> None:
        self.provider = provider
        self.processor = processor
        self.exporter = exporter
        self.content_mode = content_mode
        self.created_provider = created_provider
        self._allow_unverified = allow_unverified_exporters
        self._instrumentors: list[Any] = []
        self._closed = False
        self._final_stats: dict[str, Any] | None = None

    @property
    def enabled(self) -> bool:
        return self.processor is not None

    @property
    def tracer(self) -> trace.Tracer:
        return self.provider.get_tracer(C.TRAIGENT_SCOPE_NAME)

    def instrument(
        self,
        *specs: Any,
        allow_unverified_exporters: bool | None = None,
        adopt_unverifiable: bool = False,
    ) -> None:
        allow = (
            self._allow_unverified
            if allow_unverified_exporters is None
            else allow_unverified_exporters
        )
        self._instrumentors += install(
            self.provider,
            specs,
            mode=self.content_mode,
            allow_unverified_exporters=allow,
            adopt_unverifiable=adopt_unverifiable,
        )

    def flush(self, timeout: float = 5.0) -> FlushOutcome:
        if self.processor is None:
            return FlushOutcome(True, False, 0)
        return self.processor.flush(timeout)

    def stats(self) -> dict[str, Any]:
        """Counters of this pipeline; ``enabled`` says whether it is live.

        After ``shutdown`` the final counters are kept (``enabled`` False,
        ``shutdown`` True); an offline handle reports ``reason: offline``.
        """
        if self._final_stats is not None:
            return dict(self._final_stats)
        if self.processor is None:
            return {"enabled": False, "reason": "offline"}
        return {"enabled": True, **self.processor.stats()}

    def shutdown(self) -> None:
        global _handle, _last_handle
        if self._closed:
            return
        self._closed = True
        if self.processor is not None:
            # captured before the worker stops; refreshed after the final drain
            self._final_stats = {"enabled": False, "shutdown": True}
        for instrumentor in self._instrumentors:
            with contextlib.suppress(Exception):
                instrumentor.uninstrument()
        if self.processor is not None:
            self.processor.shutdown()
            self._final_stats = {
                **self.processor.stats(),
                "enabled": False,
                "shutdown": True,
            }
        if self.created_provider:
            with contextlib.suppress(Exception):
                self.provider.shutdown()
        with _lock:
            if _handle is self:
                _handle = None
                _last_handle = self


_lock = threading.Lock()
_handle: ObservabilityHandle | None = None
_last_handle: ObservabilityHandle | None = None  # most recent shut-down handle


def get_handle() -> ObservabilityHandle | None:
    return _handle


def _resolve_rate(sample_rate: float | None) -> float:
    if sample_rate is not None:
        return validate_rate(sample_rate)
    raw = os.getenv(SAMPLE_RATE_ENV)
    if raw is None:
        return 1.0
    try:
        return validate_rate(float(raw))
    except ValueError:
        raise ValueError(
            f"{SAMPLE_RATE_ENV} must be a number between 0 and 1"
        ) from None


def _init_is_offline(api_key: str | None, endpoint: str | None) -> bool:
    return cast(
        bool,
        (
            is_backend_offline()
            or is_truthy(os.getenv("TRAIGENT_DISABLE_TELEMETRY"))
            or oo_egress.is_active(
                oo_egress.policy_from_headers(
                    endpoint or BackendConfig.get_backend_url(),
                    {"X-API-Key": api_key}
                    if api_key
                    else {"X-API-Key": BackendConfig.get_api_key()},
                )
            )
        ),
    )


def _snapshot_destination(
    api_key: str | None, endpoint: str | None
) -> tuple[str | None, str | None]:
    """Resolve (key, endpoint base) ONCE; the same values are validated and sent.

    Either is None when it cannot be resolved (errors surface later, in order).
    """
    try:
        key = api_key if api_key is not None else BackendConfig.get_api_key()
        base = (endpoint or f"{BackendConfig.get_backend_url()}{OTLP_PATH}").rstrip("/")
    except Exception:  # noqa: BLE001 - config errors surface later, in order
        return None, None
    if not key or not key.strip():
        return None, base
    return key, base


def _preflight_allows_export(
    api_key: str | None, endpoint: str | None, offline: bool
) -> bool:
    """Run the central trace-egress gate BEFORE taking ``_lock`` (it may wait up to its
    deadline; the worker it waits on never touches ``_lock``, so this cannot deadlock,
    but holding ``_lock`` that long would stall shutdown()/init() on other threads).

    Returns False only when Traigent must not receive spans. Configuration errors are
    left for the guarded section below to raise in their usual order.
    """
    if offline:
        return True  # already offline: no exporter will be built
    try:
        key = api_key if api_key is not None else BackendConfig.get_api_key()
        if not key or not key.strip():
            return True  # _init_api_key raises the usual error below
    except Exception:  # noqa: BLE001 - config errors surface later, in order
        return True
    return may_send_telemetry() and oo_egress.ensure_trace_egress_allowed(key, endpoint)


def _init_provider(
    rate: float, service_name: str | None, environment: str | None, release: str | None
) -> TracerProvider:
    attrs: dict[str, Any] = {}
    if service_name:
        attrs["service.name"] = service_name
    if environment:
        attrs["deployment.environment.name"] = environment
    if release:
        attrs["service.version"] = release
    return TracerProvider(
        sampler=parent_based_ratio_sampler(rate),
        resource=Resource.create(attrs),
        # Traigent flushes on exit itself (exit_flush); the provider's own
        # atexit hook would make exit_flush=False ineffective.
        shutdown_on_exit=False,
    )


def _init_instrument(
    handle: ObservabilityHandle, instrument: Sequence[Any] | str | None
) -> None:
    if instrument:
        names = (
            ("openai", "anthropic", "langchain", "bedrock")
            if instrument == "auto"
            else instrument
        )
        specs = (names,) if isinstance(names, str) else tuple(names)
        if instrument == "auto":
            specs = tuple(_installed_auto_names())
        try:
            handle.instrument(*specs)
        except Exception:
            handle.shutdown()
            raise


def _init_api_key(api_key: str | None) -> str:
    key = api_key if api_key is not None else BackendConfig.get_api_key()
    if not key or not key.strip():
        raise ValueError(
            "api_key is required (argument or TRAIGENT_API_KEY); set "
            "TRAIGENT_OFFLINE_MODE=true to run without exporting"
        )
    return key


@dataclass(frozen=True)
class _ExportSettings:
    """Batching, timeout and flush settings handed to the exporter and processor."""

    max_batch_bytes: int
    export_timeout_s: float
    max_queue_spans: int
    schedule_delay_s: float
    max_batch_spans: int
    exit_flush: bool
    exit_flush_timeout_s: float
    on_drop: Callable[[str, int], None] | None


def _build_exporting_processor(
    provider: Any,
    snap_key: str | None,
    snap_base: str | None,
    endpoint: str | None,
    project: str | None,
    transport: Transport | None,
    mode: Any,
    allowed_span_names: Sequence[str] | None,
    settings: _ExportSettings,
) -> tuple[TraigentSpanProcessor, TraigentOTLPExporter]:
    """Build the exporter and span processor the gate validated and attach them."""
    # send exactly what the gate validated: never re-read key/destination
    key = snap_key
    if key is None:  # unreachable: the guard above switches to offline
        raise RuntimeError("observability exporter built without a validated key")
    base = snap_base or (
        endpoint or f"{BackendConfig.get_backend_url()}{OTLP_PATH}"
    ).rstrip("/")
    url = validate_cloud_base_url(base, purpose="observability OTLP endpoint")
    headers = {"X-API-Key": key.strip(), "User-Agent": "traigent-otel/1"}
    if project:
        headers["X-Project-Id"] = project
    exporter = TraigentOTLPExporter(
        transport or UrllibTransport(f"{url}/v1/traces", headers),
        content_mode=mode,
        allowed_span_names=allowed_span_names,
        max_batch_bytes=settings.max_batch_bytes,
        export_timeout=settings.export_timeout_s,
    )
    processor = TraigentSpanProcessor(
        exporter,
        max_queue_spans=settings.max_queue_spans,
        schedule_delay_s=settings.schedule_delay_s,
        max_batch_spans=settings.max_batch_spans,
        max_batch_bytes=settings.max_batch_bytes,
        exit_flush=settings.exit_flush,
        exit_flush_timeout_s=settings.exit_flush_timeout_s,
        on_drop=settings.on_drop,
    )
    # bind the exporter and processor to this credential so a closed
    # ``403 optimization_only`` seen for it (by any SDK client) stops them
    oo_scope = oo_egress.credential_scope(url, headers)
    exporter.oo_scope = oo_scope
    # the exact credential/origin the gate validated, re-checked before each POST
    exporter.egress_credential = (key.strip(), url)
    processor.oo_scope = oo_scope
    provider.add_span_processor(processor)
    return processor, exporter


def init(
    *,
    api_key: str | None = None,
    project: str | None = None,
    endpoint: str | None = None,
    content_mode: str | None = None,
    allowed_span_names: Sequence[str] | None = None,
    sample_rate: float | None = None,
    environment: str | None = None,
    release: str | None = None,
    service_name: str | None = None,
    instrument: Sequence[Any] | str | None = None,
    tracer_provider: Any | None = None,
    set_global: bool = False,
    allow_unverified_exporters: bool = False,
    max_queue_spans: int = 10_000,
    schedule_delay_s: float = 5.0,
    max_batch_spans: int = 512,
    max_batch_bytes: int = 4 * 1024 * 1024,
    export_timeout_s: float = 10.0,
    exit_flush: bool = True,
    exit_flush_timeout_s: float = 5.0,
    on_drop: Callable[[str, int], None] | None = None,
    transport: Transport | None = None,
) -> ObservabilityHandle:
    """Initialise OTel-based observability.  Raises if already initialised.

    ``sample_rate`` applies only to a provider Traigent creates; a provider you
    pass in keeps its own sampler (which is authoritative).
    ``content_mode`` resolves most-restrictive-wins against the environment,
    exactly like the legacy client; the default is ``metadata``.
    Outside ``record`` mode a span name is exported only if it looks like a
    static operation name; when ``allowed_span_names`` is set, ONLY those names
    are exported (others fall back to a derived name).  Span names must be
    static strings, never data.
    """
    global _handle, _last_handle
    snap_key, snap_base = _snapshot_destination(api_key, endpoint)
    # Read the offline state ONCE and carry the decision through: a second read could
    # flip to online between the preflight (which skips validation when offline) and
    # the exporter build, giving an exporter built with an unvalidated key.
    try:
        offline_once = _init_is_offline(api_key, endpoint)
    except Exception:  # noqa: BLE001 - config errors surface later, in order
        offline_once = False
    export_allowed = _preflight_allows_export(
        snap_key if snap_key is not None else api_key,
        snap_base if snap_key is not None else endpoint,
        offline_once,
    )
    with _lock:
        if _handle is not None:
            raise RuntimeError("Traigent observability is already initialised")
        mode, _explicit = resolve_client_content_mode(content_mode)
        # Validate eagerly so a bad allowlist fails even in offline mode.
        ContentPolicy(mode, allowed_span_names)
        rate = _resolve_rate(sample_rate)
        # optimization_only workspaces refuse trace ingest: never build an exporter.
        offline = offline_once or not export_allowed
        if tracer_provider is not None and not hasattr(
            tracer_provider, "add_span_processor"
        ):
            raise TypeError(
                "tracer_provider must be an OpenTelemetry SDK TracerProvider "
                "(it needs add_span_processor)"
            )

        created = tracer_provider is None
        if created:
            provider = _init_provider(rate, service_name, environment, release)
        else:
            provider = tracer_provider

        if not offline and snap_key is None:
            # The snapshot held no key, so the gate validated none. Raise the usual
            # configuration error if there still is none; a key that appeared since
            # was never validated, so it is never sent (no exporter is built).
            _init_api_key(api_key)
            offline = True

        processor = exporter = None
        if not offline:
            processor, exporter = _build_exporting_processor(
                provider,
                snap_key,
                snap_base,
                endpoint,
                project,
                transport,
                mode,
                allowed_span_names,
                _ExportSettings(
                    max_batch_bytes=max_batch_bytes,
                    export_timeout_s=export_timeout_s,
                    max_queue_spans=max_queue_spans,
                    schedule_delay_s=schedule_delay_s,
                    max_batch_spans=max_batch_spans,
                    exit_flush=exit_flush,
                    exit_flush_timeout_s=exit_flush_timeout_s,
                    on_drop=on_drop,
                ),
            )
        if set_global:
            trace.set_tracer_provider(provider)
        handle = ObservabilityHandle(
            provider=provider,
            processor=processor,
            exporter=exporter,
            content_mode=mode,
            created_provider=created,
            allow_unverified_exporters=allow_unverified_exporters,
        )
        _handle = handle
        _last_handle = None
    _init_instrument(handle, instrument)
    return handle


def _installed_auto_names() -> list[str]:
    import importlib.util

    from traigent.observability.otel.instrument import INSTRUMENTORS

    found = []
    for name, (module, _cls, _extra) in INSTRUMENTORS.items():
        try:
            if importlib.util.find_spec(module) is not None:
                found.append(name)
        except (ImportError, ValueError):
            continue
    return found


def instrument(
    *specs: Any,
    allow_unverified_exporters: bool | None = None,
    adopt_unverifiable: bool = False,
) -> None:
    handle = _require_handle()
    handle.instrument(
        *specs,
        allow_unverified_exporters=allow_unverified_exporters,
        adopt_unverifiable=adopt_unverifiable,
    )


def flush(timeout: float = 5.0) -> FlushOutcome:
    handle = _handle
    return handle.flush(timeout) if handle else FlushOutcome(True, False, 0)


def shutdown() -> None:
    handle = _handle
    if handle is not None:
        handle.shutdown()


def stats() -> dict[str, Any]:
    handle = _handle or _last_handle
    return handle.stats() if handle else {"enabled": False}


def _require_handle() -> ObservabilityHandle:
    if _handle is None:
        raise RuntimeError("call traigent.observability.otel.init() first")
    return _handle


# ---------------------------------------------------------------------------
# observe
# ---------------------------------------------------------------------------

_MAX_CAPTURE_BYTES = C.MAX_RECORD_ATTR_BYTES


def _tracer() -> trace.Tracer:
    handle = _handle
    if handle is not None:
        return handle.tracer
    return trace.get_tracer(C.TRAIGENT_SCOPE_NAME)


def _serialise(value: Any) -> str:
    try:
        text = json.dumps(redact_sensitive_data(value), default=str)
    except Exception:
        text = str(type(value).__name__)
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_CAPTURE_BYTES:
        text = encoded[:_MAX_CAPTURE_BYTES].decode("utf-8", "ignore")
    return text


@dataclass(frozen=True)
class _Entry:
    """One live ``with``/``async with`` entry of an ``observe()`` object."""

    owner: Any
    span: Span
    mode: str
    scope: contextlib.ExitStack


# Live context-manager entries, PER CONTEXT (thread / asyncio task).  One
# module-level variable (never one per ``observe()`` call) holding an immutable
# tuple: concurrent users of one reused ``observe()`` object can neither pop
# each other's span nor each other's context tokens.
_ACTIVE: contextvars.ContextVar[tuple[_Entry, ...]] = contextvars.ContextVar(
    "traigent_otel_observe_entries", default=()
)


class _InContext:
    """Awaitable that drives ``coro`` with every step run inside ``ctx``.

    ``asyncio`` runs a task's steps in the TASK's context, so an async stream
    resumed from different tasks would otherwise see (and corrupt) a different
    context each time.  Stepping the awaited object by hand inside the stream's
    own context keeps one execution context per stream while the real future
    still goes up to the real event loop.
    """

    __slots__ = ("_ctx", "_coro")

    def __init__(self, ctx: contextvars.Context, coro: Any) -> None:
        self._ctx = ctx
        self._coro = coro

    def __await__(self):
        ctx, coro = self._ctx, self._coro
        send_value: Any = None
        error: BaseException | None = None
        try:
            while True:
                try:
                    if error is not None:
                        exc, error = error, None
                        yielded = ctx.run(coro.throw, exc)
                    else:
                        yielded = ctx.run(coro.send, send_value)
                except StopIteration as stop:
                    return stop.value
                try:
                    send_value = yield yielded
                except BaseException as exc:  # cancellation etc.: forward it
                    send_value, error = None, exc
        finally:
            ctx.run(coro.close)


class _Observe:
    """Decorator and (async) context manager producing one OTel span."""

    def __init__(
        self,
        name: str | None,
        *,
        as_type: str = "span",
        tool_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: Sequence[str] | None = None,
        prompt_reference: Mapping[str, Any] | None = None,
        redact_input: bool = False,
        redact_output: bool = False,
        content_mode: str | None = None,
    ) -> None:
        if as_type not in C.OBSERVATION_TYPES:
            raise ValueError(f"as_type must be one of {sorted(C.OBSERVATION_TYPES)}")
        self._name = name
        self._as_type = as_type
        self._tool_name = tool_name
        self._metadata = dict(metadata) if metadata else None
        self._session_id = session_id
        self._user_id = user_id
        self._tags = tags
        self._prompt_reference = prompt_reference
        self._redact_input = redact_input
        self._redact_output = redact_output
        self._override = validate_content_mode_override(content_mode)

    # -- mode -----------------------------------------------------------
    def _prepare(self) -> tuple[_CallerAttributes, str]:
        """Caller attributes + effective mode for ONE invocation.

        The mode (client mode, tightened by this call's override and by any
        enclosing ``observe``) is established here, BEFORE the span starts, so
        the span's own stamping, its at-source capture and every descendant use
        the same mode.  Nothing is entered: the caller activates the state only
        around the code that must see it.
        """
        handle = _handle
        base = handle.content_mode if handle else "metadata"
        state = merged_attributes(
            session_id=self._session_id,
            user_id=self._user_id,
            tags=self._tags,
            prompt_reference=self._prompt_reference,
            content_mode=self._override,
        )
        mode = (
            base
            if state.content_mode is None
            else most_restrictive_content_mode(base, state.content_mode)
        )
        return state, mode

    # -- span lifecycle ---------------------------------------------------
    def _stamp_input(self, span: Span, mode: str, args: tuple, kwargs: dict) -> None:
        if mode == "record":
            if self._redact_input:
                span.set_attribute(C.ATTR_INPUT, C.REDACTED_PLACEHOLDER)
            elif args or kwargs:
                span.set_attribute(
                    C.ATTR_INPUT, _serialise({"args": args, "kwargs": kwargs})
                )
        elif mode == "redacted":
            span.set_attribute(C.ATTR_INPUT, C.REDACTED_PLACEHOLDER)

    def _start(
        self,
        name: str,
        args: tuple,
        kwargs: dict,
        state: _CallerAttributes,
        mode: str,
    ) -> Span:
        handle = _handle
        # Start inside the state so this span itself is stamped by the
        # processor's on_start, not only its children.
        with activate(state):
            span = _tracer().start_span(name, kind=SpanKind.INTERNAL)
        span.set_attribute(C.ATTR_OBSERVATION_TYPE, self._as_type)
        if self._tool_name:
            span.set_attribute("gen_ai.tool.name", self._tool_name)
        if handle is not None and mode != handle.content_mode:
            span.set_attribute(C.CONTENT_MODE_ATTRIBUTE, mode)
        _Observe._stamp_input(self, span, mode, args, kwargs)
        if self._metadata and mode != "metadata":
            for key, value in self._metadata.items():
                if isinstance(value, (str, bool, int, float)):
                    span.set_attribute(
                        f"{C.CONTENT_METADATA_PREFIX}{key}",
                        value if mode == "record" else C.REDACTED_PLACEHOLDER,
                    )
        return span

    def _finish(
        self,
        span: Span,
        mode: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
        has_result: bool = False,
    ) -> None:
        try:
            if has_result and mode != "metadata":
                if mode == "record" and not self._redact_output:
                    span.set_attribute(C.ATTR_OUTPUT, _serialise(result))
                else:
                    span.set_attribute(C.ATTR_OUTPUT, C.REDACTED_PLACEHOLDER)
            if error is not None:
                etype = type(error).__name__
                span.set_attribute("error.type", etype)
                event_attrs: dict[str, Any] = {"exception.type": etype}
                description = None
                if mode == "record":
                    event_attrs["exception.message"] = str(error)[:1024]
                    description = str(error)[:1024]
                span.add_event("exception", event_attrs)
                span.set_status(Status(StatusCode.ERROR, description))
        finally:
            span.end()

    # -- context manager --------------------------------------------------
    def __enter__(self) -> Span:
        state, mode = self._prepare()
        span = self._start(self._name or "observe", (), {}, state, mode)
        scope = contextlib.ExitStack()
        try:
            scope.enter_context(activate(state))
            scope.enter_context(
                use_span(
                    span,
                    end_on_exit=False,
                    record_exception=False,
                    set_status_on_exception=False,
                )
            )
        except BaseException:
            scope.close()
            span.end()
            raise
        _ACTIVE.set((*_ACTIVE.get(), _Entry(self, span, mode, scope)))
        return span

    def __exit__(self, exc_type, exc, tb) -> Literal[False]:
        entries = _ACTIVE.get()
        index = next(
            (i for i in range(len(entries) - 1, -1, -1) if entries[i].owner is self),
            None,
        )
        if index is None:
            raise RuntimeError(
                "observe() was not entered in this thread/task; enter and exit "
                "it in the same context"
            )
        entry = entries[index]
        _ACTIVE.set(entries[:index] + entries[index + 1 :])
        try:
            entry.scope.close()
        finally:
            self._finish(
                entry.span,
                entry.mode,
                error=exc if isinstance(exc, BaseException) else None,
            )
        return False

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> Literal[False]:
        return self.__exit__(exc_type, exc, tb)

    # -- decorator ----------------------------------------------------------
    @staticmethod
    def _step_scope(state: _CallerAttributes, span: Span) -> contextlib.ExitStack:
        """Context for ONE resume of a stream: entered and left within it."""
        stack = contextlib.ExitStack()
        stack.enter_context(activate(state))
        stack.enter_context(
            use_span(
                span,
                end_on_exit=False,
                record_exception=False,
                set_status_on_exception=False,
            )
        )
        return stack

    @staticmethod
    def _open_stream(
        run: _Observe, name: str, args: tuple, kwargs: dict
    ) -> tuple[contextvars.Context, str, Span]:
        """Start the stream's span and its PRIVATE execution context.

        Every resume, throw and close of the wrapped generator runs inside
        this one context (``Context.run``), so scopes the generator opens
        itself survive its yields, its cleanup sees the stream's mode,
        identity and parent rather than the closing caller's, and nothing
        leaks into the consumer between resumes.
        """
        ctx = contextvars.copy_context()

        def begin() -> tuple[str, Span]:
            state, mode = run._prepare()
            span = run._start(name, args, kwargs, state, mode)
            set_current(state)
            otel_context.attach(trace.set_span_in_context(span))
            return mode, span

        mode, span = ctx.run(begin)
        return ctx, mode, span

    @staticmethod
    async def _resume_agen(
        ctx: contextvars.Context,
        agen: Any,
        value: Any,
        error: BaseException | None,
        run: _Observe,
        span: Span,
        mode: str,
    ) -> tuple[bool, Any]:
        try:
            if error is not None:
                return False, await _InContext(ctx, agen.athrow(error))
            return False, await _InContext(ctx, agen.asend(value))
        except StopAsyncIteration:
            run._finish(span, mode)
            return True, None

    @staticmethod
    def _resume_gen(
        ctx: contextvars.Context,
        gen: Any,
        value: Any,
        error: BaseException | None,
        run: _Observe,
        span: Span,
        mode: str,
    ) -> tuple[bool, Any]:
        try:
            if error is not None:
                return False, ctx.run(gen.throw, error)
            return False, ctx.run(gen.send, value)
        except StopIteration as stop:
            run._finish(span, mode, result=stop.value, has_result=True)
            return True, stop.value

    @staticmethod
    def _finish_stream(
        run: _Observe, span: Span | None, mode: str, error: BaseException | None = None
    ) -> None:
        if span is not None:
            if error is None:
                run._finish(span, mode)
            else:
                run._finish(span, mode, error=error)

    def _wrap_agen(self, func: Callable[..., Any], name: str) -> Callable[..., Any]:
        run = self

        @functools.wraps(func)
        async def agen_wrapper(*args: Any, **kwargs: Any):
            ctx, mode, started = _Observe._open_stream(run, name, args, kwargs)
            span: Span | None = started
            agen = func(*args, **kwargs)
            to_send: Any = None
            to_throw: BaseException | None = None
            try:
                while True:
                    exc, to_throw = to_throw, None
                    done, item = await _Observe._resume_agen(
                        ctx, agen, to_send, exc, run, started, mode
                    )
                    if done:
                        span = None
                        return
                    try:
                        to_send = yield item
                    except GeneratorExit:
                        await _InContext(ctx, agen.aclose())
                        raise
                    except BaseException as exc:  # thrown into the wrapper
                        to_throw, to_send = exc, None
            except GeneratorExit:
                raise
            except BaseException as exc:
                _Observe._finish_stream(run, span, mode, exc)
                span = None
                raise
            finally:
                _Observe._finish_stream(run, span, mode)

        return agen_wrapper

    def _wrap_gen(self, func: Callable[..., Any], name: str) -> Callable[..., Any]:
        run = self

        @functools.wraps(func)
        def gen_wrapper(*args: Any, **kwargs: Any):
            ctx, mode, started = _Observe._open_stream(run, name, args, kwargs)
            span: Span | None = started
            gen = func(*args, **kwargs)
            to_send: Any = None
            to_throw: BaseException | None = None
            try:
                while True:
                    exc, to_throw = to_throw, None
                    done, item = _Observe._resume_gen(
                        ctx, gen, to_send, exc, run, started, mode
                    )
                    if done:
                        span = None
                        return item
                    try:
                        to_send = yield item
                    except GeneratorExit:
                        ctx.run(gen.close)
                        raise
                    except BaseException as exc:
                        to_throw, to_send = exc, None
            except GeneratorExit:
                raise
            except BaseException as exc:
                _Observe._finish_stream(run, span, mode, exc)
                span = None
                raise
            finally:
                _Observe._finish_stream(run, span, mode)

        return gen_wrapper

    def _wrap_async(self, func: Callable[..., Any], name: str) -> Callable[..., Any]:
        run = self

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any):
            state, mode = run._prepare()
            span = run._start(name, args, kwargs, state, mode)
            try:
                with _Observe._step_scope(state, span):
                    result = await func(*args, **kwargs)
            except BaseException as exc:
                run._finish(span, mode, error=exc)
                raise
            run._finish(span, mode, result=result, has_result=True)
            return result

        return async_wrapper

    def _wrap_sync(self, func: Callable[..., Any], name: str) -> Callable[..., Any]:
        run = self

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any):
            state, mode = run._prepare()
            span = run._start(name, args, kwargs, state, mode)
            try:
                with _Observe._step_scope(state, span):
                    result = func(*args, **kwargs)
            except BaseException as exc:
                run._finish(span, mode, error=exc)
                raise
            run._finish(span, mode, result=result, has_result=True)
            return result

        return wrapper

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        name: str = self._name or str(getattr(func, "__name__", "observe"))
        if inspect.isasyncgenfunction(func):
            return _Observe._wrap_agen(self, func, name)
        if inspect.isgeneratorfunction(func):
            return _Observe._wrap_gen(self, func, name)
        if inspect.iscoroutinefunction(func):
            return _Observe._wrap_async(self, func, name)
        return _Observe._wrap_sync(self, func, name)


def observe(name: Any = None, **options: Any) -> Any:
    """Decorator / context manager creating one span (sync, async, generators).

    Content: by default (``metadata``) inputs and outputs are NOT placed on the
    span at all.  ``content_mode`` may only tighten the client's mode.  In
    ``record`` mode the SDK sends the captured content, and the backend may
    retain it as sent, depending on project storage settings (see docs).

    ``name`` is NOT a content channel: outside ``record`` mode a name that is not
    identifier-shaped (letters, digits and ``_ . - / :``, at most 80 characters)
    is replaced by the observation type and counted as a dropped attribute.
    Never put user text in a span name.
    """
    if callable(name):
        return _Observe(None)(name)
    return _Observe(name, **options)
