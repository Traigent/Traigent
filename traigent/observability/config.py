"""Configuration for the Traigent observability client."""

from __future__ import annotations

import copy
import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from traigent.cloud.url_security import validate_cloud_base_url
from traigent.config.backend_config import BackendConfig, EndpointNotConfiguredError
from traigent.config.project import (
    read_optional_project_env,
    require_project_id,
    scope_api_path,
)
from traigent.config.tenant import TENANT_ENV_VAR, TENANT_HEADER_NAME, read_optional_env
from traigent.identity.workload import resolve_environment
from traigent.utils.env_config import is_backend_offline, is_truthy
from traigent.utils.numeric_checks import require_finite_number

MAX_BATCH_SIZE = 10_000
MAX_QUEUE_SIZE = 1_000_000
MAX_BATCH_BYTES = 10 * 1024 * 1024
MAX_BUFFER_AGE_SECONDS = 3600.0
MAX_TIMEOUT_SECONDS = 600.0
# Backend ingest contract (POST .../observability/ingest): one request may carry
# at most this many traces (422 above it) and this many observations, nested
# children included (413 above it). The transport cuts every request to fit,
# whatever ``batch_size`` is (#2600).
INGEST_MAX_TRACES_PER_REQUEST = 100
INGEST_MAX_OBSERVATIONS_PER_REQUEST = 1000
OBSERVABILITY_CONTENT_MODES = frozenset({"metadata", "redacted", "record"})

_EXECUTION_CONTEXT_ENV_VARS = {
    "agent_id": "TRAIGENT_AGENT_ID",
    "agent_version": "TRAIGENT_AGENT_VERSION",
    "release_id": "TRAIGENT_RELEASE_ID",
    "deployment_id": "TRAIGENT_DEPLOYMENT_ID",
    "code_revision": "TRAIGENT_CODE_REVISION",
    "configuration_id": "TRAIGENT_CONFIGURATION_ID",
    "configuration_version": "TRAIGENT_CONFIGURATION_VERSION",
    "prompt_id": "TRAIGENT_PROMPT_ID",
    "prompt_version": "TRAIGENT_PROMPT_VERSION",
    "toolset_id": "TRAIGENT_TOOLSET_ID",
    "toolset_version": "TRAIGENT_TOOLSET_VERSION",
    "evaluator_id": "TRAIGENT_EVALUATOR_ID",
    "evaluator_version": "TRAIGENT_EVALUATOR_VERSION",
    "dataset_id": "TRAIGENT_DATASET_ID",
    "dataset_version": "TRAIGENT_DATASET_VERSION",
    "experiment_run_id": "TRAIGENT_EXPERIMENT_RUN_ID",
    "configuration_run_id": "TRAIGENT_CONFIGURATION_RUN_ID",
    "optimization_run_id": "TRAIGENT_OPTIMIZATION_RUN_ID",
    "intervention_id": "TRAIGENT_INTERVENTION_ID",
}


def nonblank_credential(value: str | None) -> bool:
    """A credential value counts only when it carries non-whitespace content.

    Used by both header construction and the missing-credential guard so a
    whitespace-only api_key/jwt can neither authenticate a request nor
    overwrite working auth supplied via ``extra_headers``.
    """
    return bool(value and value.strip())


def _read_observability_offline_mode() -> bool:
    return is_backend_offline() or is_truthy(os.getenv("TRAIGENT_DISABLE_TELEMETRY"))


# Every environment variable that `_read_observability_offline_mode` honours
# (the first two via `is_backend_offline`), in the order they are reported.
_OFFLINE_MODE_ENV_VARS = (
    "TRAIGENT_OFFLINE_MODE",
    "TRAIGENT_OFFLINE",
    "TRAIGENT_DISABLE_TELEMETRY",
)


# Sentinel for "the default factory could not resolve an endpoint" (strict
# self-hosted mode with none configured). Never a valid URL.
_ENDPOINT_UNRESOLVED = "\x00endpoint-unresolved"


def _default_backend_origin() -> str:
    """Resolve the backend origin, deferring the strict-mode failure.

    ``ObservabilityConfig`` must construct with ``offline_mode=True`` and no
    endpoint; ``__post_init__`` raises the endpoint error when it is needed.
    """
    try:
        return BackendConfig.get_backend_url()
    except EndpointNotConfiguredError:
        return _ENDPOINT_UNRESOLVED


def describe_offline_mode_cause() -> str:
    """Name what put observability into offline mode, for user-facing messages.

    Reports each offline environment variable that is currently truthy, so a
    message never blames a variable the user did not set (#2603). When none
    is set, offline mode came from ``ObservabilityConfig(offline_mode=True)``.
    """
    causes = [
        f"{name}={value.strip()}"
        for name in _OFFLINE_MODE_ENV_VARS
        if (value := os.environ.get(name)) and is_truthy(value)
    ]
    if causes:
        return " and ".join(causes)
    return "ObservabilityConfig.offline_mode=True"


_CONTENT_MODE_RANK: dict[str, int] = {"metadata": 0, "redacted": 1, "record": 2}

# Dataclass field sentinel: distinguishes "the constructor's `content_mode`
# argument was not passed" (fall back to env/legacy-env resolution) from an
# explicit value, including an explicit "" (which must raise -- see
# `_validate_content_mode_value`). Kept as a real member of the field's `str`
# type (rather than `None`) so the field stays typed `str` for every
# downstream reader of `ObservabilityConfig.content_mode`.
_CONTENT_MODE_UNSET = "__unset__"


def most_restrictive_content_mode(*modes: str) -> str:
    """Return the most restrictive of one or more ALREADY-VALID content modes.

    Restrictiveness order (most to least): `metadata` > `redacted` > `record`
    (see `_CONTENT_MODE_RANK`). Callers must validate each mode first --
    this raises `KeyError` on anything outside `OBSERVABILITY_CONTENT_MODES`.
    """
    return min(modes, key=lambda mode: _CONTENT_MODE_RANK[mode])


def _validate_content_mode_value(value: str, *, source: str) -> str:
    """Normalize and validate a single candidate content-mode value.

    Raises `ValueError` for anything outside `OBSERVABILITY_CONTENT_MODES`,
    including the empty string -- an invalid/blank value must never be
    silently treated as "not set".
    """
    normalized = value.strip().lower()
    if normalized not in OBSERVABILITY_CONTENT_MODES:
        allowed = ", ".join(sorted(OBSERVABILITY_CONTENT_MODES))
        raise ValueError(f"{source} must be one of: {allowed}")
    return normalized


def validate_content_mode_override(content_mode: str | None) -> str | None:
    """Validate (without resolving against any default) a per-call/decorator override.

    Returns the normalized mode, or `None` when `content_mode` is `None`
    ("no override supplied"). Raises `ValueError` for an invalid value,
    including `""`. Callers that mutate other state on entry (e.g.
    `ObserveContext` setting context variables) MUST call this first, before
    any such mutation, so an invalid override never leaves partial state
    behind (M2).
    """
    if content_mode is None:
        return None
    return _validate_content_mode_value(content_mode, source="content_mode")


# B6 (addendum R3, A1 completion): the legacy boolean env var accepts ONLY
# these exact (case-insensitive) spellings -- never the broader `is_truthy`
# vocabulary ("yes"/"on"/anything-unrecognised-silently-means-false). Same
# accepted spellings as the TS SDK's legacy env/runtime-option validation.
_LEGACY_BOOLEAN_SPELLINGS: dict[str, bool] = {
    "true": True,
    "false": False,
    "1": True,
    "0": False,
}


def _parse_legacy_boolean_env(raw: str, *, source: str) -> bool:
    """Strictly parse a legacy boolean env var (B6).

    Accepts only "true"/"false"/"1"/"0", case-insensitive. Empty string or
    any other spelling ("yes", "TRUE ", "banana", ...) raises a clear
    configuration error immediately -- before `resolve_client_content_mode`
    returns and before `ObservabilityConfig.__post_init__` assigns
    `content_mode`/`content_mode_explicit`, so an invalid legacy value never
    silently resolves to a default and never leaves partial config state
    behind (M2: "never silently default").
    """
    normalized = raw.strip().lower()
    if normalized not in _LEGACY_BOOLEAN_SPELLINGS:
        raise ValueError(
            f"{source} must be one of: true, false, 1, 0 (case-insensitive); "
            f"got {raw!r}"
        )
    return _LEGACY_BOOLEAN_SPELLINGS[normalized]


_LEGACY_CAPTURE_ENV = "TRAIGENT_OBSERVABILITY_CAPTURE_CONTENT"
# JS SDK spelling of the same deprecated setting, with the opposite sense
# (true = restrict). Honoured here so one setting means the same in both SDKs.
_LEGACY_PRIVACY_MODE_ENV = "TRAIGENT_OBSERVABILITY_PRIVACY_MODE"

_logger = logging.getLogger(__name__)
_legacy_warned: set[tuple[str, ...]] = set()


def _warn_legacy_once(names: tuple[str, ...], disagree: bool) -> None:
    """One deprecation WARNING per distinct set of variable names (never values)."""
    key = (*names, "disagree" if disagree else "")
    if key in _legacy_warned:
        return
    _legacy_warned.add(key)
    joined = ", ".join(names)
    if disagree:
        _logger.warning(
            "Deprecated environment variables %s disagree about content "
            "capture; content capture is OFF (metadata). Use "
            "TRAIGENT_OBSERVABILITY_CONTENT instead.",
            joined,
        )
    else:
        _logger.warning(
            "Deprecated environment variable(s) %s in use; use "
            "TRAIGENT_OBSERVABILITY_CONTENT instead.",
            joined,
        )


def _legacy_capture_content_mode() -> str | None:
    """Legacy content-capture boolean env vars, both spellings.

    `TRAIGENT_OBSERVABILITY_CAPTURE_CONTENT`: `true` -> `record`, `false` ->
    `metadata`. `TRAIGENT_OBSERVABILITY_PRIVACY_MODE` (the JS SDK's name,
    inverse sense): `true` -> `metadata`, `false` -> no opinion. When both are
    set and disagree about capturing content, the result is `metadata`
    (capture off). Returns `None` when neither is set. An explicitly-set but
    unrecognised value (including `""`) raises -- see
    `_parse_legacy_boolean_env` (B6). Values are never logged.
    """
    names: list[str] = []
    capture_mode: str | None = None
    privacy_mode: str | None = None
    raw = os.getenv(_LEGACY_CAPTURE_ENV)
    if raw is not None:
        names.append(_LEGACY_CAPTURE_ENV)
        capture_mode = (
            "record"
            if _parse_legacy_boolean_env(raw, source=_LEGACY_CAPTURE_ENV)
            else "metadata"
        )
    raw_privacy = os.getenv(_LEGACY_PRIVACY_MODE_ENV)
    if raw_privacy is not None:
        names.append(_LEGACY_PRIVACY_MODE_ENV)
        if _parse_legacy_boolean_env(raw_privacy, source=_LEGACY_PRIVACY_MODE_ENV):
            privacy_mode = "metadata"
    if raw_privacy is not None:
        # privacy_mode "false" means "capture allowed" in the JS sense, which
        # contradicts a capture-off CAPTURE_CONTENT=false; "true" contradicts
        # CAPTURE_CONTENT=true. Either way the safer result wins below.
        disagree = capture_mode is not None and (
            (capture_mode == "record") == (privacy_mode == "metadata")
        )
        _warn_legacy_once(tuple(names), disagree)
        if disagree or privacy_mode == "metadata":
            return "metadata"
    return capture_mode


def resolve_client_content_mode(constructor_value: str | None) -> tuple[str, bool]:
    """Most-restrictive resolution of the CLIENT-LEVEL `content_mode` (M2).

    Sources, all optional: the constructor's explicit `content_mode` value,
    env `TRAIGENT_OBSERVABILITY_CONTENT`, and the legacy
    `TRAIGENT_OBSERVABILITY_CAPTURE_CONTENT` boolean env var. Each
    explicitly-set source is validated independently -- an invalid/empty
    value raises immediately, before any other source is even consulted --
    and the MOST RESTRICTIVE of all explicitly-set values wins (`metadata` >
    `redacted` > `record`), so an explicit privacy-on setting anywhere never
    loses to a `record` setting from another source. `metadata` is the
    result when nothing is explicitly set.

    Returns `(resolved_mode, explicitly_set)`; `explicitly_set` is `False`
    only when every source was absent, letting the caller distinguish "the
    client has no configured privacy policy" (a per-call override may pick
    any mode -- the normal opt-in path) from "the client explicitly resolved
    to metadata" (a per-call override may only tighten it further, never
    loosen it -- see `ObservabilityClient._resolve_content_mode`).
    """
    candidates: list[str] = []
    if constructor_value is not None:
        candidates.append(
            _validate_content_mode_value(constructor_value, source="content_mode")
        )
    raw_env = os.getenv("TRAIGENT_OBSERVABILITY_CONTENT")
    if raw_env is not None:
        candidates.append(
            _validate_content_mode_value(
                raw_env, source="TRAIGENT_OBSERVABILITY_CONTENT"
            )
        )
    legacy = _legacy_capture_content_mode()
    if legacy is not None:
        candidates.append(legacy)

    if not candidates:
        return "metadata", False
    return most_restrictive_content_mode(*candidates), True


def redacted_content_marker() -> dict[str, bool]:
    """Placeholder emitted in place of withheld content."""
    return {"redacted": True}


def apply_content_mode(payload: Any, mode: str, *, force_redact: bool = False) -> Any:
    """Apply the observability `content_mode` policy to a SUPPLIED content payload.

    This is the single point every entry point funnels through: direct calls
    to `ObservabilityClient.start_trace` / `record_observation` / `end_trace`,
    the `observe` decorator/context manager, buffered flush, and retry. Buffered
    flush and retry re-send the payload already gated at intake (the DTO
    snapshot stored on the trace/observation), so they never see raw content
    and cannot bypass this gate. Direct callers of the client methods are
    gated here exactly like the decorator path, closing the "decorator-only
    enforcement" gap.

    `force_redact` lets a caller (e.g. `redact_input=True` on `observe`)
    always emit the redaction placeholder regardless of the active mode.

    Callers must only invoke this when a field was actually SUPPLIED (see the
    `NOT_SUPPLIED` sentinel below) -- unlike an earlier version of this
    function, `payload is None` is no longer special-cased here. A genuinely
    supplied `None` (e.g. a decorated function that legitimately returns
    `None`) is content like any other value: `metadata` omits it, `record`
    sends it (as `null`), and `redacted` still emits the placeholder so the
    field's presence stays structurally meaningful. Treating "not supplied"
    and "supplied `None`" as identical here (as the previous implementation
    did) is exactly the bug this fixes: `record_observation`'s merge could
    not distinguish "this call didn't touch the field" from "this call
    supplied content the active mode forbids", so a later metadata-mode
    update silently kept content an earlier record-mode call had recorded.

    `record` mode returns a DEEP COPY of `payload`, never the caller's own
    object by reference. Gating runs synchronously inside
    `start_trace`/`record_observation`/`end_trace`, but the gated value is
    then stored on a long-lived DTO (`ObservabilityClient._trace_states`)
    that a LATER `flush()`/`close()`/update re-serializes from scratch --
    returning the same reference would let the caller mutate their own dict
    after the call returns and have that mutation silently reach a snapshot
    built afterward (M4's "mutation after enqueue must not leak", which
    covers not just the transport's retry buffer but any later
    re-derivation of the stored DTO). M8 (fail closed): if the deep copy
    itself raises (a caller-supplied payload can hold an uncopyable object,
    e.g. a lock or open file handle), withhold rather than raise or fall
    back to the live reference.
    """
    if force_redact or mode == "redacted":
        return redacted_content_marker()
    if mode == "record":
        try:
            return copy.deepcopy(payload)
        except Exception:
            return None
    return None


def apply_content_mode_to_text(
    text: str | None, mode: str, *, force_redact: bool = False
) -> str | None:
    """Apply the same policy to a free-form text field (e.g. an exception message).

    Returns `None` in metadata mode so the caller omits the field entirely
    rather than shipping a null placeholder. Unlike `apply_content_mode`,
    `text is None` IS still special-cased here: every call site passes a
    real, already-supplied string or `None` meaning "there is no such text
    at all" (e.g. no exception was raised, no comment was given) in a single
    one-shot call with no update/merge semantics, so there is no
    NOT_SUPPLIED-vs-supplied distinction to preserve.
    """
    if text is None:
        return None
    if force_redact or mode == "redacted":
        return "[REDACTED]"
    if mode == "record":
        return text
    return None


def wire_value_for_tightened_update(
    gated_value: Any, *, effective_content_mode: str, existing_value: Any
) -> Any:
    """M4/A2 ingest-contract fix (parity note from the TS worker, traigent-js
    commit cf2b700da): the backend's `apply_updates` SKIPS an omitted/`None`
    field on an update and KEEPS whatever content it already has stored --
    so a field that merely OMITS (`None`) on this call does not clear
    content a PRIOR call already shipped to the backend for this same field;
    the backend just keeps its stored value.

    On an UPDATE where gating produced `None` AND there IS a prior value
    (`existing_value is not None` -- either real content from an earlier
    `record`/`redacted` call, or an earlier placeholder), send the explicit
    `{"redacted": true}` placeholder instead of `None`, so the backend
    actually overwrites its stored value. A genuine FIRST WRITE (no prior
    value at all) still omits cleanly -- `M1` says metadata omits, and there
    is nothing stored server-side yet to leak; A2 confirms this is
    acceptable for Python ("EXPLICIT_NULL with no prior content -> omit").

    ADDENDUM R2 A2 widens this beyond `metadata`-mode withholding:
    `gated_value is None` also happens in `record` mode when the CALLER's
    own supplied value was an explicit `None` (a genuine "clear this field"
    request, not a mode withholding it) -- the ingest contract cannot tell
    those two `None`s apart either, so an explicit-null clear over prior
    content must ALSO force the placeholder, in every mode, or the clear
    request silently no-ops server-side. `effective_content_mode` is kept as
    a parameter for caller-side logging/documentation clarity even though
    this function itself no longer branches on it -- every mode that can
    reach `gated_value is None` (`metadata` withholding, or `record`/
    `redacted` with a supplied-`None` payload) is handled identically by the
    `existing_value is not None` check alone. `redacted` mode itself never
    reaches this function with a `None` `gated_value` for a SUPPLIED
    payload (it always returns the marker already), but a `redacted`-mode
    caller supplying `None` still lands here with the marker from
    `apply_content_mode` -- never `None` -- so it is unaffected.
    """
    del effective_content_mode
    if gated_value is not None:
        return gated_value
    if existing_value is not None:
        return redacted_content_marker()
    return gated_value


class _NotSupplied:
    """Sentinel type for `NOT_SUPPLIED` (see below)."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return "NOT_SUPPLIED"


NOT_SUPPLIED: Any = _NotSupplied()
"""Default value for content-bearing keyword arguments that also support partial
updates (`ObservabilityClient.record_observation` / `end_trace`).

Distinguishes three states (M4): the argument was not passed at all (this
sentinel; the field is left exactly as previously recorded), the argument was
passed as an explicit `None` (real content that happens to be `None`, or an
explicit "clear this field" -- both are content states subject to
`content_mode` gating, not "leave unchanged"), and, after gating, the
`content_mode`-forbidden ("withheld") result. Using plain `None` as the
default (as this SDK originally did) conflated the first two states: a
caller that never touched a field and a caller supplying content the active
mode forbids both produced `None`, so an update could not tell "leave
existing content alone" apart from "the current mode just withheld the
content I actually sent" -- silently letting an earlier, less restrictive
call's content survive a later, more restrictive one.
"""


def _read_default_execution_context() -> dict[str, str | None]:
    """Read only explicit Traigent lineage identifiers from the environment."""
    context: dict[str, str | None] = {}
    for field_name, environment_name in _EXECUTION_CONTEXT_ENV_VARS.items():
        raw_value = os.getenv(environment_name)
        if raw_value is not None and raw_value.strip():
            context[field_name] = raw_value.strip()
    if "release_id" not in context:
        release = os.getenv("TRAIGENT_RELEASE")
        if release is not None and release.strip():
            context["release_id"] = release.strip()
    return context


def _require_positive_up_to(
    name: str, value: float, maximum: float, *, integer: bool = False
) -> None:
    """Reject ``value`` unless it is greater than 0 and at most ``maximum``."""
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    if math.isnan(value):
        raise ValueError(f"{name} must be a finite number")
    if value > maximum:
        raise ValueError(f"{name} must be less than or equal to {maximum}")
    # After the bounds, so the characterised messages for NaN/inf/<=0 hold.
    # bool is an int subclass, so True would otherwise pass as 1 (float fields too).
    require_finite_number(name, value, integer=integer)


@dataclass
class ObservabilityConfig:
    """Configuration for SDK-side observability delivery.

    ``project_id`` defaults to ``TRAIGENT_PROJECT_ID``. With neither, the client
    asks the backend which project the API key belongs to; a key that is not
    tied to one project needs ``project_id``.

    ``batch_size`` is how many buffered traces trigger a background flush.
    Each ingest request still carries at most
    :data:`INGEST_MAX_TRACES_PER_REQUEST` traces and
    :data:`INGEST_MAX_OBSERVATIONS_PER_REQUEST` observations (the backend's
    limits), so a larger flush is sent as several requests. A single trace with
    more observations than that cannot be accepted by the backend and is
    dropped locally with reason ``too_many_observations``. ``max_batch_bytes``
    should stay at or below the backend's ingest body limit (5 MiB unless the
    deployment changed it); a request above that limit is rejected with 413.

    ``health_callback`` receives batch-level local-drop and warning snapshots
    after internal transport locks are released. It may run on background
    threads, and exceptions raised by the callback are swallowed.

    ``request_timeout`` is the floor for one ingest request's time limit. The
    effective limit is ``max(request_timeout, per_trace_timeout * traces in the
    request)``, so a full 100-trace upload against a backend that spends tens of
    milliseconds per trace does not time out; an explicit ``request_timeout``
    larger than the scaled value is kept. Set ``per_trace_timeout=0`` to use
    ``request_timeout`` unscaled.

    At interpreter exit (``enable_atexit_flush``) the client flushes for up to
    ``flush_timeout`` seconds. If traces are still undelivered it writes one
    line to stderr with the count (``FlushResult.items_pending`` is the same
    count programmatically); set ``warn_on_undelivered_at_exit=False`` to
    silence it. Call ``flush()`` before exit or raise ``flush_timeout`` to
    deliver more.
    """

    backend_origin: str = field(default_factory=_default_backend_origin)
    api_key: str | None = field(default_factory=BackendConfig.get_api_key, repr=False)
    jwt_token: str | None = field(
        default_factory=lambda: os.getenv("TRAIGENT_JWT_TOKEN"), repr=False
    )
    tenant_id: str | None = field(
        default_factory=lambda: read_optional_env(TENANT_ENV_VAR)
    )
    project_id: str | None = field(default_factory=read_optional_project_env)
    api_path: str = "/api/v1beta/observability"
    batch_size: int = 100
    max_buffer_age: float = 5.0
    max_queue_size: int = 10_000
    max_batch_bytes: int = 4 * 1024 * 1024
    flush_timeout: float = 30.0
    request_timeout: float = 10.0
    enable_atexit_flush: bool = True
    offline_mode: bool = field(default_factory=_read_observability_offline_mode)
    content_mode: str = _CONTENT_MODE_UNSET
    # Set in `__post_init__`; not a constructor argument. True iff the
    # resolved `content_mode` came from an explicitly-set source (constructor
    # value, env, or legacy env) rather than the bare "nothing set" default --
    # see `resolve_client_content_mode` and
    # `ObservabilityClient._resolve_content_mode`.
    content_mode_explicit: bool = field(default=False, init=False, repr=False)
    health_callback: Callable[[str, dict[str, Any]], None] | None = None
    # Resolved in ``__post_init__`` (explicit > TRAIGENT_ENVIRONMENT > OTel >
    # ENVIRONMENT > legacy TRAIGENT_ENV > "default"); never None afterwards.
    default_environment: str | None = None
    default_release: str | None = field(
        default_factory=lambda: os.getenv("TRAIGENT_RELEASE")
    )
    default_execution_context: dict[str, str | None] = field(
        default_factory=_read_default_execution_context
    )
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)
    # Appended last so existing positional construction keeps its meaning.
    per_trace_timeout: float = 0.2
    warn_on_undelivered_at_exit: bool = True

    def __post_init__(self) -> None:
        if self.backend_origin == _ENDPOINT_UNRESOLVED:
            if not self.offline_mode:
                # Not offline and no endpoint configured: raise the real error
                # (EndpointNotConfiguredError in strict-endpoint mode).
                self.backend_origin = BackendConfig.get_backend_url()
            else:
                # Offline never sends anything, so no endpoint is needed.
                self.backend_origin = ""
        if self.backend_origin or not self.offline_mode:
            self.backend_origin = validate_cloud_base_url(
                self.backend_origin,
                purpose="observability backend",
            )
        self.default_environment = resolve_environment(
            self.default_environment
        ).environment
        self.tenant_id = (
            self.tenant_id.strip() or None if self.tenant_id is not None else None
        )
        self.project_id = (
            self.project_id.strip() or None if self.project_id is not None else None
        )
        _require_positive_up_to(
            "batch_size", self.batch_size, MAX_BATCH_SIZE, integer=True
        )
        _require_positive_up_to(
            "max_buffer_age", self.max_buffer_age, MAX_BUFFER_AGE_SECONDS
        )
        _require_positive_up_to(
            "max_queue_size", self.max_queue_size, MAX_QUEUE_SIZE, integer=True
        )
        _require_positive_up_to(
            "max_batch_bytes", self.max_batch_bytes, MAX_BATCH_BYTES, integer=True
        )
        _require_positive_up_to(
            "flush_timeout", self.flush_timeout, MAX_TIMEOUT_SECONDS
        )
        _require_positive_up_to(
            "request_timeout", self.request_timeout, MAX_TIMEOUT_SECONDS
        )
        if isinstance(self.per_trace_timeout, bool):
            raise TypeError("per_trace_timeout must be a number")
        if not math.isfinite(self.per_trace_timeout):
            raise ValueError("per_trace_timeout must be a finite number")
        if self.per_trace_timeout < 0:
            raise ValueError("per_trace_timeout must be greater than or equal to 0")
        constructor_content_mode = (
            None if self.content_mode == _CONTENT_MODE_UNSET else self.content_mode
        )
        self.content_mode, self.content_mode_explicit = resolve_client_content_mode(
            constructor_content_mode
        )

    def effective_request_timeout(self, trace_count: int = 0) -> float:
        """Time limit for one ingest request carrying ``trace_count`` traces."""
        scaled = self.per_trace_timeout * max(0, trace_count)
        return min(max(self.request_timeout, scaled), MAX_TIMEOUT_SECONDS)

    @property
    def project_api_path(self) -> str:
        """Project-scoped observability root; raises ``ProjectRequiredError`` with none."""
        project_id = require_project_id(
            self.project_id, purpose="Observability request"
        )
        return scope_api_path(self.api_path, project_id)

    @property
    def ingest_url(self) -> str:
        return f"{self.backend_origin}{self.project_api_path}/ingest"

    def build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "traigent-observability/0.1",
            **self.extra_headers,
        }
        # Blank explicit credentials are treated as absent so they can never
        # overwrite working auth supplied through extra_headers.
        if self.api_key is not None and nonblank_credential(self.api_key):
            headers["X-API-Key"] = self.api_key
        if nonblank_credential(self.jwt_token):
            headers["Authorization"] = f"Bearer {self.jwt_token}"
        if self.tenant_id:
            headers[TENANT_HEADER_NAME] = self.tenant_id
        return headers
