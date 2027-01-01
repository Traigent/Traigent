"""Enhanced Traigent Cloud Client with Backend Integration (Refactored).

This is the refactored version of backend_client.py using modular sub-components
for better maintainability and adherence to software engineering principles.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability CONC-Security FUNC-CLOUD-HYBRID FUNC-AGENTS FUNC-SECURITY REQ-CLOUD-009 REQ-AGNT-013 REQ-SEC-010

import asyncio
import dataclasses
import json
import logging
import math
import os
import re
import secrets
import sys
import time
import weakref
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote, urlparse, urlunparse

from traigent.cloud._aiohttp_compat import AIOHTTP_AVAILABLE, aiohttp
from traigent.cloud._detached_raise import raise_detached
from traigent.cloud.api_operations import ApiOperations, TraigentSessionApiResult
from traigent.cloud.auth import (
    AuthenticationError,
    _build_api_key_auth_headers,
    _inject_trace_context,
    _strip_trace_context_headers,
)
from traigent.cloud.backend_bridges import SDKBackendBridge, SessionExperimentMapping
from traigent.cloud.backend_bridges import bridge as _bridge
from traigent.cloud.backend_components import (
    BackendAuthManager,
    BackendClientConfig,
    BackendSessionManager,
    BackendTrialManager,
)
from traigent.cloud.client import (
    CloudEgressBlockedError,
    CloudServiceError,
    _finalize_aiohttp_session,
    _is_real_aiohttp_session,
    cloud_backend_egress_disabled,
    raise_if_cloud_egress_disabled,
)
from traigent.cloud.cloud_operations import CloudOperations
from traigent.cloud.key_project import PROJECT_REQUIRED_MESSAGE, require_key_project
from traigent.cloud.models import (
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentOptimizationRequest,
    AgentOptimizationResponse,
    AgentSpecification,
    EvaluatorIdSource,
    NextTrialRequest,
    NextTrialResponse,
    OptimizationFinalizationResponse,
    OptimizationSession,
    SessionCreationRequest,
    SessionCreationResponse,
    TrialResultSubmission,
    TrialSuggestion,
)

# Import refactored sub-modules
from traigent.cloud.privacy_operations import PrivacyOperations
from traigent.cloud.session_budgets import (
    is_cost_budget_armed_session,
    remember_cost_budget_armed_session,
)
from traigent.cloud.session_operations import (
    OptimizationOutcome,
    SessionOperations,
    _run_on_private_loop,
)
from traigent.cloud.session_types import SessionCreationResult
from traigent.cloud.subset_selection import SmartSubsetSelector
from traigent.cloud.trial_operations import (
    TrialOperations,
    TrialSlotResult,
    TrialSubmissionResult,
)
from traigent.cloud.url_security import (
    CloudUrlUnreachableError,
    _is_loopback_ip_literal,
    is_plain_http_origin_parts,
    open_no_redirect,
    path_has_traversal,
    validate_cloud_base_url,
)
from traigent.cloud.user_agent import get_sdk_user_agent
from traigent.config.backend_config import BackendConfig
from traigent.config.project import (
    PROJECT_CONTEXT_REQUIRED_MESSAGE,
    is_project_context_required,
    project_header_for,
    read_optional_project_env,
    require_project_id,
)
from traigent.core import best_config_diagnostics as diag
from traigent.core.best_config_diagnostics import transport_failed_message
from traigent.core.session_types import safe_http_error_summary
from traigent.evaluators.base import Dataset

# Import and re-export BackendClientConfig for backward compatibility
from traigent.labels.transport_gate import (
    TransportGateRefusal,
    client_origins,
    freeze_json_body,
    gate_session,
    observe_requests_response,
    preflight_requests,
)
from traigent.security.session_manager import SessionManager as SecuritySessionManager
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.bounded_read import (
    ResponseTooLargeError,
    async_json_from_response,
    async_text_from_response,
    closing_response,
    json_from_response,
    prebuffer_requests_response,
    read_error_text_safely,
)
from traigent.utils.build_session_ref import BUILD_SESSION_REF_RE
from traigent.utils.env_config import is_backend_offline, is_mock_llm
from traigent.utils.exceptions import ProjectRequiredError, RetryableError
from traigent.utils.logging import get_logger
from traigent.utils.numeric_validation import positive_int_env
from traigent.utils.optimization_only_egress import parse_flag
from traigent.utils.retry import RetryConfig, RetryHandler
from traigent.utils.send_policy import (
    _telemetry_key_validation,
    _telemetry_key_validation_context,
    _TelemetryAuthSuppressed,
)
from traigent.utils.snapshot_link_limits import SNAPSHOT_LINK_TOTAL_SECONDS
from traigent.utils.thread_timeout import run_in_thread_with_timeout
from traigent.utils.url_segments import quote_path_segment, quote_scope_segment

BACKEND_CLIENT = "backend client"
REQUESTS_IS_UNAVAILABLE = "requests is unavailable"
AGENT_HEAD_FETCH = "Agent-head fetch"
BACKEND_BEST_CONFIG_URL_IS_INVALID = "Backend best-config URL is invalid"
BEST_CONFIG_PROJECT_BLANK = "The configured project id is blank or invalid"
BEST_CONFIG_PUBLISH = "Best-config publish"
BEST_CONFIG_FETCH = "Best-config fetch"
EXAMPLE_FEATURE_UPLOAD = "Example feature upload"

# Type alias for aiohttp session, falling back to Any at runtime if unavailable
if TYPE_CHECKING:
    from aiohttp import ClientSession as AioClientSession
else:
    AioClientSession = Any  # type: ignore[assignment]

# Import local storage for fallback when backend is unavailable
LOCAL_STORAGE_AVAILABLE = False
try:
    from traigent.storage.local_storage import (
        LocalStorageManager as LocalStorageBackendManager,
    )

    LOCAL_STORAGE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency for offline mode
    LOCAL_STORAGE_AVAILABLE = False

    class LocalStorageBackendManager:  # type: ignore[no-redef]
        """Fallback stub when local storage support is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "LocalStorageManager is unavailable. Install optional storage dependencies."
            ) from None

        def add_trial_result(
            self,
            session_id: str,
            config: dict[str, Any],
            score: float | None,
            metadata: dict[str, Any] | None = None,
            error: str | None = None,
        ) -> None:
            raise ImportError(
                "Local storage functionality requires optional dependencies."
            ) from None


logger = get_logger(__name__)

_OP_FETCH_AGENT_HEAD = "fetch agent head"
_OP_PUBLISH_BEST_CONFIG = "publish best config"
_OP_FETCH_CONTENT_IDENTITY_KEYS = "fetch content-identity keys"
_OP_CALL_PROCESS_RECORD_SERVICE = "call the process-record service"
_OP_RECORD_SNAPSHOT_LINK = "record a run snapshot link"
# One run waits for at most two of these per link: a link never holds up a run for long.
_SNAPSHOT_LINK_TIMEOUT_SECONDS = 5.0
_SNAPSHOT_LINK_MAX_RETRIES = 1
_OP_COMPLETE_IDENTITY_RECORD = "complete a run identity record"
_ALLOWED_EXAMPLE_FEATURE_KINDS = frozenset({"simhash_v1"})
# Service-side per-request cap on example features (HTTP 400 above it).
_MAX_EXAMPLE_FEATURES_PER_REQUEST = 1000
_JSON_CONTENT_TYPE = "application/json"
_SDK_USER_AGENT = get_sdk_user_agent()
_AGENT_ID_HEADER = "X-Traigent-Agent-Id"
_EXPECTED_HEAD_GENERATION_HEADER = "X-Traigent-Expected-Head-Generation"
_AGENT_REF_HEADER = "X-Traigent-Agent-Ref"
_MAX_HEAD_GENERATION = 9007199254740991

# Closed request contract of POST /api/v1/optimization/token-refs (TraigentSchema
# optimization/token_refs_schema.json). Enforced in the send method itself so no caller,
# whatever it passes, can put a name or any other content on this route.
_TOKEN_REFS_AGENT_REF = re.compile(r"agentref_[0-9a-f]{32}")
_TOKEN_REFS_OPERATION_KEY = re.compile(r"[0-9a-f]{32}")
_TOKEN_REFS_PARENT_REF = re.compile(r"knobref_[0-9a-f]{32}")
_TOKEN_REFS_KINDS = frozenset({"knob", "choice", "metric", "template"})
_TOKEN_REFS_MAX_ITEMS = 200


_NOT_PLAIN: Any = object()
_PLAIN_SCALARS = (str, int, bool, type(None))


def _plain_snapshot(value: Any, _depth: int = 0) -> Any:
    """Deep plain-data copy (exact ``dict``/``list``/``str``/``int``/``bool``/``None`` only).

    Anything else (subclasses, floats, non-string keys, cycles past a small depth) yields
    ``_NOT_PLAIN``. The copy shares no object with the caller, so validating it and sending
    it cannot be split by a concurrent mutation of the caller's body.
    """
    if _depth > 8:
        return _NOT_PLAIN
    kind = type(value)
    if kind in _PLAIN_SCALARS:
        return value
    if kind is list:
        out_list = [_plain_snapshot(v, _depth + 1) for v in list(value)]
        return _NOT_PLAIN if any(v is _NOT_PLAIN for v in out_list) else out_list
    if kind is dict:
        out: dict[str, Any] = {}
        for k, v in list(value.items()):
            if type(k) is not str:
                return _NOT_PLAIN
            copied = _plain_snapshot(v, _depth + 1)
            if copied is _NOT_PLAIN:
                return _NOT_PLAIN
            out[k] = copied
        return out
    return _NOT_PLAIN


def _token_refs_body_is_closed(body: Any) -> bool:
    """True only for a body that is exactly the Schema's closed request shape."""
    if not isinstance(body, dict) or set(body) != {
        "schema_version",
        "agent_ref",
        "operation_key",
        "items",
    }:
        return False
    version = body["schema_version"]
    agent_ref, key, items = body["agent_ref"], body["operation_key"], body["items"]
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != 1
        or not isinstance(agent_ref, str)
        or not _TOKEN_REFS_AGENT_REF.fullmatch(agent_ref)
        or not isinstance(key, str)
        or not _TOKEN_REFS_OPERATION_KEY.fullmatch(key)
        or not isinstance(items, list)
        or not 1 <= len(items) <= _TOKEN_REFS_MAX_ITEMS
    ):
        return False
    return all(_token_ref_item_is_closed(item) for item in items)


def _token_ref_item_is_closed(item: Any) -> bool:
    if not isinstance(item, dict) or not set(item) <= {"kind", "parent_ref"}:
        return False
    kind = item.get("kind")
    if not isinstance(kind, str) or kind not in _TOKEN_REFS_KINDS:
        return False
    parent = item.get("parent_ref")
    if kind == "choice":
        if not isinstance(parent, str) or not _TOKEN_REFS_PARENT_REF.fullmatch(parent):
            return False
    elif "parent_ref" in item:
        return False
    return True


_STALE_HEAD_ERROR_CODE = "STALE_HEAD_GENERATION"
#: Closed refusal envelope of best_config_head_refusal_schema.json:
#: error_code -> (HTTP status the Schema pairs with it, fixed ``error``, fixed ``message``).
_HEAD_REFUSAL_ENVELOPE: dict[str, tuple[int, str, str]] = {
    "reference_not_found": (404, "reference_not_found", "Reference not found."),
    "head_capture_invalid": (
        400,
        "invalid_request",
        "Head capture is missing or malformed.",
    ),
    "head_environment_mismatch": (
        409,
        "head_precondition_refused",
        "Environment does not match the session.",
    ),
    "head_agent_mismatch": (
        409,
        "head_precondition_refused",
        "Agent does not match the session.",
    ),
    "head_generation_stale": (
        409,
        "head_precondition_refused",
        "Agent head moved since the capture.",
    ),
    "head_write_unauthorized": (
        403,
        "head_precondition_refused",
        "Not authorized to promote this agent.",
    ),
    "head_body_invalid": (400, "invalid_request", "Publish body is invalid."),
    "head_publish_conflict": (
        409,
        "head_precondition_refused",
        "Publish conflicts with the current configuration.",
    ),
    "unauthenticated": (401, "unauthenticated", "Authentication required."),
    "forbidden": (403, "forbidden", "Forbidden."),
    "internal_error": (500, "internal_error", "Internal error."),
}
_HEAD_ENVELOPE_KEYS = frozenset({"success", "error", "error_code", "message"})
_SYNC_BACKEND_TRANSIENT_STATUSES = frozenset({408, 429, *range(500, 600)})
_INTERACTION_POLICY_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "profile",
        "policy_text",
        "question_budget",
        "options_max",
        "jargon_level",
        "next_skill_hint",
        "fallback_policy",
    }
)
_INTERACTION_POLICY_PROFILE_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "control",
        "expertise",
        "pace",
        "source",
        "confidence",
    }
)
_INTERACTION_POLICY_RESPONSE_SCHEMA_VERSION = "traigent.agent_interaction.response.v1"
_INTERACTION_POLICY_PROFILE_SCHEMA_VERSION = "traigent.interaction_policy.v1"

STATIC_POLICY_TEXT = (
    "Adapt to the user's interaction profile — persona "
    "(control=delegate|guided|inspect, expertise=se|ds|unknown) and session "
    "mood (pace=execute|balanced|explore); default guided,se,balanced; infer "
    "from explicit statements first then behavior, corrections win. Always be "
    "concise. Match terminology to expertise: plain words and define each term "
    "once for se; compact statistics/optimization terms for ds. When asking, "
    "show at most 3 options, mark one Recommended, give one short trade-off "
    "each. For delegate/execute, proceed with the recommended reversible "
    "action and ask only at hard gates (paid/provider calls, data egress, "
    "destructive edits, service-owned decisions, missing required facts); for "
    "inspect/explore, give brief rationale before asking. Always recommend "
    "the next skill or action. Never weaken safety (dry-run before paid runs; "
    "approval before cost or egress; service-returned plans are authoritative) "
    "and never put persona or private content into telemetry, metadata, names, "
    "logs, or provenance."
)


def _require_project_id(project_id: str) -> str:
    text = (project_id or "").strip()
    if not text:
        raise ValueError("project_id must be a non-empty string.")
    return text


class _SyncBackendTransientError(RetryableError):
    """Retryable wrapper for transient sync backend transport failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        http_summary: str | None = None,
    ) -> None:
        super().__init__(message, retry_after=retry_after)
        self.status_code = status_code
        self.http_summary = http_summary


def _with_fetch_reason[ErrorT: Exception](error: ErrorT, reason: str) -> ErrorT:
    """Attach the content-free reason a backend read failed to ``error``."""
    error.fetch_reason = reason  # type: ignore[attr-defined]
    return error


_SAFE_ERROR_CODE_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_PURPOSE_KEYS_PATH = "/content-identity/purpose-keys"


class PurposeKeyGrantFetchError(CloudServiceError):
    """The content-identity purpose-key grant could not be fetched.

    Content-free by construction: carries only the HTTP status and the
    envelope's ``error_code`` when it is a plain token -- never a response body
    (a 200 body is key material).
    """

    def __init__(self, status_code: int | None, error_code: str | None) -> None:
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(
            f"purpose-key grant fetch failed (status={status_code}, "
            f"error_code={error_code})"
        )


def _envelope_error_code(response: Any) -> str | None:
    """The standard error envelope's ``error_code``, if it is a plain token."""
    try:
        payload = json_from_response(response)
    # silent-ok: the HTTP status already reports the failure; an unreadable error body only means "no error code"
    except (ValueError, ResponseTooLargeError):
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("error_code")
    if isinstance(code, str) and _SAFE_ERROR_CODE_RE.fullmatch(code):
        return code
    return None


_SYNC_BACKEND_RETRY_CONFIG = RetryConfig(
    max_attempts=3,
    initial_delay=0.25,
    max_delay=2.0,
    jitter=False,
    retry_on_exception={_SyncBackendTransientError},
    retry_on_status=set(_SYNC_BACKEND_TRANSIENT_STATUSES),
    respect_retry_after=True,
)


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    try:
        value = headers.get("Retry-After")
    except AttributeError:
        return None
    if value is None:
        return None

    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass

    try:
        retry_at = parsedate_to_datetime(str(value))
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


_RETRY_AFTER_DECIMAL_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _retry_after_seconds(headers: Any) -> float | None:
    """``Retry-After`` as delta-seconds in ``[0, 3600]``; ``None`` for anything else.

    A date, a negative, a non-finite or a non-numeric value is ``None`` (the caller's own
    pacing applies); the header text itself never leaves.
    """
    if not headers or not callable(getattr(headers, "get", None)):
        return None
    value = headers.get("Retry-After")
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not _RETRY_AFTER_DECIMAL_RE.fullmatch(text):
            return None
        seconds = float(text)
    elif isinstance(value, int | float):
        seconds = float(value)
    else:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, 3600.0)


def _raise_for_transient_backend_response(response: Any, operation: str) -> None:
    observe_requests_response(
        response
    )  # a closed 403 optimization_only latches its scope
    status_code = getattr(response, "status_code", None)
    if status_code not in _SYNC_BACKEND_TRANSIENT_STATUSES:
        return

    # A streamed transient-status body is attacker-sized: read it capped, truncated.
    response_text = read_error_text_safely(response)
    summary = safe_http_error_summary(status_code, str(response_text))
    raise _SyncBackendTransientError(
        f"{operation} returned transient {summary}",  # no-echo-ok: status and closed code
        http_summary=summary,
        status_code=status_code,
        retry_after=_parse_retry_after(getattr(response, "headers", None)),
    )


def _buffer_streamed_body(
    response: Any, operation: str, *, retry_chunked: bool = True
) -> None:
    """Read a streamed body through the cap inside the retried callable.

    A timeout, reset or truncation while the body streams is the same transient
    transport failure as one while connecting, so it is raised inside the retried
    callable rather than escaping the retry loop on a later read. Oversize 2xx
    bodies still raise ``ResponseTooLargeError`` (not transient); an oversize error
    body is kept truncated. ``retry_chunked=False`` leaves a ``ChunkedEncodingError``
    to propagate (a non-idempotent POST never retried it); a ``ChunkedEncodingError``
    on an error (>= 400) body propagates for every caller.

    Retry consequences for an idempotent GET: a 4xx body that breaks off (a reset,
    an early close or broken chunking, all surfacing as ``ChunkedEncodingError``)
    is not retried (the status is already decided), but a read timeout while it
    streams is; a transient 429/5xx status is retried by
    ``_raise_for_transient_backend_response``. The by-ref head GET does not use
    this helper and never retries mid-body.
    """
    import requests  # imported lazily, like every other use in this module

    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int):
        return
    transient: tuple[type[BaseException], ...] = (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        ConnectionError,
        TimeoutError,
    )
    if retry_chunked and status_code < 400:
        # A non-transient error answer whose body breaks in chunked framing is not
        # retried (the status was already decided); only a 2xx GET body is. A
        # transient GET status (429/5xx) is retried separately, by
        # _raise_for_transient_backend_response, not by this branch.
        transient += (requests.exceptions.ChunkedEncodingError,)
    try:
        prebuffer_requests_response(response, truncate=status_code >= 400)
    except transient as exc:
        raise _SyncBackendTransientError(  # no-echo-ok: own operation name and exception class name only
            transport_failed_message(operation, exc)
        ) from None


def _run_sync_backend_request_with_retry(
    operation: str,
    request_call: Callable[[], Any],
    max_retries: int | None = None,
) -> Any:
    config = _SYNC_BACKEND_RETRY_CONFIG
    if max_retries is not None:
        config = dataclasses.replace(config, max_attempts=max(0, max_retries) + 1)
    retry = RetryHandler(config)
    result = retry.execute_with_result(request_call)
    if result.success:
        return result.result

    error = result.error
    if isinstance(error, (AuthenticationError, CloudEgressBlockedError)):
        raise error
    # Fixed text only: the transient errors above carry a pre-sanitized message; any
    # other failure (e.g. a ``requests`` InvalidHeader quoting a header value) is named
    # by its type, never its text, and never chained.
    if isinstance(error, _SyncBackendTransientError):
        failed = CloudServiceError(f"{operation} failed: {error}")
        if error.http_summary:
            failed = _with_fetch_reason(failed, error.http_summary)
        raise failed from None
    if isinstance(error, TransportGateRefusal):
        # The gate's own refusal carries counts only (never values); callers key on it.
        raise CloudServiceError(
            f"{operation} failed ({type(error).__name__})"
        ) from error
    raise CloudServiceError(f"{operation} failed ({type(error).__name__})") from None


def _require_requests() -> None:
    try:
        import requests  # noqa: F401
    except ImportError as exc:  # pragma: no cover - requests is required
        raise CloudServiceError(
            REQUESTS_IS_UNAVAILABLE
        ) from exc  # no-echo-ok: fixed SDK text


def _add_if_none_match(headers: dict[str, str], etag: str | None) -> None:
    if etag:
        headers["If-None-Match"] = etag


def _raise_if_best_config_access_denied(status_code: int, summary: str) -> None:
    if status_code == 403 and not summary.endswith(oo_egress.OPTIMIZATION_ONLY_CODE):
        from traigent.core.best_config_runtime import best_config_access_denied

        raise best_config_access_denied(summary)  # no-echo-ok: status and closed code


def _refuse_redirect_response(response: Any, operation: str) -> None:
    """Fail closed on a 3xx answer to a credential-bearing backend call.

    The request is sent with ``allow_redirects=False``; a backend that answers with a
    redirect is an error, never a place to follow (the credential header would travel
    with it). Checked after the retry wrapper so a redirect is never retried.
    """
    status = int(getattr(response, "status_code", 0))
    if 300 <= status < 400:
        with closing_response(response):  # release the unread streamed body
            raise CloudServiceError(  # no-echo-ok: own operation name and HTTP status only
                f"{operation} refused HTTP redirect (status {status})"
            )


class _NoTimeLeft(Exception):
    """A request's time was used up before it could be sent."""


def _time_left(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _NoTimeLeft
    return remaining


def _identity_completion_url(base_url: str, session_id: str) -> str | None:
    """The completion address of a session; ``None`` when it cannot be built."""
    if session_id in {"", ".", ".."}:
        return None
    return _backend_path_url(
        base_url, f"/sessions/{quote(session_id, safe='')}/identity-binding/complete"
    )


def _identity_record_state(response: Any) -> str | None:
    """``"complete"`` or ``"draft"`` as answered, else ``None``."""
    try:
        payload = json_from_response(response)
    except ValueError:  # silent-ok: unreadable; the caller reports "unknown", warns
        return None
    if isinstance(payload, dict) and "success" in payload:
        payload = payload.get("data") if payload["success"] is True else None
    state = payload.get("record_state") if isinstance(payload, dict) else None
    return state if state in ("complete", "draft") else None


def _snapshot_link_url(base_url: str, project_id: str, run_ref: str) -> str | None:
    """The address of a run's snapshot links; ``None`` when it cannot be built."""
    if project_id in {"", ".", ".."}:
        return None
    return _backend_path_url(
        base_url,
        f"/projects/{quote(project_id, safe='')}"
        f"/experiment-runs/{quote(run_ref, safe='')}/snapshot-links",
    )


def _backend_path_url(base_url: str, tail: str) -> str | None:
    """``base_url`` plus ``tail``; ``None`` for a base that is not a plain URL."""
    parsed = urlparse(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        return None
    return urlunparse(parsed._replace(path=parsed.path.rstrip("/") + tail))


def _raise_for_unusable_link_answer(response: Any, link: Mapping[str, Any]) -> None:
    """Raise what may be retried: a passing refusal or an answer without the link."""
    _raise_for_transient_backend_response(response, _OP_RECORD_SNAPSHOT_LINK)
    if response.status_code == 200 and not _confirms_snapshot_link(response, link):
        raise _SyncBackendTransientError("unreadable link answer")


def _snapshot_link_outcome(status: int, maybe_stored: bool) -> str:
    if status == 409:
        return "conflict"
    if status == 200:
        return "recorded"
    return "unknown" if maybe_stored else "not_recorded"


def _confirms_snapshot_link(response: Any, link: Mapping[str, Any]) -> bool:
    """True when a 200 carries the success envelope naming the link just sent."""
    try:
        payload = json_from_response(response)
        return bool(
            payload["success"] is True
            and payload["message"] == "Run snapshot links"
            and payload["data"][link["phase"]]["snapshot_id"] == link["snapshot_id"]
        )
    except (  # silent-ok: unconfirmed
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
        ResponseTooLargeError,
    ):
        return False


def _session_is_closed(session: Any) -> bool:
    """Return True when the aiohttp session reports being closed."""
    closed_flag = getattr(session, "closed", False)
    if isinstance(closed_flag, bool):
        return closed_flag
    return False


def _dispose_pool_map(pools: dict[int, tuple[Any, Any]], owner: str) -> None:
    """Finalizer: close any secondary pools still held when the client is collected."""
    for _loop_ref, session in list(pools.values()):
        if not _session_is_closed(session):
            _finalize_aiohttp_session(session, owner)
    pools.clear()


# Export public API
__all__ = [
    "AnalyticsNamespace",
    "BackendClientConfig",
    "BackendIntegratedClient",
    "ExperimentGroupsNamespace",
    "PurposeKeyGrantFetchError",
]


class AnalyticsNamespace:
    """Read-only ``client.analytics`` accessor for backend analytics.

    A thin facade over :class:`traigent.cloud.analytics_client.BackendAnalyticsClient`.
    Each call opens and closes a short-lived async read client that reuses the
    owning client's resolved backend URL and the SDK's existing credential
    resolution. It is READ-only: there are no write methods here, and tenancy is
    owned by the backend (no caller-supplied ``tenant_id``).
    """

    def __init__(self, client: "BackendIntegratedClient") -> None:
        self._client = client

    async def _new_read_client(self) -> Any:
        from traigent.cloud.analytics_auth import (
            resolve_analytics_read_client_credentials,
        )
        from traigent.cloud.analytics_client import BackendAnalyticsClient

        credential_kwargs = await resolve_analytics_read_client_credentials(
            self._client.auth_manager.auth,
            api_key_fallback=self._client._api_key_fallback,
        )
        return BackendAnalyticsClient(
            backend_url=self._client.base_url,
            timeout=self._client.timeout,
            **credential_kwargs,
        )

    async def get_experiment_run_ref(self, project_id: str, run_id: str) -> str:
        """Return a run's public ``experiment_run_ref`` from its run id."""
        async with await self._new_read_client() as reader:
            return cast(str, await reader.get_experiment_run_ref(project_id, run_id))

    async def get_run_report(
        self, project_id: str, experiment_run_ref: str
    ) -> dict[str, Any]:
        """Return the backend's full analytics report for one run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_run_report(project_id, experiment_run_ref),
            )

    async def get_project_overview(self, project_id: str) -> dict[str, Any]:
        """Return the backend's cross-run overview for a project."""
        async with await self._new_read_client() as reader:
            return cast(dict[str, Any], await reader.get_project_overview(project_id))

    async def compare_runs(self, project_id: str, run_ids: list[str]) -> dict[str, Any]:
        """Compare two or more runs within a project."""
        async with await self._new_read_client() as reader:
            return cast(dict[str, Any], await reader.compare_runs(project_id, run_ids))

    async def get_run_decision_brief(
        self,
        project_id: str,
        experiment_run_ref: str,
        intent: str = "iterate",
    ) -> dict[str, Any]:
        """Return the backend's decision brief (decision_payload v0) for a run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_run_decision_brief(
                    project_id, experiment_run_ref, intent
                ),
            )

    async def get_single_run_pareto(
        self,
        project_id: str,
        run_id: str,
        *,
        x_measure: str = "cost",
        y_measure: str = "quality",
        request_count: int = 1,
    ) -> dict[str, Any]:
        """Return the backend's Pareto frontier for one run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_single_run_pareto(
                    project_id,
                    run_id,
                    x_measure=x_measure,
                    y_measure=y_measure,
                    request_count=request_count,
                ),
            )

    async def get_correlation_matrix(
        self,
        project_id: str,
        run_id: str,
        *,
        method: str = "pearson",
        min_sample: int = 3,
    ) -> dict[str, Any]:
        """Return the backend's correlation matrix for one run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_correlation_matrix(
                    project_id,
                    run_id,
                    method=method,
                    min_sample=min_sample,
                ),
            )

    async def get_run_leaderboard(
        self,
        project_id: str,
        run_id: str,
        *,
        objective: str = "weighted",
        weights: Mapping[str, object] | str | None = None,
        constraints: Mapping[str, object] | str | None = None,
        request_count: int = 1,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Return the backend's ranked configuration leaderboard for one run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_run_leaderboard(
                    project_id,
                    run_id,
                    objective=objective,
                    weights=weights,
                    constraints=constraints,
                    request_count=request_count,
                    limit=limit,
                ),
            )

    async def get_parameter_insights(
        self,
        project_id: str,
        run_id: str,
        *,
        target_measure: str = "quality",
        min_trials: int = 10,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Return the backend's parameter-importance insights for one run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_parameter_insights(
                    project_id,
                    run_id,
                    target_measure=target_measure,
                    min_trials=min_trials,
                    top_k=top_k,
                ),
            )

    async def get_example_insights(
        self, project_id: str, run_id: str
    ) -> dict[str, Any]:
        """Return the backend's privacy-bounded example insights for one run."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_example_insights(project_id, run_id),
            )

    async def search_observability_traces(
        self, project_id: str, **filters: Any
    ) -> dict[str, Any]:
        """Return bounded content-free trace summaries for an explicit window."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.search_observability_traces(project_id, **filters),
            )

    async def list_observability_issues(
        self, project_id: str, **filters: Any
    ) -> dict[str, Any]:
        """Return recurring observability issues for a project."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.list_observability_issues(project_id, **filters),
            )

    async def get_observability_issue(
        self, project_id: str, issue_id: str, **pagination: Any
    ) -> dict[str, Any]:
        """Return one issue with bounded content-free occurrence evidence."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_observability_issue(
                    project_id, issue_id, **pagination
                ),
            )

    async def list_observability_variants(
        self, project_id: str, **filters: Any
    ) -> dict[str, Any]:
        """Return exact structural trace variants for a project."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.list_observability_variants(project_id, **filters),
            )

    async def get_observability_variant(
        self, project_id: str, variant_id: str, **pagination: Any
    ) -> dict[str, Any]:
        """Return one structural variant and bounded trace references."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_observability_variant(
                    project_id, variant_id, **pagination
                ),
            )

    async def get_observability_trace_analysis(
        self, project_id: str, trace_id: str
    ) -> dict[str, Any]:
        """Return server-derived structural analysis for one trace."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_observability_trace_analysis(project_id, trace_id),
            )

    async def get_observability_trace_slice(
        self, project_id: str, trace_id: str, **projection: Any
    ) -> dict[str, Any]:
        """Return a bounded content-free slice of one trace."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_observability_trace_slice(
                    project_id, trace_id, **projection
                ),
            )

    async def get_observability_tool_analysis(
        self, project_id: str, **query: Any
    ) -> dict[str, Any]:
        """Return content-free aggregate tool execution analysis."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_observability_tool_analysis(project_id, **query),
            )

    async def compare_observability_cohorts(
        self, project_id: str, **comparison: Any
    ) -> dict[str, Any]:
        """Compare bounded reference and comparison trace cohorts."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.compare_observability_cohorts(project_id, **comparison),
            )

    async def get_observability_related_changes(
        self, project_id: str, trace_id: str
    ) -> dict[str, Any]:
        """Return lineage links related to a trace without causal attribution."""
        async with await self._new_read_client() as reader:
            return cast(
                dict[str, Any],
                await reader.get_observability_related_changes(project_id, trace_id),
            )

    async def list_experiment_groups(
        self,
        project_id: str,
        *,
        agent_id: str | None = None,
        dataset_id: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> Any:
        """Compatibility alias for ``client.experiment_groups.list``."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.list_experiment_groups(
                project_id,
                agent_id=agent_id,
                dataset_id=dataset_id,
                page=page,
                page_size=page_size,
            )

    async def get_experiment_group(
        self,
        group_id: str,
        project_id: str,
    ) -> Any:
        """Compatibility alias for ``client.experiment_groups.get``."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.get_experiment_group(group_id, project_id)

    async def list_experiment_group_configuration_runs(
        self,
        group_id: str,
        project_id: str,
        *,
        cursor: str | None = None,
        limit: int = 20,
    ) -> Any:
        """Compatibility alias for ``client.experiment_groups.configuration_runs``."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.list_experiment_group_configuration_runs(
                group_id,
                project_id,
                cursor=cursor,
                limit=limit,
            )


class ExperimentGroupsNamespace:
    """Read-only ``client.experiment_groups`` accessor for group/cohort reads."""

    def __init__(self, client: "BackendIntegratedClient") -> None:
        self._client = client

    async def _new_read_client(self) -> Any:
        from traigent.cloud.analytics_auth import (
            resolve_analytics_read_client_credentials,
        )
        from traigent.cloud.analytics_client import BackendAnalyticsClient

        credential_kwargs = await resolve_analytics_read_client_credentials(
            self._client.auth_manager.auth,
            api_key_fallback=self._client._api_key_fallback,
        )
        return BackendAnalyticsClient(
            backend_url=self._client.base_url,
            timeout=self._client.timeout,
            **credential_kwargs,
        )

    async def list(
        self,
        project_id: str,
        *,
        agent_id: str | None = None,
        dataset_id: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> Any:
        """List experiment groups/cohorts."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.list_experiment_groups(
                project_id,
                agent_id=agent_id,
                dataset_id=dataset_id,
                page=page,
                page_size=page_size,
            )

    async def get(self, group_id: str, project_id: str) -> Any:
        """Read one experiment group/cohort."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.get_experiment_group(group_id, project_id)

    async def configuration_runs(
        self,
        group_id: str,
        project_id: str,
        *,
        cursor: str | None = None,
        limit: int = 20,
    ) -> Any:
        """Read one cursor page of configuration rows for a group/cohort."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.list_experiment_group_configuration_runs(
                group_id,
                project_id,
                cursor=cursor,
                limit=limit,
            )

    async def experiments(
        self,
        group_id: str,
        project_id: str,
        *,
        cursor: str | None = None,
        limit: int = 20,
    ) -> Any:
        """Read one cursor page of the group's source experiments."""
        project_id = _require_project_id(project_id)
        async with await self._new_read_client() as reader:
            return await reader.list_experiment_group_experiments(
                group_id,
                project_id,
                cursor=cursor,
                limit=limit,
            )

    async def table(
        self,
        group_id: str,
        project_id: str,
        *,
        page_size: int = 100,
        max_rows: int = 10_000,
    ) -> Any:
        """Return one table across all runs in a run group (Traigent#1711).

        Follows the backend's cursor pages of ``page_size`` (1..100) rows and returns
        a :class:`~traigent.cloud.run_group_table.RunGroupTable`. Cost is
        ``None`` when unmeasured, never ``0``. Fetching stops after
        ``max_rows`` rows and sets ``truncated``. Backend and transport errors
        surface as :class:`~traigent.cloud.analytics_client.AnalyticsClientError`
        carrying only the HTTP status, never request or response content.
        """
        from traigent.cloud.analytics_client import AnalyticsClientError
        from traigent.cloud.run_group_table import RunGroupTable

        project_id = _require_project_id(project_id)
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("group_id must be a non-empty string")
        if not 1 <= page_size <= 100 or max_rows < 1:
            raise ValueError("page_size must be 1..100 and max_rows positive")
        try:
            async with await self._new_read_client() as reader:
                rows, truncated = await _read_run_group_rows(
                    reader, group_id, project_id, page_size, max_rows
                )
        except AnalyticsClientError:
            raise
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise AnalyticsClientError(
                "run group table request failed",
                status_code=status if isinstance(status, int) else None,
            ) from None
        return RunGroupTable(group_id=group_id, rows=rows, truncated=truncated)


async def _read_run_group_rows(
    reader: Any, group_id: str, project_id: str, page_size: int, max_rows: int
) -> tuple[list[Any], bool]:
    """Up to ``max_rows`` rows of a run group, and whether more were left out."""
    from traigent.cloud.analytics_client import AnalyticsClientError
    from traigent.cloud.run_group_table import build_run_group_row

    rows: list[Any] = []
    cursor: str | None = None
    seen: set[str] = set()
    while True:
        page = await reader.list_experiment_group_configuration_runs(
            group_id, project_id, cursor=cursor, limit=page_size
        )
        cursor = page.next_cursor if page.has_more else None
        if cursor in seen:
            raise AnalyticsClientError(
                "run group table: the server repeated a page cursor"
            )
        if cursor is not None:
            seen.add(cursor)
        rows.extend(build_run_group_row(r) for r in page.items)
        if len(rows) >= max_rows:
            return rows[:max_rows], cursor is not None or len(rows) > max_rows
        if cursor is None:
            return rows, False


# Backwards compatibility: expose shared bridge instance at this module scope so
# existing tests patching ``traigent.cloud.backend_client.bridge`` continue to
# work after the refactor.
bridge = _bridge


def _resolve_backend_urls(
    base_url: str | None, backend_config: BackendClientConfig
) -> tuple[str | None, str | None, str]:
    explicit_base_origin = None
    explicit_api_base = None
    if base_url:
        parsed_origin, parsed_path = BackendConfig.split_api_url(base_url)
        explicit_base_origin = parsed_origin or BackendConfig.normalize_backend_origin(
            base_url
        )
        if explicit_base_origin:
            explicit_api_base = (
                f"{explicit_base_origin}"
                f"{parsed_path or BackendConfig.get_default_api_path()}"
            )

    effective_base_url = (
        explicit_base_origin or base_url or backend_config.backend_base_url
    )
    if effective_base_url is None:
        effective_base_url = BackendConfig.get_backend_url()

    return explicit_base_origin, explicit_api_base, effective_base_url


def _validate_backend_api_path(api_path: str | None) -> None:
    if path_has_traversal(api_path or ""):
        raise ValueError("backend client API base URL must not contain path traversal")


def _example_feature_chunks(
    features: list[dict[str, Any]] | dict[str, Any],
) -> list[list[dict[str, Any]] | dict[str, Any]]:
    # The service rejects more than _MAX_EXAMPLE_FEATURES_PER_REQUEST
    # features per request with a 400; send larger sets in chunks (#2992).
    if isinstance(features, list):
        return [
            features[i : i + _MAX_EXAMPLE_FEATURES_PER_REQUEST]
            for i in range(0, len(features), _MAX_EXAMPLE_FEATURES_PER_REQUEST)
        ]
    return [features]


def _example_feature_upload_headers(
    client: Any, experiment_run_id: str
) -> dict[str, str] | None:
    """Build auth headers for the upload; None when the upload must not go out."""
    # B4 ROUND 5: Fail closed. If auth header generation raises
    # (``AuthenticationError`` from a backend-rejected key, or
    # ``CloudServiceError`` from an unexpected failure), do NOT issue an
    # unauthenticated POST. Short-circuit and return None -- the
    # request must never go out without auth.
    validation = _telemetry_key_validation.set(True)
    try:
        headers: dict[str, str] = client._get_sync_auth_headers(target="backend")
        return headers
    except _TelemetryAuthSuppressed:  # silent-ok: telemetry opt-out or offline withheld this upload; returning None is the uploader's existing not-sent result
        return None
    except AuthenticationError as exc:
        logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
            "Skipping example feature upload for run %s: auth rejected (%s)",
            experiment_run_id,
            exc,
        )
        return None
    except CloudServiceError as exc:
        logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
            "Skipping example feature upload for run %s: header build failed (%s)",
            experiment_run_id,
            exc,
        )
        return None
    finally:
        _telemetry_key_validation.reset(validation)


def _post_example_feature_chunks(
    client: Any,
    requests: Any,
    experiment_run_id: str,
    feature_kind: str,
    features: list[dict[str, Any]] | dict[str, Any],
    url: str,
    headers: dict[str, str],
) -> bool:
    """POST every feature chunk; False when one fails or is not accepted."""
    accepted = 0
    for chunk in _example_feature_chunks(features):
        try:
            chunk_accepted = client._post_example_feature_chunk(
                requests, experiment_run_id, feature_kind, chunk, url, headers
            )
        except (CloudEgressBlockedError, oo_egress.OptimizationOnlyRefusal):
            raise
        except Exception as exc:
            logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                "Example feature upload failed for run %s: %s",
                experiment_run_id,
                exc,
            )
            return False
        if not chunk_accepted:
            logger.warning(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                "Example feature upload for run %s stopped after %s of %s "
                "feature rows were accepted; content analytics for the "
                "remainder will be missing",
                experiment_run_id,
                accepted,
                len(features),
            )
            return False
        accepted += len(chunk)

    return True


def _is_https_or_loopback(url: str) -> bool:
    """https, or a host that is ``localhost``, in 127.0.0.0/8 or ``::1``."""
    parsed = urlparse(url)
    host = parsed.hostname
    return (
        parsed.scheme == "https" or host == "localhost" or _is_loopback_ip_literal(host)
    )


class BackendIntegratedClient:
    """Enhanced backend client with Traigent Backend integration (Refactored).

    This client supports both execution models:
    - Hybrid: client-side trial execution with backend session/result tracking
    - Reserved cloud: future backend agent execution paths that fail closed today

    The refactored version delegates specific responsibilities to sub-modules:
    - validators: Data validation functions
    - privacy_operations: Privacy-first optimization operations
    - cloud_operations: Reserved cloud remote-execution operations
    - session_operations: Session lifecycle management
    - trial_operations: Trial management and result submission
    - api_operations: Backend API integration methods
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        backend_config: BackendClientConfig | None = None,
        enable_fallback: bool = True,
        max_retries: int = 3,
        timeout: float = 30.0,
        enable_rate_limiting: bool = True,
        rate_limit_calls: int = 100,
        rate_limit_period: float = 60.0,
        local_storage_path: str | None = None,
        no_egress: bool = False,
        optimization_only: bool | None = None,
        project_id: str | None = None,
    ) -> None:
        """Initialize backend integrated client.

        Args:
            api_key: Traigent backend API key
            base_url: Backend service base URL
            backend_config: Backend integration configuration
            enable_fallback: Reserved compatibility flag for future cloud behavior
            max_retries: Maximum retry attempts for requests
            timeout: Request timeout in seconds
            enable_rate_limiting: Enable rate limiting
            rate_limit_calls: Maximum calls within rate limit period
            rate_limit_period: Rate limit period in seconds
            no_egress: Runtime policy flag that forbids backend transport
            optimization_only: Opt in (True) or out (False) of optimization-only egress;
                None defers to ``TRAIGENT_OPTIMIZATION_ONLY`` (unset = legacy behaviour).
            project_id: Project sent as ``X-Project-Id`` on backend writes; wins over
                ``TRAIGENT_PROJECT_ID``. None defers to the environment.
        """
        self.project_id = project_id
        self.optimization_only = parse_flag(
            optimization_only, source="optimization_only"
        )
        if isinstance(api_key, BackendClientConfig) and backend_config is None:
            backend_config = api_key
            api_key = None
        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available, client will use fallback mode only")

        # Initialize API operations helper
        self._api_ops = ApiOperations(self)

        self.backend_config = backend_config or BackendClientConfig()

        BackendIntegratedClient._initialize_urls(self, base_url)

        self.enable_fallback = enable_fallback
        self.no_egress = bool(no_egress)
        self.cloud_egress_intent = False
        self._api_key_fallback = api_key
        self.enable_rate_limiting = enable_rate_limiting
        self.rate_limit_calls = rate_limit_calls
        self.rate_limit_period = rate_limit_period
        self._rate_limit_timestamps: list[float] = []

        # Initialize extracted components
        effective_rate_limit = rate_limit_calls if enable_rate_limiting else sys.maxsize
        self.auth_manager: BackendAuthManager = BackendAuthManager(
            api_key,
            effective_rate_limit,
            rate_limit_period,
            no_egress=self.no_egress,
            project_id=project_id,
        )
        self.auth = self.auth_manager.auth
        self.session_manager = BackendSessionManager(
            self.auth_manager, self.backend_config
        )
        self.trial_manager = BackendTrialManager(self.auth_manager, self.backend_config)
        self.max_retries = min(max_retries, 10)  # Cap max retries for safety
        self.timeout = min(timeout, 300.0)  # Cap timeout at 5 minutes

        # Initialize session
        self._session: AioClientSession | None = None
        self._session_lock: asyncio.Lock = asyncio.Lock()
        self._session_finalizer: weakref.finalize | None = None

        # Initialize remaining components
        self.subset_selector = SmartSubsetSelector()

        # Request tracking for security
        self._request_nonces: set[str] = set()
        self._max_nonces = 10000  # Prevent unbounded growth

        # Initialize local storage for fallback when backend is unavailable
        self._local_storage_root = self._resolve_local_storage_path(local_storage_path)
        self.local_storage: LocalStorageBackendManager | None = None
        if LOCAL_STORAGE_AVAILABLE and enable_fallback:
            try:
                self.local_storage = LocalStorageBackendManager(
                    str(self._local_storage_root)
                )
                logger.info("Local storage fallback initialized")
            except Exception as exc:
                # the storage root and the OS error text carry customer-chosen paths
                diag.log(
                    logger,
                    logging.WARNING,
                    "Failed to initialize local storage fallback",
                    category=diag.Category.FILESYSTEM_FAILED,
                    exc=exc,
                )

        # Session management
        self._session = None
        self._active_sessions: dict[str, OptimizationSession] = {}
        self._active_sessions_lock = Lock()
        self._cost_budget_armed_sessions: set[str] = set()

        # Memory bounds to prevent unbounded growth
        self._max_active_sessions = 100  # Maximum concurrent sessions

        # Security session manager for token issuance and validation
        redis_url = os.getenv("TRAIGENT_SESSION_REDIS_URL")
        session_ttl = positive_int_env("TRAIGENT_SESSION_TTL", 3600)
        max_sessions_per_user = positive_int_env("TRAIGENT_MAX_SESSIONS_PER_USER", 10)
        self._security_sessions = SecuritySessionManager(
            redis_url=redis_url,
            session_ttl=session_ttl,
            max_sessions_per_user=max_sessions_per_user,
        )
        self._session_credentials: dict[str, str] = {}

        # Initialize operation handlers (delegating to sub-modules)
        self._privacy_ops = PrivacyOperations(self)
        self._cloud_ops = CloudOperations(self)
        self._session_ops = SessionOperations(self)
        self._trial_ops = TrialOperations(self)

        # Read-only analytics accessor (lazily exposed via the ``analytics``
        # property). Kept separate from the write paths above.
        self._analytics_ns: AnalyticsNamespace | None = None
        self._experiment_groups_ns: ExperimentGroupsNamespace | None = None
        self._interaction_policy_cache: dict[
            tuple[str | None, str | None], dict[str, Any]
        ] = {}
        self._interaction_policy_fallback_logged = False

    def _initialize_urls(self, base_url: str | None) -> None:
        explicit_base_origin, explicit_api_base, effective_base_url = (
            _resolve_backend_urls(base_url, self.backend_config)
        )

        # Validate and sanitize URLs.  If the supplied URL is simply
        # *unreachable* (host cannot be resolved), mark _url_invalid so
        # get_interaction_policy() can fall back to the static policy without
        # raising.  UNSAFE-origin rejections (private/loopback/metadata IPs,
        # bad scheme, embedded credentials, path traversal) are NOT caught here
        # — they keep failing loud to preserve SSRF protection.  The live
        # validation path is otherwise entirely unchanged.
        self._url_invalid = False
        try:
            effective_base_url = validate_cloud_base_url(
                effective_base_url, purpose=BACKEND_CLIENT
            )
            self.base_url = self._api_ops.validate_and_sanitize_url(effective_base_url)

            backend_base_url = self.base_url
            if not explicit_base_origin:
                backend_base_url = self.backend_config.backend_base_url or self.base_url
            backend_base_url = validate_cloud_base_url(
                backend_base_url, purpose=BACKEND_CLIENT
            )
            self.backend_config.backend_base_url = (
                self._api_ops.validate_and_sanitize_url(backend_base_url)
            )

            if explicit_api_base and not getattr(
                self.backend_config, "api_explicitly_set", False
            ):
                api_base_candidate = explicit_api_base
            else:
                api_base_candidate = (
                    self.backend_config.api_base_url
                    or BackendConfig.build_api_base(
                        self.backend_config.backend_base_url
                    )
                )
            api_origin, api_path = BackendConfig.split_api_url(api_base_candidate)
            if api_origin is None:
                raise ValueError("backend client API base URL must include an origin")
            api_origin = validate_cloud_base_url(api_origin, purpose=BACKEND_CLIENT)
            # validate_cloud_base_url only saw the origin; the API path is
            # reattached below, so re-check the (decoded) path for traversal
            # here — otherwise an explicit api_base_url like ".../../admin" would
            # bypass the traversal guard that validate_cloud_base_url applies to
            # full URLs.
            # Decode to a fixed point (bounded) so multiply-encoded traversal
            # (e.g. %25252e) cannot survive a fixed two-pass decode.
            _validate_backend_api_path(api_path)
            api_base_candidate = (
                f"{api_origin}{api_path or BackendConfig.get_default_api_path()}"
            )
            self.api_base_url = self._api_ops.validate_and_sanitize_url(
                api_base_candidate
            )
            self.backend_config.api_base_url = self.api_base_url
        except CloudUrlUnreachableError:
            # The backend host could not be resolved (genuinely unreachable).
            # Store a safe inert placeholder so the rest of __init__ completes;
            # get_interaction_policy() will short-circuit to _static_interaction_policy,
            # while every cloud op fails closed via _raise_if_backend_egress_disabled.
            # NOTE: unsafe-origin ValueErrors are intentionally NOT caught here —
            # they propagate so SSRF/credentialed-URL rejections still fail loud.
            self._url_invalid = True
            _placeholder = "https://backend.invalid"
            self.base_url = _placeholder
            self.backend_config.backend_base_url = _placeholder
            self.api_base_url = _placeholder
            self.backend_config.api_base_url = _placeholder
            logger.debug(
                "BackendIntegratedClient: URL validation failed; "
                "falling back to static interaction policy"
            )

    @property
    def analytics(self) -> "AnalyticsNamespace":
        """Read-only ``client.analytics`` namespace for backend analytics.

        Provides cloud-READ access to optimization-results analytics
        (run reports, project overviews, run comparisons, decision briefs)
        using this client's resolved backend URL and the SDK's existing
        credentials. This namespace performs no writes.
        """
        if self._analytics_ns is None:
            self._analytics_ns = AnalyticsNamespace(self)
        return self._analytics_ns

    @property
    def experiment_groups(self) -> "ExperimentGroupsNamespace":
        """Read-only ``client.experiment_groups`` namespace.

        Provides backend reads for experiment groups/cohorts and their source
        configuration rows. This namespace performs no writes and does not reuse
        or mutate active optimization sessions.
        """
        if self._experiment_groups_ns is None:
            self._experiment_groups_ns = ExperimentGroupsNamespace(self)
        return self._experiment_groups_ns

    def _log_local_interaction_policy_once(self) -> None:
        if self._interaction_policy_fallback_logged:
            return
        logger.info("using local interaction policy")
        self._interaction_policy_fallback_logged = True

    def _remember_cost_budget_armed_session(
        self, session_id: str, budget: Mapping[str, Any] | None
    ) -> None:
        """Track sessions whose typed create armed a positive cost budget."""

        remember_cost_budget_armed_session(self, session_id, budget)

    def _is_cost_budget_armed_session(self, session_id: str) -> bool:
        """Return whether this client created the session with a positive budget."""

        return is_cost_budget_armed_session(self, session_id)

    def _static_interaction_policy(self) -> dict[str, Any]:
        self._log_local_interaction_policy_once()
        return {
            "schema_version": _INTERACTION_POLICY_RESPONSE_SCHEMA_VERSION,
            "profile": {
                "control": "guided",
                "expertise": "se",
                "pace": "balanced",
                "source": "default",
                "confidence": 0.0,
                "schema_version": _INTERACTION_POLICY_PROFILE_SCHEMA_VERSION,
            },
            "policy_text": STATIC_POLICY_TEXT,
            "question_budget": 2,
            "options_max": 3,
            "jargon_level": "plain",
            "next_skill_hint": None,
            "fallback_policy": "static_v1",
        }

    @staticmethod
    def _interaction_policy_cache_key(
        *,
        harness: str | None,
        skill: str | None,
    ) -> tuple[str | None, str | None]:
        def _normalize(value: str | None) -> str | None:
            if not isinstance(value, str):
                return value
            cleaned = value.strip()
            return cleaned or None

        return (_normalize(harness), _normalize(skill))

    @staticmethod
    def _build_interaction_policy_params(
        *,
        harness: str | None,
        skill: str | None,
        signals: Any,
    ) -> dict[str, str] | None:
        params: dict[str, str] = {}
        if isinstance(harness, str) and harness.strip():
            params["harness"] = harness.strip()
        if isinstance(skill, str) and skill.strip():
            params["skill"] = skill.strip()
        if signals is not None:
            params["signals"] = json.dumps(
                signals, separators=(",", ":"), sort_keys=True
            )
        return params or None

    @staticmethod
    def _normalize_interaction_policy_payload(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise CloudServiceError(
                "Interaction policy endpoint returned a non-JSON object response"
            )

        data = payload.get("data", payload)
        if not isinstance(data, dict):
            raise CloudServiceError(
                "Interaction policy endpoint returned invalid response data"
            )

        missing = sorted(_INTERACTION_POLICY_REQUIRED_KEYS - data.keys())
        if missing:
            raise CloudServiceError(
                "Interaction policy endpoint returned malformed response: "
                f"missing {', '.join(missing)}"
            )

        if data.get("schema_version") != _INTERACTION_POLICY_RESPONSE_SCHEMA_VERSION:
            raise CloudServiceError(
                "Interaction policy endpoint returned unsupported response schema"
            )

        profile = data.get("profile")
        if not isinstance(profile, dict):
            raise CloudServiceError(
                "Interaction policy endpoint returned malformed profile"
            )

        missing_profile = sorted(
            _INTERACTION_POLICY_PROFILE_REQUIRED_KEYS - profile.keys()
        )
        if missing_profile:
            raise CloudServiceError(
                "Interaction policy endpoint returned malformed profile: "
                f"missing {', '.join(missing_profile)}"
            )

        if profile.get("schema_version") != _INTERACTION_POLICY_PROFILE_SCHEMA_VERSION:
            raise CloudServiceError(
                "Interaction policy endpoint returned unsupported profile schema"
            )

        return {
            "schema_version": data["schema_version"],
            "profile": {
                "control": profile["control"],
                "expertise": profile["expertise"],
                "pace": profile["pace"],
                "source": profile["source"],
                "confidence": profile["confidence"],
                "schema_version": profile["schema_version"],
            },
            "policy_text": data["policy_text"],
            "question_budget": data["question_budget"],
            "options_max": data["options_max"],
            "jargon_level": data["jargon_level"],
            "next_skill_hint": data["next_skill_hint"],
            "fallback_policy": data["fallback_policy"],
        }

    def _cache_interaction_policy(
        self,
        *,
        cache_key: tuple[str | None, str | None],
        policy: Mapping[str, Any],
        etag: str | None,
    ) -> None:
        profile = policy.get("profile")
        cached_profile: dict[str, Any] | None = None
        if isinstance(profile, Mapping):
            cached_profile = {
                "control": profile.get("control"),
                "expertise": profile.get("expertise"),
                "pace": profile.get("pace"),
                "source": profile.get("source"),
                "confidence": profile.get("confidence"),
                "schema_version": profile.get("schema_version"),
            }
        self._interaction_policy_cache[cache_key] = {
            "etag": etag,
            "policy_text": policy["policy_text"],
            "profile": cached_profile,
        }

    def _cached_interaction_policy(
        self, cache_key: tuple[str | None, str | None]
    ) -> dict[str, Any] | None:
        cached = self._interaction_policy_cache.get(cache_key)
        if not isinstance(cached, dict):
            return None

        policy_text = cached.get("policy_text")
        if not isinstance(policy_text, str):
            return None

        profile = cached.get("profile")
        if not isinstance(profile, dict):
            return None

        restored = {
            "schema_version": _INTERACTION_POLICY_RESPONSE_SCHEMA_VERSION,
            "profile": {
                "control": profile.get("control"),
                "expertise": profile.get("expertise"),
                "pace": profile.get("pace"),
                "source": profile.get("source"),
                "confidence": profile.get("confidence"),
                "schema_version": profile.get("schema_version"),
            },
            "policy_text": policy_text,
            "question_budget": 2,
            "options_max": 3,
            "jargon_level": "plain",
            "next_skill_hint": None,
            "fallback_policy": "static_v1",
        }
        return restored

    @property
    def session_bridge(self) -> "SDKBackendBridge":
        """Return the shared session bridge (exposed for test patching)."""

        return bridge

    async def get_interaction_policy(
        self,
        *,
        harness: str | None = None,
        skill: str | None = None,
        signals: Any = None,
    ) -> dict[str, Any]:
        """Return the backend persona-interaction policy seed for this session.

        The backend response is a seed for the agent's starting interaction
        profile only. Explicit user corrections made in-conversation remain
        authoritative and must override this seed.
        """
        from traigent.utils.env_config import is_mock_llm

        if cloud_backend_egress_disabled(self.no_egress):
            return self._static_interaction_policy()

        if getattr(self, "_url_invalid", False) is True:
            return self._static_interaction_policy()

        api_key = os.getenv("TRAIGENT_API_KEY") or self._api_key_fallback
        if not api_key or is_mock_llm() or not AIOHTTP_AVAILABLE:
            return self._static_interaction_policy()

        cache_key = self._interaction_policy_cache_key(
            harness=harness,
            skill=skill,
        )
        cached = self._interaction_policy_cache.get(cache_key)

        headers = _build_api_key_auth_headers(api_key)
        headers.setdefault("User-Agent", _SDK_USER_AGENT)
        # This path bypasses AuthManager._add_common_headers, so inject the
        # active trace context directly (no-op when tracing is unavailable).
        _inject_trace_context(headers)
        cached_etag = cached.get("etag") if isinstance(cached, dict) else None
        if isinstance(cached_etag, str) and cached_etag:
            headers["If-None-Match"] = cached_etag

        try:
            params = self._build_interaction_policy_params(
                harness=harness,
                skill=skill,
                signals=signals,
            )
            backend_origin = (
                self.backend_config.backend_base_url or BackendConfig.get_backend_url()
            ).rstrip("/")
            url = f"{backend_origin}/api/v1/auth/me/interaction-policy"

            async with gate_session(aiohttp.ClientSession(trust_env=True)) as session:
                # Live recheck: egress may have been disabled since the entry check.
                if cloud_backend_egress_disabled(self.no_egress):
                    return self._static_interaction_policy()
                async with session.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=self.timeout),
                ) as response:
                    return await self._read_interaction_policy_response(
                        response, cache_key
                    )
        except (
            aiohttp.ClientError,
            TimeoutError,
            CloudServiceError,
            AuthenticationError,
            TypeError,
            ValueError,
        ) as exc:
            logger.debug(
                "Interaction policy request failed; using local fallback: %s",
                exc,
            )
            return self._static_interaction_policy()

    async def _read_interaction_policy_response(
        self, response: Any, cache_key: tuple[str | None, str | None]
    ) -> dict[str, Any]:
        """Turn an interaction-policy HTTP response into a normalized policy."""
        if response.status == 304:
            cached_policy = self._cached_interaction_policy(cache_key)
            if cached_policy is not None:
                return cached_policy
            raise CloudServiceError(
                "Interaction policy cache miss for backend 304 response"
            )

        if response.status >= 400:
            error_text = await async_text_from_response(response, truncate=True)
            raise CloudServiceError(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                "Interaction policy request failed: "
                f"{safe_http_error_summary(response.status, error_text)}"
            )

        try:
            payload = await async_json_from_response(response)
        except Exception as exc:
            raise CloudServiceError(
                "Interaction policy endpoint returned non-JSON response"
            ) from exc

        policy = self._normalize_interaction_policy_payload(payload)
        self._cache_interaction_policy(
            cache_key=cache_key,
            policy=policy,
            etag=response.headers.get("ETag"),
        )
        return policy

    def _resolve_local_storage_path(self, override: str | None) -> Path:
        """Determine the root path for local fallback storage."""

        candidates: list[str | None] = [
            override,
            os.getenv("TRAIGENT_RESULTS_FOLDER"),
        ]

        for candidate in candidates:
            if candidate:
                return Path(candidate).expanduser().resolve()

        return (Path.home() / ".traigent").expanduser().resolve()

    # === Rate Limiting & Security ===

    async def _check_rate_limit(self) -> None:
        """Check and enforce rate limiting.

        Raises:
            CloudServiceError: If rate limit is exceeded
        """
        if not self.enable_rate_limiting:
            return

        current_time = time.time()

        # Clean old timestamps
        self._rate_limit_timestamps = [
            t
            for t in self._rate_limit_timestamps
            if current_time - t < self.rate_limit_period
        ]

        # Check if rate limit exceeded
        if len(self._rate_limit_timestamps) >= self.rate_limit_calls:
            wait_time = self.rate_limit_period - (
                current_time - self._rate_limit_timestamps[0]
            )
            raise CloudServiceError(
                f"Rate limit exceeded. Please wait {wait_time:.1f} seconds before making another request."
            )

        # Add current timestamp
        self._rate_limit_timestamps.append(current_time)

    def _generate_request_nonce(self) -> str:
        """Generate a unique nonce for request tracking.

        Returns:
            Unique nonce string
        """
        # Clean old nonces if too many
        if len(self._request_nonces) >= self._max_nonces:
            # Keep only recent half
            to_remove = len(self._request_nonces) // 2
            for _ in range(to_remove):
                self._request_nonces.pop()

        nonce = secrets.token_urlsafe(32)
        self._request_nonces.add(nonce)
        return nonce

    def _register_security_session(
        self,
        session_id: str,
        user_id: str | None,
        metadata: dict[str, Any],
    ) -> str:
        """Register session with security manager and return issued token."""
        try:
            _, session_token = self._security_sessions.create_session(
                user_id=user_id or "anonymous",
                metadata=metadata,
                session_id=session_id,
            )
        except Exception as exc:
            logger.warning(
                "Security session registration failed for %s: %s", session_id, exc
            )
            session_token = secrets.token_urlsafe(32)

        self._session_credentials[session_id] = session_token
        return cast(str, session_token)

    def _revoke_security_session(self, session_id: str) -> None:
        """Revoke a session from the security manager and clear cached token."""
        try:
            self._security_sessions.revoke_session(session_id)
        except Exception as exc:
            logger.debug("Security session revoke failed for %s: %s", session_id, exc)
        finally:
            self._session_credentials.pop(session_id, None)

    def get_session_token(self, session_id: str) -> str | None:
        """Return the cached session token for the given session, if available."""
        return self._session_credentials.get(session_id)

    def validate_session_token(self, session_id: str, token: str) -> bool:
        """Validate a session token using the security manager."""
        try:
            return (
                self._security_sessions.validate_session(session_id, token) is not None
            )
        except Exception as exc:
            logger.debug(
                "Security session validation failed for %s: %s", session_id, exc
            )
            return False

    # === Context Manager Support ===

    async def _retire_primary_pool(self) -> None:
        """Make room for a new primary pool without orphaning the current one."""
        primary = self._session
        if primary is None:
            return
        self._session = None
        self._detach_session_finalizer()
        if _session_is_closed(primary):
            return
        owner = getattr(primary, "_loop", None)
        if not isinstance(owner, asyncio.AbstractEventLoop):
            await primary.close()
        elif owner is asyncio.get_running_loop():
            await primary.close()
        elif not owner.is_closed():
            # Still serving another live loop: keep it as that loop's pool.
            self._loop_pools()[id(owner)] = (weakref.ref(owner), primary)
        else:
            self._dispose_pool(primary, self.__class__.__name__)

    async def __aenter__(self) -> "BackendIntegratedClient":
        """Async context manager entry."""
        if cloud_backend_egress_disabled(self.no_egress):
            return self
        # Fail closed on an unusable backend URL: the placeholder origin set in
        # __init__ must never be dialed, and auth.get_headers() below may POST
        # to /keys/validate. Return an inert client with no transport.
        if getattr(self, "_url_invalid", False) is True:
            return self
        if AIOHTTP_AVAILABLE:
            # Authentication is checked here, but its headers are never kept as
            # session defaults (#2716): a pooled session outlives credential
            # changes, so every request sends its current credentials per request.
            # B4 ROUND 4: ``AuthenticationError`` must propagate -- a
            # backend-rejected key must NEVER produce an authenticated session.
            # Other exceptions (e.g. Edge Analytics mode without a key) continue.
            try:
                await self.auth_manager.auth.get_headers()
            except (AuthenticationError, _TelemetryAuthSuppressed):
                raise
            except Exception as e:
                # In Edge Analytics mode or when no API key is available, continue without auth
                logger.debug(f"No authentication available for context manager: {e}")

            # Non-credential session defaults only.
            headers: dict[str, str] = {
                "X-Request-ID": self._generate_request_nonce(),
                "X-Client-Version": "2.0.0",
            }
            if self._pool_for_loop(asyncio.get_running_loop()) is not None:
                # Keep the running loop's pool: in-flight requests may be using it.
                return self
            await self._retire_primary_pool()
            self._session = gate_session(
                aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=self.timeout),
                    # Session-default headers are long-lived: never freeze a
                    # traceparent/tracestate into them (stale span context).
                    # Trace context travels only on per-request headers.
                    headers=_strip_trace_context_headers(headers),
                    trust_env=True,
                ),
                origins=client_origins(self),
                optimization_only=oo_egress.explicit_of(self),
            )
            self._register_session_finalizer(self._session)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close(_reason="context-exit")

    async def _build_http_session(self) -> AioClientSession:
        """Build an authenticated aiohttp session on the running loop (fail closed)."""

        if not AIOHTTP_AVAILABLE:
            raise CloudServiceError(
                "Client session not initialized and aiohttp not available"
            )

        # B4 ROUND 4: Fail closed on authentication errors. Previously, this
        # block caught any exception from ``get_headers()`` and silently
        # rebuilt headers from the raw stored API key (or from the
        # private ``_get_api_key_headers()`` helper) -- defeating the
        # round-3 fail-closed change in ``AuthManager.get_auth_headers()``
        # because the backend-rejected key would still be shipped on the
        # wire as ``X-API-Key`` / ``Authorization``.
        #
        # Now: ``AuthenticationError`` (and its ``InvalidCredentialsError``
        # subclass) propagates so the caller sees the rejection. Other
        # unexpected errors are surfaced as ``CloudServiceError`` rather
        # than silently swallowed -- still fail-closed for auth, but
        # without losing diagnostic context.
        # The credential check stays fail closed, but the headers it returns are
        # never session defaults (#2716): this session is pooled and outlives a
        # credential change, so each request sends its current credentials.
        try:
            await self.auth_manager.auth.get_headers()
        except (AuthenticationError, _TelemetryAuthSuppressed):
            # Do NOT fall back to raw-key headers. Re-raise so callers
            # see the auth failure instead of getting a session that
            # silently emits a rejected key.
            raise
        except Exception as exc:
            logger.warning(
                "Could not get auth headers (%s)",
                type(exc).__name__,
            )
            raise CloudServiceError(
                f"Failed to build authenticated session ({type(exc).__name__})"
            ) from None
        defaults = {"Content-Type": _JSON_CONTENT_TYPE, "User-Agent": _SDK_USER_AGENT}

        return gate_session(
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                # Non-credential defaults only (see above).
                headers=defaults,
                trust_env=True,
            ),
            origins=client_origins(self),
            optimization_only=oo_egress.explicit_of(self),
        )

    def _loop_pools(self) -> dict[int, tuple[weakref.ref[Any], Any]]:
        """Pools for event loops other than the primary pool's (id(loop) -> ...)."""
        pools = self.__dict__.get("_extra_loop_pools")
        if pools is None:
            pools = self.__dict__["_extra_loop_pools"] = {}
            # GC cleanup for secondary pools (captures the dict, not ``self``).
            weakref.finalize(self, _dispose_pool_map, pools, self.__class__.__name__)
        return cast(dict[int, tuple[weakref.ref[Any], Any]], pools)

    @staticmethod
    def _dispose_pool(session: Any, owner: str) -> None:
        """Close a pool without awaiting on a loop we may not be running on."""
        if not _session_is_closed(session):
            _finalize_aiohttp_session(session, owner)

    def _purge_dead_pools(self) -> None:
        """Drop pools whose loop is gone/closed; close them without awaiting."""
        primary = self._session
        if primary is not None:
            primary_loop = getattr(primary, "_loop", None)
            if _session_is_closed(primary) or (
                isinstance(primary_loop, asyncio.AbstractEventLoop)
                and primary_loop.is_closed()
            ):
                self._session = None
                self._detach_session_finalizer()
                self._dispose_pool(primary, self.__class__.__name__)
        pools = self._loop_pools()
        for key, (loop_ref, session) in list(pools.items()):
            loop = loop_ref()
            if loop is None or loop.is_closed() or _session_is_closed(session):
                pools.pop(key, None)
                self._dispose_pool(session, self.__class__.__name__)

    def _pool_for_loop(self, loop: asyncio.AbstractEventLoop) -> Any:
        """The usable pool owned by ``loop`` (primary or per-loop), else None."""
        primary = self._session
        if primary is not None and not _session_is_closed(primary):
            owner = getattr(primary, "_loop", None)
            if not isinstance(owner, asyncio.AbstractEventLoop) or owner is loop:
                return primary
        entry = self._loop_pools().get(id(loop))
        if (
            entry is not None
            and entry[0]() is loop
            and not _session_is_closed(entry[1])
        ):
            return entry[1]
        return None

    async def _ensure_session(self) -> AioClientSession:
        """Return the authenticated session owned by the *running* event loop.

        One pool per event loop: a session is never handed to a loop that did
        not create it. Pools of closed loops are discarded.
        """

        self._raise_if_backend_egress_disabled("backend request")
        loop = asyncio.get_running_loop()
        self._purge_dead_pools()
        pool = self._pool_for_loop(loop)
        if pool is not None:
            return cast(AioClientSession, pool)

        session = await self._build_http_session()
        pool = self._pool_for_loop(loop)  # another task on this loop won the race
        if pool is not None:
            await session.close()
            return cast(AioClientSession, pool)

        primary = self._session
        primary_owner = getattr(primary, "_loop", None) if primary is not None else None
        primary_dead = (
            primary is None
            or _session_is_closed(primary)
            or (
                isinstance(primary_owner, asyncio.AbstractEventLoop)
                and primary_owner.is_closed()
            )
        )
        if primary_dead:
            if primary is not None:
                self._detach_session_finalizer()
                self._dispose_pool(primary, self.__class__.__name__)
            self._session = session
            self._register_session_finalizer(session)
        else:
            self._loop_pools()[id(loop)] = (weakref.ref(loop), session)
        return session

    def _raise_if_backend_egress_disabled(self, operation: str) -> None:
        """Fail closed before any backend HTTP request."""

        if getattr(self, "_url_invalid", False) is True:
            raise CloudEgressBlockedError(operation)
        raise_if_cloud_egress_disabled(operation, no_egress=self.no_egress)

    def _backend_url_for_send(self, url: str, operation: str) -> str:
        """Recheck egress after preflight, while evaluating the HTTP call's URL."""
        self._raise_if_backend_egress_disabled(operation)
        return url

    async def _reset_http_session(self, reason: str | None = None) -> None:
        """Close and discard the running loop's aiohttp session."""

        loop = asyncio.get_running_loop()
        session = self._pool_for_loop(loop)
        if session is None:
            return
        if session is self._session:
            self._session = None
            self._detach_session_finalizer()
        else:
            self._loop_pools().pop(id(loop), None)
        try:
            if _session_is_closed(session):
                return
            await session.close()
            # On shutdown/context-exit paths, give the event loop time to run
            # the connector's cleanup callbacks (especially for HTTPS/SSL).
            # Without this, asyncio.run() may tear down the loop before the
            # underlying TCP transport is fully closed, producing the
            # "Unclosed client session" ResourceWarning.
            # Skip the delay on retry/error paths to avoid adding 250ms
            # on every transient reset.
            if reason in ("shutdown", "context-exit"):
                await asyncio.sleep(0.25)
        except Exception as exc:  # pragma: no cover - defensive cleanup
            logger.debug(
                "Error closing backend HTTP session%s: %s",
                f" ({reason})" if reason else "",
                exc,
            )

    async def close(self, *, _reason: str = "shutdown") -> None:
        """Close every pool: this loop's awaited, other loops' disposed safely."""

        await self._reset_http_session(_reason)
        owner = self.__class__.__name__
        for _key, (_ref, session) in list(self._loop_pools().items()):
            self._dispose_pool(session, owner)
        self._loop_pools().clear()
        primary = self._session
        if primary is not None:  # primary owned by a different loop
            self._session = None
            self._detach_session_finalizer()
            self._dispose_pool(primary, owner)

    def _register_session_finalizer(self, session: AioClientSession) -> None:
        self._detach_session_finalizer()
        if _is_real_aiohttp_session(session):
            self._session_finalizer = weakref.finalize(
                self,
                _finalize_aiohttp_session,
                session,
                self.__class__.__name__,
            )

    def _detach_session_finalizer(self) -> None:
        finalizer = getattr(self, "_session_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
            self._session_finalizer = None

    # === Delegated Operations ===
    # The following methods delegate to the refactored sub-modules

    # Privacy Operations
    async def create_privacy_optimization_session(
        self,
        function_name: str,
        configuration_space: dict[str, Any],
        objectives: list[str],
        dataset_metadata: dict[str, Any],
        max_trials: int = 50,
        user_id: str | None = None,
        *,
        dataset: Any = None,
        dataset_id: str | None = None,
    ) -> tuple[str, str, str]:
        """Create privacy-first optimization session.
        Delegates to privacy_operations module."""
        return cast(
            tuple[str, str, str],
            await self._privacy_ops.create_privacy_optimization_session(
                function_name,
                configuration_space,
                objectives,
                dataset_metadata,
                max_trials,
                user_id,
                dataset=dataset,
                dataset_id=dataset_id,
            ),
        )

    async def _deprecated_create_privacy_optimization_session(
        self,
        function_name: str,
        configuration_space: dict[str, Any],
        objectives: list[str],
        dataset_metadata: dict[str, Any],
        max_trials: int = 50,
        user_id: str | None = None,
        *,
        dataset: Any = None,
        dataset_id: str | None = None,
    ) -> tuple[str, str, str]:
        """Compatibility shim for legacy tests expecting the deprecated method name."""

        logger.warning(
            "_deprecated_create_privacy_optimization_session is deprecated; use create_privacy_optimization_session"
        )
        return await self.create_privacy_optimization_session(
            function_name,
            configuration_space,
            objectives,
            dataset_metadata,
            max_trials,
            user_id,
            dataset=dataset,
            dataset_id=dataset_id,
        )

    async def get_next_privacy_trial(
        self,
        session_id: str,
        previous_results: list[TrialResultSubmission] | None = None,
    ) -> TrialSuggestion | None:
        """Get next trial suggestion for privacy-first optimization.
        Delegates to privacy_operations module."""
        return cast(
            TrialSuggestion | None,
            await self._privacy_ops.get_next_privacy_trial(
                session_id, previous_results
            ),
        )

    async def submit_privacy_trial_results(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
        metrics: dict[str, float],
        duration: float,
        error_message: str | None = None,
    ) -> bool:
        """Submit trial results for privacy-first optimization.
        Delegates to privacy_operations module."""
        return cast(
            bool,
            await self._privacy_ops.submit_privacy_trial_results(
                session_id, trial_id, config, metrics, duration, error_message
            ),
        )

    # Reserved Cloud Operations
    async def start_agent_optimization(
        self,
        agent_spec: AgentSpecification,
        dataset: Dataset,
        configuration_space: dict[str, Any],
        objectives: list[str],
        max_trials: int = 50,
        user_id: str | None = None,
    ) -> AgentOptimizationResponse:
        """Start reserved cloud agent optimization.
        Delegates to cloud_operations module."""
        return cast(
            AgentOptimizationResponse,
            await self._cloud_ops.start_agent_optimization(
                agent_spec,
                dataset,
                configuration_space,
                objectives,
                max_trials,
                user_id,
            ),
        )

    async def execute_agent(
        self,
        agent_spec: AgentSpecification,
        input_data: dict[str, Any],
        config_overrides: dict[str, Any] | None = None,
    ) -> AgentExecutionResponse:
        """Execute agent through the reserved cloud path.
        Delegates to cloud_operations module."""
        return cast(
            AgentExecutionResponse,
            await self._cloud_ops.execute_agent(
                agent_spec, input_data, config_overrides
            ),
        )

    # Session Operations
    def create_session(
        self,
        function_name: str,
        search_space: dict[str, Any],
        optimization_goal: str = "maximize",
        metadata: dict[str, Any] | None = None,
        objectives: list[Any] | None = None,
        default_config: dict[str, Any] | None = None,
        promotion_policy: dict[str, Any] | None = None,
        tvl_governance: dict[str, Any] | None = None,
        warm_start_from: str | None = None,
        artifact_fingerprints: dict[str, str | None] | None = None,
        fingerprint_meta: dict[str, Any] | None = None,
        evaluator_id: str | None = None,
        evaluator_definition_id: str | None = None,
        smart_pruning: dict[str, Any] | None = None,
        cost_limit: float | None = None,
        optimization_strategy: dict[str, Any] | None = None,
        agent_key: str | None = None,
        run_title: str | None = None,
        run_description: str | None = None,
        task_type: str | None = None,
        dataset_id: str | None = None,
        evaluator_id_source: EvaluatorIdSource | None = None,
        content_identity: dict[str, Any] | None = None,
        content_less: Any = None,
        crew_declaration: Any = None,
        evaluator_code_digest: str | None = None,
        snapshot_g1_required: bool = False,
        snapshot_g1_deadline_days: int | None = None,
        evaluation_examples: Any = None,
    ) -> SessionCreationResult:
        """Synchronous wrapper for creating a session.
        Delegates to session_operations module. Phase 8: objectives are
        METRIC names for the typed contract; promotion_policy/tvl_governance
        are the content-free governance wire (RFC 0001 P8)."""
        return self._session_ops.create_session(
            function_name,
            search_space,
            optimization_goal,
            metadata,
            objectives=objectives,
            default_config=default_config,
            promotion_policy=promotion_policy,
            tvl_governance=tvl_governance,
            warm_start_from=warm_start_from,
            artifact_fingerprints=artifact_fingerprints,
            fingerprint_meta=fingerprint_meta,
            evaluator_id=evaluator_id,
            evaluator_definition_id=evaluator_definition_id,
            smart_pruning=smart_pruning,
            cost_limit=cost_limit,
            optimization_strategy=optimization_strategy,
            agent_key=agent_key,
            run_title=run_title,
            run_description=run_description,
            task_type=task_type,
            dataset_id=dataset_id,
            evaluator_id_source=evaluator_id_source,
            content_identity=content_identity,
            content_less=content_less,
            crew_declaration=crew_declaration,
            evaluator_code_digest=evaluator_code_digest,
            snapshot_g1_required=snapshot_g1_required,
            snapshot_g1_deadline_days=snapshot_g1_deadline_days,
            evaluation_examples=evaluation_examples,
        )

    async def finalize_session(
        self,
        session_id: str,
        include_full_history: bool = False,
        certified_selection: dict[str, Any] | None = None,
        session_aggregation: dict[str, Any] | None = None,
        optimization_outcome: OptimizationOutcome | None = None,
        stop_reason: str | None = None,
    ) -> OptimizationFinalizationResponse:
        """Finalize optimization session and get results.
        Delegates to session_operations module. Phase 8: an optional
        client-attested certified-selection report (content-free).
        Traigent#1720/#1724 (g2:agg-summary): an optional content-free
        session-level rollup, threaded the same way."""
        return await self._session_ops.finalize_session(
            session_id,
            include_full_history,
            certified_selection=certified_selection,
            session_aggregation=session_aggregation,
            optimization_outcome=optimization_outcome,
            stop_reason=stop_reason,
        )

    async def delete_session(self, session_id: str, cascade: bool = True) -> bool:
        """Delete optimization session and optionally related data.
        Delegates to session_operations module."""
        return cast(bool, await self._session_ops.delete_session(session_id, cascade))

    def finalize_session_sync(
        self,
        session_id: str,
        include_full_history: bool = False,
        certified_selection: dict[str, Any] | None = None,
        session_aggregation: dict[str, Any] | None = None,
        optimization_outcome: OptimizationOutcome | None = None,
        stop_reason: str | None = None,
    ) -> OptimizationFinalizationResponse | None:
        """Synchronous wrapper for finalize_session.
        Delegates to session_operations module."""
        return self._session_ops.finalize_session_sync(
            session_id,
            include_full_history,
            certified_selection=certified_selection,
            session_aggregation=session_aggregation,
            optimization_outcome=optimization_outcome,
            stop_reason=stop_reason,
        )

    def delete_session_sync(self, session_id: str, cascade: bool = True) -> bool:
        """Synchronous wrapper for delete_session.
        Delegates to session_operations module."""
        return cast(bool, self._session_ops.delete_session_sync(session_id, cascade))

    def get_active_sessions(self) -> dict[str, OptimizationSession]:
        """Get all active optimization sessions.
        Delegates to session_operations module."""
        return cast(
            dict[str, OptimizationSession], self._session_ops.get_active_sessions()
        )

    def get_session_mapping(self, session_id: str) -> SessionExperimentMapping | None:
        """Get session to experiment mapping.
        Delegates to session_operations module."""
        return self._session_ops.get_session_mapping(session_id)

    def _get_sync_auth_headers(self, target: str = "backend") -> dict[str, str]:
        """Return auth headers for sync request paths.

        Uses the async auth manager to preserve the canonical header-generation
        path, including JWT refresh behavior when available.

        B4 ROUND 5: Fail closed on auth header generation. Previously this
        method caught every exception from ``get_headers()`` (including
        ``AuthenticationError`` raised by the round-3 fail-closed check in
        ``AuthManager.get_auth_headers()``) and returned bare default
        headers (``Content-Type`` + ``User-Agent``). The caller --
        ``upload_example_features()`` -- then issued an UNAUTHENTICATED
        ``requests.post`` to the backend, defeating round-3/round-4 closure
        of the auth chain.

        After round 5:

        * ``AuthenticationError`` propagates so the caller surfaces the
          backend rejection instead of silently shipping an unauthenticated
          request.
        * Any other unexpected failure is re-raised as ``CloudServiceError``
          so callers cannot mistake "header generation blew up" for
          "everything is fine, here are default headers".
        * The bare ``default_headers`` short-circuit only fires when there
          is *legitimately* no auth manager available (e.g. Edge Analytics
          mode); in that case the caller decides whether to proceed.
        """
        default_headers = {
            "Content-Type": _JSON_CONTENT_TYPE,
            "User-Agent": _SDK_USER_AGENT,
        }
        # B4 ROUND 6: Tighten the default-headers short-circuit. The bare
        # defaults are ONLY a legitimate response when the caller is
        # operating without any auth manager (e.g. anonymous Edge mode).
        # If we have an auth manager but its ``.auth`` is missing or
        # lacks ``get_headers``, that is an internal inconsistency -- not
        # a license to ship an unauthenticated request. Surface it as a
        # ``CloudServiceError`` so the caller fails closed instead.
        if getattr(self, "auth_manager", None) is None:
            # Anonymous Edge mode bypasses AuthManager._add_common_headers, so
            # inject the active trace context here (no-op when unavailable).
            _inject_trace_context(default_headers)
            return default_headers
        auth = getattr(self.auth_manager, "auth", None)
        if auth is None or not hasattr(auth, "get_headers"):
            raise CloudServiceError(
                "auth manager is in an invalid state; cannot construct auth headers"
            )

        async def _get_headers_async() -> dict[str, str]:
            return cast(dict[str, str], await auth.get_headers(target=target))

        def _run_in_new_loop() -> dict[str, str]:
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(_get_headers_async())
            finally:
                new_loop.close()

        try:
            # Detect the loop first so a RuntimeError raised by the header work
            # is not mistaken for "no running loop" (#3144).
            try:
                asyncio.get_running_loop()
                in_running_loop = True
            except RuntimeError:
                in_running_loop = False

            if in_running_loop:
                run: Callable[[], dict[str, str]] = _run_in_new_loop
                if _telemetry_key_validation.get():
                    run = partial(_telemetry_key_validation_context().run, run)
                headers = run_in_thread_with_timeout(run, min(self.timeout, 30.0))
            else:
                # Private loop: asyncio.run would clear a loop the caller had set
                # on this thread (#3143).
                headers = _run_on_private_loop(_get_headers_async())
        except (AuthenticationError, _TelemetryAuthSuppressed):
            # Re-raise: a backend-rejected key must NEVER be downgraded to a
            # silent unauthenticated POST. Callers (e.g.
            # ``upload_example_features``) catch this and abort before any
            # network I/O happens.
            raise
        except Exception as exc:
            # Unexpected header-generation failures: surface as
            # ``CloudServiceError`` rather than swallow into default headers.
            logger.warning(
                "Sync auth header generation failed; refusing to send "
                "unauthenticated request (%s)",
                type(exc).__name__,
            )
            raise CloudServiceError(
                f"Failed to build sync auth headers ({type(exc).__name__})"
            ) from None

        merged_headers = dict(headers or {})
        merged_headers.setdefault("Content-Type", _JSON_CONTENT_TYPE)
        merged_headers.setdefault("User-Agent", _SDK_USER_AGENT)
        project_id = read_optional_project_env()
        if project_id:
            merged_headers.setdefault("X-Project-Id", project_id)
        return merged_headers

    def _build_feature_upload_url(self, experiment_run_id: str) -> str | None:
        """Return a sanitized feature-upload URL for the configured backend API."""
        parsed = urlparse(self.api_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            logger.debug(
                "Skipping example feature upload because api_base_url is invalid: %s",
                self.api_base_url,
            )
            return None

        if (
            parsed.username
            or parsed.password
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            logger.debug(
                "Skipping example feature upload because api_base_url contains unsupported URL components"
            )
            return None

        try:
            encoded_run_id = quote_path_segment(experiment_run_id)
        except ValueError:  # silent-ok: warned; returning None means "upload skipped"
            logger.warning(
                "Skipping example feature upload: the experiment run id is not "
                "a valid identifier."
            )
            return None

        project = self._feature_upload_project(experiment_run_id)
        if project is None:
            return None

        upload_path = (
            f"{parsed.path.rstrip('/')}/projects/{project}/example-scoring/"
            f"{encoded_run_id}/features"
        )
        return cast(
            str,
            urlunparse(
                parsed._replace(path=upload_path, params="", query="", fragment="")
            ),
        )

    def _feature_upload_project(self, experiment_run_id: str) -> str | None:
        """Encoded project segment for a run's feature upload, or None to skip it.

        Uploads go to the project the backend reports for the run's session.
        Without one, or when sessions report different projects for the run,
        the upload is skipped.
        """
        with self._active_sessions_lock:
            session_projects = {
                str(metadata["project_id"]).strip()
                for metadata in (
                    session.metadata for session in self._active_sessions.values()
                )
                if "experiment_run_id" in metadata
                and metadata["experiment_run_id"] == experiment_run_id
                and "project_id" in metadata
                and metadata["project_id"]
            } - {""}
        if len(session_projects) > 1:
            logger.warning(
                "Skipping example feature upload: sessions report different "
                "projects for this run."
            )
            return None
        project = session_projects.pop() if session_projects else ""
        try:
            return quote_scope_segment(project, field="project_id")
        except ValueError:  # silent-ok: warned below; None means "upload skipped"
            pass
        if not getattr(self, "_feature_upload_project_warned", False):
            self._feature_upload_project_warned = True
            logger.warning(
                "Skipping example feature upload: the backend reported no project "
                "for this run's session."
            )
        return None

    def _best_config_project_header(self) -> dict[str, str]:
        """``X-Project-Id`` for a flat best-config call; empty when no project is set.

        An explicitly passed blank project raises before any request; with none
        configured no header is sent and the backend decides.
        """
        return project_header_for(
            self.project_id,
            lambda: CloudServiceError(BEST_CONFIG_PROJECT_BLANK),
        )

    @staticmethod
    def _raise_if_project_context_required(response: Any) -> None:
        """Map the closed 422 ``PROJECT_CONTEXT_REQUIRED`` to a fixed-text error."""
        body: Any = None
        if response.status_code == 422:
            try:
                body = json_from_response(response)
            except Exception:  # noqa: BLE001 - not the closed envelope
                body = None
        if is_project_context_required(response.status_code, body):
            raise CloudServiceError(
                PROJECT_CONTEXT_REQUIRED_MESSAGE
            )  # no-echo-ok: module constant fixed text

    def _build_best_config_url(self, config_id: str | None = None) -> str | None:
        """Return a sanitized best-config URL for the configured backend API."""
        parsed = urlparse(self.api_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        if (
            parsed.username
            or parsed.password
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            return None

        best_config_path = f"{parsed.path.rstrip('/')}/best-configs"
        if config_id:
            best_config_path = f"{best_config_path}/{quote(config_id, safe='')}"
        return cast(
            str,
            urlunparse(
                parsed._replace(path=best_config_path, params="", query="", fragment="")
            ),
        )

    @staticmethod
    def _extract_backend_data(response: Any) -> dict[str, Any]:
        try:
            payload = json_from_response(response)
        except Exception as exc:  # noqa: BLE001
            raise CloudServiceError("Backend returned a non-JSON response") from exc
        if not isinstance(payload, dict):
            raise CloudServiceError("Backend returned an invalid JSON response")
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            raise CloudServiceError("Backend response data was not an object")
        return data

    @staticmethod
    def _stale_head_error_from_response(
        response: Any,
        *,
        expected_head_generation: int,
        agent_id: str | None,
        environment: str | None,
    ) -> Exception | None:
        """Map a stale-head 409 body to the typed error, or None if it is not one.

        A 409 for any other reason (or a body that cannot be read) falls through
        to the generic rejection path, so an ambiguous response is never treated
        as a clean outcome.
        """
        from traigent.core.best_config_runtime import CloudBestConfigStaleHeadError

        body: Any = None
        try:
            body = json_from_response(response)
        except Exception as exc:  # noqa: BLE001
            # Not a readable stale-head body: the caller raises the generic
            # rejection for this 409, so the failure is still surfaced.
            logger.warning("Best-config 409 body was not readable JSON: %s", exc)
        if not isinstance(body, dict):
            return None
        if (body.get("code") or body.get("error_code")) != _STALE_HEAD_ERROR_CODE:
            return None
        current = body.get("current_generation")
        if isinstance(current, bool) or not isinstance(current, int):
            return None
        expected = body.get("expected_generation")
        if isinstance(expected, bool) or not isinstance(expected, int):
            expected = expected_head_generation
        # Fixed SDK-authored message (constructor default); the backend message
        # can echo customer text and is never forwarded (#2552).
        return CloudBestConfigStaleHeadError(
            current_generation=current,
            expected_generation=expected,
            agent_id=agent_id,
            environment=environment,
        )

    def _build_agent_head_url(
        self, agent_ref: str, resource: str = "best-config-head"
    ) -> str | None:
        """Sanitized project-level head URL of one agent, or None if it cannot be built.

        ``<api base>/projects/{project_id}/agents/{agent_ref}/best-config-head``. The
        project is the client's configured project (``project_id`` or the project
        environment variable), never an ``X-Project-Id`` header; without one there is
        no URL, so the head read fails closed.
        """
        project = (self.project_id or read_optional_project_env() or "").strip()
        if not project:
            return None
        parsed = urlparse(self.api_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        if (
            parsed.username
            or parsed.password
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            return None
        path = (
            f"{parsed.path.rstrip('/')}/projects/{quote(project, safe='')}"
            f"/agents/{quote(agent_ref, safe='/')}/{resource}"
        )
        return cast(
            str,
            urlunparse(parsed._replace(path=path, params="", query="", fragment="")),
        )

    def fetch_agent_head_generation_sync(
        self, agent_id: str, *, environment: str | None = None
    ) -> int:
        """Read an agent's current head generation (0 if never promoted)."""
        self._raise_if_backend_egress_disabled(_OP_FETCH_AGENT_HEAD)
        oo_egress.assert_closed_ids(
            "agent_head_fetch",
            agent_id,
            environment,
            explicit=oo_egress.policy_of(self),
        )
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests is required
            raise CloudServiceError(REQUESTS_IS_UNAVAILABLE) from exc

        url = self._build_agent_head_url(agent_id)
        if not url:
            raise CloudServiceError("Backend agent-head URL is invalid")

        headers = self._get_sync_auth_headers(target="backend")
        # second, credential-scoped check now that the final headers are known
        oo_egress.assert_closed_ids(
            "agent_head_fetch",
            agent_id,
            environment,
            explicit=oo_egress.policy_of(self, headers, url),
        )
        params = {"environment": environment} if environment else None

        def _get_head() -> Any:
            try:
                preflight_requests("GET", url, params=params)
                response = (
                    requests.get(  # nosec B113 - timeout is provided
                        url,
                        params=params,
                        headers=headers,
                        timeout=min(self.timeout, 30.0),
                        allow_redirects=False,
                        stream=True,  # body is read through the response cap
                    )
                    if not is_backend_offline()
                    else None
                )
                if response is None:
                    return None
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                ConnectionError,
                TimeoutError,
            ) as exc:
                raise _SyncBackendTransientError(
                    transport_failed_message(AGENT_HEAD_FETCH, exc)
                ) from None
            _raise_for_transient_backend_response(response, AGENT_HEAD_FETCH)
            _buffer_streamed_body(response, AGENT_HEAD_FETCH)
            return response

        response = _run_sync_backend_request_with_retry(
            AGENT_HEAD_FETCH, _get_head, self.max_retries
        )
        if response is None:
            raise CloudEgressBlockedError(
                _OP_FETCH_AGENT_HEAD
            )  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
        _refuse_redirect_response(response, AGENT_HEAD_FETCH)
        if response.status_code >= 400:
            raise CloudServiceError(  # no-echo-ok: HTTP status and closed error code only, no body text
                f"Agent-head fetch rejected: "
                f"{safe_http_error_summary(response.status_code, read_error_text_safely(response))}"
            )
        generation = self._extract_backend_data(response).get("generation")
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise CloudServiceError("Agent-head response carried no integer generation")
        if generation < 0:
            raise CloudServiceError("Agent-head response carried a negative generation")
        return generation

    @staticmethod
    def _head_refusal_from_response(
        response: Any,
        *,
        best_config: dict[str, Any] | None = None,
    ) -> Exception:
        """Map a protected-path error response to a typed, content-free exception.

        Only the closed ``error_code`` of the Schema refusal envelope is read, and only
        when it is one of the closed codes; nothing else of the body is kept or echoed.
        A body outside the closed envelope maps to ``UNRECOGNIZED`` (status only).
        ``head_generation_stale`` maps to its own type and is never retried here.
        """
        from traigent.core.best_config_runtime import (
            CloudBestConfigHeadRefusedError,
            CloudBestConfigHeadStaleError,
            HeadRefusalCode,
        )

        status = getattr(response, "status_code", None)
        status = (
            status if isinstance(status, int) and not isinstance(status, bool) else None
        )
        code = HeadRefusalCode.UNRECOGNIZED
        try:
            body = json_from_response(response)
        except Exception:  # noqa: BLE001  # silent-ok: unreadable body is the UNRECOGNIZED refusal below
            body = None
        # Full closed envelope (best_config_head_refusal_schema.json + the 409/500
        # branch schemas): exactly the four members, the fixed error/message text of
        # the code, and the HTTP status the Schema pairs with that code. Anything else
        # is UNRECOGNIZED, so a malformed body can never claim a typed refusal.
        if isinstance(body, dict) and set(body) == _HEAD_ENVELOPE_KEYS:
            raw = body.get("error_code")
            spec = _HEAD_REFUSAL_ENVELOPE.get(raw) if isinstance(raw, str) else None
            if (
                spec is not None
                and isinstance(raw, str)
                and body.get("success") is False
                and body.get("error") == spec[1]
                and body.get("message") == spec[2]
                and status == spec[0]
            ):
                code = HeadRefusalCode(raw)
        if code is HeadRefusalCode.HEAD_GENERATION_STALE:
            return CloudBestConfigHeadStaleError(
                status_code=status, best_config=best_config
            )
        return CloudBestConfigHeadRefusedError(
            code, status_code=status, best_config=best_config
        )

    def _protected_request(
        self,
        method: str,
        url: str,
        *,
        operation: str,
        use_env_proxy: bool = True,
        **kwargs: Any,
    ) -> Any:
        """One request of the content-less protected path, on a strict gated session.

        The session accepts only this URL's origin and refuses every redirect, so the
        ref and credentials cannot travel anywhere else. Transport failures surface as
        fixed text (no URL, no exception text). Its fixed-text errors are re-wrapped
        by the retry helper for the by-ref head GET, which reports its own operation text.

        This helper is itself the send site, so it fails closed on its own: ``no_egress``
        and offline mode are checked here, before any session is built, whoever calls it.
        """
        self._raise_if_backend_egress_disabled(operation)
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests is required
            raise CloudServiceError(REQUESTS_IS_UNAVAILABLE) from exc

        session = gate_session(requests.Session(), origins=[url], strict=True)
        if not use_env_proxy:
            # ``proxies=`` would leave ALL_PROXY in force.
            session.trust_env = False
        try:
            self._raise_if_backend_egress_disabled(operation)
            response = session.request(
                method,
                url,
                allow_redirects=False,
                timeout=min(self.timeout, 30.0),
                **kwargs,
                stream=True,  # body is read through the response cap
            )
            # Read the body here, inside the guard and before any status check, so a
            # mid-body failure is the same fixed-text transport failure as one while
            # connecting (an error body is kept truncated, never refused).
            prebuffer_requests_response(
                response, truncate=getattr(response, "status_code", 0) >= 400
            )
            return response
        except ResponseTooLargeError:
            # An oversize success body: fixed text, never the exception's own.
            raise_detached(
                CloudServiceError(f"{operation} failed (ResponseTooLargeError)")
            )
        except (requests.exceptions.RequestException, ConnectionError, TimeoutError):
            # RequestException also covers InvalidHeader / InvalidURL / MissingSchema,
            # whose text quotes the offending header or URL.
            raise_detached(CloudServiceError(f"{operation} transport failed"))
        finally:
            session.close()

    def fetch_agent_head_generation_by_ref_sync(
        self, agent_ref: str, *, environment: str
    ) -> int:
        """Read a content-less agent's head generation by its opaque ``agent_ref``.

        Contract: TraigentSchema ``optimization/best_config_head_endpoints.json``
        (``GET /api/v1/projects/{project_id}/agents/{agent_ref}/best-config-head?environment=``).
        Returns the generation (0 when never promoted). Any closed refusal raises
        ``CloudBestConfigHeadRefusedError``; any other failure raises
        ``CloudServiceError`` with fixed text. The caller captures this ONCE, at the
        start of the run.
        """
        from traigent.cloud import content_less as content_less_session
        from traigent.core.best_config_runtime import (
            CloudBestConfigHeadRefusedError,
            HeadRefusalCode,
        )

        self._raise_if_backend_egress_disabled(_OP_FETCH_AGENT_HEAD)
        if not content_less_session.is_well_formed_ref("agent", agent_ref):
            raise CloudBestConfigHeadRefusedError(HeadRefusalCode.HEAD_CAPTURE_INVALID)
        if environment not in content_less_session.ENVIRONMENTS:
            raise CloudBestConfigHeadRefusedError(HeadRefusalCode.HEAD_CAPTURE_INVALID)
        url = self._build_agent_head_url(agent_ref)
        if not url:
            raise CloudServiceError("Backend agent-head URL is invalid")
        headers = self._get_sync_auth_headers(target="backend")

        def _get_head() -> Any:
            response = self._protected_request(
                "GET",
                url,
                operation=AGENT_HEAD_FETCH,
                params={"environment": environment},
                headers=headers,
            )
            if (
                getattr(response, "status_code", None)
                in _SYNC_BACKEND_TRANSIENT_STATUSES
            ):
                # Release the connection before the retry; _protected_request already
                # read the (truncated) body.
                with closing_response(response):
                    raise _SyncBackendTransientError(
                        "Agent-head fetch returned a transient error",
                        status_code=response.status_code,
                        retry_after=_parse_retry_after(
                            getattr(response, "headers", None)
                        ),
                    )
            return response

        response = _run_sync_backend_request_with_retry(
            AGENT_HEAD_FETCH, _get_head, self.max_retries
        )
        if response.status_code >= 400:
            raise self._head_refusal_from_response(response)
        try:
            body = json_from_response(response)
        except Exception as exc:  # noqa: BLE001
            raise CloudServiceError("Agent-head response was not valid JSON") from exc
        data = body.get("data", body) if isinstance(body, dict) else None
        generation = data.get("generation") if isinstance(data, dict) else None
        if (
            not isinstance(data, dict)
            or data.get("agent_id") != agent_ref
            or data.get("environment") != environment
            or isinstance(generation, bool)
            or not isinstance(generation, int)
            or not 0 <= generation <= _MAX_HEAD_GENERATION
        ):
            raise CloudServiceError("Agent-head response did not match its contract")
        return generation

    def report_release_candidate_sync(
        self, agent_ref: str, body: dict[str, Any]
    ) -> tuple[int, Any]:
        """POST one release candidate; ``(status, parsed body or None)``.

        One attempt, on the strict gated session (no redirects). Refused before
        any request when egress is disabled, when the URL is neither https nor a
        loopback address, when there is no credential, or for an
        ``optimization_only`` workspace.
        """
        operation = "report release candidate"
        self._raise_if_backend_egress_disabled(operation)
        url = self._build_agent_head_url(agent_ref, "release-candidates")
        if not url:
            raise CloudServiceError(
                "Cannot build the release-candidate URL: a valid backend URL and a "
                "project (project_id or TRAIGENT_PROJECT_ID) are required"
            )
        # Before any credential is read.
        if not _is_https_or_loopback(url):
            raise CloudServiceError(
                "The release candidate is sent only over https, or to a loopback "
                "address"
            )
        headers = self._get_sync_auth_headers(target="backend")
        if not {"x-api-key", "authorization"} & {name.lower() for name in headers}:
            raise CloudServiceError(
                "No Traigent API key: set TRAIGENT_API_KEY or sign in first"
            )
        oo_egress.refuse_if_active(
            operation, explicit=oo_egress.policy_of(self, headers, url)
        )
        response = self._protected_request(
            "POST",
            url,
            operation=operation,
            json=body,
            headers=headers,
            # Plain http is loopback only here, so no environment proxy may see it.
            use_env_proxy=url.startswith("https:"),
        )
        try:
            payload = json_from_response(response)
        except Exception:  # noqa: BLE001  # silent-ok: the status alone classifies it
            payload = None
        return response.status_code, payload

    def _build_token_refs_url(self) -> str | None:
        """Sanitized ``<api base>/optimization/token-refs`` URL, or None if the base is unusable."""
        parsed = urlparse(self.api_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        if (
            parsed.username
            or parsed.password
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            return None
        path = f"{parsed.path.rstrip('/')}/optimization/token-refs"
        return cast(
            str,
            urlunparse(parsed._replace(path=path, params="", query="", fragment="")),
        )

    def issue_token_refs_sync(self, body: dict[str, Any]) -> tuple[int, Any]:
        """``POST /api/v1/optimization/token-refs``: one attempt; ``(status, parsed JSON | None)``.

        Same call as :meth:`issue_token_refs_with_retry_after_sync` without the retry hint.

        Contract: TraigentSchema ``optimization/token_refs_endpoints.json``. The body carries
        kinds and parent refs only (never a name); the caller (``traigent.labels.token_store``)
        interprets the status and body into closed codes, so nothing of the response is
        raised here. Idempotent by ``operation_key``, so a retry after any failure is safe.
        Transport failures surface as fixed text (``_protected_request``).

        Closed boundary: every failure leaves with fixed text as one of the three families
        the method could always raise: ``CloudEgressBlockedError`` (egress off),
        ``AuthenticationError`` (a backend-rejected key; subclasses collapse to the base)
        or ``CloudServiceError`` (everything else), with NO ``__cause__`` / ``__context__`` (also when this is called inside the caller's own
        ``except`` that holds a customer name). The body is snapshotted first and only the
        validated snapshot is sent.
        """
        status, payload, _retry_after = self.issue_token_refs_with_retry_after_sync(
            body
        )
        return status, payload

    def issue_token_refs_with_retry_after_sync(
        self, body: dict[str, Any]
    ) -> tuple[int, Any, float | None]:
        """One issuance attempt: ``(status, parsed JSON | None, retry_after_seconds | None)``.

        ``retry_after_seconds`` is the response's ``Retry-After`` header read as a finite
        number of seconds in ``[0, 3600]`` (``None`` when absent or unreadable); it is the
        only header value that leaves this method. The closed-boundary guarantees of
        :meth:`issue_token_refs_sync` are the same.
        """
        error: Exception
        try:
            return self._issue_token_refs_checked(body)
        except (CloudServiceError, CloudEgressBlockedError) as exc:
            error = exc  # this module's own fixed-text types keep their type
        except AuthenticationError:
            # ``_get_sync_auth_headers`` documents that a backend-rejected key propagates as
            # ``AuthenticationError`` so callers can ask for credentials; keep that family
            # (fixed text: the original may quote a header or key fragment).
            error = AuthenticationError("Token-refs issuance authentication failed")
        except Exception:  # noqa: BLE001 - closed boundary: nothing else may escape
            error = CloudServiceError("Token-refs issuance failed")
        # Raised outside the ``except`` block, then cleared AFTER the raise has chained (the
        # interpreter attaches the caller's handled exception as __context__ during the
        # raise); bare re-raise last (same pattern as token_store / fs_guard).
        try:
            raise error from None
        except Exception as raised:
            raised.__cause__ = None
            raised.__context__ = None
            raised.__suppress_context__ = True
            raise

    def _issue_token_refs_checked(
        self, body: dict[str, Any]
    ) -> tuple[int, Any, float | None]:
        snapshot = _plain_snapshot(body)
        if snapshot is _NOT_PLAIN or not _token_refs_body_is_closed(snapshot):
            # fixed text: the offending value (it may be a customer name) is never quoted
            raise CloudServiceError(
                "Token-refs request is not the closed contract shape"
            )
        self._raise_if_backend_egress_disabled("issue token refs")
        url = self._build_token_refs_url()
        if not url:
            raise CloudServiceError("Backend token-refs URL is invalid")
        headers = self._get_sync_auth_headers(target="backend")
        response = self._protected_request(
            "POST",
            url,
            operation="Token-refs issuance",
            json=snapshot,  # the validated private copy, never the caller's mutable dict
            headers=headers,
        )
        status = getattr(response, "status_code", None)
        try:
            payload = json_from_response(response)
        except Exception:  # noqa: BLE001  # silent-ok: an unreadable body is classified by status alone
            payload = None
        retry_after = _retry_after_seconds(getattr(response, "headers", None))
        return (status if isinstance(status, int) else 0), payload, retry_after

    def _publish_best_config_protected_sync(
        self,
        spec: dict[str, Any],
        *,
        environment: str | None,
        if_match: str | None,
        agent_ref: str,
        expected_head_generation: int,
    ) -> dict[str, Any]:
        """Protected (content-less) publish: both headers, one attempt, closed refusals.

        Never retried: a ``head_generation_stale`` refusal means the run's result is
        stale, and re-sending after an ambiguous failure could misreport the head this
        very call moved as someone else's write.
        """
        self._raise_if_backend_egress_disabled(_OP_PUBLISH_BEST_CONFIG)
        url = self._build_best_config_url()
        if not url:
            raise CloudServiceError(BACKEND_BEST_CONFIG_URL_IS_INVALID)
        project_header = self._best_config_project_header()
        headers = self._get_sync_auth_headers(target="backend")
        headers.update(project_header)
        if if_match:
            headers["If-Match"] = if_match
        headers[_AGENT_REF_HEADER] = agent_ref
        headers[_EXPECTED_HEAD_GENERATION_HEADER] = str(int(expected_head_generation))
        payload: dict[str, Any] = {"spec": spec}
        if environment:
            payload["environment"] = environment
        payload = oo_egress.project_for_send(
            oo_egress.PHASE_BEST_CONFIG,
            payload,
            explicit=oo_egress.policy_of(self, headers, url),
        )
        response = self._protected_request(
            "POST",
            url,
            operation=BEST_CONFIG_PUBLISH,
            json=payload,
            headers=headers,
        )
        self._raise_if_project_context_required(response)
        if response.status_code >= 400:
            raise self._head_refusal_from_response(response)
        return self._extract_backend_data(response)

    def publish_best_config_sync(
        self,
        spec: dict[str, Any],
        *,
        environment: str | None = None,
        if_match: str | None = None,
        agent_id: str | None = None,
        expected_head_generation: int | None = None,
        agent_ref: str | None = None,
    ) -> dict[str, Any]:
        """Publish a canonical best-config spec to the backend.

        With ``agent_ref`` (a content-less session's opaque ref) the publish is the
        PROTECTED path: it sends ``X-Traigent-Agent-Ref`` and
        ``X-Traigent-Expected-Head-Generation``, is never retried, and every closed
        refusal raises ``CloudBestConfigHeadRefusedError`` (``head_generation_stale``
        raises ``CloudBestConfigHeadStaleError``). ``agent_ref`` and ``agent_id`` are
        mutually exclusive.

        When both ``agent_id`` and ``expected_head_generation`` are given the
        publish is also a promotion to that agent's head, conditional on the
        head still being at the expected generation. A stale generation raises
        ``CloudBestConfigStaleHeadError`` and nothing is written. Supplying only
        one of the two is a caller bug and is rejected before any request.
        """
        from traigent.core.best_config_runtime import check_publishable_spec

        # Object keys equal after NFC are refused by the Backend for a NEW publish;
        # fail before any request (ConfigurationError, no key echoed).
        check_publishable_spec(spec)
        if agent_ref is not None:
            return BackendIntegratedClient._publish_best_config_with_ref(
                self,
                spec,
                environment,
                if_match,
                agent_id,
                expected_head_generation,
                agent_ref,
            )
        if (agent_id is None) != (expected_head_generation is None):
            raise CloudServiceError(
                "agent_id and expected_head_generation must be provided together"
            )
        self._raise_if_backend_egress_disabled(_OP_PUBLISH_BEST_CONFIG)
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests is required
            raise CloudServiceError(REQUESTS_IS_UNAVAILABLE) from exc

        url = self._build_best_config_url()
        if not url:
            raise CloudServiceError(BACKEND_BEST_CONFIG_URL_IS_INVALID)

        project_header = self._best_config_project_header()
        headers = self._get_sync_auth_headers(target="backend")
        headers.update(project_header)
        if if_match:
            headers["If-Match"] = if_match
        if agent_id is not None and expected_head_generation is not None:
            headers[_AGENT_ID_HEADER] = agent_id
            headers[_EXPECTED_HEAD_GENERATION_HEADER] = str(
                int(expected_head_generation)
            )
        payload: dict[str, Any] = {"spec": spec}
        if environment:
            payload["environment"] = environment
        payload = oo_egress.project_for_send(
            oo_egress.PHASE_BEST_CONFIG,
            payload,
            explicit=oo_egress.policy_of(self, headers, url),
        )

        def _post_best_config() -> Any:
            try:
                body_json = freeze_json_body(payload)
                self._raise_if_backend_egress_disabled(_OP_PUBLISH_BEST_CONFIG)
                preflight_requests("POST", url, json=body_json)
                response = requests.post(  # nosec B113 - timeout is provided
                    self._backend_url_for_send(url, _OP_PUBLISH_BEST_CONFIG),
                    json=body_json,
                    headers=headers,
                    timeout=min(self.timeout, 30.0),
                    allow_redirects=False,
                    stream=True,  # body is read through the response cap
                )
                observe_requests_response(response)
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                ConnectionError,
                TimeoutError,
            ) as exc:
                raise _SyncBackendTransientError(
                    transport_failed_message(BEST_CONFIG_PUBLISH, exc)
                ) from None
            _buffer_streamed_body(response, BEST_CONFIG_PUBLISH, retry_chunked=False)
            _raise_for_transient_backend_response(response, BEST_CONFIG_PUBLISH)
            return response

        response = _run_sync_backend_request_with_retry(
            BEST_CONFIG_PUBLISH,
            _post_best_config,
            self.max_retries,
        )
        _refuse_redirect_response(response, BEST_CONFIG_PUBLISH)

        if response.status_code == 409 and expected_head_generation is not None:
            stale = self._stale_head_error_from_response(
                response,
                expected_head_generation=expected_head_generation,
                agent_id=agent_id,
                environment=environment,
            )
            if stale is not None:
                raise stale
        self._raise_if_project_context_required(response)
        if response.status_code >= 400:
            raise CloudServiceError(  # no-echo-ok: HTTP status and closed error code only, no body text
                f"Best-config publish rejected: "
                f"{safe_http_error_summary(response.status_code, read_error_text_safely(response))}"
            )
        published = self._extract_backend_data(response)
        self._verify_published_best_config_identity(
            published, spec, environment=environment
        )
        return published

    def _publish_best_config_with_ref(
        self,
        spec: dict[str, Any],
        environment: str | None,
        if_match: str | None,
        agent_id: str | None,
        expected_head_generation: int | None,
        agent_ref: str,
    ) -> dict[str, Any]:
        from traigent.cloud import content_less as content_less_session

        if agent_id is not None or expected_head_generation is None:
            raise CloudServiceError(
                "agent_ref requires expected_head_generation and excludes agent_id"
            )
        if not content_less_session.is_well_formed_ref("agent", agent_ref):
            raise CloudServiceError("agent_ref is not a valid agent reference")
        if (
            isinstance(expected_head_generation, bool)
            or not isinstance(expected_head_generation, int)
            or not 0 <= expected_head_generation <= _MAX_HEAD_GENERATION
        ):
            raise CloudServiceError("expected_head_generation is out of range")
        protected = self._publish_best_config_protected_sync(
            spec,
            environment=environment,
            if_match=if_match,
            agent_ref=agent_ref,
            expected_head_generation=expected_head_generation,
        )
        self._verify_published_best_config_identity(
            protected, spec, environment=environment
        )
        return protected

    @staticmethod
    def _verify_published_best_config_identity(
        data: Any, sent_spec: dict[str, Any], *, environment: str | None
    ) -> None:
        """A publish answer must be for the spec that was sent (config, function, environment).

        The effective environment is the sent spec's own, else the request envelope's,
        else ``"default"`` (the documented precedence). Raises
        ``CloudBestConfigIntegrityError``; the manager's stricter hash checks still run
        on top of this (defence in depth).
        """
        from traigent.core.config_state_manager import ConfigStateManager

        sent_id = sent_spec.get("config_id")
        sent_ref = sent_spec.get("function_ref")
        sent_env = sent_spec.get("environment")
        ConfigStateManager._verify_returned_identity(
            data,
            config_id=sent_id if isinstance(sent_id, str) else "",
            function_ref=sent_ref if isinstance(sent_ref, str) else None,
            environment=(
                sent_env
                if isinstance(sent_env, str) and sent_env.strip()
                else environment
            ),
        )

    def fetch_best_config_sync(
        self,
        config_id: str,
        *,
        environment: str | None = None,
        function_ref: str | None = None,
        etag: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch the current backend best config, returning None on 304/404."""
        self._raise_if_backend_egress_disabled("fetch best config")
        oo_egress.assert_closed_ids(
            "best_config_fetch",
            config_id,
            environment,
            function_ref,
            explicit=oo_egress.policy_of(self),
        )
        _require_requests()
        import requests

        url = self._build_best_config_url(config_id)
        if not url:
            raise CloudServiceError(BACKEND_BEST_CONFIG_URL_IS_INVALID)

        project_header = self._best_config_project_header()
        headers = self._get_sync_auth_headers(target="backend")
        headers.update(project_header)
        _add_if_none_match(headers, etag)
        oo_egress.assert_closed_ids(
            "best_config_fetch",
            config_id,
            environment,
            function_ref,
            explicit=oo_egress.policy_of(self, headers, url),
        )
        params = {
            key: value
            for key, value in {
                "environment": environment,
                "function_ref": function_ref,
            }.items()
            if value
        }

        def _get_best_config() -> Any:
            try:
                preflight_requests("GET", url, params=params or None)
                response = (
                    requests.get(  # nosec B113 - timeout is provided
                        url,
                        params=params or None,
                        headers=headers,
                        timeout=min(self.timeout, 30.0),
                        allow_redirects=False,
                        stream=True,  # body is read through the response cap
                    )
                    if not is_backend_offline()
                    else None
                )
                if response is None:
                    return None
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                ConnectionError,
                TimeoutError,
            ) as exc:
                raise _SyncBackendTransientError(
                    transport_failed_message(BEST_CONFIG_FETCH, exc)
                ) from None
            _raise_for_transient_backend_response(response, BEST_CONFIG_FETCH)
            _buffer_streamed_body(response, BEST_CONFIG_FETCH)
            return response

        # ``fetch_reason`` on an error is status and closed code (or a fixed phrase)
        # only: the runtime names it when it goes on without the published config.
        try:
            response = _run_sync_backend_request_with_retry(
                BEST_CONFIG_FETCH,
                _get_best_config,
                self.max_retries,
            )
        except CloudServiceError as exc:
            raise _with_fetch_reason(  # no-echo-ok: fixed SDK text
                exc,
                getattr(
                    exc, "fetch_reason", "no answer (timeout or connection failure)"
                ),
            ) from None
        if response is None:
            raise CloudEgressBlockedError("fetch best config")
        if response.status_code == 304:
            # Not Modified answers the If-None-Match conditional fetch. It is not a
            # redirect: nothing is followed and no Location is read, so it is answered
            # before the redirect guard (which refuses every other 3xx).
            return None
        _refuse_redirect_response(response, BEST_CONFIG_FETCH)

        if response.status_code == 404:
            return None
        self._raise_if_project_context_required(response)
        if response.status_code >= 400:
            summary = safe_http_error_summary(
                response.status_code, read_error_text_safely(response)
            )
            _raise_if_best_config_access_denied(response.status_code, summary)
            rejected = CloudServiceError(f"Best-config fetch rejected: {summary}")
            _with_fetch_reason(rejected, summary)
            raise rejected  # no-echo-ok: status and closed code
        try:
            fetched = self._extract_backend_data(response)
        except CloudServiceError as exc:
            raise _with_fetch_reason(
                exc, "unreadable answer"
            ) from None  # no-echo-ok: fixed phrase
        # The answer must be for the requested config / function / environment: a direct
        # caller gets the same guarantee the runtime manager enforces (never another
        # environment's or function's config).
        from traigent.core.config_state_manager import ConfigStateManager

        ConfigStateManager._verify_returned_identity(
            fetched,
            config_id=config_id,
            function_ref=function_ref,
            environment=environment,
        )
        return fetched

    def _build_purpose_keys_url(self) -> str | None:
        """Return the purpose-key grant URL for the configured backend API."""
        parsed = urlparse(self.api_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        if (
            parsed.username
            or parsed.password
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            return None
        path = f"{parsed.path.rstrip('/')}{_PURPOSE_KEYS_PATH}"
        return cast(
            str,
            urlunparse(parsed._replace(path=path, params="", query="", fragment="")),
        )

    def fetch_content_identity_grant_sync(self) -> dict[str, Any]:
        """Fetch this tenant's content-identity purpose-key grant (bare mapping).

        ``POST /api/v1/content-identity/purpose-keys`` with the SDK's normal
        auth headers and no body (TraigentSchema
        ``datasets/content_identity_endpoints.json``). Returns the raw 200
        body for :meth:`ContentIdentityKeys.from_grant` to validate. One
        attempt, no retry: a failed fetch only means this run carries no
        content identity. Raises :class:`PurposeKeyGrantFetchError` (status and
        error code only) on any non-200 answer or a non-object body; transport
        errors propagate. The body is SECRET: it is never cached, logged or
        persisted here.
        """
        self._raise_if_backend_egress_disabled(_OP_FETCH_CONTENT_IDENTITY_KEYS)
        try:
            from traigent.utils.deadline_session import deadline_session
        except ImportError as exc:  # pragma: no cover - requests is required
            raise CloudServiceError(REQUESTS_IS_UNAVAILABLE) from exc

        url = self._build_purpose_keys_url()
        if not url:
            raise PurposeKeyGrantFetchError(None, "invalid_backend_url")
        headers = self._get_sync_auth_headers(target="backend")
        headers["Cache-Control"] = "no-store"
        connect, read = min(self.timeout, 5.0), min(self.timeout, 10.0)
        # Redirects are refused: requests would forward X-API-Key to the new
        # host and accept key material from it. The (connect, read) timeout pair
        # bounds each wait and their sum bounds the whole exchange.
        try:
            with deadline_session(time.monotonic() + connect + read) as session:
                self._raise_if_backend_egress_disabled(_OP_FETCH_CONTENT_IDENTITY_KEYS)
                preflight_requests("POST", url)
                response = session.post(  # nosec B113 - timeout is provided
                    self._backend_url_for_send(url, _OP_FETCH_CONTENT_IDENTITY_KEYS),
                    headers=headers,
                    timeout=(connect, read),
                    allow_redirects=False,
                    stream=True,  # body is read through the response cap
                )
                observe_requests_response(response)
                prebuffer_requests_response(
                    response, truncate=response.status_code >= 400
                )
        except ResponseTooLargeError:
            # An oversize success body is an unreadable grant, never echoed.
            raise PurposeKeyGrantFetchError(  # no-echo-ok: HTTP status and fixed code only, no body
                response.status_code,
                "non_json_body" if response.status_code == 200 else None,
            ) from None
        if response.status_code != 200:
            raise PurposeKeyGrantFetchError(
                response.status_code, _envelope_error_code(response)
            )
        try:
            grant = json_from_response(response)
        except Exception:  # noqa: BLE001 - never echo a secret-bearing body
            raise PurposeKeyGrantFetchError(200, "non_json_body") from None
        if not isinstance(grant, dict):
            raise PurposeKeyGrantFetchError(200, "non_object_body")
        return grant

    def _process_records_project(self) -> str:
        """The configured project, else the project of the API key.

        Raises ``ProjectRequiredError`` before any process-record request when
        there is none. The key is not asked about in mock or optimization-only
        mode.
        """
        configured = (
            read_optional_project_env() if self.project_id is None else self.project_id
        )
        if configured is not None:
            return require_project_id(configured, purpose="Process records")
        headers = self._get_sync_auth_headers(target="backend")
        if is_mock_llm() or oo_egress.is_active(
            oo_egress.policy_of(self, headers, self.api_base_url)
        ):
            raise ProjectRequiredError(  # no-echo-ok: fixed constant
                PROJECT_REQUIRED_MESSAGE
            )
        return require_key_project(
            self.api_base_url.rstrip("/").removesuffix("/api/v1"),
            headers,
            lambda req: open_no_redirect(  # nosec B310 - configured origin
                req, timeout=min(self.timeout, 30.0)
            ),
        )

    def _process_records_url(self, project_id: str, suffix: str) -> str | None:
        """URL under the project's ``process-records``, or ``None`` if unusable."""
        parsed = urlparse(self.api_base_url)
        if not is_plain_http_origin_parts(parsed):
            return None
        project = quote_scope_segment(project_id, field="project_id")
        path = f"{parsed.path.rstrip('/')}/projects/{project}/process-records{suffix}"
        return cast(
            str,
            urlunparse(parsed._replace(path=path, params="", query="", fragment="")),
        )

    def _process_records_request_sync(
        self,
        method: str,
        build_session_ref: str,
        tail: str,
        body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """One un-retried process-record call; raises a content-free error on any refusal.

        The request body may carry commitment openings, so it is never logged
        and no response body is ever put in an exception: only the HTTP status
        and the envelope's plain ``error_code`` token survive.
        """
        from traigent.cloud.process_record_linkage import ProcessRecordRequestError

        self._raise_if_backend_egress_disabled(_OP_CALL_PROCESS_RECORD_SERVICE)
        import requests

        if not BUILD_SESSION_REF_RE.fullmatch(str(build_session_ref)):
            raise ProcessRecordRequestError(
                None, "BUILD_SESSION_REFERENCE_REQUIRED"
            )  # no-echo-ok: fixed code
        if body is not None and body.get("build_session_ref") != build_session_ref:
            raise ProcessRecordRequestError(
                None, "BUILD_SESSION_REF_MISMATCH"
            )  # no-echo-ok: fixed code
        url = self._process_records_url(
            self._process_records_project(),
            f"/{quote(build_session_ref, safe=':')}{tail}",
        )
        if not url:
            raise ProcessRecordRequestError(None, "invalid_backend_url")
        headers = self._get_sync_auth_headers(target="backend")
        headers["Cache-Control"] = "no-store"
        # Every failure below is re-raised as a closed ProcessRecordRequestError
        # OUTSIDE the except blocks: a requests/urllib3 exception carries the
        # prepared request (body with openings, X-API-Key header) and a JSON
        # decode error carries the response body; none may stay as
        # __cause__/__context__.
        failure: str | None = None
        response: Any = None
        payload: Any = None
        status = 0
        code: str | None = None
        try:
            body = freeze_json_body(body)
            self._raise_if_backend_egress_disabled(_OP_CALL_PROCESS_RECORD_SERVICE)
            preflight_requests(method, url, json=body)
            response = requests.request(  # nosec B113 - timeout is provided
                method,
                self._backend_url_for_send(url, _OP_CALL_PROCESS_RECORD_SERVICE),
                headers=headers,
                json=body,
                timeout=(min(self.timeout, 5.0), self.timeout),
                allow_redirects=False,
                stream=True,  # body is read through the response cap
            )
            observe_requests_response(response)
            status = int(response.status_code)
            if status not in (200, 201):
                code = _envelope_error_code(response)
            else:
                payload = json_from_response(response)
        except (CloudEgressBlockedError, TransportGateRefusal):
            # Policy refusals carry no request or response content.
            raise
        except Exception:  # noqa: BLE001 - closed re-raise below
            failure = "TRANSPORT_ERROR"
        if failure is not None:
            raise ProcessRecordRequestError(None, failure)
        if status not in (200, 201):
            raise ProcessRecordRequestError(status, code)
        if not isinstance(payload, dict):
            raise ProcessRecordRequestError(status, None)
        return payload

    def finalize_process_record_sync(
        self, build_session_ref: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """``POST .../projects/<id>/process-records/<bsn>/finalize``; full envelope."""
        return self._process_records_request_sync(
            "POST", build_session_ref, "/finalize", payload
        )

    def get_process_record_sync(self, build_session_ref: str) -> dict[str, Any]:
        """``GET .../projects/<id>/process-records/<bsn>``; full envelope."""
        return self._process_records_request_sync("GET", build_session_ref, "", None)

    def record_run_snapshot_link(
        self,
        project_id: str,
        experiment_run_ref: str,
        body: dict[str, Any],
        note_answer: Callable[[int], None] | None = None,
    ) -> str:
        """``POST .../experiment-runs/{ref}/snapshot-links``.

        ``body`` is reduced to the contract's closed fields in every egress mode;
        an invalid value refuses the send. One retry with the same body, no
        redirects, and no new attempt after ``SNAPSHOT_LINK_TOTAL_SECONDS``.
        Returns ``"recorded"`` (200 confirming this link), ``"conflict"`` (409),
        ``"unknown"`` (no readable answer, so the link may have been stored) or
        ``"not_recorded"``. Raises only when nothing can have been stored.
        ``note_answer`` is given the HTTP status of every answer.
        """
        import requests

        from traigent.utils.deadline_session import deadline_session

        deadline = time.monotonic() + SNAPSHOT_LINK_TOTAL_SECONDS
        self._raise_if_backend_egress_disabled(_OP_RECORD_SNAPSHOT_LINK)
        link = oo_egress.project_run_snapshot_link(body)
        url = _snapshot_link_url(self.api_base_url, project_id, experiment_run_ref)
        if url is None:
            return "not_recorded"
        headers = self._get_sync_auth_headers(target="backend")
        maybe_stored = False

        def _post_link() -> Any:
            nonlocal maybe_stored
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CloudServiceError("link time limit reached")
            body_json = freeze_json_body(link)
            seconds = min(_SNAPSHOT_LINK_TIMEOUT_SECONDS, remaining)
            try:
                # ``seconds`` bounds the whole attempt, the answer's body too.
                with deadline_session(time.monotonic() + seconds) as session:
                    try:
                        preflight_requests("POST", url, json=body_json)
                        response = session.post(  # nosec B113 - timeout is provided
                            # Egress is checked again for every attempt, after preflight.
                            self._backend_url_for_send(url, _OP_RECORD_SNAPSHOT_LINK),
                            json=body_json,
                            headers=headers,
                            timeout=seconds,
                            allow_redirects=False,
                            stream=True,  # body is read through the response cap
                        )
                    except (CloudEgressBlockedError, TransportGateRefusal):
                        raise  # refused before anything left
                    except (
                        requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout,
                        requests.exceptions.ChunkedEncodingError,
                        ConnectionError,
                        TimeoutError,
                    ) as exc:
                        maybe_stored = True
                        raise _SyncBackendTransientError(  # no-echo-ok: fixed, sanitized text
                            transport_failed_message(_OP_RECORD_SNAPSHOT_LINK, exc)
                        ) from None
                    except Exception:
                        maybe_stored = True  # the request may have left
                        raise
                    status = response.status_code
                    if note_answer is not None:
                        note_answer(int(status))
                    # A gateway answering for the service may follow a stored write.
                    maybe_stored = maybe_stored or status in {200, 502, 504}
                    _buffer_streamed_body(
                        response, _OP_RECORD_SNAPSHOT_LINK, retry_chunked=True
                    )
                    observe_requests_response(response)
            except requests.exceptions.ReadTimeout as exc:  # out of time
                raise _SyncBackendTransientError(  # no-echo-ok: fixed, sanitized text
                    transport_failed_message(_OP_RECORD_SNAPSHOT_LINK, exc)
                ) from None
            _raise_for_unusable_link_answer(response, link)
            return response

        try:
            response = _run_sync_backend_request_with_retry(
                _OP_RECORD_SNAPSHOT_LINK, _post_link, _SNAPSHOT_LINK_MAX_RETRIES
            )
        except Exception:
            if maybe_stored:  # whatever stopped the retry, it may be stored
                return "unknown"
            raise
        return _snapshot_link_outcome(int(response.status_code), maybe_stored)

    def request_identity_completion(
        self, session_id: str, timeout: float
    ) -> tuple[bool, int | None, str | None]:
        """``POST .../sessions/{id}/identity-binding/complete`` once, without a body.

        Returns ``(a request left, status, record_state)``: status ``None`` is a
        transport error and ``record_state`` is set only by a readable success.
        No redirects, and ``timeout`` bounds the whole request: nothing is sent
        after it and the connection is shut down at it. Raises only when nothing
        was sent.
        """
        import requests

        from traigent.utils.deadline_session import deadline_session

        deadline = time.monotonic() + timeout
        self._raise_if_backend_egress_disabled(_OP_COMPLETE_IDENTITY_RECORD)
        url = _identity_completion_url(self.api_base_url, session_id)
        if url is None:
            return False, None, None
        headers = self._get_sync_auth_headers(target="backend")
        if isinstance(self.project_id, str) and self.project_id.strip():
            headers["X-Project-Id"] = self.project_id.strip()
        try:
            preflight_requests("POST", url, headers=headers)
            with deadline_session(deadline) as session:
                response = session.post(  # nosec B113 - timeout is provided
                    # Egress is checked again after preflight.
                    self._backend_url_for_send(url, _OP_COMPLETE_IDENTITY_RECORD),
                    headers=headers,
                    # Read last: nothing is sent once the time is used up.
                    timeout=_time_left(deadline),
                    allow_redirects=False,
                    stream=True,  # body is read through the response cap
                )
                status = int(response.status_code)
                prebuffer_requests_response(response, truncate=status >= 400)
        except _NoTimeLeft:
            return False, None, None
        except (CloudEgressBlockedError, TransportGateRefusal):
            raise  # refused before anything left
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
            ConnectionError,
            TimeoutError,
        ):
            return True, None, None
        except Exception:  # noqa: BLE001 - the request may have left
            return True, 0, None
        observe_requests_response(response)
        state = _identity_record_state(response) if status in (200, 201) else None
        return True, status, state

    def upload_example_features(
        self,
        experiment_run_id: str,
        feature_kind: str,
        features: list[dict[str, Any]] | dict[str, Any],
    ) -> bool:
        """Upload per-run example features for backend-side analytics."""
        from traigent.utils.send_policy import may_send_telemetry

        self._raise_if_backend_egress_disabled("upload example features")
        if not may_send_telemetry():
            return False
        # Per-example features describe the dataset: not available in this mode.
        oo_egress.refuse_if_active(
            "example_feature_upload", explicit=oo_egress.policy_of(self)
        )
        if not experiment_run_id or not feature_kind or not features:
            return False

        if feature_kind not in _ALLOWED_EXAMPLE_FEATURE_KINDS:
            logger.debug(
                "Skipping example feature upload for unsupported feature kind: %s",
                feature_kind,
            )
            return False

        try:
            import requests
        except ImportError:  # pragma: no cover - requests is a required dependency
            logger.debug(
                "Skipping example feature upload because requests is unavailable"
            )
            return False

        headers = _example_feature_upload_headers(self, experiment_run_id)
        if headers is None:
            return False
        if not may_send_telemetry():
            return False
        url = self._build_feature_upload_url(experiment_run_id)
        if not url:
            return False
        oo_egress.refuse_if_active(
            "example_feature_upload", explicit=oo_egress.policy_of(self, headers, url)
        )
        return _post_example_feature_chunks(
            self, requests, experiment_run_id, feature_kind, features, url, headers
        )

    def _post_example_feature_chunk(
        self,
        requests: Any,
        experiment_run_id: str,
        feature_kind: str,
        features: list[dict[str, Any]] | dict[str, Any],
        url: str,
        headers: dict[str, str],
    ) -> bool:
        """POST one feature chunk; True when the service accepted it."""
        from traigent.utils.send_policy import may_send_telemetry

        if not may_send_telemetry():
            return False
        # Re-check policy at the send site: the chunk path must refuse exactly
        # like the single-request upload when egress is disallowed.
        self._raise_if_backend_egress_disabled("upload example features")
        oo_egress.refuse_if_active(
            "example_feature_upload", explicit=oo_egress.policy_of(self, headers, url)
        )
        payload = {"feature_kind": feature_kind, "features": features}

        def _post_example_features() -> Any:
            if not may_send_telemetry():
                return None
            try:
                body_json = freeze_json_body(payload)
                if not may_send_telemetry():
                    return None
                preflight_requests("POST", url, json=body_json)
                response = (
                    requests.post(  # nosec B113 - timeout is provided
                        url,
                        json=body_json,
                        headers=headers,
                        timeout=min(self.timeout, 30.0),
                        allow_redirects=False,
                        stream=True,  # body is read through the response cap
                    )
                    if may_send_telemetry()
                    else None
                )
                if response is None:
                    return None
                observe_requests_response(response)
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                ConnectionError,
                TimeoutError,
            ) as exc:
                raise _SyncBackendTransientError(
                    transport_failed_message(EXAMPLE_FEATURE_UPLOAD, exc)
                ) from None
            _buffer_streamed_body(response, EXAMPLE_FEATURE_UPLOAD, retry_chunked=False)
            _raise_for_transient_backend_response(response, EXAMPLE_FEATURE_UPLOAD)
            return response

        # Transport/redirect failures propagate to upload_example_features,
        # which reports them and returns False.
        response = _run_sync_backend_request_with_retry(
            EXAMPLE_FEATURE_UPLOAD,
            _post_example_features,
            self.max_retries,
        )
        if response is None:
            return False
        with closing_response(response):
            _refuse_redirect_response(response, EXAMPLE_FEATURE_UPLOAD)

            if response.status_code >= 400:
                logger.warning(  # no-echo-ok: server run id, HTTP status and closed error code only
                    "Example feature upload rejected for run %s: %s",
                    experiment_run_id,
                    safe_http_error_summary(
                        response.status_code, read_error_text_safely(response)
                    ),
                )
                return False

            return True

    # Trial Operations
    async def register_trial_start(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
    ) -> bool | None:
        """Register a trial start with the backend.
        Delegates to trial_operations module.

        Returns:
            True if registration succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        return cast(
            bool | None,
            await self._trial_ops.register_trial_start(session_id, trial_id, config),
        )

    def register_trial_start_sync(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
    ) -> bool | None:
        """Synchronous wrapper for register_trial_start.
        Delegates to trial_operations module.

        Returns:
            True if registration succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        return cast(
            bool | None,
            self._trial_ops.register_trial_start_sync(session_id, trial_id, config),
        )

    async def request_trial_slot(self, session_id: str) -> TrialSlotResult:
        """Acquire a backend-minted trial id (configuration_run) for a session.
        Delegates to trial_operations module.

        Returns:
            A neutral slot result: acquired backend trial id, explicit
            optimization-complete signal, or unavailable/error.
        """
        return await self._trial_ops.request_trial_slot(session_id)

    def _generate_trial_id(
        self,
        session_id: str,
        config: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Generate deterministic trial IDs compatible with legacy behaviour."""

        if metadata and isinstance(metadata.get("trial_id"), str):
            return cast(str, metadata["trial_id"])

        from traigent.utils.hashing import generate_trial_hash

        return cast(str, generate_trial_hash(session_id, config, ""))

    async def _submit_trial_result_via_session(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
        metrics: dict[str, float],
        status: str,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
        example_manifest: dict[str, Any] | None = None,
    ) -> bool | None | TrialSubmissionResult:
        """Submit trial results via the Traigent session endpoint.
        Delegates to trial_operations module.

        Returns:
            True if submission succeeded, False if it failed,
            TrialSubmissionResult for permanent backend rejections, or None if
            the operation was skipped (e.g. offline mode).
        """
        optional: dict[str, Any] = {}
        if metadata is not None:
            optional["metadata"] = metadata
        if example_manifest is not None:
            optional["example_manifest"] = example_manifest
        return cast(
            bool | None | TrialSubmissionResult,
            await self._trial_ops.submit_trial_result_via_session(
                session_id,
                trial_id,
                config,
                metrics,
                status,
                error_message,
                **optional,
            ),
        )

    async def _submit_summary_stats(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
        summary_stats: dict[str, Any],
        status: str = "completed",
    ) -> bool | None:
        """Submit summary statistics for privacy-preserving mode.
        Delegates to trial_operations module.

        Returns:
            True if submission succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        return cast(
            bool | None,
            await self._trial_ops.submit_summary_stats(
                session_id, trial_id, config, summary_stats, status
            ),
        )

    async def update_trial_weighted_scores(
        self,
        trial_id: str,
        weighted_score: float,
        normalization_info: dict[str, Any] | None = None,
        objective_weights: dict[str, float] | None = None,
    ) -> bool | None:
        """Update configuration run with weighted multi-objective scores.
        Delegates to trial_operations module.

        Returns:
            True if update succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        return cast(
            bool | None,
            await self._trial_ops.update_trial_weighted_scores(
                trial_id, weighted_score, normalization_info, objective_weights
            ),
        )

    def submit_result(
        self,
        session_id: str,
        config: dict[str, Any],
        score: float | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Compatibility shim for legacy synchronous result submission."""

        logger.debug("submit_result called")

        if self.enable_fallback and self.local_storage:
            try:
                self.local_storage.add_trial_result(
                    session_id=session_id,
                    config=config,
                    score=score,
                    metadata=metadata or {},
                )
            except Exception as exc:
                # #1279: do not silently drop the local record — on connected
                # runs this is the only durable trace if the remote submit fails.
                diag.log(
                    logger,
                    logging.WARNING,
                    "Local storage trial result persistence failed",
                    category=diag.Category.FILESYSTEM_FAILED,
                    exc=exc,
                )

        session = self._active_sessions.get(session_id)
        if session:
            session.completed_trials += 1
            session.updated_at = datetime.now(UTC)

    # API Operations
    def _map_to_backend_status(
        self, status: str, *, endpoint: str = "experiment_run"
    ) -> str:
        """Map Traigent status values to backend-expected values.
        Delegates to api_operations module."""
        return cast(str, self._api_ops.map_to_backend_status(status, endpoint=endpoint))

    def _normalize_execution_mode(self, execution_mode: str | None) -> str:
        """Translate SDK execution modes to backend wire values.

        Delegates to the canonical resolution in ``traigent.config.types``
        (issue #1393 dedup): removed and fail-closed legacy selectors
        (``edge_analytics``, ``privacy``, ``cloud``) raise instead of being
        silently remapped, and unknown selectors raise instead of silently
        defaulting.
        """
        # Local import: avoid a module-level cloud -> config-resolution
        # dependency for a single compatibility shim.
        from traigent.config.types import validate_execution_mode

        return validate_execution_mode(execution_mode).value

    def _sanitize_error_message(self, error_message: str | None) -> str | None:
        """Sanitize error message for transmission.
        Delegates to api_operations module."""
        return cast(str | None, self._api_ops.sanitize_error_message(error_message))

    async def _create_traigent_session_via_api(
        self, session_request: SessionCreationRequest
    ) -> TraigentSessionApiResult:
        """Create a Traigent optimization session using the new session endpoints.

        Returns the typed session-CREATE result (a 3-tuple of session /
        experiment / run ids, plus owning-context and warm_start_transfer
        attributes — issue #1683 Bug B: the warm-start decision arrives at
        CREATE time and must not be narrowed away here).
        Delegates to api_operations module."""
        return cast(
            TraigentSessionApiResult,
            await self._api_ops.create_traigent_session_via_api(session_request),
        )

    async def _update_config_run_status(
        self,
        config_run_id: str,
        status: str,
        error_message: str | None = None,
    ) -> bool:
        """Update configuration run status in the backend.
        Delegates to api_operations module."""
        return cast(
            bool,
            await self._api_ops.update_config_run_status(
                config_run_id, status, error_message=error_message
            ),
        )

    async def _report_intermediate_progress(
        self, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Report intermediate trial progress for smart pruning."""
        return cast(
            dict[str, Any],
            await self._api_ops.report_intermediate_progress(payload),
        )

    async def _update_config_run_measures(
        self,
        config_run_id: str,
        metrics: dict[str, float],
        execution_time: float | None = None,
    ) -> bool:
        """Update configuration run measures in the backend.
        Delegates to api_operations module."""
        return cast(
            bool,
            await self._api_ops.update_config_run_measures(
                config_run_id, metrics, execution_time
            ),
        )

    # Cloud API methods (remote execution not implemented; fail closed in api_operations)
    async def _create_cloud_session(
        self, request: SessionCreationRequest
    ) -> SessionCreationResponse:
        """Create cloud session for optimization.
        Delegates to api_operations module."""
        return await self._api_ops.create_cloud_session(request)

    async def _get_cloud_trial_suggestion(
        self, request: NextTrialRequest
    ) -> NextTrialResponse:
        """Get next trial suggestion from cloud optimizer.
        Delegates to api_operations module."""
        return await self._api_ops.get_cloud_trial_suggestion(request)

    async def _submit_cloud_trial_results(
        self, submission: TrialResultSubmission
    ) -> None:
        """Reserved cloud result path; fails closed in api_operations.
        Delegates to api_operations module."""
        await self._api_ops.submit_cloud_trial_results(submission)

    async def _submit_agent_optimization(
        self, request: AgentOptimizationRequest
    ) -> AgentOptimizationResponse:
        """Reserved cloud agent optimization path; fails closed in api_operations.
        Delegates to api_operations module."""
        return await self._api_ops.submit_agent_optimization(request)

    async def _execute_cloud_agent(
        self, request: AgentExecutionRequest
    ) -> AgentExecutionResponse:
        """Reserved cloud agent execution path; fails closed in api_operations.
        Delegates to api_operations module."""
        return await self._api_ops.execute_cloud_agent(request)


_backend_client: BackendIntegratedClient | None = None


def get_backend_client(**kwargs) -> BackendIntegratedClient:
    """Return a shared ``BackendIntegratedClient`` instance.

    The first invocation creates a client; subsequent calls reuse it unless
    tests reset the module-level `_backend_client`.
    """

    global _backend_client
    if _backend_client is None:
        _backend_client = BackendIntegratedClient(**kwargs)
    return _backend_client
