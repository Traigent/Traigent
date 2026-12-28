"""Unified authentication module for Traigent SDK.

This module consolidates all authentication functionality with SOC2 compliance,
secure token management, and resilient HTTP client integration.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability CONC-Quality-Security FUNC-CLOUD-HYBRID FUNC-SECURITY REQ-CLOUD-009 REQ-SEC-010 SYNC-CloudHybrid

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, cast

from traigent.cloud._aiohttp_compat import AIOHTTP_AVAILABLE, aiohttp
from traigent.cloud._credential_post import (
    REDIRECT_REFUSED_TEXT,
    CredentialRedirectRefused,
    post_no_redirect_async,
    post_no_redirect_sync,
)
from traigent.cloud._safe_text import safe_foreign_text, scrub_credentials
from traigent.cloud.api_key_manager import APIKeyManager
from traigent.cloud.credential_resolver import CredentialResolver
from traigent.cloud.password_auth_handler import PasswordAuthHandler
from traigent.cloud.session_types import SessionCreationFailureDetail
from traigent.cloud.token_manager import TokenManager
from traigent.cloud.url_security import validate_cloud_base_url_async
from traigent.cloud.user_agent import get_sdk_user_agent
from traigent.labels.transport_gate import (
    freeze_json_body,
    gate_session,
    observe_requests_response,
    preflight_requests,
)
from traigent.security.redaction import redact_sensitive_data
from traigent.utils.bounded_read import (
    async_json_from_response,
    async_text_from_response,
    json_from_response,
    loads_json_depth_safe,
    prebuffer_requests_response,
    text_from_response,
)
from traigent.utils.exceptions import AuthenticationError as TraigentAuthenticationError
from traigent.utils.send_policy import (
    _is_telemetry_key_validation,
    _telemetry_key_validation_context,
    _TelemetryAuthSuppressed,
    may_send_telemetry,
)

_VALIDATE_TRANSPORT_ERROR_EVENT = "auth.api_key.validate_transport_error"

APPLICATION_JSON = "application/json"
_BACKEND_KEY_VALIDATION_OPERATION = "backend key validation"
_OAUTH2_CLIENT_CREDENTIALS_OPERATION = "OAuth2 client credentials"

logger = logging.getLogger(__name__)

# Security constants
TOKEN_REFRESH_THRESHOLD = 300  # Refresh 5 minutes before expiry
MAX_TOKEN_AGE = 86400  # Maximum token age in seconds (24 hours)
MIN_TOKEN_LENGTH = 20  # Minimum acceptable token length
API_KEY_TOKEN_TTL = 31536000  # 365 days
SAFE_CREDENTIAL_METADATA_KEYS = {"mode", "auth_source", "expires_at", "scopes"}
_VALIDATION_BODY_EXCERPT_CHARS = 200


class _BackendKeyValidationFailure(str):
    """String-compatible failure reason carrying structured backend detail."""

    session_creation_failure: SessionCreationFailureDetail | None

    def __new__(
        cls,
        reason: str,
        *,
        session_creation_failure: SessionCreationFailureDetail | None = None,
    ) -> _BackendKeyValidationFailure:
        obj = str.__new__(cls, reason)
        obj.session_creation_failure = session_creation_failure
        return obj


_VALIDATE_FAILED_REASON_CATEGORIES = frozenset(
    {
        "unauthorized",
        "forbidden",
        "rate_limited",
        "server_error",
        "http_error",
        "transport_error",
        "timeout",
        "redirect_refused",
        "non_json_body",
        "backend_url_unavailable",
        "requests_missing",
        "key_reported_invalid",
        "egress_disabled",
        "other",
    }
)

_NON_JSON_SUCCESS_BODY_TEXT = "backend returned non-JSON success body"
_VALIDATION_TIMEOUT_TEXT = "backend validation timed out"

# Exact texts returned by the backend key validators for non-HTTP failures.
_VALIDATE_FAILED_EXACT_CATEGORIES = {
    "backend reported key invalid": "key_reported_invalid",
    _NON_JSON_SUCCESS_BODY_TEXT: "non_json_body",
    _VALIDATION_TIMEOUT_TEXT: "timeout",
    REDIRECT_REFUSED_TEXT: "redirect_refused",
    "backend URL not configured": "backend_url_unavailable",
    "requests library not available for backend validation": "requests_missing",
    "backend offline mode enabled": "egress_disabled",
    "backend egress disabled": "egress_disabled",
}

# Fixed leading text of reasons that append a class name or exception text.
_VALIDATE_FAILED_PREFIX_CATEGORIES = (
    ("transport error: ", "transport_error"),
    ("backend URL unavailable: ", "backend_url_unavailable"),
)


def _http_status_category(status: int) -> str:
    """Map a real integer HTTP status to a closed category token."""
    if status == 401:
        return "unauthorized"
    if status == 403:
        return "forbidden"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "server_error"
    return "http_error"


def _plain_reason_category(text: str) -> str:
    """Map a plain reason text by exact match, then fixed prefix, else other."""
    category = _VALIDATE_FAILED_EXACT_CATEGORIES.get(text)
    if category is not None:
        return category
    for prefix, prefix_category in _VALIDATE_FAILED_PREFIX_CATEGORIES:
        if text.startswith(prefix):
            return prefix_category
    return "other"


def _validate_failed_reason_category(reason: str) -> str:
    """Map a failed key validation to a closed category token.

    Uses only the HTTP status carried on the structured failure, or equality
    and fixed-prefix matches against this module's own reason texts. Response
    bodies, URLs and the key are never inspected.
    """
    if isinstance(reason, _BackendKeyValidationFailure):
        detail = reason.session_creation_failure
        status = detail.status_code if detail is not None else None
        if isinstance(status, int) and not isinstance(status, bool):
            return _http_status_category(status)
        category = _VALIDATE_FAILED_EXACT_CATEGORIES.get(str.__str__(reason))
        return category if category is not None else "other"
    return _plain_reason_category(str.__str__(reason))


def _redact_validation_text(
    value: str | None, known: tuple[str | None, ...] = ()
) -> str | None:
    if value is None:
        return None
    # Scrub first: redact_sensitive_data would otherwise rewrite userinfo and hide
    # it from the scrubber. Then fail closed on any remaining ``@``.
    scrubbed = scrub_credentials(value, known)
    redacted = redact_sensitive_data(scrubbed)
    if not isinstance(redacted, str):
        redacted = str(redacted)
    return safe_foreign_text(redacted, known, label="HTTP response body")


def _validation_body_excerpt(
    raw_body: str | None, known: tuple[str | None, ...] = ()
) -> str | None:
    redacted = _redact_validation_text(raw_body, known)
    if redacted is None:
        return None
    return redacted.replace("\r", "\\r").replace("\n", "\\n")[
        :_VALIDATION_BODY_EXCERPT_CHARS
    ]


def _headers_to_lower_dict(headers: Any | None) -> dict[str, str]:
    if not headers:
        return {}
    items = getattr(headers, "items", None)
    if not callable(items):
        return {}
    return {str(key).lower(): str(value).lower() for key, value in items()}


def _latch_key_validation(url: str, headers: dict[str, str], data: Any) -> bool:
    """Latch optimization_only for this credential when ``/keys/validate`` says so.

    Runs before the validation result is returned, so the first content-bearing send
    after authentication is already judged under the mode. Returns True when the
    response asked for the mode. Never raises, and fails closed: if latching itself
    fails, the error class is logged and a flagged response still returns True, so the
    caller restricts this auth manager rather than letting content out.
    """
    flagged = (
        isinstance(data, dict)
        and data.get("valid") is True
        and data.get("optimization_only") is True
    )
    try:
        from traigent.utils import optimization_only_egress as oo_egress

        return oo_egress.note_key_validation(
            data, oo_egress.credential_scope(url, headers)
        )
    except Exception as exc:  # noqa: BLE001 - authentication must not break; fail closed
        logger.error(
            "optimization_only: key-validation latch failed (%s); "
            "restricting this auth manager",
            type(exc).__name__,
        )
        return flagged


def _parse_validation_payload(data: Any | None, raw_body: str | None) -> dict[str, Any]:
    if isinstance(data, dict):
        return data
    if raw_body:
        try:
            parsed = loads_json_depth_safe(raw_body)
        except ValueError:  # silent-ok: raw body retained
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _payload_message(payload: dict[str, Any]) -> str | None:
    for key in ("message", "error", "detail", "error_description"):
        value = payload.get(key)
        if value:
            return str(value)
    return None


def _build_api_key_auth_headers(api_key_value: str | None) -> dict[str, str]:
    """Build API-key auth headers.

    API-key auth emits only X-API-Key. Authorization: Bearer is reserved for
    JWT-token auth mode and must not be inferred from the credential string.
    """
    if api_key_value:
        return {"X-API-Key": api_key_value}
    return {}


#: Trace-context header names (lowercase) that must never leak into
#: long-lived session-default header dicts (they would go stale).
_TRACE_CONTEXT_HEADER_NAMES = frozenset({"traceparent", "tracestate"})


def _inject_trace_context(headers: dict[str, str]) -> None:
    """Inject the active W3C trace context into outbound request headers.

    When an OpenTelemetry span context is active, add the standard W3C
    ``traceparent`` header so the receiving service continues the *same*
    distributed trace. This is what lets a single customer optimization run
    appear as one Tempo trace spanning both the SDK (``traigent-optimizer``)
    and the backend (``traigent-backend``) instead of two disjoint trees.

    Only ``traceparent`` (trace-id / span-id / flags) is forwarded.
    ``tracestate`` is deliberately **not** emitted to the backend -- see the
    privacy note at the strip step below.

    Deliberately uses an *explicit* W3C ``TraceContextTextMapPropagator``
    instance rather than the process-global propagator
    (``opentelemetry.propagate.inject``): the goal of this injection is
    specifically W3C ``traceparent`` correlation with ``traigent-backend``,
    so a host application that configured its global propagator to B3-only
    must still get a ``traceparent`` here (and a composite global propagator
    must not make *our* backend calls carry extra b3/baggage headers). The
    host's propagator configuration remains authoritative for the host's own
    outbound calls -- we only pin the format of the SDK's backend calls.

    Callers must pass a **fresh, per-request** header dict (the function
    mutates it in place). Never call this on a cached or session-default
    header dict: the injected context would outlive the span and go stale --
    use :func:`_strip_trace_context_headers` on session-default dicts instead.

    Degrades cleanly and invisibly -- with zero behaviour change -- on exactly
    two paths:

    * ``opentelemetry`` is not installed (the ``tracing`` extra is optional).
      ``ImportError`` is the *only* swallowed failure.
    * No span context is active. The propagator then injects nothing, so
      today's headers are sent unchanged.

    Caller-supplied trace context is never overwritten: if the dict already
    carries a ``traceparent`` *or* ``tracestate`` header (any header-name
    casing -- HTTP header names are case-insensitive), injection is skipped
    entirely. The caller owns the trace context in that case; injecting on
    top would duplicate or mix contexts (e.g. a lowercase ``tracestate``
    added next to a caller's ``Tracestate``). Any *other* error raised by an
    installed OpenTelemetry propagator is allowed to propagate -- we stay
    silent only on the "tracing unavailable / no active span" no-op path,
    never on an unexpected failure.
    """
    # Respect caller-supplied trace context regardless of header casing.
    if any(name.lower() in _TRACE_CONTEXT_HEADER_NAMES for name in headers):
        return
    try:
        from opentelemetry.trace.propagation.tracecontext import (
            TraceContextTextMapPropagator,
        )
    except ImportError:  # silent-ok: optional OTel dep; absent = no-op by design
        return
    # No-op when no span is recording (the W3C propagator writes nothing for
    # an invalid span context).
    TraceContextTextMapPropagator().inject(headers)
    # Privacy: forward ONLY the W3C ``traceparent`` (trace-id / span-id /
    # flags). ``tracestate`` is deliberately NOT forwarded to the backend: the
    # active span can inherit ``tracestate`` from an upstream/user-controlled
    # trace context, where it carries vendor/user key-value metadata. Emitting
    # that to ``traigent-backend`` would be metadata egress, and telemetry /
    # metadata defaults to redaction. The W3C propagator writes a lowercase
    # ``tracestate``; strip case-insensitively to be safe against any
    # propagator that varies the casing. This is the single choke point for
    # all four SDK->backend paths (backend / hybrid / analytics / evaluation),
    # so stripping here covers every outbound call.
    for _name in [name for name in headers if name.lower() == "tracestate"]:
        del headers[_name]


def _strip_trace_context_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of ``headers`` without trace-context headers.

    Session-default header dicts (e.g. ``aiohttp.ClientSession(headers=...)``)
    outlive any single span: freezing a ``traceparent`` into them would stamp
    every later request on that session with the stale context of whatever
    span happened to be active at session creation. Trace context must only
    travel on per-request header dicts (see :func:`_inject_trace_context`).
    Case-insensitive; never mutates the input.
    """
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in _TRACE_CONTEXT_HEADER_NAMES
    }


def _sanitize_credentials_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return diagnostic-safe credential metadata without raw tokens or user PII."""
    if not isinstance(metadata, dict) or not metadata:
        return {}

    safe_metadata = {
        key: value
        for key, value in metadata.items()
        if key in SAFE_CREDENTIAL_METADATA_KEYS
    }
    if "auth_source" not in safe_metadata and isinstance(metadata.get("source"), str):
        safe_metadata["auth_source"] = metadata["source"]

    return cast(dict[str, Any], redact_sensitive_data(safe_metadata))


class _AsyncBool:
    """Boolean value that can be awaited or used synchronously."""

    def __init__(self, value: bool) -> None:
        self._value = bool(value)

    def __bool__(self) -> bool:
        return self._value

    def __await__(self):
        async def _coro():
            return self._value

        return _coro().__await__()


# ============================================================================
# Data Models and Enums
# ============================================================================


class AuthMode(Enum):
    """Authentication modes supported by unified auth system."""

    API_KEY = "api_key"  # pragma: allowlist secret
    JWT_TOKEN = "jwt_token"
    OAUTH2 = "oauth2"
    SERVICE_TO_SERVICE = "service_to_service"
    DEVELOPMENT = "development"
    CLOUD = "cloud"
    EDGE_ANALYTICS = "edge_analytics"
    DEMO = "demo"


@dataclass
class AuthCredentials:
    """Authentication credentials container."""

    mode: AuthMode = AuthMode.API_KEY
    api_key: str | None = None
    jwt_token: str | None = None
    refresh_token: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    service_key: str | None = None
    backend_url: str | None = None  # Resolved from BackendConfig at runtime
    expires_at: float | None = None
    scopes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate credentials on creation."""
        if self.mode in {AuthMode.CLOUD, AuthMode.API_KEY} and not (
            self.api_key or self.jwt_token
        ):
            logger.warning("No credentials provided for cloud authentication mode")

    def __repr__(self) -> str:
        """Secure string representation masking sensitive data."""
        return (
            f"AuthCredentials(mode={self.mode.value}, "
            f"api_key={'***' if self.api_key else None}, "
            f"jwt_token={'***' if self.jwt_token else None}, "
            f"client_id={self.client_id}, "
            f"has_secret={bool(self.client_secret)}, "
            f"has_service_key={bool(self.service_key)}, "
            f"expires_at={self.expires_at})"
        )

    def __str__(self) -> str:
        """Secure string representation for logging."""
        return self.__repr__()


class AuthStatus(Enum):
    """Authentication status."""

    AUTHENTICATED = "authenticated"
    UNAUTHENTICATED = "unauthenticated"
    EXPIRED = "expired"
    INVALID = "invalid"
    REFRESHING = "refreshing"
    RATE_LIMITED = "rate_limited"


@dataclass
class AuthResult:
    """Result of authentication operation."""

    success: bool
    status: AuthStatus
    credentials: AuthCredentials | None = None
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    error_message: str | None = None
    expires_in: int | None = None
    retry_after: float | None = None
    session_creation_failure: SessionCreationFailureDetail | None = None

    def __bool__(self) -> bool:  # legacy convenience
        return self.success


@dataclass
class UnifiedAuthConfig:
    """Configuration for unified authentication."""

    default_mode: AuthMode = AuthMode.API_KEY
    backend_base_url: str | None = (
        None  # Will be set from cloud backend config if not provided
    )
    cloud_base_url: str = ""  # Resolved from cloud backend config in __post_init__
    token_refresh_threshold: float = 300.0  # Refresh if expires within 5 minutes
    auto_refresh: bool = True
    cache_credentials: bool = True
    credentials_file: str | None = None
    api_key_default_ttl_days: int = 365
    api_key_warning_days: int = 30
    api_key_critical_days: int = 7

    def __post_init__(self) -> None:
        """Set backend/cloud URLs from centralized config if not provided."""
        from traigent.config.backend_config import (
            BackendConfig,
            EndpointNotConfiguredError,
        )

        # Strict-endpoint (self-hosted) mode with no endpoint: leave the URLs
        # unset so local-only use constructs; every request path re-resolves
        # (and raises) at the point a backend call is actually made.
        try:
            if self.backend_base_url is None:
                self.backend_base_url = BackendConfig.get_cloud_backend_url()
            if not self.cloud_base_url:
                self.cloud_base_url = BackendConfig.get_cloud_backend_url()
        except EndpointNotConfiguredError:
            logger.debug("No backend endpoint configured; auth URLs left unset")


@dataclass
class APIKey:
    """Traigent Cloud API key configuration."""

    key: str = field(repr=False)
    name: str
    created_at: datetime | float | int | str
    expires_at: datetime | float | int | str | None = None
    permissions: dict[str, bool] | None = None
    usage_limit: int | None = None

    def __post_init__(self) -> None:
        """Initialise missing permissions to no local grants."""
        if self.permissions is None:
            self.permissions = {}

        # Normalise date fields to timezone-aware datetime instances.
        self.created_at = self._coerce_datetime(self.created_at, "created_at")
        if self.expires_at is not None:
            self.expires_at = self._coerce_datetime(self.expires_at, "expires_at")

    def is_valid(self) -> bool:
        """Check if API key is valid and not expired."""
        if self.expires_at:
            # Coerced in __post_init__
            expires_at_dt = cast(datetime, self.expires_at)
            expires_at = (
                expires_at_dt
                if expires_at_dt.tzinfo is not None
                else expires_at_dt.replace(tzinfo=UTC)
            )
            if datetime.now(UTC) > expires_at:
                return False
        return bool(self.key)

    def has_permission(self, permission: str) -> bool:
        """Check if API key grants a specific permission."""
        return self.permissions.get(permission, False) if self.permissions else False

    def __str__(self) -> str:
        """Masked string representation for security."""
        if self.key and len(self.key) > 14:
            return f"APIKey({self.key[:10]}...{self.key[-4:]})"
        return "APIKey(***)"

    @staticmethod
    def _coerce_datetime(
        value: datetime | float | int | str, field_name: str
    ) -> datetime:
        """Coerce various datetime representations to timezone-aware datetime."""

        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, int | float):
            dt = datetime.fromtimestamp(float(value), tz=UTC)
        elif isinstance(value, str):
            raw = value.strip()
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            try:
                dt = datetime.fromisoformat(raw)
            except ValueError as exc:
                raise ValueError(
                    f"{field_name} must be datetime, timestamp, or ISO string"
                ) from exc
        else:
            raise TypeError(
                f"{field_name} must be datetime, timestamp, or ISO string, got {type(value).__name__}"
            )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)

        return dt


# ============================================================================
# Exceptions
# ============================================================================


class AuthenticationError(TraigentAuthenticationError):
    """Base authentication exception."""

    pass


class TokenExpiredError(AuthenticationError, ValueError):
    """Token has expired."""

    pass


class _WithheldKeyValidation(str):
    """Validator reason for a telemetry send that was withheld, not rejected."""


class InvalidCredentialsError(AuthenticationError):
    """Invalid credentials provided."""

    pass


class _InvalidCredentialsWithSessionFailure(InvalidCredentialsError):
    """Invalid credentials error carrying structured session failure detail."""

    session_creation_failure: SessionCreationFailureDetail

    def __init__(self, message: str, failure: SessionCreationFailureDetail) -> None:
        super().__init__(message)
        self.session_creation_failure = failure


# ============================================================================
# Secure Token Management
# ============================================================================


@dataclass
class SecureToken:
    """Secure token storage with automatic clearing."""

    _value: str
    _expires_at: float
    _token_type: str = "Bearer"

    def __post_init__(self) -> None:
        """Validate token on creation."""
        if not self._value or len(self._value) < MIN_TOKEN_LENGTH:
            raise ValueError("Invalid token format") from None

        # Never log the actual token value
        token_hash = hashlib.sha256(self._value.encode()).hexdigest()[:8]
        logger.debug(f"Token created with hash: {token_hash}")

    @property
    def is_expired(self) -> bool:
        """Check if token is expired with safety margin."""
        return time.time() >= (self._expires_at - TOKEN_REFRESH_THRESHOLD)

    @property
    def time_until_expiry(self) -> float:
        """Get seconds until token expires."""
        return max(0, self._expires_at - time.time())

    def get_header(self) -> dict[str, str]:
        """Get authorization header without exposing token in logs."""
        if self.is_expired:
            raise TokenExpiredError("Token has expired")
        return {"Authorization": f"{self._token_type} {self._value}"}

    def get_value(self) -> str:
        """Return raw token value for internal secure use."""
        if self.is_expired:
            raise TokenExpiredError("Token has expired")
        return self._value

    def clear(self) -> None:
        """Securely clear token from memory."""
        if hasattr(self, "_value"):
            self._value = "X" * len(self._value)
            del self._value

    def __del__(self) -> None:
        """Ensure token is cleared when object is destroyed."""
        self.clear()

    def __str__(self):
        """Never expose token in string representation."""
        return f"SecureToken(type={self._token_type}, expires_in={self.time_until_expiry:.0f}s)"

    def __repr__(self):
        """Never expose token in repr."""
        return self.__str__()


# ============================================================================
# Main Authentication Manager
# ============================================================================


class AuthManager:
    """Authentication manager for SDK and backend integration.

    This manager handles authentication for Traigent backend integration and
    reserved cloud services, providing a single entry point for acquiring
    credentials and generating request headers.
    """

    def __init__(
        self,
        api_key: str | None = None,
        config: UnifiedAuthConfig | None = None,
        *,
        no_egress: bool = False,
    ) -> None:
        """Initialize authentication manager.

        Args:
            api_key: Optional API key supplied programmatically.
            config: Authentication configuration overrides.
            no_egress: Runtime policy flag that forbids backend transport.
        """
        if isinstance(api_key, UnifiedAuthConfig) and config is None:
            config = api_key
            api_key = None

        self.config = config or UnifiedAuthConfig()
        self.no_egress = bool(no_egress)
        #: Sticky: set when /keys/validate answered optimization_only true; never cleared.
        self._server_optimization_only = False
        #: Set only when /keys/validate answered valid true with the explicit JSON boolean
        #: ``optimization_only: false``. Absent/malformed never counts as unrestricted.
        self._key_validation_unrestricted = False

        # Authentication state
        self._credentials: AuthCredentials | None = None
        self._auth_status = AuthStatus.UNAUTHENTICATED
        # Lock ordering: If acquiring both locks, ALWAYS acquire _auth_lock BEFORE
        # _token_op_lock to prevent deadlock. In practice, these locks guard different
        # concerns and should rarely both be needed:
        #   - _auth_lock: Authentication state (login, logout, credential changes)
        #   - _token_op_lock: Token operations (expiration check, refresh, use)
        # Note: asyncio.Lock is NOT reentrant, so nested acquisition would deadlock.
        self._auth_lock = asyncio.Lock()
        self._token_op_lock = asyncio.Lock()

        # API key management (delegated to APIKeyManager)
        self._api_key_manager = APIKeyManager(self.config)
        self._api_key_manager.set_callbacks(
            get_credentials=lambda: self._credentials,
            get_provided_credentials=lambda: self._provided_credentials,
            get_last_auth_result=lambda: self._last_auth_result,
        )
        self._authenticated = False

        # Legacy attribute retained for compatibility with existing tests
        self._unified_auth = self

        self._provided_credentials: AuthCredentials | None = None
        initial_api_key = (
            api_key or (os.getenv("TRAIGENT_API_KEY") or "").strip() or None
        )
        initial_source: str | None
        if api_key:
            initial_source = "explicit"
        elif initial_api_key:
            initial_source = "environment"
        else:
            initial_source = None

        if initial_api_key:
            self._api_key_manager.set_token(initial_api_key, source=initial_source)
            self._provided_credentials = AuthCredentials(
                mode=AuthMode.API_KEY,
                api_key=initial_api_key,
                metadata={"source": initial_source} if initial_source else {},
            )

        # Token management (delegated to TokenManager)
        self._token_manager = TokenManager(
            self.config,
            no_egress=self.no_egress,
            validate_key_format_fn=self._api_key_manager.validate_format,
            set_api_key_token_fn=self._api_key_manager.set_token,
        )

        # Credential resolution (delegated to CredentialResolver)
        self._credential_resolver = CredentialResolver(self.config)
        self._credential_resolver.set_callbacks(
            get_provided_credentials=lambda: self._provided_credentials,
            set_api_key_token=self._api_key_manager.set_token,
            get_api_key_token=lambda: self._api_key_manager.api_key_token,
            increment_cache_hits=lambda: self._stats.__setitem__(
                "cache_hits", self._stats.get("cache_hits", 0) + 1
            ),
        )

        # Password authentication (delegated to PasswordAuthHandler)
        self._password_auth_handler = PasswordAuthHandler(no_egress=self.no_egress)
        self._password_auth_handler.set_callbacks(
            build_credentials=self._build_credentials_from_token_data,
            store_tokens=self._store_secure_tokens,
        )

        self._token_manager.set_callbacks(
            get_credentials=lambda: self._credentials,
            set_credentials=self._set_credentials_and_status,
            cache_credentials=self._cache_credentials,
            auth_lock=self._auth_lock,
            clear_cached_credentials=self._credential_resolver.clear_cached,
        )

        # Latch-on-read: every getter of a stored credential latches it first (flagged only).
        self._token_manager.read_guard = self._latch_emitted_credential
        self._api_key_manager.read_guard = self._latch_emitted_credential
        self._token_manager.guard_active = lambda: self._server_optimization_only
        self._api_key_manager.guard_active = lambda: self._server_optimization_only

        self._last_auth_result: AuthResult | None = None

        # Statistics
        self._stats: dict[str, Any] = {
            "authentication_attempts": 0,
            "successful_authentications": 0,
            "failed_authentications": 0,
            "token_refreshes": 0,
            "cache_hits": 0,
        }

    # ------------------------------------------------------------------
    # Token state delegators (backward compatibility)
    # ------------------------------------------------------------------

    @property
    def _current_token(self) -> SecureToken | None:
        """Delegate to TokenManager for backward compatibility."""
        return self._token_manager.current_token

    @_current_token.setter
    def _current_token(self, value: SecureToken | None) -> None:
        """Delegate to TokenManager for backward compatibility."""
        self._token_manager._current_token = value

    @property
    def _refresh_token_secure(self) -> SecureToken | None:
        """Delegate to TokenManager for backward compatibility."""
        return self._token_manager.refresh_token_secure

    @_refresh_token_secure.setter
    def _refresh_token_secure(self, value: SecureToken | None) -> None:
        """Delegate to TokenManager for backward compatibility."""
        self._token_manager._refresh_token_secure = value

    @property
    def _refresh_task(self) -> asyncio.Task[Any] | None:
        """Delegate to TokenManager for backward compatibility."""
        return self._token_manager.refresh_task

    @_refresh_task.setter
    def _refresh_task(self, value: asyncio.Task[Any] | None) -> None:
        """Delegate to TokenManager for backward compatibility."""
        self._token_manager._refresh_task = value

    @property
    def _last_refresh_attempt(self) -> float:
        """Delegate to TokenManager for backward compatibility."""
        return self._token_manager.last_refresh_attempt

    @_last_refresh_attempt.setter
    def _last_refresh_attempt(self, value: float) -> None:
        """Delegate to TokenManager for backward compatibility."""
        self._token_manager._last_refresh_attempt = value

    def _set_credentials_and_status(
        self, credentials: AuthCredentials | None, status: AuthStatus
    ) -> None:
        """Helper for TokenManager callback to set credentials and status."""
        # The ONLY place self._credentials is assigned a credential (a test enforces it), so
        # a stored token is latched before any direct-header sender (observability) can use it.
        # Latch first: if a flagged manager cannot latch, it raises and stores nothing.
        if credentials is not None:
            stored: dict[str, str] = {}
            if credentials.jwt_token:
                stored["Authorization"] = f"Bearer {credentials.jwt_token}"
            if credentials.api_key:
                stored["X-API-Key"] = credentials.api_key
            if stored:
                self._latch_emitted_credential(stored)
            if credentials.refresh_token:
                # a refresh token is a credential of its own scope
                self._latch_emitted_credential(
                    {"Authorization": f"Bearer {credentials.refresh_token}"}
                )
        self._credentials = credentials
        self._auth_status = status

    def _latch_emitted_credential(self, headers: dict[str, str]) -> None:
        """Latch the scope of every credential this manager is about to emit or hand out.

        Once ``/keys/validate`` has said ``optimization_only: true`` through this manager
        (``_server_optimization_only``, never cleared) EVERY credential it emits belongs to
        the client it authenticated, so each credential's scope is latched: the API key, a
        login/exchange JWT, a refreshed JWT, whatever. Each header is latched on its own
        (``credential_scope`` keys on a single credential, so a combined header set would
        latch only the first). This is deliberately over-inclusive: a user-supplied JWT on a
        flagged manager is restricted too. Unflagged managers pay one attribute check and
        never raise. A flagged manager fails closed: if latching raises, the error class is
        logged and ``OptimizationOnlyRefusal`` is raised so the credential is never handed
        out unlatched. It is also the read guard of the token/API-key managers, so a
        credential stored before the latch could be applied is latched when read.
        """
        if not self._server_optimization_only:
            return
        try:
            from traigent.config.backend_config import BackendConfig
            from traigent.utils import optimization_only_egress as oo_egress

            base = self.config.backend_base_url or BackendConfig.get_cloud_backend_url()
            for name, value in headers.items():
                oo_egress.latch_on(oo_egress.credential_scope(base, {name: value}))
        except Exception as exc:  # noqa: BLE001 - fail closed on a flagged manager
            logger.error(
                "optimization_only: could not latch an emitted credential (%s); "
                "refusing to emit it",
                type(exc).__name__,
            )
            from traigent.utils.optimization_only_egress import OptimizationOnlyRefusal

            raise OptimizationOnlyRefusal("credential_latch") from None

    # ------------------------------------------------------------------
    # API key state delegators (backward compatibility)
    # ------------------------------------------------------------------

    def configured_credential_headers(self) -> dict[str, str]:
        """Header carrying the configured credential, with no network call or refresh.

        Used only to name the credential (for scoping a server refusal); never sent.
        On a flagged manager the credential is latched before it is returned.
        """
        headers = self._configured_credential_headers()
        self._latch_emitted_credential(headers)
        return headers

    def _configured_credential_headers(self) -> dict[str, str]:
        credentials = self._credentials
        if credentials is not None and credentials.jwt_token:
            return {"Authorization": f"Bearer {credentials.jwt_token}"}
        token = self._api_key_token
        # a cleared token has no value; an expired one is not the credential in use
        if (
            token is not None
            and getattr(token, "_value", None)
            and not token.is_expired
        ):
            return {"X-API-Key": token.get_value()}
        if credentials is not None and credentials.api_key:
            return {"X-API-Key": credentials.api_key}
        return {}

    @property
    def _api_key_token(self) -> SecureToken | None:
        """Delegate to APIKeyManager for backward compatibility."""
        return cast(SecureToken | None, self._api_key_manager.api_key_token)

    @_api_key_token.setter
    def _api_key_token(self, value: SecureToken | None) -> None:
        """Delegate to APIKeyManager for backward compatibility."""
        self._api_key_manager._api_key_token = value

    @property
    def _api_key_preview(self) -> str | None:
        """Delegate to APIKeyManager for backward compatibility."""
        return cast(str | None, self._api_key_manager.api_key_preview)

    @_api_key_preview.setter
    def _api_key_preview(self, value: str | None) -> None:
        """Delegate to APIKeyManager for backward compatibility."""
        self._api_key_manager._api_key_preview = value

    @property
    def _api_key_source(self) -> str | None:
        """Delegate to APIKeyManager for backward compatibility."""
        return cast(str | None, self._api_key_manager.api_key_source)

    @_api_key_source.setter
    def _api_key_source(self, value: str | None) -> None:
        """Delegate to APIKeyManager for backward compatibility."""
        self._api_key_manager._api_key_source = value

    @property
    def _api_key_expiry(self) -> datetime | None:
        """Delegate to APIKeyManager for backward compatibility."""
        return cast(datetime | None, self._api_key_manager.api_key_expiry)

    @_api_key_expiry.setter
    def _api_key_expiry(self, value: datetime | None) -> None:
        """Delegate to APIKeyManager for backward compatibility."""
        self._api_key_manager._api_key_expiry = value

    @property
    def _api_key_last_rotated(self) -> datetime | None:
        """Delegate to APIKeyManager for backward compatibility."""
        return cast(datetime | None, self._api_key_manager.api_key_last_rotated)

    @_api_key_last_rotated.setter
    def _api_key_last_rotated(self, value: datetime | None) -> None:
        """Delegate to APIKeyManager for backward compatibility."""
        self._api_key_manager._api_key_last_rotated = value

    @property
    def _api_key(self) -> APIKey | None:
        """Delegate to APIKeyManager for backward compatibility."""
        return cast(APIKey | None, self._api_key_manager.api_key)

    @_api_key.setter
    def _api_key(self, value: APIKey | None) -> None:
        """Delegate to APIKeyManager for backward compatibility."""
        self._api_key_manager._api_key = value

    # ------------------------------------------------------------------
    # API key management methods (delegated to APIKeyManager)
    # ------------------------------------------------------------------

    @staticmethod
    def _mask_api_key(api_key: str) -> str:
        """Delegate to APIKeyManager.mask_key."""
        return cast(str, APIKeyManager.mask_key(api_key))

    def _set_api_key_token(
        self,
        api_key: str,
        source: str | None = None,
        expires_at: datetime | None = None,
    ) -> None:
        """Delegate to APIKeyManager.set_token."""
        self._api_key_manager.set_token(api_key, source=source, expires_at=expires_at)

    def _clear_api_key_token(self) -> None:
        """Delegate to APIKeyManager.clear_token."""
        self._api_key_manager.clear_token()

    def get_api_key_preview(self) -> str | None:
        """Return a masked preview of the currently configured API key."""
        return cast(str | None, self._api_key_manager.get_preview())

    def has_api_key(self) -> bool:
        """Return True if an API key has been configured."""
        return bool(self._api_key_manager.has_key())

    def _get_api_key_for_internal_use(self) -> str | None:
        """Delegate to APIKeyManager.get_key_for_internal_use (latched first if flagged)."""
        key = cast(str | None, self._api_key_manager.get_key_for_internal_use())
        if key:
            self._latch_emitted_credential({"X-API-Key": key})
        return key

    # Primary Authentication Interface

    async def authenticate(
        self, credentials: AuthCredentials | None = None, mode: AuthMode | None = None
    ) -> AuthResult:
        """Authenticate with unified auth system returning detailed result.

        The return value matches the legacy implementation so callers can
        inspect ``result.success`` while also allowing access to the raw object
        through ``self._last_auth_result``.
        """

        result = await self.authenticate_with_result(credentials, mode)
        self._last_auth_result = result
        return result

    def set_api_key(
        self,
        api_key: str | None,
        *,
        expires_at: datetime | None = None,
        source: str = "explicit",
    ) -> None:
        """Set or clear an explicit API key for authentication."""

        if api_key:
            self._set_api_key_token(api_key, source=source, expires_at=expires_at)
            self._provided_credentials = AuthCredentials(
                mode=AuthMode.API_KEY,
                api_key=api_key,
                metadata={
                    "source": source,
                    **(
                        {"expires_at": expires_at.isoformat()}
                        if expires_at is not None
                        else {}
                    ),
                },
            )
        else:
            self._provided_credentials = None
            self._clear_api_key_token()

        # Reset state so the next authentication uses updated credentials
        self._credentials = None
        self._current_token = None
        self._auth_status = AuthStatus.UNAUTHENTICATED
        self._api_key = None
        self._authenticated = False

    def rotate_api_key(
        self, api_key: str, *, expires_at: datetime | None = None
    ) -> None:
        """Rotate the API key and refresh internal caches."""

        self.set_api_key(api_key, expires_at=expires_at, source="rotation")
        logger.info("API key rotated successfully")

    def get_api_key_status(self) -> dict[str, Any]:
        """Return structured API key status for monitoring."""
        return cast(dict[str, Any], self._api_key_manager.get_status())

    def check_api_key_rotation(self) -> bool:
        """Log rotation guidance and return True when the key is healthy."""
        return bool(self._api_key_manager.check_rotation())

    def _validate_key_format(self, key: str | None) -> bool:
        """Validate API key format."""
        return bool(self._api_key_manager.validate_format(key))

    def clear(self) -> None:
        """Clear authentication state synchronously."""

        if self._refresh_task and not self._refresh_task.done():
            self._refresh_task.cancel()

        self._clear_secure_tokens()
        self._credentials = None
        self._auth_status = AuthStatus.UNAUTHENTICATED
        self._api_key = None
        self._authenticated = False

    async def authenticate_with_result(
        self, credentials: AuthCredentials | None = None, mode: AuthMode | None = None
    ) -> AuthResult:
        """Authenticate with unified auth system returning detailed result.

        Args:
            credentials: Authentication credentials
            mode: Authentication mode override

        Returns:
            AuthResult with authentication status and headers
        """
        async with self._auth_lock:
            self._stats["authentication_attempts"] += 1
            try:
                resolved_creds = await self._resolve_credentials(credentials, mode)

                if isinstance(resolved_creds, dict):
                    return await self._authenticate_with_dict(resolved_creds)

                if resolved_creds is None:
                    return AuthResult(
                        success=False,
                        status=AuthStatus.UNAUTHENTICATED,
                        error_message="No credentials provided",
                    )

                result = await self._authenticate_by_mode(resolved_creds)
                if result.success:
                    await self._handle_successful_auth(resolved_creds, result)
                else:
                    self._record_failed_authentication()

                return result

            except _TelemetryAuthSuppressed:
                raise
            except Exception as e:
                logger.error(f"Authentication failed: {e}")
                self._stats["failed_authentications"] += 1
                return AuthResult(
                    success=False, status=AuthStatus.INVALID, error_message=str(e)
                )

    async def _resolve_credentials(
        self,
        credentials: AuthCredentials | dict[str, Any] | None,
        mode: AuthMode | None,
    ) -> AuthCredentials | dict[str, Any] | None:
        """Delegate to CredentialResolver.resolve."""
        return cast(
            AuthCredentials | dict[str, Any] | None,
            await self._credential_resolver.resolve(credentials, mode),
        )

    async def _authenticate_with_dict(
        self, credentials_dict: dict[str, Any]
    ) -> AuthResult:
        """Authenticate using dictionary credentials."""

        dict_result = await self._authenticate_with_login_dict(credentials_dict)
        if dict_result.success:
            await self._handle_dict_success(dict_result)
        else:
            self._record_failed_authentication()
        return dict_result

    async def _handle_dict_success(self, result: AuthResult) -> None:
        """Apply state updates for successful dict-based authentication."""

        self._set_credentials_and_status(result.credentials, result.status)
        self._stats["successful_authentications"] += 1
        self._authenticated = True

        if result.credentials and self.config.cache_credentials:
            await self._cache_credentials(result.credentials)

        if (
            result.credentials
            and self.config.auto_refresh
            and result.credentials.refresh_token
        ):
            self._schedule_token_refresh(result.credentials)

    async def _authenticate_by_mode(self, credentials: AuthCredentials) -> AuthResult:
        """Dispatch authentication logic based on credential mode."""

        if credentials.mode == AuthMode.API_KEY:
            return await self._authenticate_api_key(credentials)
        if credentials.mode == AuthMode.JWT_TOKEN:
            return await self._authenticate_jwt(credentials)
        if credentials.mode == AuthMode.OAUTH2:
            return await self._authenticate_oauth2(credentials)
        if credentials.mode == AuthMode.SERVICE_TO_SERVICE:
            return await self._authenticate_service_to_service(credentials)
        if credentials.mode == AuthMode.DEVELOPMENT:
            return await self._authenticate_development(credentials)

        return AuthResult(
            success=False,
            status=AuthStatus.INVALID,
            error_message=f"Unsupported authentication mode: {credentials.mode}",
        )

    async def _handle_successful_auth(
        self, credentials: AuthCredentials, result: AuthResult
    ) -> None:
        """Update state after a successful authentication attempt."""

        self._set_credentials_and_status(credentials, result.status)
        self._stats["successful_authentications"] += 1
        self._authenticated = True

        if credentials.mode == AuthMode.API_KEY:
            self._persist_api_key(credentials)

        if self.config.cache_credentials:
            await self._cache_credentials(credentials)

        if (
            self.config.auto_refresh
            and credentials.expires_at
            and credentials.refresh_token
        ):
            self._schedule_token_refresh(credentials)

    def _persist_api_key(self, credentials: AuthCredentials) -> None:
        """Persist API key tokens after authentication."""
        self._api_key_manager.persist_api_key(credentials)

    def _record_failed_authentication(self) -> None:
        """Record authentication failure in state and metrics."""

        self._stats["failed_authentications"] += 1
        self._authenticated = False

    def _get_api_key_headers(self) -> dict[str, str]:
        """Generate headers for API key authentication.

        Emit the API key ONLY via ``X-API-Key``. We intentionally do not also
        set ``Authorization: Bearer <api_key>``: the ``Authorization`` scheme is
        reserved for JWTs, and a backend that tries the Bearer credential first
        parses the API key as a JWT, fails, and rejects the request before the
        valid ``X-API-Key`` is considered. Sending one unambiguous credential
        keeps API-key auth working across all routes.
        """
        api_key_value = self._get_api_key_for_internal_use()
        return _build_api_key_auth_headers(api_key_value)

    async def _get_jwt_headers(self) -> dict[str, str]:
        """Generate headers for JWT token authentication.

        Uses token lock to prevent TOCTOU race on expiration check.
        """
        headers: dict[str, str] = {}
        async with self._token_op_lock:
            if self._current_token:
                if self._current_token.is_expired:
                    refresh_result = await self._refresh_token()
                    if not refresh_result.success:
                        raise AuthenticationError(
                            refresh_result.error_message or "Token refresh failed"
                        )
                headers.update(self._current_token.get_header())
            elif self._credentials and self._credentials.jwt_token:
                headers["Authorization"] = f"Bearer {self._credentials.jwt_token}"
        return headers

    def _get_oauth_headers(self) -> dict[str, str]:
        """Generate headers for OAuth2 authentication."""
        token = self._credentials.jwt_token if self._credentials else ""
        return {"Authorization": f"Bearer {token or ''}"}

    def _get_service_headers(self, target: str) -> dict[str, str]:
        """Generate headers for service-to-service authentication."""
        signature = self._generate_service_signature(target)
        service_key = self._credentials.service_key if self._credentials else ""
        return {
            "Authorization": f"Service {signature}",
            "X-Service-Key": service_key or "",
        }

    def _get_dev_headers(self) -> dict[str, str]:
        """Generate headers for development mode."""
        metadata = self._credentials.metadata if self._credentials else {}
        return {
            "X-Development-Mode": "true",
            "X-Dev-User": metadata.get("dev_user", "developer"),
        }

    def _add_common_headers(self, headers: dict[str, str], target: str) -> None:
        """Add common headers to the request headers dict in-place."""
        headers["X-Client-Version"] = "0.1.0"
        headers["X-Integration-Mode"] = "unified"
        headers.setdefault("Content-Type", APPLICATION_JSON)

        if target in ("cloud", "both"):
            headers["X-Traigent-Client"] = "sdk"
        if target in ("backend", "both"):
            headers["X-Traigent-Service"] = "sdk"
            headers["X-Backend-Integration"] = "true"

        # Propagate the active trace context so SDK->backend calls join one
        # distributed trace. No-op when tracing is unavailable / no span active.
        _inject_trace_context(headers)

    async def get_auth_headers(
        self,
        target: str = "both",  # "cloud", "backend", or "both"
    ) -> dict[str, str]:
        """Get authentication headers for requests.

        Args:
            target: Target service ("cloud", "backend", or "both")

        Returns:
            Dictionary of authentication headers
        """
        await self._ensure_authenticated_for_headers()

        if not self._credentials:
            self._authenticated = False
            raise InvalidCredentialsError(
                "Authentication state is invalid; refusing to emit auth headers."
            )

        # Generate headers based on authentication mode
        mode = self._credentials.mode
        headers = await self._headers_for_mode(mode, target)

        self._latch_emitted_credential(headers)
        self._add_common_headers(headers, target)
        return headers

    async def _ensure_authenticated_for_headers(self) -> None:
        """Authenticate when needed; fail closed when that does not succeed."""
        auth_state = self.is_authenticated()
        if inspect.isawaitable(auth_state):
            auth_state = await auth_state
        if bool(auth_state):
            return
        auth_result = await self.authenticate()
        if not auth_result.success or self._credentials is None:
            self._authenticated = False
            # Fail closed: never emit headers built from an unverified or
            # backend-rejected API key. Doing so would defeat backend
            # validation by allowing the SDK to send the raw key anyway.
            failure_detail = auth_result.session_creation_failure
            if failure_detail is not None:
                raise _InvalidCredentialsWithSessionFailure(
                    auth_result.error_message
                    or "Authentication failed; refusing to emit auth headers.",
                    failure_detail,
                )
            raise InvalidCredentialsError(
                auth_result.error_message
                or "Authentication failed; refusing to emit auth headers."
            )

    async def _headers_for_mode(self, mode: AuthMode, target: str) -> dict[str, str]:
        """Build the credential headers for one authentication mode."""
        if mode == AuthMode.API_KEY:
            return self._get_api_key_headers()
        if mode == AuthMode.JWT_TOKEN:
            return await self._get_jwt_headers()
        if mode == AuthMode.OAUTH2:
            return self._get_oauth_headers()
        if mode == AuthMode.SERVICE_TO_SERVICE:
            return self._get_service_headers(target)
        if mode == AuthMode.DEVELOPMENT:
            return self._get_dev_headers()
        return {}

    async def get_headers(self, target: str = "both") -> dict[str, str]:
        """Compatibility wrapper that proxies to :meth:`get_auth_headers`."""

        return await self.get_auth_headers(target)

    async def refresh_token(self) -> bool:
        """Backward-compatible coroutine returning boolean refresh status."""

        if self._credentials and self._credentials.refresh_token:
            result = await self.refresh_authentication()
            return result.success

        if self._get_api_key_for_internal_use():
            result = await self.authenticate()
            return result.success

        return False

    def get_api_key_info(self) -> dict[str, Any] | None:
        """Return non-sensitive API key metadata if available."""
        return cast(dict[str, Any] | None, self._api_key_manager.get_info())

    def get_owner_fingerprint(self) -> dict[str, Any]:
        """Return sanitized identifiers for the currently authenticated actor.

        The backend now enforces that session-level operations originate from
        the owning user or an administrator.  Exposing a normalized fingerprint
        lets callers persist or compare ownership metadata without handling the
        raw credential material.
        """

        metadata: dict[str, Any] = {}
        if self._credentials and self._credentials.metadata:
            metadata = dict(self._credentials.metadata)

        owner_user_id = (
            metadata.get("owner_user_id")
            or metadata.get("user_id")
            or metadata.get("subject")
            or metadata.get("sub")
        )
        owner_api_key_id = (
            metadata.get("owner_api_key_id")
            or metadata.get("api_key_id")
            or metadata.get("key_id")
        )
        created_by = metadata.get("created_by") or metadata.get("owner")
        if not created_by and owner_user_id:
            created_by = owner_user_id

        owner_scope = metadata.get("owner_scope") or metadata.get("scopes")

        fingerprint: dict[str, Any] = {
            "owner_user_id": owner_user_id,
            "owner_api_key_id": owner_api_key_id,
            "created_by": created_by,
            "owner_scope": owner_scope,
            "credential_source": metadata.get("source") or self._api_key_source,
            "owner_api_key_preview": self._api_key_preview,
            "auth_mode": self._credentials.mode.value if self._credentials else None,
            "metadata_present": bool(metadata),
        }

        return fingerprint

    def is_authenticated(self) -> _AsyncBool:
        """Check if currently authenticated.

        Returns:
            Awaitable/synchronous boolean representing authentication status.
        """

        if self._current_token and not self._current_token.is_expired:
            return _AsyncBool(True)

        if self._auth_status != AuthStatus.AUTHENTICATED or not self._credentials:
            return _AsyncBool(False)

        # Check token expiration
        if self._credentials.expires_at:
            current_time = time.time()
            if current_time >= self._credentials.expires_at:
                self._auth_status = AuthStatus.EXPIRED
                return _AsyncBool(False)

            # Check if refresh is needed
            if (
                (
                    current_time + self.config.token_refresh_threshold
                    >= self._credentials.expires_at
                )
                and self.config.auto_refresh
                and self._credentials.refresh_token
            ):
                if not self._refresh_task or self._refresh_task.done():
                    self._set_refresh_task(asyncio.create_task(self._refresh_token()))

        return _AsyncBool(True)

    async def refresh_authentication(self) -> AuthResult:
        """Refresh authentication credentials.

        Returns:
            AuthResult with refresh status
        """
        if not self._credentials or not self._credentials.refresh_token:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="No refresh token available",
            )

        return await self._refresh_token()

    async def logout(self) -> bool:
        """Logout and clear authentication state.

        Returns:
            True if logout successful
        """
        try:
            # Cancel refresh task if running
            if self._refresh_task and not self._refresh_task.done():
                self._refresh_task.cancel()

            self.clear()

            # Clear cached credentials
            if self.config.cache_credentials and self.config.credentials_file:
                cache_path = Path(self.config.credentials_file)
                if cache_path.exists():
                    cache_path.unlink()

            logger.info("Successfully logged out")
            return True

        except Exception as e:
            logger.error(f"Logout failed: {e}")
            return False

    # Authentication Mode Implementations

    async def _authenticate_api_key(self, credentials: AuthCredentials) -> AuthResult:
        """Authenticate using API key.

        Validates the supplied key against the configured backend. Format-only
        checks are not sufficient — historically this path silently trusted any
        well-formatted key, which allowed forged credentials to authenticate
        offline. Backend validation is now required; transport errors are
        surfaced as authentication failures rather than fake-passes.
        """
        api_key_value = credentials.api_key or self._get_api_key_for_internal_use()

        if not api_key_value:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="API key not provided",
            )

        # Validate API key format
        if not self._validate_key_format(api_key_value):
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="Invalid API key format",
            )

        # Structured lifecycle event: never log the key value or any value
        # derived from it. Validation failures remain WARNING below.
        logger.info(
            "auth.api_key.validate_start",
            extra={
                "auth_mode": AuthMode.API_KEY.value,
            },
        )

        # Server-side validation. If the SDK cannot reach the backend we MUST
        # fail closed — issuing a header on a network error would let any
        # well-formatted string authenticate.
        validation_error = await self._validate_api_key_with_backend(api_key_value)
        if isinstance(validation_error, _WithheldKeyValidation):
            raise _TelemetryAuthSuppressed(
                validation_error
            )  # no-echo-ok: _WithheldKeyValidation holds only the fixed reasons "backend offline mode enabled" or "telemetry disabled"
        if validation_error is not None:
            session_creation_failure = getattr(
                validation_error, "session_creation_failure", None
            )
            if not isinstance(session_creation_failure, SessionCreationFailureDetail):
                session_creation_failure = None
            logger.warning(
                "auth.api_key.validate_failed",
                extra={
                    "auth_mode": AuthMode.API_KEY.value,
                    "reason_category": _validate_failed_reason_category(
                        validation_error
                    ),
                },
            )
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message=f"API key validation failed: {validation_error}",
                session_creation_failure=session_creation_failure,
            )

        self._clear_secure_tokens()
        expires_at = credentials.expires_at
        expires_dt: datetime | None
        if isinstance(expires_at, datetime):
            expires_dt = expires_at
        elif isinstance(expires_at, int | float):
            expires_dt = datetime.fromtimestamp(expires_at, tz=UTC)
        else:
            expires_dt = None

        self._set_api_key_token(
            api_key_value,
            source=credentials.metadata.get("source"),
            expires_at=expires_dt,
        )

        # Ensure credentials continue to reference the key for downstream usage
        credentials.api_key = api_key_value

        # X-API-Key only — Authorization: Bearer is reserved for JWTs.
        headers = _build_api_key_auth_headers(api_key_value)

        return AuthResult(
            success=True,
            status=AuthStatus.AUTHENTICATED,
            credentials=credentials,
            headers=headers,
        )

    async def _authenticate_jwt(self, credentials: AuthCredentials) -> AuthResult:
        """Authenticate using JWT token.

        A fresh validator is built per call, so jti replay detection is
        per-validator-instance by design: backend tokens are reusable bearer
        tokens and must authenticate repeatedly.
        """
        if not credentials.jwt_token:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="JWT token not provided",
            )

        # Validate JWT token
        try:
            # Use secure JWT validation
            from traigent.security.jwt_validator import (
                ValidationMode,
                get_secure_jwt_validator,
            )
            from traigent.utils.env_config import (
                resolve_environment_name,
                treat_as_production_policy,
            )

            environment_name = resolve_environment_name(default=None)
            if treat_as_production_policy():
                validation_mode = ValidationMode.PRODUCTION
            elif environment_name in {"stage", "staging"}:
                validation_mode = ValidationMode.STAGING
            else:
                validation_mode = ValidationMode.DEVELOPMENT

            validator = get_secure_jwt_validator(validation_mode)
            result = validator.validate_token(credentials.jwt_token)

            # Log any warnings
            if result.warnings:
                for warning in result.warnings:
                    logger.warning(f"JWT validation warning: {warning}")

            if not result.valid:
                return AuthResult(
                    success=False,
                    status=AuthStatus.INVALID,
                    # Do not surface parser details: they may contain a raw
                    # JWT or attacker-controlled token prefix.
                    error_message="JWT validation failed",
                )

            # Update expiration time from validated token
            if result.expires_at:
                credentials.expires_at = result.expires_at

            headers = {"Authorization": f"Bearer {credentials.jwt_token}"}

            expires_in: int | None = None
            if credentials.expires_at is not None:
                if isinstance(credentials.expires_at, datetime):
                    expiry_ts = credentials.expires_at.timestamp()
                else:
                    expiry_ts = float(credentials.expires_at)
                expires_in = max(0, int(expiry_ts - time.time()))

            return AuthResult(
                success=True,
                status=AuthStatus.AUTHENTICATED,
                credentials=credentials,
                headers=headers,
                expires_in=expires_in,
            )

        except Exception:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="Invalid JWT token",
            )

    async def _authenticate_oauth2(self, credentials: AuthCredentials) -> AuthResult:
        """Authenticate using OAuth2 flow."""
        if not credentials.client_id or not credentials.client_secret:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="OAuth2 client credentials not provided",
            )

        # If we have a valid access token, use it
        if credentials.jwt_token:
            return await self._authenticate_jwt(credentials)

        # Otherwise, perform OAuth2 client credentials flow
        try:
            token_data = await self._oauth2_client_credentials_flow(credentials)

            # Update credentials with token
            credentials.jwt_token = token_data["access_token"]
            credentials.refresh_token = token_data.get("refresh_token")
            credentials.expires_at = time.time() + token_data.get("expires_in", 3600)

            headers = {"Authorization": f"Bearer {credentials.jwt_token}"}

            return AuthResult(
                success=True,
                status=AuthStatus.AUTHENTICATED,
                credentials=credentials,
                headers=headers,
                expires_in=token_data.get("expires_in", 3600),
            )

        except Exception as e:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message=f"OAuth2 authentication failed: {e}",
            )

    async def _authenticate_service_to_service(
        self, credentials: AuthCredentials
    ) -> AuthResult:
        """Authenticate using service-to-service mechanism."""
        if not credentials.service_key:
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="Service key not provided",
            )

        # Generate service authentication signature
        signature = self._generate_service_signature("both")

        headers = {
            "Authorization": f"Service {signature}",
            "X-Service-Key": credentials.service_key,
        }

        return AuthResult(
            success=True,
            status=AuthStatus.AUTHENTICATED,
            credentials=credentials,
            headers=headers,
        )

    async def _authenticate_development(
        self, credentials: AuthCredentials
    ) -> AuthResult:
        """Authenticate using development mode.

        Development mode is intended for local testing only and historically
        succeeded unconditionally — any caller could authenticate without any
        credential. This is now gated behind an explicit shared secret in the
        ``TRAIGENT_DEV_AUTH_TOKEN`` environment variable. The supplied
        credential (``credentials.metadata['dev_token']`` or the JWT/api-key
        slot) is compared in constant time against the env value. If the env
        var is not set, development auth is rejected with a migration-friendly
        error message rather than silently passing.
        """
        logger.warning(
            "auth.development.attempt",
            extra={
                "auth_mode": AuthMode.DEVELOPMENT.value,
                "dev_user": credentials.metadata.get("dev_user", "developer"),
            },
        )

        expected_token = os.getenv("TRAIGENT_DEV_AUTH_TOKEN", "").strip()
        if not expected_token:
            logger.error(
                "auth.development.env_missing",
                extra={
                    "auth_mode": AuthMode.DEVELOPMENT.value,
                    "migration": (
                        "Set TRAIGENT_DEV_AUTH_TOKEN and pass the same value via "
                        "AuthCredentials.metadata['dev_token']."
                    ),
                },
            )
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message=(
                    "Development authentication is disabled: set "
                    "TRAIGENT_DEV_AUTH_TOKEN to use development auth mode "
                    "and supply the same value via "
                    "AuthCredentials.metadata['dev_token']."
                ),
            )

        # Accept the dev token from any of the conventional credential slots so
        # existing callers can migrate by setting the env var without rewiring
        # how they construct AuthCredentials.
        supplied_token = (
            credentials.metadata.get("dev_token")
            or credentials.api_key
            or credentials.jwt_token
            or credentials.service_key
            or ""
        )
        if not isinstance(supplied_token, str) or not supplied_token:
            logger.warning(
                "auth.development.no_token_supplied",
                extra={"auth_mode": AuthMode.DEVELOPMENT.value},
            )
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message=(
                    "Development authentication requires a credential: pass "
                    "the value of TRAIGENT_DEV_AUTH_TOKEN as "
                    "AuthCredentials.metadata['dev_token']."
                ),
            )

        if not hmac.compare_digest(
            supplied_token.encode("utf-8"), expected_token.encode("utf-8")
        ):
            logger.warning(
                "auth.development.token_mismatch",
                extra={"auth_mode": AuthMode.DEVELOPMENT.value},
            )
            return AuthResult(
                success=False,
                status=AuthStatus.INVALID,
                error_message="Development authentication token does not match TRAIGENT_DEV_AUTH_TOKEN",
            )

        headers = {
            "X-Development-Mode": "true",
            "X-Dev-User": credentials.metadata.get("dev_user", "developer"),
        }

        return AuthResult(
            success=True,
            status=AuthStatus.AUTHENTICATED,
            credentials=credentials,
            headers=headers,
        )

    async def _validate_api_key_with_backend(self, api_key: str) -> str | None:
        """Call the backend ``/keys/validate`` endpoint to validate ``api_key``.

        Returns ``None`` on success or a short error reason string on failure.
        Never logs the key value. Network/transport errors are treated as
        validation failures (fail-closed) so a missing backend cannot be used
        to bypass authentication.

        Unsafe backend URL configuration raises before the request payload or
        ``X-API-Key`` header is constructed.
        """
        from traigent.cloud.client import cloud_backend_egress_disabled
        from traigent.config.backend_config import BackendConfig
        from traigent.utils.env_config import is_backend_offline

        if (reason := self._key_validation_egress_reason()) is not None:
            return reason
        no_egress = self.no_egress
        if cloud_backend_egress_disabled(no_egress):
            # Without an explicit policy, the guard has already observed offline.
            offline = no_egress is not True or is_backend_offline()
            return self._backend_egress_reason(offline)

        try:
            backend_api_url = BackendConfig.build_api_base(
                self.config.backend_base_url or BackendConfig.get_cloud_backend_url()
            )
        except Exception as exc:  # pragma: no cover - misconfiguration
            return f"backend URL unavailable: {exc}"

        if not backend_api_url:
            return "backend URL not configured"

        backend_api_url = await validate_cloud_base_url_async(
            backend_api_url,
            purpose=_BACKEND_KEY_VALIDATION_OPERATION,
        )
        if (reason := self._key_validation_egress_reason()) is not None:
            return reason
        url = f"{backend_api_url.rstrip('/')}/keys/validate"

        validation_payload = {"api_key": api_key}
        headers = {
            "Accept": APPLICATION_JSON,
            "Content-Type": APPLICATION_JSON,
            "User-Agent": get_sdk_user_agent(),
            "X-API-Key": api_key,
        }

        if not AIOHTTP_AVAILABLE:
            return await self._validate_api_key_via_executor(
                url, headers, validation_payload
            )

        try:
            async with gate_session(
                aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=15),
                    trust_env=True,
                )
            ) as session:
                if (reason := self._key_validation_egress_reason()) is not None:
                    return reason
                return await post_no_redirect_async(
                    session,
                    url,
                    read=lambda response: self._read_key_validation_response(
                        response, url, headers
                    ),
                    operation=_BACKEND_KEY_VALIDATION_OPERATION,
                    no_egress=self.no_egress,
                    headers=headers,
                    json=validation_payload,
                )
        except TimeoutError:
            return _VALIDATION_TIMEOUT_TEXT
        except CredentialRedirectRefused:
            return REDIRECT_REFUSED_TEXT
        except Exception as exc:  # pragma: no cover - exercised via unit tests
            # Note: log the exception type only; its text may quote a header value (the key).
            logger.debug(
                _VALIDATE_TRANSPORT_ERROR_EVENT,  # no-echo-ok: module constant, fixed event name
                extra={"error": exc.__class__.__name__},
            )
            return f"transport error: {exc.__class__.__name__}"

    async def _validate_api_key_via_executor(
        self,
        url: str,
        headers: dict[str, str],
        validation_payload: dict[str, str],
    ) -> str | None:
        """Validate the key through the synchronous transport on an executor."""
        try:
            loop = asyncio.get_running_loop()
            send: Callable[..., str | None] = self._validate_api_key_with_backend_sync
            if _is_telemetry_key_validation():
                send = partial(_telemetry_key_validation_context().run, send)
            # Default executor, not a ``with`` pool: pool exit would join
            # the worker and hold a cancellation (#3142).
            return await loop.run_in_executor(
                None,
                send,
                url,
                headers,
                validation_payload,
            )
        except ImportError:
            return "requests library not available for backend validation"
        except Exception as exc:  # pragma: no cover - defensive thread boundary
            logger.debug(
                _VALIDATE_TRANSPORT_ERROR_EVENT,  # no-echo-ok: module constant, fixed event name
                extra={"error": exc.__class__.__name__},
            )
            return f"transport error: {exc.__class__.__name__}"

    async def _read_key_validation_response(
        self, response: Any, url: str, headers: dict[str, str]
    ) -> str | None:
        """Interpret a non-3xx key-validation answer (a 3xx is refused earlier)."""
        logger.debug(  # no-echo-ok: backend endpoint URL and status code, no credential
            "auth.api_key.validate_response method=POST url=%s status=%s",
            url,
            response.status,
        )
        if response.status == 200:
            try:
                data = await async_json_from_response(response, content_type=None)
            except Exception:
                return _NON_JSON_SUCCESS_BODY_TEXT
            return AuthManager._key_validation_success(
                self, url, headers, data, response
            )
        try:
            raw_body = await async_text_from_response(response)
        except Exception:
            raw_body = None
        return self._interpret_backend_key_validation_response(
            response.status,
            None,
            raw_body=raw_body,
            headers=response.headers,
            url=url,
            api_key=headers.get("X-API-Key"),
        )

    @staticmethod
    def _backend_egress_reason(offline: bool) -> str:
        reason = (
            "backend offline mode enabled" if offline else "backend egress disabled"
        )
        if offline and _is_telemetry_key_validation():
            # Offline can interrupt a telemetry validation already in progress.
            return _WithheldKeyValidation(reason)
        return reason

    def _key_validation_egress_reason(self) -> str | None:
        """Return the reason a backend key validation is blocked, if any."""
        from traigent.utils.env_config import is_backend_offline

        if _is_telemetry_key_validation():
            if may_send_telemetry():
                return None
            return (
                self._backend_egress_reason(True)
                if is_backend_offline()
                else _WithheldKeyValidation("telemetry disabled")
            )
        return self._backend_egress_reason(True) if is_backend_offline() else None

    def _note_explicitly_unrestricted(self, data: Any) -> None:
        if (
            isinstance(data, dict)
            and data.get("valid") is True
            and data.get("optimization_only") is False
        ):
            self._key_validation_unrestricted = True

    def _key_validation_success(
        self, url: str, headers: dict[str, str], data: Any, response: Any
    ) -> str | None:
        if _latch_key_validation(url, headers, data):
            self._server_optimization_only = True
        self._note_explicitly_unrestricted(data)
        return self._interpret_backend_key_validation_response(
            response.status,
            data,
            url=url,
        )

    @staticmethod
    def _interpret_backend_key_validation_response(
        status: int,
        data: Any | None,
        *,
        raw_body: str | None = None,
        headers: Any | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> str | None:
        if status == 200:
            if isinstance(data, dict) and data.get("valid") is True:
                return None
            return _BackendKeyValidationFailure("backend reported key invalid")

        payload = _parse_validation_payload(data, raw_body)
        # Every /keys/validate failure body carries a static setup-guidance
        # envelope under "remediation" whose key names alone - "required_scopes",
        # "required_permissions" - satisfy the scope markers below and in
        # _classify_session_creation_failure, turning every generic 401 into
        # "insufficient scope" and steering users to grant scopes that
        # /keys/validate never checks. The guidance is request-independent, so
        # drop it before it can reach the marker haystack, the propagated
        # detail, or the excerpt.
        if "remediation" in payload:
            payload = {k: v for k, v in payload.items() if k != "remediation"}
            raw_body = json.dumps(payload)
        message = _payload_message(payload)
        code = payload.get("error_code") or payload.get("code")
        body_text = " ".join(
            part for part in (str(code) if code else None, message, raw_body) if part
        ).lower()
        lower_headers = _headers_to_lower_dict(headers)
        redacted_body = _redact_validation_text(raw_body, (api_key,))
        detail = SessionCreationFailureDetail.from_http_response(
            status,
            redacted_body,
            backend_url=url,
        )

        category = AuthManager._backend_validation_category(
            status, body_text, lower_headers
        )

        body_excerpt = _validation_body_excerpt(raw_body, (api_key,))
        status_context = f"HTTP {status}"
        if url:
            status_context = f"{status_context} from POST {url}"
        if body_excerpt:
            status_context = f"{status_context}: {body_excerpt}"
        reason = f"{category} ({status_context})"
        return _BackendKeyValidationFailure(
            reason,
            session_creation_failure=detail,
        )

    @staticmethod
    def _backend_validation_category(
        status: int, body_text: str, lower_headers: dict[str, str]
    ) -> str:
        """Categorise a failed ``/keys/validate`` reply, HTTP status first.

        The status class decides; body text only refines inside 401/403.
        Letting body words win meant a 503 whose text said "unable to verify
        authentication" read as an invalid key, so users rotated a good key
        during an outage instead of retrying (#2845).
        """
        if status == 429:
            return "rate limited"
        if status == 408 or status >= 500:
            return "backend temporarily unavailable"
        if status not in (401, 403):
            return "backend validation failed"

        if status == 403 and AuthManager._validation_edge_blocked(
            body_text, lower_headers
        ):
            return "edge blocked"
        if "expired" in body_text or "expiration" in body_text:
            return "expired API key"
        if status == 403:
            return "insufficient scope"
        return "invalid API key"

    @staticmethod
    def _validation_edge_blocked(body_text: str, lower_headers: dict[str, str]) -> bool:
        if (
            "cf-ray" in lower_headers
            or "cf-mitigated" in lower_headers
            or "x-amzn-waf-action" in lower_headers
            or lower_headers.get("server") == "cloudflare"
        ):
            return True
        if any(
            marker in body_text
            for marker in (
                "cloudflare",
                "error code: 1010",
                "browser_signature_banned",
                "cf-ray",
                "cf-mitigated",
            )
        ):
            return True
        # "waf" is three letters: as a bare substring it matched request ids
        # such as "zx9wafq1kp" and turned a scope problem into "edge blocked".
        return re.search(r"\bwaf\b", body_text) is not None

    def _validate_api_key_with_backend_sync(
        self,
        url: str,
        headers: dict[str, str],
        validation_payload: dict[str, str],
    ) -> str | None:
        """Requests fallback for backend key validation when aiohttp is unavailable."""
        import requests

        from traigent.cloud.client import cloud_backend_egress_disabled
        from traigent.utils.env_config import is_backend_offline

        if (reason := self._key_validation_egress_reason()) is not None:
            return reason
        no_egress = self.no_egress
        if cloud_backend_egress_disabled(no_egress):
            offline = no_egress is not True or is_backend_offline()
            return self._backend_egress_reason(offline)

        try:
            validation_payload = freeze_json_body(validation_payload)
            if (reason := self._key_validation_egress_reason()) is not None:
                return reason
            preflight_requests("POST", url, json=validation_payload)
            response = (
                post_no_redirect_sync(
                    requests.post,
                    url,
                    operation=_BACKEND_KEY_VALIDATION_OPERATION,
                    no_egress=self.no_egress,
                    headers=headers,
                    json=validation_payload,
                    timeout=15,
                )
                if (reason := self._key_validation_egress_reason()) is None
                else None
            )
            if response is None:
                return reason
            observe_requests_response(response)
            # The body is read here, inside the guarded call, for every status, so
            # a mid-body failure is a transport error like a non-streamed one.
            if int(response.status_code) != 200:
                error_body = text_from_response(response, truncate=True, default="")
            else:
                prebuffer_requests_response(response)
                error_body = ""
        except CredentialRedirectRefused:
            return REDIRECT_REFUSED_TEXT
        except requests.Timeout:
            return _VALIDATION_TIMEOUT_TEXT
        except requests.RequestException as exc:
            logger.debug(
                _VALIDATE_TRANSPORT_ERROR_EVENT,  # no-echo-ok: module constant, fixed event name
                extra={"error": exc.__class__.__name__},
            )
            return f"transport error: {exc.__class__.__name__}"

        status = int(response.status_code)
        logger.debug(
            "auth.api_key.validate_response method=POST url=%s status=%s",
            url,
            status,
        )
        if status == 200:
            try:
                data = json_from_response(response)
            except Exception:
                return _NON_JSON_SUCCESS_BODY_TEXT
            if _latch_key_validation(url, headers, data):
                self._server_optimization_only = True
            self._note_explicitly_unrestricted(data)
            return self._interpret_backend_key_validation_response(
                status,
                data,
                url=url,
            )
        return self._interpret_backend_key_validation_response(
            status,
            None,
            raw_body=error_body or None,
            headers=getattr(response, "headers", None),
            url=url,
            api_key=headers.get("X-API-Key"),
        )

    # Helper Methods

    async def _load_credentials(
        self, mode: AuthMode | None = None
    ) -> AuthCredentials | None:
        """Delegate to CredentialResolver.load_credentials."""
        return cast(
            AuthCredentials | None,
            await self._credential_resolver.load_credentials(mode),
        )

    async def _load_cached_credentials(self) -> AuthCredentials | None:
        """Delegate to CredentialResolver.load_cached."""
        return cast(
            AuthCredentials | None, await self._credential_resolver.load_cached()
        )

    async def _load_env_credentials(self, mode: AuthMode) -> AuthCredentials | None:
        """Delegate to CredentialResolver.load_from_env."""
        return cast(
            AuthCredentials | None,
            await self._credential_resolver.load_from_env(mode),
        )

    async def _cache_credentials(self, credentials: AuthCredentials) -> None:
        """Delegate to CredentialResolver.cache."""
        await self._credential_resolver.cache(credentials)

    def _encrypt_credentials(self, credentials: AuthCredentials) -> dict[str, Any]:
        """Delegate to CredentialResolver.encrypt."""
        return cast(dict[str, Any], self._credential_resolver.encrypt(credentials))

    def _decrypt_credentials(self, encrypted_data: dict[str, Any]) -> dict[str, Any]:
        """Delegate to CredentialResolver.decrypt."""
        return cast(dict[str, Any], self._credential_resolver.decrypt(encrypted_data))

    def _generate_service_signature(self, target: str) -> str:
        """Generate service-to-service authentication signature."""
        if not self._credentials or not self._credentials.service_key:
            return ""

        timestamp = str(int(time.time()))
        nonce = str(uuid.uuid4())

        # Create signature payload
        payload = f"{target}:{timestamp}:{nonce}"

        # Generate HMAC signature
        signature = hmac.new(
            self._credentials.service_key.encode(), payload.encode(), hashlib.sha256
        ).hexdigest()

        # Return formatted signature
        return f"{timestamp}:{nonce}:{signature}"

    async def _oauth2_client_credentials_flow(
        self, credentials: AuthCredentials
    ) -> dict[str, Any]:
        """Perform OAuth2 client credentials flow."""
        from traigent.cloud.client import raise_if_cloud_egress_disabled

        raise_if_cloud_egress_disabled(
            _OAUTH2_CLIENT_CREDENTIALS_OPERATION, no_egress=self.no_egress
        )

        if not AIOHTTP_AVAILABLE:
            raise RuntimeError("aiohttp not available for OAuth2 flow") from None

        from traigent.config.backend_config import BackendConfig

        try:
            cloud_base_url = await validate_cloud_base_url_async(
                self.config.cloud_base_url or BackendConfig.get_cloud_backend_url(),
                purpose=_OAUTH2_CLIENT_CREDENTIALS_OPERATION,
            )
        except ValueError as exc:
            logger.warning("Rejected unsafe OAuth2 cloud_base_url: %s", exc)
            raise RuntimeError("OAuth2 cloud_base_url is not allowed") from None
        token_url = f"{cloud_base_url}/oauth/token"

        data = {
            "grant_type": "client_credentials",
            "client_id": credentials.client_id,
            "client_secret": credentials.client_secret,
            "scope": (
                " ".join(credentials.scopes) if credentials.scopes else "read write"
            ),
        }

        async with gate_session(
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                trust_env=True,
            )
        ) as session:
            # The client secret is in the body: a 3xx is refused before any body
            # read (CredentialRedirectRefused), never followed, never a token.
            async def read(response: Any) -> dict[str, Any]:
                if response.status == 200:
                    return cast(
                        dict[str, Any], await async_json_from_response(response)
                    )
                await async_text_from_response(
                    response, truncate=True
                )  # drain body; do not propagate upstream content
                raise RuntimeError(f"OAuth2 flow failed with HTTP {response.status}")

            return await post_no_redirect_async(
                session,
                token_url,
                read=read,
                operation=_OAUTH2_CLIENT_CREDENTIALS_OPERATION,
                no_egress=self.no_egress,
                data=data,
            )

    async def _refresh_token(self) -> AuthResult:
        """Refresh authentication token.

        Delegates to TokenManager but tracks stats locally.
        """
        self._stats["token_refreshes"] += 1
        return await self._token_manager.refresh_access_token()

    async def _refresh_oauth2_token(self) -> AuthResult:
        """Refresh OAuth2 access token.

        Delegates to TokenManager.
        """
        return await self._token_manager.refresh_oauth2()

    async def _authenticate_with_login_dict(
        self, credentials: dict[str, str]
    ) -> AuthResult:
        """Authenticate using interactive login credentials.

        Delegates to PasswordAuthHandler.
        """
        return await self._password_auth_handler.authenticate(credentials)

    def _should_rate_limit_login(self) -> bool:
        """Check if login attempts should be rate limited.

        Delegates to PasswordAuthHandler.
        """
        return self._password_auth_handler._should_rate_limit()

    # Legacy compatibility wrappers -------------------------------------------------

    def _validate_credentials(self, credentials: dict[str, str]) -> bool:
        """Backward-compatible alias for legacy tests."""
        return self._validate_login_credentials(credentials)

    def _should_rate_limit(self) -> bool:
        """Backward-compatible alias for legacy tests."""
        return self._should_rate_limit_login()

    def _get_rate_limit_wait(self) -> float:
        """Calculate exponential backoff delay with jitter.

        Delegates to PasswordAuthHandler.
        """
        return self._password_auth_handler._get_rate_limit_wait()

    def _record_failure(self) -> None:
        """Record failed authentication attempt.

        Delegates to PasswordAuthHandler.
        """
        self._password_auth_handler._record_failure()

    def _is_dev_mode_enabled(self) -> bool:
        """Return True when running in an explicitly non-production mode.

        Delegates to PasswordAuthHandler.
        """
        return self._password_auth_handler._is_dev_mode_enabled()

    def _build_dev_token_payload(
        self, credentials: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Generate mock tokens for development-only fallback.

        Delegates to PasswordAuthHandler.
        """
        return self._password_auth_handler._build_dev_token_payload(credentials)

    def _reset_failure_tracking(self) -> None:
        """Reset failure tracking after successful login.

        Delegates to PasswordAuthHandler.
        """
        self._password_auth_handler._reset_failure_tracking()

    def _validate_login_credentials(self, credentials: dict[str, str]) -> bool:
        """Validate email/password credentials without logging sensitive values.

        Delegates to PasswordAuthHandler.
        """
        return self._password_auth_handler._validate_credentials(credentials)

    async def _perform_password_authentication(
        self, credentials: dict[str, str]
    ) -> dict[str, Any] | None:
        """Perform backend authentication via the hardened password handler."""
        return await self._password_auth_handler._perform_authentication(credentials)

    async def _refresh_jwt_token_secure(self, refresh_token_value: str) -> AuthResult:
        """Refresh JWT access token using secure stored refresh token.

        Delegates to TokenManager.
        """
        return await self._token_manager.refresh_jwt_secure(refresh_token_value)

    def _build_credentials_from_token_data(
        self, token_data: dict[str, Any]
    ) -> AuthCredentials:
        """Construct AuthCredentials from token payload.

        Delegates to TokenManager, but also updates APIKey on AuthManager.
        """
        credentials = self._token_manager.build_credentials_from_token_data(token_data)

        # AuthManager-specific: update _api_key if present
        api_key = token_data.get("api_key") or token_data.get("apiKey")
        if api_key and self._validate_key_format(api_key):
            raw_permissions = token_data.get("permissions")
            permissions = (
                {
                    str(permission): enabled
                    for permission, enabled in raw_permissions.items()
                    if isinstance(enabled, bool)
                }
                if isinstance(raw_permissions, dict)
                else {}
            )
            self._api_key = APIKey(
                key=api_key,
                name="cli",
                created_at=datetime.now(UTC),
                permissions=permissions,
            )

        return credentials

    def _store_secure_tokens(self, token_data: dict[str, Any]) -> None:
        """Store access and refresh tokens using SecureToken wrappers.

        Delegates to TokenManager.
        """
        self._token_manager.store_tokens(token_data)

    def _clear_secure_tokens(self) -> None:
        """Clear secure token storage.

        Delegates to TokenManager and also clears API key token.
        """
        self._token_manager.clear_tokens()
        self._clear_api_key_token()

    def _schedule_token_refresh(self, credentials: AuthCredentials) -> None:
        """Schedule automatic token refresh.

        Delegates to TokenManager.
        """
        self._token_manager.schedule_refresh(credentials)

    def _set_refresh_task(self, task: asyncio.Task[Any]) -> None:
        """Track background refresh tasks and surface failures.

        Delegates to TokenManager.
        """
        self._token_manager._set_refresh_task(task)

    # Utility Methods

    def get_auth_status(self) -> AuthStatus:
        """Get current authentication status."""
        return self._auth_status

    def get_credentials_info(self) -> dict[str, Any] | None:
        """Get non-sensitive credentials information."""
        if not self._credentials:
            return None

        return {
            "mode": self._credentials.mode.value,
            "has_api_key": bool(self._credentials.api_key),
            "has_jwt_token": bool(self._credentials.jwt_token),
            "has_refresh_token": bool(self._credentials.refresh_token),
            "expires_at": self._credentials.expires_at,
            "scopes": self._credentials.scopes,
            "metadata": _sanitize_credentials_metadata(self._credentials.metadata),
        }

    def get_statistics(self) -> dict[str, Any]:
        """Get authentication statistics."""
        return {
            **self._stats,
            "auth_status": self._auth_status.value,
            "has_credentials": bool(self._credentials),
            "last_refresh_attempt": self._last_refresh_attempt,
        }


# AuthenticationError now imported from traigent.utils.exceptions

# ============================================================================
# Helper Functions
# ============================================================================


def get_auth_headers() -> dict[str, str]:
    """Get authentication headers for API requests (legacy compatibility).

    Returns:
        Headers dict with authentication
    """
    from traigent.cloud.credential_manager import CredentialManager

    return cast(dict[str, str], CredentialManager.get_auth_headers())


def get_auth_manager() -> AuthManager:
    """Create a new :class:`AuthManager` instance."""

    # Could implement singleton pattern if needed
    return AuthManager()


# ============================================================================
# Security Audit Functions
# ============================================================================


def log_auth_event(
    event_type: str, success: bool, metadata: dict[str, Any] | None = None
) -> None:
    """Log authentication events for security audit.

    Args:
        event_type: Type of auth event (login, refresh, logout)
        success: Whether the event was successful
        metadata: Additional context (no sensitive data)
    """
    # Create audit log entry
    audit_entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event_type": event_type,
        "success": success,
        "metadata": metadata or {},
    }

    # Never log sensitive data
    metadata_dict = cast(dict[str, Any], audit_entry["metadata"])
    if "password" in metadata_dict:
        del metadata_dict["password"]
    if "token" in metadata_dict:
        del metadata_dict["token"]

    # Log as JSON for easy parsing
    logger.info(f"AUDIT: {json.dumps(audit_entry)}")


def constant_time_compare(a: str, b: str) -> bool:
    """Compare two strings in constant time to prevent timing attacks.

    Args:
        a: First string
        b: Second string

    Returns:
        True if strings are equal
    """
    return hmac.compare_digest(a.encode(), b.encode())


# Public alias retained for callers (and tests) that import the manager under
# its descriptive name. ``AuthManager`` is the canonical implementation.
UnifiedAuthManager = AuthManager
