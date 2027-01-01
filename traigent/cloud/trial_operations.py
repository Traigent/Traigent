"""Trial management operations for Traigent Cloud Client.

This module handles trial registration, result submission, and metrics tracking
for optimization experiments.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability FUNC-CLOUD-HYBRID REQ-CLOUD-009 SYNC-CloudHybrid

import asyncio
import copy
import hashlib
import json
import math
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from traigent._version import get_version
from traigent.cloud._config_run_url import build_config_run_url
from traigent.cloud.client import (
    CloudEgressBlockedError,
    raise_if_cloud_egress_disabled,
)
from traigent.cloud.dtos import MeasuresDict
from traigent.cloud.session_budgets import (
    ensure_cost_metric_for_budgeted_completed_submission,
)
from traigent.cloud.session_operations import _run_on_private_loop
from traigent.cloud.validators import validate_configuration_run_submission
from traigent.config.backend_config import BackendConfig
from traigent.core.session_types import (
    PROJECT_CONTEXT_REQUIRED_MESSAGE,
    SessionCreationFailureDetail,
    normalize_next_trial_payload,
    safe_http_error_summary,
)
from traigent.labels.transport_gate import client_origins, gate_session
from traigent.security.redaction import redact_mapping_for_log
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.bounded_read import (
    async_json_from_response,
    async_text_from_response,
    loads_json_depth_safe,
)
from traigent.utils.env_config import is_backend_offline, resolve_environment_label
from traigent.utils.example_manifest import (
    EXAMPLE_MANIFEST_KEY,
    closed_example_manifest,
)
from traigent.utils.logging import get_logger
from traigent.utils.send_policy import _TelemetryAuthSuppressed
from traigent.utils.thread_timeout import run_in_thread_with_timeout
from traigent.utils.trial_costs import is_cost_unmeasured, lift_cost_floor_to_body
from traigent.utils.wire_text import (
    filter_summary_stats,
    filter_summary_stats_metadata,
    filter_wire_metadata,
)

# HTTP Content-Type header constant
_JSON_CONTENT_TYPE_HEADER = {"Content-Type": "application/json"}
#: Summary aggregates whose mean is a placeholder when cost went unmeasured.
_SUMMARY_COST_AGGREGATES = frozenset(
    {"input_cost", "output_cost", "total_cost", "cost"}
)

# Optional aiohttp dependency handling
try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

if TYPE_CHECKING:
    from traigent.cloud.backend_client import BackendIntegratedClient

logger = get_logger(__name__)


def resolve_privacy_enabled(client: Any) -> bool:
    """Return the effective privacy-mode flag for a backend client or owner."""

    client_attrs = getattr(client, "__dict__", {})
    traigent_config = client_attrs.get("traigent_config") or client_attrs.get(
        "_traigent_config"
    )
    if traigent_config is not None:
        return bool(getattr(traigent_config, "privacy_enabled", False))
    if "privacy_enabled" in client_attrs:
        return bool(client_attrs["privacy_enabled"])
    return False


def _positive_finite_float(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        return float(value)
    return None


#: Results-route statuses that mean "retry later" rather than "rejected" (#2818).
_TRANSIENT_SUBMIT_STATUSES = frozenset({408, 425, 429})
#: Of those, only 425 (too early) and 429 (rate limited) are re-sent: both mean
#: the server did not process the request. A 408 may have been processed, so a
#: blind re-send of the results could duplicate it; it is reported unacknowledged.
_RETRYABLE_SUBMIT_STATUSES = frozenset({425, 429})
_TRIAL_SUBMIT_MAX_ATTEMPTS = 3
_TRIAL_SUBMIT_MAX_WAIT_SECONDS = 5.0


def _submit_retry_delay(response: Any, attempt: int) -> float:
    """Seconds to wait before retrying a transient submit: Retry-After, capped."""
    headers = getattr(response, "headers", None)
    raw = None
    if isinstance(headers, Mapping):
        raw = headers.get("Retry-After")
    try:
        wait = float(raw) if raw is not None else 0.5 * (2**attempt)
    except (TypeError, ValueError):
        wait = 0.5 * (2**attempt)
    if not math.isfinite(wait) or wait < 0:
        wait = 0.5 * (2**attempt)
    return min(wait, _TRIAL_SUBMIT_MAX_WAIT_SECONDS)


def _summary_aggregate_scalar(aggregate: Any) -> tuple[bool, Any]:
    """(has_scalar, scalar) for one summary aggregate entry."""
    if isinstance(aggregate, dict):
        if "mean" not in aggregate:
            return False, None
        return True, aggregate["mean"]
    return True, aggregate


def _is_wire_scalar(scalar: Any) -> bool:
    """True for a null or a real number (not bool): the scalar wire contract."""
    return scalar is None or (
        not isinstance(scalar, bool) and isinstance(scalar, (int, float))
    )


def _closed_stop_reason(reason: Any) -> str | None:
    """Map a backend-supplied stop reason onto the closed SDK vocabulary (#2555).

    Falsy values stay ``None``; anything outside ``StopReason`` (including
    non-strings) renders as ``"unknown"`` so server text never reaches logs,
    warnings or reprs.
    """
    if not reason:
        return None
    from typing import get_args

    from traigent.api.types import StopReason

    if isinstance(reason, str) and reason in get_args(StopReason):
        return reason
    return "unknown"


def _as_duration_seconds(value: Any) -> float | None:
    """Return ``value`` as finite non-negative seconds, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _trial_duration_seconds(
    metadata: Mapping[str, Any], metrics: Mapping[str, Any]
) -> float | None:
    """Measured trial duration in seconds, or None when none was measured.

    Prefers the trial's own ``duration`` carried in the backend metadata, then
    the ``duration`` metric, then ``execution_time_ms`` (milliseconds). Never
    fabricates a value: absence stays absent so the service does not record a
    made-up zero as a measurement.
    """
    for source, key, scale in (
        (metadata, "duration", 1.0),
        (metrics, "duration", 1.0),
        (metrics, "execution_time_ms", 0.001),
    ):
        seconds = _as_duration_seconds(source.get(key))
        if seconds is not None:
            return seconds * scale
    return None


@dataclass(frozen=True)
class TrialSlotResult:
    """Neutral result for a backend trial-slot request."""

    trial_id: str | None = None
    optimization_complete: bool = False
    # Closed SDK vocabulary only (StopReason members or "unknown", #2555).
    reason: str | None = None
    # Raw backend value: server-supplied, so never repr'd, compared or logged.
    raw_reason: str | None = field(default=None, repr=False, compare=False)

    def __bool__(self) -> bool:
        return bool(self.trial_id)

    @classmethod
    def acquired(cls, trial_id: str) -> "TrialSlotResult":
        return cls(trial_id=trial_id)

    @classmethod
    def complete(cls, reason: str | None = None) -> "TrialSlotResult":
        return cls(optimization_complete=True, reason=reason)

    @classmethod
    def unavailable(cls) -> "TrialSlotResult":
        return cls()


@dataclass(frozen=True)
class TrialSubmissionResult:
    """Neutral result for a backend trial-result submission."""

    submitted: bool = False
    permanent_rejection: bool = False
    # Backend details.reason: kept readable for callers, but excluded from
    # repr/str so customer-influenced backend text never reaches logs.
    reason: str | None = field(default=None, repr=False)

    def __bool__(self) -> bool:
        return self.submitted

    @classmethod
    def rejected(cls, reason: str | None = None) -> "TrialSubmissionResult":
        return cls(permanent_rejection=True, reason=reason)


_sync_registration_loop: ContextVar[bool] = ContextVar(
    "traigent_sync_registration_loop", default=False
)


# The backend rejects a results request body above 1 MiB with HTTP 413, which
# the SDK treats as permanent (the run drops to local-only). The limit is taken
# from the backend route constant cited in #2964 (not readable from this repo);
# a small margin covers JSON encoder differences.
_MAX_RESULTS_BODY_BYTES = 1_048_576 - 4_096


def _results_body_size(body: Any) -> int:
    """Size in bytes of ``body`` as the HTTP client serializes it (json.dumps)."""
    return len(json.dumps(body).encode("utf-8"))


def _fit_results_body(body: dict[str, Any], trial_id: str) -> dict[str, Any] | None:
    """Fit ``body`` under the request-size cap, never at the report's expense.

    The results are fitted as if no ``example_manifest`` were there; it is added
    back only when it still fits, so it never costs a measure.
    """
    manifest = body.get(EXAMPLE_MANIFEST_KEY)
    fitted = _fit_results(
        {k: v for k, v in body.items() if k != EXAMPLE_MANIFEST_KEY}, trial_id
    )
    if fitted is None or manifest is None:
        return fitted
    with_manifest = {**fitted, EXAMPLE_MANIFEST_KEY: manifest}
    if _results_body_size(with_manifest) <= _MAX_RESULTS_BODY_BYTES:
        return with_manifest
    logger.warning(  # no-echo-ok: server-issued trial id only
        "Trial %s results are sent without the row report: it does not fit "
        "the request-size limit.",
        trial_id,
    )
    return fitted


def _fit_results(body: dict[str, Any], trial_id: str) -> dict[str, Any] | None:
    """Return ``body`` shrunk to fit the request-size cap, or None if it cannot.

    Per-example ``measures`` are the only part trimmed (longest prefix that
    fits, with a WARNING). If the body is still too large without them it is
    NOT sent: an ERROR names the cause instead of a permanent 413 (#2964).
    """
    try:
        if _results_body_size(body) <= _MAX_RESULTS_BODY_BYTES:
            return body
        measures = body.get("measures")
        if not isinstance(measures, list) or not measures:
            raise _ResultsBodyTooLargeError
        trimmed = {k: v for k, v in body.items() if k != "measures"}
        if _results_body_size(trimmed) > _MAX_RESULTS_BODY_BYTES:
            raise _ResultsBodyTooLargeError
        low, high = 0, len(measures)  # largest prefix length that fits
        while low < high:
            mid = (low + high + 1) // 2
            if _results_body_size({**trimmed, "measures": measures[:mid]}) <= (
                _MAX_RESULTS_BODY_BYTES
            ):
                low = mid
            else:
                high = mid - 1
        logger.warning(
            "Trial %s results body exceeds the backend request-size limit; "
            "truncating per-example measures from %s to %s.",
            trial_id,
            len(measures),
            low,
        )
        return {**trimmed, "measures": measures[:low]} if low else trimmed
    except _ResultsBodyTooLargeError:
        logger.error(
            "Trial %s results body exceeds the backend request-size limit "
            "(%s bytes) even without per-example measures (large config or "
            "metadata); not sending it.",
            trial_id,
            _MAX_RESULTS_BODY_BYTES,
        )
        return None
    except (TypeError, ValueError):
        logger.error(
            "Trial %s results body could not be sized for the request-size "
            "limit; not sending it.",
            trial_id,
        )
        return None


class _ResultsBodyTooLargeError(Exception):
    """Internal signal: the body cannot be made to fit."""


class TrialOperations:
    """Handles trial management operations."""

    _SENSITIVE_CONFIG_KEY_PATTERNS = {
        "api_key",
        "apikey",
        "token",
        "secret",
        "password",
        "credential",
        "prompt",
        "response",
        "input",
        "output",
        "content",
        "message",
        "text",
        "query",
        "answer",
        "system_prompt",
        "user_prompt",
    }

    def __init__(self, client: "BackendIntegratedClient"):
        """Initialize trial operations handler.

        Args:
            client: Parent BackendIntegratedClient instance
        """
        self.client = client
        self._auth_error_logged: bool = False
        self._status_update_skip_logged: bool = False

    def _describe_backend(self) -> str:
        """Return sanitized backend connection context for logging."""

        backend_url = (
            self.client.backend_config.backend_base_url
            or BackendConfig.get_backend_url()
        )
        env = resolve_environment_label(default="production")
        return f"backend_url={backend_url}, env={env}"

    def _raise_if_backend_egress_disabled(self, operation: str) -> None:
        """Fail closed before any backend HTTP request."""

        if getattr(self.client, "_url_invalid", False) is True:
            raise CloudEgressBlockedError(operation)
        raise_if_cloud_egress_disabled(
            operation,
            no_egress=getattr(self.client, "no_egress", False),
        )

    def _is_privacy_enabled(self) -> bool:
        """Return the effective privacy-mode flag when this client carries one."""

        return resolve_privacy_enabled(self.client)

    @staticmethod
    def _summarize_actor(info: dict[str, Any] | None) -> str:
        """Return a concise description of an authenticated actor."""

        if not info:
            return "unknown principal"

        parts: list[str] = []
        if info.get("owner_user_id"):
            parts.append(f"user '{info['owner_user_id']}'")
        if info.get("owner_api_key_id") or info.get("owner_api_key_preview"):
            parts.append("api-key configured")
        if info.get("credential_source"):
            parts.append(f"source={info['credential_source']}")

        return ", ".join(parts) if parts else "unknown principal"

    def _log_ownership_forbidden(
        self, session_id: str, action: str, status: int, error_msg: str
    ) -> None:
        """Log consistent guidance for ownership enforcement failures."""

        fingerprint: dict[str, Any] | None = None
        auth = getattr(self.client, "auth_manager", None)
        auth_core = getattr(auth, "auth", None) if auth else None
        get_fingerprint = getattr(auth_core, "get_owner_fingerprint", None)
        if callable(get_fingerprint):
            try:
                fingerprint = get_fingerprint() or {}
            except Exception:  # pragma: no cover - defensive logging only
                fingerprint = {}

        summary = self._summarize_actor(fingerprint)
        logger.error(
            "❌ %s for session %s denied: HTTP %s Forbidden. Session ownership enforcement is active. "
            "Calling credentials: %s. Re-authenticate with the session owner or an admin-scoped token.",
            action,
            session_id,
            status,
            summary,
        )

    @staticmethod
    def _sanitize_for_json(value: Any) -> Any:
        """Recursively convert values so they can be encoded as JSON."""
        from traigent.utils.numpy_compat import convert_numpy_value, is_numpy_type

        if is_numpy_type(value):
            return convert_numpy_value(value)
        if isinstance(value, dict):
            return {
                str(k): TrialOperations._sanitize_for_json(v) for k, v in value.items()
            }
        if isinstance(value, list):
            return [TrialOperations._sanitize_for_json(v) for v in value]
        if isinstance(value, tuple):
            return [TrialOperations._sanitize_for_json(v) for v in value]
        if isinstance(value, set):
            return [TrialOperations._sanitize_for_json(v) for v in value]

        metrics = getattr(value, "metrics", None)
        execution_time = getattr(value, "execution_time", None)
        if metrics is not None or execution_time is not None:
            data = dict(metrics or {})
            if execution_time is not None and "execution_time" not in data:
                data["execution_time"] = execution_time
            return TrialOperations._sanitize_for_json(data)

        return value

    @staticmethod
    def _is_sensitive_config_key(key: str) -> bool:
        """Whether a key matches the existing sensitive-key denylist."""

        key_lower = key.lower().replace("_", "").replace("-", "")
        return any(
            sensitive_key.replace("_", "") in key_lower
            for sensitive_key in TrialOperations._SENSITIVE_CONFIG_KEY_PATTERNS
        )

    @staticmethod
    def _redaction_marker(value: Any) -> str:
        """Return the same redaction marker format used by payload logging."""

        if isinstance(value, str):
            return f"[REDACTED:{len(value)} chars]"
        if isinstance(value, (list, dict, tuple, set)):
            return f"[REDACTED:{type(value).__name__}]"
        return "[REDACTED]"

    @staticmethod
    def _contains_string(value: Any, depth: int = 0) -> bool:
        """Return True when a config value contains free-text string content.

        Strings, and the keys of any non-empty nested dict, count as content.
        """

        if depth > 10:
            return True
        if isinstance(value, str):
            return True
        if isinstance(value, dict):
            # Nested dict keys are customer-authored text (content): any
            # non-empty mapping is treated as string content (fail closed).
            return bool(value)
        if isinstance(value, (list, tuple, set)):
            return any(
                TrialOperations._contains_string(item, depth + 1) for item in value
            )
        return False

    @staticmethod
    def _redact_privacy_config(config: dict[str, Any]) -> dict[str, Any]:
        """Redact tuned config values for privacy-mode backend submission.

        Privacy mode preserves tuned keys for backend attribution, but redacts
        sensitive-key values and all string/free-text values. Numeric, boolean,
        None, and string-free container values pass through after JSON coercion.
        """

        sanitized_config = TrialOperations._sanitize_for_json(config)
        if not isinstance(sanitized_config, dict):
            raise TypeError("privacy config must sanitize to a dictionary")

        redacted_config: dict[str, Any] = {}
        for key, value in sanitized_config.items():
            key_text = str(key)
            if TrialOperations._is_sensitive_config_key(
                key_text
            ) or TrialOperations._contains_string(value):
                redacted_config[key_text] = TrialOperations._redaction_marker(value)
            else:
                redacted_config[key_text] = value
        return redacted_config

    @staticmethod
    def _redact_sensitive_fields(data: Any, depth: int = 0) -> Any:
        """Recursively redact sensitive fields from data for safe logging.

        Redacts: API keys, tokens, passwords, prompts, responses, and other PII.
        """
        if depth > 10:  # Prevent infinite recursion
            return "[MAX_DEPTH]"

        if isinstance(data, dict):
            redacted = {}
            for key, value in data.items():
                if TrialOperations._is_sensitive_config_key(str(key)):
                    redacted[key] = TrialOperations._redaction_marker(value)
                else:
                    redacted[key] = TrialOperations._redact_sensitive_fields(
                        value, depth + 1
                    )
            return redacted
        elif isinstance(data, list):
            return [
                TrialOperations._redact_sensitive_fields(item, depth + 1)
                for item in data[:5]
            ]
        return data

    @asynccontextmanager
    async def _trial_http_session(self) -> AsyncIterator[Any]:
        """Borrow the running loop's pooled session, or own a sync wrapper's.

        ``_ensure_session`` keeps one pool per event loop, so a borrowed session
        always belongs to the running loop. A sync wrapper's temporary loop gets
        a private session closed before the wrapper returns.
        """
        if not _sync_registration_loop.get():
            yield await self.client._ensure_session()
            return
        async with gate_session(
            aiohttp.ClientSession(trust_env=True),
            origins=client_origins(self.client),
            optimization_only=oo_egress.explicit_of(self.client),
        ) as session:
            yield session

    async def register_trial_start(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
    ) -> bool | None:
        """Register a trial start with the backend.

        This creates a configuration run with "running" status before execution begins.

        Args:
            session_id: Session ID
            trial_id: Trial ID (hash-based)
            config: Configuration to be tested

        Returns:
            True if registration succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        # Skip backend calls in offline mode — return None so callers
        # can distinguish "skipped" from "succeeded" (Rule 2: no fake completion).
        if is_backend_offline():
            logger.debug("Offline mode: skipping trial registration for %s", trial_id)
            return None
        self._raise_if_backend_egress_disabled("register trial start")

        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available, skipping trial registration")
            return False

        try:
            # Map status to backend format. This is a configuration-run
            # submission (POST /sessions/{id}/results), so use the config-run
            # wire vocab — a starting trial is RUNNING, not the session-lifecycle
            # ACTIVE the backend would 400-reject (issue #1302).
            backend_status = self.client._map_to_backend_status(
                "in_progress", endpoint="config_run"
            )

            registration_config = (
                self._redact_privacy_config(config)
                if self._is_privacy_enabled()
                else config
            )

            # Prepare trial registration data
            registration_data = {
                "trial_id": trial_id,
                "config": registration_config,
                "status": backend_status,  # Use mapped status (RUNNING)
                "metrics": {},  # Empty metrics at start
            }
            registration_payload = self._sanitize_for_json(registration_data)

            # Prepare headers with API key
            headers = await self.client.auth_manager.augment_headers(
                _JSON_CONTENT_TYPE_HEADER
            )

            async with self._trial_http_session() as session:
                # Use the same endpoint but with "running" status
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/sessions/{session_id}/results"
                registration_payload = oo_egress.project_for_send(
                    oo_egress.PHASE_RESULTS,
                    registration_payload,
                    explicit=oo_egress.policy_of(self.client, headers, url),
                    session_id=session_id,
                )
                if is_backend_offline():
                    return None
                async with session.post(
                    url,
                    json=registration_payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    if response.status in [200, 201]:
                        logger.info(
                            f"✅ Registered trial start for session {session_id}, trial {trial_id}"
                        )
                        return True
                    elif response.status == 403:
                        error_msg = await async_text_from_response(
                            response, truncate=True
                        )
                        self._log_ownership_forbidden(
                            session_id,
                            "Registering trial start",
                            response.status,
                            error_msg,
                        )
                        return False
                    else:
                        logger.warning(
                            "Failed to register trial start: HTTP %s",
                            response.status,
                        )
                        return False

        except Exception as exc:
            if is_backend_offline():
                logger.debug(
                    "Offline mode: trial registration encountered %s; skipping",
                    exc,
                )
                return None
            logger.exception(
                "Error registering trial start for session %s trial %s (%s)",
                session_id,
                trial_id,
                self._describe_backend(),
            )
            return False

    def register_trial_start_sync(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
    ) -> bool | None:
        """Synchronous wrapper for register_trial_start.

        Args:
            session_id: Session ID
            trial_id: Trial ID
            config: Configuration to be tested

        Returns:
            True if registration succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """

        async def _register_async() -> bool | None:
            context_reset = _sync_registration_loop.set(True)
            try:
                return await self.register_trial_start(session_id, trial_id, config)
            finally:
                _sync_registration_loop.reset(context_reset)

        try:
            # Detect the loop first so a RuntimeError raised by the work itself
            # is not mistaken for "no running loop" (#3144).
            try:
                asyncio.get_running_loop()
                in_running_loop = True
            except RuntimeError:
                in_running_loop = False

            if in_running_loop:
                # Loop is running (e.g., in Jupyter, async frameworks).
                # CRITICAL: run_coroutine_threadsafe().result() DEADLOCKS if called
                # from the same thread as the running loop — the loop cannot process
                # the scheduled coroutine while blocked on .result().
                #
                # Solution: execute in a separate thread with its own event loop.

                def _run_in_new_loop() -> bool | None:
                    """Run the async function in a fresh event loop."""
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    try:
                        return new_loop.run_until_complete(_register_async())
                    finally:
                        new_loop.close()

                return run_in_thread_with_timeout(_run_in_new_loop, 60)

            # No running loop: use a private loop. asyncio.run would clear a
            # loop the caller had set on this thread (#3143).
            return _run_on_private_loop(_register_async())
        except Exception:
            logger.exception(
                "Failed to register trial start synchronously for session %s trial %s (%s)",
                session_id,
                trial_id,
                self._describe_backend(),
            )
            return False

    @staticmethod
    def _slot_from_next_trial_data(data: Any, session_id: str) -> TrialSlotResult:
        data = normalize_next_trial_payload(data)
        suggestion = data.get("suggestion") if isinstance(data, dict) else None
        trial_id = suggestion.get("trial_id") if isinstance(suggestion, dict) else None
        if isinstance(trial_id, str) and trial_id:
            logger.debug(
                "Acquired backend trial slot %s for session %s",
                trial_id,
                session_id,
            )
            return TrialSlotResult.acquired(trial_id)
        if isinstance(data, dict) and data.get("should_continue") is False:
            raw = data.get("stop_reason") or data.get("reason")
            slot = TrialSlotResult(
                optimization_complete=True,
                reason=_closed_stop_reason(raw),
                raw_reason=raw if isinstance(raw, str) else None,
            )
            logger.info(
                "Backend next-trial completed optimization for session %s (reason=%s)",
                session_id,
                slot.reason,
            )
            return slot
        logger.info(
            "Backend next-trial returned no slot for session %s (should_continue=%s)",
            session_id,
            (data.get("should_continue") if isinstance(data, dict) else None),
        )
        return TrialSlotResult.unavailable()

    async def request_trial_slot(
        self,
        session_id: str,
    ) -> TrialSlotResult:
        """Acquire a BACKEND-minted trial id (configuration_run) for a session.

        The backend mints configuration_run ids only through its
        ``POST /sessions/{id}/next-trial`` endpoint; a result POST is bound to
        the session by the trial id the backend itself minted, so the SDK MUST
        obtain that id before submitting (a client-hashed id 404s with
        "Trial ... not found in session"). The optimizer still drives the
        config locally — this call is used purely to allocate the trial slot,
        and the backend's own suggested config is irrelevant to the SDK.

        Returns:
            A neutral slot result. ``trial_id`` means a backend-minted slot was
            acquired. ``optimization_complete`` means a successful next-trial
            response explicitly returned ``should_continue=False`` without a
            trial id. Any other no-slot/error condition returns an unavailable
            result; callers still fail closed on it (Rule 2: no fake trial
            acknowledgment).
        """
        # Skip backend calls in offline mode — an unavailable result lets
        # callers distinguish "skipped" from "acquired" (Rule 2: no fake completion).
        if is_backend_offline():
            logger.debug(
                "Offline mode: skipping trial-slot request for session %s",
                session_id,
            )
            return TrialSlotResult.unavailable()
        self._raise_if_backend_egress_disabled("get next trial")

        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available, skipping trial-slot request")
            return TrialSlotResult.unavailable()

        try:
            headers = await self.client.auth_manager.augment_headers(
                _JSON_CONTENT_TYPE_HEADER
            )
            async with self._trial_http_session() as session:
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/sessions/{session_id}/next-trial"
                request_body = oo_egress.project_for_send(
                    oo_egress.PHASE_NEXT_TRIAL,
                    {"session_id": session_id, "previous_results": []},
                    explicit=oo_egress.policy_of(self.client, headers, url),
                    session_id=session_id,
                )
                if is_backend_offline():
                    return TrialSlotResult.unavailable()
                async with session.post(
                    url,
                    json=request_body,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    if response.status in [200, 201]:
                        data = await async_json_from_response(response)
                        return self._slot_from_next_trial_data(data, session_id)
                    if response.status == 403:
                        error_msg = await async_text_from_response(
                            response, truncate=True
                        )
                        self._log_ownership_forbidden(
                            session_id,
                            "Requesting trial slot",
                            response.status,
                            error_msg,
                        )
                        return TrialSlotResult.unavailable()
                    if response.status == 422:
                        error_msg = await async_text_from_response(
                            response, truncate=True
                        )
                        if SessionCreationFailureDetail.from_http_response(
                            422, error_msg
                        ).is_project_context_required:
                            logger.error(PROJECT_CONTEXT_REQUIRED_MESSAGE)
                    logger.warning(
                        "Failed to acquire trial slot for session %s: HTTP %s",
                        session_id,
                        response.status,
                    )
                    return TrialSlotResult.unavailable()
        except Exception as exc:
            if is_backend_offline():
                logger.debug(
                    "Offline mode: trial-slot request encountered %s; skipping",
                    exc,
                )
                return TrialSlotResult.unavailable()
            logger.exception(
                "Error requesting trial slot for session %s (%s)",
                session_id,
                self._describe_backend(),
            )
            return TrialSlotResult.unavailable()

    def _extract_measures_from_metrics(
        self, metrics: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Extract measures and summary_stats from metrics dict.

        Returns:
            tuple of (measures, summary_stats, clean_metrics)
        """
        measures = None
        summary_stats = None
        clean_metrics: dict[str, Any] = {}

        for key, value in metrics.items():
            if key == "measures":
                measures = value
                logger.debug(
                    f"Found measures in metrics dict: "
                    f"{len(measures) if isinstance(measures, list) else 'Not a list'} items"
                )
            elif key == "summary_stats":
                summary_stats = value
                logger.debug("Found summary_stats in metrics dict")
            else:
                clean_metrics[key] = value

        return measures, summary_stats, clean_metrics

    def _build_trial_result_data(
        self,
        trial_id: str,
        config: dict[str, Any],
        clean_metrics: dict[str, Any],
        backend_status: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the trial result data dict.

        Traigent#2271 (P0): the legacy ``execution_mode`` selector is no
        longer sent on this wire path — nothing derives a ``mode``/
        ``execution_mode`` value from ``TraigentConfig.execution_mode``
        here. Both keys are still stripped defensively from any
        caller-supplied metadata so a stray value never rides along.
        """
        result_metadata = copy.deepcopy(metadata or {})
        duration = _trial_duration_seconds(result_metadata, clean_metrics)
        result_metadata.pop("execution_mode", None)
        result_metadata.pop("mode", None)
        result_metadata["sdk_version"] = get_version()
        # Closed key allowlists (#2241) for the free-form maps, applied whenever
        # the key exists (a non-mapping becomes {}), including summary_stats.metadata.
        result_metadata = filter_wire_metadata(result_metadata)
        result_data: dict[str, Any] = {
            "trial_id": trial_id,
            "config": copy.deepcopy(config),
            "metrics": copy.deepcopy(clean_metrics) if clean_metrics else {},
            "status": backend_status,
            "metadata": result_metadata,
        }
        if duration is not None:
            # Top-level, in seconds: the session results contract carries
            # ``duration`` (number >= 0) and the service sums it into the
            # finalize ``total_duration``; omitting it reported 0.0 (#3238).
            result_data["duration"] = duration
        return result_data

    def _log_measures_debug(self, trial_id: str, measures: Any) -> None:
        """Log debug information for measures."""
        if measures is not None:
            logger.debug(f"📊 MEASURES DATA for trial {trial_id}:")
            logger.debug(f"  Type: {type(measures)}")
            logger.debug(
                f"  Count: {len(measures) if isinstance(measures, list) else 'N/A'}"
            )
            if isinstance(measures, list) and len(measures) > 0:
                first_measure = measures[0]
                logger.debug("  COST DEBUG - First measure costs:")
                logger.debug(
                    f"    - input_cost: {first_measure.get('input_cost', 'MISSING')}"
                )
                logger.debug(
                    f"    - output_cost: {first_measure.get('output_cost', 'MISSING')}"
                )
                logger.debug(
                    f"    - total_cost: {first_measure.get('total_cost', 'MISSING')}"
                )
                measure_json = json.dumps(measures[0], indent=2)[:500]
                logger.debug(f"  Full first measure: {measure_json}")
        else:
            # measures are optional metadata; don't surface as a warning to users.
            logger.debug("No measures provided for trial %s (optional)", trial_id)

    @staticmethod
    def _log_summary_stats_cost_debug(summary_stats: dict[str, Any]) -> None:
        stats_metrics = summary_stats.get("metrics", {})
        if isinstance(stats_metrics, dict):
            logger.debug("  COST DEBUG - Summary stats costs:")
            for cost_key in ["cost", "input_cost", "output_cost", "total_cost"]:
                if cost_key in stats_metrics:
                    logger.debug(f"    - {cost_key}: {stats_metrics[cost_key]}")
                else:
                    logger.debug(f"    - {cost_key}: MISSING")

    def _log_summary_stats_debug(self, trial_id: str, summary_stats: Any) -> None:
        """Log debug information for summary_stats."""
        if summary_stats is not None:
            logger.debug(f"SUMMARY_STATS DATA for trial {trial_id}:")
            logger.debug(f"  Type: {type(summary_stats)}")
            logger.debug(
                f"  Keys: {list(summary_stats.keys()) if isinstance(summary_stats, dict) else 'N/A'}"
            )
            if isinstance(summary_stats, dict):
                self._log_summary_stats_cost_debug(summary_stats)
        else:
            # summary_stats is optional metadata; don't surface as a warning to users.
            logger.debug("No summary_stats provided for trial %s (optional)", trial_id)

    def _create_localhost_connector(self) -> Any:
        """Create connector for localhost connections."""
        return None

    async def _handle_trial_success_response(
        self,
        response: Any,
        session_id: str,
        trial_id: str,
        backend_status: str,
        result_data: dict[str, Any],
        clean_metrics: dict[str, Any],
    ) -> bool:
        """Handle successful trial submission response."""
        response_data = await async_json_from_response(response)
        continue_optimization = response_data.get("continue_optimization", True)

        if not continue_optimization:
            logger.debug(
                f"✅ Submitted trial result for session {session_id}, trial {trial_id} "
                f"(session auto-finalized by backend)"
            )
        else:
            logger.debug(
                f"✅ Submitted trial result for session {session_id}, trial {trial_id}"
            )

        # result_data already carries a sanitized "error_message" when the
        # caller supplied one (see the sanitize_error_message() call above
        # this function is invoked from) — forward it so a failed/pruned
        # config run's failure reason actually reaches the backend instead
        # of being dropped on this status-only PUT (Traigent#1885,
        # companion to TraigentBackend#2002).
        config_run_updated = await self.client._update_config_run_status(
            trial_id, backend_status, error_message=result_data.get("error_message")
        )
        if config_run_updated:
            execution_time = result_data.get("execution_time") or result_data.get(
                "duration"
            )
            if "measures" not in result_data:
                measures_updated = await self.client._update_config_run_measures(
                    trial_id, clean_metrics, execution_time
                )
                if not measures_updated:
                    # Trial-result submission itself succeeded (HTTP 2xx above),
                    # so this stays a `True` overall result — but the measures
                    # backfill silently failing (e.g. MetricExtractionError,
                    # api_operations.update_config_run_measures returning False)
                    # must not look identical to ordinary success. Surface it
                    # loudly and record it on the local result metadata so a
                    # degraded trial is distinguishable from a clean one
                    # (Traigent#1724 — was previously swallowed).
                    result_data.setdefault("metadata", {})[
                        "measures_update_degraded"
                    ] = True
                    logger.warning(
                        "⚠️ Measures backfill failed for trial %s after status "
                        "update succeeded; trial result was persisted but "
                        "per-trial measures were not backfilled to the backend "
                        "(degraded, not a full submission failure).",
                        trial_id,
                    )
        else:
            # Same reasoning as the measures branch above (#1724): the trial
            # result POST succeeded, so this stays True, but a failed status
            # PUT leaves the portal run at its previous status and must not
            # look like a clean submission (#3016).
            result_data.setdefault("metadata", {})["status_update_degraded"] = True
            if build_config_run_url(self.client, "", trial_id, "status") is None:
                # Nothing was sent: the same for every trial, so say it once.
                if not self._status_update_skip_logged:
                    self._status_update_skip_logged = True
                    logger.warning(
                        "Config run status updates are skipped because no project "
                        "is configured (TRAIGENT_PROJECT_ID). Trial results are "
                        "still submitted; the backend may show an earlier status."
                    )
            else:
                logger.warning(
                    "⚠️ Config run status update failed after the trial result was "
                    "submitted; the backend may still show the previous status "
                    "(degraded, not a full submission failure).",
                    extra={"trial_id": trial_id},
                )

        return True

    @staticmethod
    def _is_session_not_found_400(status: int, error_text: str) -> bool:
        """Return True only for the specific transient per-worker session-not-found case.

        A 400 is treated as transient only when:
        - status is exactly 400 (not 404, not 5xx), AND
        - the response body signals the *session* (not a trial, config-run, or
          unrelated object) was not found.

        Matches both plain-text patterns and structured JSON error codes so the
        check stays valid if the backend changes its message wording.
        """
        if status != 400:
            return False

        body_lower = error_text.lower()

        # Structured check: parse JSON and look for an error code that unambiguously
        # names a missing session.
        try:
            parsed = loads_json_depth_safe(error_text)
            if isinstance(parsed, dict):
                code = str(parsed.get("code") or parsed.get("error_code") or "").lower()
                if code in {"session_not_found", "session-not-found"}:
                    return True
        except (ValueError, KeyError):
            pass

        # Plain-text heuristic: "session" must be the *subject* of the not-found
        # message, not merely appear somewhere in the text.  Patterns checked:
        #   "session <id> not found"
        #   "session does not exist"
        #   "unknown session"
        # Excluded intentionally: "Trial ... not found in session" or
        # "Configuration run not found" which contain "session" as a prepositional
        # object — these are different error classes and must not be swallowed.
        session_subject_patterns = (
            r"\bsession\b[^.]*\bnot found\b",
            r"\bsession\b[^.]*\bdoes not exist\b",
            r"\bunknown session\b",
        )
        return any(re.search(pat, body_lower) for pat in session_subject_patterns)

    @staticmethod
    def _format_backend_reason(reason: Any) -> str | None:
        """Return a log-safe backend details.reason string."""

        values = reason if isinstance(reason, list) else [reason]
        parts = [
            str(value).strip()
            for value in values
            if value is not None and str(value).strip()
        ]
        return "; ".join(parts) or None

    def _parse_backend_error_reason(self, detail: str) -> str | None:
        parsed = loads_json_depth_safe(detail)
        if isinstance(parsed, dict):
            details = parsed.get("details") or {}
            if isinstance(details, dict):
                return self._format_backend_reason(details.get("reason"))
        return None

    def _handle_trial_error_response(
        self,
        status: int,
        trial_id: str,
        session_id: str,
        url: str,
        error_text: str = "",
    ) -> bool | TrialSubmissionResult:
        """Handle error response from trial submission.

        Logs the HTTP status and response body so callers can diagnose backend
        rejections without inspecting raw network traffic.  When the backend
        returns 400 and the body indicates that the *session* was not found, the
        error is downgraded to INFO with a user-friendly recovery note (see BE
        #1194 — per-worker session storage race).

        Returns:
            True if the error is a transient session-not-found 400 that the
            caller should treat as a skipped upload rather than a hard failure.
            TrialSubmissionResult for permanent backend rejections. False for
            all other errors (caller should degrade backend tracking).
        """
        # Extract a concise user-facing message from the response body when
        # the backend returned JSON with an "error" or "message" field.
        reason: str | None = None
        detail = error_text.strip()
        if detail:
            try:
                reason = self._parse_backend_error_reason(detail)
            except (ValueError, KeyError):
                pass

        if self._is_session_not_found_400(status, error_text):
            # Log the backend detail so the raw body is still visible even
            # though this is a benign transient condition.
            logger.info(
                "Session %s not found on backend — trial %s could not be "
                "uploaded (likely transient per-worker storage; run "
                "`traigent sync` after optimization to upload offline). "
                "Backend detail: %s",
                session_id,
                trial_id,
                safe_http_error_summary(status, error_text),
            )
            return True

        # 408/425/429 are "try again later", not a verdict on the request: the
        # trial is simply not acknowledged (the caller degrades or retries per
        # policy). Calling it a permanent rejection ended cloud tracking for the
        # whole run on one rate-limit reply (#2818).
        if status in _TRANSIENT_SUBMIT_STATUSES:
            logger.warning(
                "Trial result was NOT acknowledged by the backend: %s (a "
                "transient status, not a permanent rejection). Trial %s  Session %s",
                safe_http_error_summary(status, error_text),
                trial_id,
                session_id,
            )
            return False

        # A non-transient 4xx is a PERMANENT rejection. Label it explicitly so it
        # is not mistaken for a transient backend outage. The session manager
        # decides whether execution policy permits local fallback.
        if isinstance(status, int) and 400 <= status < 500:
            logger.error(
                "\u274c Trial submission REJECTED by the backend: %s. "
                "This is a PERMANENT error, NOT a transient outage. "
                "Fix the rejected request to track this trial on the backend; "
                "whether the run continues locally depends on the execution policy.  "
                "Trial %s  Session %s  URL %s",
                safe_http_error_summary(status, error_text),
                trial_id,
                session_id,
                url,
            )
            # ``details.reason`` is the documented caller contract; never fall back to
            # the backend message/error/body (customer text can be echoed there).
            return TrialSubmissionResult.rejected(reason or None)
        logger.warning(
            "\u274c Failed to submit trial result: %s",
            safe_http_error_summary(status, error_text),
        )
        logger.warning(
            "   Trial ID: %s  Session ID: %s  URL: %s", trial_id, session_id, url
        )
        return False

    async def _dispatch_results_response(
        self,
        response: Any,
        session_id: str,
        trial_id: str,
        backend_status: str,
        result_data: dict[str, Any],
        clean_metrics: dict[str, Any],
        url: str,
    ) -> bool | None | TrialSubmissionResult:
        if response.status in [200, 201]:
            return await self._handle_trial_success_response(
                response,
                session_id,
                trial_id,
                backend_status,
                result_data,
                clean_metrics,
            )
        if response.status == 403:
            error_msg = await async_text_from_response(response, truncate=True)
            self._log_ownership_forbidden(
                session_id,
                "Submitting trial results",
                response.status,
                error_msg,
            )
            return False
        error_text = await async_text_from_response(response, truncate=True)
        if (
            response.status == 422
            and SessionCreationFailureDetail.from_http_response(
                422, error_text
            ).is_project_context_required
        ):
            logger.error(PROJECT_CONTEXT_REQUIRED_MESSAGE)
        error_result = self._handle_trial_error_response(
            response.status, trial_id, session_id, url, error_text
        )
        # Return None for transient session-not-found (400 +
        # "not found") so _log_trial_to_backend treats this as
        # a skipped upload
        # rather than a hard backend failure and does not flag
        # the backend as degraded (BE #1194 per-worker storage).
        return None if error_result is True else error_result

    def _log_submission_debug(self, trial_id: str, result_data: dict[str, Any]) -> None:
        """Debug-log the shape (and a redacted preview) of a result submission."""
        logger.debug(f"📤 Submission data for trial {trial_id}:")
        logger.debug(f"   Has measures: {'measures' in result_data}")
        logger.debug(f"   Has summary_stats: {'summary_stats' in result_data}")
        logger.debug(f"   Top-level keys: {list(result_data.keys())}")

        if logger.isEnabledFor(10):  # DEBUG level
            # Content keys (prompts, responses) first, then credential names and
            # credential shapes anywhere in the payload.
            redacted_data = redact_mapping_for_log(
                self._redact_sensitive_fields(result_data)
            )
            payload_json = json.dumps(redacted_data, indent=2, default=str)
            logger.debug(
                f"🔍 Redacted payload (first 1000 chars): {payload_json[:1000]}"
            )

    def _prepare_trial_result_payload(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        backend_status: str,
        error_message: str | None,
        metadata: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Validated result body and clean metrics, or None when rejected."""
        # Extract transport-only fields before validating trial metrics.
        measures, summary_stats, clean_metrics = self._extract_measures_from_metrics(
            metrics
        )

        # Validate key naming and cardinality for numeric metrics. This is
        # a hard contract (mirrors the schema validation below): a trial
        # whose measures violate the MeasuresDict contract must not be
        # submitted with unvalidated numeric metrics silently substituted
        # in (Traigent#1724 — was fail-open, log-only).
        try:
            validated_metrics: dict[str, Any] = dict(MeasuresDict(clean_metrics))
        except (TypeError, ValueError) as validation_error:
            logger.exception(
                "Invalid trial metrics for trial %s: %s. Rejecting submission "
                "(measures contract violation).",
                trial_id,
                validation_error,
            )
            return None

        ensure_cost_metric_for_budgeted_completed_submission(
            client=self.client,
            session_id=session_id,
            metrics=validated_metrics,
            status=backend_status,
            telemetry_sources=(metrics, metadata, measures, summary_stats),
            logger=logger,
        )

        # Build result data
        result_data = self._build_trial_result_data(
            trial_id,
            config,
            validated_metrics,
            backend_status,
            metadata=metadata,
        )

        lift_cost_floor_to_body(result_data)

        # Add measures and summary_stats at the top level if present
        if measures is not None:
            result_data["measures"] = copy.deepcopy(measures)
        self._log_measures_debug(trial_id, measures)

        if summary_stats is not None:
            result_data["summary_stats"] = filter_summary_stats(summary_stats)
        self._log_summary_stats_debug(trial_id, summary_stats)

        # Validate the submission data. Schema validation is authoritative;
        # invalid payloads must not be posted to the backend.
        try:
            validate_configuration_run_submission(result_data)
        except ValueError as e:
            logger.exception(f"Invalid configuration run submission: {e}")
            return None

        if error_message:
            # Wire key MUST be "error_message" — the backend route
            # (traigent_session_routes.py) and TraigentCloudClient both
            # read "error_message"; a key of "error" was silently
            # dropped, so every failed-trial message was lost
            # (Traigent#1724).
            result_data["error_message"] = self.client._sanitize_error_message(
                error_message
            )

        self._log_submission_debug(trial_id, result_data)
        return result_data, clean_metrics

    async def submit_trial_result_via_session(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        status: str,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
        example_manifest: dict[str, Any] | None = None,
    ) -> bool | None | TrialSubmissionResult:
        """Submit trial results via the Traigent session endpoint.

        Args:
            session_id: Session ID
            trial_id: Trial ID (hash-based)
            config: Configuration that was tested
            metrics: Trial metrics
            status: Trial status
            error_message: Optional error message
            metadata: Optional additional metadata to merge into the result payload
            example_manifest: Optional report of the dataset rows the trial owed

        Returns:
            True if submission succeeded, False if it failed,
            TrialSubmissionResult for permanent backend rejections, or None if
            the operation was skipped (e.g. offline mode).
        """
        # Skip backend calls in offline mode — return None so callers
        # can distinguish "skipped" from "succeeded" (Rule 2: no fake completion).
        if is_backend_offline():
            logger.debug(
                "Offline mode: skipping trial result submission for %s",
                trial_id,
            )
            return None
        self._raise_if_backend_egress_disabled("submit trial result")

        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available, skipping result submission")
            return False

        try:
            # Configuration-run submission path -> config-run wire vocab
            # (preserves PRUNED for early-stopped trials; issue #1302).
            backend_status = self.client._map_to_backend_status(
                status, endpoint="config_run"
            )

            prepared = self._prepare_trial_result_payload(
                session_id,
                trial_id,
                config,
                metrics,
                backend_status,
                error_message,
                metadata,
            )
            if prepared is None:
                return False
            result_data, clean_metrics = prepared
            manifest = closed_example_manifest(example_manifest)
            if manifest is not None:
                result_data[EXAMPLE_MANIFEST_KEY] = manifest

            if is_backend_offline():
                return None
            headers = await self.client.auth_manager.augment_headers(
                _JSON_CONTENT_TYPE_HEADER
            )

            async with self._trial_http_session() as session:
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/sessions/{session_id}/results"
                # optimization_only: project the exact body about to be sent (no-op when
                # the mode is off); the same projected copy is what every attempt sends.
                wire_result = oo_egress.project_for_send(
                    oo_egress.PHASE_RESULTS,
                    self._sanitize_for_json(result_data),
                    explicit=oo_egress.policy_of(self.client, headers, url),
                    session_id=session_id,
                )

                fitted = _fit_results_body(wire_result, trial_id)
                if fitted is None:
                    return False
                wire_result = fitted

                for attempt in range(_TRIAL_SUBMIT_MAX_ATTEMPTS):
                    if is_backend_offline():
                        return None
                    async with session.post(
                        url,
                        json=wire_result,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as response:
                        last_attempt = attempt + 1 >= _TRIAL_SUBMIT_MAX_ATTEMPTS
                        if response.status not in _RETRYABLE_SUBMIT_STATUSES or (
                            last_attempt
                        ):
                            return await self._dispatch_results_response(
                                response,
                                session_id,
                                trial_id,
                                backend_status,
                                result_data,
                                clean_metrics,
                                url,
                            )
                        delay = _submit_retry_delay(response, attempt)
                    logger.info(
                        "Trial result submit got a transient HTTP status; "
                        "retrying in %.1fs (attempt %d of %d)",
                        delay,
                        attempt + 2,
                        _TRIAL_SUBMIT_MAX_ATTEMPTS,
                    )
                    await asyncio.sleep(delay)
                raise AssertionError("unreachable: last attempt always returns")

        except _TelemetryAuthSuppressed:  # silent-ok: telemetry opt-out or offline withheld this submission; returning None is its existing not-sent result
            return None
        except Exception as exc:
            return self._trial_submit_failed(exc, session_id, trial_id)

    def _trial_submit_failed(
        self, exc: Exception, session_id: str, trial_id: str
    ) -> bool | None:
        """Log a failed submission: ``None`` when offline, else ``False``."""
        if is_backend_offline():
            logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                "Offline mode: trial result submission encountered %s; skipping",
                exc,
            )
            return None
        logger.exception(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
            "Error submitting trial result for session %s trial %s (%s)",
            session_id,
            trial_id,
            self._describe_backend(),
        )
        return False

    @staticmethod
    def _project_summary_metrics(summary_stats: dict[str, Any]) -> dict[str, Any]:
        """Project aggregate summary metrics onto the scalar wire contract.

        ``summary_stats`` retains the complete pandas.describe()-compatible
        object. The sibling top-level ``metrics`` field accepts only numeric or
        null values, so aggregate entries contribute their explicit ``mean``.
        Already-scalar numeric/null entries pass through. Entries without a
        numeric/null scalar or mean stay only in ``summary_stats``; inventing a
        replacement value would misstate the result.
        """
        summary_metrics = summary_stats.get("metrics", {})
        if not isinstance(summary_metrics, dict):
            return {}

        projected: dict[str, Any] = {}
        # Cost aggregates over examples that had no cost measurement are
        # placeholders, not $0 (#2517): drop their means and send the flag
        # (plus the reported floor) instead.
        cost_flagged = is_cost_unmeasured(summary_metrics)
        for metric_name, aggregate in summary_metrics.items():
            if cost_flagged and metric_name in _SUMMARY_COST_AGGREGATES:
                continue
            has_scalar, scalar = _summary_aggregate_scalar(aggregate)
            if not has_scalar or not _is_wire_scalar(scalar):
                continue
            projected[metric_name] = scalar

        if cost_flagged:
            projected["cost_unmeasured"] = 1.0
            bound = _positive_finite_float(summary_metrics.get("cost_lower_bound"))
            if bound is not None:
                projected["cost_lower_bound"] = bound

        return dict(MeasuresDict(projected))

    async def submit_summary_stats(
        self,
        session_id: str,
        trial_id: str,
        config: dict[str, Any],
        summary_stats: dict[str, Any],
        status: str = "completed",
    ) -> bool | None:
        """Submit summary statistics for privacy-preserving mode.

        Args:
            session_id: Session ID
            trial_id: Trial ID
            config: Configuration that was tested
            summary_stats: pandas.describe()-compatible summary statistics
            status: Trial status (completed/failed)

        Returns:
            True if submission succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        # Skip backend calls in offline mode — return None so callers
        # can distinguish "skipped" from "succeeded" (Rule 2: no fake completion).
        if is_backend_offline():
            logger.debug(
                "Offline mode: skipping summary stats submission for %s",
                trial_id,
            )
            return None
        self._raise_if_backend_egress_disabled("submit summary stats")

        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available, skipping summary stats submission")
            return False

        try:
            # Configuration-run submission path -> config-run wire vocab
            # (issue #1302).
            backend_status = self.client._map_to_backend_status(
                status, endpoint="config_run"
            )

            # Prepare metadata - REQUIRED by backend to avoid NoneType errors
            submission_metadata = {
                **filter_summary_stats_metadata(summary_stats.get("metadata") or {}),
                "mode": "privacy",  # Explicitly set mode for summary stats
                "sdk_version": get_version(),
                "aggregation_method": "pandas.describe",
                "total_examples": summary_stats.get("total_examples", 0),
            }

            # Backend requires the scalar MeasureResults contract at the top
            # level. Keep the complete aggregate object in summary_stats.
            submission_data = {
                "trial_id": trial_id,
                "config": self._redact_privacy_config(config),
                "metrics": self._project_summary_metrics(summary_stats),
                "metadata": submission_metadata,  # REQUIRED - backend expects this
                "status": backend_status,
                # Also include summary_stats for backend to detect privacy mode
                "summary_stats": {
                    **summary_stats,
                    "metadata": filter_summary_stats_metadata(
                        summary_stats.get("metadata") or {}
                    ),
                },
            }
            submission_metrics = submission_data["metrics"]
            if isinstance(submission_metrics, dict):
                ensure_cost_metric_for_budgeted_completed_submission(
                    client=self.client,
                    session_id=session_id,
                    metrics=submission_metrics,
                    status=backend_status,
                    telemetry_sources=(summary_stats, submission_metadata),
                    logger=logger,
                )
                lift_cost_floor_to_body(submission_data)

            # Validate the submission data. Schema validation is authoritative;
            # invalid payloads must not be posted to the backend.
            try:
                validate_configuration_run_submission(submission_data)
                logger.debug("✅ Summary stats submission validated successfully")
            except ValueError as e:
                logger.exception(f"Invalid summary stats submission: {e}")
                return False

            logger.debug(
                "Submitting summary_stats with keys: %s",
                sorted(submission_data.keys()),
            )

            # Prepare headers with API key
            headers = await self.client.auth_manager.augment_headers(
                _JSON_CONTENT_TYPE_HEADER
            )

            async with self._trial_http_session() as session:
                # Submit to session endpoint with summary_stats
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/sessions/{session_id}/results"
                wire_submission = oo_egress.project_for_send(
                    oo_egress.PHASE_SUMMARY_SUBMISSION,
                    self._sanitize_for_json(submission_data),
                    explicit=oo_egress.policy_of(self.client, headers, url),
                    session_id=session_id,
                )
                if is_backend_offline():
                    return None
                async with session.post(
                    url,
                    json=wire_submission,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    if response.status in [200, 201]:
                        logger.info(
                            f"✅ Submitted summary stats for session {session_id}, trial {trial_id}"
                        )
                        return True
                    elif response.status == 403:
                        error_msg = await async_text_from_response(
                            response, truncate=True
                        )
                        self._log_ownership_forbidden(
                            session_id,
                            "Submitting summary stats",
                            response.status,
                            error_msg,
                        )
                        return False
                    else:
                        logger.error(
                            "Failed to submit summary stats: HTTP %s",
                            response.status,
                        )
                        return False

        except Exception as exc:
            if is_backend_offline():
                logger.debug(
                    "Offline mode: summary stats submission encountered %s; skipping",
                    exc,
                )
                return None
            logger.exception(
                "Error submitting summary stats for trial %s (%s)",
                trial_id,
                self._describe_backend(),
            )
            return False

    async def _weighted_scores_response_result(
        self, response: Any, trial_id: str
    ) -> bool:
        if response.status == 200:
            logger.debug(f"Successfully updated weighted scores for trial {trial_id}")
            return True
        if response.status == 400:
            error_msg = await async_text_from_response(response, truncate=True)
            # Check if it's a "Configuration run not found" error
            if "Configuration run not found" in error_msg:
                logger.debug(
                    f"Configuration run not found for trial {trial_id}. "
                    "Skipping weighted score update without counting it as applied."
                )
                return False
        # Auth failures: instance-scoped dedup at DEBUG
        elif response.status in (401, 403):
            if not self._auth_error_logged:
                logger.debug(
                    "Backend auth rejected weighted score update (%s)",
                    response.status,
                )
                self._auth_error_logged = True
            return False
        logger.error(
            "Failed to update weighted scores: HTTP %s",
            response.status,
        )
        return False

    async def update_trial_weighted_scores(
        self,
        trial_id: str,
        weighted_score: float,
        normalization_info: dict[str, Any] | None = None,
        objective_weights: dict[str, float] | None = None,
    ) -> bool | None:
        """Update configuration run with weighted multi-objective scores.

        This method updates the summary_stats of a configuration run with
        weighted scores calculated post-experiment for multi-objective optimization.

        Args:
            trial_id: Trial ID (will be resolved to configuration_run_id)
            weighted_score: The calculated weighted score
            normalization_info: Information about normalization ranges used
            objective_weights: The weights used for each objective

        Returns:
            True if update succeeded, False if it failed,
            None if the operation was skipped (e.g. offline mode).
        """
        # Skip backend calls in offline mode — return None so callers
        # can distinguish "skipped" from "succeeded" (Rule 2: no fake completion).
        if is_backend_offline():
            logger.debug(
                "Offline mode: skipping weighted score update for trial %s", trial_id
            )
            return None
        self._raise_if_backend_egress_disabled("update trial weighted scores")

        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available")
            return False

        try:
            # Prepare summary stats update data
            summary_stats_data = {
                "weighted_score": weighted_score,
                "multi_objective_analysis": {
                    "weighted_score": weighted_score,
                    "normalization_ranges": normalization_info or {},
                    "objective_weights": objective_weights or {},
                    "analysis_timestamp": datetime.now(UTC).isoformat(),
                },
            }

            # Resolve the project first: without one nothing is sent, and no
            # auth preparation (which may call the backend) runs either.
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            url = build_config_run_url(self.client, api_base, trial_id, "summary-stats")
            if url is None:
                logger.warning("No project configured; skipping weighted score update")
                return False

            # Prepare headers with API key
            headers = await self.client.auth_manager.augment_headers(
                _JSON_CONTENT_TYPE_HEADER
            )

            async with self._trial_http_session() as session:
                # Prepare request data
                request_data = oo_egress.project_for_send(
                    oo_egress.PHASE_CONFIGURATION_RUN,
                    {"summary_stats": summary_stats_data},
                    explicit=oo_egress.policy_of(self.client, headers, url),
                )

                try:
                    if is_backend_offline():
                        return None
                    async with session.put(
                        url,
                        json=request_data,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=10),
                    ) as response:
                        return await self._weighted_scores_response_result(
                            response, trial_id
                        )
                except Exception as exc:
                    # Handle connection failures gracefully
                    if AIOHTTP_AVAILABLE and isinstance(
                        exc, aiohttp.ClientConnectorError
                    ):
                        logger.debug(
                            "Cannot connect to backend for weighted score update (trial %s)",
                            trial_id,
                        )
                        return False
                    raise

        except Exception:
            logger.exception(
                "Error updating trial weighted scores for %s (%s)",
                trial_id,
                self._describe_backend(),
            )
            return False

    def _generate_trial_id(
        self,
        session_id: str,
        config: dict[str, Any],
    ) -> str:
        """Generate a deterministic trial ID based on session and configuration.

        Args:
            session_id: Session identifier
            config: Trial configuration

        Returns:
            Unique trial ID
        """
        # Create a deterministic hash from session and config.
        # Sanitize first so numpy scalars (e.g. np.int64 from Optuna suggest_int)
        # don't crash json.dumps — same coercion as _sanitize_for_json.
        config_str = json.dumps(self._sanitize_for_json(config), sort_keys=True)
        hash_input = f"{session_id}:{config_str}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]
