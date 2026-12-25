"""Backend API operations for Traigent Cloud Client.

This module contains methods for interacting with the backend API endpoints,
including session creation, status updates, and configuration run management.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability FUNC-CLOUD-HYBRID FUNC-AGENTS REQ-CLOUD-009 REQ-AGNT-013

import json
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, NoReturn, cast
from urllib.parse import urlparse

from traigent.cloud import content_less as content_less_session
from traigent.cloud._config_run_url import build_config_run_url
from traigent.cloud._detached_raise import raise_detached
from traigent.cloud.auth import AuthenticationError
from traigent.cloud.client import (
    CloudEgressBlockedError,
    CloudRemoteExecutionUnavailableError,
    CloudServiceError,
    SessionContractError,
    raise_if_cloud_egress_disabled,
)
from traigent.cloud.governance import promotion_policy_to_wire, tvl_governance_to_wire
from traigent.cloud.models import (
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentOptimizationRequest,
    AgentOptimizationResponse,
    NextTrialRequest,
    NextTrialResponse,
    SessionCreationRequest,
    SessionCreationResponse,
    TrialResultSubmission,
    session_content_identity_to_wire,
    session_dataset_identity_to_wire,
    session_g1_required_to_wire,
    session_identity_v2_to_wire,
    session_narrative_to_wire,
    session_task_type_to_wire,
)
from traigent.cloud.session_budgets import remember_cost_budget_armed_session
from traigent.cloud.session_objectives import normalize_typed_objectives
from traigent.cloud.smart_pruning import (
    normalize_intermediate_report_payload,
    normalize_smart_pruning_options,
)
from traigent.config.backend_config import (
    BackendConfig,
    EndpointNotConfiguredError,
    endpoint_missing_message,
)
from traigent.config.types import _warn_deprecated_once
from traigent.core.session_types import (
    PROJECT_CONTEXT_REQUIRED_MESSAGE,
    SessionCreationFailureDetail,
    SessionCreationHTTPError,
    safe_http_error_summary,
)
from traigent.labels.transport_gate import gate_session
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.artifact_fingerprints import (
    artifact_fingerprints_to_wire,
    fingerprint_meta_to_wire,
)
from traigent.utils.crew_declaration import (
    SESSION_CREATE_REDIRECT_REFUSED as _SESSION_CREATE_REDIRECT_REFUSED,
)
from traigent.utils.crew_declaration import UNKNOWN_BINDING
from traigent.utils.crew_declaration import (
    crew_declaration_in_body as _crew_declaration_in_body,
)
from traigent.utils.crew_declaration import (
    crew_declaration_to_wire,
    parse_crew_binding,
    without_crew_declaration,
)
from traigent.utils.discrete_domains import (
    discrete_cardinality_for_config_param,
    discrete_values_for_config_param,
    range_definition,
)
from traigent.utils.env_config import is_backend_offline
from traigent.utils.exceptions import MetricExtractionError
from traigent.utils.logging import get_logger
from traigent.utils.validation import validate_numeric_metric
from traigent.utils.wire_text import filter_wire_metadata

# Optional aiohttp dependency handling
try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

    class _AiohttpPlaceholder:
        """Minimal placeholder to satisfy type references when aiohttp missing."""

        class ClientConnectorError(RuntimeError):
            pass

        class ClientError(RuntimeError):
            pass

        _AIOHTTP_MISSING_MSG = "aiohttp is not installed"

        class ClientTimeout:  # pragma: no cover - placeholder
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError(_AiohttpPlaceholder._AIOHTTP_MISSING_MSG)

        class TCPConnector:  # pragma: no cover - placeholder
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError(_AiohttpPlaceholder._AIOHTTP_MISSING_MSG)

        class ClientSession:  # pragma: no cover - placeholder
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError(_AiohttpPlaceholder._AIOHTTP_MISSING_MSG)

    aiohttp = _AiohttpPlaceholder()

# Content-Type header for JSON requests
_JSON_CONTENT_TYPE = "application/json"

if TYPE_CHECKING:
    from traigent.cloud.backend_client import BackendIntegratedClient

logger = get_logger(__name__)

_OP_CREATE_SESSION = "create session"

_LEGACY_SESSION_CONTRACT_DEPRECATION = (
    "Legacy session contract payloads are deprecated. Use the typed session "
    "contract by leaving TRAIGENT_SESSION_CONTRACT unset or setting "
    "TRAIGENT_SESSION_CONTRACT=typed; use offline=True with algorithm='grid' "
    "or algorithm='random' for local-only optimization, and prefer local over "
    "edge_analytics where a compatibility wire value is still required. The "
    "legacy session contract will be removed in a future major release."
)


class TraigentSessionApiResult(tuple):
    """Three-ID session creation result with optional owning context attrs.

    ``warm_start_transfer`` carries the backend's opaque, IP-safe warm-start
    decision block (transfer_mode / refused_reason / search_space_overlap /
    n_seed_configs_applied / ...) when the session-CREATE response includes
    one. The backend communicates the warm-start decision at CREATE time and
    does not resend it at finalize, so dropping it here made the SDK report
    cold-start defaults for valid warm starts (issue #1683, Bug B).
    """

    project_id: str | None
    tenant_id: str | None
    warm_start_transfer: dict[str, Any] | None
    agent_id: str | None
    agent_ref: str | None
    content_less: bool
    crew_binding: Any

    def __new__(
        cls,
        session_id: str,
        experiment_id: str | None,
        experiment_run_id: str | None,
        *,
        project_id: str | None = None,
        tenant_id: str | None = None,
        warm_start_transfer: dict[str, Any] | None = None,
        agent_id: str | None = None,
        agent_ref: str | None = None,
        content_less: bool = False,
        crew_binding: Any = None,
    ):
        obj = super().__new__(cls, (session_id, experiment_id, experiment_run_id))
        obj.crew_binding = crew_binding
        obj.agent_id = agent_id
        obj.agent_ref = agent_ref
        obj.content_less = content_less
        obj.project_id = project_id
        obj.tenant_id = tenant_id
        obj.warm_start_transfer = warm_start_transfer
        return obj


# ---------------------------------------------------------------------------
# Canonical run / configuration-run wire status vocabulary (single source of
# truth — issue #1302).
#
# The backend's ``ExperimentRunStatus`` / ``ConfigurationRunStatus`` enums use
# the run-lifecycle vocabulary (RUNNING / PENDING / NOT_STARTED / ...), NOT the
# session-lifecycle vocabulary (ACTIVE / CREATED / PRUNED). Earlier code mapped
# in-flight SDK states onto ACTIVE / CREATED, which the backend 400-rejects, so
# an SDK-driven run could never persist its in-flight state server-side.
#
# Keep the mapping, the validation gate, and the SDK enums all derived from the
# constants below so they cannot drift apart again.
# ---------------------------------------------------------------------------

# Backend ExperimentRunStatus members (run-lifecycle). PRUNED / PENDING / PAUSED
# specifics differ between experiment-runs and config-runs; see below.
EXPERIMENT_RUN_WIRE_STATUSES: frozenset[str] = frozenset(
    {
        "NOT_STARTED",
        "PENDING",
        "PAUSED",
        "RUNNING",
        "FAILED",
        "COMPLETED",
        "CANCELLED",
        "UNKNOWN",
        "PARTIALLY_DELETED",
    }
)

# Backend ConfigurationRunStatus members (run-lifecycle). Note: config-runs
# accept PRUNED (early-stopping success) but lack PENDING / PAUSED /
# PARTIALLY_DELETED that experiment-runs carry.
CONFIGURATION_RUN_WIRE_STATUSES: frozenset[str] = frozenset(
    {
        "NOT_STARTED",
        "RUNNING",
        "COMPLETED",
        "FAILED",
        "UNKNOWN",
        "CANCELLED",
        "PRUNED",
    }
)

# Neutral fallback emitted/validated when an input status is not recognized.
# Both backend enums carry UNKNOWN, so it is always a safe wire value and never
# fakes success on a failed/running run (issue #1302, AC3).
UNKNOWN_WIRE_STATUS = "UNKNOWN"

# Canonical SDK-lowercase -> run-lifecycle wire mapping. Keys are the SDK's
# lowercase status tokens (and a couple of synonyms); values are the backend
# run-lifecycle members. ``pruned`` is intentionally absent here and handled
# per-endpoint by ``map_to_backend_status`` because experiment-runs do not
# accept PRUNED while config-runs do.
_RUN_STATUS_WIRE_MAP: dict[str, str] = {
    "not_started": "NOT_STARTED",
    "pending": "PENDING",
    "paused": "PAUSED",
    "running": "RUNNING",
    "in_progress": "RUNNING",
    "completed": "COMPLETED",
    "failed": "FAILED",
    "cancelled": "CANCELLED",
    "canceled": "CANCELLED",
    "unknown": "UNKNOWN",
    "partially_deleted": "PARTIALLY_DELETED",
}


def map_status_to_wire(status: str, *, endpoint: str = "experiment_run") -> str:
    """Pure mapper: SDK status token -> backend run-lifecycle wire status.

    Single source of truth for the run / configuration-run status vocabulary
    (issue #1302). The class method ``ApiOperations.map_to_backend_status`` and
    any other caller that needs the wire vocab delegate here so the mapping and
    the validation gate can never drift apart.

    See ``ApiOperations.map_to_backend_status`` for the per-endpoint ``PRUNED``
    handling and fallback semantics.
    """
    token = (status or "").strip().lower()
    valid = (
        CONFIGURATION_RUN_WIRE_STATUSES
        if endpoint == "config_run"
        else EXPERIMENT_RUN_WIRE_STATUSES
    )

    # PRUNED is endpoint-specific: config-runs keep it; the experiment-run enum
    # has no PRUNED member. A pruned run is NOT a successful completion, so fold
    # it to the neutral UNKNOWN rather than claiming COMPLETED — emitting
    # COMPLETED here would be fake completion (no-fake-completion rule).
    if token == "pruned":
        mapped = "PRUNED" if endpoint == "config_run" else UNKNOWN_WIRE_STATUS
    else:
        mapped = _RUN_STATUS_WIRE_MAP.get(token, "")
        if not mapped:
            # Allow already-canonical wire values (any case) to pass through.
            upper = (status or "").strip().upper()
            mapped = upper if upper in valid else ""

    if mapped not in valid:
        logger.warning(
            "Unrecognized %s status %r (resolved to %r); "
            "sending neutral %r so the backend is not given a wrong status",
            endpoint,
            status,
            mapped or None,
            UNKNOWN_WIRE_STATUS,
        )
        mapped = UNKNOWN_WIRE_STATUS

    return mapped


def _typed_configuration_space(space: Any) -> Any:
    """Write each entry of a configuration space in the typed wire contract.

    The entry states the domain the SDK samples from:

    - list → {"type": "categorical", "choices": [...]}
    - (low, high) tuple → an "int" range when both bounds are int, else "float"
    - dict with "low"/"high" → "int" for an int/integer type, else "float"
    - categorical, choice or fixed dict → {"type": "categorical", "choices": [...]}
    - scalar (bool/int/float/str) → {"type": "categorical", "choices": [value]}
    - anything else → pass through for the backend to reject with a clear error
    """
    if not isinstance(space, dict):
        return space
    normalized: dict[str, Any] = {}
    for name, entry in space.items():
        normalized[name] = _typed_configuration_entry(entry)
    return normalized


def _typed_configuration_entry(entry: Any) -> Any:
    if isinstance(entry, list):
        return {"type": "categorical", "choices": list(entry)}
    if isinstance(entry, tuple):
        return range_definition(entry)
    if isinstance(entry, dict):
        return _typed_dict_entry(entry)
    if isinstance(entry, (bool, int, float, str)):
        # Scalar/fixed values use a single-choice categorical on the wire.
        return {"type": "categorical", "choices": [entry]}
    return entry


def _typed_dict_entry(entry: dict[str, Any]) -> dict[str, Any]:
    param_type = str(entry.get("type") or "").lower()
    if ("low" in entry or "high" in entry) and param_type not in {
        "categorical",
        "choice",
        "fixed",
        "constant",
    }:
        if param_type not in {"int", "integer"}:
            # The samplers draw floats unless the type says int.
            return entry if param_type == "float" else {**entry, "type": "float"}
        typed = {**entry, "type": "int"}
        for key in ("low", "high", "step"):
            value = typed.get(key)
            if isinstance(value, float) and value.is_integer():
                typed[key] = int(value)
        return typed
    if param_type == "categorical" and not {"values", "value"} & entry.keys():
        return entry
    values = discrete_values_for_config_param(entry)
    if values is None or values == (entry,):
        return entry
    rest = {k: v for k, v in entry.items() if k not in ("values", "value")}
    return {**rest, "type": "categorical", "choices": list(values)}


#: HTTP statuses of a typed session create that mean "the typed shape was not
#: accepted" and so justify one legacy-contract retry (#2818).
_TYPED_SHAPE_RETRY_STATUSES = frozenset({400, 404, 405, 415, 422, 426})


#: Knob names the legacy grid session contract accepts (#2805). Any other tuned
#: variable is refused by the backend ("unsupported grid knob(s)").
_LEGACY_GRID_KNOBS = frozenset(
    {"agent_platform", "max_tokens", "model", "prompt_template", "temperature", "top_p"}
)
#: The backend rejects session requests over 1 MiB with HTTP 413 (#2805).
_LEGACY_MAX_PAYLOAD_BYTES = 1024 * 1024
#: The backend's own cap on a materialized legacy grid.
_LEGACY_MAX_AXIS_POINTS = 10_000


def _discrete_grid_size(configuration_space: dict[str, Any]) -> int | None:
    """Number of grid points, or ``None`` when any axis is not a finite list."""
    size = 1
    for definition in configuration_space.values():
        count = discrete_cardinality_for_config_param(definition)
        if count is None:
            return None
        size *= max(count, 1)
    return size


def _legacy_grid_points(definition: Any) -> Any:
    """``definition`` as its list of grid points; unchanged when it has no list."""
    if isinstance(definition, list):
        return definition
    count = discrete_cardinality_for_config_param(definition)
    if count is None or count > _LEGACY_MAX_AXIS_POINTS:  # never materialize more
        return definition
    values = discrete_values_for_config_param(definition)
    if values is None or (
        isinstance(definition, (dict, tuple)) and values == (definition,)
    ):
        return definition
    return list(values)


def _legacy_list_blocker(space: Any) -> str | None:
    """Why ``space``, as written for the grid contract, cannot be sent, if so."""
    if not isinstance(space, dict):
        return None
    names = sorted(str(k) for k, v in space.items() if not isinstance(v, list))
    if not names:
        return None
    return (
        "the legacy contract carries only lists of grid points, which cannot be "
        "written for: " + ", ".join(names)
    )


def _legacy_contract_blockers(
    legacy_payload: dict[str, Any], max_trials: int
) -> list[str]:
    """Reasons the legacy grid contract cannot carry this run (#2805).

    Content-free: knob NAMES, counts and sizes only, never values.
    """
    blockers: list[str] = []
    space = legacy_payload.get("search_space")
    if isinstance(space, dict):
        unsupported = sorted(str(k) for k in space if k not in _LEGACY_GRID_KNOBS)
        if unsupported:
            blockers.append(
                "the search space tunes knob(s) the legacy contract rejects: "
                + ", ".join(unsupported)
            )
        list_blocker = _legacy_list_blocker(space)
        if list_blocker:
            blockers.append(list_blocker)
        grid_size = _discrete_grid_size(space)
        if grid_size is not None and grid_size > max_trials:
            blockers.append(
                f"the legacy contract forces grid search, which would "
                f"materialize {grid_size} configurations (max_trials={max_trials})"
            )
    try:
        size = len(json.dumps(legacy_payload, default=str).encode("utf-8"))
    except (TypeError, ValueError):
        size = 0
    if size > _LEGACY_MAX_PAYLOAD_BYTES:
        blockers.append(
            f"the legacy request is {size} bytes, over the backend's "
            f"{_LEGACY_MAX_PAYLOAD_BYTES}-byte limit (HTTP 413)"
        )
    return blockers


class ApiOperations:
    """Handles backend API operations."""

    def __init__(self, client: "BackendIntegratedClient"):
        """Initialize API operations handler.

        Args:
            client: Parent BackendIntegratedClient instance
        """
        self.client = client

    def _raise_if_backend_egress_disabled(self, operation: str) -> None:
        """Fail closed before any backend HTTP request."""

        if getattr(self.client, "_url_invalid", False) is True:
            raise CloudEgressBlockedError(operation)
        raise_if_cloud_egress_disabled(
            operation,
            no_egress=getattr(self.client, "no_egress", False),
        )

    def validate_and_sanitize_url(self, url: str) -> str:
        """Validate and sanitize URL to prevent injection attacks.

        Args:
            url: URL to validate

        Returns:
            Sanitized URL

        Raises:
            ValueError: If URL is invalid or uses unsafe scheme
        """
        if not url:
            raise ValueError("URL cannot be empty") from None

        # Strip whitespace to prevent CVE-2023-24329 bypass on older Python
        url = url.strip()

        # Parse URL
        parsed = urlparse(url)

        # Validate scheme
        allowed_schemes = {"http", "https"}
        if parsed.scheme not in allowed_schemes:
            raise ValueError(
                f"URL scheme must be one of {allowed_schemes}, got {parsed.scheme}"
            )

        # Validate host
        if not parsed.netloc:
            raise ValueError("URL must have a valid host")

        # Check for localhost/private IPs only in development
        if parsed.hostname:
            hostname = parsed.hostname.lower()
            # Allow localhost for development but provide helpful context
            if hostname in ["localhost", "127.0.0.1", "::1"]:
                logger.info(f"🔧 Using local backend URL: {url}")
                logger.info("💡 Traigent is configured for local development mode")
            # Block other private IP ranges
            elif (
                hostname.startswith("192.168.")
                or hostname.startswith("10.")
                or hostname.startswith("172.")
            ):
                logger.warning(f"Using private IP address: {hostname}")

        # Reconstruct clean URL without fragments or unnecessary components
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if parsed.query:
            clean_url += f"?{parsed.query}"

        return clean_url.rstrip("/")

    def map_to_backend_status(
        self, status: str, *, endpoint: str = "experiment_run"
    ) -> str:
        """Map Traigent SDK status values to the backend run-lifecycle wire vocab.

        The SDK uses lowercase tokens (``pending``, ``running``, ``completed``,
        ``not_started`` …). The backend's experiment-run and configuration-run
        status endpoints expect the run-lifecycle enum (``RUNNING``, ``PENDING``,
        ``NOT_STARTED``, ``COMPLETED``, ``FAILED``, ``CANCELLED`` …), NOT the
        session-lifecycle vocab (``ACTIVE`` / ``CREATED`` / ``PRUNED``). Mapping
        in-flight states onto ``ACTIVE`` / ``CREATED`` is exactly the bug from
        issue #1302: the backend 400-rejects those on the run/config PUT path,
        so in-flight states could never persist.

        ``PRUNED`` is handled per-endpoint:

        * ``endpoint="config_run"`` keeps ``pruned`` -> ``PRUNED`` (config-runs
          accept early-stopping as a distinct success-ish outcome).
        * ``endpoint="experiment_run"`` (the default) maps ``pruned`` ->
          ``UNKNOWN`` because the backend ``ExperimentRunStatus`` enum has no
          ``PRUNED`` member. A pruned run is NOT a successful completion, so it
          folds to the neutral ``UNKNOWN`` rather than claiming ``COMPLETED``
          (claiming completion would be fake completion); ``UNKNOWN`` is a valid
          member, so this never produces a 400.

        Unrecognized inputs map to ``UNKNOWN`` (a member of both backend enums),
        never to ``FAILED`` — we must not assert failure on a status we simply
        did not understand.

        Args:
            status: SDK status token (case-insensitive).
            endpoint: ``"experiment_run"`` (default) or ``"config_run"`` —
                selects the per-endpoint ``PRUNED`` handling and the validation
                vocabulary.

        Returns:
            A backend run-lifecycle status member valid for the chosen endpoint.
        """
        return map_status_to_wire(status, endpoint=endpoint)

    def sanitize_error_message(self, error_message: str | None) -> str | None:
        """Reduce an error message to a closed code for transmission.

        Args:
            error_message: Raw error message (never transmitted)

        Returns:
            A member of ``WIRE_ERROR_CODES`` or None
        """
        if not error_message:
            return None

        # Closed code only (#2241): the text may quote a prompt or a model
        # reply, and scrubbing is best effort, so none of it is sent.
        from traigent.utils.wire_text import error_code_for_wire

        return error_code_for_wire(error_message)

    async def create_traigent_session_via_api(
        self, session_request: SessionCreationRequest
    ) -> TraigentSessionApiResult:
        """Create a Traigent optimization session using the new session endpoints.

        Returns:
            TraigentSessionApiResult — unpacks as a tuple of
            (session_id, experiment_id, experiment_run_id) and carries
            owning-context / warm_start_transfer attributes (issue #1683).
        """
        # Skip cloud session creation if backend is offline
        # Note: is_backend_offline() returns True if TRAIGENT_OFFLINE_MODE=true
        if is_backend_offline():
            logger.debug("Backend offline: using local session IDs")
            return TraigentSessionApiResult(
                f"mock_session_{int(time.time())}",
                f"mock_exp_{int(time.time())}",
                f"mock_run_{int(time.time())}",
            )
        raise_if_cloud_egress_disabled(
            _OP_CREATE_SESSION,
            no_egress=getattr(self.client, "no_egress", False),
        )

        ApiOperations._require_aiohttp_for_session_creation()

        try:
            max_trials_value = self._resolve_max_trials(session_request)
            connector = self._build_connector()
            # Resolve the outgoing headers once. The cache scope is derived from
            # exactly these headers, and the request is sent with them.
            headers = await self.client.auth_manager.augment_headers(
                {"Content-Type": _JSON_CONTENT_TYPE}
            )
            session_payload = self._build_session_payload(
                session_request,
                max_trials_value,
                principal=self._principal_for_headers(headers),
            )
            try:
                result = await self._post_session_creation(
                    session_payload, headers, connector
                )
                remember_cost_budget_armed_session(
                    self.client, result[0], session_payload.get("budget")
                )
                await self._send_content_less_labels(session_request, result)
                return result
            except CloudServiceError as typed_exc:
                return await ApiOperations._retry_legacy_session_creation(
                    self,
                    session_request,
                    session_payload,
                    max_trials_value,
                    headers,
                    connector,
                    typed_exc,
                )
        except CloudEgressBlockedError as exc:
            if is_backend_offline():
                raise
            self._handle_generic_session_exception(exc)
        except (SessionContractError, AuthenticationError):
            # Review round 3: contract failures must reach the caller AS
            # THEMSELVES — the generic wrap below would demote them to a
            # plain CloudServiceError and the local-fallback layer would
            # absorb them.
            # #1278: a 401/403 on session creation must reach the caller AS
            # ITSELF. _handle_session_error raises AuthenticationError with the
            # structured 403 detail attached; the generic wrap below would
            # demote it to a plain CloudServiceError (dropping the detail), so
            # session_operations would classify it SESSION_FAILED →
            # BACKEND_UNREACHABLE ("check your network/URL") instead of an
            # auth/permission error (MISSING_PERMISSION / INVALID_OR_REVOKED_KEY).
            raise
        except CloudServiceError as e:
            if getattr(e, "typed_legacy_session_create_400", False):
                raise
            # Keep a quota refusal intact (with its structured detail) so the
            # caller can tell it from a connectivity failure (#2550).
            if ApiOperations._is_quota_or_closed_refusal(e):
                raise
            self._handle_generic_session_exception(e)
        except aiohttp.ClientConnectorError as e:
            self._handle_connector_error(e)
        except aiohttp.ClientError as e:
            self._handle_client_error(e)
        except Exception as e:
            self._handle_generic_session_exception(e)
        raise CloudServiceError("Unexpected session creation failure")

    @staticmethod
    def _require_aiohttp_for_session_creation() -> None:
        """Raise when the aiohttp transport needed for session creation is missing."""
        if not AIOHTTP_AVAILABLE:
            raise CloudServiceError(
                "aiohttp is required for backend session creation. Install "
                "traigent[hybrid] or set TRAIGENT_OFFLINE_MODE=true for "
                "explicit offline local-only mode."
            )

    @staticmethod
    def _is_quota_or_closed_refusal(exc: CloudServiceError) -> bool:
        """Return True when the failure carries a quota or closed refusal."""
        failure = getattr(exc, "session_creation_failure", None)
        return bool(
            getattr(failure, "is_quota_refusal", False)
            or getattr(failure, "is_closed_refusal", False)
        )

    async def _retry_legacy_session_creation(
        self,
        session_request: SessionCreationRequest,
        session_payload: dict[str, Any],
        max_trials_value: int,
        headers: Any,
        connector: Any,
        typed_exc: CloudServiceError,
    ) -> TraigentSessionApiResult:
        # auto-contract fallback: a failed TYPED create may retry the
        # legacy shape ONCE — and only for NON-governed sessions
        # (governed sessions must fail loudly; the legacy contract
        # cannot carry strict mode and silently degrading would
        # launder it — RFC 0001 P7).
        if (
            getattr(typed_exc, "session_create_redirect_refused", False)
            or self._session_contract() != "auto"
            or self._is_governed_request(session_request)
            or "capabilities" in session_payload
        ):
            # A content-less create never falls back to the legacy shape.
            raise
        # A quota/limit refusal is a definitive answer from a reachable
        # backend: the legacy contract would be refused the same way, so
        # do not retry it (#2550).
        typed_failure = getattr(typed_exc, "session_creation_failure", None)
        if getattr(typed_failure, "is_quota_refusal", False) or getattr(
            typed_failure, "is_closed_refusal", False
        ):
            raise
        # Retry only failures that are about the typed REQUEST SHAPE. A 413, a
        # 429, a 5xx would be refused the same way on the legacy contract, so a
        # second POST only wastes a request and hides the real cause (#2818).
        # A failure carrying no HTTP status is unclassified and keeps the
        # existing one-retry behaviour.
        typed_status = getattr(typed_failure, "status_code", None)
        if typed_status is not None and typed_status not in _TYPED_SHAPE_RETRY_STATUSES:
            raise
        logger.warning(
            "Typed session create failed; retrying once with the "
            "legacy contract (non-governed session, "
            "TRAIGENT_SESSION_CONTRACT=auto)"
        )
        _warn_deprecated_once(
            "session_contract:auto_legacy_retry",
            "Auto retry from typed session contract to legacy session "
            f"contract is deprecated. {_LEGACY_SESSION_CONTRACT_DEPRECATION}",
            stacklevel=4,
        )
        crew_declaration_to_wire(session_request, send=False)
        legacy_payload = self._build_legacy_session_payload(
            session_request,
            max_trials_value,
        )
        blockers = _legacy_contract_blockers(legacy_payload, max_trials_value)
        if blockers:
            # Fail fast (#2805): the legacy contract cannot carry this run, so a
            # second POST would only fail later with a confusing parse error.
            status = getattr(typed_failure, "status_code", None)
            code = getattr(typed_failure, "safe_error_code", "unknown")
            raise SessionContractError(
                f"Typed session create was refused (HTTP {status}, {code}) and "
                "the legacy session contract cannot carry this run: "
                + "; ".join(blockers)
                + ". Fix the typed create refusal (set "
                "TRAIGENT_SESSION_CONTRACT=typed to see it without the legacy "
                "retry, and check your account's typed storage), or restrict "
                "the run to the legacy-supported knobs and size, or run "
                "offline with algorithm='grid' or 'random'."
            ) from typed_exc
        try:
            return await self._post_session_creation(legacy_payload, headers, connector)
        except CloudServiceError as legacy_exc:
            typed_detail = getattr(typed_exc, "session_creation_failure", None)
            legacy_detail = getattr(legacy_exc, "session_creation_failure", None)
            typed_status = getattr(typed_detail, "status_code", None)
            legacy_status = getattr(legacy_detail, "status_code", None)
            if typed_status == 400 and legacy_status == 400:
                cast(Any, legacy_exc).typed_legacy_session_create_400 = True
            raise

    def _resolve_max_trials(self, session_request: SessionCreationRequest) -> int:
        """Resolve max trials with logging when falling back to default."""

        value = session_request.max_trials
        if value is None:
            logger.debug("max_trials is None in session_request, using default 10")
            return 10
        return cast(int, value)

    @staticmethod
    def _session_contract() -> str:
        """Resolve the session-create contract (TRAIGENT_SESSION_CONTRACT).

        auto (default): typed create; for NON-governed sessions a failed
        typed create may fall back to the legacy shape once.
        typed: typed create only — failures raise.
        legacy: legacy shape — REFUSED for governed/strict sessions
        (falling back would silently launder strict mode; RFC 0001 P7).
        """
        import os

        contract = os.getenv("TRAIGENT_SESSION_CONTRACT", "auto").strip().lower()
        if contract not in {"auto", "typed", "legacy"}:
            raise SessionContractError(
                "TRAIGENT_SESSION_CONTRACT must be one of auto|typed|legacy; "
                f"got {contract!r}"
            )
        return contract

    @staticmethod
    def _is_governed_request(session_request: SessionCreationRequest) -> bool:
        """A session is governed when it declares a promotion policy or any
        TVL governance — governed sessions must NEVER take the legacy path
        (the legacy contract cannot carry them; dropping them silently is
        the Phase 7 laundering bug all over again)."""
        return bool(session_request.promotion_policy or session_request.tvl_governance)

    def _build_session_payload(
        self,
        session_request: SessionCreationRequest,
        max_trials: int,
        *,
        principal: str | None = None,
    ) -> dict[str, Any]:
        """Build the payload sent to the cloud session creation endpoint.

        Contract-gated (Phase 8): the TYPED shape is the default — it is the
        only shape the backend's governed path accepts (promotion_policy,
        tvl_governance, experiment records for FE hydration). The legacy
        shape survives behind TRAIGENT_SESSION_CONTRACT=legacy for
        non-governed compatibility only.
        """
        contract = self._session_contract()
        optimization_strategy = self._session_optimization_strategy(session_request)
        content_less_options = content_less_session.options_of(session_request)
        if content_less_session.is_enabled(content_less_options):
            if contract == "legacy":
                raise SessionContractError(
                    "Content-less sessions require the typed session contract; "
                    "TRAIGENT_SESSION_CONTRACT=legacy cannot carry them."
                )
            return self._build_content_less_session_payload(
                session_request, max_trials, content_less_options, principal
            )
        if contract == "legacy":
            if optimization_strategy:
                raise SessionContractError(
                    "Named smart optimization requires the typed session contract; "
                    "TRAIGENT_SESSION_CONTRACT=legacy cannot carry "
                    "optimization_strategy."
                )
            if self._is_governed_request(session_request):
                raise SessionContractError(
                    "strict/governed sessions require the typed session "
                    "contract; TRAIGENT_SESSION_CONTRACT=legacy cannot carry "
                    "promotion_policy/tvl_governance (refusing to launder "
                    "strict mode)"
                )
            _warn_deprecated_once(
                "session_contract:TRAIGENT_SESSION_CONTRACT=legacy",
                "TRAIGENT_SESSION_CONTRACT=legacy is deprecated. "
                f"{_LEGACY_SESSION_CONTRACT_DEPRECATION}",
                stacklevel=3,
            )
            crew_declaration_to_wire(session_request, send=False)
            legacy_payload = self._build_legacy_session_payload(
                session_request, max_trials
            )
            list_blocker = _legacy_list_blocker(legacy_payload["search_space"])
            if list_blocker:
                raise SessionContractError(  # no-echo-ok: knob names only
                    f"TRAIGENT_SESSION_CONTRACT=legacy: {list_blocker}"
                )
            return legacy_payload
        return self._build_typed_session_payload(session_request, max_trials)

    def _optimization_only_active(self) -> bool:
        """True when the effective optimization_only policy applies to this client."""
        return bool(oo_egress.is_active(oo_egress.policy_of(self.client)))

    def _build_content_less_session_payload(
        self,
        session_request: SessionCreationRequest,
        max_trials: int,
        options: Any,
        principal: str | None = None,
    ) -> dict[str, Any]:
        """The typed payload rewritten to the content-less identity shape (group 1).

        Legacy identity fields are removed and capabilities / environment / refs added.
        ``principal`` is the cache scope of the outgoing request (None: no cache read
        or write). The cache context for the response is parked on ``self`` for
        ``_post_session_creation`` (consumed once, then cleared).
        """
        payload = self._build_typed_session_payload(
            session_request, max_trials, send_crew=False
        )
        local_keys = content_less_session.local_keys_for(
            session_request, payload.get("metadata") or {}
        )
        cache = content_less_session.RefCache()
        cached = cache.lookup(principal, local_keys)
        used_cache = content_less_session.apply_to_payload(
            payload, options=options, cached_refs=cached
        )
        self._content_less_ctx: (
            tuple[
                content_less_session.RefCache,
                str | None,
                dict[str, str | None],
                dict[str, str],
            ]
            | None
        ) = (cache, principal, local_keys, used_cache)
        return payload

    def _gate_origins(self) -> list[str]:
        """This client's own API base: the origin its gated sessions send to."""
        api_base = (
            self.client.backend_config.api_base_url
            or BackendConfig.get_backend_api_url()
        )
        return [api_base] if isinstance(api_base, str) else []

    def _principal_for_headers(self, headers: dict[str, str]) -> str | None:
        """Cache scope of the exact outgoing headers; None skips the cache (fail closed)."""
        try:
            url = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
        except (AttributeError, ValueError):  # silent-ok: cache skipped, logged
            logger.debug("content-less cache skipped: backend URL unavailable")
            return None
        return content_less_session.principal_for_headers(
            url if isinstance(url, str) else None, headers.items()
        )

    @staticmethod
    def _session_optimization_strategy(
        session_request: SessionCreationRequest,
    ) -> dict[str, Any] | None:
        """Return a real optimization_strategy mapping, ignoring Mock sentinels."""

        strategy = getattr(session_request, "optimization_strategy", None)
        return dict(strategy) if isinstance(strategy, dict) and strategy else None

    @staticmethod
    def _normalize_typed_objectives(objectives: Any) -> list[Any]:
        """Compatibility wrapper around the shared typed objective normalizer."""

        return normalize_typed_objectives(objectives)

    def _build_typed_session_payload(
        self,
        session_request: SessionCreationRequest,
        max_trials: int,
        *,
        send_crew: bool = True,
    ) -> dict[str, Any]:
        """The typed interactive-session contract (TraigentSchema sdk_tuning):
        function_name + configuration_space + objectives at top level select
        the backend's typed path, which preserves governance and creates the
        experiment records the FE hydrates."""
        metadata = dict(session_request.metadata or {})
        evaluation_set = metadata.get("evaluation_set", "default")
        dataset_metadata = dict(session_request.dataset_metadata or {})
        # The typed path requires a positive dataset size.
        size = dataset_metadata.get("size")
        if not isinstance(size, int) or size <= 0:
            dataset_metadata["size"] = 1

        payload: dict[str, Any] = {
            "function_name": session_request.function_name,
            "configuration_space": _typed_configuration_space(
                session_request.configuration_space
            ),
            "objectives": self._normalize_typed_objectives(session_request.objectives),
            "dataset_metadata": dataset_metadata,
            "max_trials": max_trials,
            "metadata": {
                "function_name": session_request.function_name,
                "evaluation_set": evaluation_set,
                **metadata,
            },
        }
        # Agent identity + per-run narrative ride TOP-LEVEL and typed, never
        # tunnelled through `metadata` — same rule the finalize path follows. Each is
        # omitted when unset. Note the optimized path always supplies `agent_key`
        # (set to the portal name, the exact value the backend previously normalized
        # out of `function_name`), so that key IS added there: the payload gains a
        # field but the resolved agent — and therefore the cohort — is unchanged.
        # The two narrative fields are user-authored free text: trimmed to the
        # contract caps, and never used for identity. Shared with CloudClient's
        # direct serializer so the two session-create paths cannot drift.
        payload.update(session_narrative_to_wire(session_request))
        payload.update(session_task_type_to_wire(session_request))
        payload.update(session_g1_required_to_wire(session_request))
        # Declared dataset identity: the backend validates dataset_id /
        # dataset_id_source ONLY on this typed path (_validate_identity_fields
        # in traigent_session_routes.py is gated `if typed`), so this is
        # deliberately NOT mirrored into _build_legacy_session_payload.
        payload.update(session_dataset_identity_to_wire(session_request))
        payload.update(session_content_identity_to_wire(session_request))
        # CHOKE POINT (review round 2): the allowlist serializer runs on the
        # actual request body, not only on the orchestrator path — a direct
        # SessionCreationRequest caller must not be able to serialize
        # unknown/value-shaped policy data (RFC 0001 P8 content freedom).
        wire_policy = promotion_policy_to_wire(session_request.promotion_policy)
        if wire_policy:
            payload["promotion_policy"] = wire_policy
        wire_governance = tvl_governance_to_wire(session_request.tvl_governance)
        if wire_governance:
            payload["tvl_governance"] = wire_governance
        if getattr(session_request, "budget", None):
            payload["budget"] = session_request.budget
        if getattr(session_request, "default_config", None):
            payload["default_config"] = session_request.default_config
        optimization_strategy = self._session_optimization_strategy(session_request)
        if optimization_strategy:
            payload["optimization_strategy"] = optimization_strategy
        if getattr(session_request, "warm_start_from", None):
            payload["warm_start_from"] = session_request.warm_start_from
        smart_pruning = getattr(session_request, "smart_pruning", None)
        wire_smart_pruning = normalize_smart_pruning_options(smart_pruning)
        if wire_smart_pruning:
            payload["smart_pruning"] = wire_smart_pruning
        self._attach_evaluator_identity(payload, session_request)
        self._attach_artifact_fingerprint_payload(payload, session_request)
        # Identity-v2 is typed-only.  The evaluator-definition spelling is a
        # legacy alias; v2 carries its canonical value in evaluator_id so the
        # Schema source/value correlation remains valid.
        identity_v2 = session_identity_v2_to_wire(session_request)
        if "evaluator_id" in identity_v2:
            payload.pop("evaluator_definition_id", None)
        payload.update(identity_v2)
        payload["metadata"] = filter_wire_metadata(payload["metadata"])
        # Only the standard typed path carries a declaration: content-less and
        # optimization_only sessions never send it. Inserted AFTER the filter, which
        # drops any hand-put raw value: only the validated one rides along.
        payload["metadata"].update(
            crew_declaration_to_wire(
                session_request,
                send=send_crew and not self._optimization_only_active(),
            )
        )
        return payload

    def _build_legacy_session_payload(
        self,
        session_request: SessionCreationRequest,
        max_trials: int,
    ) -> dict[str, Any]:
        """The pre-Phase-8 legacy shape (problem_statement/search_space) —
        non-governed compatibility only."""
        metadata = session_request.metadata or {}
        evaluation_set = metadata.get("evaluation_set", "default")
        typed_objectives = normalize_typed_objectives(session_request.objectives)
        first_objective = typed_objectives[0]
        if not isinstance(first_objective, dict):
            raise SessionContractError(
                "Legacy sessions require an objective with an explicit orientation"
            )
        optimization_goal = first_objective.get("orientation")
        search_space = session_request.configuration_space
        if isinstance(search_space, dict):
            search_space = {
                name: _legacy_grid_points(definition)
                for name, definition in search_space.items()
            }

        payload: dict[str, Any] = {
            "problem_statement": session_request.function_name,
            "dataset": {
                "examples": [],  # Privacy mode - no actual data sent
                "metadata": session_request.dataset_metadata,
            },
            "search_space": search_space,
            "optimization_config": {
                "algorithm": "grid",
                "max_trials": max_trials,
                "optimization_goal": optimization_goal,
            },
            "metadata": {
                "function_name": session_request.function_name,
                "evaluation_set": evaluation_set,
                **metadata,
            },
        }
        # Warm-start: never silently drop a user-set prior experiment id, even
        # on the legacy contract (empty string treated as absent). The legacy
        # BE may not consume it yet; the SDK must still forward it.
        if getattr(session_request, "warm_start_from", None):
            payload["warm_start_from"] = session_request.warm_start_from
        if getattr(session_request, "default_config", None):
            payload["default_config"] = session_request.default_config
        smart_pruning = getattr(session_request, "smart_pruning", None)
        wire_smart_pruning = normalize_smart_pruning_options(smart_pruning)
        if wire_smart_pruning:
            payload["smart_pruning"] = wire_smart_pruning
        payload.update(session_g1_required_to_wire(session_request))
        self._attach_evaluator_identity(payload, session_request)
        self._attach_artifact_fingerprint_payload(payload, session_request)
        # filter_wire_metadata drops any hand-put declaration; the legacy path never
        # carries one.
        payload["metadata"] = filter_wire_metadata(payload["metadata"])
        return payload

    @staticmethod
    def _attach_evaluator_identity(
        payload: dict[str, Any], session_request: SessionCreationRequest
    ) -> None:
        """Attach only explicit evaluator registry identifiers."""
        evaluator_id = getattr(session_request, "evaluator_id", None)
        evaluator_definition_id = getattr(
            session_request, "evaluator_definition_id", None
        )
        if isinstance(evaluator_id, str) and evaluator_id.strip():
            payload["evaluator_id"] = evaluator_id.strip()
        if isinstance(evaluator_definition_id, str) and evaluator_definition_id.strip():
            payload["evaluator_definition_id"] = evaluator_definition_id.strip()

    @staticmethod
    def _attach_artifact_fingerprint_payload(
        payload: dict[str, Any],
        session_request: SessionCreationRequest,
    ) -> None:
        artifact_fingerprints = artifact_fingerprints_to_wire(
            getattr(session_request, "artifact_fingerprints", None)
        )
        if artifact_fingerprints is not None:
            payload["artifact_fingerprints"] = artifact_fingerprints

        fingerprint_meta = fingerprint_meta_to_wire(
            getattr(session_request, "fingerprint_meta", None)
        )
        if fingerprint_meta is not None:
            payload["fingerprint_meta"] = fingerprint_meta

    def _build_connector(self) -> Any | None:
        """Create an aiohttp connector when custom transport settings are required."""

        return None

    async def _post_session_creation(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        connector: Any | None,
    ) -> TraigentSessionApiResult:
        """Send the session creation request and handle responses."""

        self._raise_if_backend_egress_disabled(_OP_CREATE_SESSION)
        # optimization_only: rebuild the final body from the closed contract before any
        # bytes leave (no-op, same object, when the mode is off).
        declared_metrics = oo_egress.declared_from_session_payload(payload)
        content_less_ctx: tuple[Any, ...] | None = None
        if "capabilities" in payload:
            content_less_ctx = getattr(self, "_content_less_ctx", None)
            self._content_less_ctx = None
        async with gate_session(
            cast(Any, aiohttp).ClientSession(
                connector=connector,
                trust_env=True,
            ),
            origins=self._gate_origins(),
            optimization_only=oo_egress.explicit_of(self.client),
            strict=content_less_ctx is not None,
        ) as session:
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            url = f"{api_base}/sessions"
            timeout = cast(Any, aiohttp).ClientTimeout(total=30)
            # Final policy check + projection immediately before the send, with the
            # headers already resolved (no await between this and the transport call).
            send_policy = oo_egress.policy_of(self.client, headers, url)
            if oo_egress.is_active(send_policy):
                # Per-request optimization-only egress: never a declaration.
                payload = without_crew_declaration(payload)
            payload = oo_egress.project_for_send(
                oo_egress.PHASE_SESSION_CREATE_AUTO,
                payload,
                explicit=send_policy,
            )
            # The send decision, read off the final body: a binding is only
            # honoured when a declaration actually went out.
            crew_declaration_sent = _crew_declaration_in_body(payload)

            # A declaration-bearing POST never follows a redirect: aiohttp keeps the
            # body on 307/308, so the target (even cross-origin) would receive it.
            send_options: dict[str, Any] = (
                {"allow_redirects": False} if crew_declaration_sent else {}
            )

            self._raise_if_backend_egress_disabled(_OP_CREATE_SESSION)
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
                **send_options,
            ) as response:
                return await self._handle_session_post_response(
                    response,
                    crew_declaration_sent=crew_declaration_sent,
                    content_less_ctx=content_less_ctx,
                    declared_metrics=declared_metrics,
                )

        raise CloudServiceError("Unexpected session creation failure")

    async def _handle_session_post_response(
        self,
        response: Any,
        *,
        crew_declaration_sent: bool,
        content_less_ctx: tuple[Any, ...] | None,
        declared_metrics: list[str],
    ) -> TraigentSessionApiResult:
        """Interpret the session creation response; raise on any non-201 status."""
        if crew_declaration_sent and 300 <= response.status < 400:
            refused = CloudServiceError(_SESSION_CREATE_REDIRECT_REFUSED)
            cast(Any, refused).session_create_redirect_refused = True
            raise refused
        if response.status == 201:
            if content_less_ctx is not None:
                parsed = await self._parse_session_response(
                    response, content_less_ctx=content_less_ctx
                )
            else:
                parsed = await self._parse_session_response(response)
            if not crew_declaration_sent:
                parsed.crew_binding = UNKNOWN_BINDING
            self._remember_session_objectives(parsed, declared_metrics)
            return parsed

        if content_less_ctx is not None and response.status == 404:
            # A cached reference was refused (foreign / unknown): forget the scope.
            cache, principal, _keys, used_cache = content_less_ctx
            if used_cache:
                cache.forget(principal)
        error_msg = await response.text()
        self._handle_session_error(response.status, error_msg)
        raise CloudServiceError("Unexpected session creation failure")

    @staticmethod
    def _remember_session_objectives(result: Any, declared: list[str]) -> None:
        """Record the session's declared metrics for later results projection."""
        try:
            oo_egress.register_session_objectives(result[0], declared)
        except (TypeError, IndexError, KeyError):  # silent-ok: nothing to record
            return

    async def _parse_session_response(
        self, response: Any, content_less_ctx: Any = None
    ) -> TraigentSessionApiResult:
        """Parse the JSON success payload returned by the session endpoint."""

        result = await response.json()
        issued_refs: dict[str, str] = {}
        if content_less_ctx is not None:
            issued_refs = self._accept_content_less_response(result, content_less_ctx)
        metadata = result.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        session_id = result.get("session_id")
        # Never substitute session_id for a missing authoritative id (G1 §1):
        # normalize each independently and leave it None rather than fabricate
        # an id the backend never minted.
        experiment_id = self._optional_context_id(metadata.get("experiment_id"))
        experiment_run_id = self._optional_context_id(metadata.get("experiment_run_id"))
        missing_fields = [
            name
            for name, value in (
                ("experiment_id", experiment_id),
                ("experiment_run_id", experiment_run_id),
            )
            if value is None
        ]
        if missing_fields:
            logger.warning(
                "Backend session-create response is missing %s; leaving "
                "absent rather than substituting session_id.",
                " and ".join(missing_fields),
            )
        project_id = self._optional_context_id(
            result.get("project_id") or metadata.get("project_id")
        )
        tenant_id = self._optional_context_id(
            result.get("tenant_id") or metadata.get("tenant_id")
        )
        # The backend communicates the warm-start decision in the CREATE
        # response (top-level or under metadata) and does not resend it at
        # finalize. Retain the block verbatim (issue #1683, Bug B).
        warm_start_transfer = result.get("warm_start_transfer")
        if not isinstance(warm_start_transfer, dict):
            warm_start_transfer = metadata.get("warm_start_transfer")
        if not isinstance(warm_start_transfer, dict):
            warm_start_transfer = None

        logger.info(
            f"✅ Created Traigent session: {session_id} "
            f"(exp: {experiment_id}, run: {experiment_run_id})"
        )
        parsed = TraigentSessionApiResult(
            session_id,
            experiment_id,
            experiment_run_id,
            project_id=project_id,
            tenant_id=tenant_id,
            warm_start_transfer=warm_start_transfer,
            # Disclosed by the backend for API-key callers; null/absent otherwise.
            # A content_less_v1 session never reads it: that session is addressed
            # by the opaque ``agent_ref`` the 201 advertises.
            agent_id=(
                None
                if content_less_ctx is not None
                else self._optional_context_id(metadata.get("agent_id"))
            ),
            agent_ref=issued_refs.get("agent"),
            content_less=content_less_ctx is not None,
            # Closed status + ids only; a missing or unrecognised field (older
            # backend) reads as status "unknown".
            crew_binding=parse_crew_binding(result.get("crew_binding")),
        )
        if issued_refs:
            cast(Any, parsed).content_less_refs = issued_refs
        return parsed

    async def _send_content_less_labels(
        self, session_request: SessionCreationRequest, result: Any
    ) -> None:
        """Human names go only through the label service writer (when configured)."""
        refs = getattr(result, "content_less_refs", None)
        if not isinstance(refs, dict) or not refs:
            return
        from traigent.labels.transport import send_session_labels

        api_base = (
            self.client.backend_config.api_base_url
            or BackendConfig.get_backend_api_url()
        )

        async def _headers() -> dict[str, str]:
            return cast(
                dict[str, str],
                await self.client.auth_manager.augment_headers(
                    {"Content-Type": _JSON_CONTENT_TYPE}
                ),
            )

        # no header await here: a refresh failure must not fail a created session, and
        # mode off must cost nothing; the scope comes from the configured credential
        policy = oo_egress.policy_of(self.client, None, f"{api_base}/sessions")
        await send_session_labels(
            content_less_session.label_texts(session_request),
            refs,
            api_base,
            _headers,
            policy=policy,
        )

    @staticmethod
    def _accept_content_less_response(result: Any, ctx: Any) -> dict[str, str]:
        """Refuse a Backend without ``content_less_v1``; cache and return the refs it issued."""
        return content_less_session.accept_response(result, ctx)

    @staticmethod
    def _optional_context_id(value: Any) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    async def report_intermediate_progress(
        self, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Report per-trial intermediate progress for cloud smart pruning."""
        wire_payload = normalize_intermediate_report_payload(payload)
        session_id = str(wire_payload.get("session_id", "")).strip()
        trial_id = str(wire_payload.get("trial_id", "")).strip()
        if not session_id or not trial_id:
            return {"prune": False, "prune_reason": None}
        if is_backend_offline():
            logger.debug(
                "Offline mode: skipping intermediate report for session %s trial %s",
                session_id,
                trial_id,
            )
            return {"prune": False, "prune_reason": None}

        self._raise_if_backend_egress_disabled("intermediate report")
        if not AIOHTTP_AVAILABLE:
            logger.debug("aiohttp not available, skipping intermediate report")
            return {"prune": False, "prune_reason": None}
        try:
            headers = await self.client.auth_manager.augment_headers(
                {"Content-Type": _JSON_CONTENT_TYPE}
            )
            async with gate_session(
                cast(Any, aiohttp).ClientSession(
                    connector=self._build_connector(),
                    trust_env=True,
                ),
                origins=self._gate_origins(),
                optimization_only=oo_egress.explicit_of(self.client),
            ) as session:
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/sessions/{session_id}/intermediate-report"
                timeout = cast(Any, aiohttp).ClientTimeout(total=10)
                try:
                    wire_payload = oo_egress.project_for_send(
                        oo_egress.PHASE_INTERMEDIATE_REPORT,
                        wire_payload,
                        explicit=oo_egress.policy_of(self.client, headers, url),
                    )
                except oo_egress.MetadataContractViolation:
                    logger.debug("optimization_only: intermediate report not sent")
                    return {"prune": False, "prune_reason": None}
                if is_backend_offline():
                    return {"prune": False, "prune_reason": None}
                async with session.post(
                    url,
                    json=wire_payload,
                    headers=headers,
                    timeout=timeout,
                ) as response:
                    if response.status == 200:
                        decision = await response.json()
                        if isinstance(decision, dict):
                            return {
                                "prune": bool(decision.get("prune", False)),
                                "prune_reason": decision.get("prune_reason"),
                            }
                        return {"prune": False, "prune_reason": None}

                    error_msg = await response.text()
                    logger.debug(
                        "Intermediate report rejected for session %s trial %s: %s",
                        session_id,
                        trial_id,
                        safe_http_error_summary(response.status, error_msg),
                    )
                    return {"prune": False, "prune_reason": None}
        except aiohttp.ClientError as exc:
            logger.debug(
                "Network error sending intermediate report for session %s trial %s: %s",
                session_id,
                trial_id,
                exc,
            )
            return {"prune": False, "prune_reason": None}

    def _handle_session_error(self, status_code: int, error_msg: str) -> None:
        """Raise structured exceptions for non-success HTTP responses.

        All logging is DEBUG — user-facing warnings are emitted by
        ``BackendSessionManager.handle_session_creation_result()``.
        """
        detail = SessionCreationFailureDetail.from_http_response(status_code, error_msg)
        structured_cause = SessionCreationHTTPError(detail)
        if status_code in (401, 403):
            logger.debug("Backend auth failed: %s", status_code)
            auth_exc = AuthenticationError(
                f"Authentication failed ({status_code}): {detail.one_line_summary()}"
            )
            cast(Any, auth_exc).session_creation_failure = detail
            raise auth_exc from structured_cause

        if detail.is_project_context_required:
            project_exc = CloudServiceError(PROJECT_CONTEXT_REQUIRED_MESSAGE)
            cast(Any, project_exc).session_creation_failure = detail
            raise project_exc from structured_cause

        if status_code in (500, 502, 503, 504):
            logger.debug("Backend HTTP error: %s", status_code)
            service_exc = CloudServiceError(f"Backend HTTP {status_code}")
            cast(Any, service_exc).session_creation_failure = detail
            raise service_exc from structured_cause

        # Never log the backend message/body: it can carry customer text.
        logger.debug(
            "Backend session error: HTTP %s (%s)",
            status_code,
            detail.safe_quota_error_code if detail.is_quota_refusal else "n/a",
        )
        service_exc = CloudServiceError(
            f"Session creation failed: HTTP {status_code}: {detail.one_line_summary()}"
        )
        cast(Any, service_exc).session_creation_failure = detail
        raise service_exc from structured_cause

    def _handle_connector_error(self, error: aiohttp.ClientConnectorError) -> None:
        """Handle aiohttp connector errors — DEBUG only."""
        logger.debug("Backend connection failed: %s", error)
        # Drop the frame's only reference: the raised error's traceback keeps this
        # frame (and its locals) alive for locals-capturing reporters (#3264).
        del error
        raise_detached(CloudServiceError("Backend unavailable (connection failed)"))

    def _handle_client_error(self, error: aiohttp.ClientError) -> None:
        """Handle generic aiohttp client errors — DEBUG only."""
        logger.debug("Network error connecting to backend: %s", error)
        failure = CloudServiceError(f"Network error: {error}")
        del error  # see _handle_connector_error (#3264)
        raise_detached(failure)

    def _handle_generic_session_exception(self, error: Exception) -> None:
        """Handle unexpected exceptions during session creation — DEBUG only."""
        logger.debug("Unexpected error creating session: %s", error)
        raise CloudServiceError(f"Session creation failed: {error}") from error

    async def update_config_run_status(
        self,
        config_run_id: str,
        status: str,
        error_message: str | None = None,
    ) -> bool:
        """Update configuration run status in the backend.

        Args:
            config_run_id: Configuration run ID (same as trial_id)
            status: Status to set. Accepts either an SDK token (``running``,
                ``completed`` …) or an already-mapped wire value; it is always
                normalized to the configuration-run wire vocab before sending so
                the backend never receives a session-lifecycle value
                (issue #1302).
            error_message: Optional failure reason to persist alongside a
                terminal status (e.g. ``failed``/``pruned``). Before this,
                this status-only PUT never sent a failure reason at all, so
                run failures reported through it were lost client-side
                before the wire (Traigent#1885, companion to
                TraigentBackend#2002). Sent as ``error_message`` — the
                canonical key the backend reads; the backend also accepts a
                legacy ``error`` alias for old senders, but new SDK code
                must always use the canonical key. Sanitized/length-capped
                the same way as the session-results path
                (``sanitize_error_message``), so this is safe to call with
                a raw, unsanitized string.

        Returns:
            True if successful, False otherwise
        """
        self._raise_if_backend_egress_disabled("update configuration run status")
        if not AIOHTTP_AVAILABLE:
            return False

        try:
            # Normalize to the configuration-run wire vocab (preserves PRUNED).
            backend_status = self.map_to_backend_status(status, endpoint="config_run")

            # Resolve the project first: without one nothing is sent, and no
            # auth preparation (which may call the backend) runs either.
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            url = build_config_run_url(self.client, api_base, config_run_id, "status")
            if url is None:
                logger.debug("No project configured; skipping config run status update")
                return False

            connector = self._build_connector()

            # Prepare headers with API key
            headers = await self.client.auth_manager.augment_headers(
                {"Content-Type": _JSON_CONTENT_TYPE}
            )

            async with gate_session(
                cast(Any, aiohttp).ClientSession(
                    connector=connector,
                    trust_env=True,
                ),
                origins=self._gate_origins(),
                optimization_only=oo_egress.explicit_of(self.client),
            ) as session:
                status_data: dict[str, Any] = {"status": backend_status}
                sanitized_error_message = self.sanitize_error_message(error_message)
                if sanitized_error_message:
                    status_data["error_message"] = sanitized_error_message
                status_data = oo_egress.project_for_send(
                    oo_egress.PHASE_CONFIGURATION_RUN,
                    status_data,
                    explicit=oo_egress.policy_of(self.client, headers, url),
                )

                if is_backend_offline():
                    raise CloudEgressBlockedError("update configuration run status")
                async with session.put(
                    url,
                    json=status_data,
                    headers=headers,
                    timeout=cast(Any, aiohttp).ClientTimeout(total=10),
                ) as response:
                    if response.status in [200, 204]:
                        logger.debug(
                            f"Updated configuration run {config_run_id} "
                            f"status to {backend_status}"
                        )
                        return True
                    else:
                        error_msg = await response.text()
                        logger.debug(
                            f"Failed to update config run status: {safe_http_error_summary(response.status, error_msg)}"
                        )
                        return False

        except EndpointNotConfiguredError:
            # Strict self-hosted mode: fail closed, never degrade silently.
            raise
        except Exception as e:
            if isinstance(e, CloudEgressBlockedError) and is_backend_offline():
                raise
            logger.debug(f"Error updating config run status: {e}")
            return False

    async def update_config_run_measures(
        self,
        config_run_id: str,
        metrics: dict[str, float],
        execution_time: float | None = None,
    ) -> bool:
        """Update configuration run measures in the backend.

        Args:
            config_run_id: Configuration run ID (same as trial_id)
            metrics: Metrics to convert to measures
            execution_time: Optional execution time in seconds

        Returns:
            True if successful, False otherwise
        """
        self._raise_if_backend_egress_disabled("update configuration run measures")
        if ApiOperations._measures_unavailable(metrics):
            return False

        try:
            # Convert metrics to backend measures format per Traigent schema
            # Map Traigent metrics to standard measure IDs
            mapped_metrics: dict[str, float] = {}

            # Standard Traigent measure mappings with strict validation
            if not ApiOperations._store_score_measures(
                mapped_metrics, config_run_id, metrics
            ):
                return False

            # Include other standard measures if present
            for key in ApiOperations._standard_measure_keys(metrics):
                if not ApiOperations._store_validated_measure(
                    mapped_metrics, config_run_id, key, metrics[key]
                ):
                    return False

            # Include any other metrics as-is, ensuring they are numeric
            for key, value in ApiOperations._other_measures(metrics, mapped_metrics):
                if not ApiOperations._store_validated_measure(
                    mapped_metrics,
                    config_run_id,
                    key,
                    value,
                    hint_suffix=" Custom metrics must be numeric types (int, float).",
                ):
                    return False

            return await ApiOperations._send_config_run_measures(
                self, config_run_id, mapped_metrics, execution_time
            )

        except EndpointNotConfiguredError:
            # Strict self-hosted mode: fail closed, never degrade silently.
            raise
        except Exception as e:
            if isinstance(e, CloudEgressBlockedError) and is_backend_offline():
                raise
            logger.debug(f"Error updating config run measures: {e}")
            return False

    @staticmethod
    def _store_score_measures(
        mapped_metrics: dict[str, float],
        config_run_id: str,
        metrics: dict[str, float],
    ) -> bool:
        """Map accuracy and score; log and return False if either is invalid."""
        if ApiOperations._measure_present(metrics, "accuracy"):
            if not ApiOperations._store_validated_measure(
                mapped_metrics, config_run_id, "accuracy", metrics["accuracy"]
            ):
                return False

        match ApiOperations._score_measure_kind(metrics):
            case "score":
                if not ApiOperations._store_validated_measure(
                    mapped_metrics, config_run_id, "score", metrics["score"]
                ):
                    return False
            case "accuracy":
                mapped_metrics["score"] = mapped_metrics["accuracy"]
        return True

    @staticmethod
    def _store_validated_measure(
        mapped_metrics: dict[str, float],
        config_run_id: str,
        key: str,
        value: Any,
        hint_suffix: str = "",
    ) -> bool:
        """Validate one metric into mapped_metrics; log and return False if invalid."""
        try:
            mapped_metrics[key] = validate_numeric_metric(
                value,
                field_name=key,
                trial_id=config_run_id,
            )
        except MetricExtractionError as e:
            logger.exception(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                f"Invalid '{key}' metric for config run {config_run_id}: {e.message}",
                extra={
                    "hint": f"Ensure your evaluation function returns numeric values for '{key}'. "
                    f"Check that the value is not None, NaN, or Inf.{hint_suffix}",
                    "config_run_id": config_run_id,
                    "field": key,
                    "value": value,
                },
            )
            return False
        return True

    @staticmethod
    def _measures_unavailable(metrics: dict[str, float]) -> bool:
        return not AIOHTTP_AVAILABLE or not metrics

    @staticmethod
    def _measure_present(metrics: dict[str, float], key: str) -> bool:
        return key in metrics and metrics[key] is not None

    @staticmethod
    def _score_measure_kind(metrics: dict[str, float]) -> str:
        if "score" in metrics and metrics["score"] is not None:
            return "score"
        if "accuracy" in metrics and metrics["accuracy"] is not None:
            return "accuracy"
        return "none"

    @staticmethod
    def _standard_measure_keys(metrics: dict[str, float]) -> Iterator[str]:
        for key in [
            "faithfulness",
            "relevance",
            "latency",
            "cost",
            "context_precision",
            "context_recall",
        ]:
            if key in metrics and metrics[key] is not None:
                yield key

    @staticmethod
    def _other_measures(
        metrics: dict[str, float], mapped_metrics: dict[str, float]
    ) -> Iterator[tuple[str, float]]:
        for key, value in metrics.items():
            if key not in mapped_metrics and value is not None:
                yield key, value

    async def _send_config_run_measures(
        self,
        config_run_id: str,
        mapped_metrics: dict[str, float],
        execution_time: float | None,
    ) -> bool:
        # Build measures data in schema-compliant array format
        # Per configuration_run_schema.json, measures must be array of MeasureResult objects
        # Type: dict[str, list[dict[str, float]] | None]
        measures_data: dict[str, list[dict[str, float]] | None]
        if mapped_metrics:
            measure_result = dict(mapped_metrics)
            measures_data = {"measures": [measure_result]}
        else:
            # Omit measures if empty (per schema - use null or omit when no results)
            measures_data = {"measures": None}

        # execution_time is not transmitted via the measures endpoint.
        # It is already included in the trial result payload submitted by
        # submit_trial_result_via_session (result_data["execution_time"]).
        if execution_time is not None:
            logger.debug(
                "execution_time=%s recorded in trial result payload; "
                "not duplicated in measures update.",
                execution_time,
            )

        # Resolve the project first: without one nothing is sent, and no auth
        # preparation (which may call the backend) runs either.
        api_base = (
            self.client.backend_config.api_base_url
            or BackendConfig.get_backend_api_url()
        )
        url = build_config_run_url(self.client, api_base, config_run_id, "measurement")
        if url is None:
            logger.debug("No project configured; skipping config run measures update")
            return False

        connector = self._build_connector()

        # Prepare headers with API key
        headers = await self.client.auth_manager.augment_headers(
            {"Content-Type": _JSON_CONTENT_TYPE}
        )

        async with gate_session(
            cast(Any, aiohttp).ClientSession(
                connector=connector,
                trust_env=True,
            ),
            origins=self._gate_origins(),
            optimization_only=oo_egress.explicit_of(self.client),
        ) as session:
            measures_data = oo_egress.project_for_send(
                oo_egress.PHASE_CONFIGURATION_RUN,
                measures_data,
                explicit=oo_egress.policy_of(self.client, headers, url),
            )

            if is_backend_offline():
                raise CloudEgressBlockedError("update configuration run measures")
            async with session.put(
                url,
                json=measures_data,
                headers=headers,
                timeout=cast(Any, aiohttp).ClientTimeout(total=10),
            ) as response:
                if response.status == 200:
                    logger.debug(
                        f"Updated configuration run {config_run_id} with {len(mapped_metrics)} measures"
                    )
                    return True
                else:
                    error_msg = await response.text()
                    logger.debug(
                        f"Failed to update config run measures: {safe_http_error_summary(response.status, error_msg)}"
                    )
                    return False

    async def update_experiment_run_status_on_completion(
        self, experiment_run_id: str, status: str
    ) -> None:
        """Update experiment run status when session is finalized.

        Args:
            experiment_run_id: Experiment run ID
            status: Status to set (COMPLETED, FAILED, etc.)
        """
        self._raise_if_backend_egress_disabled("update experiment run status")
        if not AIOHTTP_AVAILABLE:
            logger.debug("aiohttp not available, skipping experiment run status update")
            return

        try:
            # Map SDK status to the experiment-run wire vocab. The mapper is the
            # single source of truth and already guarantees a member of
            # EXPERIMENT_RUN_WIRE_STATUSES (UNKNOWN for anything it cannot
            # resolve). The gate below is a defense-in-depth assertion against
            # the same canonical set so the two can never drift (issue #1302).
            backend_status = self.map_to_backend_status(
                status, endpoint="experiment_run"
            )

            if backend_status not in EXPERIMENT_RUN_WIRE_STATUSES:
                logger.warning(
                    "Status %r mapped to non-canonical %r; sending neutral %r",
                    status,
                    backend_status,
                    UNKNOWN_WIRE_STATUS,
                )
                backend_status = UNKNOWN_WIRE_STATUS

            # Prepare headers with API key
            headers = await self.client.auth_manager.augment_headers(
                {"Content-Type": _JSON_CONTENT_TYPE}
            )

            connector = self._build_connector()

            async with gate_session(
                cast(Any, aiohttp).ClientSession(
                    connector=connector,
                    trust_env=True,
                ),
                origins=self._gate_origins(),
                optimization_only=oo_egress.explicit_of(self.client),
            ) as session:
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/experiment-runs/runs/{experiment_run_id}"
                run_status_body = oo_egress.project_for_send(
                    oo_egress.PHASE_CONFIGURATION_RUN,
                    {"status": backend_status},
                    explicit=oo_egress.policy_of(self.client, headers, url),
                )

                if is_backend_offline():
                    raise CloudEgressBlockedError("update experiment run status")
                async with session.put(
                    url,
                    json=run_status_body,
                    headers=headers,
                    timeout=cast(Any, aiohttp).ClientTimeout(total=10),
                ) as response:
                    if response.status in [200, 204]:
                        logger.info(
                            f"✅ Updated experiment run {experiment_run_id} to status {backend_status}"
                        )
                    else:
                        error_text = await response.text()
                        logger.warning(
                            f"Failed to update experiment run status: "
                            f"{safe_http_error_summary(response.status, error_text)}"
                        )
        except EndpointNotConfiguredError:
            logger.warning(endpoint_missing_message("experiment run status update"))
        except Exception as e:
            if isinstance(e, CloudEgressBlockedError) and is_backend_offline():
                raise
            logger.warning(f"Error updating experiment run status: {e}")

    # Cloud API Methods

    def _raise_cloud_remote_unavailable(self, operation: str) -> NoReturn:
        """Raise the standard not-implemented error for remote cloud execution."""
        raise CloudRemoteExecutionUnavailableError(operation)

    async def create_cloud_session(
        self, request: SessionCreationRequest
    ) -> SessionCreationResponse:
        """Reserved cloud session path; fails closed until remote execution exists."""
        _ = request
        self._raise_cloud_remote_unavailable("create_cloud_session")

    async def get_cloud_trial_suggestion(
        self, request: NextTrialRequest
    ) -> NextTrialResponse:
        """Reserved cloud suggestion path; fails closed until remote execution exists."""
        _ = request
        self._raise_cloud_remote_unavailable("get_cloud_trial_suggestion")

    async def submit_cloud_trial_results(
        self, submission: TrialResultSubmission
    ) -> None:
        """Reserved cloud result path; fails closed until remote execution exists."""
        _ = submission
        self._raise_cloud_remote_unavailable("submit_cloud_trial_results")

    async def submit_agent_optimization(
        self, request: AgentOptimizationRequest
    ) -> AgentOptimizationResponse:
        """Reserved cloud agent optimization path; fails closed until implemented."""
        _ = request
        self._raise_cloud_remote_unavailable("submit_agent_optimization")

    async def execute_cloud_agent(
        self, request: AgentExecutionRequest
    ) -> AgentExecutionResponse:
        """Reserved cloud agent execution path; fails closed until implemented."""
        _ = request
        self._raise_cloud_remote_unavailable("execute_cloud_agent")
