"""
Local-to-backend sync manager for Traigent optimization sessions.
Handles migration of local data to Traigent backend when users upgrade.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability FUNC-CLOUD-HYBRID FUNC-AGENTS REQ-CLOUD-009 REQ-AGNT-013

import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlencode

import requests  # Always needed for synchronous operations

from traigent.cloud._credential_post import (
    CredentialRedirectRefused,
    post_no_redirect_sync,
)
from traigent.cloud._safe_text import safe_foreign_text
from traigent.cloud.api_operations import _typed_configuration_space
from traigent.cloud.benchmark_client import _is_header_value_rejection
from traigent.cloud.client import raise_if_cloud_egress_disabled
from traigent.cloud.models import (
    DECLARED_DATASET_IDENTITY_METADATA_KEY,
    dataset_identity_from_record,
)
from traigent.cloud.url_security import validate_cloud_base_url
from traigent.config.project import PROJECT_HEADER, apply_project_header
from traigent.core.session_types import (
    normalize_next_trial_payload,
    safe_http_error_summary,
)
from traigent.labels.transport_gate import gate_session
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.example_manifest import (
    EXAMPLE_MANIFEST_KEY,
    closed_example_manifest,
)

try:
    import aiohttp  # noqa: F401 - Import check only

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

from traigent.utils.bounded_read import (
    ResponseDepthError,
    ResponseTooLargeError,
    json_from_response,
    loads_json_depth_safe,
    read_error_text_safely,
)

from ..config.backend_config import (
    BackendConfig,
    EndpointNotConfiguredError,
    get_no_credentials_hint,
)
from ..config.types import TraigentConfig, _read_bool_env
from ..storage.local_storage import (
    TRIAL_COST_FIELDS,
    LocalStorageManager,
    OptimizationSession,
    extract_trial_cost_fields,
)
from ..utils.exceptions import TraigentStorageError
from ..utils.logging import get_logger
from ..utils.metric_name_tokens import depends_on_cost
from ..utils.trial_costs import is_cost_unmeasured

logger = get_logger(__name__)

# Backend per-example measures limits (TraigentBackend workflow_metadata).
# Version of the converted-payload shape whose hash is recorded in sync_state:
# 2 = content-free typed-session payload; 3 = adds per-example measures.
PAYLOAD_HASH_VERSION = 3
_MAX_EXAMPLE_MEASURES = 1000
_MAX_EXAMPLE_METRICS = 50
_MAX_EXAMPLE_METRIC_KEY_LENGTH = 100
_EXAMPLE_METRIC_KEY_RE = re.compile(r"^[a-zA-Z_]\w*\Z", re.ASCII)

# SDK-minted example ids (traigent/core/metadata_helpers.py, utils/example_id):
# only the index digits are ever read from them.
_SDK_EXAMPLE_ID_RE = re.compile(r"(?:example_([0-9]{1,9})|ex_[0-9a-f]+_([0-9]{1,9}))")

_BACKEND_NAME_DISALLOWED = re.compile(r"[^a-zA-Z0-9 _-]+")
_BACKEND_NAME_SPACES = re.compile(r"\s+")


def _http_error_text(response: Any) -> str:
    """Error text for a failed POST (a 3xx never reaches here: the send refuses it)."""
    return safe_http_error_summary(
        int(response.status_code), read_error_text_safely(response)
    )


def build_experiment_url(
    base_url: str,
    experiment_id: str,
    *,
    run_id: str | None = None,
    project_id: str | None = None,
    tenant_id: str | None = None,
) -> str:
    """Build the portal URL for an experiment.

    Single source of truth for experiment URL construction —
    used by both SyncManager and the orchestrator. ``projectId`` is the query parameter the
    portal reads to open the link in the right workspace; ``project_id`` is kept for
    existing consumers.
    """
    url = (
        f"{base_url.rstrip('/')}/experiments/view/{quote(str(experiment_id), safe='')}"
    )
    query_params = {
        key: normalized
        for key, value in (
            ("run_id", run_id),
            ("project_id", project_id),
            ("projectId", project_id),
            ("tenant_id", tenant_id),
        )
        if value is not None and (normalized := str(value).strip())
    }
    if not query_params:
        return url
    return f"{url}?{urlencode(query_params, quote_via=quote)}"


def build_agent_url(
    base_url: str, agent_id: str, *, project_id: str | None = None
) -> str:
    """Build the portal URL for an agent page.

    The portal opens the link in the right workspace only when it carries ``projectId``;
    without a project id the bare agent URL is returned.
    """
    url = f"{base_url.rstrip('/')}/agents/view/{quote(str(agent_id), safe='')}"
    normalized = str(project_id).strip() if project_id is not None else ""
    if not normalized:
        return url
    return f"{url}?{urlencode({'projectId': normalized}, quote_via=quote)}"


def sanitize_backend_name(value: str, fallback: str = "Local Dataset") -> str:
    """Normalize generated sync names to the backend name pattern."""

    sanitized = _BACKEND_NAME_DISALLOWED.sub(" ", value)
    sanitized = _BACKEND_NAME_SPACES.sub(" ", sanitized).strip()
    return sanitized or fallback


_INVALID_PROJECT_HEADER_TEXT = (
    "A configured header value (TRAIGENT_PROJECT_ID or the API key) contains "
    "characters not allowed in an HTTP header"
)


def _safe_error_text(exc: BaseException, known: tuple[str | None, ...] = ()) -> str:
    """``str(exc)``, except an invalid header is named without quoting its value.

    ``requests`` quotes the offending header value in ``InvalidHeader``; the
    header values are the project id (``TRAIGENT_PROJECT_ID``) and the API key.
    """
    if isinstance(exc, requests.exceptions.InvalidHeader):
        return _INVALID_PROJECT_HEADER_TEXT
    # A non-Latin-1 value passes requests' own check and is rejected later by
    # http.client.putheader, whose UnicodeEncodeError carries the character.
    if _is_header_value_rejection(exc):
        return _INVALID_PROJECT_HEADER_TEXT
    return safe_foreign_text(str(exc), known, label=type(exc).__name__)


# Closed list of reasons a next-trial reply may give for offering no more trials.
# Anything outside it is never repeated to the user.
_NEXT_TRIAL_STOP_REASONS = frozenset(
    {
        "max_trials_reached",
        "max_samples_reached",
        "timeout",
        "cost_limit",
        "execution_budget",
        "metric_limit",
        "optimizer",
        "plateau",
        "convergence",
        "semantic_saturation",
        "safety_constraint",
        "safety_constraint_insufficient_evidence",
        "no_usage_captured",
        "user_cancelled",
        "condition",
        "error",
        "vendor_error",
        "network_error",
        "budget_exhausted",
        "max_wallclock_reached",
        "smart_prune",
        "search_complete",
        "finalized",
    }
)
_STOP_REASON_TEXTS = {
    "search_complete": "backend reported the search is complete",
    "finalized": "backend reported the session is finalized",
}
# Terminal recorded statuses, other than completed, a finalize reply may carry.
_TERMINAL_NOT_COMPLETED_STATUSES = frozenset(
    {"failed", "cancelled", "aborted", "expired"}
)


#: Closed error code of a refused run status change (the run already ended otherwise).
_OUTCOME_CONFLICT_CODE = "INVALID_EXPERIMENT_RUN_STATUS_TRANSITION"


def _finalize_error_text(response: Any) -> str:
    """Content-free finalize error, naming an outcome conflict by its closed code."""
    status_code = int(response.status_code)
    raw_body = read_error_text_safely(response)
    text = safe_http_error_summary(status_code, raw_body)
    if status_code != 409:
        return text
    try:
        parsed = loads_json_depth_safe(raw_body)
    except (TypeError, ValueError, ResponseDepthError):
        return text
    if isinstance(parsed, dict) and parsed.get("error_code") == _OUTCOME_CONFLICT_CODE:
        return (
            f"{text}: the cloud run is recorded with another outcome; "
            "the local copy is kept"
        )
    return text


def _no_more_trials_text(reason: str | None) -> str:
    """Say why no trial slot was offered, using only the closed reason."""
    if reason is None:
        return "backend reported no further trials"
    return _STOP_REASON_TEXTS.get(
        reason, f"backend reported no further trials: {reason}"
    )


class SyncManager:
    """
    Manages synchronization of local optimization data to Traigent backend.

    Converts local session data to Traigent experiment/experiment_run format
    and handles the upload process with progress tracking.
    """

    def __init__(
        self,
        config: TraigentConfig,
        api_key: str | None = None,
        no_egress: bool = False,
    ) -> None:
        """
        Initialize sync manager.

        Args:
            config: TraigentConfig with local storage settings
            api_key: API key for backend authentication
            no_egress: Runtime policy flag that forbids backend transport
        """
        self.config = config
        self.storage = LocalStorageManager(config.get_local_storage_path())
        self.api_key = api_key
        self.no_egress = bool(no_egress)
        self.headers = {"X-API-Key": api_key} if api_key else {}
        # The backend endpoint is resolved lazily: local status, previews and
        # dry runs must work in strict-endpoint (self-hosted) mode with no
        # endpoint configured. Resolution is attempted here so a configured
        # endpoint is validated at construction as before; only the
        # "not configured" case is deferred to first transport use.
        self._base_url: str | None = None
        self._http_session: requests.Session | None = None
        try:
            self._ensure_base_url()
            self._ensure_http_session()
        except EndpointNotConfiguredError:
            logger.debug(
                "No backend endpoint configured; cloud transport unavailable "
                "until TRAIGENT_BACKEND_URL is set"
            )
        self._request_timeout = self._resolve_request_timeout()

    def _ensure_base_url(self) -> str:
        if self._base_url is None:
            backend_api_url = BackendConfig.get_cloud_api_url().rstrip("/")
            self._base_url = validate_cloud_base_url(
                backend_api_url, purpose="sync request"
            )
        return self._base_url

    def _ensure_http_session(self) -> requests.Session:
        if self._http_session is None:
            # X-API-Key only - Authorization: Bearer is reserved for JWTs.
            session = gate_session(
                requests.Session(), origins=[self._ensure_base_url()], strict=True
            )
            if self.api_key:
                session.headers.update(self.headers)
            self._http_session = session
        return self._http_session

    @property
    def base_url(self) -> str:
        """Backend API base URL; raises EndpointNotConfiguredError in strict mode."""
        return self._ensure_base_url()

    @base_url.setter
    def base_url(self, value: str) -> None:
        self._base_url = value

    @property
    def _session(self) -> requests.Session:
        return self._ensure_http_session()

    @_session.setter
    def _session(self, value: requests.Session) -> None:
        self._http_session = value

    @property
    def session(self):
        """Public access to the HTTP session for testing."""
        return self._session

    def _project_request_kwargs(self) -> dict[str, Any]:
        """Per-request ``headers`` carrying ``X-Project-Id`` when a project is set.

        Resolved on every call (``TRAIGENT_PROJECT_ID``) like the other backend
        clients; empty when no project is configured so behaviour is unchanged.
        """
        # A project header already on the shared session wins over the env value:
        # requests would otherwise let the per-request header override it.
        session_headers = getattr(self._http_session, "headers", None)
        if isinstance(session_headers, Mapping) and any(
            str(k).lower() == PROJECT_HEADER.lower() for k in session_headers
        ):
            return {}
        headers: dict[str, str] = {}
        apply_project_header(headers)
        return {"headers": headers} if headers else {}

    def _optimization_only_policy(self) -> oo_egress.Policy:
        """Policy for this sync client's credential (its API key header)."""
        return oo_egress.policy_from_headers(self.base_url, self.headers)

    def _raise_if_backend_egress_disabled(self, operation: str) -> None:
        """Fail closed before local-to-backend sync transport."""

        raise_if_cloud_egress_disabled(operation, no_egress=self.no_egress)

    def _resolve_request_timeout(self) -> float:
        """Resolve timeout (seconds) applied to blocking HTTP calls."""
        default_timeout = 15.0

        env_timeout = os.getenv("TRAIGENT_SYNC_HTTP_TIMEOUT")
        custom_timeout = None
        custom_params = getattr(self.config, "custom_params", None)
        if isinstance(custom_params, dict):
            for key in (
                "sync_request_timeout",
                "sync_request_timeout_seconds",
                "request_timeout",
            ):
                if custom_params.get(key) is not None:
                    custom_timeout = custom_params[key]
                    break

        sources: list[tuple[str, Any]] = [
            ("environment variable TRAIGENT_SYNC_HTTP_TIMEOUT", env_timeout),
            ("TraigentConfig.custom_params", custom_timeout),
        ]

        for source_name, raw_value in sources:
            if raw_value is None:
                continue
            try:
                timeout_value = float(raw_value)
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid %s value for sync HTTP timeout: %r. "
                    "Falling back to default %s seconds.",
                    source_name,
                    raw_value,
                    default_timeout,
                )
                continue

            if not math.isfinite(timeout_value) or timeout_value <= 0:
                logger.warning(
                    "%s provided non-finite or non-positive sync HTTP timeout (%s). "
                    "Using default %s seconds.",
                    source_name,
                    timeout_value,
                    default_timeout,
                )
                continue

            return timeout_value

        return default_timeout

    @staticmethod
    def _session_sync_status(session: OptimizationSession) -> str:
        """Classify a local session's cloud-sync status from its sync_state."""
        state = session.sync_state or {}
        status = state.get("status")
        if status in {"synced", "partial", "failed"}:
            return str(status)
        return "unsynced"

    @staticmethod
    def _is_finished_session(session: OptimizationSession) -> bool:
        """Return True for sessions that are definitively finished.

        A session is finished when its status is "completed" OR when it is
        stuck at "pending" but has completed trials and a terminal stop reason
        stored in its metadata (edge case: #1344 — old SDK wrote trials but
        forgot to flip the status flag).
        """
        if session.status == "completed":
            return True
        if session.status in ("failed", "cancelled"):
            return False
        # Fallback guard for sessions left at "pending" by an older SDK
        # version that recorded trials but never called finalize_session.
        # Any canonical StopReason value signals the optimization is done.
        if session.completed_trials > 0:
            stop_reason = (session.metadata or {}).get("stop_reason")
            if stop_reason in (
                # All canonical StopReason values from traigent/api/types.py
                "max_trials_reached",
                "max_samples_reached",
                "timeout",
                "cost_limit",
                "metric_limit",
                "optimizer",
                "plateau",
                "convergence",
                "safety_constraint",
                "safety_constraint_insufficient_evidence",
                "user_cancelled",
                "condition",
                "error",
                "vendor_error",
                "network_error",
                # Legacy alias retained for backward-compat with pre-1.0 sessions
                "budget_exhausted",
            ):
                return True
        return False

    def get_sync_status(self) -> dict[str, Any]:
        """Get status of local sessions and cloud-sync state.

        Reports how many completed runs are already synced vs. still pending,
        wandb-style, by reading each session's persisted ``sync_state``.
        """
        sessions = self.storage.list_sessions()
        # Include sessions that are definitively finished even if stuck at
        # "pending" due to the pre-fix #1344 status-persistence bug.
        completed_sessions = [s for s in sessions if self._is_finished_session(s)]

        total_trials = sum(s.completed_trials for s in sessions)

        # Per-status counts across completed (sync-eligible) sessions.
        counts = {"unsynced": 0, "synced": 0, "partial": 0, "failed": 0}
        for session in completed_sessions:
            counts[self._session_sync_status(session)] += 1
        # Anything not already fully synced is eligible to (re)sync.
        pending = counts["unsynced"] + counts["partial"] + counts["failed"]

        sync_status = {
            "total_sessions": len(sessions),
            "completed_sessions": len(completed_sessions),
            "total_trials": total_trials,
            "synced": counts["synced"],
            "unsynced": counts["unsynced"],
            "partial": counts["partial"],
            "failed": counts["failed"],
            # Backwards-compatible field: count still pending an upload.
            "sync_eligible": pending,
            "estimated_cloud_value": self._estimate_cloud_value(completed_sessions),
            "storage_info": self.storage.get_storage_info(),
        }

        return sync_status

    def _estimate_cloud_value(
        self, sessions: list[OptimizationSession]
    ) -> dict[str, Any]:
        """Estimate the value proposition of syncing to cloud."""
        if not sessions:
            return {}

        avg_trials = sum(s.completed_trials for s in sessions) / len(sessions)
        total_time_invested = len(sessions) * 15  # Estimate 15 min per optimization

        return {
            "sessions_to_sync": len(sessions),
            "average_trials_per_session": avg_trials,
            "estimated_time_invested_hours": total_time_invested / 60,
            "cloud_benefits": {
                "advanced_algorithms": "3-5x faster convergence",
                "web_dashboard": "Visual analytics and progress tracking",
                "team_collaboration": "Share optimizations across team",
                "unlimited_trials": f"vs. current {int(avg_trials)} trial average",
            },
        }

    def convert_session_to_traigent_format(
        self,
        session: OptimizationSession,
        *,
        legacy_shape: bool = False,
        include_example_measures: bool = True,
    ) -> dict[str, Any]:
        """
        Convert a local session to the content-free typed-session payload.

        Offline sync imports historical runs through the same content-free
        typed-session endpoints the live SDK uses (``POST /sessions`` -> per
        trial ``POST /sessions/{id}/next-trial`` then ``POST
        /sessions/{id}/results`` -> ``POST /sessions/{id}/finalize``).  The
        session is created with ``tracking_mode=backend_guided`` (shared-RDB
        session state, so it works across the backend's multiple workers) and
        binds NO benchmark, so the empty-dataset guard hits its documented
        no-dataset pass-through and a run whose server-side dataset would have
        zero examples imports cleanly.  No prompt/output content egresses: the
        dataset is represented only by a
        content-free label (name + size).

        Args:
            session: Local optimization session
            legacy_shape: Reproduce the payload exactly as releases before
                offline metadata was read were converting it. Used ONLY to
                recognise a fingerprint recorded by such a release; never sent.

        Returns:
            Dict with a ``session_create`` payload plus ``configuration_runs``.
        """
        opt_config = session.optimization_config or {}
        search_space = opt_config.get("search_space", {})
        if not isinstance(search_space, dict):
            search_space = {}

        # Releases before payload hash version 3 never produced per-example
        # measures; their fingerprints are reproduced without them.
        configuration_runs = self._convert_trials_to_configuration_runs(
            session.trials or [],
            include_example_measures=include_example_measures and not legacy_shape,
        )
        objectives = self._derive_objectives(opt_config, configuration_runs)
        # Guard: the backend rejects a COMPLETED trial whose metrics lack any
        # declared objective. Backfill each completed trial's measures so every
        # objective is present as a number (prefer its own ``score``, else 0.0),
        # so a real user-declared objective missing from one trial can't 400 the
        # whole sync.
        self._backfill_objective_measures(configuration_runs, objectives)

        (
            dataset_size,
            dataset_name,
            evaluation_set,
            display_name,
            portal_name,
            agent_key,
            session_metadata,
        ) = SyncManager._session_labels(session, opt_config, legacy_shape)

        session_create = {
            "function_name": portal_name,
            "configuration_space": _typed_configuration_space(search_space),
            "objectives": objectives,
            "dataset_metadata": {
                "size": dataset_size,
                "name": dataset_name,
                "privacy_mode": True,
            },
            "max_trials": max(len(configuration_runs), 1),
            # backend_guided: the backend allocates each trial slot (POST
            # /next-trial) and persists session state to the SHARED Optuna RDB,
            # so a create on one worker is visible to the /results submit on any
            # other worker. native_local keeps session state in a process-local
            # in-memory dict, which 404s across api-dev's multiple workers
            # (backend gap — see BE issue). backend_guided is the production-
            # proven live path. It still binds NO benchmark, so the EMPTY_DATASET
            # guard never fires (the original empty-dataset sync fix is intact).
            # The backend suggests configs, but we ignore them and attest the
            # real per-trial config in each /results body (config-binding).
            "optimization_strategy": {
                "algorithm": "optuna",
                "tracking_mode": "backend_guided",
            },
            "metadata": {
                "function_name": session.function_name,
                "evaluation_set": evaluation_set,
                "source": "offline_sync",
            },
        }
        if display_name:
            session_create["metadata"]["function_display_name"] = display_name
        if agent_key:
            session_create["agent_key"] = agent_key
        # Declared dataset identity: sent only when the local record persisted
        # one at creation (the value the live create would have sent). Legacy
        # records without it send none -- identity is never invented here, and
        # the "Local Dataset <function>" display label above is never promoted.
        session_create.update(
            dataset_identity_from_record(
                (session.metadata or {}).get(DECLARED_DATASET_IDENTITY_METADATA_KEY)
            )
        )

        converted: dict[str, Any] = {
            "session_create": session_create,
            "configuration_runs": configuration_runs,
        }
        if not legacy_shape and session_metadata.get("snapshot_g1_pending") is True:
            # Local G1 intent from an offline capture; resolved at registration.
            converted["snapshot_g1_pending"] = True
            days = session_metadata.get("snapshot_g1_deadline_days")
            if isinstance(days, int) and not isinstance(days, bool):
                converted["snapshot_g1_deadline_days"] = days
        return converted

    @staticmethod
    def _session_labels(
        session: OptimizationSession, opt_config: dict[str, Any], legacy_shape: bool
    ) -> tuple[Any, Any, Any, Any, Any, Any, dict[str, Any]]:
        # Content-free dataset label: name + size only, never example content.
        # The typed path validates dataset_metadata.size as a positive int
        # whenever the key is present, so an unknown/zero local size is coerced
        # to 1 — exactly like the live SDK builder
        # (api_operations._build_typed_session_payload). The empty-dataset
        # pass-through comes from binding NO benchmark, not from the size field.
        session_metadata = (
            session.metadata
            if isinstance(session.metadata, dict) and not legacy_shape
            else {}
        )
        # Offline sessions persist dataset_size / evaluation_set under
        # session.metadata (written by the orchestrator); optimization_config
        # wins when it carries them.
        dataset_size = opt_config.get("dataset_size")
        if dataset_size is None:
            dataset_size = session_metadata.get("dataset_size")
        if (
            not isinstance(dataset_size, int)
            or isinstance(dataset_size, bool)
            or dataset_size <= 0
        ):
            dataset_size = 1
        dataset_name = sanitize_backend_name(f"Local Dataset {session.function_name}")
        evaluation_set = opt_config.get("evaluation_set")
        if legacy_shape:
            # Exactly the pre-upgrade expression: any truthy value (even a
            # non-string) was kept verbatim.
            evaluation_set = evaluation_set or "default"
        else:
            if not evaluation_set:
                evaluation_set = session_metadata.get("evaluation_set")
            if not isinstance(evaluation_set, str) or not evaluation_set:
                evaluation_set = "default"
        display_name, portal_name, agent_key = SyncManager._session_identity(
            session, session_metadata
        )
        return (
            dataset_size,
            dataset_name,
            evaluation_set,
            display_name,
            portal_name,
            agent_key,
            session_metadata,
        )

    @staticmethod
    def _session_identity(
        session: OptimizationSession, session_metadata: dict[str, Any]
    ) -> tuple[Any, Any, Any]:
        # Mirror the live path (BackendSessionManager): the portal experiment
        # name is the display name when present, while metadata.function_name
        # keeps the stable derived identifier.
        display_name = session_metadata.get("function_display_name")
        if not isinstance(display_name, str) or not display_name.strip():
            display_name = None
        else:
            display_name = display_name.strip()
        # The live path's agent-routing name (objectives/knobs label + slug
        # hash) is persisted at offline-session creation; the backend uses
        # function_name as agent identity when no agent_key is sent, so the bare
        # display name must never be used here. Old files without it keep the
        # pre-existing behaviour (the derived identifier).
        stored_portal_name = session_metadata.get("portal_name")
        if isinstance(stored_portal_name, str) and stored_portal_name.strip():
            portal_name = stored_portal_name.strip()
        else:
            portal_name = session.function_name
        stored_agent_key = session_metadata.get("agent_key")
        agent_key = (
            stored_agent_key.strip()
            if isinstance(stored_agent_key, str) and stored_agent_key.strip()
            else None
        )

        return display_name, portal_name, agent_key

    @staticmethod
    def _derive_objectives(
        opt_config: dict[str, Any], configuration_runs: list[dict[str, Any]]
    ) -> list[str]:
        """Derive the session's objective names for the typed create payload.

        The backend requires EVERY declared objective to be present as a numeric
        metric on EVERY completed trial (an Optuna objective must be a scalar it
        can ``tell()``). So the objective set must be MINIMAL and universally
        present, NOT the union of every incidental per-trial measure — declaring
        the union makes run-level overlays (``run_trials_completed``,
        ``duration``, tokens, cost, ...) "required objectives" that not every
        trial reports, and each such trial's /results then 400s
        ("Completed trial is missing numeric metric ...").

        Prefer the run's real optimization objectives; otherwise fall back to
        ``["score"]`` — ``score`` is written on every trial by
        ``_convert_trials_to_results``, so it is guaranteed present. The caller
        additionally backfills any declared objective missing from a completed
        trial (see ``convert_session_to_traigent_format``). Content-free: only
        objective *names* are emitted.
        """
        raw_objectives = opt_config.get("objectives")
        if isinstance(raw_objectives, (list, tuple)):
            names = [str(name) for name in raw_objectives if name]
            if names:
                return names
        return ["score"]

    @staticmethod
    def _backfill_objective_measures(
        configuration_runs: list[dict[str, Any]], objectives: list[str]
    ) -> None:
        """Ensure every COMPLETED trial reports each declared objective numerically.

        The backend requires a numeric value for every objective on a completed
        trial (Optuna ``tell``). If a trial's measures omit one (or it is
        non-numeric), backfill it with the trial's ``score`` when available, else
        ``0.0``. Only completed trials are guarded — failed trials skip the
        objective check server-side. Mutates ``configuration_runs`` in place.
        """
        for configuration_run in configuration_runs:
            if str(configuration_run.get("status", "")).upper() != "COMPLETED":
                continue
            measures = configuration_run.setdefault("measures", {})
            fallback = measures.get("score")
            if not isinstance(fallback, (int, float)) or isinstance(fallback, bool):
                fallback = 0.0
            cost_unmeasured = is_cost_unmeasured(measures)
            SyncManager._backfill_trial_objectives(
                measures, objectives, fallback, cost_unmeasured
            )

    @staticmethod
    def _backfill_trial_objectives(
        measures: dict[str, Any],
        objectives: list[str],
        fallback: Any,
        cost_unmeasured: bool,
    ) -> None:
        for objective in objectives:
            value = measures.get(objective)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                if cost_unmeasured and depends_on_cost(objective):
                    # Unknown cost (or anything derived from it) is omitted, never
                    # the score or 0.0.
                    continue
                measures[objective] = fallback

    def _convert_trials_to_configuration_runs(
        self, trials: list[Any], *, include_example_measures: bool = True
    ) -> list[dict[str, Any]]:
        """Reshape local trial results into per-trial result payloads.

        Each entry carries ``experiment_parameters`` (the trial config, bound to
        the backend-allocated trial at submit time), content-free numeric
        ``measures``, and the trial's REAL terminal status (``COMPLETED`` or
        ``FAILED`` — never masked to COMPLETED; the session results endpoint
        accepts failed trials). ``trial_id`` (the local id) is carried for
        provenance but the submitted result binds to the backend-minted slot id,
        not this one.
        """
        configuration_runs: list[dict[str, Any]] = []

        for result in self._convert_trials_to_results(trials):
            measures = self._configuration_run_measures(result)
            experiment_parameters = self.upload_config_for_trial(
                result.get("experiment_parameters"), result.get("metadata")
            )
            status = "FAILED" if result.get("status") == "failed" else "COMPLETED"
            configuration_run: dict[str, Any] = {
                "trial_id": result.get("trial_id"),
                "experiment_parameters": experiment_parameters,
                "measures": measures,
                "status": status,
            }
            example_measures = (
                self._content_free_example_measures(result.get("metadata"))
                if include_example_measures
                else []
            )
            if example_measures:
                configuration_run["example_measures"] = example_measures
            manifest = (
                self._synced_example_manifest(result.get("metadata"))
                if include_example_measures
                else None
            )
            if manifest is not None:
                configuration_run[EXAMPLE_MANIFEST_KEY] = manifest
            configuration_runs.append(configuration_run)

        return configuration_runs

    @staticmethod
    def upload_config_for_trial(config: Any, metadata: Any) -> Any:
        """The config sync submits for a trial; empty means sync SKIPS the trial.

        The backend binds each trial to a non-empty config; fall back to a config
        recorded in the trial metadata (if any) before giving up. Shared with
        ``report-example-map --target synced`` so the map omits the same trials.
        """
        experiment_parameters = config or {}
        if not experiment_parameters and isinstance(metadata, Mapping):
            metadata_config = metadata.get("config")
            if isinstance(metadata_config, Mapping) and metadata_config:
                experiment_parameters = dict(metadata_config)
        return experiment_parameters

    def _configuration_run_measures(self, result: dict[str, Any]) -> dict[str, Any]:
        """Build measures for the backend configuration-run schema."""
        measures: dict[str, Any] = {}

        metadata = result.get("metadata")
        if isinstance(metadata, Mapping):
            for key, value in metadata.items():
                if self._is_numeric(value):
                    measures[key] = value

        for key, value in (result.get("measures") or {}).items():
            if key in TRIAL_COST_FIELDS:
                if self._is_numeric(value):
                    measures[key] = float(value)
            elif value is not None:
                measures[key] = value

        return measures

    @classmethod
    def _synced_example_manifest(cls, metadata: Any) -> dict[str, Any] | None:
        """The recorded row report, with the example ids sync sends.

        :meth:`_content_free_example_measures` re-mints every id as
        ``example_<index>``; the report must name the same ids.
        """
        if not isinstance(metadata, Mapping):
            return None
        manifest = closed_example_manifest(metadata.get(EXAMPLE_MANIFEST_KEY))
        if manifest is None:
            return None
        for entry in manifest["entries"]:
            index = cls._dataset_example_index(entry["example_id"])
            entry["example_id"] = None if index is None else f"example_{index}"
        return closed_example_manifest(manifest)

    @classmethod
    def _content_free_example_measures(cls, metadata: Any) -> list[dict[str, Any]]:
        """Build content-free per-example measures from ``metadata["measures"]``.

        Mirrors the live submit shape (``[{"example_id", "metrics"}]``) so the
        backend can count distinct examples, but keeps no customer content:
        ``example_id`` is regenerated as ``example_<dataset index>`` (customer-
        chosen ids count as content) and only finite numeric metrics with
        backend-valid keys survive. Malformed entries, rows left with no
        metrics and repeated indices within one trial are skipped, mirroring
        the live builder (which drops examples without numeric metrics).

        The dataset index is recovered from SDK-minted ids only
        (``example_<n>`` / ``ex_<hash>_<n>``): only the parsed digits are used,
        never the original string. The live builder drops rows, so the list
        position drifts from the dataset position and differs per trial; the
        backend counts distinct examples by id across all trials.

        The choice is made per trial and never mixed: if EVERY kept row's id
        parses as SDK-minted, parsed indices are used; otherwise the list
        position is used for ALL rows. Mixing would let a position fallback
        collide with another row's parsed index and drop a genuine row. Files
        whose ids are all customer-chosen (SDK <= 0.27) therefore get position
        ids, which may not align across trials.
        """
        if not isinstance(metadata, Mapping):
            return []
        raw = metadata.get("measures")
        if not isinstance(raw, list):
            return []

        rows = SyncManager._example_metric_rows(cls, raw)

        use_parsed = bool(rows) and all(parsed is not None for _, parsed, _ in rows)
        out: list[dict[str, Any]] = []
        seen: set[int] = set()
        for position, parsed, clean in rows:
            if len(out) >= _MAX_EXAMPLE_MEASURES:
                break
            index = parsed if use_parsed and parsed is not None else position
            if index in seen:
                continue
            seen.add(index)
            out.append({"example_id": f"example_{index}", "metrics": clean})
        return out

    @staticmethod
    def _example_metric_rows(
        cls: type["SyncManager"], raw: list[Any]
    ) -> list[tuple[int, int | None, dict[str, Any]]]:
        rows: list[tuple[int, int | None, dict[str, Any]]] = []
        for position, entry in enumerate(raw):
            if not isinstance(entry, Mapping):
                continue
            metrics = entry.get("metrics")
            if not isinstance(metrics, Mapping):
                continue
            clean = SyncManager._clean_example_metrics(cls, metrics)
            if clean:
                rows.append(
                    (
                        position,
                        cls._dataset_example_index(entry.get("example_id")),
                        clean,
                    )
                )

        return rows

    @staticmethod
    def _clean_example_metrics(
        cls: type["SyncManager"], metrics: Mapping[str, Any]
    ) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, value in metrics.items():
            if (
                isinstance(key, str)
                and len(key) <= _MAX_EXAMPLE_METRIC_KEY_LENGTH
                and _EXAMPLE_METRIC_KEY_RE.fullmatch(key)
                and cls._is_finite_number(value)
                and len(clean) < _MAX_EXAMPLE_METRICS
            ):
                clean[key] = value
        return clean

    @staticmethod
    def _dataset_example_index(example_id: Any) -> int | None:
        """Integer dataset index from an SDK-minted id, else ``None``."""
        if isinstance(example_id, str):
            match = _SDK_EXAMPLE_ID_RE.fullmatch(example_id)
            if match:
                return int(match.group(1) or match.group(2))
        return None

    @classmethod
    def _is_finite_number(cls, value: Any) -> bool:
        """Numeric, non-bool and finite; huge ints count as non-finite."""
        if not cls._is_numeric(value):
            return False
        if isinstance(value, int):
            # int vs float compares exactly (no conversion), so huge ints are
            # rejected without math.isfinite raising OverflowError.
            return abs(value) <= sys.float_info.max
        return math.isfinite(value)

    @staticmethod
    def _is_numeric(value: Any) -> bool:
        """Return True for JSON numeric values while excluding booleans."""
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def _convert_trials_to_results(self, trials: list[Any]) -> list[dict[str, Any]]:
        """Convert local trials to Traigent configuration_run format."""
        results = []

        for trial in trials:
            trial_cost_payload = dict(trial.metadata or {})
            for field in TRIAL_COST_FIELDS:
                field_value = getattr(trial, field, None)
                if field_value is not None:
                    trial_cost_payload[field] = field_value
            cost_measures = {
                field: value
                for field, value in extract_trial_cost_fields(
                    trial_cost_payload
                ).items()
                if value is not None
            }

            # Build measures from real per-objective metrics first so that
            # user-provided values (e.g. "accuracy", "latency") are never
            # clobbered by the composite score alias.  Per-objective metrics
            # are stored by the evaluator under metadata["all_metrics"].  Cost
            # fields come last so they also don't overwrite objective metrics
            # that happen to share a name with a cost field.
            all_metrics: dict[str, Any] = (trial.metadata or {}).get(
                "all_metrics"
            ) or {}
            trial_metrics = {
                k: v for k, v in all_metrics.items() if self._is_numeric(v)
            }
            result = {
                "id": f"config_run_{trial.trial_id}",
                "trial_id": trial.trial_id,
                "experiment_parameters": trial.config,
                "measures": {
                    **trial_metrics,
                    "score": trial.score,
                    **cost_measures,
                },
                "timestamp": trial.timestamp,
                "status": "completed" if trial.error is None else "failed",
            }

            if trial.error:
                result["error"] = trial.error

            if trial.metadata:
                result["metadata"] = trial.metadata

            results.append(result)

        return results

    @staticmethod
    def _compute_payload_hash(traigent_data: dict[str, Any]) -> str:
        """Stable fingerprint of a session's syncable content.

        Used as the idempotency key: re-syncing an unchanged session is a no-op
        (so we never create duplicate cloud experiments), while a changed
        session is detected and re-synced.
        """
        canonical = json.dumps(traigent_data, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def _legacy_payload_hash(self, session: OptimizationSession) -> str:
        """Fingerprint as recorded by releases that ignored offline metadata.

        Those releases hashed a payload derived from ``optimization_config``
        only. Recomputing it lets an already- or partially-synced session be
        recognised after upgrade instead of being re-uploaded as a duplicate
        experiment. It hashes the same trials, so a genuinely changed session
        still differs.
        """
        return self._compute_payload_hash(
            self.convert_session_to_traigent_format(session, legacy_shape=True)
        )

    def _acceptable_payload_hashes(
        self,
        session: OptimizationSession,
        stored_version: Any,
        current_hash: str,
    ) -> list[str]:
        """Fingerprints that name this session's content for a stored state.

        State records the hash version of the release that wrote it:

        * no version  -> pre-metadata releases: legacy shape or current
        * version 2   -> no per-example measures yet: v2 shape or current
        * version 3+  -> current hash only

        Every shape hashes the same trials, so a genuinely changed session
        differs under all of them.

        Known limitation: for state written before version 3, a change ONLY to
        per-example scores (aggregates and trials otherwise identical) is
        treated as already synced, because older fingerprints never covered
        per-example scores. ``--force`` re-uploads. Intentional; pinned by
        ``test_pre_v3_state_ignores_per_example_score_only_change``.
        """
        accepted = [current_hash]
        if stored_version is None:
            accepted.append(self._legacy_payload_hash(session))
        elif stored_version == 2:
            accepted.append(
                self._compute_payload_hash(
                    self.convert_session_to_traigent_format(
                        session, include_example_measures=False
                    )
                )
            )
        return accepted

    @staticmethod
    def _config_run_key(index: int) -> str:
        """Stable key identifying a configuration-run within a session's batch.

        Configuration runs are derived deterministically from
        ``session.trials`` in order (see
        ``_convert_trials_to_configuration_runs``), so the zero-based position
        in that list is a stable identity across sync attempts of the SAME
        content. We record which config-runs already uploaded under this key so
        a resume never re-POSTs them — the backend does NOT dedup config-run
        creates (backend issue #1330), so the SDK must be idempotent itself.
        """
        return f"cfg_{index}"

    def sync_session_to_cloud(
        self, session_id: str, dry_run: bool = False, force: bool = False
    ) -> dict[str, Any]:
        """
        Sync a single session to cloud.

        Idempotent: a session already synced with identical content is skipped
        (status ``already_synced``) so re-running ``traigent sync`` never creates
        duplicate cloud experiments. Pass ``force=True`` to re-upload anyway.

        Args:
            session_id: Local session ID to sync
            dry_run: If True, only validate data without uploading
            force: If True, re-upload even when an unchanged sync already exists

        Returns:
            Sync result with status and details
        """
        # Serialize per-session sync so two concurrent `traigent sync` processes
        # can't both pass the "unsynced" check and create duplicate cloud
        # resources. We re-read state inside the lock so we observe another
        # process's just-written marker.
        with self.storage.acquire_lock(f"sync_{session_id}"):
            session = self.storage.load_session(session_id)
            if not session:
                # The store path is deliberately NOT interpolated: this message
                # is echoed verbatim by the CLI into shared CI logs and support
                # pastes, and the path carries the username / project directory.
                logger.debug(
                    "Session '%s' not found in local store at %s",
                    session_id,
                    self.storage.storage_path,
                )
                raise TraigentStorageError(
                    f"Session '{session_id}' not found in the local store. "
                    "`traigent sync` takes a LOCAL session id — not an "
                    "optimization_id. Use `result.sync_session_id` from the run "
                    "you want to upload, or `traigent local list` to see the "
                    "ids on this machine."
                ) from None

            from traigent.cloud import content_less as _content_less

            if _content_less.replay_refused(getattr(session, "metadata", None)):
                # Nothing is converted or sent: the replay body is a legacy identity body.
                return {
                    "session_id": session_id,
                    "function_name": session.function_name,
                    "status": "error",
                    "error_code": _content_less.REPLAY_UNSUPPORTED,
                    "dry_run": dry_run,
                    "data_converted": False,
                    "errors": [
                        "Content-less sessions cannot be replayed yet "
                        f"({_content_less.REPLAY_UNSUPPORTED})."
                    ],
                }

            # Convert to Traigent format
            traigent_data = self.convert_session_to_traigent_format(session)
            payload_hash = self._compute_payload_hash(traigent_data)
            prior_state = dict(session.sync_state or {})
            # A hash recorded by a pre-upgrade release names the same content.
            # State written by the current release carries a hash version and is
            # compared against the current hash only.
            accepted_hashes = self._acceptable_payload_hashes(
                session, prior_state.get("payload_hash_version"), payload_hash
            )
            same_content = prior_state.get("payload_hash") in accepted_hashes
            already_synced = prior_state.get("status") == "synced" and same_content

            sync_result: dict[str, Any] = {
                "session_id": session_id,
                "function_name": session.function_name,
                "status": "success",
                "dry_run": dry_run,
                "data_converted": True,
                "cloud_experiment_id": prior_state.get("cloud_experiment_id"),
                "trials_converted": len(traigent_data["configuration_runs"]),
                "payload_hash": payload_hash,
                "errors": [],
            }

            # Idempotency: an unchanged, already-synced session is a no-op.
            if already_synced and not force:
                sync_result["status"] = "already_synced"
                sync_result["cloud_url"] = prior_state.get("cloud_url")
                sync_result["cloud_experiment_id"] = prior_state.get(
                    "cloud_experiment_id"
                )
                return sync_result

            if dry_run:
                # Dry-run validates the content-free typed-session payload the
                # real sync would submit (create session -> per-trial results ->
                # finalize). The session binds no benchmark, so an empty
                # server-side dataset never blocks the import; a completed local
                # session always predicts success.
                session_create = traigent_data["session_create"]
                dataset_metadata = session_create["dataset_metadata"]
                trial_count = len(traigent_data["configuration_runs"])

                if already_synced:
                    sync_result["status"] = "already_synced"
                else:
                    sync_result["status"] = "success"
                sync_result["preview"] = {
                    "function_name": session_create["function_name"],
                    "dataset_name": dataset_metadata.get("name"),
                    "dataset_size": dataset_metadata.get("size"),
                    "trial_count": trial_count,
                    "best_score": session.best_score,
                    "already_synced": already_synced,
                }
                return sync_result

            # Actually sync to backend.
            if not self.api_key:
                msg = (
                    "No API key provided for backend sync. " + get_no_credentials_hint()
                )
                logger.warning(msg)
                sync_result["status"] = "error"
                sync_result["errors"].append(msg)
                return sync_result

            # Resume (reuse cloud ids) only when re-trying the SAME content
            # after a partial/failed attempt — that is what prevents duplicate
            # experiments. A changed run, or --force, starts a fresh experiment.
            resume = (
                same_content
                and prior_state.get("status") in {"partial", "failed"}
                and not force
            )
            try:
                self._upload_session(
                    session_id,
                    traigent_data,
                    sync_result,
                    prior_state,
                    resume=resume,
                )
            except Exception as e:
                sync_result["status"] = "error"
                safe_text = _safe_error_text(e, (self.api_key,))
                sync_result["errors"].append(f"Sync failed: {safe_text}")
                logger.exception(  # no-echo-ok: scrubbed text, traceback suppressed
                    f"Failed to sync session {session_id}: {type(e).__name__}: {safe_text}",
                    exc_info=False,
                )

            # Record the outcome on EVERY non-trivial exit (success, partial, or
            # error) so a retry can reuse the cloud ids a prior attempt created
            # instead of minting a fresh, duplicate experiment.
            self._record_sync_state(session_id, sync_result, payload_hash)
            return sync_result

    def _upload_session(
        self,
        session_id: str,
        traigent_data: dict[str, Any],
        sync_result: dict[str, Any],
        prior_state: dict[str, Any],
        *,
        resume: bool,
    ) -> None:
        """Import a converted session through the content-free session endpoints.

        Three steps: create a backend_guided typed session (no benchmark, so the
        backend's EMPTY_DATASET guard never fires), submit one result per trial
        (each bound to a backend-allocated trial slot), then finalize. When
        ``resume`` is True, reuses any cloud ids a prior attempt already created
        so a retry resumes rather than minting a duplicate session. Mutates
        ``sync_result`` in place and returns early on a failed step.
        """
        reuse = resume
        configuration_runs = traigent_data["configuration_runs"]
        total_steps = 2 + len(configuration_runs)
        successful_steps = 0
        project_id = prior_state.get("project_id") if reuse else None
        tenant_id = prior_state.get("tenant_id") if reuse else None
        sync_result["project_id"] = project_id
        sync_result["tenant_id"] = tenant_id

        # Step 1: create the typed session. The session is NOT name-deduped by
        # the backend, so reusing a saved id on resume is what prevents a
        # duplicate session/experiment.
        session_cloud_id = self._optional_context_id(
            prior_state.get("cloud_session_id") if reuse else None
        )
        experiment_id = prior_state.get("cloud_experiment_id") if reuse else None
        experiment_run_id = (
            prior_state.get("cloud_experiment_run_id") if reuse else None
        )
        if not session_cloud_id:
            create_result = SyncManager._create_upload_session(
                self, traigent_data, sync_result
            )
            if create_result is None:
                return
            session_cloud_id = str(create_result["session_id"])
            experiment_id = create_result["experiment_id"]
            experiment_run_id = create_result["experiment_run_id"]
            project_id = create_result.get("project_id")
            tenant_id = create_result.get("tenant_id")

        # Normalize independently; never substitute session_id into the
        # persisted id field. The session-id fallback is applied only at URL
        # build time (below), as a display label, never persisted (G1 §1).
        experiment_id = self._optional_context_id(experiment_id)
        experiment_run_id = self._optional_context_id(experiment_run_id)
        sync_result["cloud_session_id"] = session_cloud_id
        sync_result["cloud_experiment_id"] = experiment_id
        sync_result["cloud_experiment_run_id"] = experiment_run_id
        sync_result["project_id"] = project_id
        sync_result["tenant_id"] = tenant_id
        successful_steps += 1

        # Step 2: submit each completed trial result.
        # Resume idempotency: on a retry of the SAME content we must NOT re-POST
        # trial results a prior attempt already submitted — the backend does not
        # dedup other creates, so a re-POST silently duplicates rows. We persist
        # each result as synced (keyed by its stable position) immediately after
        # its POST succeeds, and on resume we skip the ones already recorded.
        already_synced_keys = SyncManager._already_synced_keys(
            reuse, prior_state, session_cloud_id
        )

        def _record_config_run_synced(
            key: str, configuration_run_id: str | None
        ) -> None:
            """Persist one result as synced right after its POST succeeds.

            Crash-safe: written incrementally (not batched at the end) so a
            crash/failure mid-batch still leaves a durable marker that lets the
            next resume skip the already-uploaded rows.
            """
            try:
                self.storage.update_sync_state(
                    session_id,
                    {},
                    trial_updates={
                        key: {
                            "status": "synced",
                            "cloud_session_id": session_cloud_id,
                            "cloud_configuration_run_id": configuration_run_id,
                        }
                    },
                )
            except (
                Exception
            ) as exc:  # pragma: no cover - bookkeeping must not break sync
                logger.warning(
                    "Failed to persist result progress (%s) for session %s: %s",
                    key,
                    session_id,
                    exc,
                )

        configuration_result = self._sync_session_results(
            session_cloud_id,
            configuration_runs,
            already_synced_keys=already_synced_keys,
            on_synced=_record_config_run_synced,
        )
        # Both freshly-synced AND already-synced (skipped) results count as done,
        # so a fully-resumed session can still reach total_steps and be finalized.
        successful_steps += configuration_result["synced"]
        successful_steps += configuration_result["skipped"]
        if not configuration_result["success"]:
            sync_result["errors"].extend(
                f"Result sync failed: {error}"
                for error in configuration_result["errors"]
            )

        # Step 3: finalize the session now that all results are submitted. We
        # finalize only on a clean upload (all results synced); a partial upload
        # stays open so a retry can resume and finish it.
        if configuration_result["success"]:
            successful_steps, partial = SyncManager._finish_upload(
                self,
                session_cloud_id,
                experiment_run_id,
                sync_result,
                successful_steps,
                total_steps,
            )
            if partial:
                return

        SyncManager._set_upload_status(
            self,
            sync_result,
            successful_steps,
            total_steps,
            experiment_id,
            session_cloud_id,
            experiment_run_id,
            project_id,
            tenant_id,
        )

    @staticmethod
    def _set_upload_status(
        self: "SyncManager",
        sync_result: dict[str, Any],
        successful_steps: int,
        total_steps: int,
        experiment_id: str | None,
        session_cloud_id: str,
        experiment_run_id: str | None,
        project_id: Any,
        tenant_id: Any,
    ) -> None:
        if successful_steps == 0:
            sync_result["status"] = "error"  # Complete failure
        elif successful_steps == total_steps and not sync_result.get("errors"):
            sync_result["status"] = "success"
            sync_result["cloud_url"] = build_experiment_url(
                BackendConfig.get_cloud_web_url(),
                self._experiment_id_for_session(experiment_id, session_cloud_id),
                run_id=experiment_run_id,
                project_id=project_id,
                tenant_id=tenant_id,
            )
        else:
            sync_result["status"] = "partial"  # Some steps succeeded

    @staticmethod
    def _already_synced_keys(
        reuse: bool, prior_state: dict[str, Any], session_cloud_id: str
    ) -> set[str]:
        """Keys of the results already uploaded to this cloud session."""
        already_synced_keys: set[str] = set()
        if reuse:
            prior_trials = prior_state.get("trials")
            if isinstance(prior_trials, dict):
                already_synced_keys = {
                    key
                    for key, record in prior_trials.items()
                    if isinstance(record, dict)
                    and record.get("status") == "synced"
                    and record.get("cloud_session_id") == session_cloud_id
                }

        return already_synced_keys

    @staticmethod
    def _create_upload_session(
        self: "SyncManager", traigent_data: dict[str, Any], sync_result: dict[str, Any]
    ) -> dict[str, Any] | None:
        create_payload = traigent_data["session_create"]
        if traigent_data.get("snapshot_g1_pending") is True:
            # Offline G1 intent: register with the closed flag only after the
            # readiness probe says available; otherwise refuse the sync
            # closed. Never register plain: B1 could then make a later bind
            # impossible.
            if not self._g1_ready():
                sync_result["status"] = "error"
                sync_result["error_code"] = "READINESS_UNAVAILABLE"
                sync_result["errors"].append(
                    "G1 certificate issuance is not available; sync refused "
                    "(READINESS_UNAVAILABLE). Retry later."
                )
                return None
            create_payload = {**create_payload, "snapshot_g1_required": True}
            days = traigent_data.get("snapshot_g1_deadline_days")
            if isinstance(days, int) and not isinstance(days, bool) and 1 <= days <= 30:
                create_payload["snapshot_g1_deadline_days"] = days
        create_result = self._sync_create_session(create_payload)
        if not create_result["success"]:
            sync_result["status"] = "error"
            sync_result["errors"].append(
                f"Session create failed: {create_result['error']}"
            )
            return None
        return create_result

    @staticmethod
    def _finish_upload(
        self: "SyncManager",
        session_cloud_id: str,
        experiment_run_id: str | None,
        sync_result: dict[str, Any],
        successful_steps: int,
        total_steps: int,
    ) -> tuple[int, bool]:
        finalize_result = self._sync_finalize_session(
            session_cloud_id, experiment_run_id
        )
        finalization_status = finalize_result.get("classification")
        if finalization_status:
            sync_result["finalization_status"] = finalization_status
        current_status = finalize_result.get("current_status")
        if current_status:
            sync_result["finalization_current_status"] = current_status
        if finalization_status == "completed":
            successful_steps += 1
        elif finalize_result["success"]:
            # Accepted, but not confirmed completed: stay partial, so the run is
            # tried again and its local copy is never treated as synced.
            sync_result["status"] = "partial"
            return successful_steps, True
        else:
            sync_result["errors"].append(
                f"Session finalization failed: {finalize_result['error']}"
            )
            # Successful result uploads but failed finalization is partial.
            if successful_steps == total_steps - 1:
                sync_result["status"] = "partial"
                return successful_steps, True
        return successful_steps, False

    def _record_sync_state(
        self, session_id: str, sync_result: dict[str, Any], payload_hash: str
    ) -> None:
        """Persist the outcome of a sync attempt onto the local session.

        Records a durable ``synced`` marker (with the cloud ids + payload hash)
        so a later ``traigent sync`` is idempotent, and a ``partial``/``failed``
        marker otherwise so status reporting reflects reality. Best-effort:
        never let a bookkeeping failure mask the sync result.
        """
        status = sync_result.get("status")
        marker_status = {
            "success": "synced",
            "partial": "partial",
            "error": "failed",
        }.get(str(status), "failed")

        patch: dict[str, Any] = {
            "status": marker_status,
            "source": "offline_sync",
            "payload_hash": payload_hash,
            "payload_hash_version": PAYLOAD_HASH_VERSION,
            # Persist all cloud ids so a retry of a partial sync reuses them
            # instead of creating a duplicate session/experiment.
            "cloud_session_id": sync_result.get("cloud_session_id"),
            "cloud_experiment_id": sync_result.get("cloud_experiment_id"),
            "cloud_experiment_run_id": sync_result.get("cloud_experiment_run_id"),
            "project_id": sync_result.get("project_id"),
            "tenant_id": sync_result.get("tenant_id"),
            "cloud_url": sync_result.get("cloud_url"),
            "synced_at": datetime.now(UTC).isoformat(),
            "last_error": "; ".join(sync_result.get("errors", [])) or None,
        }
        prior_attempts = 0
        existing = self.storage.load_session(session_id)
        prior_sync_state = getattr(existing, "sync_state", None)
        if isinstance(prior_sync_state, dict):
            try:
                prior_attempts = int(prior_sync_state.get("attempts", 0) or 0)
            except (TypeError, ValueError):
                prior_attempts = 0
        patch["attempts"] = prior_attempts + 1

        try:
            self.storage.update_sync_state(session_id, patch)
        except Exception as exc:  # pragma: no cover - bookkeeping must not break sync
            logger.warning(
                "Failed to persist sync_state for session %s: %s", session_id, exc
            )

    def sync_all_sessions(
        self, dry_run: bool = False, force: bool = False
    ) -> dict[str, Any]:
        """
        Sync all eligible local sessions to cloud.

        Args:
            dry_run: If True, only validate data without uploading
            force: If True, re-upload even runs already synced unchanged

        Returns:
            Overall sync result
        """
        sessions = self.storage.list_sessions()
        # Include sessions that are definitively finished even if stuck at
        # "pending" due to the pre-fix #1344 status-persistence bug.
        completed_sessions = [s for s in sessions if self._is_finished_session(s)]

        session_results: list[dict[str, Any]] = []
        synced_successfully = 0
        skipped = 0
        sync_errors = 0
        overall_status = "success"

        for session in completed_sessions:
            try:
                result = self.sync_session_to_cloud(
                    session.session_id, dry_run, force=force
                )
                session_results.append(result)

                status = result.get("status")
                if status == "success":
                    synced_successfully += 1
                elif status in ("already_synced", "ready"):
                    # Idempotent no-op: an unchanged, already-synced run.
                    skipped += 1
                else:
                    sync_errors += 1

            except Exception as e:
                sync_errors += 1
                session_results.append(
                    {
                        "session_id": session.session_id,
                        "status": "error",
                        "errors": [_safe_error_text(e, (self.api_key,))],
                    }
                )

        if sync_errors > 0:
            overall_status = "partial" if synced_successfully > 0 else "failed"

        return {
            "total_sessions": len(sessions),
            "eligible_sessions": len(completed_sessions),
            "synced_successfully": synced_successfully,
            "skipped": skipped,
            "sync_errors": sync_errors,
            "dry_run": dry_run,
            "session_results": session_results,
            "overall_status": overall_status,
        }

    def _g1_ready(self) -> bool:
        """True only when the Backend readiness probe says G1 issuance is available."""
        from traigent.certification import snapshot_binding
        from traigent.certification.bind import BindError, check_g1_readiness

        self._raise_if_backend_egress_disabled("check G1 readiness")
        try:
            check_g1_readiness(
                snapshot_binding.default_transport(
                    self.api_key, no_egress=self.no_egress
                )
            )
        except BindError as err:
            # Closed reason only: BindError.code is a fixed token.
            logger.error(
                "G1 readiness probe refused (reason=%s); sync will not register G1",
                err.code,
            )
            return False
        except Exception:
            # Never log the exception text: it may carry URLs or key material.
            logger.error(
                "G1 readiness probe failed (reason=READINESS_UNAVAILABLE); "
                "sync will not register G1"
            )
            return False
        return True

    def _sync_create_session(self, session_create: dict[str, Any]) -> dict[str, Any]:
        """Create the content-free backend_guided typed session.

        POSTs the typed contract to ``/sessions`` (content-free: function name,
        typed configuration space, objective names, and a dataset *label* only).
        Because the session binds no benchmark, the backend's EMPTY_DATASET
        guard hits its no-dataset pass-through, so a run whose server-side
        dataset would have zero examples imports cleanly. Parses the response
        like ``api_operations._parse_session_response``: experiment_id /
        experiment_run_id are normalized independently and left ``None`` when
        the backend did not mint one — never substituted with session_id.
        """
        self._raise_if_backend_egress_disabled("sync session create")
        g1_registration = session_create.get("snapshot_g1_required") is True
        try:
            declared_metrics = oo_egress.declared_from_session_payload(session_create)
            session_create = oo_egress.project_for_send(
                oo_egress.PHASE_SESSION_CREATE_AUTO,
                session_create,
                explicit=self._optimization_only_policy(),
            )
            response = self._post_no_redirect(
                f"{self.base_url}/sessions",
                json=session_create,
                timeout=self._request_timeout,
                **self._project_request_kwargs(),
            )
            if response.status_code not in (200, 201):
                return {
                    "success": False,
                    "error": _http_error_text(response),
                }
            payload = self._response_json(response)
            if not isinstance(payload, Mapping):
                return {
                    "success": False,
                    "error": "Session create response was not a JSON object",
                }
            session_id = payload.get("session_id")
            if not session_id:
                return {
                    "success": False,
                    "error": "Session create response did not include session_id",
                }
            session_id = str(session_id)
            oo_egress.register_session_objectives(session_id, declared_metrics)
            metadata = payload.get("metadata")
            if not isinstance(metadata, Mapping):
                metadata = {}
            experiment_id = self._optional_context_id(metadata.get("experiment_id"))
            experiment_run_id = self._optional_context_id(
                metadata.get("experiment_run_id")
            )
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
            if experiment_run_id is None and _read_bool_env("TRAIGENT_REQUIRE_RUN_ID"):
                return {
                    "success": False,
                    "error": (
                        "Session create response did not include "
                        "experiment_run_id, and TRAIGENT_REQUIRE_RUN_ID is set"
                    ),
                }
            if experiment_run_id is None and g1_registration:
                # G1 link-run needs the authoritative run to bind to, whatever
                # TRAIGENT_REQUIRE_RUN_ID says: same refusal as the online guard.
                from traigent.cloud.client import RunIdMissingError

                return {"success": False, "error": str(RunIdMissingError())}
            project_id = self._optional_context_id(
                payload.get("project_id") or metadata.get("project_id")
            )
            tenant_id = self._optional_context_id(
                payload.get("tenant_id") or metadata.get("tenant_id")
            )
            return {
                "success": True,
                "session_id": session_id,
                "experiment_id": experiment_id,
                "experiment_run_id": experiment_run_id,
                "project_id": project_id,
                "tenant_id": tenant_id,
            }
        except Exception as e:
            return {"success": False, "error": _safe_error_text(e, (self.api_key,))}

    @staticmethod
    def _optional_context_id(value: Any) -> str | None:
        """Normalize an owning-context id (project/tenant) to a non-empty str."""
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    @staticmethod
    def _experiment_id_for_session(experiment_id: Any, session_id: str) -> str:
        """Use the session id when a legacy state lacks its experiment id."""
        return SyncManager._optional_context_id(experiment_id) or session_id

    def _sync_next_trial(self, session_id: str) -> dict[str, Any]:
        """Allocate a backend-minted trial slot for a backend_guided session.

        The backend mints configuration_run ids only through
        ``POST /sessions/{id}/next-trial``; a result POST must be bound to the
        session by the id the backend itself minted (a client id 404s). We
        ignore the backend's suggested config — the real per-trial config is
        attested in the /results body (config-binding). Mirrors the live SDK's
        ``TrialOperations.request_trial_slot`` request/response contract.

        Returns ``{success, trial_id, complete, stop_reason, error}``:
        ``trial_id`` set when a slot was granted; ``complete=True`` when the
        backend returned ``should_continue=False`` with no slot, with
        ``stop_reason`` set only when the reply gives one from the closed list.
        """
        self._raise_if_backend_egress_disabled("sync next trial")
        try:
            response = self._post_no_redirect(
                f"{self.base_url}/sessions/{session_id}/next-trial",
                json=oo_egress.project_for_send(
                    oo_egress.PHASE_NEXT_TRIAL,
                    {"session_id": session_id, "previous_results": []},
                    explicit=self._optimization_only_policy(),
                    session_id=session_id,
                ),
                timeout=self._request_timeout,
                **self._project_request_kwargs(),
            )
        except Exception as exc:
            return {"success": False, "error": _safe_error_text(exc, (self.api_key,))}
        if response.status_code not in (200, 201):
            return {
                "success": False,
                "error": _http_error_text(response),
            }
        payload = self._response_json(response)
        if not isinstance(payload, Mapping):
            return {"success": False, "error": "next-trial response was not JSON"}
        payload = normalize_next_trial_payload(dict(payload))
        suggestion = payload.get("suggestion")
        trial_id = (
            suggestion.get("trial_id") if isinstance(suggestion, Mapping) else None
        )
        if isinstance(trial_id, str) and trial_id:
            return {"success": True, "trial_id": trial_id}
        if payload.get("should_continue") is False:
            done: dict[str, Any] = {"success": True, "complete": True}
            reason = payload.get("stop_reason") or payload.get("reason")
            if isinstance(reason, str) and reason in _NEXT_TRIAL_STOP_REASONS:
                done["stop_reason"] = reason
            return done
        return {"success": False, "error": "next-trial returned no trial slot"}

    def _sync_session_results(
        self,
        session_id: str,
        configuration_runs: list[dict[str, Any]],
        *,
        already_synced_keys: set[str] | None = None,
        on_synced: Callable[[str, str | None], None] | None = None,
    ) -> dict[str, Any]:
        """Submit one trial result per configuration run (backend_guided).

        Per trial: allocate a backend trial slot (``POST /next-trial``), then
        POST the content-free result bound to that backend-minted id. The
        backend persists session state to the shared RDB, so this works across
        api-dev's multiple workers.

        Idempotent across resumes: each result carries a stable key
        (``_config_run_key`` of its zero-based position). Runs whose key is in
        ``already_synced_keys`` are SKIPPED (never re-POSTed and no new slot is
        minted) -- the backend does not dedup result creates, so re-POSTing would
        duplicate rows. ``on_synced(key, result_id)`` is invoked immediately
        after each successful POST so progress is persisted incrementally
        (crash-safe). The /results payload is ``{trial_id, config, status,
        metrics}`` -- ``config`` is REQUIRED (and must be non-empty) because the
        backend binds it to the allocated trial; ``status`` is the trial's real
        terminal status (COMPLETED or FAILED).
        """
        self._raise_if_backend_egress_disabled("sync session results")
        already_synced_keys = already_synced_keys or set()
        errors: list[str] = []
        configuration_run_ids: list[str] = []
        synced = 0
        skipped = 0

        for index, configuration_run in enumerate(configuration_runs):
            key = self._config_run_key(index)
            # Skip results a prior attempt already uploaded so a resume never
            # creates duplicate rows (and never mints a wasted trial slot).
            if key in already_synced_keys:
                skipped += 1
                continue

            # 1-based ordinal for human-readable error messages.
            ordinal = index + 1
            prepared = SyncManager._prepare_sync_trial(
                self, session_id, configuration_run, ordinal, errors
            )
            if prepared is None:
                continue
            trial_config, trial_id = prepared

            result_payload = SyncManager._build_sync_result_payload(
                trial_id, trial_config, configuration_run
            )
            try:
                result_payload = oo_egress.project_for_send(
                    oo_egress.PHASE_RESULTS,
                    result_payload,
                    explicit=self._optimization_only_policy(),
                    session_id=session_id,
                )
                response = self._post_no_redirect(
                    f"{self.base_url}/sessions/{session_id}/results",
                    json=result_payload,
                    timeout=self._request_timeout,
                    **self._project_request_kwargs(),
                )
            except Exception as exc:
                errors.append(
                    f"trial {ordinal}: {_safe_error_text(exc, (self.api_key,))}"
                )
                if isinstance(exc, CredentialRedirectRefused):
                    break  # terminal: no further sends after a refused redirect
                continue

            if response.status_code in (200, 201):
                synced += 1
                SyncManager._record_synced_result(
                    self, response, trial_id, configuration_run_ids, on_synced, key
                )
                continue

            errors.append(f"trial {ordinal}: {_http_error_text(response)}")

        return {
            "success": not errors,
            "synced": synced,
            "skipped": skipped,
            "errors": errors,
            "configuration_run_ids": configuration_run_ids,
        }

    @staticmethod
    def _build_sync_result_payload(
        trial_id: Any,
        trial_config: Any,
        configuration_run: dict[str, Any],
    ) -> dict[str, Any]:
        result_payload: dict[str, Any] = {
            "trial_id": trial_id,
            "config": trial_config,
            "status": configuration_run.get("status") or "COMPLETED",
            "metrics": configuration_run.get("measures", {}),
        }
        if configuration_run.get("example_measures"):
            # Same top-level ``measures`` list the live path submits.
            result_payload["measures"] = configuration_run["example_measures"]
        if configuration_run.get(EXAMPLE_MANIFEST_KEY):
            result_payload[EXAMPLE_MANIFEST_KEY] = configuration_run[
                EXAMPLE_MANIFEST_KEY
            ]
        return result_payload

    @staticmethod
    def _record_synced_result(
        self: "SyncManager",
        response: Any,
        trial_id: Any,
        configuration_run_ids: list[str],
        on_synced: Callable[[str, str | None], None] | None,
        key: str,
    ) -> None:
        result_id = self._extract_response_id(response) or trial_id
        if result_id:
            configuration_run_ids.append(result_id)
        # Persist this result as synced RIGHT NOW (before the next POST)
        # so a crash/failure on a later row leaves a durable marker the
        # next resume can skip past.
        if on_synced is not None:
            on_synced(key, result_id)

    @staticmethod
    def _prepare_sync_trial(
        self: "SyncManager",
        session_id: str,
        configuration_run: dict[str, Any],
        ordinal: int,
        errors: list[str],
    ) -> tuple[Any, Any] | None:
        trial_config = configuration_run.get("experiment_parameters") or {}
        if not trial_config:
            # The backend binds the submitted config to the allocated trial;
            # an empty config is rejected. Surface a clear SDK-side error
            # instead of the raw backend message, and don't burn a slot.
            errors.append(
                f"trial {ordinal}: trial has an empty config, which the "
                "content-free session import cannot submit (the backend "
                "binds each trial to its config); this trial was skipped"
            )
            return None

        # Allocate the backend-minted trial id this result must bind to.
        slot = self._sync_next_trial(session_id)
        if not slot.get("success") or not slot.get("trial_id"):
            detail = (
                _no_more_trials_text(slot.get("stop_reason"))
                if slot.get("complete")
                else (slot.get("error") or "no trial slot returned")
            )
            errors.append(
                f"trial {ordinal}: could not allocate a backend trial slot ({detail})"
            )
            return None
        trial_id = slot["trial_id"]

        return trial_config, trial_id

    def _sync_finalize_session(
        self, session_id: str, experiment_run_id: str | None
    ) -> dict[str, Any]:
        """Finalize the typed session after all results are submitted.

        POSTs ``/sessions/{id}/finalize`` with a content-free reason and the
        experiment_run_id (no certified_selection -- this is a content-free
        historical import). An accepted request is not by itself a completed
        run: ``classification`` is ``completed``, ``skipped_terminal_not_owned``
        (with ``current_status``) or ``status_unknown``, as
        ``_classify_finalize_reply`` decides.
        """
        self._raise_if_backend_egress_disabled("finalize session")
        try:
            finalize_body: dict[str, Any] = {
                "reason": "offline_sync_finalization",
                "optimization_outcome": "completed",
            }
            if experiment_run_id is not None:
                finalize_body["experiment_run_id"] = experiment_run_id
            finalize_body = oo_egress.project_for_send(
                oo_egress.PHASE_FINALIZE,
                finalize_body,
                explicit=self._optimization_only_policy(),
            )
            response = self._post_no_redirect(
                f"{self.base_url}/sessions/{session_id}/finalize",
                json=finalize_body,
                timeout=self._request_timeout,
                **self._project_request_kwargs(),
            )
            if response.status_code in (200, 201):
                return self._classify_finalize_reply(
                    self._response_json(response), session_id
                )
            return {
                "success": False,
                "error": _finalize_error_text(response),
            }
        except Exception as e:
            return {"success": False, "error": _safe_error_text(e, (self.api_key,))}

    @staticmethod
    def _classify_finalize_reply(payload: Any, session_id: str) -> dict[str, Any]:
        """Classify an accepted finalize reply; a stated status decides.

        A typed session reply has no status, and the server refuses a finalize
        whose outcome differs from the recorded one, so an accepted ``completed``
        finalize answered in that contract's shape for this session is completed.
        """
        if not isinstance(payload, Mapping):
            return {"success": True, "classification": "status_unknown"}
        if "status" not in payload:
            total_trials = payload.get("total_trials")
            if (
                payload.get("session_id") == session_id
                and isinstance(payload.get("best_config"), dict)
                and type(total_trials) is int
                and total_trials >= 0
            ):
                return {"success": True, "classification": "completed"}
        status = payload.get("status")
        normalized = status.strip().lower() if isinstance(status, str) else ""
        if normalized == "completed":
            return {"success": True, "classification": "completed"}
        if normalized in _TERMINAL_NOT_COMPLETED_STATUSES:
            return {
                "success": True,
                "classification": "skipped_terminal_not_owned",
                "current_status": normalized.upper(),
            }
        return {"success": True, "classification": "status_unknown"}

    def _post_no_redirect(self, url: str, **kwargs: Any) -> requests.Response:
        """The single sync send point: the shared no-redirect POST (egress-guarded).

        A 3xx raises ``CredentialRedirectRefused`` (fixed text) before any body
        read; callers report it as the failure text and write nothing. The egress
        policy guard fails closed before any send.
        """
        return post_no_redirect_sync(
            self._session.post,
            url,
            operation="sync POST",
            no_egress=self.no_egress,
            **kwargs,
        )

    @staticmethod
    def _response_json(response: requests.Response) -> Any:
        try:
            return json_from_response(response)
        # silent-ok: unreadable (malformed, too deep or oversize) body means "no payload"; callers treat a missing payload as such and the HTTP status is reported separately
        except (ValueError, ResponseTooLargeError):
            return None

    @staticmethod
    def _extract_resource_id(payload: Mapping[str, Any]) -> str | None:
        for key in (
            "id",
            "agent_id",
            "benchmark_id",
            "dataset_id",
            "experiment_id",
            "experiment_run_id",
            "run_id",
        ):
            value = payload.get(key)
            if value is not None:
                return str(value)
        # Backend responses wrap the resource in the standard envelope
        # {success, data: {id, ...}, message}; unwrap one level.
        data = payload.get("data")
        if isinstance(data, Mapping):
            return SyncManager._extract_resource_id(data)
        return None

    def _extract_response_id(self, response: requests.Response) -> str | None:
        payload = self._response_json(response)
        if isinstance(payload, Mapping):
            return self._extract_resource_id(payload)
        return None

    def get_cloud_analytics_preview(self) -> dict[str, Any]:
        """Get preview of analytics available in cloud after sync."""
        sessions = self.storage.list_sessions()
        completed_sessions = [s for s in sessions if s.status == "completed"]

        if not completed_sessions:
            return {"message": "No completed sessions to analyze"}

        # Calculate potential insights
        total_trials = sum(s.completed_trials for s in completed_sessions)
        avg_improvement: list[float] = []

        for session in completed_sessions:
            summary = self.storage.get_session_summary(session.session_id)
            improvement = summary.get("improvement") if summary else None
            if improvement is not None:
                avg_improvement.append(float(improvement))

        analytics_preview = {
            "sessions_ready_for_sync": len(completed_sessions),
            "total_optimization_trials": total_trials,
            "functions_optimized": len({s.function_name for s in completed_sessions}),
            "average_improvement": (
                sum(avg_improvement) / len(avg_improvement) if avg_improvement else None
            ),
            "cloud_analytics_available": {
                "cross_function_insights": "Compare optimization patterns across functions",
                "trend_analysis": "Track optimization performance over time",
                "parameter_impact_analysis": "Understand which parameters drive performance",
                "team_leaderboards": "See top-performing optimizations across your team",
                "automated_alerts": "Get notified when optimizations complete or fail",
                "export_capabilities": "Export results to CSV, PDF, or integrate with BI tools",
            },
            "estimated_dashboard_value": {
                "time_saved_reviewing_results": f"{len(completed_sessions) * 5} minutes",
                "insights_gained": f"Cross-function patterns from {total_trials} trials",
                "collaboration_potential": f"Share {len(completed_sessions)} optimizations with team",
            },
        }

        return analytics_preview

    def cleanup_after_sync(
        self, session_ids: list[str], keep_backup: bool = True
    ) -> dict[str, Any]:
        """
        Clean up local sessions after successful sync.

        Args:
            session_ids: List of session IDs to clean up
            keep_backup: If True, create backup before deletion

        Returns:
            Cleanup result
        """
        sessions_backed_up = 0
        sessions_deleted = 0
        errors: list[str] = []

        # When backups are requested, only sessions whose backup succeeded are
        # eligible for deletion — never delete a run we failed to back up.
        deletable: list[str] = list(session_ids)
        if keep_backup:
            backup_dir = (
                self.storage.storage_path
                / "backups"
                / f"sync_backup_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
            )
            backup_dir.mkdir(parents=True, exist_ok=True)

            backed_up: list[str] = []
            for session_id in session_ids:
                try:
                    backup_success = self.storage.export_session(
                        session_id, str(backup_dir / f"{session_id}.json"), "json"
                    )
                    if backup_success:
                        sessions_backed_up += 1
                        backed_up.append(session_id)
                    else:
                        errors.append(
                            f"Backup failed for {session_id}: export returned False; "
                            "skipping deletion"
                        )
                except Exception as e:
                    errors.append(
                        f"Backup failed for {session_id}: {e}; skipping deletion"
                    )
            deletable = backed_up

        # Delete sessions (only those safely backed up when backups are on).
        for session_id in deletable:
            try:
                if self.storage.delete_session(session_id):
                    sessions_deleted += 1
            except Exception as e:
                errors.append(f"Deletion failed for {session_id}: {e}")

        return {
            "sessions_processed": len(session_ids),
            "sessions_backed_up": sessions_backed_up,
            "sessions_deleted": sessions_deleted,
            "errors": errors,
        }
