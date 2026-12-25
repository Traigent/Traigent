"""Session management operations for Traigent Cloud Client.

This module handles session creation, lifecycle management, and hybrid mode
operations for both privacy-preserving and cloud-based optimization.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability FUNC-CLOUD-HYBRID REQ-CLOUD-009 SYNC-CloudHybrid

import asyncio
import concurrent.futures
import inspect
import time
import uuid
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypeVar, cast

from traigent.cloud._detached_raise import raise_detached
from traigent.cloud.auth import AuthenticationError
from traigent.cloud.backend_bridges import SessionExperimentMapping
from traigent.cloud.client import (
    CloudEgressBlockedError,
    CloudServiceError,
    SessionBackendRefusedError,
    SessionContractError,
    SessionQuotaRefusedError,
    raise_if_cloud_egress_disabled,
)
from traigent.cloud.models import (
    DECLARED_DATASET_IDENTITY_METADATA_KEY,
    EvaluatorIdSource,
    OptimizationFinalizationResponse,
    OptimizationSession,
    OptimizationSessionStatus,
    SessionCreationRequest,
    declared_dataset_identity,
)
from traigent.cloud.session_types import (
    SessionCreationFailureDetail,
    SessionCreationFailureReason,
    SessionCreationResult,
)
from traigent.cloud.smart_pruning import normalize_smart_pruning_options
from traigent.config.backend_config import (
    BackendConfig,
    EndpointNotConfiguredError,
)
from traigent.config.project import apply_project_header
from traigent.core.session_types import (
    PROJECT_CONTEXT_REQUIRED_MESSAGE,
    is_project_context_required_response,
    safe_http_error_summary,
)
from traigent.labels.transport_gate import client_origins, gate_session, mark_explicit
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.discrete_domains import typed_ranges
from traigent.utils.env_config import is_backend_offline, resolve_environment_label
from traigent.utils.exceptions import ValidationError as ValidationException
from traigent.utils.logging import get_logger
from traigent.utils.thread_timeout import run_in_thread_with_timeout
from traigent.utils.validation import CoreValidators, validate_or_raise
from traigent.utils.wire_text import filter_wire_metadata

# Optional aiohttp dependency handling
try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

if TYPE_CHECKING:
    from traigent.cloud.backend_client import BackendIntegratedClient

logger = get_logger(__name__)

_OP_CREATE_HYBRID_SESSION = "create hybrid session"
_OP_GET_HYBRID_SESSION_STATUS = "get hybrid session status"
_OP_FINALIZE_HYBRID_SESSION = "finalize hybrid session"
_OP_DELETE_SESSION = "delete session"
_SESSION_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None


def _get_session_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Return a shared executor for running async work from sync contexts."""
    global _SESSION_EXECUTOR
    if _SESSION_EXECUTOR is None:
        _SESSION_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    return _SESSION_EXECUTOR


def _get_session_creation_failure_detail(
    exc: Exception,
) -> SessionCreationFailureDetail | None:
    detail = getattr(exc, "session_creation_failure", None)
    if isinstance(detail, SessionCreationFailureDetail):
        return detail
    return None


#: Answered statuses that say nothing about the request body: auth verdicts and
#: "try again later" replies.
_NOT_REQUEST_PROBLEM_STATUSES = frozenset({401, 403, 408, 425, 429})


def _answered_refusal_status(
    failure_response: SessionCreationFailureDetail | None,
) -> int | None:
    """The 4xx status when the backend ANSWERED the create with a refusal.

    Mirrors ``_classify_by_failure_reason``: a 4xx reply is a reachable
    backend's verdict on the request, never a connectivity failure, and the
    run is not degraded to LOCAL because of it (#2806).
    """
    status = failure_response.status_code if failure_response else None
    if isinstance(status, int) and 400 <= status < 500:
        return status
    return None


def _log_session_create_failure(
    function_name: str,
    exc: Exception,
    failure_response: SessionCreationFailureDetail | None,
    *,
    context: str = "backend unreachable",
) -> None:
    """Log a failed managed session create with wording that matches the cause.

    A 4xx answer is reported with its HTTP status and closed error code only
    (never the backend text) and without any claim of a LOCAL degrade. Only a
    non-answer (transport failure, timeout, 5xx) keeps the "unreachable ...
    degrading to LOCAL" wording.
    """
    if (
        failure_response is not None
        and _answered_refusal_status(failure_response) is not None
    ):
        logger.warning(
            "Managed session creation was refused by the backend (%s) for '%s'; "
            "no managed session was created.%s",
            failure_response.one_line_summary(),
            function_name,
            ""
            if failure_response.status_code in _NOT_REQUEST_PROBLEM_STATUSES
            else " The backend was reachable, so this is a problem with the "
            "request, not the network.",
        )
        return
    logger.warning(
        "Managed session creation failed (%s) for '%s'; degrading to LOCAL "
        "execution — results are NOT tracked on the backend (set offline=True "
        "to make this explicit): %s",
        context,
        function_name,
        exc,
    )


# Transient signals: the SDK could not REACH/validate the backend (the auth
# layer fails closed on these for safety, but the run should still degrade
# gracefully as it did before, not hard-fail).
_AUTH_TRANSIENT_MARKERS = (
    "timed out",
    "timeout",
    "transport error",
    "rate limited",
    "temporarily unavailable",
    "service unavailable",
    "connection",
)
# Definitive signals: the backend REJECTED the credential (user-actionable;
# fix the key). Only these fail closed.
_AUTH_REJECTION_MARKERS = (
    "unauthorized",
    "invalid api key",
    "invalid_api_key",
    "api_key_validation_failed",
    "reported key invalid",
    "revoked",
    "forbidden",
    "expired",
    "permission",
)


def _with_declared_dataset_identity(
    metadata: dict[str, Any] | None, dataset_id: str | None
) -> dict[str, Any] | None:
    """Metadata for a LOCAL session record, carrying the declared identity.

    Uses exactly the identity the typed create would send (explicit id, else a
    real ``evaluation_set`` label, else none). Returns ``metadata`` unchanged
    when there is nothing to declare, so legacy records stay byte-identical.
    """
    label = metadata.get("evaluation_set") if isinstance(metadata, dict) else None
    identity = declared_dataset_identity(
        dataset_id, label if isinstance(label, str) else None
    )
    if not identity:
        return metadata
    enriched = dict(metadata or {})
    enriched[DECLARED_DATASET_IDENTITY_METADATA_KEY] = identity
    return enriched


def _is_definitive_auth_rejection(exc: Exception) -> bool:
    """True only when an auth failure is a DEFINITIVE credential rejection.

    A configured key that the backend rejected (invalid / revoked / expired /
    unauthorized / forbidden — typically 401/403) is user-actionable and must
    fail closed. A transient inability to validate the key (timeout / transport
    error / 5xx / 429 during ``/keys/validate``) is NOT a rejection: the auth
    layer fails closed on it for safety, but the optimization run should still
    degrade gracefully (as before), not hard-fail. Ambiguous errors default to
    NOT a rejection, preserving the prior resilient fallback.
    """
    # Primary source: the real session API attaches the HTTP status on the
    # structured failure detail (api_operations._handle_session_error maps a
    # 401/403 to AuthenticationError with exc.session_creation_failure). A bare
    # exc.status_code is a secondary source.
    detail = getattr(exc, "session_creation_failure", None)
    detail_status = getattr(detail, "status_code", None)
    if isinstance(detail_status, int) and detail_status in (401, 403):
        return True
    if isinstance(detail_status, int) and (
        detail_status == 429 or detail_status >= 500
    ):
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status in (401, 403):
            return True
        if status == 429 or status >= 500:
            return False
    msg = str(exc).lower()
    if any(marker in msg for marker in _AUTH_TRANSIENT_MARKERS):
        return False
    return any(marker in msg for marker in _AUTH_REJECTION_MARKERS)


_T = TypeVar("_T")

#: Terminal outcome of the run, sent as the finalize body's ``optimization_outcome``
#: (#2853). Closed set: it mirrors the Backend's accepted values.
OptimizationOutcome = Literal["completed", "failed", "cancelled"]
_OPTIMIZATION_OUTCOMES = frozenset({"completed", "failed", "cancelled"})


async def _with_loop_local_session[T](client: Any, coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` on a wrapper's private loop and release that loop's pool."""
    try:
        return await coro
    finally:
        reset = getattr(client, "_reset_http_session", None)
        if reset is not None:
            try:
                await reset("sync-wrapper-exit")
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logger.debug("Loop-local session close failed: %s", exc)


def _must_fail_loud(exc: Exception, governed: bool, intends_cloud_egress: bool) -> bool:
    # A DEFINITIVELY rejected credential (invalid / revoked / expired /
    # unauthorized — a key WAS configured; the no-key path returns
    # NO_API_KEY before any HTTP) is a user-actionable error on a run
    # that INTENDS cloud egress: silently degrading such a managed run
    # to a local/anonymous one would change execution semantics (managed
    # Bayesian -> local search), drop the backend/billing/governance
    # record, and present the degraded run as success — so fail closed.
    # On a LOCAL-routed run the same rejected key is irrelevant (zero
    # cloud egress), so do NOT fail loud. A *transient* failure to
    # reach/validate the backend is never a rejection and still degrades
    # gracefully (see _is_definitive_auth_rejection).
    if isinstance(exc, AuthenticationError):
        return governed or (intends_cloud_egress and _is_definitive_auth_rejection(exc))
    return governed or isinstance(
        exc,
        (
            CloudEgressBlockedError,
            SessionContractError,
            SessionQuotaRefusedError,
            SessionBackendRefusedError,
        ),
    )


def _session_preflight(
    self: "SessionOperations", context: dict[str, Any]
) -> SessionCreationResult | None:
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    local_record_metadata = context["local_record_metadata"]
    governed = context["governed"]
    # Preflight: check if API key exists before attempting any HTTP call
    has_key = self.client.auth_manager.has_api_key()
    if not has_key:
        if governed:
            # ADJUDICATED (review round 3): no API key is an explicit
            # local-only configuration, not a cloud failure — strict
            # enforcement runs fully locally and no backend record
            # exists that could launder strict mode. Stay local, but
            # make the governance/no-cloud mismatch VISIBLE.
            logger.warning(
                "Governed session '%s' declared promotion_policy/"
                "tvl_governance but no API key is configured — "
                "running local-only (strict enforcement stays local; "
                "no backend session or certified record is created)",
                function_name,
            )
        logger.debug("No API key configured — skipping backend session creation")
        fallback_id = self._create_local_fallback_session(
            function_name,
            search_space,
            optimization_goal,
            local_record_metadata,
        )
        return SessionCreationResult.fallback(
            session_id=fallback_id,
            reason=SessionCreationFailureReason.NO_API_KEY,
            detail="No API key configured",
        )

    return None


def _session_max_trials(self: "SessionOperations", context: dict[str, Any]) -> int:
    metadata = context["metadata"]
    max_trials_from_metadata = metadata.get("max_trials") if metadata else None
    if max_trials_from_metadata is None:
        logger.debug("max_trials not found in metadata, using default 10")
        max_trials_from_metadata = 10
    else:
        try:
            self._validate_positive_int(
                int(max_trials_from_metadata), "metadata.max_trials"
            )
            max_trials_from_metadata = int(max_trials_from_metadata)
        except (ValueError, ValidationException) as exc:
            raise ValidationException(
                f"metadata.max_trials must be a positive integer: {exc}"
            ) from exc
        logger.info(f"Using max_trials from metadata: {max_trials_from_metadata}")

    return max_trials_from_metadata


def _session_request(
    context: dict[str, Any], max_trials_from_metadata: int
) -> SessionCreationRequest:
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    metadata = context["metadata"]
    normalized_smart_pruning = context["normalized_smart_pruning"]
    objectives = context["objectives"]
    default_config = context["default_config"]
    promotion_policy = context["promotion_policy"]
    tvl_governance = context["tvl_governance"]
    warm_start_from = context["warm_start_from"]
    artifact_fingerprints = context["artifact_fingerprints"]
    fingerprint_meta = context["fingerprint_meta"]
    evaluator_id = context["evaluator_id"]
    evaluator_definition_id = context["evaluator_definition_id"]
    cost_limit = context["cost_limit"]
    optimization_strategy = context["optimization_strategy"]
    agent_key = context["agent_key"]
    run_title = context["run_title"]
    run_description = context["run_description"]
    task_type = context["task_type"]
    dataset_id = context["dataset_id"]
    evaluator_id_source = context["evaluator_id_source"]
    content_identity = context["content_identity"]
    content_less = context["content_less"]
    crew_declaration = context["crew_declaration"]
    evaluator_code_digest = context["evaluator_code_digest"]
    snapshot_g1_required = context["snapshot_g1_required"]
    snapshot_g1_deadline_days = context["snapshot_g1_deadline_days"]
    # Server-side cost cap (defense-in-depth alongside the client-side
    # CostEnforcer): only arm it when the user actually set a positive
    # cost_limit — an unset/zero/negative limit must stay uncapped on
    # the wire exactly as it is uncapped locally.
    budget = (
        {"max_cost_usd": float(cost_limit)}
        if cost_limit is not None and float(cost_limit) > 0
        else None
    )

    session_request = SessionCreationRequest(
        function_name=function_name,
        agent_key=agent_key,
        run_title=run_title,
        run_description=run_description,
        configuration_space=search_space,
        # Typed contract: objectives are METRIC names/objects. The
        # legacy [optimization_goal] placeholder survives only as the
        # fallback when the caller supplied none (legacy shape keeps
        # reading objectives[0] as its optimization_goal).
        objectives=list(objectives) if objectives else [optimization_goal],
        default_config=dict(default_config) if default_config else None,
        warm_start_from=warm_start_from or None,
        smart_pruning=normalized_smart_pruning,
        dataset_metadata={
            "size": metadata.get("dataset_size", 0) if metadata else 0,
            # Carry the dataset label (content is not submitted) so the
            # portal "Dataset" column is populated instead of blank.
            "name": metadata.get("evaluation_set") if metadata else None,
            "privacy_mode": True,
        },
        max_trials=max_trials_from_metadata,
        budget=budget,
        promotion_policy=promotion_policy,
        tvl_governance=tvl_governance,
        optimization_strategy=(
            dict(optimization_strategy) if optimization_strategy else None
        ),
        user_id=None,  # user identity is not sent
        billing_tier="privacy",
        metadata=metadata or {},
        artifact_fingerprints=artifact_fingerprints,
        fingerprint_meta=fingerprint_meta,
        evaluator_id=evaluator_id,
        evaluator_definition_id=evaluator_definition_id,
        evaluator_id_source=evaluator_id_source,
        content_identity=content_identity,
        task_type=task_type,
        dataset_id=dataset_id,
        content_less=content_less,
        crew_declaration=crew_declaration,
        evaluator_code_digest=evaluator_code_digest,
        snapshot_g1_required=snapshot_g1_required is True,
        snapshot_g1_deadline_days=snapshot_g1_deadline_days,
    )

    return session_request


def _register_active_session(
    self,
    context,
    session_id,
    experiment_id,
    experiment_run_id,
    owning_context,
    create_warm_start_transfer,
    max_trials_from_metadata,
):
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    metadata = context["metadata"]
    with self.client._active_sessions_lock:
        if len(self.client._active_sessions) >= self.client._max_active_sessions:
            oldest_session_id = None
            oldest_time = datetime.max.replace(tzinfo=UTC)

            for sid, sess in list(self.client._active_sessions.items()):
                if (
                    sess.status
                    in [
                        OptimizationSessionStatus.COMPLETED,
                        OptimizationSessionStatus.FAILED,
                    ]
                    and sess.created_at < oldest_time
                ):
                    oldest_time = sess.created_at
                    oldest_session_id = sid

            if oldest_session_id is None and self.client._active_sessions:
                oldest_session_id = min(
                    self.client._active_sessions.keys(),
                    key=lambda s: self.client._active_sessions[s].created_at,
                )

            if oldest_session_id:
                del self.client._active_sessions[oldest_session_id]
                logger.debug(
                    "Removed session %s to stay within active session limit",
                    oldest_session_id,
                )

        self.client._active_sessions[session_id] = OptimizationSession(
            session_id=session_id,
            function_name=function_name,
            configuration_space=search_space,
            objectives=[optimization_goal],
            max_trials=max_trials_from_metadata,
            status=OptimizationSessionStatus.ACTIVE,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            metadata={
                "mode": "session_api",
                "experiment_id": experiment_id,
                "experiment_run_id": experiment_run_id,
                **owning_context,
                **(metadata or {}),
                # After **(metadata or {}) so the backend's CREATE
                # response block always wins over any inbound
                # request metadata of the same name (#1683 Bug B).
                **(
                    {"warm_start_transfer": dict(create_warm_start_transfer)}
                    if create_warm_start_transfer is not None
                    else {}
                ),
            },
        )


def _complete_session_creation(
    self: "SessionOperations",
    context: dict[str, Any],
    session_api_result: Any,
    max_trials_from_metadata: int,
) -> SessionCreationResult:
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    local_record_metadata = context["local_record_metadata"]
    session_id, experiment_id, experiment_run_id = session_api_result
    project_id = getattr(session_api_result, "project_id", None)
    tenant_id = getattr(session_api_result, "tenant_id", None)
    bound_agent_id = getattr(session_api_result, "agent_id", None)
    if not isinstance(bound_agent_id, str) or not bound_agent_id.strip():
        bound_agent_id = None
    bound_agent_ref = getattr(session_api_result, "agent_ref", None)
    if not isinstance(bound_agent_ref, str) or not bound_agent_ref:
        bound_agent_ref = None
    session_content_less = getattr(session_api_result, "content_less", False) is True
    # #1683 Bug B: the backend sends the warm-start decision block
    # in the CREATE response (it is not resent at finalize).
    # Retain it verbatim so finalize can surface it in result
    # metadata instead of reporting cold-start defaults.
    create_warm_start_transfer = getattr(
        session_api_result, "warm_start_transfer", None
    )
    if not isinstance(create_warm_start_transfer, dict):
        create_warm_start_transfer = None
    owning_context = {
        key: normalized
        for key, value in (
            ("project_id", project_id),
            ("tenant_id", tenant_id),
        )
        if value is not None and (normalized := str(value).strip())
    }

    self.client.session_bridge.create_session_mapping(
        session_id=session_id,
        experiment_id=experiment_id,
        experiment_run_id=experiment_run_id,
        function_name=function_name,
        configuration_space=search_space,
        objectives=[optimization_goal],
    )

    self.client._register_security_session(
        session_id,
        None,
        {
            "function_name": function_name,
            "objectives": [optimization_goal],
            "experiment_id": experiment_id,
            "experiment_run_id": experiment_run_id,
            **owning_context,
        },
    )

    _register_active_session(
        self,
        context,
        session_id,
        experiment_id,
        experiment_run_id,
        owning_context,
        create_warm_start_transfer,
        max_trials_from_metadata,
    )

    logger.debug(
        "Created backend tracking: session=%s, experiment=%s, run=%s",
        session_id,
        experiment_id,
        experiment_run_id,
    )

    # #1279: also mirror the connected session into local_storage
    # keyed to the backend session_id, so _persist_trial_locally has
    # a durable local record on connected runs too. Without this the
    # only record of a completed (paid-for) trial is the breaker-gated
    # remote submit; if that fails mid-run the trial is lost silently.
    self._persist_connected_session_locally(
        session_id=session_id,
        function_name=function_name,
        search_space=search_space,
        optimization_goal=optimization_goal,
        metadata=local_record_metadata,
    )
    return SessionCreationResult.connected(
        session_id=session_id,
        project_id=owning_context.get("project_id"),
        tenant_id=owning_context.get("tenant_id"),
        agent_id=bound_agent_id,
        agent_ref=bound_agent_ref,
        content_less=session_content_less,
        crew_binding=getattr(session_api_result, "crew_binding", None),
    )


def _offline_session_creation_result(
    self: "SessionOperations",
    function_name: str,
    search_space: dict[str, Any],
    optimization_goal: str,
    metadata: dict[str, Any] | None,
) -> SessionCreationResult:
    logger.debug("Offline mode enabled — skipping backend session creation")
    fallback_id = self._create_local_fallback_session(
        function_name, search_space, optimization_goal, metadata
    )
    return SessionCreationResult.fallback(
        session_id=fallback_id,
        reason=SessionCreationFailureReason.SESSION_FAILED,
        detail="Offline mode enabled",
    )


async def _create_session_async(
    self: "SessionOperations", context: dict[str, Any]
) -> SessionCreationResult:
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    local_record_metadata = context["local_record_metadata"]
    governed = context["governed"]
    intends_cloud_egress = context["intends_cloud_egress"]
    preflight = _session_preflight(self, context)
    if preflight is not None:
        return preflight
    max_trials_from_metadata = _session_max_trials(self, context)
    session_request = _session_request(context, max_trials_from_metadata)

    try:
        logger.info("Creating session via Traigent session endpoints")
        self._raise_if_backend_egress_disabled("create session")
        session_api_result = await self.client._create_traigent_session_via_api(
            session_request
        )
        return _complete_session_creation(
            self, context, session_api_result, max_trials_from_metadata
        )

    except CloudEgressBlockedError:
        if not is_backend_offline():
            raise
        return _offline_session_creation_result(
            self, function_name, search_space, optimization_goal, local_record_metadata
        )

    except ValidationException:
        raise  # User input errors must propagate

    except AuthenticationError as e:
        await self._reset_client_session("create_session auth_failure")
        if _must_fail_loud(e, governed, intends_cloud_egress):
            raise
        failure_response = _get_session_creation_failure_detail(e)
        fallback_id = self._create_local_fallback_session(
            function_name,
            search_space,
            optimization_goal,
            local_record_metadata,
        )
        detail = (
            failure_response.one_line_summary() if failure_response else str(e)[:200]
        )
        return self._auth_fallback_result(
            e,
            fallback_id,
            detail,
            failure_response,
            function_name,
            intends_cloud_egress,
        )

    except (CloudServiceError, OSError) as e:
        await self._reset_client_session("create_session fallback")
        self._raise_if_quota_refusal(e)
        self._raise_if_closed_refusal(e)
        if _must_fail_loud(e, governed, intends_cloud_egress):
            raise
        # A configured key intended a managed/cloud run, but the backend
        # was unreachable. We degrade to LOCAL execution for resilience —
        # but this is a DOWNGRADE (managed search/tracking is lost), so
        # surface it at WARNING and flag degraded=True on the result so a
        # caller never mistakes the local run for a managed one.
        failure_response = _get_session_creation_failure_detail(e)
        _log_session_create_failure(function_name, e, failure_response)
        fallback_id = self._create_local_fallback_session(
            function_name,
            search_space,
            optimization_goal,
            local_record_metadata,
        )
        detail = (
            failure_response.one_line_summary()
            if failure_response
            else str(e).split("\n", 1)[0][:200]
        )
        return SessionCreationResult.fallback(
            session_id=fallback_id,
            reason=SessionCreationFailureReason.SESSION_FAILED,
            detail=detail,
            failure_response=failure_response,
            typed_legacy_session_create_400=bool(
                getattr(e, "typed_legacy_session_create_400", False)
            ),
            degraded=True,
        )


def _outer_auth_fallback(
    self: "SessionOperations", context: dict[str, Any], exc: Exception
) -> SessionCreationResult:
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    local_record_metadata = context["local_record_metadata"]
    intends_cloud_egress = context["intends_cloud_egress"]
    # Issue #1373 "outer create_session swallow": an auth failure that
    # ESCAPES _create_session_async (e.g. the has_api_key preflight or
    # the async-runner machinery). A DEFINITIVE rejection on a cloud-
    # intended run fails loud above. Reaching here is a non-definitive
    # auth failure OR a LOCAL-routed run — both handled by the shared
    # helper (cloud-intent: degrade+flag; local: continue untracked).
    # The two auth sites are mutually exclusive per failure.
    failure_response = _get_session_creation_failure_detail(exc)
    fallback_id = self._create_local_fallback_session(
        function_name, search_space, optimization_goal, local_record_metadata
    )
    detail = failure_response.one_line_summary() if failure_response else str(exc)[:200]
    return self._auth_fallback_result(
        exc,
        fallback_id,
        detail,
        failure_response,
        function_name,
        intends_cloud_egress,
    )


def _outer_cloud_fallback(
    self: "SessionOperations", context: dict[str, Any], exc: Exception
) -> SessionCreationResult:
    function_name = context["function_name"]
    search_space = context["search_space"]
    optimization_goal = context["optimization_goal"]
    local_record_metadata = context["local_record_metadata"]
    # Backend unreachable on the outer path — same downgrade semantics as
    # the inner sibling: WARN + flag degraded so the local run is never
    # mistaken for a managed one.
    failure_response = _get_session_creation_failure_detail(exc)
    _log_session_create_failure(function_name, exc, failure_response)
    fallback_id = self._create_local_fallback_session(
        function_name, search_space, optimization_goal, local_record_metadata
    )
    detail = (
        failure_response.one_line_summary()
        if failure_response
        else str(exc).split("\n", 1)[0][:200]
    )
    return SessionCreationResult.fallback(
        session_id=fallback_id,
        reason=SessionCreationFailureReason.SESSION_FAILED,
        detail=detail,
        failure_response=failure_response,
        degraded=True,
    )


def _raise_if_must_fail_loud(
    exc: Exception, governed: bool, intends_cloud_egress: bool
) -> None:
    if _must_fail_loud(exc, governed, intends_cloud_egress):
        raise


def _validate_session_metadata(metadata: dict[str, Any] | None) -> None:
    if metadata is not None and not isinstance(metadata, dict):
        raise ValidationException("metadata must be a dictionary if provided")


class SessionOperations:
    """Handles session management operations."""

    def __init__(self, client: "BackendIntegratedClient"):
        """Initialize session operations handler.

        Args:
            client: Parent BackendIntegratedClient instance
        """
        self.client = client

    @staticmethod
    def _validate_non_empty_string(value: str, field_name: str) -> None:
        """Validate that a string value is non-empty."""
        validate_or_raise(CoreValidators.validate_string_non_empty(value, field_name))

    @staticmethod
    def _validate_mapping(value: dict[str, Any], field_name: str) -> None:
        """Validate that a value is a dictionary."""
        validate_or_raise(CoreValidators.validate_dict(value, field_name))

    @staticmethod
    def _validate_positive_int(value: int, field_name: str) -> None:
        """Validate that an integer is positive."""
        validate_or_raise(CoreValidators.validate_positive_int(value, field_name))

    def _raise_if_backend_egress_disabled(self, operation: str) -> None:
        """Fail closed before any backend HTTP request."""

        if getattr(self.client, "_url_invalid", False) is True:
            raise CloudEgressBlockedError(operation)
        raise_if_cloud_egress_disabled(
            operation,
            no_egress=getattr(self.client, "no_egress", False),
        )

    async def _reset_client_session(self, reason: str) -> None:
        closer = getattr(self.client, "_reset_http_session", None)
        if not closer:
            return

        try:
            result = closer(reason=reason)
        except TypeError:
            result = closer(reason)

        if inspect.isawaitable(result):
            try:
                await result
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Failed to reset HTTP session after %s: %s", reason, exc)

    def _describe_backend(self) -> str:
        """Return sanitized backend connection context for logging."""

        backend_url = (
            self.client.backend_config.backend_base_url
            or BackendConfig.get_backend_url()
        )
        env = resolve_environment_label(default="production")
        api_key_preview = None
        auth = getattr(self.client, "auth_manager", None)
        if auth and hasattr(auth, "auth") and hasattr(auth.auth, "get_api_key_preview"):
            try:
                api_key_preview = auth.auth.get_api_key_preview()
            except Exception:  # pragma: no cover - defensive
                api_key_preview = None

        api_key_display = api_key_preview or "not configured"
        return f"backend_url={backend_url}, env={env}, api_key={api_key_display}"

    @staticmethod
    def _summarize_actor(info: dict[str, Any] | None) -> str:
        """Return concise information about the current caller."""

        if not info:
            return "unknown principal"

        parts: list[str] = []
        if info.get("owner_user_id"):
            parts.append(f"user '{info['owner_user_id']}'")
        if info.get("owner_api_key_id"):
            parts.append(f"api-key '{info['owner_api_key_id']}'")
        if info.get("owner_api_key_preview"):
            parts.append(f"token {info['owner_api_key_preview']}")
        if info.get("credential_source"):
            parts.append(f"source={info['credential_source']}")

        return ", ".join(parts) if parts else "unknown principal"

    def _raise_ownership_error(
        self, session_id: str, action: str, status: int, error_text: str
    ) -> NoReturn:
        """Raise a CloudServiceError with ownership remediation guidance."""

        fingerprint: dict[str, Any] | None = None
        auth = getattr(self.client, "auth_manager", None)
        auth_core = getattr(auth, "auth", None) if auth else None
        get_fingerprint = getattr(auth_core, "get_owner_fingerprint", None)
        if callable(get_fingerprint):
            try:
                fingerprint = get_fingerprint() or {}
            except Exception:  # pragma: no cover - defensive
                fingerprint = {}

        summary = self._summarize_actor(fingerprint)
        excerpt = safe_http_error_summary(status, error_text)

        message = (
            f"{action} for session '{session_id}' failed: HTTP {status} Forbidden. "
            "Session ownership enforcement requires the caller to match the session owner or hold admin permissions. "
            f"Calling credentials: {summary}. Re-authenticate with the owning token or recreate the session with the current credentials."
        )

        if excerpt:
            message = f"{message} Backend response: {excerpt}"

        raise CloudServiceError(message)

    def _create_local_fallback_session(
        self,
        function_name: str,
        search_space: dict[str, Any],
        optimization_goal: str,
        metadata: dict[str, Any] | None,
    ) -> str:
        """Create a local-only session after backend failure.

        Returns:
            Session ID for local tracking.
        """
        if self.client.local_storage:
            try:
                optimization_config = {
                    "search_space": search_space,
                    "optimization_goal": optimization_goal,
                    "baseline_config": None,
                }
                fallback_metadata = dict(metadata or {})
                fallback_metadata.update(
                    {
                        "execution_mode": "local_fallback",
                        "backend_fallback": True,
                        "created_with_version": "traigent-local-fallback-1.0.0",
                    }
                )
                session_id = self.client.local_storage.create_session(
                    function_name=function_name,
                    optimization_config=optimization_config,
                    metadata=fallback_metadata,
                )
                self.client._register_security_session(
                    session_id,
                    (metadata or {}).get("user_id"),
                    {
                        "function_name": function_name,
                        "fallback": True,
                        "optimization_goal": optimization_goal,
                    },
                )
                logger.debug("Created local fallback session: %s", session_id)
                return cast(str, session_id)
            except Exception as storage_e:
                logger.debug("Local storage fallback failed: %s", storage_e)

        fallback_id = f"local_session_{uuid.uuid4()}"
        self.client._register_security_session(
            fallback_id,
            (metadata or {}).get("user_id"),
            {
                "function_name": function_name,
                "fallback": True,
                "optimization_goal": optimization_goal,
                "storage": "ephemeral",
            },
        )
        logger.debug("Using ephemeral session ID: %s", fallback_id)
        return fallback_id

    def _persist_connected_session_locally(
        self,
        *,
        session_id: str,
        function_name: str,
        search_space: dict[str, Any],
        optimization_goal: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Mirror a connected backend session into local_storage (#1279).

        On the connected hybrid path the session is registered only in the
        in-memory ``_active_sessions``; ``local_storage`` never learns of it, so
        ``_persist_trial_locally`` -> ``add_trial_result`` raises "session not
        found" and the advertised "run locally, sync to backend" safety net does
        not exist there. Creating a local session keyed to the backend
        ``session_id`` gives every connected trial a durable local record, so a
        completed (paid-for) trial survives a mid-run remote-submit failure.

        Best-effort: a local-storage failure must never break the connected run,
        but it is logged at WARNING — the safety net silently not existing is the
        exact failure mode #1279 is about.
        """
        local_storage = getattr(self.client, "local_storage", None)
        if not local_storage:
            return
        try:
            optimization_config = {
                "search_space": search_space,
                "optimization_goal": optimization_goal,
                "baseline_config": None,
            }
            connected_metadata = dict(metadata or {})
            connected_metadata.update(
                {
                    "execution_mode": "connected",
                    "backend_session": True,
                    "created_with_version": "traigent-connected-mirror-1.0.0",
                }
            )
            local_storage.create_session(
                function_name=function_name,
                optimization_config=optimization_config,
                metadata=connected_metadata,
                session_id=session_id,
            )
            logger.debug("Created local mirror for connected session: %s", session_id)
        except Exception as storage_e:
            logger.warning(
                "Could not create local mirror for connected session %s; trials "
                "on this run have no local-persistence safety net: %s",
                session_id,
                storage_e,
            )

    @staticmethod
    def _raise_if_quota_refusal(exc: Exception) -> None:
        """Stop the run on a backend quota/limit refusal (#2550).

        The backend was reachable and refused on plan limits, so this is not a
        connectivity failure and must not degrade to LOCAL. Re-raised as a typed
        error carrying only the HTTP status and a closed error code (never the
        backend message or raw body), with a sanitized detail attached.
        """
        if isinstance(exc, SessionQuotaRefusedError):
            raise exc
        failure_response = _get_session_creation_failure_detail(exc)
        if failure_response is None or not failure_response.is_quota_refusal:
            return
        raise SessionQuotaRefusedError.from_detail(failure_response) from None

    @staticmethod
    def _raise_if_closed_refusal(exc: Exception) -> None:
        """Stop the run on a closed backend refusal.

        The backend was reachable and refused with a closed code, so this is not
        a connectivity failure and must not create a LOCAL fallback session.
        Re-raised as a typed error carrying only the status and the closed code.
        """
        if isinstance(exc, SessionBackendRefusedError):
            raise exc
        failure_response = _get_session_creation_failure_detail(exc)
        if failure_response is None or not failure_response.is_closed_refusal:
            return
        safe = SessionBackendRefusedError(
            failure_response.status_code, failure_response.safe_error_code
        )
        safe.session_creation_failure = SessionCreationFailureDetail(
            status_code=failure_response.status_code,
            error_code=failure_response.safe_error_code,
        )
        raise safe from None

    def _auth_fallback_result(
        self,
        exc: Exception,
        fallback_id: str,
        detail: str,
        failure_response: SessionCreationFailureDetail | None,
        function_name: str,
        intends_cloud_egress: bool,
    ) -> SessionCreationResult:
        """Build the fallback result for a non-fail-loud AuthenticationError.

        A run that INTENDS cloud egress but hit a non-definitive auth failure
        (could-not-validate / transient) takes the UNREACHABLE contract: degrade
        to LOCAL but FLAG it (degraded=True + SESSION_FAILED + WARN) so it is
        never mistaken for a managed run. A LOCAL-routed run only ever wanted
        OPTIONAL backend tracking, so a rejected/invalid key is irrelevant: it
        continues untracked locally (degraded=False) — intentional local
        execution, NOT a downgrade (#1421).
        """
        if intends_cloud_egress:
            _log_session_create_failure(
                function_name,
                exc,
                failure_response,
                context="could not validate credentials — backend unreachable",
            )
            return SessionCreationResult.fallback(
                session_id=fallback_id,
                reason=SessionCreationFailureReason.SESSION_FAILED,
                detail=detail,
                failure_response=failure_response,
                degraded=True,
            )
        logger.warning(
            "Backend tracking unavailable (auth) for local run '%s'; continuing "
            "untracked locally: %s",
            function_name,
            exc,
        )
        return SessionCreationResult.fallback(
            session_id=fallback_id,
            reason=SessionCreationFailureReason.AUTH,
            detail=detail,
            failure_response=failure_response,
        )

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
        smart_pruning: dict[str, Any] | None = None,
        artifact_fingerprints: dict[str, str | None] | None = None,
        fingerprint_meta: dict[str, Any] | None = None,
        evaluator_id: str | None = None,
        evaluator_definition_id: str | None = None,
        cost_limit: float | None = None,
        optimization_strategy: dict[str, Any] | None = None,
        # Keyword-only and last: this signature is invoked POSITIONALLY by
        # BackendIntegratedClient.create_session, so inserting anything earlier
        # would silently shift optimization_goal/metadata into the wrong slots.
        *,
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
    ) -> SessionCreationResult:
        """Create a session with backend metadata submission.

        Returns a structured result indicating whether the backend session was
        created successfully or fell back to local storage.

        Args:
            function_name: Name of the function being optimized
            search_space: Configuration search space (metadata only)
            optimization_goal: Optimization goal (minimize/maximize)
            metadata: Additional metadata
            default_config: Optional user-declared baseline configuration to
                project onto the session-create wire (omitted when None).

        Returns:
            SessionCreationResult with session_id and backend status
        """
        self._validate_non_empty_string(function_name, "function_name")
        self._validate_mapping(search_space, "search_space")
        self._validate_non_empty_string(optimization_goal, "optimization_goal")
        _validate_session_metadata(metadata)
        normalized_smart_pruning = normalize_smart_pruning_options(smart_pruning)
        # Local records (no-key/offline fallback and connected mirrors) persist
        # the declared dataset identity the live create would send, so a later
        # `traigent sync` can send the same identity instead of none.
        local_record_metadata = _with_declared_dataset_identity(metadata, dataset_id)
        from traigent.cloud import content_less as _content_less

        if _content_less.is_enabled(content_less):
            # Replay (`traigent sync`) of this record is refused: it would post a legacy body.
            local_record_metadata = {
                **(local_record_metadata or {}),
                _content_less.RECORD_KEY: True,
            }

        # Phase 8 (review round 2): the local-availability fallback is for
        # NON-governed sessions only. A governed/strict session that cannot
        # be created on the backend fails LOUD — quietly degrading to a
        # local-only run would mask laundering refusals, contract
        # misconfiguration, and old-BE typed rejection as success.
        governed = bool(promotion_policy or tvl_governance)

        # Does this run actually INTEND cloud egress (managed / auto-cloud)? The
        # backend session manager sets this from the runtime-resolved execution
        # policy before calling us (mirrors the existing ``no_egress`` flag). A
        # LOCAL-routed run (algorithm grid/random, offline, or runtime-resolved
        # -to-local) creates a backend session only for OPTIONAL tracking — a
        # configured-but-invalid/rejected key is irrelevant to it and must NOT
        # hard-fail the local optimization. Default True keeps fail-closed for
        # direct callers that do not declare intent. (#1421 regression.)
        intends_cloud_egress = bool(getattr(self.client, "cloud_egress_intent", True))

        if is_backend_offline():
            return _offline_session_creation_result(
                self,
                function_name,
                search_space,
                optimization_goal,
                local_record_metadata,
            )

        context = {
            "agent_key": agent_key,
            "artifact_fingerprints": artifact_fingerprints,
            "content_identity": content_identity,
            "content_less": content_less,
            "cost_limit": cost_limit,
            "crew_declaration": crew_declaration,
            "dataset_id": dataset_id,
            "default_config": default_config,
            "evaluator_code_digest": evaluator_code_digest,
            "evaluator_definition_id": evaluator_definition_id,
            "evaluator_id": evaluator_id,
            "evaluator_id_source": evaluator_id_source,
            "fingerprint_meta": fingerprint_meta,
            "function_name": function_name,
            "governed": governed,
            "intends_cloud_egress": intends_cloud_egress,
            "local_record_metadata": local_record_metadata,
            "metadata": metadata,
            "normalized_smart_pruning": normalized_smart_pruning,
            "objectives": objectives,
            "optimization_goal": optimization_goal,
            "optimization_strategy": optimization_strategy,
            "promotion_policy": promotion_policy,
            "run_description": run_description,
            "run_title": run_title,
            "search_space": search_space,
            "snapshot_g1_deadline_days": snapshot_g1_deadline_days,
            "snapshot_g1_required": snapshot_g1_required,
            "task_type": task_type,
            "tvl_governance": tvl_governance,
            "warm_start_from": warm_start_from,
        }

        # Run async method in sync context
        try:
            # Detect the loop first so a RuntimeError raised by the work itself
            # is not mistaken for "no running loop" (#3078).
            try:
                asyncio.get_running_loop()
                in_running_loop = True
            except RuntimeError:
                in_running_loop = False

            if in_running_loop:

                def _run_in_new_loop() -> SessionCreationResult:
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    try:
                        return new_loop.run_until_complete(
                            _with_loop_local_session(
                                self.client, _create_session_async(self, context)
                            )
                        )
                    finally:
                        new_loop.close()

                executor = _get_session_executor()
                future = executor.submit(_run_in_new_loop)
                return future.result(timeout=60)
            return asyncio.run(
                _with_loop_local_session(
                    self.client, _create_session_async(self, context)
                )
            )

        except ValidationException:
            raise  # User input errors must propagate

        except AuthenticationError as exc:
            _raise_if_must_fail_loud(exc, governed, intends_cloud_egress)
            return _outer_auth_fallback(self, context, exc)

        except (CloudServiceError, OSError) as exc:
            self._raise_if_quota_refusal(exc)
            self._raise_if_closed_refusal(exc)
            if _must_fail_loud(exc, governed, intends_cloud_egress):
                raise
            return _outer_cloud_fallback(self, context, exc)

        except Exception as exc:
            # Last-resort fallback for unexpected errors (e.g. from
            # session_bridge or event loop machinery).  Ensures SDK
            # never crashes during session creation — except for
            # governed/contract failures, which must stay loud.
            if _must_fail_loud(exc, governed, intends_cloud_egress):
                raise
            # An unexpected error that degrades a managed run to local is still a
            # downgrade — surface at WARNING and flag degraded (was debug-only).
            logger.warning(
                "Unexpected error in create_session for '%s'; degrading to LOCAL "
                "execution — results are NOT tracked on the backend: %s",
                function_name,
                exc,
            )
            fallback_id = self._create_local_fallback_session(
                function_name, search_space, optimization_goal, local_record_metadata
            )
            return SessionCreationResult.fallback(
                session_id=fallback_id,
                reason=SessionCreationFailureReason.SESSION_FAILED,
                detail=str(exc)[:200],
                degraded=True,
            )

    async def create_hybrid_session(
        self,
        problem_statement: str,
        search_space: dict[str, Any],
        optimization_config: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Create a hybrid execution session.

        In hybrid mode, the client executes locally but submits metrics
        directly to the optimizer for orchestration.

        Args:
            problem_statement: Problem description
            search_space: Configuration search space
            optimization_config: Optimization settings
            metadata: Additional metadata

        Returns:
            Tuple of (session_id, token, optimizer_endpoint)
        """
        self._validate_non_empty_string(problem_statement, "problem_statement")
        self._validate_mapping(search_space, "search_space")
        self._validate_mapping(optimization_config, "optimization_config")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValidationException("metadata must be a dictionary if provided")
        if not AIOHTTP_AVAILABLE:
            raise CloudServiceError("aiohttp not available for hybrid sessions")

        logger.info("Creating hybrid execution session")
        self._raise_if_backend_egress_disabled(_OP_CREATE_HYBRID_SESSION)
        # The backend refuses POST /hybrid/sessions for an optimization_only workspace
        # unconditionally (hybrid_routes.py require_not_optimization_only): never send it.
        oo_egress.refuse_if_active(
            "hybrid_session_create", explicit=oo_egress.policy_of(self.client)
        )

        session = await self.client._ensure_session()

        try:
            # Make request to backend for hybrid session
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            payload = {
                "problem_statement": problem_statement,
                "search_space": typed_ranges(search_space),
                "optimization_config": optimization_config,
                "metadata": (
                    filter_wire_metadata(metadata) if metadata is not None else None
                ),
            }
            self._raise_if_backend_egress_disabled(_OP_CREATE_HYBRID_SESSION)
            headers = self._with_project(
                await self.client.auth_manager.auth.get_headers()
            )
            self._raise_if_backend_egress_disabled(_OP_CREATE_HYBRID_SESSION)
            async with session.post(
                f"{api_base}/hybrid/sessions",
                json=payload,
                headers=headers,
            ) as response:
                if response.status != 201:
                    error_text = await response.text()
                    await self._reset_client_session(
                        "create_hybrid_session non-201 response"
                    )
                    detail = SessionCreationFailureDetail.from_http_response(
                        response.status, error_text
                    )
                    if detail.is_project_context_required:
                        project_exc = CloudServiceError(
                            PROJECT_CONTEXT_REQUIRED_MESSAGE
                        )
                        project_exc.session_creation_failure = detail  # type: ignore[attr-defined]
                        raise project_exc from None
                    if detail.is_quota_refusal:
                        raise SessionQuotaRefusedError.from_detail(detail)
                    if detail.is_closed_refusal:
                        refused = SessionBackendRefusedError(
                            response.status, detail.safe_error_code
                        )
                        refused.session_creation_failure = SessionCreationFailureDetail(
                            status_code=response.status,
                            error_code=detail.safe_error_code,
                        )
                        raise refused from None
                    # Status only: never embed the backend body (customer text).
                    raise CloudServiceError(
                        f"Failed to create hybrid session: HTTP {response.status}"
                    )

                data = await response.json()

                # Store session info
                session_id = data["session_id"]
                with self.client._active_sessions_lock:
                    self.client._active_sessions[session_id] = OptimizationSession(
                        session_id=session_id,
                        function_name=problem_statement,
                        configuration_space=search_space,
                        objectives=optimization_config.get("objectives", ["maximize"]),
                        max_trials=optimization_config.get("max_trials", 50),
                        status=OptimizationSessionStatus.ACTIVE,
                        created_at=datetime.now(UTC),
                        updated_at=datetime.now(UTC),
                        metadata={
                            "mode": "hybrid",
                            "optimizer_endpoint": data.get("optimizer_endpoint", ""),
                            "token": data.get("token", ""),
                            **(metadata or {}),
                        },
                    )

                return session_id, data["token"], data["optimizer_endpoint"]

        except aiohttp.ClientError as e:
            await self._reset_client_session("create_hybrid_session network error")
            logger.exception(f"Network error creating hybrid session: {e}")
            raise_detached(CloudServiceError(f"Network error: {e}"))

    async def get_hybrid_session_status(self, session_id: str) -> dict[str, Any]:
        """Get status of a hybrid session.

        Args:
            session_id: Hybrid session ID

        Returns:
            Session status information
        """
        self._validate_non_empty_string(session_id, "session_id")
        if not AIOHTTP_AVAILABLE:
            raise CloudServiceError("aiohttp not available")

        self._raise_if_backend_egress_disabled(_OP_GET_HYBRID_SESSION_STATUS)
        session = await self.client._ensure_session()

        try:
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            self._raise_if_backend_egress_disabled(_OP_GET_HYBRID_SESSION_STATUS)
            headers = self._with_project(
                await self.client.auth_manager.auth.get_headers()
            )
            self._raise_if_backend_egress_disabled(_OP_GET_HYBRID_SESSION_STATUS)
            async with session.get(
                f"{api_base}/hybrid/sessions/{session_id}/status",
                headers=headers,
            ) as response:
                if response.status == 200:
                    return cast(dict[str, Any], await response.json())

                error_text = await response.text()
                if response.status == 403:
                    self._raise_ownership_error(
                        session_id,
                        "Fetching hybrid session status",
                        response.status,
                        error_text,
                    )

                await self._reset_client_session(
                    "get_hybrid_session_status unexpected response"
                )
                raise CloudServiceError(
                    "Failed to get session status: "
                    f"{safe_http_error_summary(response.status, error_text)}"
                )

        except aiohttp.ClientError as e:
            await self._reset_client_session("get_hybrid_session_status network error")
            logger.exception(f"Network error getting session status: {e}")
            raise_detached(CloudServiceError(f"Network error: {e}"))

    async def finalize_hybrid_session(self, session_id: str) -> dict[str, Any]:
        """Finalize hybrid session and get results.

        Args:
            session_id: Hybrid session ID

        Returns:
            Final session results
        """
        self._validate_non_empty_string(session_id, "session_id")
        if not AIOHTTP_AVAILABLE:
            raise CloudServiceError("aiohttp not available")

        self._raise_if_backend_egress_disabled(_OP_FINALIZE_HYBRID_SESSION)
        session = await self.client._ensure_session()

        try:
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            self._raise_if_backend_egress_disabled(_OP_FINALIZE_HYBRID_SESSION)
            headers = self._with_project(
                await self.client.auth_manager.auth.get_headers()
            )
            self._raise_if_backend_egress_disabled(_OP_FINALIZE_HYBRID_SESSION)
            async with session.post(
                f"{api_base}/hybrid/sessions/{session_id}/finalize",
                headers=headers,
            ) as response:
                if response.status == 200:
                    # Remove from active sessions
                    with self.client._active_sessions_lock:
                        self.client._active_sessions.pop(session_id, None)
                    self.client._revoke_security_session(session_id)

                    return cast(dict[str, Any], await response.json())

                error_text = await response.text()
                if response.status == 403:
                    self._raise_ownership_error(
                        session_id,
                        "Finalizing hybrid session",
                        response.status,
                        error_text,
                    )

                await self._reset_client_session(
                    "finalize_hybrid_session unexpected response"
                )
                if is_project_context_required_response(response.status, error_text):
                    raise CloudServiceError(PROJECT_CONTEXT_REQUIRED_MESSAGE)
                raise CloudServiceError(
                    "Failed to finalize session: "
                    f"{safe_http_error_summary(response.status, error_text)}"
                )

        except aiohttp.ClientError as e:
            await self._reset_client_session("finalize_hybrid_session network error")
            logger.exception(f"Network error finalizing session: {e}")
            raise_detached(CloudServiceError(f"Network error: {e}"))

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

        This method is optional as the backend auto-finalizes sessions when all trials complete.
        Use this for early termination or to add custom finalization metadata.

        Args:
            session_id: Session ID to finalize
            include_full_history: Whether to include full trial history in response
            certified_selection: Client-attested certified-selection report.
            session_aggregation: Content-free session-level rollup payload
                (Traigent#1720/#1724, g2:agg-summary), threaded to the
                finalize endpoint exactly like ``certified_selection``.
            optimization_outcome: Terminal outcome of the run (``completed`` /
                ``failed`` / ``cancelled``) sent as the finalize body's
                ``optimization_outcome`` so the backend does not record a failed
                run as COMPLETED (#2853). ``None`` (legacy callers) sends no key
                and keeps the ``include_full_history``-derived local status.

        Returns:
            OptimizationFinalizationResponse with session summary
        """
        self._validate_non_empty_string(session_id, "session_id")
        self._validate_optimization_outcome(optimization_outcome)
        self._validate_stop_reason(stop_reason)
        logger.info(f"Finalizing optimization session {session_id}")

        # Get session mapping for experiment_run_id, or reconstruct it from the
        # active-session metadata if live tracking had succeeded but the in-memory
        # bridge entry was lost (e.g. after a partial restart or lost-reference
        # race). Finalization is a one-shot remote call — losing it silently on
        # a recoverable-metadata path would leave the session flagged as never
        # finalized.
        mapping = SessionOperations._recover_finalization_mapping(self, session_id)

        # Try to finalize via backend API endpoint (POST /sessions/{id}/finalize).
        # backend_payload is dict on 2xx (possibly empty if the backend gave us
        # no summary), or None when the endpoint was unavailable/failed. See #890.
        backend_payload: dict[str, Any] | None = None
        if mapping:
            try:
                backend_payload = await self._finalize_session_via_api(
                    session_id,
                    mapping.experiment_run_id,
                    certified_selection=certified_selection,
                    session_aggregation=session_aggregation,
                    optimization_outcome=optimization_outcome,
                    stop_reason=stop_reason,
                )
            except (CloudServiceError, EndpointNotConfiguredError):
                raise
            except Exception as e:
                logger.debug(f"Backend finalization API not available: {e}")

        finalized_via_api = backend_payload is not None

        # If backend finalization not available, the session may already be auto-finalized
        # Just log this - no need to fail
        if not finalized_via_api:
            logger.info(
                f"Session {session_id} finalization handled by backend auto-finalization or already complete"
            )

        # Mark session as completed and remove from active list
        with self.client._active_sessions_lock:
            session = self.client._active_sessions.pop(session_id, None)
        completed_trials = 0
        if session:
            session.status = OptimizationSessionStatus(
                optimization_outcome or "completed"
            )
            session.updated_at = datetime.now(UTC)
            session.metadata["completed_at"] = (
                time.time()
            )  # Store in metadata since no dedicated attr
            completed_trials = getattr(session, "completed_trials", 0)

        # Persist the terminal status to local storage so that
        # `edge-analytics list` and `traigent sync` see the session as
        # eligible for sync (fixes #1344: status stuck at "pending").
        # ``include_full_history`` is the channel through which
        # ``backend_session_manager.finalize_session`` signals whether the
        # optimization completed successfully (True) or failed (False); we use
        # it to map to the matching local-storage status rather than always
        # writing "completed".
        local_storage = getattr(self.client, "local_storage", None)
        if local_storage is not None:
            local_status = optimization_outcome or (
                "completed" if include_full_history else "failed"
            )
            try:
                local_storage.finalize_session(session_id, local_status)
            except Exception as _ls_err:
                logger.debug(
                    "Could not persist %s status for session %s to local storage: %s",
                    local_status,
                    session_id,
                    _ls_err,
                )

        # Revoke security session
        self.client._revoke_security_session(session_id)

        # Build finalization response. When the backend returned a summary
        # payload, preserve its fields verbatim. Otherwise mark the summary
        # as unavailable so callers don't treat empty best_config/best_metrics
        # as an authoritative "empty optimization" result (per the tracked fix).
        return SessionOperations._build_finalization_response(
            session_id,
            backend_payload,
            session,
            completed_trials,
            include_full_history,
            mapping,
            finalized_via_api,
        )

    @staticmethod
    def _build_finalization_response(
        session_id: str,
        backend_payload: dict[str, Any] | None,
        session: Any,
        completed_trials: int,
        include_full_history: bool,
        mapping: SessionExperimentMapping | None,
        finalized_via_api: bool,
    ) -> OptimizationFinalizationResponse:
        backend_summary = backend_payload or {}

        backend_best_config = backend_summary.get("best_config")
        backend_best_metrics = backend_summary.get("best_metrics")
        backend_total_trials = backend_summary.get("total_trials")
        backend_successful_trials = backend_summary.get("successful_trials")
        backend_total_duration = backend_summary.get("total_duration")
        backend_cost_savings = backend_summary.get("cost_savings")
        backend_stop_reason = backend_summary.get("stop_reason")
        backend_convergence_history = backend_summary.get("convergence_history")
        backend_full_history = backend_summary.get("full_history")
        backend_metadata = backend_summary.get("metadata")
        # Traigent#1720/#1724 (g2:agg-summary): the backend echoes the
        # allowlist-normalized session_aggregation rollup back as a
        # top-level finalize-response property (mirrors the request shape).
        # Only surface it when it round-tripped as a dict — the SDK
        # orchestrator uses its presence here as the honest "was this
        # actually persisted" signal, so a malformed/missing echo must not
        # be synthesized.
        backend_session_aggregation = backend_summary.get("session_aggregation")
        effective_warm_start_transfer = SessionOperations._finalization_warm_start(
            backend_metadata, session
        )

        summary_fields: list[str] = []

        response_best_config = (
            backend_best_config if isinstance(backend_best_config, dict) else {}
        )
        if isinstance(backend_best_config, dict):
            summary_fields.append("best_config")

        response_best_metrics = (
            backend_best_metrics if isinstance(backend_best_metrics, dict) else {}
        )
        if isinstance(backend_best_metrics, dict):
            summary_fields.append("best_metrics")

        (
            response_total_trials,
            response_successful_trials,
            response_total_duration,
            response_cost_savings,
        ) = SessionOperations._finalization_numbers(
            backend_total_trials,
            backend_successful_trials,
            backend_total_duration,
            backend_cost_savings,
            completed_trials,
            summary_fields,
        )

        response_stop_reason = (
            str(backend_stop_reason) if isinstance(backend_stop_reason, str) else None
        )
        if isinstance(backend_stop_reason, str):
            summary_fields.append("stop_reason")

        response_convergence_history = (
            backend_convergence_history
            if isinstance(backend_convergence_history, list)
            else []
        )
        if isinstance(backend_convergence_history, list):
            summary_fields.append("convergence_history")

        response_full_history = SessionOperations._finalization_history(
            include_full_history, backend_full_history, summary_fields
        )

        # summary_available=True only when at least one documented backend
        # summary field was type-valid and preserved in the SDK response. A
        # legacy or malformed payload must not mark a synthetic fallback value
        # as backend-authoritative. Callers that require specific fields should
        # inspect metadata["summary_fields"].
        summary_available = bool(summary_fields)

        response = OptimizationFinalizationResponse(
            session_id=session_id,
            best_config=response_best_config,
            best_metrics=response_best_metrics,
            total_trials=response_total_trials,
            successful_trials=response_successful_trials,
            total_duration=response_total_duration,
            cost_savings=response_cost_savings,
            stop_reason=response_stop_reason,
            convergence_history=response_convergence_history,
            full_history=response_full_history,
            metadata={
                "finalized_at": time.time(),
                "experiment_run_id": mapping.experiment_run_id if mapping else None,
                "finalized_via_api": finalized_via_api,
                # summary_available=True iff at least one documented backend
                # summary field was type-valid and preserved. It does not
                # imply any specific field is present; inspect summary_fields
                # before treating best_config/best_metrics as authoritative.
                "summary_available": summary_available,
                "summary_fields": summary_fields,
                # Pass the backend's opaque, IP-safe warm-start transfer block
                # (transfer_mode / refused_reason / search_space_overlap / ...)
                # through so the SDK can surface result.metadata.warm_start_transfer.
                # Finalize-time block wins; the CREATE-time block fills the gap
                # when finalize carries none (#1683 Bug B).
                **(
                    {"warm_start_transfer": dict(effective_warm_start_transfer)}
                    if isinstance(effective_warm_start_transfer, dict)
                    else {}
                ),
                # Traigent#1720/#1724 (g2:agg-summary): echo the backend's
                # acknowledged session_aggregation rollup so the orchestrator
                # can derive an honest "was this actually persisted" signal.
                # Absent/malformed echo => key omitted (never synthesized).
                **(
                    {"session_aggregation": dict(backend_session_aggregation)}
                    if isinstance(backend_session_aggregation, dict)
                    else {}
                ),
            },
        )

        return response

    @staticmethod
    def _finalization_warm_start(
        backend_metadata: Any, session: Any
    ) -> dict[str, Any] | None:
        backend_warm_start_transfer = (
            backend_metadata.get("warm_start_transfer")
            if isinstance(backend_metadata, dict)
            else None
        )
        # #1683 Bug B: the backend communicates the warm-start decision block
        # in the session-CREATE response and does not resend it at finalize.
        # create_session retained that block in the active session's metadata;
        # use it to fill the gap when the finalize payload carries none. A
        # finalize-time block always wins verbatim (no per-key merging — the
        # surfaced block must be exactly one backend-sent payload).
        create_warm_start_transfer = (
            session.metadata.get("warm_start_transfer") if session else None
        )
        if isinstance(backend_warm_start_transfer, dict):
            effective_warm_start_transfer = backend_warm_start_transfer
        elif isinstance(create_warm_start_transfer, dict):
            effective_warm_start_transfer = create_warm_start_transfer
        else:
            effective_warm_start_transfer = None

        return effective_warm_start_transfer

    @staticmethod
    def _finalization_history(
        include_full_history: bool, backend_full_history: Any, summary_fields: list[str]
    ) -> list[Any] | None:
        if include_full_history and isinstance(backend_full_history, list):
            response_full_history = backend_full_history
        elif include_full_history:
            response_full_history = []
        else:
            response_full_history = None
        if include_full_history and isinstance(backend_full_history, list):
            summary_fields.append("full_history")

        return response_full_history

    @staticmethod
    def _finalization_numbers(
        backend_total_trials: Any,
        backend_successful_trials: Any,
        backend_total_duration: Any,
        backend_cost_savings: Any,
        completed_trials: int,
        summary_fields: list[str],
    ) -> tuple[int, int, float, float]:
        def _is_real_number(value: Any) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        response_total_trials = (
            int(cast(int | float, backend_total_trials))
            if _is_real_number(backend_total_trials)
            else completed_trials
        )
        if _is_real_number(backend_total_trials):
            summary_fields.append("total_trials")

        response_successful_trials = (
            int(cast(int | float, backend_successful_trials))
            if _is_real_number(backend_successful_trials)
            else completed_trials
        )
        if _is_real_number(backend_successful_trials):
            summary_fields.append("successful_trials")

        response_total_duration = (
            float(cast(int | float, backend_total_duration))
            if _is_real_number(backend_total_duration)
            else 0.0
        )
        if _is_real_number(backend_total_duration):
            summary_fields.append("total_duration")

        response_cost_savings = (
            float(cast(int | float, backend_cost_savings))
            if _is_real_number(backend_cost_savings)
            else 0.0
        )
        if _is_real_number(backend_cost_savings):
            summary_fields.append("cost_savings")

        return (
            response_total_trials,
            response_successful_trials,
            response_total_duration,
            response_cost_savings,
        )

    def _recover_finalization_mapping(
        self, session_id: str
    ) -> SessionExperimentMapping | None:
        mapping = self.client.session_bridge.get_session_mapping(session_id)
        if mapping is not None:
            return mapping
        with self.client._active_sessions_lock:
            active_session = self.client._active_sessions.get(session_id)
        if active_session is None:
            return mapping
        metadata = dict(getattr(active_session, "metadata", {}) or {})
        experiment_id = metadata.get("experiment_id")
        experiment_run_id = metadata.get("experiment_run_id")
        # Rebuild with nullable ids as soon as EITHER is present --
        # requiring both was the bug (G1 §1, addendum F6). A connected
        # session created via the backend session-create API can
        # legitimately have BOTH ids None (mode "session_api" or
        # "hybrid" is the backend-created marker) -- requiring a
        # truthy id in that case was a second instance of the same
        # bug (G1 §1, addendum F10): it dropped a session the backend
        # actually created, making zero finalize calls for it. A
        # session with neither an id NOR a connected-session mode is
        # unchanged: indistinguishable from stale/bogus active-session
        # metadata (e.g. local-fallback), so recovery still declines.
        if (
            experiment_id
            or experiment_run_id
            or metadata.get("mode") in ("session_api", "hybrid")
        ):
            mapping = self.client.session_bridge.create_session_mapping(
                session_id=session_id,
                experiment_id=str(experiment_id) if experiment_id else None,
                experiment_run_id=(
                    str(experiment_run_id) if experiment_run_id else None
                ),
                function_name=str(
                    getattr(active_session, "function_name", "unknown_function")
                ),
                configuration_space=dict(
                    getattr(active_session, "configuration_space", {}) or {}
                ),
                objectives=list(getattr(active_session, "objectives", []) or []),
            )
            logger.info(
                "Recovered session mapping for %s from active session metadata",
                session_id,
            )

        return mapping

    async def _finalize_session_via_api(
        self,
        session_id: str,
        experiment_run_id: str | None,
        certified_selection: dict[str, Any] | None = None,
        session_aggregation: dict[str, Any] | None = None,
        optimization_outcome: OptimizationOutcome | None = None,
        stop_reason: str | None = None,
    ) -> dict[str, Any] | None:
        """Call backend session finalization endpoint.

        Args:
            session_id: Session ID to finalize
            experiment_run_id: Associated experiment run ID
            certified_selection: Client-attested certified-selection report.
            session_aggregation: Content-free session-level rollup payload
                (Traigent#1720/#1724, g2:agg-summary).

        Returns:
            Parsed backend response payload (may be ``{}`` if the backend
            returned 2xx with an empty body) when finalization succeeded;
            ``None`` when the endpoint was unavailable, returned a non-auth
            non-2xx status, or failed at the transport level. Ownership (403)
            and auth (401) failures raise ``CloudServiceError`` instead. Per the tracked fix, callers use this
            return shape to distinguish "backend gave us a summary" from
            "backend just accepted the finalize call with no payload".
        """
        if not AIOHTTP_AVAILABLE:
            logger.debug("aiohttp not available, skipping API finalization")
            return None
        self._raise_if_backend_egress_disabled("finalize session")

        try:
            # Prepare headers with API key
            headers = await self.client.auth_manager.augment_headers(
                {"Content-Type": "application/json"}
            )

            connector = None

            async with gate_session(
                aiohttp.ClientSession(
                    connector=connector,
                    trust_env=True,
                ),
                origins=client_origins(self.client),
            ) as session:
                mark_explicit(session, oo_egress.explicit_of(self.client))
                api_base = (
                    self.client.backend_config.api_base_url
                    or BackendConfig.get_backend_api_url()
                )
                url = f"{api_base}/sessions/{session_id}/finalize"

                finalize_body = SessionOperations._finalization_body(
                    experiment_run_id,
                    certified_selection,
                    session_aggregation,
                    optimization_outcome,
                    stop_reason,
                )
                finalize_body = oo_egress.project_for_send(
                    oo_egress.PHASE_FINALIZE,
                    finalize_body,
                    explicit=oo_egress.policy_of(self.client, headers, url),
                )
                if is_backend_offline():
                    return None
                async with session.post(
                    url,
                    json=finalize_body,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as response:
                    return await self._read_finalize_response(session_id, response)
        except CloudServiceError:
            # Ownership (403) / auth (401) failures must reach the caller's
            # explicit rethrow; they are not "endpoint unavailable" (#2510).
            raise
        except EndpointNotConfiguredError:
            # Strict self-hosted mode: fail closed, never degrade silently.
            raise
        except Exception as e:  # silent-ok: transport-level failure or non-auth HTTP status means the finalize endpoint is unavailable; None is the documented fallback signal, caller logs it and backend auto-finalizes (#890)
            # Class name only: the exception text can echo server/client content.
            logger.debug("Error calling backend finalization API: %s", type(e).__name__)
            return None

    async def _read_finalize_response(
        self, session_id: str, response: Any
    ) -> dict[str, Any] | None:
        """Interpret the finalize response; raise on ownership or auth failure."""
        if response.status in [200, 201]:
            logger.info(
                f"✅ Finalized session {session_id} via backend API"
            )  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
            try:
                payload = await response.json()
                if not isinstance(payload, dict):
                    logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                        "Backend finalize returned non-dict body: %r",
                        type(payload).__name__,
                    )
                    return {}
                return payload
            except Exception:
                # Backend returned 2xx but body wasn't JSON or
                # was empty — finalize succeeded but no summary
                # payload to preserve.
                return {}
        elif response.status == 403:
            error_text = await response.text()
            self._raise_ownership_error(
                session_id,
                "Finalizing session via backend API",
                response.status,
                error_text,
            )
            raise AssertionError("unreachable")  # _raise_ownership_error never returns
        elif response.status == 422 and (
            SessionCreationFailureDetail.from_http_response(
                422, await response.text()
            ).is_project_context_required
        ):
            # Closed refusal: surface it, never degrade to None.
            raise CloudServiceError(
                PROJECT_CONTEXT_REQUIRED_MESSAGE
            )  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
        elif response.status == 401:
            # Auth failure is never "endpoint unavailable": fail closed.
            raise CloudServiceError(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                f"Finalizing session '{session_id}' via backend API "
                "failed: HTTP 401 Unauthorized. Re-authenticate and retry."
            )
        else:
            error_text = await response.text()
            logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                f"Backend finalization endpoint returned {safe_http_error_summary(response.status, error_text)}"
            )
            return None

    def _with_project(self, headers: dict[str, str]) -> dict[str, str]:
        """Copy backend request headers and add ``X-Project-Id`` (backend only)."""
        merged = dict(headers)
        project_id = getattr(self.client, "project_id", None)
        apply_project_header(
            merged, project_id if isinstance(project_id, str) else None
        )
        return merged

    @staticmethod
    def _finalization_body(
        experiment_run_id: str | None,
        certified_selection: dict[str, Any] | None,
        session_aggregation: dict[str, Any] | None,
        optimization_outcome: OptimizationOutcome | None = None,
        stop_reason: str | None = None,
    ) -> dict[str, Any]:
        SessionOperations._validate_optimization_outcome(optimization_outcome)
        SessionOperations._validate_stop_reason(stop_reason)
        finalize_body: dict[str, Any] = {
            "reason": "sdk_explicit_finalization",
        }
        if experiment_run_id is not None:
            finalize_body["experiment_run_id"] = experiment_run_id
        if optimization_outcome is not None:
            # #2853: top-level key (the backend reads it from the body root).
            # An older backend ignores the unknown key and keeps its
            # COMPLETED behaviour, so deploy the Backend first.
            finalize_body["optimization_outcome"] = optimization_outcome
        # #2508: ``stop_reason`` is deliberately NOT put on the wire yet; the
        # field waits for the TraigentSchema finalize request contract.
        if certified_selection is not None:
            # Phase 8: the client-attested, content-free certified-
            # selection report — TOP-LEVEL key only (the backend
            # rejects metadata-tunneled reports).
            finalize_body["certified_selection"] = certified_selection
        if session_aggregation is not None:
            # Traigent#1720/#1724 (g2:agg-summary): the content-free
            # session-level rollup — TOP-LEVEL key only, mirroring
            # certified_selection immediately above (the backend
            # rejects metadata-tunneled payloads).
            #
            # EGRESS GUARD (Codex round 6): re-sanitize here, at the
            # true wire boundary, so a caller-supplied dict passed to
            # finalize_session(..., session_aggregation=...) that
            # bypassed the builder cannot leak unbounded content. The
            # builder's output is already bounded, so this is a no-op
            # on the normal path. Lazy import avoids an import cycle.
            from traigent.core.backend_session_manager import (
                sanitize_session_aggregation_payload,
            )

            sanitized_aggregation = sanitize_session_aggregation_payload(
                session_aggregation
            )
            if sanitized_aggregation is not None:
                finalize_body["session_aggregation"] = sanitized_aggregation
        return finalize_body

    async def delete_session(self, session_id: str, cascade: bool = True) -> bool:
        """Delete optimization session state and optionally backend data.

        Args:
            session_id: Session ID to delete
            cascade: If True, call the backend delete endpoint with
                ``cascade=true`` before removing the local session mapping. If
                backend offline mode is enabled, only local state is cleaned up.

        Returns:
            True if deletion successful
        """
        self._validate_non_empty_string(session_id, "session_id")
        logger.info(f"Deleting session {session_id} (cascade={cascade})")

        # Remove from active sessions
        with self.client._active_sessions_lock:
            deleted = self.client._active_sessions.pop(session_id, None) is not None

        # Revoke security session
        self.client._revoke_security_session(session_id)

        if cascade:
            backend_deleted = await self._cascade_backend_delete(session_id)
            if backend_deleted is None:
                return False

            mapping = self.client.session_bridge.get_session_mapping(session_id)
            if mapping:
                self.client.session_bridge._session_mappings.pop(session_id, None)
                logger.debug(f"Removed session mapping for {session_id}")

            if backend_deleted:
                return True

        return deleted

    async def _cascade_backend_delete(self, session_id: str) -> bool | None:
        """Delete backend session data; ``None`` means the backend refused it."""
        if is_backend_offline():
            logger.debug(  # no-echo-ok: unchanged statement moved by the Sonar S3776/S1192 refactor; same message and arguments as develop
                "Offline mode enabled — skipping backend deletion for %s",
                session_id,
            )
            return False
        try:
            backend_deleted = await self._delete_session_via_api(session_id)
        except CloudEgressBlockedError:
            if not is_backend_offline():
                raise
            return False
        if not backend_deleted:
            return None
        return backend_deleted

    async def _delete_session_via_api(self, session_id: str) -> bool:
        """Delete a session via the backend session endpoint."""
        if not AIOHTTP_AVAILABLE:
            logger.debug("aiohttp not available, skipping backend deletion")
            return False

        self._raise_if_backend_egress_disabled(_OP_DELETE_SESSION)
        session = await self.client._ensure_session()

        try:
            api_base = (
                self.client.backend_config.api_base_url
                or BackendConfig.get_backend_api_url()
            )
            url = f"{api_base}/sessions/{session_id}"

            self._raise_if_backend_egress_disabled(_OP_DELETE_SESSION)
            headers = self._with_project(
                await self.client.auth_manager.auth.get_headers()
            )
            self._raise_if_backend_egress_disabled(_OP_DELETE_SESSION)
            async with session.delete(
                url,
                params={"cascade": "true"},
                headers=headers,
            ) as response:
                if response.status in {200, 202, 204}:
                    return True
                if response.status == 404:
                    logger.info(
                        "Session %s already absent when attempting cleanup", session_id
                    )
                    return False
                if response.status == 403:
                    error_text = await response.text()
                    self._raise_ownership_error(
                        session_id,
                        "Deleting session via backend API",
                        response.status,
                        error_text,
                    )
                    raise AssertionError(
                        "unreachable"
                    )  # _raise_ownership_error never returns

                error_text = await response.text()
                logger.warning(
                    "Failed to delete session %s: %s",
                    session_id,
                    safe_http_error_summary(response.status, error_text),
                )
                return False

        except aiohttp.ClientError as e:
            await self._reset_client_session("delete_session network error")
            logger.exception(f"Network error deleting session: {e}")
            raise_detached(CloudServiceError(f"Network error: {e}"))

    def finalize_session_sync(
        self,
        session_id: str,
        include_full_history: bool = False,
        certified_selection: dict[str, Any] | None = None,
        session_aggregation: dict[str, Any] | None = None,
        optimization_outcome: OptimizationOutcome | None = None,
        stop_reason: str | None = None,
    ) -> OptimizationFinalizationResponse | None:
        """Synchronous wrapper for finalize_session."""
        self._validate_non_empty_string(session_id, "session_id")
        self._validate_optimization_outcome(optimization_outcome)
        self._validate_stop_reason(stop_reason)

        def _run_in_new_loop() -> OptimizationFinalizationResponse | None:
            """Run the async operation in a fresh event loop on this thread."""
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    _with_loop_local_session(
                        self.client,
                        self.finalize_session(
                            session_id,
                            include_full_history,
                            certified_selection=certified_selection,
                            session_aggregation=session_aggregation,
                            optimization_outcome=optimization_outcome,
                            stop_reason=stop_reason,
                        ),
                    )
                )
            finally:
                new_loop.close()

        try:
            # Check if there's a running event loop
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No running loop, use new one
                loop = None

            if loop:
                # We're in an async context - run in a separate thread to avoid deadlock
                # Cannot use run_coroutine_threadsafe + future.result() from the same
                # thread as the event loop - that causes deadlock
                return run_in_thread_with_timeout(_run_in_new_loop, 60)
            else:
                # No async context, run directly
                return _run_in_new_loop()
        except Exception as e:
            logger.warning(f"Failed to finalize session synchronously: {e}")
            return None

    @staticmethod
    def _validate_optimization_outcome(value: Any) -> None:
        if value is not None and (
            not isinstance(value, str) or value not in _OPTIMIZATION_OUTCOMES
        ):
            raise ValueError(
                "optimization_outcome must be completed, failed, or cancelled"
            )

    @staticmethod
    def _validate_stop_reason(value: Any) -> None:
        if value is not None and (
            not isinstance(value, str) or value not in oo_egress.FINALIZE_STOP_REASONS
        ):
            raise ValueError("stop_reason must be a known StopReason value")

    def delete_session_sync(self, session_id: str, cascade: bool = True) -> bool:
        """Synchronous wrapper for delete_session.

        This method safely handles being called from both sync and async contexts
        by using a ThreadPoolExecutor when a running event loop is detected.
        """
        self._validate_non_empty_string(session_id, "session_id")

        def _run_in_new_loop() -> bool:
            """Run the async operation in a fresh event loop on this thread."""
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    _with_loop_local_session(
                        self.client, self.delete_session(session_id, cascade=cascade)
                    )
                )
            finally:
                new_loop.close()

        try:
            # Check if there's a running event loop
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No running loop, use new one
                loop = None

            if loop:
                # We're in an async context - run in a separate thread to avoid deadlock
                # Cannot use run_coroutine_threadsafe + future.result() from the same
                # thread as the event loop - that causes deadlock
                return run_in_thread_with_timeout(_run_in_new_loop, 60)
            else:
                # No async context, run directly
                return _run_in_new_loop()
        except Exception as e:
            logger.warning(f"Failed to delete session synchronously: {e}")
            return False

    def get_active_sessions(self) -> dict[str, OptimizationSession]:
        """Get all active optimization sessions."""
        with self.client._active_sessions_lock:
            return cast(
                dict[str, OptimizationSession], self.client._active_sessions.copy()
            )

    def get_session_mapping(self, session_id: str) -> SessionExperimentMapping | None:
        """Get session to experiment mapping."""
        return self.client.session_bridge.get_session_mapping(session_id)
