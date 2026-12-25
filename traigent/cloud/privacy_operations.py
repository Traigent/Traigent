"""Privacy-first optimization operations for Traigent Cloud Client.

This module handles privacy-preserving optimization operations where data
remains local and only metrics are transmitted to the backend session API.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability FUNC-CLOUD-HYBRID REQ-CLOUD-009 SYNC-CloudHybrid

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from traigent.cloud._detached_raise import raise_detached
from traigent.cloud.client import (
    CloudRemoteExecutionUnavailableError,
    CloudServiceError,
)
from traigent.cloud.models import (
    NextTrialRequest,
    OptimizationSession,
    OptimizationSessionStatus,
    SessionCreationRequest,
    TrialResultSubmission,
    TrialSuggestion,
)
from traigent.cloud.trial_operations import TrialOperations
from traigent.utils.artifact_fingerprints import build_dataset_only_fingerprint_payload
from traigent.utils.env_config import is_backend_offline
from traigent.utils.logging import get_logger

if TYPE_CHECKING:
    from traigent.cloud.backend_client import BackendIntegratedClient

logger = get_logger(__name__)


class PrivacyOperations:
    """Handles privacy-first optimization operations."""

    def __init__(self, client: "BackendIntegratedClient"):
        """Initialize privacy operations handler.

        Args:
            client: Parent BackendIntegratedClient instance
        """
        self.client = client

    def _store_active_session(
        self, session_id: str, session: OptimizationSession
    ) -> None:
        with self.client._active_sessions_lock:
            if len(self.client._active_sessions) >= self.client._max_active_sessions:
                # Find and remove the oldest completed session
                oldest_session_id = None
                oldest_time: datetime = datetime.max

                for sid, sess in list(self.client._active_sessions.items()):
                    if sess.status in [
                        OptimizationSessionStatus.COMPLETED,
                        OptimizationSessionStatus.FAILED,
                    ]:
                        if sess.created_at < oldest_time:
                            oldest_time = sess.created_at
                            oldest_session_id = sid

                # If no completed sessions, remove the oldest active one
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

            self.client._active_sessions[session_id] = session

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
        """Create a backend-tracked session for local/hybrid optimization.

        Hybrid mode executes trials locally and uses the backend session API
        for portal-visible tracking. It does not create a remote cloud
        execution session.

        Args:
            function_name: Name of function being optimized
            configuration_space: Parameter search space
            objectives: Optimization objectives
            dataset_metadata: Dataset metadata (no actual data)
            max_trials: Maximum optimization trials
            user_id: Optional user identifier
            dataset: Optional materialized dataset (a ``Dataset`` instance, a
                list of examples, or a mapping with an ``examples`` list).
                Never sent over the wire -- only its content-addressed
                sha256 fingerprint is (see
                ``traigent.utils.artifact_fingerprints``). Datasets are
                deliberately never uploaded on this path; the fingerprint
                remains valuable PROVENANCE (did the content drift?) but is
                NOT dataset identity -- see ``dataset_id`` below. Pass
                ``None`` (the default) when no materialized dataset is
                available -- an absent fingerprint stays absent, it is never
                invented from ``dataset_metadata`` alone. A bare
                generator/iterator is treated as unmaterialized and is never
                consumed here; pass a list or a ``Dataset`` to get a
                fingerprint.
            dataset_id: Optional DECLARED, stable dataset identity for portal
                grouping (agent x dataset). Unlike the content fingerprint,
                this must stay the same across content edits -- exactly like
                an agent's identity does not change when its code changes.
                When omitted, a label-derived default is used if available
                (``dataset_metadata["name"]`` or the ``evaluation_set``
                metadata key); when neither is available no identity is sent
                at all -- absence stays absence, nothing is invented from
                example content.

        Returns:
            Tuple of (session_id, experiment_id, experiment_run_id)
        """
        # Input validation
        if not function_name or not isinstance(function_name, str):
            raise ValueError("function_name must be a non-empty string")
        if not configuration_space or not isinstance(configuration_space, dict):
            raise ValueError("configuration_space must be a non-empty dictionary")
        if not objectives or not isinstance(objectives, list):
            raise ValueError("objectives must be a non-empty list")
        if max_trials < 1 or max_trials > 10000:
            raise ValueError("max_trials must be between 1 and 10000")

        # Sanitize function name to prevent injection
        function_name = function_name[:100].replace("\n", " ").replace("\r", " ")

        # Check rate limit
        await self.client._check_rate_limit()

        logger.info(f"Creating privacy-first optimization session for {function_name}")

        # Dataset identity for portal grouping is the DECLARED `dataset_id`; the
        # fingerprint below is provenance only. The content fingerprint
        # alone (never the name/label) -- and only when the caller actually
        # handed us materialized content. Missing stays missing: never
        # invent a fingerprint from dataset_metadata, and never drain a
        # single-use iterator to get one.
        artifact_fingerprints: dict[str, str | None] | None = None
        fingerprint_meta: dict[str, Any] | None = None
        fingerprint_payload = build_dataset_only_fingerprint_payload(dataset)
        if fingerprint_payload is not None:
            artifact_fingerprints = fingerprint_payload["artifact_fingerprints"]
            fingerprint_meta = fingerprint_payload["fingerprint_meta"]

        try:
            session_request = SessionCreationRequest(
                function_name=function_name,
                configuration_space=configuration_space,
                objectives=objectives,
                dataset_metadata=dataset_metadata,
                max_trials=max_trials,
                user_id=user_id,
                billing_tier="privacy",  # Special tier for privacy mode
                artifact_fingerprints=artifact_fingerprints,
                fingerprint_meta=fingerprint_meta,
                dataset_id=dataset_id,
            )

            # Always use session endpoints for tracking
            logger.info("🔄 Creating session via Traigent session endpoints...")
            (
                session_id,
                experiment_id,
                experiment_run_id,
            ) = await self.client._create_traigent_session_via_api(session_request)
            logger.info(
                f"✅ Successfully created session via session endpoints: {session_id}"
            )

            # Create session mapping
            self.client.session_bridge.create_session_mapping(
                session_id=session_id,
                experiment_id=experiment_id,
                experiment_run_id=experiment_run_id,
                function_name=function_name,
                configuration_space=configuration_space,
                objectives=objectives,
            )

            # Register session with security manager and issue validation token
            self.client._register_security_session(
                session_id,
                user_id,
                {
                    "function_name": function_name,
                    "objectives": objectives,
                    "experiment_id": experiment_id,
                    "experiment_run_id": experiment_run_id,
                },
            )

            # Store active session
            session = OptimizationSession(
                session_id=session_id,
                function_name=function_name,
                configuration_space=configuration_space,
                objectives=objectives,
                max_trials=max_trials,
                status=OptimizationSessionStatus.ACTIVE,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
                optimization_strategy={"mode": "local_execution"},
            )

            PrivacyOperations._store_active_session(self, session_id, session)

            logger.info(
                f"Created privacy session: {session_id} -> {experiment_id}/{experiment_run_id}"
            )
            return session_id, experiment_id, experiment_run_id

        except Exception as e:
            logger.exception(f"Failed to create privacy optimization session: {e}")
            raise_detached(CloudServiceError(f"Failed to create session: {e}"))

    async def get_next_privacy_trial(
        self,
        session_id: str,
        previous_results: list[TrialResultSubmission] | None = None,
    ) -> TrialSuggestion | None:
        """Get next trial suggestion for privacy-first optimization.

        Args:
            session_id: Session ID
            previous_results: Previous trial results (metrics only, no data)

        Returns:
            A :class:`TrialSuggestion` when the backend returned one; ``None``
            when the backend explicitly returned no suggestion (e.g. the
            optimization is complete or no more trials are needed) **or** when
            an unexpected internal error occurred (logged and swallowed).

        Raises:
            CloudRemoteExecutionUnavailableError: When the cloud remote
                suggestion service is not implemented yet for this
                deployment. Callers MUST distinguish this from a ``None``
                return — capability unavailability is a structurally
                different state from "no suggestion available" and should
                route to a local optimizer or surface to the user. See
                the tracked fix.
            CloudServiceError: For other typed backend failures (auth,
                transient remote errors). Callers should treat these as
                non-final and may retry or fail loud, but MUST NOT treat
                them as optimization completion.
        """
        logger.debug(f"Getting next trial for privacy session {session_id}")

        try:
            # Remote suggestions are intentionally disabled until cloud
            # execution is implemented. Local/hybrid optimization should use
            # the SDK's local optimizer for suggestions.
            request = NextTrialRequest(
                session_id=session_id, previous_results=previous_results
            )

            response = await self.client._get_cloud_trial_suggestion(request)

            if response.suggestion:
                # Backend handles configuration run creation internally
                # Just track the trial mapping for our records
                mapping = self.client.session_bridge.get_session_mapping(session_id)
                if mapping:
                    self.client.session_bridge.add_trial_mapping(
                        session_id,
                        response.suggestion.trial_id,
                        response.suggestion.trial_id,  # Trial ID is the config run ID
                    )

                # Touch the session's updated_at so progress UIs reflect activity,
                # but do NOT increment completed_trials — a suggestion is not a
                # completion. The completion count advances in
                # submit_privacy_trial_results when the result is accepted.
                #  for the reasoning (overcount on abandoned /
                # failed-before-result suggestions distorted progress, billing,
                # and stop conditions).
                with self.client._active_sessions_lock:
                    session = self.client._active_sessions.get(session_id)
                    if session:
                        session.updated_at = datetime.now(UTC)

            return response.suggestion

        except CloudRemoteExecutionUnavailableError:
            # This subclass would also propagate through CloudServiceError below;
            # keep the explicit arm so the public capability-gap contract is
            # visible to readers and grep-able in tests. Remote suggestion
            # capability is intentionally not implemented yet.
            # This is structurally different from "no more trials" or a
            # transient backend failure — callers MUST be able to tell them
            # apart so they can route to a local optimizer instead of
            # silently treating optimization as complete. Re-raise the typed
            # exception so the public boundary surfaces the capability gap.
            #
            raise
        except CloudServiceError:
            # Other typed cloud failures (auth, transient remote errors) are
            # already documented public exceptions; re-raise them too so
            # callers can distinguish them from `None == optimization complete`.
            raise
        except Exception as e:
            # Genuinely unexpected error: log and return None as the legacy
            # "no suggestion" sentinel. Anything that should be visible at
            # the public boundary should have a typed CloudServiceError
            # subclass and propagate via the branches above.
            logger.exception(f"Failed to get next trial for session {session_id}: {e}")
            return None

    @staticmethod
    def _valid_privacy_trial_inputs(
        session_id: Any,
        trial_id: Any,
        config: Any,
        metrics: Any,
        duration: Any,
    ) -> bool:
        """Validate trial submission inputs, logging the first problem found."""
        if not session_id or not isinstance(session_id, str):
            logger.error("Invalid session_id provided")
            return False
        if not trial_id or not isinstance(trial_id, str):
            logger.error("Invalid trial_id provided")
            return False
        if not isinstance(config, dict):
            logger.error("Config must be a dictionary")
            return False
        if not isinstance(metrics, dict):
            logger.error("Metrics must be a dictionary")
            return False
        if not isinstance(duration, (int, float)) or duration < 0:
            logger.error("Duration must be a non-negative number")
            return False
        return True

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

        Args:
            session_id: Session ID
            trial_id: Trial ID
            config: Configuration that was tested
            metrics: Evaluation metrics (no sensitive data)
            duration: Trial execution duration
            error_message: Optional error message

        Returns:
            True if submission successful
        """
        # Input validation
        if not self._valid_privacy_trial_inputs(
            session_id, trial_id, config, metrics, duration
        ):
            return False

        # Validate session exists and has valid token
        with self.client._active_sessions_lock:
            session_exists = session_id in self.client._active_sessions

        if not session_exists:
            logger.warning(f"Session {session_id} not found in active sessions")
            # Don't fail, but log for debugging

        # Check rate limit
        try:
            await self.client._check_rate_limit()
        except CloudServiceError as e:
            logger.warning(f"Rate limit exceeded: {e}")
            return False

        logger.debug(f"Submitting privacy trial results: {session_id}/{trial_id}")

        try:
            redacted_config = TrialOperations._redact_privacy_config(config)

            # Submit via session endpoint only - no fallback to config run endpoint
            session_submitted = await self.client._submit_trial_result_via_session(
                session_id,
                trial_id,
                redacted_config,  # Preserve tuned keys; redact privacy-mode values.
                metrics,
                "COMPLETED" if not error_message else "FAILED",
                error_message,
                # The measured trial duration (seconds) rides in metadata so
                # the results POST carries it top-level (#3238).
                metadata={"duration": duration},
            )

            if session_submitted is None and is_backend_offline():
                return False
            if not session_submitted:
                logger.error(
                    f"Failed to submit trial results for session {session_id}, trial {trial_id}"
                )
                return False

            # Advance the completion counter exactly once, on result acceptance.
            # Moved here from get_next_privacy_trial per the tracked fix.
            with self.client._active_sessions_lock:
                session = self.client._active_sessions.get(session_id)
                if session:
                    session.completed_trials += 1
                    session.updated_at = datetime.now(UTC)
                else:
                    logger.warning(
                        "Session %s accepted by backend but not found locally; "
                        "completed_trials not incremented",
                        session_id,
                    )

            return True

        except Exception as e:
            logger.exception(f"Failed to submit trial results: {e}")
            return False
