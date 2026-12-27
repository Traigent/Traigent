"""A GuidancePlanProvider backed by the Traigent backend session API.

Owns the GuidancePlan contract end of the wire: it serializes the content-free
``GuidancePlanRequest``, POSTs it to
``/api/v1/projects/{project_id}/sessions/{session_id}/guidance-plan``, and parses
the opaque ``GuidancePlan`` response. Transport + auth are injected (a sync
``post_json`` callable, or an async one via :meth:`from_async_post`) so this stays
testable and does not depend on the backend client's internals.

Fail-closed: a missing/garbled response raises rather than fabricating a plan,
honoring the "require the backend plan" invariant.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from traigent.config.project import read_optional_project_env, require_project_id
from traigent.utils.url_segments import quote_scope_segment

from .models import GuidancePlan, GuidancePlanRequest, GuidanceResultSubmission

# (path, json_body) -> response json
SyncPostJson = Callable[[str, dict[str, Any]], dict[str, Any]]
AsyncPostJson = Callable[[str, dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]]


class BackendGuidanceError(RuntimeError):
    """Raised when the backend does not return a usable GuidancePlan."""


class BackendGuidanceProvider:
    """Fetches opaque GuidancePlans from the backend session API.

    ``project_id`` names the project that owns the session; when it is omitted
    ``TRAIGENT_PROJECT_ID`` is used. Without either, construction raises
    ``ProjectRequiredError``; a project or session id that is not one path
    segment raises ``ValueError``. The
    transport is the caller's, so the project of an API key is not looked up.
    """

    def __init__(
        self,
        session_id: str,
        post_json: SyncPostJson,
        *,
        project_id: str | None = None,
    ) -> None:
        if not session_id:
            raise BackendGuidanceError("session_id is required")
        if project_id is None:
            project_id = read_optional_project_env()
        project = require_project_id(project_id, purpose="A guidance request")
        self._session_path = (
            f"/api/v1/projects/{quote_scope_segment(project, field='project_id')}"
            f"/sessions/{quote_scope_segment(session_id, field='session_id')}"
        )
        self._post_json = post_json

    @property
    def _plan_path(self) -> str:
        return f"{self._session_path}/guidance-plan"

    @property
    def _results_path(self) -> str:
        return f"{self._session_path}/guidance-results"

    def get_guidance_plan(self, request: GuidancePlanRequest) -> GuidancePlan:
        response = self._post_json(self._plan_path, request.to_dict())
        if not isinstance(response, dict) or "plan_id" not in response:
            raise BackendGuidanceError(
                "backend did not return a GuidancePlan; refusing to fabricate guidance"
            )
        try:
            return GuidancePlan.from_dict(response)
        except (KeyError, ValueError, TypeError) as exc:
            raise BackendGuidanceError(
                f"malformed GuidancePlan from backend: {exc}"
            ) from exc

    def submit_guidance_results(self, submission: GuidanceResultSubmission) -> None:
        """Best-effort, content-free report of what was generated (optional)."""
        self._post_json(self._results_path, submission.to_dict())

    @classmethod
    def from_async_post(
        cls,
        session_id: str,
        async_post: AsyncPostJson,
        *,
        project_id: str | None = None,
    ) -> BackendGuidanceProvider:
        """Bridge an async POST (e.g. from the async backend client) to the sync loop.

        Uses a worker thread when an event loop is already running, mirroring the
        ``optimize_sync`` pattern.
        """

        def sync_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
            import asyncio
            import concurrent.futures

            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None

            if running is not None and running.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    return executor.submit(asyncio.run, async_post(path, body)).result()
            return asyncio.run(async_post(path, body))

        return cls(session_id, sync_post, project_id=project_id)


__all__ = ["BackendGuidanceProvider", "BackendGuidanceError"]
