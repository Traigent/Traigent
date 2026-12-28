"""Client for triggering example scoring and retrieving redacted example insights.

This module provides async-first methods to:
- Trigger scoring computation (async job) and poll job status
- Retrieve privacy-bounded scoring metadata and coarse "examples to review"
  projections, including opaque example refs plus enum-only review metadata

Proprietary tuning signals and raw signal values are NOT returned to clients.
The backend redacts them and only exposes bounded metadata such as review
priority, difficulty bucket, suspicious flags, and recommended action. Signal-
driven guidance is delivered via the GuidancePlan API.

Usage:
    >>> from traigent.analytics import ExampleInsightsClient
    >>>
    >>> # Initialize client (requires backend authentication)
    >>> # backend_url is the backend origin (no path). The project comes from
    >>> # project_id, the TRAIGENT_PROJECT_ID environment variable or the API key.
    >>> client = ExampleInsightsClient(
    ...     backend_url="https://portal.traigent.ai", project_id="my-project"
    ... )
    >>>
    >>> # Trigger scoring computation (async job)
    >>> job_result = await client.compute_scores(experiment_run_id="run_123")
    >>> print(f"Job ID: {job_result['job_id']}")
    >>>
    >>> # Poll for completion (use asyncio.timeout for custom deadline)
    >>> async with asyncio.timeout(60):
    ...     scored = await client.get_example_scores(experiment_run_id="run_123")
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, cast
from urllib import request
from urllib.parse import urlsplit

from traigent.cloud.auth import _build_api_key_auth_headers
from traigent.cloud.key_project import (
    PROJECT_REQUIRED_MESSAGE,
    require_key_project,
)
from traigent.cloud.url_security import open_no_redirect, validate_cloud_base_url
from traigent.config.backend_config import DEFAULT_LOCAL_URL
from traigent.config.project import read_optional_project_env
from traigent.labels.transport_gate import gate_session
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.bounded_read import (
    capped_httpx_event_hooks,
    json_from_response,
)
from traigent.utils.env_config import is_mock_llm, raise_if_backend_offline
from traigent.utils.exceptions import ProjectRequiredError
from traigent.utils.logging import get_logger
from traigent.utils.url_segments import quote_path_segment, quote_scope_segment

logger = get_logger(__name__)

try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore

_SCORES_PAGE_SIZE = 1000

# The ``error`` values of a 404 that means "ask again later".
_NOT_COMPUTED_ERRORS = frozenset(
    {"Scores not yet computed", "Quality scores not yet computed"}
)


def _is_not_computed_yet(response: httpx.Response) -> bool:
    """True for the 404 that says the result has not been computed yet."""
    if response.status_code != 404:
        return False
    try:
        body = json_from_response(response)
    except ValueError:  # silent-ok: not the "not computed" body; the caller raises
        return False
    error = body.get("error") if isinstance(body, dict) else None
    return isinstance(error, str) and error in _NOT_COMPUTED_ERRORS


def _score_page(data: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], int]:
    """Return one page of scores and the total the backend reports."""
    scores = data.get("scores")
    if not isinstance(scores, dict):
        raise ValueError("Unexpected response from the backend: no scores object")
    count = data.get("count")
    if not isinstance(count, int) or isinstance(count, bool):
        raise ValueError("Unexpected response from the backend: no score count")
    return scores, count


def _unwrap_data(payload: Any) -> dict[str, Any]:
    """Return the ``data`` object of the backend's ``{success, data}`` response."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise ValueError("Unexpected response from the backend: no data object")
    return data


class ExampleInsightsClient:
    """Client for retrieving privacy-bounded example-level insights.

    Thread Safety: Safe for concurrent use (httpx.AsyncClient is thread-safe).
    """

    def __init__(
        self,
        backend_url: str = DEFAULT_LOCAL_URL,
        api_key: str | None = None,
        timeout: float = 30.0,
        project_id: str | None = None,
    ):
        """Initialize ExampleInsightsClient.

        Args:
            backend_url: Backend origin, e.g. ``https://portal.traigent.ai``
                (no path; the client adds ``/api/v1/...`` itself)
            api_key: API key for authentication (None uses env var TRAIGENT_API_KEY)
            timeout: Default timeout for HTTP requests in seconds
            project_id: Project that owns the runs (None uses env var
                TRAIGENT_PROJECT_ID, else the project of the API key). Every
                request needs one.

        Raises:
            ImportError: If httpx is not installed
            ValueError: If backend_url carries a path
        """
        if not HTTPX_AVAILABLE:
            raise ImportError(
                "httpx is required for ExampleInsightsClient. "
                "Install with: pip install traigent[analytics]"
            )

        backend_url = backend_url.rstrip("/")
        self.backend_url = validate_cloud_base_url(
            backend_url, purpose="analytics request"
        )
        if urlsplit(self.backend_url).path.strip("/"):
            raise ValueError("backend_url must be the backend origin, without a path")
        self.timeout = timeout
        self.project_id = (
            project_id if project_id is not None else read_optional_project_env()
        )

        # Import here to avoid circular dependency
        from traigent.config.backend_config import get_no_credentials_hint
        from traigent.utils.env_config import get_api_key

        self.api_key = api_key or get_api_key("traigent")
        if not self.api_key:
            logger.warning(
                "No API key found for ExampleInsightsClient. %s",
                get_no_credentials_hint(),
            )

        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client.

        Returns:
            Configured httpx.AsyncClient instance
        """
        # Every request method funnels through here, so this is the single
        # chokepoint that fails closed when offline mode is enabled (#1068).
        raise_if_backend_offline("ExampleInsightsClient request")
        if self._client is None:
            headers: dict[str, str] = {}
            if self.api_key:
                headers.update(_build_api_key_auth_headers(self.api_key))

            self._client = gate_session(
                httpx.AsyncClient(
                    base_url=self.backend_url,
                    headers=headers,
                    timeout=self.timeout,
                    follow_redirects=False,
                    event_hooks=capped_httpx_event_hooks(),
                )
            )

        return self._client

    async def _scoring_path(self, tail: str) -> str:
        """Project-scoped example-scoring path.

        Before any scoring request, raises ``ProjectRequiredError`` when there is
        no project and ``ValueError`` when the id is not one path segment.
        """
        if self.project_id is None:
            project = await asyncio.to_thread(self._key_project_id)
        else:
            project = self.project_id.strip()
        if not project:
            raise ProjectRequiredError(  # no-echo-ok: fixed constant
                PROJECT_REQUIRED_MESSAGE
            )
        return (
            f"/api/v1/projects/{quote_scope_segment(project, field='project_id')}"
            f"/example-scoring/{tail}"
        )

    def _key_project_id(self) -> str:
        """The project of the API key, when none is configured.

        Nothing is asked without a key, or in offline, mock or optimization-only
        mode.
        """
        raise_if_backend_offline("ExampleInsightsClient request")
        headers = _build_api_key_auth_headers(self.api_key)
        if (
            not headers
            or is_mock_llm()
            or oo_egress.is_active(
                oo_egress.Policy(
                    None, oo_egress.credential_scope(self.backend_url, headers)
                )
            )
        ):
            raise ProjectRequiredError(  # no-echo-ok: fixed constant
                PROJECT_REQUIRED_MESSAGE
            )
        return require_key_project(self.backend_url, headers, self._open_request)

    def _open_request(self, http_request: request.Request) -> Any:
        return open_no_redirect(  # nosec B310 - no-redirect opener, configured origin
            http_request, timeout=self.timeout
        )

    async def close(self) -> None:
        """Close HTTP client and release resources."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> ExampleInsightsClient:
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.close()

    async def _poll_endpoint(
        self,
        path: str,
        error_label: str,
        poll_interval: float,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Poll a GET endpoint until the result is ready or timeout is reached.

        A 202 (still being computed) and a 404 that says the result is not yet
        computed mean "not ready". Any other 404 is raised at once.

        Args:
            path: API path to poll
            error_label: Human-readable label for timeout error messages
            poll_interval: Seconds between attempts
            params: Optional query parameters

        Returns:
            The response's ``data`` object

        Raises:
            httpx.HTTPStatusError: For any other HTTP error
            TimeoutError: If still not ready after ``self.timeout``
            ValueError: If a ready response has no ``data`` object
        """
        client = self._get_client()
        timeout = self.timeout
        start_time = time.monotonic()

        while True:
            try:
                response = await client.get(path, params=params or {})
                response.raise_for_status()
                if response.status_code != 202:
                    return _unwrap_data(json_from_response(response))
            except httpx.HTTPStatusError as e:
                if not _is_not_computed_yet(e.response):
                    raise
            elapsed = time.monotonic() - start_time
            if elapsed >= timeout:
                raise TimeoutError(  # no-echo-ok: fixed label and own timeout
                    f"{error_label} not ready after {timeout}s. "
                    f"Check job status or increase timeout."
                )
            logger.debug(  # no-echo-ok: fixed label and own timings
                "%s not ready, polling again in %.1fs (elapsed: %.1fs/%ds)",
                error_label,
                poll_interval,
                elapsed,
                timeout,
            )
            await asyncio.sleep(poll_interval)

    async def compute_scores(
        self,
        experiment_run_id: str,
    ) -> dict[str, Any]:
        """Trigger async scoring computation for an experiment run.

        Returns immediately with job information. Use get_job_status() or
        get_example_scores() with timeout to wait for completion.

        Args:
            experiment_run_id: Experiment run ID to compute scores for

        Returns:
            Dict with keys:
            - status: "accepted"
            - job_id: Job identifier for polling
            - poll_url: URL to check job status

        Raises:
            httpx.HTTPError: If request fails
        """
        client = self._get_client()

        response = await client.post(
            await self._scoring_path(
                f"{quote_path_segment(experiment_run_id, field='experiment_run_id')}/compute"
            ),
            json={},
        )
        response.raise_for_status()

        return cast(dict[str, Any], json_from_response(response))

    async def get_example_scores(
        self,
        experiment_run_id: str,
        example_ids: list[str] | None = None,
        poll_interval: float = 2.0,
    ) -> dict[str, dict[str, Any]]:
        """Retrieve all computed example scores, reading them page by page.

        If scores are not yet computed, this will wait (polling) until they are
        ready or ``self.timeout`` is reached.  Callers needing a custom timeout
        should use ``asyncio.timeout()`` around the call.

        Args:
            experiment_run_id: Experiment run ID to get scores for
            example_ids: Optional list of example IDs to filter (None = all)
            poll_interval: Time between polling attempts in seconds

        Returns:
            Dict mapping example_id -> non-signal scoring metadata with keys:
            - example_id: Stable example identifier
            - sample_count: Number of trials contributing to the score
            - algorithm_version: Scoring algorithm version
            - scored: True when scoring has been computed for the example

            Proprietary tuning signals are NOT returned; use the GuidancePlan API
            for signal-driven guidance.

        Raises:
            httpx.HTTPError: If request fails
            TimeoutError: If scores not ready within timeout
            ValueError: If a response lacks the scores or their count

        Waiting applies to the first page only; an error on a later page is
        raised at once.
        """
        params: dict[str, Any] = {}
        if example_ids:
            # The backend reads one comma-separated value.
            params["example_ids"] = ",".join(example_ids)

        path = await self._scoring_path(
            f"{quote_path_segment(experiment_run_id, field='experiment_run_id')}/scores"
        )
        params["limit"] = _SCORES_PAGE_SIZE
        data = await self._poll_endpoint(
            path, "Scores", poll_interval, params={**params, "offset": 0}
        )
        page, count = _score_page(data)
        scores = dict(page)
        received = len(page)
        while page and received < count:
            response = await self._get_client().get(
                path, params={**params, "offset": received}
            )
            response.raise_for_status()
            page, count = _score_page(_unwrap_data(json_from_response(response)))
            scores.update(page)
            received += len(page)
        return scores

    async def get_dataset_quality(
        self,
        experiment_run_id: str,
        poll_interval: float = 2.0,
    ) -> dict[str, Any]:
        """Retrieve dataset-level quality metrics.

        If quality metrics are not yet computed, this will wait (polling) until
        they are ready or ``self.timeout`` is reached.  Callers needing a custom
        timeout should use ``asyncio.timeout()`` around the call.

        Args:
            experiment_run_id: Experiment run ID to get quality for
            poll_interval: Time between polling attempts in seconds

        Returns:
            Dict with non-signal dataset scoring metadata:
            - experiment_run_id: The experiment run
            - algorithm_version: Scoring algorithm version
            - scored: True when dataset scoring has been computed

            Proprietary dataset quality signals (overall quality, coverage,
            diversity, efficiency, top-K rankings, distributions, and
            recommendations) are NOT returned to clients.

        Raises:
            httpx.HTTPError: If request fails
            TimeoutError: If metrics not ready within timeout
        """
        return await self._poll_endpoint(
            await self._scoring_path(
                f"{quote_path_segment(experiment_run_id, field='experiment_run_id')}/dataset-quality"
            ),
            "Quality metrics",
            poll_interval,
        )

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Get status of a scoring computation job.

        Args:
            job_id: Job identifier from compute_scores() response

        Returns:
            Dict with keys:
            - status: "pending" | "running" | "completed" | "failed"
            - result: Computation result (if completed)
            - error: Error message (if failed)

        Raises:
            httpx.HTTPError: If request fails
            ValueError: If the response has no ``data`` object
        """
        client = self._get_client()

        response = await client.get(
            await self._scoring_path(
                f"jobs/{quote_path_segment(job_id, field='job_id')}"
            )
        )
        response.raise_for_status()

        return _unwrap_data(json_from_response(response))
