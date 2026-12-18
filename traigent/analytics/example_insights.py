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
    >>> client = ExampleInsightsClient(backend_url="https://portal.traigent.ai")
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

from traigent.cloud.auth import _build_api_key_auth_headers
from traigent.cloud.url_security import validate_cloud_base_url
from traigent.config.backend_config import DEFAULT_LOCAL_URL
from traigent.labels.transport_gate import gate_session
from traigent.utils.logging import get_logger
from traigent.utils.url_segments import quote_path_segment

logger = get_logger(__name__)

try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore


class ExampleInsightsClient:
    """Client for retrieving privacy-bounded example-level insights.

    Thread Safety: Safe for concurrent use (httpx.AsyncClient is thread-safe).
    """

    def __init__(
        self,
        backend_url: str = DEFAULT_LOCAL_URL,
        api_key: str | None = None,
        timeout: float = 30.0,
    ):
        """Initialize ExampleInsightsClient.

        Args:
            backend_url: Backend API base URL
            api_key: API key for authentication (None uses env var TRAIGENT_API_KEY)
            timeout: Default timeout for HTTP requests in seconds

        Raises:
            ImportError: If httpx is not installed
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
        self.timeout = timeout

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
        from traigent.utils.env_config import raise_if_backend_offline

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
                )
            )

        return self._client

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
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Poll an endpoint until it returns 200 or timeout is reached.

        Args:
            path: API path to poll
            error_label: Human-readable label for timeout error messages
            poll_interval: Seconds between attempts
            json_body: When given, the endpoint is read with POST and this JSON body
                (used where the request carries customer-chosen text that must stay out
                of the URL); otherwise it is read with GET

        Returns:
            Parsed JSON response

        Raises:
            httpx.HTTPStatusError: For non-404 HTTP errors
            TimeoutError: If endpoint still returns 404 after ``self.timeout``
        """
        client = self._get_client()
        timeout = self.timeout
        start_time = time.monotonic()

        while True:
            try:
                if json_body is None:
                    response = await client.get(path)
                else:
                    response = await client.post(path, json=json_body)
                response.raise_for_status()
                return cast(dict[str, Any], response.json())
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 404:
                    raise
                elapsed = time.monotonic() - start_time
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"{error_label} not ready after {timeout}s. "
                        f"Check job status or increase timeout."
                    ) from e
                logger.debug(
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

        Returns immediately with job information. Poll /jobs/{job_id} or use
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
            f"/analytics/example-scoring/{quote_path_segment(experiment_run_id, field='experiment_run_id')}/compute",
            json={},
        )
        response.raise_for_status()

        return cast(dict[str, Any], response.json())

    async def get_example_scores(
        self,
        experiment_run_id: str,
        example_ids: list[str] | None = None,
        poll_interval: float = 2.0,
    ) -> dict[str, dict[str, Any]]:
        """Retrieve computed example scores.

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
        """
        # Example ids are chosen by the customer: they travel in the POST body, never the URL.
        body: dict[str, Any] = {}
        if example_ids:
            body["example_ids"] = list(example_ids)

        payload = await self._poll_endpoint(
            f"/analytics/example-scoring/{quote_path_segment(experiment_run_id, field='experiment_run_id')}/scores/query",
            "Scores",
            poll_interval,
            json_body=body,
        )
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("scores"), dict):
            return cast(dict[str, dict[str, Any]], data["scores"])
        return cast(dict[str, dict[str, Any]], payload)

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
            f"/analytics/example-scoring/{quote_path_segment(experiment_run_id, field='experiment_run_id')}/dataset-quality",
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
        """
        client = self._get_client()

        response = await client.get(
            f"/jobs/{quote_path_segment(job_id, field='job_id')}"
        )
        response.raise_for_status()

        return cast(dict[str, Any], response.json())
