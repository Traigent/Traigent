"""Unit tests for ExampleInsightsClient.

Tests for the analytics client that retrieves example-level insights
and dataset quality metrics from the backend.
"""

# Traceability: CONC-Layer-Core CONC-Quality-Observability CONC-Quality-Maintainability

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Check if httpx is available
try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

# Import module to test (handles missing httpx)
from traigent.analytics import example_insights as ei_module
from traigent.cloud import key_project as key_project_module
from traigent.cloud.key_project import KeyProject
from traigent.utils.error_handler import OfflineModeError
from traigent.utils.exceptions import AuthenticationError, ProjectRequiredError


@pytest.fixture(autouse=True)
def _online_backend(jwt_development_mode, monkeypatch):
    """These tests exercise the online client request path, so they opt out of
    the suite-wide TRAIGENT_OFFLINE_MODE=true default (#1068). The transport is
    mocked, so no real egress occurs; depends on jwt_development_mode so this
    override runs after it."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")


def _no_bound_project(*_args):
    return KeyProject()


class TestExampleInsightsClientInit:
    """Tests for ExampleInsightsClient initialization."""

    @pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
    def test_init_defaults(self) -> None:
        """Test initialization with default values."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        with patch("traigent.utils.env_config.get_api_key", return_value="test_key"):
            client = ExampleInsightsClient()

            assert client.backend_url == "http://localhost:5000"
            assert client.timeout == 30.0
            assert client.api_key == "test_key"
            assert client._client is None

    @pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
    def test_init_with_custom_values(self) -> None:
        """Test initialization with custom values."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(
            backend_url="https://custom.api.com",
            api_key="custom_key",
            timeout=60.0,
        )

        assert client.backend_url == "https://custom.api.com"
        assert client.api_key == "custom_key"
        assert client.timeout == 60.0

    @pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
    def test_init_strips_trailing_slash(self) -> None:
        """Test that trailing slash is stripped from URL."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(
            backend_url="http://localhost:5000/",
            api_key="key",
        )

        assert client.backend_url == "http://localhost:5000"

    @pytest.mark.skipif(HTTPX_AVAILABLE, reason="Test for httpx not available")
    def test_init_raises_without_httpx(self) -> None:
        """Test that ImportError is raised when httpx not available."""
        with pytest.raises(ImportError, match="httpx is required"):
            ei_module.ExampleInsightsClient()


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestExampleInsightsClientAsyncContextManager:
    """Tests for async context manager functionality."""

    @pytest.mark.asyncio
    async def test_async_context_manager_entry(self) -> None:
        """Test async context manager entry returns a live, functioning client."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        instance = ExampleInsightsClient(
            api_key="test", backend_url="https://example.com"
        )
        mock_http = AsyncMock()
        instance._client = mock_http

        async with instance as client:
            assert isinstance(client, ExampleInsightsClient)
            assert client.api_key == "test"
            assert client.backend_url == "https://example.com"

        # __aexit__ calls close() on the object __aenter__ returned; observing
        # the mocked HTTP transport actually get closed proves the returned
        # object is the live, connected client rather than merely a same-typed
        # lookalike.
        mock_http.aclose.assert_called_once()

    @pytest.mark.asyncio
    async def test_async_context_manager_closes_client(self) -> None:
        """Test that async context manager closes client on exit."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(api_key="test")
        # Manually create a mock client
        mock_http = AsyncMock()
        client._client = mock_http

        await client.close()

        mock_http.aclose.assert_called_once()
        assert client._client is None


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestExampleInsightsClientGetClient:
    """Tests for _get_client method."""

    @pytest.mark.asyncio
    async def test_get_client_creates_client(self) -> None:
        """Test that _get_client creates a new client."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(api_key="test_token")

        # Mock httpx.AsyncClient
        with patch("httpx.AsyncClient") as mock_async_client:
            mock_instance = MagicMock()
            mock_async_client.return_value = mock_instance

            result = client._get_client()

            assert result == mock_instance
            mock_async_client.assert_called_once()
            # API keys must travel via X-API-Key, not Authorization: Bearer
            call_kwargs = mock_async_client.call_args.kwargs
            assert call_kwargs["headers"]["X-API-Key"] == "test_token"
            assert "Authorization" not in call_kwargs["headers"]

    @pytest.mark.asyncio
    async def test_get_client_reuses_existing(self) -> None:
        """Test that _get_client reuses existing client."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(api_key="test")

        # Set up existing mock client
        mock_existing = MagicMock()
        client._client = mock_existing

        result = client._get_client()

        assert result == mock_existing

    @pytest.mark.asyncio
    async def test_get_client_without_api_key(self) -> None:
        """Test _get_client without API key."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(api_key=None)
        client.api_key = None  # Ensure no key

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_instance = MagicMock()
            mock_async_client.return_value = mock_instance

            client._get_client()

            call_kwargs = mock_async_client.call_args.kwargs
            # Authorization header should not be present without key
            assert "Authorization" not in call_kwargs["headers"]

    @pytest.mark.asyncio
    async def test_get_client_uk_api_key_uses_x_api_key_header(self) -> None:
        """uk_-style API keys must use X-API-Key only, never Authorization: Bearer."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        api_key = "uk_testkey1234567890"  # pragma: allowlist secret
        client = ExampleInsightsClient(api_key=api_key)

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_instance = MagicMock()
            mock_async_client.return_value = mock_instance

            client._get_client()

            call_kwargs = mock_async_client.call_args.kwargs
            assert call_kwargs["headers"]["X-API-Key"] == api_key
            assert "Authorization" not in call_kwargs["headers"]

    @pytest.mark.asyncio
    async def test_get_client_jwt_string_uses_x_api_key_header(self) -> None:
        """JWT-shaped API-key strings must not be inferred as Bearer tokens."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        api_key = "eyJnotjwt.with.dots"  # pragma: allowlist secret
        client = ExampleInsightsClient(api_key=api_key)

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_instance = MagicMock()
            mock_async_client.return_value = mock_instance

            client._get_client()

            call_kwargs = mock_async_client.call_args.kwargs
            assert call_kwargs["headers"] == {"X-API-Key": api_key}
            assert "Authorization" not in call_kwargs["headers"]


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestComputeScores:
    """Tests for compute_scores method."""

    @pytest.mark.asyncio
    async def test_compute_scores_success(self) -> None:
        """Test successful compute_scores call."""
        from traigent.analytics.example_insights import ExampleInsightsClient

        client = ExampleInsightsClient(api_key="test", project_id="proj_1")

        # Use MagicMock for response since httpx Response.json() is synchronous
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "accepted",
            "job_id": "job_123",
            "poll_url": "/api/v1/projects/proj_1/example-scoring/jobs/job_123",
        }
        mock_response.raise_for_status = MagicMock()

        mock_http = AsyncMock()
        mock_http.post.return_value = mock_response
        client._client = mock_http

        result = await client.compute_scores(experiment_run_id="run_123")

        assert result["status"] == "accepted"
        assert result["job_id"] == "job_123"
        mock_http.post.assert_called_once_with(
            "/api/v1/projects/proj_1/example-scoring/run_123/compute",
            json={},
        )


def _wrapped(data) -> dict:
    """The backend's success wrapper."""
    return {"success": True, "message": "Success", "data": data}


_SCORE = {
    "example_id": "example_1",
    "experiment_run_id": "run_123",
    "sample_count": 5,
    "algorithm_version": "1.0.0",
    "scored": True,
    "created_at": None,
    "updated_at": None,
}
_SCORES = _wrapped(
    {"experiment_run_id": "run_123", "count": 1, "scores": {"example_1": _SCORE}}
)
_QUALITY = {
    "experiment_run_id": "run_123",
    "algorithm_version": "1.0.0",
    "scored": True,
    "created_at": None,
    "updated_at": None,
}
_IN_PROGRESS = (
    202,
    {
        "error": "Scoring in progress",
        "message": "Scoring job is still running",
        "job_id": "score_run_123_1",
    },
)
_NOT_COMPUTED = (404, {"error": "Scores not yet computed", "message": "call compute"})
_QUALITY_NOT_COMPUTED = (
    404,
    {"error": "Quality scores not yet computed", "message": "call compute"},
)
_FINAL_404_BODIES = [
    {"error": "Experiment run not found"},
    {"code": "not_found", "status": 404, "title": "Not Found"},
    {"error": {"message": "Scores not yet computed"}},
    ["Scores not yet computed"],
    None,
]


def _client_replying(*replies, seen: list | None = None, timeout: float = 5.0):
    """A client whose transport answers with ``replies``; the last one repeats."""
    from traigent.analytics.example_insights import ExampleInsightsClient

    queue = list(replies)

    def handler(request):
        if seen is not None:
            seen.append(request)
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(status, json=body)

    client = ExampleInsightsClient(
        backend_url="http://localhost:5000",
        api_key="k",
        project_id="proj_1",
        timeout=timeout,
    )
    client._client = httpx.AsyncClient(
        base_url=client.backend_url, transport=httpx.MockTransport(handler)
    )
    return client


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestGetExampleScores:
    """Tests for get_example_scores method."""

    @pytest.mark.asyncio
    async def test_returns_the_scores_mapping(self) -> None:
        async with _client_replying((200, _SCORES)) as client:
            result = await client.get_example_scores("run_123")
        assert result == {"example_1": _SCORE}

    @pytest.mark.asyncio
    async def test_filter_is_one_comma_separated_value(self) -> None:
        seen: list = []
        async with _client_replying((200, _SCORES), seen=seen) as client:
            await client.get_example_scores(
                "run_123", example_ids=["example_1", "example_2"]
            )
        assert seen[0].url.params.get_list("example_ids") == ["example_1,example_2"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("not_ready", [_NOT_COMPUTED, _IN_PROGRESS])
    async def test_polls_until_ready(self, not_ready) -> None:
        seen: list = []
        async with _client_replying(not_ready, (200, _SCORES), seen=seen) as client:
            result = await client.get_example_scores("run_123", poll_interval=0.01)
        assert result == {"example_1": _SCORE}
        assert len(seen) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("not_ready", [_NOT_COMPUTED, _IN_PROGRESS])
    async def test_timeout(self, not_ready) -> None:
        async with _client_replying(not_ready, timeout=0.05) as client:
            with pytest.raises(TimeoutError, match="Scores not ready"):
                await client.get_example_scores("run_123", poll_interval=0.01)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", _FINAL_404_BODIES)
    async def test_other_404_is_raised_at_once(self, body) -> None:
        seen: list = []
        async with _client_replying((404, body), seen=seen, timeout=0.05) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await client.get_example_scores("run_123", poll_interval=0.01)
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_404_without_json_is_raised_at_once(self) -> None:
        async with _client_replying((200, _SCORES), timeout=0.05) as client:
            client._client = httpx.AsyncClient(
                base_url=client.backend_url,
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(404, text="Not Found")
                ),
            )
            with pytest.raises(httpx.HTTPStatusError):
                await client.get_example_scores("run_123", poll_interval=0.01)

    @pytest.mark.asyncio
    async def test_reraises_non_404_error(self) -> None:
        async with _client_replying((500, {"error": "boom"})) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await client.get_example_scores("run_123")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body", [{"example_1": _SCORE}, _wrapped({"count": 0}), _wrapped(None)]
    )
    async def test_unexpected_shape_raises_fixed_text(self, body) -> None:
        async with _client_replying((200, body)) as client:
            with pytest.raises(ValueError) as caught:
                await client.get_example_scores("run_123")
        assert "example_1" not in str(caught.value)


def _page(start: int, size: int, count: int) -> tuple[int, dict]:
    scores = {f"example_{i}": _SCORE for i in range(start, start + size)}
    return 200, _wrapped({"count": count, "scores": scores})


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestGetExampleScoresPages:
    """get_example_scores returns all scores."""

    @pytest.mark.asyncio
    async def test_reads_every_page(self) -> None:
        seen: list = []
        pages = (_page(0, 2, 5), _page(2, 2, 5), _page(4, 1, 5))
        async with _client_replying(*pages, seen=seen) as client:
            result = await client.get_example_scores("run_123", example_ids=["a", "b"])
        assert sorted(result) == [f"example_{i}" for i in range(5)]
        assert [dict(r.url.params) for r in seen] == [
            {"example_ids": "a,b", "limit": "1000", "offset": offset}
            for offset in ("0", "2", "4")
        ]

    @pytest.mark.asyncio
    async def test_one_page_is_one_request(self) -> None:
        seen: list = []
        async with _client_replying(_page(0, 2, 2), seen=seen) as client:
            result = await client.get_example_scores("run_123")
        assert len(result) == 2
        assert [dict(r.url.params) for r in seen] == [{"limit": "1000", "offset": "0"}]

    @pytest.mark.asyncio
    async def test_empty_page_stops(self) -> None:
        seen: list = []
        pages = (_page(0, 2, 5), _page(2, 0, 5))
        async with _client_replying(*pages, seen=seen) as client:
            result = await client.get_example_scores("run_123")
        assert len(result) == 2
        assert len(seen) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("later", "error"),
        [(_NOT_COMPUTED, httpx.HTTPStatusError), (_IN_PROGRESS, ValueError)],
    )
    async def test_later_page_error_is_raised_at_once(self, later, error) -> None:
        seen: list = []
        async with _client_replying(_page(0, 2, 5), later, seen=seen) as client:
            with pytest.raises(error):
                await client.get_example_scores("run_123", poll_interval=0.01)
        assert len(seen) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("count", [None, "5", True, 2.0])
    async def test_count_must_be_an_integer(self, count) -> None:
        async with _client_replying(_page(0, 1, count)) as client:
            with pytest.raises(ValueError) as caught:
                await client.get_example_scores("run_123")
        assert str(caught.value) == (
            "Unexpected response from the backend: no score count"
        )


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestGetDatasetQuality:
    """Tests for get_dataset_quality method."""

    @pytest.mark.asyncio
    async def test_returns_the_data_object(self) -> None:
        async with _client_replying((200, _wrapped(_QUALITY))) as client:
            result = await client.get_dataset_quality("run_123")
        assert result == _QUALITY

    @pytest.mark.asyncio
    @pytest.mark.parametrize("not_ready", [_QUALITY_NOT_COMPUTED, _IN_PROGRESS])
    async def test_polls_until_ready(self, not_ready) -> None:
        seen: list = []
        async with _client_replying(
            not_ready, (200, _wrapped(_QUALITY)), seen=seen
        ) as client:
            result = await client.get_dataset_quality("run_123", poll_interval=0.01)
        assert result == _QUALITY
        assert len(seen) == 2

    @pytest.mark.asyncio
    async def test_timeout(self) -> None:
        async with _client_replying(_QUALITY_NOT_COMPUTED, timeout=0.05) as client:
            with pytest.raises(TimeoutError, match="Quality metrics not ready"):
                await client.get_dataset_quality("run_123", poll_interval=0.01)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", _FINAL_404_BODIES)
    async def test_other_404_is_raised_at_once(self, body) -> None:
        seen: list = []
        async with _client_replying((404, body), seen=seen, timeout=0.05) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await client.get_dataset_quality("run_123", poll_interval=0.01)
        assert len(seen) == 1


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestGetJobStatus:
    """Tests for get_job_status method."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "data",
        [
            {"status": "pending"},
            {"status": "completed", "result": {"experiment_run_id": "run_123"}},
            {"status": "failed", "error": "Scoring job failed"},
        ],
    )
    async def test_returns_the_data_object(self, data) -> None:
        job = {
            "job_id": "score_run_123_1",
            "progress": 0,
            "started_at": None,
            "completed_at": None,
            **data,
        }
        async with _client_replying((200, _wrapped(job))) as client:
            result = await client.get_job_status("score_run_123_1")
        assert result == job
        assert result["status"] == data["status"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [{"status": "server-text"}, _wrapped("server-text"), ["server-text"]],
    )
    async def test_unexpected_shape_raises_fixed_text(self, body) -> None:
        async with _client_replying((200, body)) as client:
            with pytest.raises(ValueError) as caught:
                await client.get_job_status("job_1")
        assert str(caught.value) == (
            "Unexpected response from the backend: no data object"
        )


@pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed")
class TestProjectScopedAddresses:
    """Full address, method and body of every call, through a real transport."""

    @staticmethod
    def _client(seen: list, project_id: str | None = "proj_1"):
        from traigent.analytics.example_insights import ExampleInsightsClient

        def handler(request):
            seen.append((request.method, str(request.url), request.content))
            data = (
                {"count": 0, "scores": {}}
                if request.url.path.endswith("/scores")
                else {}
            )
            return httpx.Response(200, json=_wrapped(data))

        client = ExampleInsightsClient(
            backend_url="http://localhost:5000", api_key="k", project_id=project_id
        )
        client._client = httpx.AsyncClient(
            base_url=client.backend_url, transport=httpx.MockTransport(handler)
        )
        return client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "argument", "method", "tail", "body"),
        [
            ("compute_scores", "run_1", "POST", "run_1/compute", b"{}"),
            ("get_example_scores", "run_1", "GET", "run_1/scores", b""),
            ("get_dataset_quality", "run_1", "GET", "run_1/dataset-quality", b""),
            ("get_job_status", "job_1", "GET", "jobs/job_1", b""),
        ],
    )
    async def test_exact_request(self, name, argument, method, tail, body) -> None:
        seen: list = []
        async with self._client(seen) as client:
            await getattr(client, name)(argument)
        url = f"http://localhost:5000/api/v1/projects/proj_1/example-scoring/{tail}"
        if name == "get_example_scores":
            url += "?limit=1000&offset=0"
        assert seen == [(method, url, body)]

    @pytest.mark.asyncio
    async def test_project_from_env_is_one_segment(self, monkeypatch) -> None:
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", "p 1?x")
        seen: list = []
        async with self._client(seen, project_id=None) as client:
            await client.get_job_status("job_1")
        assert seen[0][1] == (
            "http://localhost:5000/api/v1/projects/p%201%3Fx/example-scoring/jobs/job_1"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("project_id", [None, "", "  "])
    @pytest.mark.parametrize(
        "name",
        [
            "compute_scores",
            "get_example_scores",
            "get_dataset_quality",
            "get_job_status",
        ],
    )
    async def test_no_project_sends_nothing(
        self, monkeypatch, project_id, name
    ) -> None:
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        monkeypatch.setattr(key_project_module, "ask_key_project", _no_bound_project)
        seen: list = []
        async with self._client(seen, project_id=project_id) as client:
            with pytest.raises(ProjectRequiredError, match="project id is required"):
                await getattr(client, name)("run_1")
        assert seen == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("project_id", [".", "..", "a/b"])
    async def test_bad_project_id_sends_nothing(self, project_id) -> None:
        seen: list = []
        async with self._client(seen, project_id=project_id) as client:
            with pytest.raises(ValueError, match="not a valid identifier"):
                await client.compute_scores("run_1")
        assert seen == []

    @pytest.mark.asyncio
    async def test_project_of_the_api_key_is_used(self, monkeypatch) -> None:
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        asked: list = []

        def bound(origin, headers, _open_request):
            asked.append((origin, headers))
            return KeyProject(project_id="proj_key")

        monkeypatch.setattr(key_project_module, "ask_key_project", bound)
        seen: list = []
        async with self._client(seen, project_id=None) as client:
            await client.get_job_status("job_1")
        assert asked == [("http://localhost:5000", {"X-API-Key": "k"})]
        assert seen == [
            (
                "GET",
                "http://localhost:5000/api/v1/projects/proj_key/example-scoring/jobs/job_1",
                b"",
            )
        ]

    @pytest.mark.asyncio
    async def test_refused_key_sends_no_scoring_request(self, monkeypatch) -> None:
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        monkeypatch.setattr(
            key_project_module,
            "ask_key_project",
            lambda *_args: KeyProject(refused=True),
        )
        seen: list = []
        async with self._client(seen, project_id=None) as client:
            with pytest.raises(AuthenticationError):
                await client.compute_scores("run_1")
        assert seen == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("variable", ["TRAIGENT_OFFLINE_MODE", "TRAIGENT_MOCK_LLM"])
    async def test_key_is_not_asked_when_nothing_may_be_sent(
        self, monkeypatch, variable
    ) -> None:
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        monkeypatch.setattr(key_project_module, "ask_key_project", pytest.fail)
        seen: list = []
        async with self._client(seen, project_id=None) as client:
            monkeypatch.setenv(variable, "true")
            with pytest.raises((ProjectRequiredError, OfflineModeError)):
                await client.get_example_scores("run_1")
        assert seen == []

    def test_backend_url_with_a_path_is_rejected(self) -> None:
        from traigent.analytics.example_insights import ExampleInsightsClient

        with pytest.raises(ValueError, match="without a path"):
            ExampleInsightsClient(
                backend_url="http://localhost:5000/api/v1", api_key="k"
            )


class TestExampleInsightsModuleFlags:
    """Tests for module-level flags and availability."""

    def test_httpx_availability_flag(self) -> None:
        """Test HTTPX_AVAILABLE flag matches actual availability."""
        assert ei_module.HTTPX_AVAILABLE == HTTPX_AVAILABLE


class TestNoSignalTaxonomyInSource:
    """Canary: the SDK insights client must not republish the tuning-signal taxonomy.

    Proprietary signals are redacted server-side; the SDK client must not document
    or enumerate them. If this fails, a signal name leaked back into the module
    (docstrings or code) — scrub it, do not relax the assertion.
    """

    def test_signal_names_absent_from_source(self) -> None:
        import inspect

        source = inspect.getsource(ei_module)
        forbidden = [
            "informativeness",
            "discriminative_power",
            "statistical_uniqueness",
            "predictive_value",
            "error_sensitivity",
            "cost_efficiency",
            "content_uniqueness",
            "content_novelty",
            "composite_score",
            "ambiguity",
            "coverage_score",
            "diversity_score",
            "efficiency_score",
            "top_informative_ids",
            "top_difficult_ids",
            "low_value_ids",
            "redundant_pairs",
            "score_distributions",
        ]
        leaked = [name for name in forbidden if name in source]
        assert not leaked, (
            f"Signal taxonomy leaked into example_insights source: {leaked}"
        )
