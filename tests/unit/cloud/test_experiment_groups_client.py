"""Unit tests for experiment-group/cohort read DTOs and client methods."""

from __future__ import annotations

import builtins
import importlib.util
from unittest.mock import AsyncMock, MagicMock, call

import pytest

HTTPX_AVAILABLE = importlib.util.find_spec("httpx") is not None

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = [
    pytest.mark.skipif(not HTTPX_AVAILABLE, reason="httpx not installed"),
    pytest.mark.backend_online,
]

_PAGED_READS = [
    "list_experiment_group_configuration_runs",
    "list_experiment_group_experiments",
]


def _make_client():
    from traigent.cloud.analytics_client import BackendAnalyticsClient

    return BackendAnalyticsClient(
        backend_url="http://localhost:5000",
        api_key="uk_test_key",  # pragma: allowlist secret
    )


def _success_envelope(data: object) -> dict[str, object]:
    return {"success": True, "message": "ok", "data": data}


def _mock_get_response(client, data: object):
    mock_response = MagicMock()
    mock_response.json.return_value = _success_envelope(data)
    mock_response.raise_for_status = MagicMock()
    mock_http = AsyncMock()
    mock_http.get.return_value = mock_response
    client._client = mock_http
    return mock_http, mock_response


class TestExperimentGroupDTOs:
    def test_overview_preserves_nullable_dataset_and_extra_fields(self) -> None:
        from traigent.cloud.dtos import ExperimentGroupOverviewDTO

        dto = ExperimentGroupOverviewDTO.from_dict(
            {
                "group_id": "grp_1",
                "name": "Production prompt cohort",
                "agent_id": "agent_1",
                "dataset_id": None,
                "experiment_count": 1,
                "experiment_run_count": 1,
                "configuration_run_count": 2,
                "first_experiment_created_at": "2026-06-29T10:00:00Z",
                "last_experiment_updated_at": "2026-06-29T10:30:00Z",
                "first_experiment_run_created_at": "2026-06-29T10:01:00Z",
                "last_experiment_run_updated_at": "2026-06-29T10:31:00Z",
                "status_summary": {
                    "experiment_run_status_counts": {"completed": 1},
                    "configuration_run_status_counts": {"completed": 2},
                },
                "configuration_runs_count": 2,
                "backend_added": {"kept": True},
            }
        )

        assert dto.dataset_id is None
        assert dto.agent_id == "agent_1"
        assert dto.experiment_run_count == 1
        assert dto.configuration_run_count == 2
        assert dto.configuration_runs_count == 2
        assert dto.first_experiment_created_at == "2026-06-29T10:00:00Z"
        assert dto.last_experiment_run_updated_at == "2026-06-29T10:31:00Z"
        assert dto.status_summary.experiment_run_status_counts == {"completed": 1}
        assert dto.status_summary.configuration_run_status_counts == {"completed": 2}
        assert dto.to_dict()["backend_added"] == {"kept": True}
        assert dto.to_dict()["configuration_run_count"] == 2

    def test_grouped_configuration_rows_do_not_dedupe_by_config_or_measures(
        self,
    ) -> None:
        from traigent.cloud.dtos import GroupedConfigurationRunsPageDTO

        payload = {
            "items": [
                {
                    "configuration_run_id": "cfg_run_a",
                    "experiment_run_id": "exp_run_1",
                    "experiment_id": "exp_1",
                    "configuration": {"temperature": 0.2},
                    "measures": {"quality": 0.9},
                    "started_at": "2026-06-29T10:01:00Z",
                    "completed_at": "2026-06-29T10:02:00Z",
                },
                {
                    "configuration_run_id": "cfg_run_b",
                    "experiment_run_id": "exp_run_2",
                    "experiment_id": "exp_2",
                    "configuration": {"temperature": 0.2},
                    "measures": {"quality": 0.9},
                },
            ],
            "pagination": {"limit": 20, "next_cursor": None, "has_more": False},
        }

        dto = GroupedConfigurationRunsPageDTO.from_dict(payload)

        assert [row.configuration_run_id for row in dto.items] == [
            "cfg_run_a",
            "cfg_run_b",
        ]
        assert [row.experiment_run_id for row in dto.items] == [
            "exp_run_1",
            "exp_run_2",
        ]
        assert [row.experiment_id for row in dto.items] == ["exp_1", "exp_2"]
        assert dto.items[0].started_at == "2026-06-29T10:01:00Z"
        assert dto.items[0].completed_at == "2026-06-29T10:02:00Z"
        assert dto.items[0].to_dict()["started_at"] == "2026-06-29T10:01:00Z"

    def test_grouped_configuration_rows_require_source_ids(self) -> None:
        from traigent.cloud.dtos import GroupedConfigurationRunRowDTO

        with pytest.raises(ValueError, match="experiment_run_id"):
            GroupedConfigurationRunRowDTO.from_dict(
                {
                    "configuration_run_id": "cfg_run_a",
                    "experiment_id": "exp_1",
                }
            )


class TestExperimentGroupClient:
    @pytest.mark.asyncio
    async def test_list_experiment_groups_calls_endpoint_without_null_dataset_filter(
        self,
    ) -> None:
        client = _make_client()
        mock_http, mock_response = _mock_get_response(
            client,
            {
                "items": [
                    {
                        "group_id": "grp_1",
                        "name": "Production prompt cohort",
                        "dataset_id": None,
                    }
                ],
                "page": 2,
                "page_size": 10,
                "total": 1,
                "total_pages": 1,
            },
        )

        result = await client.list_experiment_groups(
            "proj_abc", dataset_id=None, page=2, page_size=10
        )

        assert result.items[0].dataset_id is None
        mock_response.raise_for_status.assert_called_once()
        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/experiment-groups",
            headers={"X-Project-Id": "proj_abc"},
            params={"page": "2", "per_page": "10"},
        )
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_experiment_groups_encodes_the_project_in_the_path(
        self,
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, {"items": []})

        await client.list_experiment_groups("proj a/b")

        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj%20a%2Fb/experiment-groups",
            headers={"X-Project-Id": "proj a/b"},
            params={"page": "1", "per_page": "50"},
        )

    @pytest.mark.asyncio
    async def test_list_experiment_groups_sends_agent_and_dataset_filters_when_present(
        self,
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, {"experiment_groups": []})

        await client.list_experiment_groups(
            "proj_abc",
            agent_id="agent_1",
            dataset_id="dataset_1",
        )

        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj_abc/experiment-groups",
            headers={"X-Project-Id": "proj_abc"},
            params={
                "agent_id": "agent_1",
                "dataset_id": "dataset_1",
                "page": "1",
                "per_page": "50",
            },
        )

    @pytest.mark.asyncio
    async def test_get_experiment_group_uses_the_project_address(self) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(
            client,
            {
                "group": {
                    "group_id": "grp_1",
                    "agent_id": "agent_1",
                    "dataset_id": None,
                    "experiment_count": 2,
                    "experiment_run_count": 3,
                    "configuration_run_count": 5,
                    "first_experiment_created_at": "2026-06-29T10:00:00Z",
                    "last_experiment_run_updated_at": "2026-06-29T11:05:00Z",
                    "status_summary": {
                        "experiment_run_status_counts": {"completed": 2},
                        "configuration_run_status_counts": {"failed": 1},
                    },
                },
                "column_manifest": {"measures": ["accuracy"]},
            },
        )

        result = await client.get_experiment_group("group/with slash", "proj a/b")

        mock_http.get.assert_called_once_with(
            "/api/v1/projects/proj%20a%2Fb/experiment-groups/group%2Fwith%20slash",
            headers={"X-Project-Id": "proj a/b"},
            params=None,
        )
        assert result.group_id == "grp_1"
        assert result.dataset_id is None
        assert result.experiment_count == 2
        assert result.configuration_run_count == 5
        assert result.last_experiment_run_updated_at == "2026-06-29T11:05:00Z"
        assert result.status_summary.experiment_run_status_counts == {"completed": 2}
        assert result.column_manifest == {"measures": ["accuracy"]}
        assert result.to_dict()["column_manifest"] == {"measures": ["accuracy"]}
        assert not hasattr(result, "source_experiments")
        assert "source_experiments" not in result.to_dict()

    @pytest.mark.asyncio
    async def test_configuration_runs_cursor_pages(self) -> None:
        client = _make_client()
        row = {
            "configuration_run_id": "cfg_run_1",
            "experiment_run_id": "exp_run_1",
            "experiment_id": "exp_1",
        }
        mock_http, response = _mock_get_response(client, None)
        response.json.side_effect = [
            _success_envelope(
                {
                    "items": [row],
                    "column_manifest": {"parameters": ["model"]},
                    "pagination": {
                        "limit": 20,
                        "next_cursor": "abc.DEF~1=",
                        "has_more": True,
                    },
                }
            ),
            _success_envelope(
                {
                    "items": [],
                    "column_manifest": {},
                    "pagination": {
                        "limit": 5,
                        "next_cursor": None,
                        "has_more": False,
                    },
                }
            ),
        ]

        first = await client.list_experiment_group_configuration_runs(
            "grp 1", "proj_abc"
        )
        second = await client.list_experiment_group_configuration_runs(
            "grp 1", "proj_abc", cursor=first.next_cursor, limit=5
        )

        path = "/api/v1/projects/proj_abc/experiment-groups/grp%201/configuration-runs"
        headers = {"X-Project-Id": "proj_abc"}
        assert mock_http.get.await_args_list == [
            call(path, headers=headers, params={"limit": "20"}),
            call(path, headers=headers, params={"limit": "5", "cursor": "abc.DEF~1="}),
        ]
        assert first.items[0].configuration_run_id == "cfg_run_1"
        assert first.column_manifest == {"parameters": ["model"]}
        assert (first.limit, first.has_more) == (20, True)
        assert first.next_cursor == "abc.DEF~1="
        assert (second.next_cursor, second.has_more) == (None, False)
        assert second.to_dict()["limit"] == 5

    @pytest.mark.asyncio
    async def test_group_experiments_cursor_pages(self) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(
            client,
            {
                "items": [
                    {"experiment_id": "exp_1", "configuration_run_count": 4},
                ],
                "pagination": {"limit": 1, "next_cursor": "n1", "has_more": True},
            },
        )

        first = await client.list_experiment_group_experiments(
            "g/1", "proj_abc", limit=1
        )
        await client.list_experiment_group_experiments(
            "g/1", "proj_abc", cursor=first.next_cursor, limit=1
        )

        path = "/api/v1/projects/proj_abc/experiment-groups/g%2F1/experiments"
        headers = {"X-Project-Id": "proj_abc"}
        assert mock_http.get.await_args_list == [
            call(path, headers=headers, params={"limit": "1"}),
            call(path, headers=headers, params={"limit": "1", "cursor": "n1"}),
        ]
        assert first.items[0].experiment_id == "exp_1"
        assert first.items[0].extra_fields == {"configuration_run_count": 4}
        assert first.has_more is True
        assert first.to_dict()["next_cursor"] == "n1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method_name", _PAGED_READS)
    @pytest.mark.parametrize(
        "kwargs", [{"limit": 0}, {"limit": 101}, {"limit": True}, {"cursor": ""}]
    )
    async def test_paged_reads_refuse_bad_query_before_http(
        self, method_name: str, kwargs: dict[str, object]
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, {})

        with pytest.raises(ValueError, match="limit|cursor"):
            await getattr(client, method_name)("grp_1", "proj_abc", **kwargs)

        mock_http.get.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method_name", ["get_experiment_group", *_PAGED_READS])
    @pytest.mark.parametrize(
        "ids", [(".", "proj_abc"), ("..", "proj_abc"), ("g", "."), ("g", "..")]
    )
    async def test_group_reads_refuse_dot_segments_before_http(
        self, method_name: str, ids: tuple[str, str]
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, {})

        with pytest.raises(ValueError, match="not a valid identifier"):
            await getattr(client, method_name)(*ids)

        mock_http.get.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method_name", ["get_experiment_group", *_PAGED_READS])
    async def test_group_read_404_is_one_request(self, method_name: str) -> None:
        import httpx

        requests: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)
            return httpx.Response(404, json={"success": False})

        client = _make_client()
        client._client = httpx.AsyncClient(
            base_url="http://localhost:5000", transport=httpx.MockTransport(handler)
        )

        with pytest.raises(httpx.HTTPStatusError):
            await getattr(client, method_name)("grp_1", "proj_abc")

        assert len(requests) == 1
        assert requests[0].startswith(
            "/api/v1/projects/proj_abc/experiment-groups/grp_1"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method_name", ["get_experiment_group", *_PAGED_READS])
    async def test_group_read_addresses_pass_optimization_only(
        self, method_name: str
    ) -> None:
        import httpx

        from traigent.labels.transport_gate import gate_session

        requests: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)
            return httpx.Response(404, json={"success": False})

        client = _make_client()
        client._client = gate_session(
            httpx.AsyncClient(
                base_url="http://localhost:5000",
                transport=httpx.MockTransport(handler),
            ),
            origins=["http://localhost:5000"],
            optimization_only=True,
        )

        # Reaching the server (its 404) proves the privacy gate let it through.
        with pytest.raises(httpx.HTTPStatusError):
            await getattr(client, method_name)("grp_1", "proj_abc")

        assert len(requests) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method_name", "data"),
        [
            ("get_experiment_group", {"group_id": "grp_1"}),
            ("list_experiment_group_configuration_runs", {"items": []}),
            (
                "list_experiment_group_experiments",
                {"items": [], "pagination": {"has_more": True}},
            ),
        ],
    )
    async def test_group_reads_reject_malformed_responses(
        self, method_name: str, data: dict[str, object]
    ) -> None:
        from traigent.cloud.analytics_client import AnalyticsClientError

        client = _make_client()
        _mock_get_response(client, data)

        with pytest.raises(AnalyticsClientError, match="malformed"):
            await getattr(client, method_name)("grp_1", "proj_abc")

    @pytest.mark.asyncio
    async def test_experiment_group_reads_require_project_id_before_http(
        self,
    ) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http

        with pytest.raises(TypeError):
            await client.list_experiment_groups()
        with pytest.raises(TypeError):
            await client.get_experiment_group("grp_1")
        with pytest.raises(TypeError):
            await client.list_experiment_group_configuration_runs("grp_1")

        mock_http.get.assert_not_called()
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method_name", "args"),
        [
            ("list_experiment_groups", ("  ",)),
            ("get_experiment_group", ("grp_1", "  ")),
            ("list_experiment_group_configuration_runs", ("grp_1", "  ")),
        ],
    )
    async def test_experiment_group_reads_reject_empty_project_id_before_http(
        self,
        method_name: str,
        args: tuple[str, ...],
    ) -> None:
        client = _make_client()
        mock_http = AsyncMock()
        client._client = mock_http

        with pytest.raises(ValueError, match="project_id"):
            await getattr(client, method_name)(*args)

        mock_http.get.assert_not_called()
        mock_http.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_experiment_group_reads_do_not_import_sync_manager(
        self,
    ) -> None:
        client = _make_client()
        mock_http, _ = _mock_get_response(client, {"items": []})
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "traigent.cloud.sync_manager":
                raise AssertionError("experiment group reads touched sync_manager")
            return original_import(name, *args, **kwargs)

        try:
            builtins.__import__ = guarded_import
            await client.list_experiment_groups("proj_abc")
        finally:
            builtins.__import__ = original_import

        mock_http.get.assert_called_once()
        mock_http.post.assert_not_called()
