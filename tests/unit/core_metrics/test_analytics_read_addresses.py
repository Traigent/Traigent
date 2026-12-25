"""Core metrics analytics reads call the v1 project addresses."""

from __future__ import annotations

import json
from unittest import mock

import pytest

from traigent.core_metrics.client import CoreMetricsClient
from traigent.core_metrics.config import CoreMetricsConfig
from traigent.utils.exceptions import ClientError

ORIGIN = "http://localhost:5000"
KEY = "test-key"  # pragma: allowlist secret

CALLS = {
    "run_volume": (
        lambda c: c.get_run_volume_trend(experiment_id="e1", days=7, bucket="day"),
        "/api/v1/projects/{p}/analytics/run-volume?experiment_id=e1&days=7&bucket=day",
    ),
    "measure_distribution": (
        lambda c: c.get_measure_distribution("acc/1", experiment_id="e1", bins=5),
        "/api/v1/projects/{p}/analytics/measures/acc%2F1?experiment_id=e1&bins=5",
    ),
    "overview": (
        lambda c: c.get_optimization_overview_dashboard(days=7, limit=3),
        "/api/v1/projects/{p}/analytics/optimization-overview?days=7&limit=3",
    ),
    "evaluator_quality": (
        lambda c: c.get_evaluator_quality_dashboard(days=7, limit=3),
        "/api/v1/projects/{p}/analytics/evaluator-quality?days=7&limit=3",
    ),
    "project_usage": (
        lambda c: c.get_project_usage_dashboard(days=7, limit=3),
        "/api/v1/projects/{p}/analytics/project-usage?days=7&limit=3",
    ),
    "observability_summary": (
        lambda c: c.get_observability_summary_dashboard(days=7, limit=3),
        "/api/v1/projects/{p}/analytics/observability-summary?days=7&limit=3",
    ),
    "list_export_jobs": (
        lambda c: c.list_export_jobs(page=2, per_page=10),
        "/api/v1/projects/{p}/analytics/export-jobs?page=2&per_page=10",
    ),
    "get_export_job": (
        lambda c: c.get_export_job("job/1"),
        "/api/v1/projects/{p}/analytics/export-jobs/job%2F1",
    ),
}


class _Resp:
    status = 200
    headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"data": {}}).encode()


def _send(call, **config):
    client = CoreMetricsClient(
        config=CoreMetricsConfig(backend_origin=ORIGIN, api_key=KEY, **config)
    )
    with mock.patch(
        "traigent.core_metrics.client.open_no_redirect", return_value=_Resp()
    ) as opener:
        try:
            call(client)
        except Exception:  # an empty payload is not the subject of these tests
            pass
    return opener


@pytest.fixture(autouse=True)
def _no_env_project(monkeypatch):
    monkeypatch.setenv("TRAIGENT_ENV", "development")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_exact_v1_project_address_and_request_parity(name):
    call, template = CALLS[name]
    opener = _send(call, project_id="proj_a", tenant_id="tenant_1")
    http_request = opener.call_args.args[0]
    assert http_request.full_url == ORIGIN + template.format(p="proj_a")
    assert not http_request.full_url.startswith(ORIGIN + "/api/v1beta/")
    assert http_request.get_method() == "GET"
    assert http_request.data is None
    assert http_request.get_header("X-api-key") == KEY
    assert http_request.get_header("X-tenant-id") == "tenant_1"


@pytest.mark.parametrize("name", sorted(CALLS))
def test_explicit_project_wins_over_environment(name, monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    call, template = CALLS[name]
    explicit = _send(call, project_id="proj_cfg").call_args.args[0].full_url
    assert explicit == ORIGIN + template.format(p="proj_cfg")
    from_env = _send(call).call_args.args[0].full_url
    assert from_env == ORIGIN + template.format(p="proj_env")


@pytest.mark.parametrize("name", sorted(CALLS))
def test_header_or_query_project_does_not_change_the_segment(name):
    call, template = CALLS[name]
    opener = _send(
        call, project_id="proj_a", extra_headers={"X-Project-Id": "proj_other"}
    )
    assert opener.call_args.args[0].full_url == ORIGIN + template.format(p="proj_a")


@pytest.mark.parametrize("blank", [None, "", "   "])
@pytest.mark.parametrize("name", sorted(CALLS))
def test_missing_or_blank_project_raises_and_sends_nothing(name, blank, monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    call, _ = CALLS[name]
    sender = mock.MagicMock()
    client = CoreMetricsClient(
        config=CoreMetricsConfig(backend_origin=ORIGIN, project_id=blank),
        request_sender=sender,
    )
    with mock.patch("traigent.core_metrics.client.open_no_redirect") as opener:
        with pytest.raises(ClientError):
            call(client)
    sender.assert_not_called()
    opener.assert_not_called()


def test_removed_read_addresses_are_not_sent():
    for name in ("run_volume", "measure_distribution", "overview"):
        call, _ = CALLS[name]
        url = _send(call, project_id="p").call_args.args[0].full_url
        assert "/trends/" not in url
        assert "/distributions/" not in url
        assert "/dashboards/" not in url
