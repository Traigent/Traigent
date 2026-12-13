"""The address used at send time follows the CURRENT project id."""

from __future__ import annotations

import pytest

from traigent.core_metrics import CoreMetricsClient, CoreMetricsConfig
from traigent.evaluation import EvaluationClient
from traigent.evaluation.config import EvaluationConfig
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig
from traigent.utils.exceptions import ClientError

PRESCOPED_A = "/api/v1beta/projects/proj_a"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")


class _Opener:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def open(self, http_request, timeout=None):
        self.urls.append(http_request.full_url)
        raise RuntimeError("recorded")


def _observability(api_path: str = "/api/v1beta/observability"):
    config = ObservabilityConfig(
        backend_origin="http://localhost:5000",
        api_key="test-key",  # pragma: allowlist secret
        project_id="proj_a",
        api_path=api_path,
        batch_size=100,
        max_buffer_age=999.0,
        enable_atexit_flush=False,
    )
    client = ObservabilityClient(config)
    opener = _Opener()
    client._http_opener = opener
    return client, opener


def _ingest(client) -> None:
    trace_id = client.start_trace("mutation", trace_id="trace_mutation")
    client.end_trace(trace_id)
    try:
        client.flush()
    except (ClientError, RuntimeError):
        pass


def _read(client) -> None:
    try:
        client.get_trace("tr_1")
    except (ClientError, RuntimeError):
        pass


def test_observability_ingest_and_read_follow_mutated_project():
    client, opener = _observability()
    client.config.project_id = "proj_b"
    _ingest(client)
    _read(client)
    assert len(opener.urls) == 2
    assert all("/projects/proj_b/" in u for u in opener.urls)
    assert not any("proj_a" in u for u in opener.urls)


def test_observability_prescoped_path_refused_after_project_mutation():
    client, opener = _observability(PRESCOPED_A + "/observability")
    client.config.project_id = "proj_b"
    _ingest(client)
    _read(client)
    assert opener.urls == []
    with pytest.raises(ClientError, match="different project"):
        _ = client.config.ingest_url


def test_observability_project_cleared_after_construction_refused():
    client, opener = _observability()
    client.config.project_id = None
    _ingest(client)
    _read(client)
    assert opener.urls == []
    with pytest.raises(ClientError, match="project id is required"):
        _ = client.config.ingest_url


def _evaluation(api_path: str = "/api/v1beta"):
    calls: list[str] = []

    def sender(method, path, payload=None):
        calls.append(path)
        return {"data": {}}

    client = EvaluationClient(
        config=EvaluationConfig(project_id="proj_a", api_path=api_path),
        request_sender=sender,
    )
    return client, calls


def test_evaluation_follows_mutated_project_for_api_and_measures_paths():
    client, calls = _evaluation()
    client.config.project_id = "proj_b"
    client._request_json("POST", "/scores", {})
    client._request_measure_json("GET", "/m_1")
    assert len(calls) == 2
    assert all("/projects/proj_b/" in c for c in calls)
    assert not any("proj_a" in c for c in calls)


def test_evaluation_prescoped_path_refused_after_project_mutation():
    client, calls = _evaluation(PRESCOPED_A)
    client.config.project_id = "proj_b"
    with pytest.raises(ClientError, match="different project"):
        client._request_json("POST", "/scores", {})
    assert calls == []


def test_evaluation_project_cleared_after_construction_refused():
    client, calls = _evaluation()
    client.config.project_id = None
    with pytest.raises(ClientError, match="project id is required"):
        client._request_json("POST", "/scores", {})
    assert calls == []


def _core_metrics(monkeypatch, api_path: str = "/api/v1beta"):
    urls: list[str] = []

    def record(http_request, timeout=None):
        urls.append(http_request.full_url)
        raise RuntimeError("recorded")

    monkeypatch.setattr("traigent.core_metrics.client.open_no_redirect", record)
    client = CoreMetricsClient(
        config=CoreMetricsConfig(
            backend_origin="http://localhost:5000",
            project_id="proj_a",
            api_path=api_path,
        )
    )
    return client, urls


def test_core_metrics_follows_mutated_project(monkeypatch):
    client, urls = _core_metrics(monkeypatch)
    client.config.project_id = "proj_b"
    with pytest.raises(RuntimeError, match="recorded"):
        client.get_core_metrics_overview()
    assert len(urls) == 1
    assert "/projects/proj_b/" in urls[0] and "proj_a" not in urls[0]


def test_core_metrics_prescoped_path_refused_after_project_mutation(monkeypatch):
    client, urls = _core_metrics(monkeypatch, PRESCOPED_A)
    client.config.project_id = "proj_b"
    with pytest.raises(ClientError, match="different project"):
        client.get_core_metrics_overview()
    assert urls == []


def test_core_metrics_project_cleared_after_construction_refused(monkeypatch):
    client, urls = _core_metrics(monkeypatch)
    client.config.project_id = None
    with pytest.raises(ClientError, match="project id is required"):
        client.get_core_metrics_overview()
    assert urls == []
