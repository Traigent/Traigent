"""A project-scoped address must name the configured project."""

from __future__ import annotations

import pytest

from traigent.config.project import scope_api_path
from traigent.core_metrics import CoreMetricsClient, CoreMetricsConfig
from traigent.evaluation import EvaluationClient
from traigent.evaluation.config import EvaluationConfig
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig
from traigent.utils.exceptions import ClientError

MISMATCH = "/api/v1beta/projects/proj_b/observability"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")


def test_scope_api_path_refuses_other_project():
    with pytest.raises(ClientError, match="different project"):
        scope_api_path("/api/v1beta/projects/proj_b/x", "proj_a")


def test_scope_api_path_accepts_matching_and_encoded_project():
    assert (
        scope_api_path("/api/v1beta/projects/proj_a/x", "proj_a")
        == "/api/v1beta/projects/proj_a/x"
    )
    encoded = "/api/v1beta/projects/proj%20a%2Fb/x"
    assert scope_api_path(encoded, "proj a/b") == encoded


def test_observability_refuses_mismatched_project_before_any_request():
    calls: list[tuple] = []
    with pytest.raises(ClientError, match="different project"):
        config = ObservabilityConfig(project_id="proj_a", api_path=MISMATCH)
        ObservabilityClient(
            config, request_sender=lambda *a: calls.append(a) or {"data": {}}
        ).get_trace("tr_1")
    assert calls == []


def test_evaluation_refuses_mismatched_project_before_any_request():
    calls: list[tuple] = []
    with pytest.raises(ClientError, match="different project"):
        EvaluationClient(
            config=EvaluationConfig(
                project_id="proj_a", api_path="/api/v1beta/projects/proj_b"
            ),
            request_sender=lambda *a: calls.append(a) or {"data": {}},
        ).list_evaluators()
    assert calls == []


def test_core_metrics_refuses_mismatched_project_before_any_request():
    calls: list[tuple] = []
    with pytest.raises(ClientError, match="different project"):
        CoreMetricsClient(
            config=CoreMetricsConfig(
                project_id="proj_a", api_path="/api/v1beta/projects/proj_b"
            ),
            request_sender=lambda *a: calls.append(a) or {"data": {}},
        ).get_core_metrics_overview()
    assert calls == []


def test_matching_prescoped_path_still_works():
    calls: list[tuple] = []
    config = ObservabilityConfig(
        project_id="proj_a", api_path="/api/v1beta/projects/proj_a/observability"
    )
    assert config.ingest_url.endswith(
        "/api/v1beta/projects/proj_a/observability/ingest"
    )
    client = ObservabilityClient(
        config, request_sender=lambda *a: calls.append(a) or {"data": {}}
    )
    try:
        client.get_trace("tr_1")
    except KeyError:
        pass  # the stub reply is not a trace; the request itself went out
    assert calls and calls[0][0] == "GET"


def test_observability_injected_sender_not_called_without_project():
    calls: list[tuple] = []
    client = ObservabilityClient(
        ObservabilityConfig(project_id=None),
        request_sender=lambda *a: calls.append(a) or {"data": {}},
    )
    with pytest.raises(ClientError, match="project id is required"):
        client.get_trace("tr_1")
    assert calls == []
