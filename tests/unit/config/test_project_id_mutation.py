"""The address used at send time follows the CURRENT project id."""

from __future__ import annotations

import pytest

from traigent.core_metrics import CoreMetricsClient, CoreMetricsConfig
from traigent.evaluation import EvaluationClient
from traigent.evaluation.config import EvaluationConfig
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig
from traigent.utils import optimization_only_egress as oo_egress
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
        config=EvaluationConfig(
            project_id="proj_a",
            api_path=api_path,
            measures_api_path=api_path + "/measures",
        ),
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


# --- one resolution per request: blank, whitespace, mutation, padded id ---

BLANK_IDS = [None, "", "   "]


def _eval_http(monkeypatch, api_path="/api/v1beta"):
    urls: list[str] = []

    def record(http_request, timeout=None):
        urls.append(http_request.full_url)
        raise RuntimeError("recorded")

    monkeypatch.setattr("traigent.evaluation.client.open_no_redirect", record)
    client = EvaluationClient(
        config=EvaluationConfig(
            backend_origin="http://localhost:5000",
            project_id="proj_a",
            api_path=api_path,
            measures_api_path=api_path + "/measures",
        )
    )
    return client, urls


def _eval_calls(client):
    return [
        lambda: client._request_json("POST", "/scores", {}),
        lambda: client._request_json("GET", "/evaluators/ev_1"),
        lambda: client._request_measure_json("GET", "/m_1"),
    ]


def _core_calls(client):
    return [
        lambda: client.get_core_metrics_overview(),
        lambda: client.get_experiment_trend("exp_1"),
    ]


def _core_sender(api_path="/api/v1beta"):
    calls: list[str] = []

    def sender(method, path, payload=None, mode="json"):
        calls.append(path)
        return {"data": {}}

    client = CoreMetricsClient(
        config=CoreMetricsConfig(
            backend_origin="http://localhost:5000",
            project_id="proj_a",
            api_path=api_path,
        ),
        request_sender=sender,
    )
    return client, calls


def _obs_sender(api_path="/api/v1beta/observability"):
    calls: list[str] = []

    def sender(method, path, payload=None):
        calls.append(path)
        return {"data": {}}

    config = ObservabilityConfig(
        backend_origin="http://localhost:5000",
        api_key="test-key",  # pragma: allowlist secret
        project_id="proj_a",
        api_path=api_path,
        enable_atexit_flush=False,
    )
    return ObservabilityClient(config, request_sender=sender), calls


@pytest.mark.parametrize("blank", BLANK_IDS)
def test_whitespace_observability_http_refused_zero_calls(blank):
    client, opener = _observability()
    client.config.project_id = blank
    _ingest(client)
    _read(client)
    assert opener.urls == []
    with pytest.raises(ClientError, match="project id is required"):
        _ = client.config.ingest_url


@pytest.mark.parametrize("blank", BLANK_IDS)
def test_whitespace_observability_sender_refused_zero_calls(blank):
    client, calls = _obs_sender()
    client.config.project_id = blank
    with pytest.raises(ClientError, match="project id is required"):
        client.get_trace("tr_1")
    assert calls == []


def test_mutation_observability_sender_gets_scoped_absolute_path():
    client, calls = _obs_sender()
    client.config.project_id = "proj_b"
    try:
        client.get_trace("tr_1")
    except Exception:  # noqa: BLE001 - the stub reply shape is irrelevant here
        pass
    assert calls == ["/api/v1beta/projects/proj_b/observability/traces/tr_1"]


def test_mutation_observability_sender_prescoped_other_project_refused():
    client, calls = _obs_sender(PRESCOPED_A + "/observability")
    client.config.project_id = "proj_b"
    with pytest.raises(ClientError, match="different project"):
        client.get_trace("tr_1")
    assert calls == []


def test_whitespace_padded_id_sends_to_that_project_observability():
    client, opener = _observability()
    client.config.project_id = " proj_a "
    _read(client)
    assert len(opener.urls) == 1
    assert "/projects/proj_a/" in opener.urls[0] and "%20" not in opener.urls[0]


@pytest.mark.parametrize("blank", BLANK_IDS)
def test_whitespace_evaluation_http_refused_zero_calls(monkeypatch, blank):
    client, urls = _eval_http(monkeypatch)
    client.config.project_id = blank
    for call in _eval_calls(client):
        with pytest.raises(ClientError, match="project id is required"):
            call()
    assert urls == []


@pytest.mark.parametrize("blank", BLANK_IDS)
def test_whitespace_evaluation_sender_refused_zero_calls(blank):
    client, calls = _evaluation()
    client.config.project_id = blank
    for call in _eval_calls(client):
        with pytest.raises(ClientError, match="project id is required"):
            call()
    assert calls == []


@pytest.mark.parametrize("sender", [False, True])
def test_mutation_evaluation_prescoped_other_project_refused(monkeypatch, sender):
    if sender:
        client, calls = _evaluation(PRESCOPED_A)
    else:
        client, calls = _eval_http(monkeypatch, PRESCOPED_A)
    client.config.project_id = "proj_b"
    for call in _eval_calls(client):
        with pytest.raises(ClientError, match="different project"):
            call()
    assert calls == []


def test_whitespace_padded_id_sends_to_that_project_evaluation():
    client, calls = _evaluation()
    client.config.project_id = " proj_a "
    client._request_json("POST", "/scores", {})
    client._request_measure_json("GET", "/m_1")
    assert calls == [
        "/api/v1beta/projects/proj_a/scores",
        "/api/v1beta/projects/proj_a/measures/m_1",
    ]


def test_retained_evaluation_routes_exact_paths_with_and_without_project():
    client, calls = _evaluation()
    client._request_json("GET", "/measures")
    client.config.project_id = None
    client._request_json("GET", "/measures")
    client.config.project_id = "   "
    client._request_json("GET", "/measures")
    assert calls == [
        "/api/v1beta/projects/proj_a/measures",
        "/api/v1beta/measures",
        "/api/v1beta/measures",
    ]


@pytest.mark.parametrize("blank", BLANK_IDS)
def test_whitespace_core_metrics_http_refused_zero_calls(monkeypatch, blank):
    client, urls = _core_metrics(monkeypatch)
    client.config.project_id = blank
    for call in _core_calls(client):
        with pytest.raises(ClientError, match="project id is required"):
            call()
    assert urls == []


@pytest.mark.parametrize("blank", BLANK_IDS)
def test_whitespace_core_metrics_sender_refused_zero_calls(blank):
    client, calls = _core_sender()
    client.config.project_id = blank
    for call in _core_calls(client):
        with pytest.raises(ClientError, match="project id is required"):
            call()
    assert calls == []


def test_mutation_core_metrics_sender_gets_scoped_absolute_path():
    client, calls = _core_sender()
    client.config.project_id = " proj_b "
    client._request_json("GET", "/core-metrics/overview", project_required=True)
    client._request_json("GET", "/core-metrics/other")
    assert calls == [
        "/api/v1beta/projects/proj_b/core-metrics/overview",
        "/api/v1beta/projects/proj_b/core-metrics/other",
    ]


def test_mutation_core_metrics_sender_prescoped_other_project_refused():
    client, calls = _core_sender(PRESCOPED_A)
    client.config.project_id = "proj_b"
    for call in _core_calls(client):
        with pytest.raises(ClientError, match="different project"):
            call()
    assert calls == []


def test_retained_core_metrics_route_without_project_sends_root_path():
    client, calls = _core_sender()
    client.config.project_id = None
    client._request_json("GET", "/core-metrics/other")
    assert calls == ["/api/v1beta/core-metrics/other"]


# --- refusal happens before any credential or header read ---


@pytest.mark.parametrize("case", ["blank", "whitespace", "mismatched_prescoped"])
def test_observability_ingest_refused_before_credentials_are_read(monkeypatch, case):
    api_path = (
        PRESCOPED_A + "/observability" if case == "mismatched_prescoped" else None
    )
    client, opener = _observability(api_path) if api_path else _observability()
    client.config.project_id = {
        "blank": "",
        "whitespace": "   ",
        "mismatched_prescoped": "proj_b",
    }[case]
    header_reads: list[int] = []
    real = client.config.build_headers

    def recording_build_headers():
        header_reads.append(1)
        return real()

    monkeypatch.setattr(client.config, "build_headers", recording_build_headers)
    # Make the egress policy read the credential, as it does for scoped keys.
    monkeypatch.setattr(oo_egress, "scope_required", lambda *_a, **_k: True)
    with pytest.raises(ClientError):
        client._post_batch_sync([{"id": "t1"}])
    assert header_reads == []
    assert opener.urls == []
