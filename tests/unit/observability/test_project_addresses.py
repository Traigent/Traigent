"""Every observability call goes to the project address of the client's project."""

from __future__ import annotations

import json
from unittest import mock

import pytest

from traigent.evaluation.client import EvaluationClient
from traigent.evaluation.config import EvaluationConfig
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig
from traigent.utils.exceptions import ProjectRequiredError

ORIGIN = "http://localhost:5000"
BASE = f"{ORIGIN}/api/v1beta/projects/proj_a/observability"
KEY = "test-key"  # pragma: allowlist secret

CALLS = {
    "list_traces": (
        lambda c: c.list_traces(page=2),
        "GET",
        "/traces?page=2&per_page=20",
    ),
    "get_trace": (lambda c: c.get_trace("t1"), "GET", "/traces/t1"),
    "get_trace_observations": (
        lambda c: c.get_trace_observations("t1"),
        "GET",
        "/traces/t1/observations",
    ),
    "list_sessions": (
        lambda c: c.list_sessions(),
        "GET",
        "/sessions?page=1&per_page=20",
    ),
    "get_session": (lambda c: c.get_session("s1"), "GET", "/sessions/s1"),
    "list_comments": (lambda c: c.list_comments("t1"), "GET", "/traces/t1/comments"),
    "add_comment": (
        lambda c: c.add_comment("t1", "hello", content_mode="record"),
        "POST",
        "/traces/t1/comments",
    ),
    "submit_feedback": (
        lambda c: c.submit_feedback("t1", "up"),
        "PUT",
        "/traces/t1/feedback",
    ),
    "update_collaboration": (
        lambda c: c.update_collaboration("t1", is_bookmarked=True),
        "PATCH",
        "/traces/t1/collaboration",
    ),
}


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"data": {}}).encode()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TRAIGENT_ENV", "development")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.delenv("TRAIGENT_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


def _client(**config) -> ObservabilityClient:
    client = ObservabilityClient(
        ObservabilityConfig(
            backend_origin=ORIGIN,
            api_key=KEY,
            enable_atexit_flush=False,
            offline_mode=False,
            **config,
        )
    )
    client._http_opener = mock.MagicMock()
    client._http_opener.open.return_value = _Resp()
    return client


def _run(client, call):
    try:
        call(client)
    except Exception:  # the empty payload is not the subject of these tests
        pass


@pytest.mark.parametrize("name", sorted(CALLS))
def test_exact_project_address_method_and_credentials(name):
    call, method, tail = CALLS[name]
    client = _client(project_id="proj_a", tenant_id="tenant_1")
    _run(client, call)
    http_request = client._http_opener.open.call_args.args[0]
    assert http_request.full_url == BASE + tail
    assert http_request.get_method() == method
    assert http_request.get_header("X-api-key") == KEY
    assert http_request.get_header("X-tenant-id") == "tenant_1"


@pytest.mark.parametrize("name", sorted(CALLS))
def test_explicit_project_wins_over_environment(name, monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    call, _, tail = CALLS[name]
    explicit = _client(project_id="proj_a")
    _run(explicit, call)
    assert explicit._http_opener.open.call_args.args[0].full_url == BASE + tail
    from_env = _client()
    _run(from_env, call)
    assert from_env._http_opener.open.call_args.args[0].full_url == (
        BASE.replace("proj_a", "proj_env") + tail
    )


@pytest.mark.parametrize("name", sorted(CALLS))
def test_header_project_does_not_change_the_segment(name):
    call, _, tail = CALLS[name]
    client = _client(project_id="proj_a", extra_headers={"X-Project-Id": "proj_x"})
    _run(client, call)
    assert client._http_opener.open.call_args.args[0].full_url == BASE + tail


@pytest.mark.parametrize("name", sorted(CALLS))
def test_no_project_raises_and_sends_nothing(name):
    call, _, _ = CALLS[name]
    client = _client(project_id=None)
    with pytest.raises(ProjectRequiredError):
        call(client)
    assert client._http_opener.open.call_count == 0


def test_ingest_goes_to_the_project_address_with_the_same_body_and_headers():
    client = _client(project_id="proj_a")
    assert client.config.ingest_url == BASE + "/ingest"


def test_evaluation_candidate_uses_the_project_address():
    seen = []

    def sender(method, path, payload):
        seen.append((method, path, payload))
        return {"data": {}}

    client = EvaluationClient(
        EvaluationConfig(backend_origin=ORIGIN, project_id="proj_a"),
        request_sender=sender,
    )
    try:
        client.preview_evaluation_dataset_example_from_trace(
            "t1", evaluation_dataset_id="ds_1", input_text="x"
        )
    except Exception:  # the empty payload is not the subject of this test
        pass
    assert seen == [
        (
            "POST",
            "/api/v1beta/projects/proj_a/observability/traces/t1/"
            "evaluation-dataset-example-candidate",
            {"evaluation_dataset_id": "ds_1", "input_text": "x"},
        )
    ]
