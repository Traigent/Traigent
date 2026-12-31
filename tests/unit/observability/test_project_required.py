"""The observability client sends nothing without a project."""

from __future__ import annotations

import io
import json
from unittest import mock

import pytest

from traigent.cloud.key_project import reset_answers
from traigent.observability import client as client_mod
from traigent.observability.client import ObservabilityClient
from traigent.observability.config import ObservabilityConfig
from traigent.utils.exceptions import ClientError, ProjectRequiredError

ORIGIN = "https://obs.example.com"


class _Resp:
    status = 200

    def __enter__(self):
        self._unread = json.dumps({"data": {}}).encode()
        return self

    def __exit__(self, *args):
        return False

    def read(self, amount: int = -1) -> bytes:
        if amount < 0:
            amount = len(self._unread)
        chunk, self._unread = self._unread[:amount], self._unread[amount:]
        return chunk


def _client(**config) -> ObservabilityClient:
    cfg = ObservabilityConfig(
        backend_origin=ORIGIN,
        api_key="test-key",  # pragma: allowlist secret
        enable_atexit_flush=False,
        offline_mode=False,
        **config,
    )
    client = ObservabilityClient(cfg)
    client._http_opener = mock.MagicMock()
    client._http_opener.open.return_value = _Resp()
    return client


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TRAIGENT_ENV", "development")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.delenv("TRAIGENT_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_request_without_project_raises_and_sends_nothing(blank):
    client = _client(project_id=blank)
    with pytest.raises(ProjectRequiredError):
        client._request_json("GET", "/traces")
    assert client._http_opener.open.call_count == 0


def test_request_without_project_never_reaches_a_request_sender():
    sender = mock.MagicMock()
    cfg = ObservabilityConfig(backend_origin=ORIGIN, api_key="k", project_id=None)
    client = ObservabilityClient(cfg, request_sender=sender)
    with pytest.raises(ProjectRequiredError):
        client._request_json("GET", "/traces")
    sender.assert_not_called()


def test_project_required_error_is_a_client_error_and_not_retried():
    err = ProjectRequiredError("x")
    assert isinstance(err, ClientError)
    from traigent.utils.retry import CLOUD_API_RETRY_CONFIG, RetryHandler

    assert RetryHandler(CLOUD_API_RETRY_CONFIG)._should_retry(err, 1) is False


def _key_without_project(monkeypatch, client) -> None:
    """The backend answers that the API key is not tied to one project."""
    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
    monkeypatch.setattr(
        client_mod.oo_egress, "_trace_egress_decision", lambda *a, **k: True
    )
    answer = mock.MagicMock()
    answer.__enter__.return_value.status = 200
    answer.__enter__.return_value.read.return_value = json.dumps(
        {"data": {"credential": {"bound_project_id": None}}}
    ).encode()
    client._http_opener.open.return_value = answer
    reset_answers()


def _sent(client) -> list[tuple[str, object]]:
    return [
        (call.args[0].full_url, call.args[0].data)
        for call in client._http_opener.open.call_args_list
    ]


QUESTION_ONLY = [(f"{ORIGIN}/api/v1/auth/context", None)]


def test_ingest_without_project_sends_no_body(monkeypatch):
    client = _client(project_id=None)
    _key_without_project(monkeypatch, client)
    result = client._post_batch_sync([{"trace_id": "t1"}])
    assert result.reason == "project_id_required"
    assert _sent(client) == QUESTION_ONLY


def test_flush_without_project_reports_failure_and_sends_nothing(monkeypatch):
    client = _client(project_id=None)
    _key_without_project(monkeypatch, client)
    trace_id = client.start_trace("t", trace_id="trace_np_1")
    client.end_trace(trace_id)
    result = client.flush()
    assert _sent(client) == QUESTION_ONLY
    assert result.success is False
    assert result.items_sent == 0


def test_request_with_project_uses_exact_project_address():
    client = _client(project_id="proj_a")
    client._request_json("GET", "/traces?page=2")
    http_request = client._http_opener.open.call_args.args[0]
    assert (
        http_request.full_url
        == f"{ORIGIN}/api/v1beta/projects/proj_a/observability/traces?page=2"
    )
    assert http_request.get_method() == "GET"
    assert http_request.get_header("X-api-key") == "test-key"


def test_explicit_project_wins_over_environment(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    assert _client(project_id="proj_cfg").config.project_id == "proj_cfg"
    assert _client().config.project_id == "proj_env"


def test_explicit_blank_does_not_fall_back_to_environment(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    client = _client(project_id="")
    with pytest.raises(ProjectRequiredError):
        client._request_json("GET", "/traces")
    assert client._http_opener.open.call_count == 0


def test_project_header_or_query_does_not_change_the_segment():
    client = _client(project_id="proj_a", extra_headers={"X-Project-Id": "proj_other"})
    client._request_json("GET", "/traces?project_id=proj_other")
    http_request = client._http_opener.open.call_args.args[0]
    assert "/projects/proj_a/observability/traces" in http_request.full_url
    assert "/proj_other/" not in http_request.full_url.split("?")[0]


def test_request_parity_only_path_differs_between_calls():
    client = _client(project_id="proj_a")
    client._request_json("PUT", "/traces/t1/feedback", {"rating": "up"})
    http_request = client._http_opener.open.call_args.args[0]
    assert http_request.get_method() == "PUT"
    assert json.loads(io.BytesIO(http_request.data).read()) == {"rating": "up"}
    assert http_request.full_url.startswith(ORIGIN)
