"""Typed measures are addressed under a project, with no address outside one."""

from __future__ import annotations

import io
import json

import pytest

from traigent.cloud.key_project import reset_answers
from traigent.evaluation import EvaluationClient, EvaluationConfig
from traigent.utils.exceptions import AuthenticationError, ProjectRequiredError

ORIGIN = "https://backend.example"
CONTEXT = f"{ORIGIN}/api/v1/auth/context"
CALLS = [
    lambda client: client.create_typed_measure({"label": "Quality"}),
    lambda client: client.update_typed_measure("measure_1", {"label": "Quality"}),
]


@pytest.fixture(autouse=True)
def _connected(monkeypatch):
    for name in ("TRAIGENT_OFFLINE_MODE", "TRAIGENT_OFFLINE", "TRAIGENT_MOCK_LLM"):
        monkeypatch.setenv(name, "false")
    for name in ("TRAIGENT_PROJECT_ID", "TRAIGENT_OPTIMIZATION_ONLY"):
        monkeypatch.delenv(name, raising=False)
    reset_answers()
    yield
    reset_answers()


class _Backend:
    def __init__(self, monkeypatch) -> None:
        self.bound: str | None = "key_project"
        self.status = 200
        self.requests: list[str] = []
        backend = self

        class Response(io.BytesIO):
            status = 200

        def open_request(http_request, *, timeout):
            url = http_request.full_url
            backend.requests.append(url)
            if url == CONTEXT:
                response = Response(
                    json.dumps(
                        {"data": {"credential": {"bound_project_id": backend.bound}}}
                    ).encode()
                )
                response.status = backend.status
                return response
            return Response(json.dumps({"id": "measure_1"}).encode())

        monkeypatch.setattr("traigent.evaluation.client.open_no_redirect", open_request)


@pytest.fixture
def backend(monkeypatch):
    return _Backend(monkeypatch)


def _client(project_id=None, **options) -> EvaluationClient:
    config = EvaluationConfig(
        backend_origin=ORIGIN,
        api_key="test-key",  # pragma: allowlist secret
        project_id=project_id,
    )
    return EvaluationClient(config, **options)


@pytest.mark.parametrize(
    ("call", "suffix"), zip(CALLS, ["", "/measure_1"], strict=True)
)
def test_configured_project_addresses_the_measure(backend, call, suffix):
    call(_client("alpha"))
    assert backend.requests == [f"{ORIGIN}/api/v1/projects/alpha/measures{suffix}"]


@pytest.mark.parametrize(
    ("call", "suffix"), zip(CALLS, ["", "/measure_1"], strict=True)
)
def test_project_of_the_key_addresses_the_measure(backend, call, suffix):
    client = _client()
    call(client)
    call(client)
    measure = f"{ORIGIN}/api/v1/projects/key_project/measures{suffix}"
    assert backend.requests == [CONTEXT, measure, measure]


@pytest.mark.parametrize("call", CALLS)
def test_a_key_without_a_project_sends_no_measure_request(backend, call):
    backend.bound = None
    with pytest.raises(ProjectRequiredError, match="project id is required"):
        call(_client())
    assert backend.requests == [CONTEXT]


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_sends_no_measure_request(backend, status):
    backend.status = status
    with pytest.raises(AuthenticationError, match="refused this credential"):
        CALLS[0](_client())
    assert backend.requests == [CONTEXT]


@pytest.mark.parametrize("switch", ["TRAIGENT_MOCK_LLM", "TRAIGENT_OPTIMIZATION_ONLY"])
def test_nothing_is_asked_when_the_question_is_off(backend, monkeypatch, switch):
    monkeypatch.setenv(switch, "true")
    with pytest.raises(ProjectRequiredError, match="project id is required"):
        CALLS[0](_client())
    assert backend.requests == []


def test_a_custom_sender_without_a_project_is_not_used(backend):
    sent: list[str] = []
    client = _client(request_sender=lambda method, path, payload: sent.append(path))
    with pytest.raises(ProjectRequiredError, match="project id is required"):
        CALLS[0](client)
    assert sent == [] and backend.requests == []
