"""``BackendIntegratedClient.request_identity_completion``: one closed request."""

from __future__ import annotations

import io
import time
from typing import Any

import pytest
import requests

from traigent.cloud import backend_client
from traigent.cloud.auth import AuthManager
from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.cloud.client import CloudEgressBlockedError
from traigent.utils import optimization_only_egress as oo
from traigent.utils.bounded_read import MAX_RESPONSE_BYTES_ENV

_KEY = "tg_" + "z" * 61  # pragma: allowlist secret


class _Response:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status_code = status
        self.headers: dict[str, str] = {}
        self.text = ""
        self._body = body

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no body")
        return self._body


def _client(
    monkeypatch: pytest.MonkeyPatch, answer: Any, **options: Any
) -> tuple[BackendIntegratedClient, list[tuple[str, dict[str, Any]]]]:
    async def _accept(_self: Any, _api_key: str) -> None:
        return None

    sent: list[tuple[str, dict[str, Any]]] = []

    def _post(url: str, **kwargs: Any) -> Any:
        sent.append((url, kwargs))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept)
    monkeypatch.setattr(requests.Session, "post", staticmethod(_post))
    return BackendIntegratedClient(api_key=_KEY, **options), sent


def test_one_bodyless_post_with_the_project_and_no_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, sent = _client(
        monkeypatch,
        _Response(200, {"record_state": "complete"}),
        project_id="proj-1",
    )
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj-from-env")

    assert client.request_identity_completion("a/b", 10.0) == (True, 200, "complete")

    ((url, kwargs),) = sent
    assert url == f"{client.api_base_url}/sessions/a%2Fb/identity-binding/complete"
    assert set(kwargs) == {"headers", "timeout", "allow_redirects", "stream"}
    assert kwargs["allow_redirects"] is False
    assert 0 < kwargs["timeout"] <= 10.0
    assert kwargs["headers"]["X-Project-Id"] == "proj-1"
    assert any(value.endswith(_KEY) for value in kwargs["headers"].values())


@pytest.mark.parametrize(
    "response,expected",
    [
        (
            _Response(200, {"success": True, "data": {"record_state": "draft"}}),
            (True, 200, "draft"),
        ),
        (
            _Response(200, {"success": False, "data": {"record_state": "complete"}}),
            (True, 200, None),
        ),
        (_Response(200, {"record_state": "other"}), (True, 200, None)),
        (_Response(200, ["complete"]), (True, 200, None)),
        (_Response(200), (True, 200, None)),
        (_Response(302), (True, 302, None)),
        (_Response(409, {"record_state": "complete"}), (True, 409, None)),
    ],
)
def test_the_answer_is_reduced_to_closed_values(
    monkeypatch: pytest.MonkeyPatch, response: _Response, expected: tuple[Any, ...]
) -> None:
    client, _sent = _client(monkeypatch, response)
    assert client.request_identity_completion("s-1", 10.0) == expected


@pytest.mark.parametrize(
    "error,expected",
    [
        (requests.ConnectionError("x"), (True, None, None)),
        (requests.Timeout("x"), (True, None, None)),
        (RuntimeError("x"), (True, 0, None)),
    ],
)
def test_a_transport_error_is_told_apart(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: tuple[Any, ...]
) -> None:
    client, _sent = _client(monkeypatch, error)
    assert client.request_identity_completion("s-1", 10.0) == expected


def _streamed(status: int, body: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.raw = io.BytesIO(body)
    return response


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (200, b'{"record_state": "complete"}', (True, 200, "complete")),
        (
            200,
            b'{"record_state": "complete", "x": "' + b"a" * 4096 + b'"}',
            (True, 0, None),
        ),
        (409, b"a" * 4096, (True, 409, None)),
        (200, b'{"x":' + b"[" * 400 + b"]" * 400 + b"}", (True, 200, None)),
    ],
    ids=["read", "too-large", "too-large-refusal", "too-deep"],
)
def test_the_answer_is_read_within_the_response_limits(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    body: bytes,
    expected: tuple[Any, ...],
) -> None:
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "1024")
    response = _streamed(status, body)
    client, sent = _client(monkeypatch, response)

    assert client.request_identity_completion("s-1", 10.0) == expected

    assert sent[0][1]["stream"] is True


def test_nothing_is_sent_once_egress_is_forbidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, sent = _client(monkeypatch, _Response(200))
    client.no_egress = True
    with pytest.raises(CloudEgressBlockedError):
        client.request_identity_completion("s-1", 10.0)
    assert sent == []


def test_optimization_only_allows_the_route_without_a_body_only() -> None:
    url = "https://api.example.test/api/v1/sessions/s-1/identity-binding/complete"
    assert oo.enforce_outgoing("POST", url, {}, None, explicit=True) is None
    with pytest.raises(oo.OptimizationOnlyRefusal):
        oo.enforce_outgoing("POST", url, {}, b'{"a":"b"}', explicit=True)


def test_nothing_is_sent_once_preflight_used_up_the_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, sent = _client(monkeypatch, _Response(200))
    monkeypatch.setattr(
        backend_client, "preflight_requests", lambda *_a, **_k: time.sleep(0.1)
    )

    assert client.request_identity_completion("s-1", 0.05) == (False, None, None)
    assert sent == []
