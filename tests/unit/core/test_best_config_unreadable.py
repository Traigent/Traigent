"""A published best config that cannot be read is reported, not silently replaced."""

from __future__ import annotations

import json
import logging
from unittest.mock import AsyncMock, patch

import pytest
import requests

from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.core import config_state_manager
from traigent.core.optimized_function import OptimizedFunction

FAKE_KEY = "tg_" + "x" * 61  # pragma: allowlist secret
SERVER_TEXT = "server text that must not be repeated"
NOT_USED = "Published best config NOT used"


def _response(status: int, body: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body
    return response


def _error_body(code: str) -> bytes:
    return json.dumps(
        {"success": False, "error_code": code, "message": SERVER_TEXT}
    ).encode()


@pytest.fixture
def answer(monkeypatch, tmp_path):
    """The real client and resolver over a stubbed HTTP answer."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_1")
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    monkeypatch.setattr(config_state_manager, "_UNUSED_PUBLISHED_CONFIG_WARNED", set())
    client = BackendIntegratedClient(
        api_key=FAKE_KEY, base_url="https://api.example.com"
    )
    client.max_retries = 0
    monkeypatch.setattr(
        "traigent.cloud.backend_client.get_backend_client", lambda **_: client
    )

    def serve(status: int = 200, body: bytes = b"", error: Exception | None = None):
        def fake_get(*_args, **_kwargs):
            if error is not None:
                raise error
            return _response(status, body)

        monkeypatch.setattr(requests, "get", fake_get)

    with patch.object(
        client.auth_manager.auth,
        "get_headers",
        AsyncMock(return_value={"X-API-Key": "stub"}),
    ):
        yield serve


def answerer(text: str) -> str:
    return text


def _load(mode: str = "repo_then_cloud") -> OptimizedFunction:
    return OptimizedFunction(
        func=answerer,
        configuration_space={"temperature": [0.1, 0.3]},
        config_id="answerer",
        best_config_source=mode,
        default_config={"temperature": 0.1},
    )


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if NOT_USED in r.getMessage()]


@pytest.mark.parametrize("mode", ["repo_then_cloud", "cloud_then_repo"])
@pytest.mark.parametrize(
    ("served", "reason"),
    [
        (
            {"status": 500, "body": _error_body("internal_error")},
            "HTTP 500 | internal_error",
        ),
        (
            {"status": 503, "body": _error_body("service_unavailable")},
            "HTTP 503 | service_unavailable",
        ),
        (
            {"status": 200, "body": b"<html>" + SERVER_TEXT.encode()},
            "unreadable answer",
        ),
        ({"status": 200, "body": b"{}"}, "unreadable answer"),
        (
            {"error": requests.exceptions.Timeout(SERVER_TEXT)},
            "no answer (timeout or connection failure)",
        ),
    ],
    ids=["server_error", "unavailable", "not_json", "empty_answer", "timeout"],
)
def test_the_default_is_used_and_said_once(answer, caplog, mode, served, reason):
    answer(**served)

    with caplog.at_level(logging.WARNING):
        first = _load(mode)
        second = _load(mode)

    assert first.current_config["temperature"] == 0.1
    assert second.current_config["temperature"] == 0.1
    messages = _warnings(caplog)
    assert len(messages) == 1
    assert reason in messages[0]
    assert "answerer" in messages[0]
    assert SERVER_TEXT not in caplog.text


def test_another_reason_is_said_again(answer, caplog):
    with caplog.at_level(logging.WARNING):
        answer(status=500, body=_error_body("internal_error"))
        _load()
        answer(error=requests.exceptions.ConnectionError())
        _load()

    assert len(_warnings(caplog)) == 2


def test_no_published_config_is_not_reported(answer, caplog):
    answer(status=404, body=_error_body("not_found"))

    with caplog.at_level(logging.WARNING):
        _load()

    assert _warnings(caplog) == []
