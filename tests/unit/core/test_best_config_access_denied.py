"""A best config the backend refuses to the API key is an error, never a silent default."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
import requests

from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.cloud.client import CloudServiceError
from traigent.core.best_config_runtime import (
    CloudBestConfigAccessDeniedError,
    CloudPublishUnavailableReason,
)
from traigent.core.optimized_function import OptimizedFunction

FAKE_KEY = "tg_" + "x" * 61  # pragma: allowlist secret
SERVER_TEXT = "server text that must not be repeated"


def _response(status: int, code: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(
        {"success": False, "error_code": code, "message": SERVER_TEXT}
    ).encode()
    return response


@pytest.fixture
def answer(monkeypatch, tmp_path):
    """The real client and resolver over a stubbed HTTP answer."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "project_1")
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    client = BackendIntegratedClient(
        api_key=FAKE_KEY, base_url="https://api.example.com"
    )
    monkeypatch.setattr(
        "traigent.cloud.backend_client.get_backend_client", lambda **_: client
    )
    with patch.object(
        client.auth_manager.auth,
        "get_headers",
        AsyncMock(return_value={"X-API-Key": "stub"}),
    ):
        yield lambda status, code: monkeypatch.setattr(
            requests, "get", lambda *_a, **_k: _response(status, code)
        )


def _run(mode: str, *, strict: bool = False) -> OptimizedFunction:
    return OptimizedFunction(
        func=lambda text: text,
        configuration_space={"temperature": [0.1, 0.3]},
        config_id="answerer",
        best_config_source=mode,
        best_config_strict=strict,
        default_config={"temperature": 0.1},
    )


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("mode", ["cloud", "repo_then_cloud", "cloud_then_repo"])
@pytest.mark.parametrize(
    "code", ["RESOURCE_ACCESS_DENIED", "INSUFFICIENT_PERMISSIONS", "new_code"]
)
def test_a_refused_key_is_reported_in_every_source_mode(answer, mode, strict, code):
    answer(403, code)

    with pytest.raises(CloudBestConfigAccessDeniedError) as raised:
        _run(mode, strict=strict)

    assert raised.value.reason is CloudPublishUnavailableReason.KEY_LACKS_ACCESS
    assert "API key does not have access" in str(raised.value)
    assert SERVER_TEXT not in str(raised.value)


def test_the_refusal_names_the_closed_code(answer):
    answer(403, "RESOURCE_ACCESS_DENIED")
    with pytest.raises(CloudBestConfigAccessDeniedError) as raised:
        _run("repo_then_cloud")
    assert raised.value.details["http_summary"] == "HTTP 403 | resource_access_denied"


def test_an_absent_config_still_uses_the_default(answer):
    answer(404, "NOT_FOUND")
    assert _run("repo_then_cloud").current_config["temperature"] == 0.1


def test_an_optimization_only_refusal_is_not_blamed_on_the_key(answer):
    from traigent.cloud.backend_client import get_backend_client

    answer(403, "optimization_only")
    with pytest.raises(CloudServiceError):
        get_backend_client().fetch_best_config_sync("answerer")
