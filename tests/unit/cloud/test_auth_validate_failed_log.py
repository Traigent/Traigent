"""The ``auth.api_key.validate_failed`` warning logs a closed reason category.

The category must come from the HTTP status or a fixed token, never from
response body text, the API key, or the backend URL.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from traigent.cloud.auth import (
    _VALIDATE_FAILED_REASON_CATEGORIES,
    AuthCredentials,
    AuthManager,
    AuthMode,
    _BackendKeyValidationFailure,
    _validate_failed_reason_category,
)
from traigent.core.session_types import SessionCreationFailureDetail

pytestmark = pytest.mark.backend_online

EVENT = "auth.api_key.validate_failed"
API_KEY = "tg_" + "k" * 61  # pragma: allowlist secret
CANARY = "CANARY-7f3a9c-patient-record"
BACKEND_HOST = "backend.example.test"
BACKEND_URL = f"https://{BACKEND_HOST}"


@pytest.fixture(autouse=True)
def _enable_backend_validation(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv("ENVIRONMENT", "production")

    def _resolve_public_backend(_host, _port, *_args, **_kwargs):
        return [(0, 0, 0, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(
        "traigent.cloud.url_security.socket.getaddrinfo",
        _resolve_public_backend,
    )


class _FakeResponse:
    def __init__(self, status: int, body: str):
        self.status = status
        self.headers: dict[str, str] = {}
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def json(self, content_type=None):  # noqa: ARG002
        return json.loads(self._body)

    async def text(self):
        return self._body


class _FakeSession:
    def __init__(self, status: int | None, body: str, error: Exception | None):
        self._status = status
        self._body = body
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def post(self, url, headers=None, **kwargs):  # noqa: ARG002
        if self._error is not None:
            raise self._error
        assert self._status is not None
        return _FakeResponse(self._status, self._body)


def _patch_aiohttp(
    status: int | None, body: str = "{}", error: Exception | None = None
):
    fake_aiohttp = MagicMock()
    fake_aiohttp.ClientSession = MagicMock(
        return_value=_FakeSession(status, body, error)
    )
    fake_aiohttp.ClientTimeout = MagicMock()
    return patch("traigent.cloud.auth.aiohttp", fake_aiohttp)


def _echo_body(*, with_expired: bool) -> str:
    message = f"key {API_KEY} rejected for {BACKEND_URL}: {CANARY}"
    if with_expired:
        message += " expired"
    return json.dumps({"error": "unauthorized", "message": message})


async def _failed_record(
    caplog: pytest.LogCaptureFixture, status: int | None, body: str, error=None
) -> logging.LogRecord:
    manager = AuthManager()
    manager.config.backend_base_url = BACKEND_URL
    credentials = AuthCredentials(mode=AuthMode.API_KEY, api_key=API_KEY)
    caplog.set_level(logging.DEBUG)
    with _patch_aiohttp(status, body, error):
        result = await manager.authenticate_with_result(credentials)
    assert result.success is False
    records = [r for r in caplog.records if r.getMessage() == EVENT]
    assert len(records) == 1, "expected exactly one validate_failed record"
    return records[0]


def _assert_closed(record: logging.LogRecord, expected: str) -> None:
    assert getattr(record, "reason_category", None) == expected
    assert record.reason_category in _VALIDATE_FAILED_REASON_CATEGORIES
    assert not hasattr(record, "reason")
    texts = [record.getMessage()]
    texts.extend(str(v) for v in vars(record).values())
    for secret, name in (
        (CANARY, "canary"),
        (API_KEY, "key"),
        (BACKEND_URL, "backend url"),
        (BACKEND_HOST, "backend host"),
    ):
        assert not any(secret in t for t in texts), f"{name} leaked"


@pytest.mark.asyncio
async def test_401_with_expired_body_logs_unauthorized(caplog):
    record = await _failed_record(caplog, 401, _echo_body(with_expired=True))
    _assert_closed(record, "unauthorized")


@pytest.mark.asyncio
async def test_401_without_expired_body_logs_unauthorized(caplog):
    record = await _failed_record(caplog, 401, _echo_body(with_expired=False))
    _assert_closed(record, "unauthorized")


@pytest.mark.asyncio
async def test_503_logs_server_error(caplog):
    body = json.dumps({"message": f"{CANARY} {API_KEY} {BACKEND_URL}"})
    record = await _failed_record(caplog, 503, body)
    _assert_closed(record, "server_error")


@pytest.mark.asyncio
async def test_transport_error_logs_transport_error(caplog):
    error = ConnectionError(f"{CANARY} {API_KEY} {BACKEND_URL}")
    record = await _failed_record(caplog, None, "{}", error)
    _assert_closed(record, "transport_error")


# Characterization of the failure-category mapper and the returned reason texts.

_EXACT_CASES = [
    ("backend reported key invalid", "key_reported_invalid"),
    ("backend returned non-JSON success body", "non_json_body"),
    ("backend validation timed out", "timeout"),
    ("backend URL not configured", "backend_url_unavailable"),
    ("requests library not available for backend validation", "requests_missing"),
    ("backend offline mode enabled", "egress_disabled"),
    ("backend egress disabled", "egress_disabled"),
]


def _structured(text: str, status) -> _BackendKeyValidationFailure:
    return _BackendKeyValidationFailure(
        text,
        session_creation_failure=SessionCreationFailureDetail(status_code=status),
    )


@pytest.mark.parametrize(("text", "expected"), _EXACT_CASES)
def test_plain_reason_exact_texts(text, expected):
    assert _validate_failed_reason_category(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("transport error: ConnectionError", "transport_error"),
        ("transport error: x", "transport_error"),
        ("backend URL unavailable: x", "backend_url_unavailable"),
        ("something else entirely", "other"),
        ("", "other"),
        ("transport error:", "other"),
    ],
)
def test_plain_reason_prefix_and_unknown(text, expected):
    assert _validate_failed_reason_category(text) == expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "unauthorized"),
        (403, "forbidden"),
        (429, "rate_limited"),
        (500, "server_error"),
        (503, "server_error"),
        (400, "http_error"),
        (404, "http_error"),
    ],
)
def test_structured_failure_status_categories(status, expected):
    assert _validate_failed_reason_category(_structured("whatever", status)) == expected


@pytest.mark.parametrize("status", [True, None])
def test_structured_failure_without_usable_status_is_exact_only(status):
    assert (
        _validate_failed_reason_category(
            _structured("backend validation timed out", status)
        )
        == "timeout"
    )
    assert _validate_failed_reason_category(_structured("unknown text", status)) == (
        "other"
    )


def test_structured_failure_without_detail_is_exact_only():
    failure = _BackendKeyValidationFailure("backend reported key invalid")
    assert _validate_failed_reason_category(failure) == "key_reported_invalid"


def test_structured_failure_does_not_use_prefix_matching():
    failure = _BackendKeyValidationFailure("transport error: sample")
    assert _validate_failed_reason_category(failure) == "other"
    assert _validate_failed_reason_category("transport error: sample") == (
        "transport_error"
    )


def _async_manager() -> AuthManager:
    manager = AuthManager()
    manager.config.backend_base_url = BACKEND_URL
    return manager


@pytest.mark.asyncio
async def test_async_validation_timeout_reason_text():
    with _patch_aiohttp(None, error=TimeoutError()):
        reason = await _async_manager()._validate_api_key_with_backend(API_KEY)
    assert reason == "backend validation timed out"


@pytest.mark.asyncio
async def test_async_validation_non_json_success_reason_text():
    with _patch_aiohttp(200, body="<html>not json</html>"):
        reason = await _async_manager()._validate_api_key_with_backend(API_KEY)
    assert reason == "backend returned non-JSON success body"


def _sync_call(post):
    manager = AuthManager()
    with patch("requests.post", post):
        return manager._validate_api_key_with_backend_sync(
            f"{BACKEND_URL}/api/v1/keys/validate",
            {"X-API-Key": API_KEY},
            {"api_key": API_KEY},
        )


def test_sync_validation_timeout_reason_text():
    import requests

    def _post(*_args, **_kwargs):
        raise requests.Timeout("slow")

    assert _sync_call(_post) == "backend validation timed out"


def test_sync_validation_non_json_success_reason_text():
    def _post(*_args, **_kwargs):
        response = MagicMock()
        response.status_code = 200
        response.headers = {}
        response.json.side_effect = ValueError("not json")
        return response

    assert _sync_call(_post) == "backend returned non-JSON success body"
