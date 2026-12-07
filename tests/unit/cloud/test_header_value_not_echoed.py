"""A header value (API key, project id) never reaches an error message or a log line.

``http.client`` and ``requests`` quote an offending header value in their errors; the
SDK must surface a fixed message that names only the header.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

import pytest
import requests

import traigent.cloud.benchmark_client as bc_module
from traigent.cloud.auth import AuthManager
from traigent.cloud.benchmark_client import (
    _INVALID_HEADER_TEXT,
    BenchmarkClient,
    BenchmarkClientConfig,
)
from traigent.utils.exceptions import ClientError

pytestmark = pytest.mark.backend_online

SECRET = "sk-LEAKCANARY"  # pragma: allowlist secret
BAD_KEY = SECRET + "\nX-Injected: 1"


def _client(api_key: str, tenant_id: str | None = None) -> BenchmarkClient:
    return BenchmarkClient(
        BenchmarkClientConfig(
            backend_origin="http://127.0.0.1:1",
            api_key=api_key,
            tenant_id=tenant_id,
            project_id=None,
        )
    )


def _generate(client: BenchmarkClient) -> None:
    client.generate_sync(description="qa", count=1, use_case="question-answering")


def _raised(call) -> BaseException:
    """Run ``call`` and return what it raised, so no raw exception reaches pytest."""
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 - captured on purpose
        return exc
    pytest.fail("no exception raised")


def _expect_client_error(call, canaries: tuple[str, ...]) -> ClientError:
    """Assert with fixed messages only; never interpolate the exception."""
    exc = _raised(call)
    leaked = any(canary in str(exc) for canary in canaries)
    assert not leaked, "canary echoed"
    is_client_error = isinstance(exc, ClientError)
    assert is_client_error, "expected ClientError"
    return exc


def test_benchmark_invalid_api_key_header_is_not_echoed_real_http_client(monkeypatch):
    """The real ``http.client`` validation runs before any connection is attempted."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    error = _expect_client_error(lambda: _generate(_client(BAD_KEY)), (SECRET,))

    msg = str(error)
    found = SECRET in msg or "X-Injected" in msg
    assert not found, "secret value present in error text"
    names_header = "X-API-Key" in msg
    assert names_header, "fixed message does not name the header"
    cause_detached = error.__cause__ is None
    context_detached = error.__context__ is None
    context_suppressed = error.__suppress_context__ is True
    assert cause_detached, "__cause__ not detached"
    assert context_detached, "__context__ not detached"
    assert context_suppressed, "__context__ not suppressed"


def test_benchmark_invalid_tenant_header_is_not_echoed(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    error = _expect_client_error(
        lambda: _generate(_client("k", tenant_id="tenant-LEAKCANARY\nX: 1")),
        ("LEAKCANARY",),
    )

    found = "LEAKCANARY" in str(error)
    assert not found, "secret value present in error text"


def test_benchmark_non_latin1_header_is_not_echoed(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    error = _expect_client_error(
        lambda: _generate(_client(SECRET + "☃")), (SECRET, "☃")
    )

    msg = str(error)
    found = SECRET in msg or "☃" in msg or "position" in msg
    assert not found, "rejected value, character or position present in error text"
    has_fixed = msg == _INVALID_HEADER_TEXT
    assert has_fixed, "error text is not the fixed message"
    cause_detached = error.__cause__ is None
    context_detached = error.__context__ is None
    assert cause_detached, "__cause__ not detached"
    assert context_detached, "__context__ not detached"


def test_benchmark_plain_value_error_from_the_opener_propagates(monkeypatch):
    """Only http.client's header-value rejection is rewritten; other errors are not."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    err = ValueError("something else went wrong")
    with (
        patch.object(bc_module, "open_no_redirect", side_effect=err),
        pytest.raises(ValueError) as info,
    ):
        _generate(_client("k"))

    assert not isinstance(info.value, ClientError)
    assert info.value is err


def test_benchmark_malformed_proxy_url_keeps_its_own_diagnostic(monkeypatch):
    """A bad proxy URL raised by the urllib opener is not a header rejection."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv("ENVIRONMENT", "development")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http:/no-authority")
    with pytest.raises(ValueError) as info:
        _generate(_client("k"))

    assert not isinstance(info.value, ClientError)
    assert "proxy URL with no authority" in str(info.value)


def test_header_name_rejection_is_not_treated_as_a_value_rejection():
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", 1)
    conn.putrequest("GET", "/")
    with pytest.raises(ValueError) as info:
        conn.putheader("Bad:Name", "v")

    assert not bc_module._is_header_value_rejection(info.value)


def test_benchmark_malformed_json_response_is_not_swallowed(monkeypatch):
    """The boundary catch must not turn a bad response body into a header error."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")

    class _Resp:
        def read(self):
            return b"{not json"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    with (
        patch.object(bc_module, "open_no_redirect", return_value=_Resp()),
        pytest.raises(ValueError) as info,
    ):
        _generate(_client("k"))

    assert not isinstance(info.value, ClientError)
    expected = _json_diagnostic("{not json")
    seen = []
    link = info.value
    while link is not None and len(seen) < 10:
        seen.append(link)
        link = link.__cause__
    parser_msgs = [e.msg for e in seen if isinstance(e, json.JSONDecodeError)]
    has_parser_error = bool(parser_msgs)
    assert has_parser_error, "parser JSONDecodeError not in the exception chain"
    msg_kept = parser_msgs[0] == expected
    assert msg_kept, "parser diagnostic message was altered"


def _json_diagnostic(text: str) -> str:
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        return exc.msg
    pytest.fail("input unexpectedly parsed")


def test_requests_fallback_validation_log_does_not_echo_the_key(caplog):
    manager = AuthManager()
    manager.config.backend_base_url = "https://backend.example.test"
    api_key = "tg_" + SECRET  # pragma: allowlist secret
    err = requests.exceptions.InvalidHeader(
        f"Invalid return character or leading space in header: X-API-Key={api_key!r}"
    )

    with (
        patch("requests.post", side_effect=err),
        caplog.at_level(logging.DEBUG, logger="traigent.cloud.auth"),
    ):
        reason = manager._validate_api_key_with_backend_sync(
            "https://backend.example.test/api/v1/keys/validate",
            {"X-API-Key": api_key},
            {"api_key": api_key},
        )

    assert reason == "transport error: InvalidHeader"
    text = "\n".join(
        record.getMessage() + repr(getattr(record, "error", ""))
        for record in caplog.records
    )
    found = SECRET in text
    assert not found, "secret value present in log text"


def _public_auth_manager() -> AuthManager:
    manager = AuthManager()
    manager.config.backend_base_url = "https://backend.example.test"
    return manager


def _log_text(caplog) -> str:
    return "\n".join(
        record.getMessage() + repr(getattr(record, "error", ""))
        for record in caplog.records
    )


async def test_async_thread_boundary_catch_logs_exception_type_only(caplog):
    """auth.py thread-boundary catch around the requests fallback executor."""
    manager = _public_auth_manager()
    api_key = "tg_" + SECRET + "x" * 40  # pragma: allowlist secret
    err = RuntimeError(f"Invalid header value {api_key!r}")

    with (
        patch("traigent.cloud.auth.AIOHTTP_AVAILABLE", False),
        patch.object(manager, "_validate_api_key_with_backend_sync", side_effect=err),
        caplog.at_level(logging.DEBUG, logger="traigent.cloud.auth"),
    ):
        reason = await manager._validate_api_key_with_backend(api_key)

    assert reason == "transport error: RuntimeError"
    text = _log_text(caplog)
    found = SECRET in text
    assert not found, "secret value present in log text"


async def test_async_aiohttp_catch_logs_exception_type_only(caplog):
    """auth.py aiohttp-path catch around the validation POST."""
    manager = _public_auth_manager()
    api_key = "tg_" + SECRET + "x" * 40  # pragma: allowlist secret
    err = ValueError(f"Invalid header value {api_key!r}")

    with (
        patch("traigent.cloud.auth.AIOHTTP_AVAILABLE", True),
        patch("traigent.cloud.auth.gate_session", side_effect=err),
        caplog.at_level(logging.DEBUG, logger="traigent.cloud.auth"),
    ):
        reason = await manager._validate_api_key_with_backend(api_key)

    assert reason == "transport error: ValueError"
    text = _log_text(caplog)
    found = SECRET in text
    assert not found, "secret value present in log text"


# --- sync_manager: non-Latin-1 header values rejected by http.client ---------

NON_LATIN1_PROJECT = "proj-LEAKCANARY-☃"
NON_LATIN1_KEY = "sk-LEAKCANARY-☃"  # pragma: allowlist secret


class _NoNetworkSocket:
    """Stands in for a connected socket; nothing is ever sent or read."""

    def settimeout(self, *_a, **_k):
        return None

    def setsockopt(self, *_a, **_k):
        return None

    def sendall(self, *_a, **_k):
        return None

    def close(self):
        return None

    def makefile(self, *_a, **_k):
        raise OSError("no network in this test")


def _real_sync_manager(monkeypatch, api_key: str, project_id: str | None):
    """SyncManager over a REAL requests.Session; only the socket is faked."""
    import socket

    from traigent.cloud.sync_manager import SyncManager
    from traigent.config.types import TraigentConfig

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: _NoNetworkSocket())
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    if project_id is None:
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    else:
        monkeypatch.setenv("TRAIGENT_PROJECT_ID", project_id)
    manager = SyncManager(config=TraigentConfig(), api_key=api_key)
    manager.base_url = "http://127.0.0.1:1"
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"X-API-Key": api_key})
    manager._session = session
    return manager


def _assert_fixed_text(text: str, canaries: tuple[str, ...]) -> None:
    for canary in canaries:
        found = canary in text
        assert not found, "header value present in error text"
    has_fixed = "TRAIGENT_PROJECT_ID" in text
    assert has_fixed, "fixed message missing"


_CANARIES = ("LEAKCANARY", "☃", "\\u2603", "u2603", "position")


@pytest.mark.parametrize(
    ("api_key", "project_id"),
    [("k", NON_LATIN1_PROJECT), (NON_LATIN1_KEY, None)],
    ids=["project-id", "api-key"],
)
def test_sync_next_trial_non_latin1_header_is_not_echoed(
    monkeypatch, api_key, project_id
):
    manager = _real_sync_manager(monkeypatch, api_key, project_id)

    result = manager._sync_next_trial("sess-1")

    assert result["success"] is False
    _assert_fixed_text(result["error"], _CANARIES)


@pytest.mark.parametrize(
    ("api_key", "project_id"),
    [("k", NON_LATIN1_PROJECT), (NON_LATIN1_KEY, None)],
    ids=["project-id", "api-key"],
)
def test_sync_finalize_non_latin1_header_is_not_echoed(
    monkeypatch, api_key, project_id
):
    manager = _real_sync_manager(monkeypatch, api_key, project_id)

    result = manager._sync_finalize_session("sess-1", "run-1")

    assert result["success"] is False
    _assert_fixed_text(result["error"], _CANARIES)


def test_sync_other_unicode_encode_error_keeps_its_text():
    from traigent.cloud.sync_manager import _safe_error_text

    exc = UnicodeEncodeError("ascii", "abc☃", 3, 4, "ordinal not in range")
    assert _safe_error_text(exc) == str(exc)
    assert _safe_error_text(ValueError("plain")) == "plain"


def test_sync_response_side_invalid_header_also_gets_fixed_text(monkeypatch):
    """Named limit: origin is not guessed, so a malformed *response* header
    (urllib3 InvalidHeader re-wrapped by requests) also gets the generic message."""
    from urllib3.connectionpool import HTTPConnectionPool
    from urllib3.exceptions import InvalidHeader as Urllib3InvalidHeader

    from traigent.cloud.sync_manager import _INVALID_PROJECT_HEADER_TEXT

    def _urlopen(self, *args, **kwargs):
        raise Urllib3InvalidHeader(
            "Content-Length contained multiple values RESPCANARY"
        )

    manager = _real_sync_manager(monkeypatch, "k", None)
    monkeypatch.setattr(HTTPConnectionPool, "urlopen", _urlopen)

    result = manager._sync_next_trial("sess-1")

    text = result["error"]
    found = "RESPCANARY" in text
    assert not found, "header text present in error text"
    has_fixed = _INVALID_PROJECT_HEADER_TEXT in text
    assert has_fixed, "fixed message missing"


def test_sync_request_side_invalid_header_inside_unrelated_urllib3_except(
    monkeypatch,
):
    """An unrelated urllib3 error being handled (as __context__) must not change
    the outcome: the canary header value stays out of the error text."""
    import urllib3.exceptions

    from traigent.cloud.sync_manager import _INVALID_PROJECT_HEADER_TEXT

    manager = _real_sync_manager(monkeypatch, "k", "proj-LEAKCANARY\nX: 1")

    try:
        raise urllib3.exceptions.ProtocolError("unrelated active error")
    except urllib3.exceptions.ProtocolError:
        result = manager._sync_next_trial("sess-1")

    text = result["error"]
    found = "LEAKCANARY" in text
    assert not found, "header value present in error text"
    has_fixed = _INVALID_PROJECT_HEADER_TEXT in text
    assert has_fixed, "fixed message missing"


def test_sync_request_side_invalid_header_from_real_requests_is_fixed_text(
    monkeypatch,
):
    from traigent.cloud.sync_manager import _INVALID_PROJECT_HEADER_TEXT

    manager = _real_sync_manager(monkeypatch, "k", "proj-LEAKCANARY\nX: 1")

    result = manager._sync_next_trial("sess-1")

    text = result["error"]
    found = "LEAKCANARY" in text
    assert not found, "header value present in error text"
    has_fixed = _INVALID_PROJECT_HEADER_TEXT in text
    assert has_fixed, "fixed message missing"
