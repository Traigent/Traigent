"""A header value (API key, project id) never reaches an error message or a log line.

``http.client`` and ``requests`` quote an offending header value in their errors; the
SDK must surface a fixed message that names only the header.
"""

from __future__ import annotations

import dataclasses
import http.client
import io
import json
import logging
import traceback
import urllib.error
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
from traigent.utils.exceptions import (
    AuthenticationError,
    ClientError,
    TraigentConnectionError,
)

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


def test_benchmark_plain_value_error_from_the_opener_keeps_its_text(monkeypatch):
    """Only http.client's header-value rejection becomes a ClientError; other
    errors stay ValueError with their text, detached from the original."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    err = ValueError("something else went wrong")
    with (
        patch.object(bc_module, "open_no_redirect", side_effect=err),
        pytest.raises(ValueError) as info,
    ):
        _generate(_client("k"))

    not_client_error = not isinstance(info.value, ClientError)
    assert not_client_error, "plain ValueError was rewritten to ClientError"
    same_text = str(info.value) == "something else went wrong"
    assert same_text, "diagnostic text was altered"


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
        def read(self, amount=-1):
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

    not_client_error = not isinstance(info.value, ClientError)
    assert not_client_error, "JSON error was rewritten to ClientError"
    is_decode_error = isinstance(info.value, json.JSONDecodeError)
    assert is_decode_error, "top-level error is not a JSONDecodeError"
    msg_kept = info.value.msg == _json_diagnostic("{not json")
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


# --- #3328: every benchmark transport/parse failure is detached and credential-free ---

CANARY = "LEAKCANARY-BODY"
PROXY_USER = "LEAKUSER"
PROXY_PASS = "LEAKPASS0"  # pragma: allowlist secret
PROXY_CREDS = (PROXY_USER, PROXY_PASS)


def _assert_clean(exc: BaseException, canaries: tuple[str, ...]) -> None:
    """Both chain links are None and no canary is in the exception or its traceback."""
    cause_none = exc.__cause__ is None
    context_none = exc.__context__ is None
    assert cause_none, "__cause__ not detached"
    assert context_none, "__context__ not detached"
    rendered = "".join(traceback.format_exception(exc))
    leaked = any(canary in rendered or canary in str(exc) for canary in canaries)
    assert not leaked, "a canary is present in the exception or its traceback"


def _run_with_opener(monkeypatch, opener, api_key: str = "k") -> BaseException:
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    with patch.object(bc_module, "open_no_redirect", opener):
        return _raised(lambda: _generate(_client(api_key)))


def _http_error(code: int, fp) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "http://127.0.0.1:1/x", code, "msg " + CANARY, None, fp
    )


@pytest.mark.parametrize(
    ("code", "expected"), [(401, AuthenticationError), (500, ClientError)]
)
def test_benchmark_http_error_is_detached_and_body_not_echoed(
    monkeypatch, code, expected
):
    def opener(*_a, **_k):
        raise _http_error(code, io.BytesIO(("body " + CANARY).encode()))

    exc = _run_with_opener(monkeypatch, opener)

    right_type = type(exc) is expected
    assert right_type, "wrong exception type for HTTP status"
    _assert_clean(exc, (CANARY,))


class _FailingFp:
    def read(self, *_a):
        raise http.client.IncompleteRead(CANARY.encode(), 10)

    def close(self):
        return None


def test_benchmark_http_error_body_read_failure_is_detached(monkeypatch):
    def opener(*_a, **_k):
        raise _http_error(500, _FailingFp())

    exc = _run_with_opener(monkeypatch, opener)

    is_client_error = isinstance(exc, ClientError)
    assert is_client_error, "a failing body read escaped as a raw error"
    _assert_clean(exc, (CANARY,))


@pytest.mark.parametrize(
    "proxy",
    [
        f"http://{PROXY_USER}:{PROXY_PASS}@proxy.example.test:3128",
        f"http:/{PROXY_USER}:{PROXY_PASS}@proxy.example.test:3128",
        f"HTTPS://{PROXY_USER}:{PROXY_PASS}@proxy.example.test:3128",
    ],
    ids=["http", "http-one-slash", "upper-https"],
)
def test_benchmark_url_error_scrubs_proxy_userinfo(monkeypatch, proxy):
    def opener(*_a, **_k):
        raise urllib.error.URLError(f"Tunnel connection failed via {proxy} {CANARY}")

    exc = _run_with_opener(monkeypatch, opener)

    is_conn_error = isinstance(exc, TraigentConnectionError)
    assert is_conn_error, "expected TraigentConnectionError"
    _assert_clean(exc, PROXY_CREDS)
    fixed = str(exc).endswith("URLError: details hidden (possible credentials)")
    assert fixed, "URLError reason is not the fixed message"


def test_benchmark_url_error_scrubs_the_configured_api_key(monkeypatch):
    key = "LEAKKEY-configured-0123456789"  # pragma: allowlist secret

    def opener(*_a, **_k):
        raise urllib.error.URLError(f"refused for {key}")

    exc = _run_with_opener(monkeypatch, opener, api_key=key)

    _assert_clean(exc, (key,))


def test_benchmark_non_header_value_error_scrubs_proxy_credentials(monkeypatch):
    def opener(*_a, **_k):
        try:
            raise OSError("inner " + CANARY)
        except OSError as inner:
            raise ValueError(
                f"proxy URL with no authority: http:/{PROXY_USER}:{PROXY_PASS}@"
            ) from inner

    exc = _run_with_opener(monkeypatch, opener)

    is_value_error = isinstance(exc, ValueError) and not isinstance(exc, ClientError)
    assert is_value_error, "expected a plain ValueError"
    is_fixed = str(exc) == "ValueError: details hidden (possible credentials)"
    assert is_fixed, "ValueError text is not the fixed message"
    _assert_clean(exc, (*PROXY_CREDS, CANARY))


def test_benchmark_header_value_rejection_is_detached(monkeypatch):
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    exc = _raised(lambda: _generate(_client(SECRET + "\nX: 1")))

    _assert_clean(exc, (SECRET,))


def test_benchmark_incomplete_read_on_success_response_is_detached(monkeypatch):
    class _Resp:
        def read(self, amount=-1):
            raise http.client.IncompleteRead(("partial " + CANARY).encode(), 99)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    exc = _run_with_opener(monkeypatch, lambda *_a, **_k: _Resp())

    is_client_error = isinstance(exc, ClientError)
    assert is_client_error, "expected ClientError"
    _assert_clean(exc, (CANARY, "partial"))
    no_partial = not hasattr(exc, "partial")
    assert no_partial, "error carries a partial attribute"
    vars_clean = CANARY not in repr(vars(exc))
    assert vars_clean, "canary present in the error's attributes"


def test_benchmark_malformed_json_is_detached_and_body_masked(monkeypatch):
    body = f'{{"a": 1,\n  "b": {CANARY} }}'

    class _Resp:
        def read(self, amount=-1):
            return body.encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    exc = _run_with_opener(monkeypatch, lambda *_a, **_k: _Resp())
    try:
        json.loads(body)
    except json.JSONDecodeError as own:
        expected = own
    else:
        pytest.fail("fixture body unexpectedly parsed")

    off_origin = expected.pos != 0 and expected.lineno == 2 and expected.colno > 1
    assert off_origin, "fixture error is not on line 2 at a non-zero column"
    top_level = type(exc) is json.JSONDecodeError
    assert top_level, "top-level type is not JSONDecodeError"
    same_coordinates = (exc.msg, exc.pos, exc.lineno, exc.colno) == (
        expected.msg,
        expected.pos,
        expected.lineno,
        expected.colno,
    )
    assert same_coordinates, "parser coordinates differ from json.loads"
    mask = "".join(ch if ch == "\n" else " " for ch in body)
    exact_mask = exc.doc == mask
    assert exact_mask, "doc is not the exact space/newline mask"
    blank = exc.doc.strip() == ""
    assert blank, "doc carries content"
    _assert_clean(exc, (CANARY,))


# --- sync_manager and auth: credentials scrubbed ------------------------------


def test_sync_safe_error_text_scrubs_proxy_userinfo_and_known_key():
    from traigent.cloud.sync_manager import _safe_error_text

    key = "LEAKKEY-configured-0123456789"  # pragma: allowlist secret
    exc = requests.exceptions.ProxyError(
        f"bad proxy http:/{PROXY_USER}:{PROXY_PASS}@h:3128 key {key}"
    )

    text = _safe_error_text(exc, (key,))

    leaked = any(c in text for c in (*PROXY_CREDS, key))
    assert not leaked, "credential present in sync error text"
    is_fixed = text == "ProxyError: details hidden (possible credentials)"
    assert is_fixed, "sync error text is not the fixed message"


def test_sync_scheme_less_proxy_with_out_of_range_port_has_no_credentials(
    monkeypatch,
):
    """Real requests/urllib3: ``//user:pw@host:99999`` makes urllib3 echo the URL."""
    from traigent.cloud.sync_manager import SyncManager
    from traigent.config.types import TraigentConfig

    proxy = f"//{PROXY_USER}:{PROXY_PASS}@proxy.example.test:99999"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, proxy)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    manager = SyncManager(config=TraigentConfig(), api_key="k")
    manager.base_url = "http://backend.example.test"
    session = requests.Session()
    session.trust_env = True
    manager._session = session

    # Precondition: the raw library error really echoes the credentials.
    raw = _raised(lambda: requests.Session().get("http://backend.example.test/x"))
    echoes = PROXY_USER in str(raw)
    assert echoes, "fixture no longer reaches the echoing branch"

    result = manager._sync_next_trial("sess-1")

    text = str(result.get("error"))
    leaked = PROXY_USER in text or PROXY_PASS in text
    assert not leaked, "proxy credentials present in sync result text"
    failed = result.get("success") is False
    assert failed, "sync did not fail as the fixture intends"


def _real_opener_error(monkeypatch, proxy: str) -> BaseException:
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv("ENVIRONMENT", "development")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, proxy)
    client = BenchmarkClient(
        BenchmarkClientConfig(
            backend_origin="http://backend.example.test",
            api_key="k",
            tenant_id=None,
            project_id=None,
        )
    )
    return _raised(lambda: _generate(client))


@pytest.mark.parametrize(
    "proxy",
    [
        f"http:/{PROXY_USER}:pw'{PROXY_PASS}'@proxy",
        f"http:/{PROXY_USER}:{PROXY_PASS}@proxy",
    ],
    ids=["quote-in-password", "plain"],
)
def test_benchmark_real_urllib_malformed_one_slash_proxy_has_no_credentials(
    monkeypatch, proxy
):
    exc = _real_opener_error(monkeypatch, proxy)

    is_value_error = isinstance(exc, ValueError)
    assert is_value_error, "expected the opener's ValueError"
    is_fixed = str(exc) == "ValueError: details hidden (possible credentials)"
    assert is_fixed, "ValueError text is not the fixed message"
    _assert_clean(exc, (PROXY_USER, PROXY_PASS, "pw'"))


# --- benchmark: any other failure ends detached with the class name only ------


def test_benchmark_bad_status_line_is_detached_and_class_name_only(monkeypatch):
    def opener(*_a, **_k):
        raise http.client.BadStatusLine(f"HTTP/9 {CANARY}")

    exc = _run_with_opener(monkeypatch, opener)

    is_client_error = isinstance(exc, ClientError)
    assert is_client_error, "expected ClientError"
    names_class = "BadStatusLine" in str(exc)
    assert names_class, "class name missing from the error text"
    _assert_clean(exc, (CANARY,))


def test_benchmark_connection_reset_during_read_inside_active_except(monkeypatch):
    class _Resp:
        def read(self, amount=-1):
            raise ConnectionResetError(f"reset {CANARY}")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    outer: BaseException | None = None
    with patch.object(bc_module, "open_no_redirect", lambda *_a, **_k: _Resp()):
        try:
            raise RuntimeError("outer " + CANARY)
        except RuntimeError:
            outer = _raised(lambda: _generate(_client("k")))

    is_client_error = isinstance(outer, ClientError)
    assert is_client_error, "expected ClientError"
    _assert_clean(outer, (CANARY,))


class _Resp401:
    status_code = 401
    headers: dict = {}

    def __init__(self, text: str) -> None:
        self.text = text
        # The credential-post helper reads the body fully before returning.
        self.content = text.encode()

    def close(self) -> None:
        return None


async def test_auth_401_body_echoing_tk_key_is_not_in_result_or_logs(caplog):
    from traigent.cloud.auth import AuthCredentials, AuthMode

    key = "tk_" + "a1b2c3d4e5" * 4 + "xyz"  # 46 chars  # pragma: allowlist secret
    assert len(key) == 46
    manager = _public_auth_manager()
    body = json.dumps({"error": f"invalid API key {key} rejected"})

    with (
        patch("traigent.cloud.auth.AIOHTTP_AVAILABLE", False),
        patch("requests.post", return_value=_Resp401(body)),
        caplog.at_level(logging.DEBUG, logger="traigent.cloud.auth"),
    ):
        result = await manager._authenticate_api_key(
            AuthCredentials(mode=AuthMode.API_KEY, api_key=key)
        )

    assert result.success is False
    ran_401_path = "invalid API key" in str(result.error_message) and "HTTP 401" in str(
        result.error_message
    )
    assert ran_401_path, "the 401 validation path did not run"
    in_result = key in str(result.error_message)
    assert not in_result, "key present in AuthResult.error_message"
    failed_records = [
        r for r in caplog.records if r.getMessage() == "auth.api_key.validate_failed"
    ]
    has_failed_record = bool(failed_records)
    assert has_failed_record, "validate_failed warning was not logged"
    in_logs = any(
        key in r.getMessage() or key in str(getattr(r, "reason", ""))
        for r in caplog.records
    )
    assert not in_logs, "key present in a log message or reason"


async def _run_401(caplog, key: str, body_text: str):
    from traigent.cloud.auth import AuthCredentials, AuthMode

    manager = _public_auth_manager()
    with (
        patch("traigent.cloud.auth.AIOHTTP_AVAILABLE", False),
        patch("requests.post", return_value=_Resp401(body_text)),
        caplog.at_level(logging.DEBUG, logger="traigent.cloud.auth"),
    ):
        return await manager._authenticate_api_key(
            AuthCredentials(mode=AuthMode.API_KEY, api_key=key)
        )


def _assert_401_clean(result, caplog, key: str) -> None:
    assert result.success is False
    message = str(result.error_message)
    ran = "invalid API key" in message and "HTTP 401" in message
    assert ran, "the 401 validation path did not run"
    in_result = key in message or key[3:] in message
    assert not in_result, "key present in AuthResult.error_message"
    has_failed_record = any(
        r.getMessage() == "auth.api_key.validate_failed" for r in caplog.records
    )
    assert has_failed_record, "validate_failed warning was not logged"
    in_logs = any(
        key[3:] in r.getMessage() or key[3:] in str(getattr(r, "reason", ""))
        for r in caplog.records
    )
    assert not in_logs, "key present in a log message or reason"


async def test_auth_401_body_echoing_sk_key_with_underscore_payload(caplog):
    key = "sk__" + "q1w2e3r4t5" * 4 + "ab"  # 46 chars  # pragma: allowlist secret
    assert len(key) == 46
    body = json.dumps({"error": f"invalid API key {key} rejected"})

    result = await _run_401(caplog, key, body)

    _assert_401_clean(result, caplog, key)


async def test_auth_401_body_echoing_key_glued_after_a_word(caplog):
    key = "tk_" + "m1n2b3v4c5" * 4 + "xyz"  # 46 chars  # pragma: allowlist secret
    body = json.dumps({"error": f"invalid API key api_key_{key} rejected"})

    result = await _run_401(caplog, key, body)

    _assert_401_clean(result, caplog, key)


# --- sync_manager: logged and returned text is scrubbed, no traceback ----------


def test_sync_session_failure_log_is_scrubbed_and_has_no_traceback(
    monkeypatch, tmp_path
):
    from traigent.cloud.sync_manager import SyncManager
    from traigent.config.types import TraigentConfig
    from traigent.storage.local_storage import LocalStorageManager

    key = "LEAKKEY-configured-0123456789"  # pragma: allowlist secret
    storage = LocalStorageManager(str(tmp_path / "store"))
    session_id = storage.create_session(
        "fn", optimization_config={"search_space": {"m": ["a", "b"]}}
    )
    storage.add_trial_result(session_id, config={"m": "a"}, score=0.5, cost=0.0)
    storage.finalize_session(session_id, "completed")
    manager = SyncManager(config=TraigentConfig(), api_key=key)
    manager.storage = storage

    def boom(*_a, **_k):
        raise RuntimeError(f"upload failed for {key}")

    monkeypatch.setattr(manager, "_upload_session", boom)
    # Private handler with propagation off: a failing run must not print the log text.
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    sync_logger = logging.getLogger("traigent.cloud.sync_manager")
    handler = _Collect(level=logging.DEBUG)
    monkeypatch.setattr(sync_logger, "propagate", False)
    sync_logger.addHandler(handler)
    try:
        result = manager.sync_session_to_cloud(session_id)
    finally:
        sync_logger.removeHandler(handler)

    ran = result.get("status") == "error"
    assert ran, "the failure path did not run"
    in_result = key in str(result.get("errors"))
    assert not in_result, "key present in the sync result"
    in_log = any(key in r.getMessage() or key in str(r.exc_text or "") for r in records)
    assert not in_log, "key present in a log message"
    has_traceback = any(r.exc_info for r in records)
    assert not has_traceback, "a traceback was attached to a log record"
    names_class = any("RuntimeError" in r.getMessage() for r in records)
    assert names_class, "log line does not name the exception class"


# --- #3328 named limits: fail closed on "@", glued keys, summary guard, refusal ---

HIDDEN = "details hidden (possible credentials)"
SPACED_PASSWORD_PROXIES = [
    "http:/alice:my pass@",
    "http:/alice:my pass@proxy:3128",
]
SPACED_PIECES = ("alice", "my pass", "pass@")


@pytest.mark.parametrize("proxy", SPACED_PASSWORD_PROXIES, ids=["no-host", "one-slash"])
def test_benchmark_real_urllib_spaced_password_proxy_is_fixed_text(monkeypatch, proxy):
    exc = _real_opener_error(monkeypatch, proxy)

    is_value_error = isinstance(exc, ValueError)
    assert is_value_error, "expected the opener's ValueError"
    is_fixed = str(exc) == f"ValueError: {HIDDEN}"
    assert is_fixed, "ValueError text is not the fixed message"
    _assert_clean(exc, SPACED_PIECES)


def test_sync_real_requests_spaced_password_proxy_is_fixed_text(monkeypatch):
    from traigent.cloud.sync_manager import SyncManager
    from traigent.config.types import TraigentConfig

    proxy = "9LEAKUSER:my LEAKPASS9@proxy:99999"  # pragma: allowlist secret
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, proxy)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    manager = SyncManager(config=TraigentConfig(), api_key="unused-api-value")
    manager.base_url = "http://backend.example.test"
    session = requests.Session()
    session.trust_env = True
    manager._session = session

    result = manager._sync_next_trial("sess-1")

    text = str(result.get("error"))
    for piece in ("9LEAKUSER", "LEAKPASS9", "my", "123", "pass"):
        absent = piece not in text.replace("details hidden", "")
        assert absent, "a proxy credential piece is present in sync result text"
    failed = result.get("success") is False
    assert failed, "sync did not fail as the fixture intends"
    is_fixed = text.endswith(HIDDEN) and text.count(":") == 1
    assert is_fixed, "sync error text is not exactly the fixed message"


def test_text_without_at_keeps_its_diagnostic():
    from traigent.cloud._safe_text import safe_foreign_text

    text = "Tunnel connection failed: connection refused"

    kept = safe_foreign_text(text, label="URLError") == text
    assert kept, "text without credentials was altered"


@pytest.mark.parametrize(
    "text",
    ["abctk_" + "a1b2c3d4e5f6g7h8i9", "9sk__" + "a1b2c3d4e5f6g7h8i9"],
    ids=["letters-then-tk", "digit-then-sk"],
)
def test_glued_key_shape_is_removed_on_sync_and_helper_paths(text):
    from traigent.cloud._safe_text import safe_foreign_text
    from traigent.cloud.sync_manager import _safe_error_text

    payload = "a1b2c3d4e5f6g7h8i9"
    via_sync = _safe_error_text(requests.exceptions.ConnectionError(text), ())
    via_helper = safe_foreign_text(text, (), label="X")

    leaked = payload in via_sync or payload in via_helper
    assert not leaked, "glued key payload survived"


@pytest.mark.parametrize(
    "spelling",
    ["@", "\\u0040", "&#X40;", "%40", "&#64;"],
    ids=["plain-at", "json-escape", "hex-entity-upper", "percent", "html-entity"],
)
async def test_auth_401_body_with_userinfo_proxy_is_fixed_text_everywhere(
    caplog, spelling
):
    key = "tk_" + "z1y2x3w4v5" * 4 + "xyz"  # pragma: allowlist secret
    userinfo = "LEAKUSER9" + ":" + "LEAKPW9"
    raw = json.dumps(
        {"error": "invalid API key via http://" + userinfo + "@proxy.example.com"}
    )
    body = raw.replace("@", spelling)

    result = await _run_401(caplog, key, body)

    assert result.success is False
    failure = result.session_creation_failure
    present = failure is not None
    assert present, "session_creation_failure missing"
    texts = [str(result.error_message)]
    texts += [str(getattr(failure, f.name)) for f in dataclasses.fields(failure)]
    for record in caplog.records:
        texts += [record.getMessage(), str(getattr(record, "reason", ""))]
    for piece in ("LEAKUSER9", "LEAKPW9", "proxy.example"):
        absent = not any(piece in t for t in texts)
        assert absent, "a proxy userinfo piece is present in result, detail or logs"
    has_fixed = HIDDEN in str(result.error_message)
    assert has_fixed, "AuthResult.error_message is not the fixed message"
    has_status = "HTTP 401" in str(result.error_message)
    assert has_status, "status context was dropped"


async def test_auth_401_spaced_password_failure_detail_is_scrubbed(caplog):
    key = "tk_" + "z1y2x3w4v5" * 4 + "xyz"  # pragma: allowlist secret
    body = json.dumps({"error": "bad proxy 123:my pass@proxy:99999"})

    result = await _run_401(caplog, key, body)

    failure = result.session_creation_failure
    present = failure is not None
    assert present, "session_creation_failure missing"
    parts = [str(failure.raw_body), str(failure.message), str(result.error_message)]
    leaked = any(piece in p for p in parts for piece in ("my pass", "123:"))
    assert not leaked, "spaced password present in failure detail or message"


@pytest.mark.parametrize(
    ("code", "expected"), [(401, AuthenticationError), (500, ClientError)]
)
def test_benchmark_summary_failure_is_detached_with_unknown_summary(
    monkeypatch, code, expected
):
    def opener(*_a, **_k):
        raise _http_error(code, io.BytesIO(("body " + CANARY).encode()))

    def boom(*_a, **_k):
        raise RecursionError(CANARY)

    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    with (
        patch.object(bc_module, "open_no_redirect", opener),
        patch.object(bc_module, "safe_http_error_summary", boom),
    ):
        exc = _raised(lambda: _generate(_client("k")))

    right_type = type(exc) is expected
    assert right_type, "wrong exception type for HTTP status"
    has_unknown = f"HTTP {code} | unknown" in str(exc)
    assert has_unknown, "fallback summary missing"
    _assert_clean(exc, (CANARY,))


def test_benchmark_optimization_only_refusal_passes_through_detached(monkeypatch):
    from traigent.utils import optimization_only_egress as oo

    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv(oo.ENV_VAR, "1")
    oo.reset_latch()
    seen: list[BaseException] = []
    real = bc_module.open_no_redirect

    def spy(*a, **k):
        try:
            return real(*a, **k)
        except oo.OptimizationOnlyRefusal as refusal:
            seen.append(refusal)
            raise

    def call():
        try:
            raise KeyError("caller is handling another exception")
        except KeyError:
            _generate(_client("k"))

    try:
        with patch.object(bc_module, "open_no_redirect", spy):
            exc = _raised(call)
    finally:
        oo.reset_latch()

    is_refusal = isinstance(exc, oo.OptimizationOnlyRefusal)
    assert is_refusal, "refusal was rewritten by the catch-all"
    has_code = exc.error_code == oo.OPTIMIZATION_ONLY_CODE
    assert has_code, "error code lost"
    right_op = exc.operation == "route_not_allowed"
    assert right_op, "refusal operation changed"
    gate_own = len(seen) == 1 and seen[0] is exc
    assert gate_own, "raised object is not the gate's own refusal"
    _assert_clean(exc, ())
