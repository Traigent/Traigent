"""Credential-bearing POSTs never follow a redirect and treat a 3xx as failure.

Each test talks to a real loopback HTTP server that answers the credential POST
with a redirect to a second loopback endpoint. The transport gate is OFF, so only
the call site's own ``allow_redirects=False`` protects the request. The original
endpoint must be hit exactly once and the redirect target never.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests

from traigent.cloud.auth import (
    AuthCredentials,
    AuthManager,
    AuthMode,
    UnifiedAuthConfig,
)
from traigent.cloud.password_auth_handler import (
    LoginRefused,
    PasswordAuthHandler,
    RedirectRefused,
)
from traigent.cloud.sync_manager import SyncManager
from traigent.cloud.token_manager import TokenManager
from traigent.labels.transport_gate import TransportGateRefusal

pytestmark = pytest.mark.backend_online

SECRET = "sekret-value-do-not-leak"  # pragma: allowlist secret


class _Loopback:
    """A loopback server recording every request path it receives."""

    def __init__(
        self,
        respond: Any,
        truncate_body: bool | tuple[str, ...] = False,
        stall_body: float = 0.0,
    ) -> None:
        self.hits: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                outer.hits.append(self.path)
                status, headers, body = respond(self.path)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                if truncate_body is True or (
                    truncate_body and self.path.endswith(truncate_body)
                ):
                    # Promise more bytes than are sent, then drop the connection.
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if stall_body and 300 <= status < 400:
                    # Promise more bytes, send one, then stall past the client timeout.
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    try:
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        time.sleep(stall_body)
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_POST = do_GET = do_PUT = _serve

            def log_message(self, *_a: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def target() -> Iterator[_Loopback]:
    srv = _Loopback(lambda _p: (200, {}, b"{}"))
    yield srv
    srv.close()


def _redirecting(
    target: _Loopback,
    status: int,
    with_location: bool,
    ok_suffixes: dict[str, bytes] | None = None,
) -> _Loopback:
    ok_suffixes = ok_suffixes or {}

    def respond(path: str) -> tuple[int, dict[str, str], bytes]:
        for suffix, body in ok_suffixes.items():
            if path.endswith(suffix):
                return 200, {"Content-Type": "application/json"}, body
        headers = {"Location": f"{target.url}/stolen"} if with_location else {}
        return status, headers, b""

    return _Loopback(respond)


REDIRECTS = [(302, True), (302, False), (307, True), (308, True)]


@pytest.fixture(autouse=True)
def _loopback_env(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("TRAIGENT_TRANSPORT_GATE", "off")
    monkeypatch.delenv("TRAIGENT_API_URL", raising=False)
    monkeypatch.delenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)


def _holder(creds: AuthCredentials) -> dict:
    return {"creds": creds}


def _manager(base: str, holder: dict, cache: Any = None) -> TokenManager:
    manager = TokenManager(UnifiedAuthConfig(cloud_base_url=base, auto_refresh=False))
    manager.set_callbacks(
        get_credentials=lambda: holder["creds"],
        set_credentials=lambda creds, _s: holder.update(creds=creds),
        cache_credentials=cache if cache is not None else MagicMock(),
        auth_lock=asyncio.Lock(),
    )
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "with_location"), REDIRECTS)
async def test_jwt_refresh_post_does_not_follow_redirect(
    target, monkeypatch, status, with_location
):
    origin = _redirecting(target, status, with_location)
    try:
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
        holder = _holder(
            AuthCredentials(
                mode=AuthMode.JWT_TOKEN,
                jwt_token="old_access",
                refresh_token="old_refresh_token",  # pragma: allowlist secret
            )
        )
        manager = _manager(origin.url, holder)
        manager.store_tokens(
            {"access_token": "old_access", "refresh_token": "old_refresh_token"}
        )
        result = await manager.refresh_access_token()
        assert result.success is False
        assert len(origin.hits) == 1
        assert target.hits == []
        assert holder["creds"] is None  # state invalidated, nothing minted
    finally:
        origin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "with_location"), REDIRECTS)
async def test_oauth2_refresh_post_does_not_follow_redirect(
    target, status, with_location
):
    origin = _redirecting(target, status, with_location)
    try:
        holder = _holder(
            AuthCredentials(
                mode=AuthMode.OAUTH2,
                refresh_token="old_oauth_refresh",  # pragma: allowlist secret
                client_id="client-id",
                client_secret=SECRET,
            )
        )
        original = holder["creds"]
        cache = MagicMock()
        manager = _manager(origin.url, holder, cache)
        result = await manager.refresh_oauth2()
        assert result.success is False
        assert len(origin.hits) == 1
        assert target.hits == []
        # no credential/token write on a 3xx
        assert holder["creds"] is original
        assert original.refresh_token == "old_oauth_refresh"  # pragma: allowlist secret
        assert original.jwt_token is None
        cache.assert_not_called()
    finally:
        origin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "with_location"), REDIRECTS)
async def test_oauth2_client_credentials_post_does_not_follow_redirect(
    target, status, with_location
):
    origin = _redirecting(target, status, with_location)
    try:
        auth = AuthManager(UnifiedAuthConfig(cloud_base_url=origin.url))
        creds = AuthCredentials(
            mode=AuthMode.OAUTH2, client_id="client-id", client_secret=SECRET
        )
        with pytest.raises(RuntimeError) as err:
            await auth._oauth2_client_credentials_flow(creds)
        found = SECRET in str(err.value) or origin.url in str(err.value)
        assert not found
        assert len(origin.hits) == 1
        assert target.hits == []
    finally:
        origin.close()


def _login(handler: PasswordAuthHandler):
    stored: list[Any] = []
    handler.set_callbacks(build_credentials=lambda d: None, store_tokens=stored.append)
    return stored


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["off", "on"])
@pytest.mark.parametrize(("status", "with_location"), REDIRECTS)
async def test_password_post_redirect_is_terminal_even_with_mock_auth(
    target, monkeypatch, gate, status, with_location
):
    origin = _redirecting(target, status, with_location)
    try:
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
        monkeypatch.setenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", "true")
        monkeypatch.setenv("TRAIGENT_DEV_MODE", "1")
        if gate == "on":
            monkeypatch.delenv("TRAIGENT_TRANSPORT_GATE")
            monkeypatch.setenv("TRAIGENT_ALLOW_PRIVATE_BACKEND", origin.url)
        handler = PasswordAuthHandler()
        stored = _login(handler)
        assert handler._is_mock_auth_fallback_enabled() is True
        with patch.object(
            handler, "_build_dev_token_payload", side_effect=AssertionError("mock")
        ) as mock_payload:
            with pytest.raises(Exception) as err:
                await handler._perform_authentication(
                    {"email": "a@example.com", "password": SECRET}
                )
            result = await handler.authenticate(
                {"email": "a@example.com", "password": SECRET}
            )
        assert not isinstance(err.value, AssertionError)
        mock_payload.assert_not_called()
        assert result.success is False
        assert stored == []
        assert target.hits == []
        found = SECRET in str(err.value) or origin.url in str(err.value)
        assert not found
        found = SECRET in str(result.error_message) or origin.url in str(
            result.error_message
        )
        assert not found
        if gate == "off":
            assert isinstance(err.value, RedirectRefused)
            assert len(origin.hits) == 2  # one per call above
    finally:
        origin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 307])
async def test_password_redirect_with_failing_body_is_still_terminal(
    target, monkeypatch, status
):
    """A truncated 3xx body must not downgrade the redirect to a retryable error."""
    origin = _Loopback(
        lambda _p: (status, {"Location": f"{target.url}/stolen"}, b""),
        truncate_body=True,
    )
    try:
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
        monkeypatch.setenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", "true")
        monkeypatch.setenv("TRAIGENT_DEV_MODE", "1")
        handler = PasswordAuthHandler()
        stored = _login(handler)
        assert handler._is_mock_auth_fallback_enabled() is True
        with patch.object(
            handler, "_build_dev_token_payload", side_effect=AssertionError("mock")
        ) as mock_payload:
            with pytest.raises(LoginRefused) as err:
                await handler._perform_authentication(
                    {"email": "a@example.com", "password": SECRET}
                )
            result = await handler.authenticate(
                {"email": "a@example.com", "password": SECRET}
            )
        mock_payload.assert_not_called()
        assert isinstance(err.value, RedirectRefused)
        assert result.success is False
        assert stored == []
        assert target.hits == []
        assert len(origin.hits) == 2
    finally:
        origin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 307])
async def test_password_redirect_under_optimization_only_is_terminal_with_mock_auth(
    target, monkeypatch, status
):
    origin = _redirecting(target, status, True)
    try:
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
        monkeypatch.setenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", "true")
        monkeypatch.setenv("TRAIGENT_DEV_MODE", "1")
        monkeypatch.setenv("TRAIGENT_OPTIMIZATION_ONLY", "1")
        monkeypatch.delenv("TRAIGENT_TRANSPORT_GATE")
        monkeypatch.setenv("TRAIGENT_ALLOW_PRIVATE_BACKEND", origin.url)
        handler = PasswordAuthHandler()
        stored = _login(handler)
        assert handler._is_mock_auth_fallback_enabled() is True
        with patch.object(
            handler, "_build_dev_token_payload", side_effect=AssertionError("mock")
        ) as mock_payload:
            with pytest.raises(LoginRefused) as err:
                await handler._perform_authentication(
                    {"email": "a@example.com", "password": SECRET}
                )
            result = await handler.authenticate(
                {"email": "a@example.com", "password": SECRET}
            )
        mock_payload.assert_not_called()
        assert result.success is False
        assert stored == []
        assert target.hits == []
        assert SECRET not in str(err.value)
    finally:
        origin.close()


@pytest.mark.asyncio
async def test_password_gate_refusal_is_terminal_even_with_mock_auth(monkeypatch):
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", "true")
    monkeypatch.setenv("TRAIGENT_DEV_MODE", "1")
    session = MagicMock()
    session.post = MagicMock(
        side_effect=TransportGateRefusal("POST /auth/login", {"blocked": 1})
    )
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)
    handler = PasswordAuthHandler()
    with (
        patch(
            "traigent.cloud.password_auth_handler.aiohttp.ClientSession",
            MagicMock(return_value=cm),
        ),
        patch.object(
            handler, "_build_dev_token_payload", side_effect=AssertionError("mock")
        ) as mock_payload,
    ):
        with pytest.raises(LoginRefused) as err:
            await handler._perform_authentication(
                {"email": "a@example.com", "password": SECRET}
            )
    mock_payload.assert_not_called()
    assert session.post.call_count == 1
    found = SECRET in str(err.value)
    assert not found


def _sync_manager(base: str, tmp_path: Path) -> SyncManager:
    config = MagicMock()
    config.get_local_storage_path.return_value = str(tmp_path / "storage")
    config.custom_params = {}
    with patch("traigent.cloud.sync_manager.LocalStorageManager"):
        manager = SyncManager(
            config=config,
            api_key="tg_" + "a" * 61,  # pragma: allowlist secret
        )  # pragma: allowlist secret
    manager.base_url = base
    manager._session = requests.Session()
    return manager


_NEXT = json.dumps({"suggestion": {"trial_id": "t1"}}).encode()


@pytest.mark.parametrize(("status", "with_location"), REDIRECTS)
@pytest.mark.parametrize("site", ["create", "next_trial", "results", "finalize"])
def test_sync_manager_posts_do_not_follow_redirect(
    target, tmp_path, site, status, with_location
):
    origin = _redirecting(
        target,
        status,
        with_location,
        ok_suffixes={"/next-trial": _NEXT} if site == "results" else None,
    )
    try:
        manager = _sync_manager(origin.url, tmp_path)
        if site == "create":
            result = manager._sync_create_session({"name": "x"})
        elif site == "next_trial":
            result = manager._sync_next_trial("s1")
        elif site == "finalize":
            result = manager._sync_finalize_session("s1", None)
        else:
            on_synced = MagicMock()
            result = manager._sync_session_results(
                "s1",
                [
                    {
                        "trial_id": 1,
                        "experiment_parameters": {"a": 1},
                        "measures": {"score": 0.1},
                    }
                ],
                on_synced=on_synced,
            )
            assert result["synced"] == 0 and result["success"] is False
            on_synced.assert_not_called()  # completion never persisted on a 3xx
            assert result["configuration_run_ids"] == []
            assert origin.hits[-1].endswith("/results")
            assert len(origin.hits) == 2  # next-trial once, results once
        if site != "results":
            assert result["success"] is False
            assert len(origin.hits) == 1
        assert target.hits == []
    finally:
        origin.close()


# --- a 3xx never reads or reflects its body --------------------------------------

_RESULT_ROWS = [
    {
        "trial_id": 1,
        "experiment_parameters": {"a": 1},
        "measures": {"score": 0.1},
    }
]


def _run_sync_site(manager: SyncManager, site: str) -> str:
    """Run one sync POST site and return its error text."""
    if site == "create":
        return manager._sync_create_session({"name": "x"})["error"]
    if site == "next_trial":
        return manager._sync_next_trial("s1")["error"]
    if site == "finalize":
        return manager._sync_finalize_session("s1", None)["error"]
    return manager._sync_session_results("s1", _RESULT_ROWS)["errors"][0]


class _FakeResponse:
    def __init__(self, status: int, *, body_fails: bool, payload: Any = None) -> None:
        self.status_code = status
        self.headers: dict[str, str] = {}
        self._body_fails = body_fails
        self._payload = payload

    @property
    def text(self) -> str:
        if self._body_fails:
            raise RuntimeError("truncated body")
        return json.dumps(self._payload)

    @property
    def content(self) -> bytes:
        return self.text.encode()

    def close(self) -> None:
        pass

    def json(self) -> Any:
        return self._payload


SYNC_SITES = ["create", "next_trial", "results", "finalize"]


@pytest.mark.parametrize("site", SYNC_SITES)
def test_sync_redirect_error_text_is_fixed_whatever_the_body(tmp_path, site):
    """A 302 with a JSON error code, an empty body or a failing body: same text."""
    texts = []
    for body_fails, payload in (
        (False, {"code": "forbidden"}),
        (False, {}),
        (True, None),
    ):
        manager = _sync_manager("http://127.0.0.1:9", tmp_path)

        def post(url, *_a, _bf=body_fails, _pl=payload, **_k):
            if url.endswith("/next-trial") and site == "results":
                return _FakeResponse(200, body_fails=False, payload=json.loads(_NEXT))
            return _FakeResponse(302, body_fails=_bf, payload=_pl)

        with patch.object(manager._session, "post", side_effect=post):
            texts.append(_run_sync_site(manager, site))
    assert texts[0] == texts[1] == texts[2]
    assert "forbidden" not in texts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 307])
async def test_oauth2_redirect_with_failing_body_is_a_fixed_failure(target, status):
    origin = _Loopback(
        lambda _p: (status, {"Location": f"{target.url}/stolen"}, b""),
        truncate_body=True,
    )
    try:
        auth = AuthManager(UnifiedAuthConfig(cloud_base_url=origin.url))
        creds = AuthCredentials(
            mode=AuthMode.OAUTH2, client_id="client-id", client_secret=SECRET
        )
        with pytest.raises(RuntimeError) as err:
            await auth._oauth2_client_credentials_flow(creds)
        assert str(err.value) == "OAuth2 flow refused an HTTP redirect"
        assert len(origin.hits) == 1
        assert target.hits == []
    finally:
        origin.close()


@pytest.mark.parametrize("status", [302, 307])
@pytest.mark.parametrize("site", SYNC_SITES)
def test_sync_redirect_with_truncated_body_returns_the_fixed_text(
    target, tmp_path, site, status
):
    """Real server: 302 promising 1000 bytes, sending 1, then closing."""
    suffix = {
        "create": "/sessions",
        "next_trial": "/next-trial",
        "results": "/results",
        "finalize": "/finalize",
    }[site]

    def respond(path: str) -> tuple[int, dict[str, str], bytes]:
        if site == "results" and path.endswith("/next-trial"):
            return 200, {"Content-Type": "application/json"}, _NEXT
        return status, {"Location": f"{target.url}/stolen"}, b""

    origin = _Loopback(respond, truncate_body=(suffix,))
    try:
        manager = _sync_manager(origin.url, tmp_path)
        expected = "trial 1: " if site == "results" else ""
        assert _run_sync_site(manager, site) == expected + "Backend redirect refused"
        assert origin.hits[-1].endswith(suffix)
        assert target.hits == []
    finally:
        origin.close()


@pytest.mark.parametrize("site", SYNC_SITES)
def test_sync_redirect_with_stalled_body_is_refused_before_the_body_is_read(
    target, tmp_path, site
):
    """302 with a valid Location, then a body that stalls past the read timeout."""
    suffix = {
        "create": "/sessions",
        "next_trial": "/next-trial",
        "results": "/results",
        "finalize": "/finalize",
    }[site]

    def respond(path: str) -> tuple[int, dict[str, str], bytes]:
        if site == "results" and path.endswith("/next-trial"):
            return 200, {"Content-Type": "application/json"}, _NEXT
        return 302, {"Location": f"{target.url}/stolen"}, b""

    # Stall far longer than the client read timeout; shutdown waits on handlers,
    # so keep the stall bounded.
    origin = _Loopback(respond, truncate_body=(), stall_body=3.0)
    try:
        manager = _sync_manager(origin.url, tmp_path)
        manager._request_timeout = 0.5
        started = time.monotonic()
        expected = "trial 1: " if site == "results" else ""
        assert _run_sync_site(manager, site) == expected + "Backend redirect refused"
        assert time.monotonic() - started < 2.5
        assert origin.hits[-1].endswith(suffix)
        assert target.hits == []
    finally:
        origin.close()
