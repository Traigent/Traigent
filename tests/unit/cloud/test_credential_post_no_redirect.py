"""Every credential POST refuses any 3xx before reading its body.

One table over the public entry points an SDK user reaches (password login, JWT
and OAuth2 refresh, OAuth2 client credentials, API-key validation, the four
backend-sync POSTs). A real loopback server answers the first POST with
301/302/303/307/308 and a complete, truncated or stalled body, and points
``Location`` at a second loopback endpoint. For each case:

* the original endpoint was hit exactly once and the redirect target never;
* the failure text is the fixed refusal text (no server text);
* nothing was written: no credential, token, cache, completion or mock payload;
* a stalled body does not stall the caller (the body is never read).

The transport gate is exercised both on and off where it applies.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests

from traigent.cloud._credential_post import (
    REDIRECT_REFUSED_TEXT,
    CredentialRedirectRefused,
    post_no_redirect_async,
    post_no_redirect_sync,
)
from traigent.cloud.auth import (
    AuthCredentials,
    AuthManager,
    AuthMode,
    UnifiedAuthConfig,
)
from traigent.cloud.password_auth_handler import LoginRefused, PasswordAuthHandler
from traigent.cloud.sync_manager import SyncManager
from traigent.cloud.token_manager import TokenManager
from traigent.labels.transport_gate import TransportGateRefusal

pytestmark = pytest.mark.backend_online

SECRET = "sekret-value-do-not-leak"  # pragma: allowlist secret
SERVER_TEXT = "SERVER-SUPPLIED-TEXT-CANARY"
SYNC_KEY = "tg_" + "a" * 61  # pragma: allowlist secret
STALL_SECONDS = 4.0
FAST_SECONDS = 2.5  # a stalled body must not hold the caller anywhere near this long

STATUSES = [301, 302, 303, 307, 308]
BODIES = ["complete", "truncated", "stalled"]


class _Loopback:
    """A loopback server recording every request path it receives."""

    def __init__(self, respond: Callable[[str], tuple[int, dict[str, str], bytes]]):
        self.hits: list[str] = []
        self.header_log: list[dict[str, str]] = []  # lower-cased, one per hit
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                outer.hits.append(self.path)
                outer.header_log.append({k.lower(): v for k, v in self.headers.items()})
                status, headers, body = respond(self.path)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                mode = headers.get("X-Body-Mode", "complete")
                if status >= 300 and status < 400 and mode != "complete":
                    # Promise more bytes than are sent.
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    try:
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        if mode == "stalled":
                            time.sleep(STALL_SECONDS)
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

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


@dataclass
class Origin:
    server: _Loopback
    target: _Loopback

    @property
    def url(self) -> str:
        return self.server.url


def _origin_for(
    target: _Loopback, status: int, body: str, ok: dict[str, bytes] | None = None
) -> _Loopback:
    ok = ok or {}

    def respond(path: str) -> tuple[int, dict[str, str], bytes]:
        for suffix, payload in ok.items():
            if path.endswith(suffix):
                return 200, {"Content-Type": "application/json"}, payload
        headers = {"Location": f"{target.url}/stolen", "X-Body-Mode": body}
        return status, headers, SERVER_TEXT.encode()

    return _Loopback(respond)


@pytest.fixture
def target() -> Iterator[_Loopback]:
    srv = _Loopback(lambda _p: (200, {}, b"{}"))
    yield srv
    srv.close()


@pytest.fixture(autouse=True)
def _loopback_env(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("TRAIGENT_TRANSPORT_GATE", "off")
    for name in (
        "TRAIGENT_API_URL",
        "TRAIGENT_API_KEY",
        "TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH",
        "TRAIGENT_OFFLINE_MODE",
    ):
        monkeypatch.delenv(name, raising=False)


# --- write spies ---------------------------------------------------------------


class Writes:
    """Spies on the real write functions; every one must stay at zero calls."""

    def __init__(self, stack: ExitStack) -> None:
        self.spies: dict[str, Any] = {}
        for cls, name in (
            (AuthManager, "_set_credentials_and_status"),
            (AuthManager, "_cache_credentials"),
            (AuthManager, "_store_secure_tokens"),
            (AuthManager, "_persist_api_key"),
            (AuthManager, "_set_api_key_token"),
            (TokenManager, "store_tokens"),
            (TokenManager, "_invalidate_refresh_state"),
            (TokenManager, "_commit_refreshed_jwt"),
            (TokenManager, "_apply_oauth2_token_response"),
            (PasswordAuthHandler, "_build_dev_token_payload"),
            (SyncManager, "_record_synced_result"),
        ):
            original = getattr(cls, name)
            self.spies[f"{cls.__name__}.{name}"] = stack.enter_context(
                patch.object(cls, name, autospec=True, side_effect=original)
            )

    def reset(self) -> None:
        for spy in self.spies.values():
            spy.reset_mock()

    def assert_none(self) -> None:
        called = {k: v.call_count for k, v in self.spies.items() if v.call_count}
        assert not called, f"writes happened on a refused redirect: {called}"


@pytest.fixture
def writes() -> Iterator[Writes]:
    with ExitStack() as stack:
        yield Writes(stack)


# --- scenarios: one per public entry point ---------------------------------------


@dataclass
class Scenario:
    name: str
    run: Callable[..., Any]  # (origin_url, monkeypatch, tmp_path, writes) -> Outcome
    expected_paths: tuple[str, ...]  # path suffixes the origin must see, in order
    gate: str = "off"  # "off" | "on" | "optimization-only"
    # The optimization-only gate refuses the 3xx answer itself, before the
    # helper sees it: still one fixed text, still no body read.
    text: str = REDIRECT_REFUSED_TEXT
    ok: dict[str, bytes] | None = None
    # The origin must have seen the synthetic API key on every request,
    # including the one that received the 3xx.
    sends_api_key: bool = False


@dataclass
class Outcome:
    text: str
    unchanged: bool = True


def _mock_auth_env(monkeypatch, origin_url: str) -> None:
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin_url)
    monkeypatch.setenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", "true")
    monkeypatch.setenv("TRAIGENT_DEV_MODE", "1")


async def _password(origin_url, monkeypatch, tmp_path, writes) -> Outcome:
    _mock_auth_env(monkeypatch, origin_url)
    manager = AuthManager(
        UnifiedAuthConfig(
            backend_base_url=origin_url, cache_credentials=False, auto_refresh=False
        )
    )
    assert manager._password_auth_handler._is_mock_auth_fallback_enabled() is True
    result = await manager.authenticate(
        {"email": "a@example.com", "password": SECRET}  # type: ignore[arg-type]
    )
    assert result.success is False
    return Outcome(
        result.error_message or "",
        manager._credentials is None and manager._authenticated is False,
    )


async def _api_key(origin_url, monkeypatch, tmp_path, writes) -> Outcome:
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin_url)
    manager = AuthManager(
        UnifiedAuthConfig(
            backend_base_url=origin_url, cache_credentials=False, auto_refresh=False
        )
    )
    key = "tg_" + "a" * 61  # pragma: allowlist secret
    result = await manager.authenticate(
        AuthCredentials(mode=AuthMode.API_KEY, api_key=key)
    )
    assert result.success is False
    return Outcome(
        result.error_message or "",
        manager._credentials is None and manager._authenticated is False,
    )


async def _client_credentials(origin_url, monkeypatch, tmp_path, writes) -> Outcome:
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin_url)
    manager = AuthManager(
        UnifiedAuthConfig(
            cloud_base_url=origin_url, cache_credentials=False, auto_refresh=False
        )
    )
    creds = AuthCredentials(
        mode=AuthMode.OAUTH2, client_id="client-id", client_secret=SECRET
    )
    result = await manager.authenticate(creds)
    assert result.success is False
    return Outcome(
        result.error_message or "",
        creds.jwt_token is None
        and creds.refresh_token is None
        and manager._credentials is None,
    )


async def _jwt_refresh(origin_url, monkeypatch, tmp_path, writes) -> Outcome:
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin_url)
    manager = AuthManager(
        UnifiedAuthConfig(
            backend_base_url=origin_url, cache_credentials=False, auto_refresh=False
        )
    )
    original = AuthCredentials(
        mode=AuthMode.JWT_TOKEN,
        jwt_token="old_access",
        refresh_token="old_refresh_token",  # pragma: allowlist secret
    )
    manager._credentials = original
    manager._token_manager.store_tokens(  # setup write, before the spies exist
        {"access_token": "old_access", "refresh_token": "old_refresh_token"}
    )
    writes.reset()  # setup writes above are not the refusal's
    result = await manager.refresh_authentication()
    assert result.success is False
    return Outcome(
        result.error_message or "",
        manager._credentials is original
        and original.jwt_token == "old_access"
        and original.refresh_token == "old_refresh_token",  # pragma: allowlist secret
    )


async def _oauth2_refresh(origin_url, monkeypatch, tmp_path, writes) -> Outcome:
    original = AuthCredentials(
        mode=AuthMode.OAUTH2,
        refresh_token="old_oauth_refresh",  # pragma: allowlist secret
        client_id="client-id",
        client_secret=SECRET,
    )
    holder = {"creds": original}
    cache, set_creds = MagicMock(), MagicMock()
    manager = TokenManager(
        UnifiedAuthConfig(cloud_base_url=origin_url, auto_refresh=False)
    )
    manager.set_callbacks(
        get_credentials=lambda: holder["creds"],
        set_credentials=set_creds,
        cache_credentials=cache,
        auth_lock=asyncio.Lock(),
    )
    result = await manager.refresh_oauth2()
    assert result.success is False
    cache.assert_not_called()
    set_creds.assert_not_called()
    return Outcome(
        result.error_message or "",
        holder["creds"] is original
        and original.refresh_token == "old_oauth_refresh"  # pragma: allowlist secret
        and original.jwt_token is None,
    )


def _sync_manager(base: str, tmp_path: Path) -> SyncManager:
    config = MagicMock()
    config.get_local_storage_path.return_value = str(tmp_path / "storage")
    config.custom_params = {}
    with patch("traigent.cloud.sync_manager.LocalStorageManager"):
        manager = SyncManager(
            config=config,
            api_key=SYNC_KEY,
        )
    manager.base_url = base
    # Keep the manager's own configured session: it is the one that installs
    # the X-API-Key header, so the credential really is on the redirected request.
    assert manager._session.headers.get("X-API-Key") == SYNC_KEY
    return manager


_RESULT_ROWS = [
    {"trial_id": 1, "experiment_parameters": {"a": 1}, "measures": {"score": 0.1}}
]
_NEXT = json.dumps({"suggestion": {"trial_id": "t1"}}).encode()


async def _sync(site: str, origin_url, monkeypatch, tmp_path, writes) -> Outcome:
    manager = _sync_manager(origin_url, tmp_path)
    if site == "create":
        out = manager._sync_create_session({"name": "x"})
        assert out["success"] is False
        return Outcome(out["error"])
    if site == "next_trial":
        out = manager._sync_next_trial("s1")
        assert out["success"] is False
        return Outcome(out["error"])
    if site == "finalize":
        out = manager._sync_finalize_session("s1", None)
        assert out["success"] is False
        return Outcome(out["error"])
    on_synced = MagicMock()
    out = manager._sync_session_results("s1", _RESULT_ROWS, on_synced=on_synced)
    assert out["success"] is False and out["synced"] == 0
    return Outcome(
        out["errors"][0].split(": ", 1)[1],
        not on_synced.called and out["configuration_run_ids"] == [],
    )


def _sync_scenario(site: str, paths: tuple[str, ...]) -> Scenario:
    async def run(origin_url, monkeypatch, tmp_path, writes):
        return await _sync(site, origin_url, monkeypatch, tmp_path, writes)

    return Scenario(
        f"sync-{site}",
        run,
        paths,
        ok={"/next-trial": _NEXT} if site == "results" else None,
        sends_api_key=True,
    )


SCENARIOS = [
    Scenario("password-gate-off", _password, ("/auth/login",)),
    Scenario("password-gate-on", _password, ("/auth/login",), gate="on"),
    Scenario(
        "password-optimization-only",
        _password,
        ("/auth/login",),
        gate="optimization-only",
        text="Backend authentication refused",
    ),
    Scenario("api-key-gate-off", _api_key, ("/keys/validate",)),
    Scenario("api-key-gate-on", _api_key, ("/keys/validate",), gate="on"),
    Scenario(
        "oauth2-client-credentials-gate-off", _client_credentials, ("/oauth/token",)
    ),
    Scenario(
        "oauth2-client-credentials-gate-on",
        _client_credentials,
        ("/oauth/token",),
        gate="on",
    ),
    Scenario("jwt-refresh-gate-off", _jwt_refresh, ("/auth/refresh",)),
    Scenario("jwt-refresh-gate-on", _jwt_refresh, ("/auth/refresh",), gate="on"),
    Scenario("oauth2-refresh-gate-off", _oauth2_refresh, ("/oauth/token",)),
    Scenario("oauth2-refresh-gate-on", _oauth2_refresh, ("/oauth/token",), gate="on"),
    _sync_scenario("create", ("/sessions",)),
    _sync_scenario("next_trial", ("/next-trial",)),
    _sync_scenario("results", ("/next-trial", "/results")),
    _sync_scenario("finalize", ("/finalize",)),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
async def test_credential_post_redirect_is_refused_before_any_body_read(
    scenario, status, body, target, writes, monkeypatch, tmp_path
):
    if scenario.gate != "off":
        monkeypatch.delenv("TRAIGENT_TRANSPORT_GATE")
        if scenario.gate == "optimization-only":
            monkeypatch.setenv("TRAIGENT_OPTIMIZATION_ONLY", "1")
    origin = _origin_for(target, status, body, scenario.ok)
    try:
        if scenario.gate != "off":
            monkeypatch.setenv("TRAIGENT_ALLOW_PRIVATE_BACKEND", origin.url)
        started = time.monotonic()
        outcome = await scenario.run(origin.url, monkeypatch, tmp_path, writes)
        elapsed = time.monotonic() - started

        # original endpoint hit exactly once per expected path; target never
        assert len(origin.hits) == len(scenario.expected_paths), origin.hits
        for hit, suffix in zip(origin.hits, scenario.expected_paths, strict=True):
            assert hit.endswith(suffix), origin.hits
        assert target.hits == []
        if scenario.sends_api_key:
            assert len(origin.header_log) == len(origin.hits)
            assert [h.get("x-api-key") for h in origin.header_log] == [SYNC_KEY] * len(
                origin.hits
            ), origin.header_log
        # fixed text only: the refusal text, nothing the server said
        assert outcome.text.endswith(scenario.text), outcome.text
        not_echoed = SERVER_TEXT not in outcome.text and origin.url not in outcome.text
        assert not_echoed
        assert SECRET not in outcome.text
        assert outcome.unchanged
        writes.assert_none()
        assert elapsed < FAST_SECONDS, f"body was read: {elapsed:.1f}s"
    finally:
        origin.close()


# --- API-key validation, requests fallback (aiohttp unavailable) -----------------

_REQUESTS_FALLBACK_CASES = [
    ("302-location", 302, True, "complete"),
    ("302-no-location", 302, False, "complete"),
    ("307-location", 307, True, "complete"),
    ("302-truncated-body", 302, True, "truncated"),
    ("302-oversized-body", 302, True, "oversized"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "with_location", "body"),
    [c[1:] for c in _REQUESTS_FALLBACK_CASES],
    ids=[c[0] for c in _REQUESTS_FALLBACK_CASES],
)
async def test_api_key_validation_requests_fallback_refuses_redirect(
    status, with_location, body, target, writes, monkeypatch, tmp_path
):
    def respond(_path: str) -> tuple[int, dict[str, str], bytes]:
        headers = {"X-Body-Mode": body if body != "oversized" else "complete"}
        if with_location:
            headers["Location"] = f"{target.url}/stolen"
        payload = (
            SERVER_TEXT.encode() * 200_000
            if body == "oversized"
            else SERVER_TEXT.encode()
        )
        return status, headers, payload

    origin = _Loopback(respond)
    try:
        monkeypatch.setattr("traigent.cloud.auth.AIOHTTP_AVAILABLE", False)
        outcome = await _api_key(origin.url, monkeypatch, tmp_path, writes)
        assert len(origin.hits) == 1 and origin.hits[0].endswith("/keys/validate")
        assert target.hits == []
        assert outcome.text.endswith(REDIRECT_REFUSED_TEXT), outcome.text
        assert SERVER_TEXT not in outcome.text and origin.url not in outcome.text
        assert outcome.unchanged
        writes.assert_none()
    finally:
        origin.close()


# --- the shared helpers themselves: exception carries no server text ----------------


@pytest.mark.asyncio
@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("status", STATUSES)
async def test_async_helper_refusal_is_terminal_and_detached(status, body, target):
    import aiohttp

    origin = _origin_for(target, status, body)
    read = AsyncMock(side_effect=AssertionError("body read"))
    try:
        started = time.monotonic()
        async with aiohttp.ClientSession() as session:
            with pytest.raises(CredentialRedirectRefused) as err:
                await post_no_redirect_async(
                    session,
                    f"{origin.url}/x",
                    read=read,
                    operation="test",
                    no_egress=False,
                    json={"k": SECRET},
                )
        assert time.monotonic() - started < FAST_SECONDS
    finally:
        origin.close()
    read.assert_not_called()
    assert str(err.value) == REDIRECT_REFUSED_TEXT
    assert err.value.__cause__ is None and err.value.__context__ is None
    assert origin.hits == ["/x"] and target.hits == []


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("status", STATUSES)
def test_sync_helper_refusal_is_terminal_and_detached(status, body, target):
    origin = _origin_for(target, status, body)
    try:
        started = time.monotonic()
        with pytest.raises(CredentialRedirectRefused) as err:
            post_no_redirect_sync(
                requests.post,
                f"{origin.url}/x",
                operation="test",
                no_egress=False,
                json={"k": SECRET},
                timeout=30,
            )
        assert time.monotonic() - started < FAST_SECONDS
    finally:
        origin.close()
    assert str(err.value) == REDIRECT_REFUSED_TEXT
    assert err.value.__cause__ is None and err.value.__context__ is None
    assert origin.hits == ["/x"] and target.hits == []


def test_helpers_fail_closed_when_egress_is_disabled():
    from traigent.cloud.client import CloudEgressBlockedError

    post = MagicMock()
    with pytest.raises(CloudEgressBlockedError):
        post_no_redirect_sync(
            post, "http://127.0.0.1:9/x", operation="t", no_egress=True
        )
    post.assert_not_called()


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
    assert SECRET not in str(err.value)


# --- CLI credential POSTs (click commands driven with CliRunner) ---------------------

_DEVICE_CODE = "d" * 43
_AUTHORIZE_OK = json.dumps(
    {
        "success": True,
        "message": "ok",
        "data": {
            "device_code": _DEVICE_CODE,
            "user_code": "BCDF-GHJK",
            "verification_uri": "https://app.example.test/device",
            "verification_uri_complete": "https://app.example.test/device?c=1",
            "expires_in": 600,
            "interval": 1,
        },
    }
).encode()
_LOGIN_OK = json.dumps(
    {"success": True, "data": {"access_token": "jwt-value", "refresh_token": "r"}}
).encode()


@dataclass
class CliScenario:
    name: str
    args: tuple[str, ...]
    expected_paths: tuple[str, ...]
    ok: dict[str, bytes] | None = None
    env_api_key: bool = False


CLI_SCENARIOS = [
    CliScenario("cli-login-password", ("login", "--non-interactive"), ("/auth/login",)),
    CliScenario(
        "cli-login-api-key-creation",
        ("login", "--non-interactive"),
        ("/auth/login", "/keys"),
        ok={"/auth/login": _LOGIN_OK},
    ),
    CliScenario(
        "cli-login-env-key-check",
        ("login", "--non-interactive"),
        ("/keys/validate",),  # terminal: no password login after the refusal
        env_api_key=True,
    ),
    CliScenario(
        "cli-device-authorize",
        ("device-login", "--no-env-file"),
        ("/auth/device/authorize",),
    ),
    CliScenario(
        "cli-device-token",
        ("device-login", "--no-env-file"),
        ("/auth/device/authorize", "/auth/device/token"),
        ok={"/auth/device/authorize": _AUTHORIZE_OK},
    ),
    CliScenario(
        "cli-whoami",
        ("whoami", "tg_" + "a" * 61),  # pragma: allowlist secret
        ("/keys/validate",),
    ),
]


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("status", [302, 307])
@pytest.mark.parametrize("scenario", CLI_SCENARIOS, ids=lambda s: s.name)
def test_cli_credential_post_redirect_is_refused_before_any_body_read(
    scenario, status, body, target, monkeypatch, tmp_path
):
    from click.testing import CliRunner

    from traigent.cli import auth_commands

    config_dir = tmp_path / "traigent-config"
    monkeypatch.setattr(auth_commands, "TRAIGENT_CONFIG_DIR", config_dir)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(
        "TRAIGENT_MASTER_PASSWORD", "master-password-for-test"
    )  # pragma: allowlist secret
    monkeypatch.setenv("TRAIGENT_TENANT_ID", "tenant-1")
    monkeypatch.setenv("TRAIGENT_AUTH_EMAIL", "a@example.com")
    monkeypatch.setenv("TRAIGENT_AUTH_PASSWORD", SECRET)
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    if scenario.env_api_key:
        monkeypatch.setenv(
            "TRAIGENT_API_KEY", "tg_" + "b" * 61
        )  # pragma: allowlist secret

    async def fast_sleep(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(auth_commands.asyncio, "sleep", fast_sleep)

    origin = _origin_for(target, status, body, scenario.ok)
    try:
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
        monkeypatch.setenv("TRAIGENT_API_URL", f"{origin.url}")
        with ExitStack() as stack:
            spies = {
                name: stack.enter_context(
                    patch.object(
                        auth_commands.TraigentAuthCLI,
                        name,
                        autospec=True,
                        side_effect=getattr(auth_commands.TraigentAuthCLI, name),
                    )
                )
                for name in (
                    "_save_credentials",
                    "_persist_device_credentials",
                    "_save_api_key_to_env_file",
                    "_clear_credentials",
                )
            }
            started = time.monotonic()
            result = CliRunner().invoke(auth_commands.auth, list(scenario.args))
            elapsed = time.monotonic() - started

        assert result.exit_code != 0, result.output
        assert REDIRECT_REFUSED_TEXT in result.output.replace("\n", " "), result.output
        assert SERVER_TEXT not in result.output and SECRET not in result.output
        assert len(origin.hits) == len(scenario.expected_paths), origin.hits
        for hit, suffix in zip(origin.hits, scenario.expected_paths, strict=True):
            assert hit.endswith(suffix), origin.hits
        assert target.hits == []
        called = {k: v.call_count for k, v in spies.items() if v.call_count}
        assert not called, f"writes after a refused redirect: {called}"
        assert not config_dir.exists() or not list(config_dir.rglob("*"))
        assert not (tmp_path / ".env").exists()
        assert elapsed < FAST_SECONDS + 2, f"body was read: {elapsed:.1f}s"
    finally:
        origin.close()


# --- CLI password-login output carries no server-supplied value -----------------------


def _cli_env(monkeypatch, tmp_path, auth_commands) -> Path:
    config_dir = tmp_path / "traigent-config"
    monkeypatch.setattr(auth_commands, "TRAIGENT_CONFIG_DIR", config_dir)
    # Import-time constant: HOME changes after import do not reach it.
    monkeypatch.setattr(
        auth_commands, "CREDENTIALS_FILE", config_dir / "credentials.json"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(
        "TRAIGENT_MASTER_PASSWORD", "master-password-for-test"
    )  # pragma: allowlist secret
    monkeypatch.setenv("TRAIGENT_TENANT_ID", "tenant-1")
    monkeypatch.setenv("TRAIGENT_AUTH_EMAIL", "a@example.com")
    monkeypatch.setenv("TRAIGENT_AUTH_PASSWORD", SECRET)
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    return config_dir


def _cli_login_against(monkeypatch, tmp_path, respond) -> tuple[Any, _Loopback]:
    from click.testing import CliRunner

    from traigent.cli import auth_commands

    _cli_env(monkeypatch, tmp_path, auth_commands)
    origin = _Loopback(respond)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
    monkeypatch.setenv("TRAIGENT_API_URL", origin.url)
    try:
        result = CliRunner().invoke(auth_commands.auth, ["login", "--non-interactive"])
    finally:
        origin.close()
    return result, origin


def _everything_printed(result) -> str:
    return result.output + repr(result.exception) + str(result.exception)


def test_cli_login_200_failure_prints_no_server_error_text(monkeypatch, tmp_path):
    canary = "ServerErrorCanary7731"
    body = json.dumps({"success": False, "error": canary}).encode()
    result, origin = _cli_login_against(
        monkeypatch,
        tmp_path,
        lambda _p: (200, {"Content-Type": "application/json"}, body),
    )
    assert result.exit_code != 0, result.output
    assert len(origin.hits) == 1 and origin.hits[0].endswith("/auth/login")
    assert canary not in _everything_printed(result)
    assert SECRET not in _everything_printed(result)
    assert "login rejected by the backend" in result.output


def test_cli_login_non_200_prints_status_only_no_header_value(monkeypatch, tmp_path):
    canaries = {
        "X-Request-Id": "ReqIdCanary4412",
        "X-Trace-Id": "TraceIdCanary9086",
        "Content-Type": "application/ctcanary5521",
    }
    result, origin = _cli_login_against(
        monkeypatch, tmp_path, lambda _p: (401, dict(canaries), b"{}")
    )
    assert result.exit_code != 0, result.output
    assert len(origin.hits) == 1 and origin.hits[0].endswith("/auth/login")
    printed = _everything_printed(result)
    assert "401" in printed
    for value in canaries.values():
        assert value not in printed
    assert "Headers" not in result.output


def test_cli_login_undecodable_error_body_does_not_raise(monkeypatch, tmp_path):
    result, origin = _cli_login_against(
        monkeypatch,
        tmp_path,
        lambda _p: (
            401,
            {"Content-Type": "application/json; charset=utf-8"},
            b'{"error": "bad \xff\xfe byte"}',
        ),
    )
    assert result.exit_code != 0, result.output
    assert len(origin.hits) == 1 and origin.hits[0].endswith("/auth/login")
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert not isinstance(result.exception, UnicodeDecodeError)
    assert "UnicodeDecodeError" not in _everything_printed(result)
    assert "Traceback" not in result.output
    assert "bad" not in result.output


def test_cli_login_connection_error_prints_no_transport_derived_text(
    monkeypatch, tmp_path
):
    import socket

    from click.testing import CliRunner

    from traigent.cli import auth_commands

    canary = "ReqIdCanary4412"
    _cli_env(monkeypatch, tmp_path, auth_commands)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    srv.settimeout(0.2)
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            try:
                conn.settimeout(2)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                conn.sendall(f"HTTP/1.1 4O1 {canary}\r\n\r\n".encode())
            except OSError:
                pass
            finally:
                conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.getsockname()[1]}"
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", url)
    monkeypatch.setenv("TRAIGENT_API_URL", url)
    try:
        result = CliRunner().invoke(auth_commands.auth, ["login", "--non-interactive"])
    finally:
        stop.set()
        thread.join(timeout=5)
        srv.close()
    assert result.exit_code != 0, result.output
    assert "Connection error (" in result.output
    assert canary not in _everything_printed(result)
    assert SECRET not in _everything_printed(result)


# --- stored-key refusal is terminal ----------------------------------------------------


def test_cli_stored_key_check_redirect_refusal_is_terminal(
    target, monkeypatch, tmp_path
):
    from click.testing import CliRunner

    from traigent.cli import auth_commands

    _cli_env(monkeypatch, tmp_path, auth_commands)
    seeded = {
        "api_key": "tg_" + "c" * 61,  # pragma: allowlist secret
        "user": {"email": "stored@example.com"},
    }
    origin = _origin_for(target, 302, "complete")
    try:
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
        monkeypatch.setenv("TRAIGENT_API_URL", origin.url)
        # Seed through the real save path; read back through the real loader.
        assert auth_commands.TraigentAuthCLI()._save_credentials(seeded) is not None
        before = auth_commands.TraigentAuthCLI()._load_stored_credentials()
        assert before == seeded

        with patch.object(
            auth_commands.TraigentAuthCLI,
            "_clear_credentials",
            autospec=True,
            side_effect=auth_commands.TraigentAuthCLI._clear_credentials,
        ) as clear:
            result = CliRunner().invoke(
                auth_commands.auth, ["login", "--non-interactive"]
            )

        assert result.exit_code != 0, result.output
        assert len(origin.hits) == 1 and origin.hits[0].endswith("/keys/validate")
        assert target.hits == []
        clear.assert_not_called()
        after = auth_commands.TraigentAuthCLI()._load_stored_credentials()
        assert after == seeded
        assert SERVER_TEXT not in result.output and SECRET not in result.output
    finally:
        origin.close()


# --- #3395 named limits L1-L4 ----------------------------------------------------------


def _assert_fixed_failure(result, line: str, canary: str) -> None:
    assert line in result.output, result.output
    assert canary not in _everything_printed(result)
    assert result.exit_code == 1, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_cli_login_timeout_prints_type_name_only(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from traigent.cli import auth_commands

    canary = "TimeoutCanary5190"
    _cli_env(monkeypatch, tmp_path, auth_commands)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("TRAIGENT_API_URL", "http://127.0.0.1:9")
    with patch.object(
        auth_commands, "_post_credential", AsyncMock(side_effect=TimeoutError(canary))
    ):
        result = CliRunner().invoke(auth_commands.auth, ["login", "--non-interactive"])
    _assert_fixed_failure(result, "Connection timed out (TimeoutError)", canary)


def test_cli_login_non_text_charset_error_body_does_not_raise(monkeypatch, tmp_path):
    canary = "CharsetCanary8842"
    result, origin = _cli_login_against(
        monkeypatch,
        tmp_path,
        lambda _p: (
            401,
            {"Content-Type": "application/json; charset=base64"},
            json.dumps({"error": canary}).encode(),
        ),
    )
    assert len(origin.hits) == 1 and origin.hits[0].endswith("/auth/login")
    _assert_fixed_failure(result, "Authentication failed (HTTP 401)", canary)


@pytest.mark.parametrize(
    "payload",
    [
        ["LoginShapeCanary3307"],
        {"success": True, "data": "LoginShapeCanary3307"},
        {"success": False, "data": []},
        {"success": False, "data": ["LoginShapeCanary3307"]},
        {"success": True, "data": None},
    ],
    ids=[
        "list",
        "data-string",
        "failure-data-empty-list",
        "failure-data-list",
        "data-null",
    ],
)
def test_cli_login_200_non_object_json_is_unexpected_response(
    monkeypatch, tmp_path, payload
):
    body = json.dumps(payload).encode()
    result, origin = _cli_login_against(
        monkeypatch,
        tmp_path,
        lambda _p: (200, {"Content-Type": "application/json"}, body),
    )
    assert len(origin.hits) == 1 and origin.hits[0].endswith("/auth/login")
    _assert_fixed_failure(
        result, "Authentication failed: unexpected response", "LoginShapeCanary3307"
    )
    assert "Authentication failed: Authentication failed" not in result.output
    assert "invalid credentials" not in result.output


def test_cli_key_precheck_non_text_charset_body_does_not_raise(monkeypatch, tmp_path):
    from traigent.cli import auth_commands

    seeded = {
        "api_key": "tg_" + "e" * 61,  # pragma: allowlist secret
        "user": {"email": "stored@example.com"},
    }

    def respond(path):
        if path.endswith("/keys/validate"):
            return (
                200,
                {"Content-Type": "application/json; charset=base64"},
                json.dumps({"valid": True}).encode(),
            )
        return 401, {"Content-Type": "application/json"}, b"{}"

    from click.testing import CliRunner

    _cli_env(monkeypatch, tmp_path, auth_commands)
    assert auth_commands.TraigentAuthCLI()._save_credentials(seeded) is not None
    origin = _Loopback(respond)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", origin.url)
    monkeypatch.setenv("TRAIGENT_API_URL", origin.url)
    try:
        result = CliRunner().invoke(auth_commands.auth, ["login", "--non-interactive"])
    finally:
        origin.close()
    assert any(h.endswith("/keys/validate") for h in origin.hits), origin.hits
    # Indeterminate path: stored credentials kept, password login proceeds and
    # (here) fails with HTTP 401 -> exit 1.
    assert "Could not validate the stored API key (unreadable reply)" in result.output
    assert not isinstance(result.exception, LookupError)
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert result.exit_code == 1, result.output
    assert auth_commands.TraigentAuthCLI()._load_stored_credentials() == seeded


def test_cli_key_precheck_debug_log_carries_no_transport_text(
    monkeypatch, tmp_path, caplog
):
    import logging
    import socket
    import traceback

    from click.testing import CliRunner

    from traigent.cli import auth_commands

    canary = "PrecheckLogCanary6618"
    _cli_env(monkeypatch, tmp_path, auth_commands)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    srv.settimeout(0.2)
    stop = threading.Event()
    paths: list[str] = []

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            try:
                conn.settimeout(2)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                paths.append(data.split(b" ", 2)[1].decode("latin-1"))
                conn.sendall(f"HTTP/1.1 4O1 {canary}\r\n\r\n".encode())
            except OSError:
                pass
            finally:
                conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.getsockname()[1]}"
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", url)
    monkeypatch.setenv("TRAIGENT_API_URL", url)
    try:
        seeded = {
            "api_key": "tg_" + "d" * 61,  # pragma: allowlist secret
            "user": {"email": "stored@example.com"},
        }
        assert auth_commands.TraigentAuthCLI()._save_credentials(seeded) is not None
        with caplog.at_level(logging.DEBUG):
            result = CliRunner().invoke(
                auth_commands.auth, ["login", "--non-interactive"]
            )
    finally:
        stop.set()
        thread.join(timeout=5)
        srv.close()
    assert any(p.endswith("/keys/validate") for p in paths), paths
    validation = [r for r in caplog.records if "API key validation failed" in r.msg]
    assert validation, [r.getMessage() for r in caplog.records]
    for rec in caplog.records:
        text = rec.getMessage() + repr(rec.args)
        if rec.exc_info:
            text += "".join(traceback.format_exception(*rec.exc_info))
        assert canary not in text
    _assert_fixed_failure(result, "Connection error (", canary)
