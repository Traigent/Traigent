"""OIDC provider token cache honours the token's own expiry."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("jwt")

from traigent.security.auth import oidc as oidc_module  # noqa: E402
from traigent.security.auth.oidc import OIDCAuthProvider  # noqa: E402
from traigent.utils.exceptions import AuthenticationError  # noqa: E402

NOW = 1_800_000_000.0
TOKEN = "header.payload.signature"
TOKEN_HASH = hashlib.sha256(TOKEN.encode()).hexdigest()


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clk = _Clock(NOW)
    monkeypatch.setattr(oidc_module, "time", SimpleNamespace(time=clk.time))
    return clk


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> OIDCAuthProvider:
    monkeypatch.setattr(oidc_module, "PyJWKClient", MagicMock())
    return OIDCAuthProvider(
        {
            "client_id": "client",
            "issuer": "https://issuer.example.com",
            "jwks_uri": "https://issuer.example.com/jwks.json",
        }
    )


def _claims(exp: float) -> dict:
    return {"sub": "user-1", "iat": NOW, "exp": exp, "iss": "i", "roles": ["user"]}


@pytest.fixture
def decode(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock_jwt = MagicMock()
    mock_jwt.ExpiredSignatureError = type("ExpiredSignatureError", (Exception,), {})
    mock_jwt.InvalidTokenError = type("InvalidTokenError", (Exception,), {})
    monkeypatch.setattr(oidc_module, "jwt", mock_jwt)
    return mock_jwt.decode


class TestCacheHonoursTokenExpiry:
    def test_within_expiry_served_from_cache(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 100)
        assert provider.authenticate_oidc(TOKEN) is not None
        clock.now = NOW + 99
        assert provider.authenticate_oidc(TOKEN) is not None
        assert decode.call_count == 1

    @pytest.mark.parametrize("advance", [100, 101, 5000])
    def test_at_or_after_expiry_denied_from_cache(
        self, provider, clock, decode, advance
    ):
        decode.return_value = _claims(NOW + 100)
        assert provider.authenticate_oidc(TOKEN) is not None
        clock.now = NOW + advance
        with pytest.raises(AuthenticationError):
            provider.authenticate_oidc(TOKEN)
        assert decode.call_count == 1
        assert TOKEN_HASH not in provider._token_cache

    def test_cache_lifetime_capped_by_token_expiry(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 100)
        provider.authenticate_oidc(TOKEN)
        remaining = provider._token_cache[TOKEN_HASH]["expires_at"] - datetime.now(UTC)
        assert timedelta(seconds=98) < remaining <= timedelta(seconds=100)

    def test_cache_lifetime_capped_at_three_hundred_seconds(
        self, provider, clock, decode
    ):
        decode.return_value = _claims(NOW + 3000)
        provider.authenticate_oidc(TOKEN)
        remaining = provider._token_cache[TOKEN_HASH]["expires_at"] - datetime.now(UTC)
        assert timedelta(seconds=298) < remaining <= timedelta(seconds=300)

    def test_expiry_is_stored_with_claims(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 100)
        provider.authenticate_oidc(TOKEN)
        assert provider._token_cache[TOKEN_HASH]["exp"] == NOW + 100

    def test_lifetime_expired_entry_denied_explicitly(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 3000)
        provider.authenticate_oidc(TOKEN)
        provider._token_cache[TOKEN_HASH]["expires_at"] = datetime.now(UTC) - timedelta(
            seconds=1
        )
        with pytest.raises(AuthenticationError) as exc:
            provider.authenticate_oidc(TOKEN)
        assert str(exc.value) == (
            "OIDC authentication failed: cached token entry expired"
        )
        assert TOKEN_HASH not in provider._token_cache
        assert decode.call_count == 1

    def test_other_tokens_unaffected_by_stale_entry(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 100)
        provider.authenticate_oidc(TOKEN)
        clock.now = NOW + 200
        decode.return_value = {**_claims(NOW + 1000), "sub": "user-2"}

        other = provider.authenticate_oidc("other.token.value")

        # Verified on its own claims, not answered from the stale entry, which
        # is left alone and still refused.
        assert other is not None and other.user_id == "user-2"
        assert decode.call_count == 2
        assert TOKEN_HASH in provider._token_cache
        with pytest.raises(AuthenticationError):
            provider.authenticate_oidc(TOKEN)


class TestCacheUsesIntegerExpiryCutoff:
    def test_cached_hit_rejected_at_integer_cutoff(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 10.5)
        assert provider.authenticate_oidc(TOKEN) is not None
        clock.now = NOW + 10.25
        with pytest.raises(AuthenticationError):
            provider.authenticate_oidc(TOKEN)
        assert decode.call_count == 1

    def test_cached_hit_accepted_before_integer_cutoff(self, provider, clock, decode):
        decode.return_value = _claims(NOW + 10.5)
        assert provider.authenticate_oidc(TOKEN) is not None
        clock.now = NOW + 9.9
        assert provider.authenticate_oidc(TOKEN) is not None
        assert decode.call_count == 1


MARKER = "harmless-marker-7f3a"


def test_successful_login_does_not_log_the_username(
    provider, clock, decode, monkeypatch
):
    decode.return_value = {**_claims(NOW + 100), "preferred_username": MARKER}
    logger = MagicMock()
    monkeypatch.setattr(oidc_module, "logger", logger)

    user = provider.authenticate_oidc(TOKEN)

    assert user is not None and user.username == MARKER
    assert logger.info.called, "the success is still logged"
    # A plain flag, so a failure does not print the log records.
    leaked = MARKER in str(logger.method_calls)
    assert not leaked, "the username reached the log"


@pytest.mark.parametrize("error_name", ["InvalidTokenError", "RuntimeError"])
def test_token_error_text_is_not_logged_or_raised(
    provider, clock, decode, monkeypatch, error_name
):
    error_type = (
        RuntimeError
        if error_name == "RuntimeError"
        else oidc_module.jwt.InvalidTokenError
    )
    decode.side_effect = error_type(MARKER)
    logger = MagicMock()
    monkeypatch.setattr(oidc_module, "logger", logger)

    raised = ""
    try:
        assert provider.authenticate_oidc(TOKEN) is None
    except AuthenticationError as exc:
        raised = str(exc)

    assert logger.method_calls, "the failure is still logged"
    assert MARKER not in str(logger.method_calls)
    assert MARKER not in raised
    assert error_name in str(logger.method_calls)
