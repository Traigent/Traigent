"""Tests for CI/CD approval checks (traigent.core.ci_approval)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from traigent.core.ci_approval import (
    _check_env_var_approval,
    _check_token_file_approval,
    _is_ci_environment,
    _sanitize_for_log,
    _validate_hmac_token,
    _validate_legacy_token,
    check_ci_approval,
)
from traigent.utils.exceptions import ConfigurationError, OptimizationError


@contextmanager
def _simulated_local_tz(tz_name: str):
    """Temporarily force the process's local (POSIX) timezone via tzset.

    Used to prove that expiry comparisons are UTC-consistent regardless of
    the host's local wall-clock offset.
    """
    original = os.environ.get("TZ")
    os.environ["TZ"] = tz_name
    time.tzset()
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original
        time.tzset()


# ---------------------------------------------------------------------------
# _is_ci_environment
# ---------------------------------------------------------------------------


class TestIsCiEnvironment:
    """Test CI environment detection for 10 providers."""

    @pytest.mark.parametrize(
        "env_var,env_value",
        [
            ("CI", "true"),
            ("CI", "1"),
            ("GITHUB_ACTIONS", "true"),
            ("JENKINS_URL", "https://jenkins.example.com"),
            ("GITLAB_CI", "true"),
            ("CIRCLECI", "true"),
            ("TRAVIS", "true"),
            ("BUILDKITE", "true"),
            ("TEAMCITY_VERSION", "2023.1"),
            ("AZURE_HTTP_USER_AGENT", "vsts-agent"),
            ("BITBUCKET_BUILD_NUMBER", "42"),
        ],
    )
    def test_detects_ci_providers(self, env_var: str, env_value: str) -> None:
        with patch.dict(os.environ, {env_var: env_value}, clear=True):
            assert _is_ci_environment() is True

    def test_not_ci_when_no_env_vars(self) -> None:
        ci_vars = [
            "CI",
            "GITHUB_ACTIONS",
            "JENKINS_URL",
            "GITLAB_CI",
            "CIRCLECI",
            "TRAVIS",
            "BUILDKITE",
            "TEAMCITY_VERSION",
            "AZURE_HTTP_USER_AGENT",
            "BITBUCKET_BUILD_NUMBER",
        ]
        env = {k: v for k, v in os.environ.items() if k not in ci_vars}
        with patch.dict(os.environ, env, clear=True):
            assert _is_ci_environment() is False


# ---------------------------------------------------------------------------
# _check_env_var_approval
# ---------------------------------------------------------------------------


class TestCheckEnvVarApproval:
    def test_approved_when_env_set(self) -> None:
        with patch.dict(
            os.environ, {"TRAIGENT_RUN_APPROVED": "1", "TRAIGENT_APPROVED_BY": "tester"}
        ):
            assert _check_env_var_approval() is True

    def test_env_approval_logs_identifier_not_approver(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """#2270: the env-var path must not log the raw approver principal."""
        with (
            patch.dict(
                os.environ,
                {
                    "TRAIGENT_RUN_APPROVED": "1",
                    "TRAIGENT_APPROVED_BY": "alice@example.com",
                },
            ),
            caplog.at_level("INFO", logger="traigent.core.ci_approval"),
        ):
            assert _check_env_var_approval() is True

        assert "approver_id=env-approver:" in caplog.text
        assert "alice" not in caplog.text

    def test_approved_with_default_approver(self) -> None:
        env = {"TRAIGENT_RUN_APPROVED": "1"}
        # Remove TRAIGENT_APPROVED_BY if present
        cleaned = {k: v for k, v in os.environ.items() if k != "TRAIGENT_APPROVED_BY"}
        cleaned.update(env)
        with patch.dict(os.environ, cleaned, clear=True):
            assert _check_env_var_approval() is True

    def test_not_approved_when_env_unset(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_RUN_APPROVED"}
        with patch.dict(os.environ, env, clear=True):
            assert _check_env_var_approval() is False


# ---------------------------------------------------------------------------
# _sanitize_for_log
# ---------------------------------------------------------------------------


class TestSanitizeForLog:
    def test_strips_unsafe_chars(self) -> None:
        assert _sanitize_for_log("user<script>alert(1)") == "userscriptalert1"

    def test_preserves_safe_chars(self) -> None:
        assert _sanitize_for_log("user-name_123@test.com") == "user-name_123@test.com"

    def test_truncates_long_values(self) -> None:
        result = _sanitize_for_log("a" * 100, max_len=10)
        assert len(result) == 10


# ---------------------------------------------------------------------------
# _validate_legacy_token
# ---------------------------------------------------------------------------


class TestValidateLegacyToken:
    def test_valid_token_with_future_expiry(self) -> None:
        future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        token = {"approved_by": "tester", "expires_at": future}
        assert _validate_legacy_token(token) is True

    def test_valid_token_logs_identifier_not_approver(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        raw_approver = "user@example.com\ninject=true"
        token = {"approved_by": raw_approver, "expires_at": future}

        with caplog.at_level("WARNING", logger="traigent.core.ci_approval"):
            assert _validate_legacy_token(token) is True

        assert raw_approver not in caplog.text
        assert "legacy-approver:" in caplog.text

    def test_expired_token(self) -> None:
        past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        token = {"approved_by": "tester", "expires_at": past}
        assert _validate_legacy_token(token) is False

    def test_missing_approved_by(self) -> None:
        future = (datetime.now() + timedelta(hours=1)).isoformat()
        assert _validate_legacy_token({"expires_at": future}) is False

    def test_missing_expires_at(self) -> None:
        assert _validate_legacy_token({"approved_by": "tester"}) is False

    def test_invalid_date_format(self) -> None:
        token = {"approved_by": "tester", "expires_at": "not-a-date"}
        assert _validate_legacy_token(token) is False

    def test_z_suffix_handled(self) -> None:
        # Z suffix gets replaced with +00:00, producing a tz-aware datetime
        # Code then uses datetime.now().replace(tzinfo=UTC) — use large delta to be safe
        future = (datetime.now(UTC) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        token = {"approved_by": "tester", "expires_at": future}
        assert _validate_legacy_token(token) is True

    def test_far_future_unsigned_token_rejected(self) -> None:
        token = {"approved_by": "tester", "expires_at": "9999-12-31T23:59:59Z"}
        assert _validate_legacy_token(token) is False


class TestValidateLegacyTokenUtcConsistency:
    """Offsets are explicit, so host local time cannot skew expiry (#3164).

    A naive timestamp used to be guessed as UTC; it is now rejected outright.
    """

    def test_naive_expiry_rejected_regardless_of_host_tz(self) -> None:
        naive = (
            (datetime.now(UTC) + timedelta(hours=1)).replace(tzinfo=None).isoformat()
        )
        token = {"approved_by": "tester", "expires_at": naive}
        for tz in ("Etc/GMT+12", "Etc/GMT-14", "UTC"):
            with _simulated_local_tz(tz):
                assert _validate_legacy_token(token) is False

    def test_aware_non_utc_offset_compared_as_instant(self) -> None:
        tz = timezone(timedelta(hours=14))
        future = (datetime.now(tz) + timedelta(hours=1)).isoformat()
        past = (datetime.now(tz) - timedelta(minutes=1)).isoformat()
        for tz_name in ("Etc/GMT+12", "Etc/GMT-14", "UTC"):
            with _simulated_local_tz(tz_name):
                assert (
                    _validate_legacy_token({"approved_by": "t", "expires_at": future})
                    is True
                )
                assert (
                    _validate_legacy_token({"approved_by": "t", "expires_at": past})
                    is False
                )


# ---------------------------------------------------------------------------
# _validate_hmac_token
# ---------------------------------------------------------------------------


class TestValidateHmacToken:
    @staticmethod
    def _make_signed_token(
        approver: str = "ci-bot",
        expires_delta: timedelta = timedelta(hours=1),
        secret: str = "test-secret",  # pragma: allowlist secret
    ) -> dict:
        expires_iso = (datetime.now(UTC) + expires_delta).isoformat()
        nonce = "test-nonce-123"
        payload = f"{approver}|{expires_iso}|{nonce}".encode()
        sig = base64.b64encode(
            hmac.new(secret.encode(), payload, hashlib.sha256).digest()
        ).decode()
        return {
            "approver": approver,
            "expires_iso": expires_iso,
            "nonce": nonce,
            "signature": sig,
        }

    def test_valid_signed_token(self) -> None:
        token = self._make_signed_token()
        with patch.dict(
            os.environ,
            {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
        ):
            assert _validate_hmac_token(token) is True

    def test_valid_signed_token_logs_identifier_not_approver(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw_approver = "ci-bot@example.com\ninject=true"
        token = self._make_signed_token(approver=raw_approver)
        with (
            patch.dict(
                os.environ,
                {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
            ),
            caplog.at_level("INFO", logger="traigent.core.ci_approval"),
        ):
            assert _validate_hmac_token(token) is True

        assert raw_approver not in caplog.text
        assert "hmac-approver:" in caplog.text

    def test_invalid_signature(self) -> None:
        token = self._make_signed_token()
        token["signature"] = "invalid-sig"
        with patch.dict(
            os.environ,
            {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
        ):
            assert _validate_hmac_token(token) is False

    def test_expired_token(self) -> None:
        token = self._make_signed_token(expires_delta=timedelta(hours=-1))
        with patch.dict(
            os.environ,
            {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
        ):
            assert _validate_hmac_token(token) is False

    def test_ttl_exceeds_24h(self) -> None:
        token = self._make_signed_token(expires_delta=timedelta(hours=25))
        with patch.dict(
            os.environ,
            {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
        ):
            assert _validate_hmac_token(token) is False

    def test_missing_required_field(self) -> None:
        token = {"approver": "ci-bot", "expires_iso": "2030-01-01T00:00:00+00:00"}
        assert _validate_hmac_token(token) is False

    def test_no_secret_with_valid_expiry(self) -> None:
        """When the secret is not set, HMAC tokens fail closed."""
        future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        token = {
            "approver": "ci-bot",
            "expires_iso": future,
            "nonce": "n",
            "signature": "ignored",
        }
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_APPROVAL_SECRET"}
        with patch.dict(os.environ, env, clear=True):
            assert _validate_hmac_token(token) is False

    def test_no_secret_with_expired_token(self) -> None:
        past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        token = {
            "approver": "ci-bot",
            "expires_iso": past,
            "nonce": "n",
            "signature": "ignored",
        }
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_APPROVAL_SECRET"}
        with patch.dict(os.environ, env, clear=True):
            assert _validate_hmac_token(token) is False


SECRET = "test-secret"  # pragma: allowlist secret


class TestValidateHmacTokenUtcConsistency:
    """A naive expires_iso is rejected (no guessing UTC), whatever the host tz."""

    @staticmethod
    def _make_signed_token_naive(
        approver: str,
        expires_iso_naive: str,
        secret: str = "test-secret",  # pragma: allowlist secret
        nonce: str = "test-nonce-123",
    ) -> dict:
        payload = f"{approver}|{expires_iso_naive}|{nonce}".encode()
        sig = base64.b64encode(
            hmac.new(secret.encode(), payload, hashlib.sha256).digest()
        ).decode()
        return {
            "approver": approver,
            "expires_iso": expires_iso_naive,
            "nonce": nonce,
            "signature": sig,
        }

    def test_naive_past_expiry_rejected_when_host_tz_behind_utc(self) -> None:
        expired_naive = (
            (datetime.now(UTC) - timedelta(minutes=1)).replace(tzinfo=None).isoformat()
        )
        token = self._make_signed_token_naive("ci-bot", expired_naive)
        with (
            _simulated_local_tz("Etc/GMT+12"),
            patch.dict(
                os.environ,
                {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
            ),
        ):
            assert _validate_hmac_token(token) is False

    def test_naive_ttl_cap_enforced_when_host_tz_ahead_of_utc(self) -> None:
        far_future_naive = (
            (datetime.now(UTC) + timedelta(hours=30)).replace(tzinfo=None).isoformat()
        )
        token = self._make_signed_token_naive("ci-bot", far_future_naive)
        with (
            _simulated_local_tz("Etc/GMT-14"),
            patch.dict(
                os.environ,
                {"TRAIGENT_APPROVAL_SECRET": "test-secret"},  # pragma: allowlist secret
            ),
        ):
            assert _validate_hmac_token(token) is False

    def test_naive_future_expiry_rejected_regardless_of_host_tz(self) -> None:
        valid_naive = (
            (datetime.now(UTC) + timedelta(hours=1)).replace(tzinfo=None).isoformat()
        )
        token = self._make_signed_token_naive("ci-bot", valid_naive)
        for tz in ("Etc/GMT+12", "Etc/GMT-14", "UTC"):
            with (
                _simulated_local_tz(tz),
                patch.dict(
                    os.environ,
                    {"TRAIGENT_APPROVAL_SECRET": SECRET},
                ),
            ):
                assert _validate_hmac_token(token) is False


# ---------------------------------------------------------------------------
# _check_token_file_approval
# ---------------------------------------------------------------------------


class TestCheckTokenFileApproval:
    def test_returns_false_when_file_missing(self, tmp_path: Path) -> None:
        missing = tmp_path / "no-such-file.token"
        assert _check_token_file_approval(missing, tmp_path) is False

    def test_valid_legacy_token_file(self, tmp_path: Path) -> None:
        future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        token = {"approved_by": "tester", "expires_at": future}
        token_file = tmp_path / "approval.token"
        token_file.write_text(json.dumps(token))
        assert _check_token_file_approval(token_file, tmp_path) is True

    def test_invalid_json_token_file(self, tmp_path: Path) -> None:
        token_file = tmp_path / "approval.token"
        token_file.write_text("not-json")
        assert _check_token_file_approval(token_file, tmp_path) is False


# ---------------------------------------------------------------------------
# check_ci_approval (integration-level)
# ---------------------------------------------------------------------------


class TestCheckCiApproval:
    def test_skips_when_not_edge_analytics(self) -> None:
        config = MagicMock()
        config.is_edge_analytics_mode.return_value = False
        # Should not raise
        check_ci_approval(config)

    def test_mock_llm_no_longer_bypasses_ci_approval(self, tmp_path: Path) -> None:
        """S2-B retirement: TRAIGENT_MOCK_LLM=true must NOT skip CI approval.

        Previously, ``check_ci_approval`` short-circuited whenever
        ``is_mock_llm()`` returned True. That made a security gate
        bypassable by setting an env var, which was unsafe in production
        deployments where the variable could leak in. The bypass is removed.
        """
        config = MagicMock()
        config.is_edge_analytics_mode.return_value = True
        config.get_local_storage_path.return_value = str(tmp_path)
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_RUN_APPROVED"}
        env["TRAIGENT_MOCK_LLM"] = "true"
        with (
            patch("traigent.core.ci_approval._is_ci_environment", return_value=True),
            patch.dict(os.environ, env, clear=True),
        ):
            with pytest.raises(OptimizationError, match="CI/CD Approval Required"):
                check_ci_approval(config)

    def test_skips_when_not_ci(self) -> None:
        config = MagicMock()
        config.is_edge_analytics_mode.return_value = True
        with (
            patch("traigent.core.ci_approval._is_ci_environment", return_value=False),
        ):
            check_ci_approval(config)

    def test_raises_when_ci_no_approval(self, tmp_path: Path) -> None:
        config = MagicMock()
        config.is_edge_analytics_mode.return_value = True
        config.get_local_storage_path.return_value = str(tmp_path)
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_RUN_APPROVED"}
        with (
            patch("traigent.core.ci_approval._is_ci_environment", return_value=True),
            patch.dict(os.environ, env, clear=True),
        ):
            with pytest.raises(OptimizationError, match="CI/CD Approval Required"):
                check_ci_approval(config)

    def test_raises_when_storage_path_none(self) -> None:
        config = MagicMock()
        config.is_edge_analytics_mode.return_value = True
        config.get_local_storage_path.return_value = None
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_RUN_APPROVED"}
        with (
            patch("traigent.core.ci_approval._is_ci_environment", return_value=True),
            patch.dict(os.environ, env, clear=True),
        ):
            with pytest.raises(ConfigurationError, match="Storage path not configured"):
                check_ci_approval(config)

    def test_passes_with_env_var_approval(self) -> None:
        config = MagicMock()
        config.is_edge_analytics_mode.return_value = True
        with (
            patch("traigent.core.ci_approval._is_ci_environment", return_value=True),
            patch.dict(os.environ, {"TRAIGENT_RUN_APPROVED": "1"}),
        ):
            check_ci_approval(config)


def test_identifier_for_log_is_keyed_not_plain_sha256():
    import hashlib

    from traigent.core.ci_approval import _identifier_for_log

    out = _identifier_for_log("alice@example.com", prefix="u")
    assert hashlib.sha256(b"alice@example.com").hexdigest()[:12] not in out
    assert out == _identifier_for_log("alice@example.com", prefix="u")
    assert out.startswith("u:") and len(out) == len("u:") + 12


_BAD_KEY = {"TRAIGENT_PSEUDONYM_KEY": "short"}


def _hmac_token_dict(secret: str) -> dict[str, str]:
    expires = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = f"alice|{expires}|n1".encode()
    sig = base64.b64encode(
        hmac.new(secret.encode(), payload, hashlib.sha256).digest()
    ).decode()
    return {
        "approver": "alice",
        "expires_iso": expires,
        "nonce": "n1",
        "signature": sig,
    }


class TestBadPseudonymKeyFailsLoud:
    def test_env_approval_raises_configuration_error(self) -> None:
        with patch.dict(os.environ, {"TRAIGENT_RUN_APPROVED": "1", **_BAD_KEY}):
            with pytest.raises(ConfigurationError, match="TRAIGENT_PSEUDONYM_KEY"):
                _check_env_var_approval()

    def test_legacy_token_raises_configuration_error(self) -> None:
        expires = (datetime.now(UTC) + timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        token = {"approved_by": "alice", "expires_at": expires}
        with patch.dict(os.environ, _BAD_KEY):
            with pytest.raises(ConfigurationError, match="TRAIGENT_PSEUDONYM_KEY"):
                _validate_legacy_token(token)

    def test_hmac_token_raises_configuration_error(self) -> None:
        secret = "s3cret-approval-secret"  # pragma: allowlist secret
        with patch.dict(os.environ, {"TRAIGENT_APPROVAL_SECRET": secret, **_BAD_KEY}):
            with pytest.raises(ConfigurationError, match="TRAIGENT_PSEUDONYM_KEY"):
                _validate_hmac_token(_hmac_token_dict(secret))

    def test_token_file_path_raises_configuration_error(self, tmp_path: Path) -> None:
        expires = (datetime.now(UTC) + timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        token_file = tmp_path / "approval.token"
        token_file.write_text(json.dumps({"approved_by": "a", "expires_at": expires}))
        with patch.dict(os.environ, _BAD_KEY):
            with pytest.raises(ConfigurationError, match="TRAIGENT_PSEUDONYM_KEY"):
                _check_token_file_approval(token_file, tmp_path)

    def test_non_utf8_env_key_raises_configuration_error_without_key_bytes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_get = os.environ.get

        def fake_get(name: str, default: Any = None) -> Any:
            if name == "TRAIGENT_PSEUDONYM_KEY":
                return "\ud800" * 40
            return real_get(name, default)

        monkeypatch.setattr(os.environ, "get", fake_get)
        monkeypatch.setenv("TRAIGENT_RUN_APPROVED", "1")
        with pytest.raises(ConfigurationError, match="valid UTF-8 text") as ei:
            _check_env_var_approval()
        assert "\ud800" not in str(ei.value)

    def test_all_paths_still_approve_without_key(self) -> None:
        secret = "s3cret-approval-secret"  # pragma: allowlist secret
        expires = (datetime.now(UTC) + timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_PSEUDONYM_KEY"}
        env.update({"TRAIGENT_RUN_APPROVED": "1", "TRAIGENT_APPROVAL_SECRET": secret})
        with patch.dict(os.environ, env, clear=True):
            assert _check_env_var_approval() is True
            assert _validate_legacy_token(
                {"approved_by": "alice", "expires_at": expires}
            )
            assert _validate_hmac_token(_hmac_token_dict(secret))
