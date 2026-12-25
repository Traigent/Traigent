"""Tests for BackendConfig URL/credential resolution and CLI auth payload."""

from __future__ import annotations

import json
import logging
from unittest.mock import AsyncMock, patch

import pytest

from traigent.config.backend_config import (
    DEFAULT_CLOUD_URL,
    SIGNUP_URL,
    BackendConfig,
    get_no_credentials_hint,
)


class TestBackendConfigStoredApiKey:
    """BackendConfig.get_api_key() should read stored api_key when env missing."""

    def test_returns_stored_api_key_when_env_missing(self):
        """When TRAIGENT_API_KEY is unset, should load api_key from stored creds."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_api_key_only",
                return_value="tg_stored_test_key",
            ),
        ):
            result = BackendConfig.get_api_key()

        assert result == "tg_stored_test_key"

    def test_env_var_takes_priority_over_stored(self):
        """TRAIGENT_API_KEY env var should take priority over stored creds."""
        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_API_KEY": "tg_env_key"},  # pragma: allowlist secret
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_api_key_only",
                return_value="tg_stored_key",
            ),
        ):
            result = BackendConfig.get_api_key()

        assert result == "tg_env_key"

    def test_does_not_return_jwt_when_no_api_key(self):
        """When stored creds have jwt_token but no api_key, should return None."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_api_key_only",
                return_value=None,
            ),
            patch("traigent.utils.env_config.is_backend_offline", return_value=True),
        ):
            result = BackendConfig.get_api_key()

        assert result is None

    def test_handles_import_error_gracefully(self):
        """If credential_manager import fails, should return None gracefully."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.dict("sys.modules", {"traigent.cloud.credential_manager": None}),
            patch("traigent.utils.env_config.is_backend_offline", return_value=True),
        ):
            result = BackendConfig.get_api_key()

        assert result is None

    def test_missing_api_key_logs_debug_not_warning(self, caplog):
        """Local/mock missing credentials should not emit happy-path warnings."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_api_key_only",
                return_value=None,
            ),
            patch("traigent.utils.env_config.is_backend_offline", return_value=False),
            caplog.at_level(logging.DEBUG, logger="traigent.config.backend_config"),
        ):
            result = BackendConfig.get_api_key()

        assert result is None
        missing_key_records = [
            record for record in caplog.records if "No API key found" in record.message
        ]
        assert len(missing_key_records) == 1
        assert missing_key_records[0].levelno == logging.DEBUG
        assert not any(
            record.levelno >= logging.WARNING for record in missing_key_records
        )


class TestBackendConfigStoredBackendUrl:
    """BackendConfig.get_backend_url() should read stored backend_url when env missing."""

    def test_returns_stored_backend_url_when_env_missing(self):
        """When env vars are unset, should load backend_url from stored creds."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value="https://api.traigent.ai",
            ),
        ):
            result = BackendConfig.get_backend_url()

        assert result == "https://api.traigent.ai"

    def test_env_var_takes_priority_over_stored(self):
        """TRAIGENT_BACKEND_URL env var should take priority over stored creds."""
        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_BACKEND_URL": "https://env.example.com"},
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value="https://stored.example.com",
            ),
        ):
            result = BackendConfig.get_backend_url()

        assert result == "https://env.example.com"

    def test_falls_back_to_default_when_no_stored_url(self):
        """When no env vars and no stored creds, should return default URL."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
        ):
            result = BackendConfig.get_backend_url()

        assert result == BackendConfig.DEFAULT_PROD_URL

    def test_invalid_configured_urls_do_not_log_raw_values(self, caplog):
        """Invalid configured URLs may contain credentials and must not be logged raw."""

        raw_url = "http://?api_key=tg_secret_backend_url"

        with caplog.at_level(logging.WARNING, logger="traigent.config.backend_config"):
            assert BackendConfig.normalize_backend_origin(raw_url) is None
            assert BackendConfig.split_api_url(raw_url) == (None, None)

        logged_text = "\n".join(caplog.messages)
        assert raw_url not in logged_text
        assert "tg_secret_backend_url" not in logged_text


class TestBackendConfigDefaultBehavior:
    """Verify default URL behavior for different environment configurations."""

    def test_no_env_no_creds_defaults_to_cloud(self):
        """Generic backend resolution should use the cloud URL when nothing is configured."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
        ):
            result = BackendConfig.get_backend_url()

        assert result == BackendConfig.DEFAULT_PROD_URL

    def test_cloud_helpers_default_to_cloud(self):
        """Cloud-facing entry points should default to the portal URL."""
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
        ):
            backend_result = BackendConfig.get_cloud_backend_url()
            api_result = BackendConfig.get_cloud_api_url()

        assert backend_result == BackendConfig.DEFAULT_PROD_URL
        assert api_result == f"{BackendConfig.DEFAULT_PROD_URL}/api/v1"

    def test_development_env_still_defaults_to_cloud(self):
        """Development env should not silently override the cloud-first default."""
        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_ENV": "development"},
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
        ):
            result = BackendConfig.get_backend_url()

        assert result == BackendConfig.DEFAULT_PROD_URL

    def test_explicit_env_var_overrides_everything(self):
        """TRAIGENT_BACKEND_URL should override all defaults."""
        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_BACKEND_URL": "https://custom.example.com"},
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value="https://stored.example.com",
            ),
        ):
            result = BackendConfig.get_backend_url()

        assert result == "https://custom.example.com"

    def test_cloud_env_warns_without_any_credentials(self):
        """Defaulting backend client config to cloud via env should log a warning."""
        from traigent.cloud.backend_components import BackendClientConfig

        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_BACKEND_URL": BackendConfig.DEFAULT_PROD_URL},
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
            patch(
                "traigent.config.backend_config.BackendConfig.has_auth_credentials",
                return_value=False,
            ),
            patch("traigent.cloud.backend_components.logger") as mock_logger,
        ):
            BackendClientConfig()

        mock_logger.warning.assert_called_once()
        warning_msg = mock_logger.warning.call_args[0][0]
        assert "no credentials found" in warning_msg

    def test_cloud_env_no_warning_with_stored_api_key(self):
        """Should NOT warn when cloud env config is paired with stored API keys."""
        from traigent.cloud.backend_components import BackendClientConfig

        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_BACKEND_URL": BackendConfig.DEFAULT_PROD_URL},
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
            patch(
                "traigent.config.backend_config.BackendConfig.has_auth_credentials",
                return_value=True,
            ),
            patch("traigent.cloud.backend_components.logger") as mock_logger,
        ):
            BackendClientConfig()

        mock_logger.warning.assert_not_called()

    def test_cloud_env_no_warning_with_stored_jwt_credentials(self):
        """JWT-authenticated CLI users should not get a missing-credentials warning."""
        from traigent.cloud.backend_components import BackendClientConfig

        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_BACKEND_URL": BackendConfig.DEFAULT_PROD_URL},
                clear=True,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_backend_url",
                return_value=None,
            ),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_credentials",
                return_value={"jwt_token": "header.payload.signature"},
            ),
            patch("traigent.cloud.backend_components.logger") as mock_logger,
        ):
            BackendClientConfig()

        mock_logger.warning.assert_not_called()


class TestCliAuthPayload:
    """CLI _authenticate_with_backend() should send the SDK preset and User-Agent."""

    @pytest.mark.asyncio
    async def test_key_creation_requires_explicit_tenant_id(self):
        """CLI auth must not silently create API keys against a server-default tenant."""
        from traigent.cli.auth_commands import TraigentAuthCLI
        from traigent.cloud.auth import AuthenticationError

        with (
            patch.dict(
                "os.environ", {"TRAIGENT_PROJECT_ID": "project_alpha"}, clear=True
            ),
            patch("aiohttp.ClientSession") as mock_session,
        ):
            cli = object.__new__(TraigentAuthCLI)
            cli.backend_api_url = "http://test/api/v1"
            cli.backend_url = "http://test"

            with pytest.raises(AuthenticationError, match="TRAIGENT_TENANT_ID"):
                await cli._authenticate_with_backend("a@b.com", "pass123")

        mock_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_key_creation_sends_sdk_preset_and_user_agent(self):
        """POST /keys payload selects the SDK preset; both requests need User-Agent."""
        from traigent.cli.auth_commands import TraigentAuthCLI

        # Mock responses for login (200) and key creation (201)
        login_response = AsyncMock()
        login_response.status = 200
        login_response.text = AsyncMock(
            return_value=json.dumps(
                {"success": True, "data": {"access_token": "fake_jwt"}}
            )
        )
        login_response.headers = {}

        key_response = AsyncMock()
        key_response.status = 201
        key_response.text = AsyncMock(
            return_value=json.dumps({"data": {"key": "tg_created_key"}})
        )
        key_response.headers = {}

        # Track all POST calls
        post_calls: list[dict] = []

        class FakeCtxManager:
            def __init__(self, resp):
                self.resp = resp

            async def __aenter__(self):
                return self.resp

            async def __aexit__(self, *args):
                pass

        class FakeSession:
            def __init__(self):
                self._call_idx = 0

            def post(self, url, **kwargs):
                post_calls.append({"url": url, **kwargs})
                resp = login_response if self._call_idx == 0 else key_response
                self._call_idx += 1
                return FakeCtxManager(resp)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        with (
            patch.dict(
                "os.environ",
                {
                    "TRAIGENT_TENANT_ID": "tenant_acme",
                    "TRAIGENT_PROJECT_ID": "project_alpha",
                },
                clear=True,
            ),
            patch("aiohttp.ClientSession", return_value=FakeSession()),
            patch.object(
                TraigentAuthCLI,
                "__init__",
                lambda self: (
                    setattr(self, "backend_api_url", "http://test/api/v1")
                    or setattr(self, "backend_url", "http://test")
                ),
            ),
        ):
            cli = object.__new__(TraigentAuthCLI)
            cli.backend_api_url = "http://test/api/v1"
            cli.backend_url = "http://test"
            result = await cli._authenticate_with_backend("a@b.com", "pass123")

        # Verify login request (first POST) has User-Agent
        login_call = post_calls[0]
        assert login_call["headers"]["User-Agent"] == "Traigent-SDK-CLI/1.0"
        assert login_call["headers"]["X-Tenant-Id"] == "tenant_acme"

        # Verify key creation request has User-Agent, tenant context, and the SDK preset.
        key_call = post_calls[1]
        assert key_call["headers"]["User-Agent"] == "Traigent-SDK-CLI/1.0"
        assert key_call["headers"]["X-Tenant-Id"] == "tenant_acme"

        payload = dict(key_call["json"])
        assert payload.pop("key_name").startswith("Traigent SDK CLI (")
        # Exact payload: the preset alone decides permissions and scopes.
        assert payload == {
            "scope_preset": "sdk-compat",
            "project_id": "project_alpha",
        }

        # Verify result
        assert result["api_key"] == "tg_created_key"  # pragma: allowlist secret

    @pytest.mark.asyncio
    async def test_key_creation_failure_does_not_reuse_access_token_as_refresh_token(
        self,
    ):
        """JWT fallback must not persist an access token under refresh_token."""
        from traigent.cli.auth_commands import TraigentAuthCLI

        login_response = AsyncMock()
        login_response.status = 200
        login_response.text = AsyncMock(
            return_value=json.dumps(
                {"success": True, "data": {"access_token": "fake_jwt"}}
            )
        )
        login_response.headers = {}

        key_response = AsyncMock()
        key_response.status = 500
        key_response.text = AsyncMock(return_value=json.dumps({"error": "down"}))
        key_response.headers = {}

        class FakeCtxManager:
            def __init__(self, resp):
                self.resp = resp

            async def __aenter__(self):
                return self.resp

            async def __aexit__(self, *args):
                pass

        class FakeSession:
            def __init__(self):
                self._call_idx = 0

            def post(self, _url, **_kwargs):
                resp = login_response if self._call_idx == 0 else key_response
                self._call_idx += 1
                return FakeCtxManager(resp)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_TENANT_ID": "tenant_acme"},
                clear=True,
            ),
            patch("aiohttp.ClientSession", return_value=FakeSession()),
        ):
            cli = object.__new__(TraigentAuthCLI)
            cli.backend_api_url = "http://test/api/v1"
            cli.backend_url = "http://test"
            result = await cli._authenticate_with_backend("a@b.com", "pass123")

        assert result["jwt_token"] == "fake_jwt"
        assert result["api_key"] is None
        assert "refresh_token" not in result

    @pytest.mark.asyncio
    async def test_key_creation_preserves_backend_refresh_token(self):
        """A real backend refresh token should still be persisted."""
        from traigent.cli.auth_commands import TraigentAuthCLI

        login_response = AsyncMock()
        login_response.status = 200
        login_response.text = AsyncMock(
            return_value=json.dumps(
                {
                    "success": True,
                    "data": {
                        "access_token": "fake_jwt",
                        "refresh_token": "real_refresh_token",
                    },
                }
            )
        )
        login_response.headers = {}

        key_response = AsyncMock()
        key_response.status = 201
        key_response.text = AsyncMock(
            return_value=json.dumps({"data": {"key": "tg_created_key"}})
        )
        key_response.headers = {}

        class FakeCtxManager:
            def __init__(self, resp):
                self.resp = resp

            async def __aenter__(self):
                return self.resp

            async def __aexit__(self, *args):
                pass

        class FakeSession:
            def __init__(self):
                self._call_idx = 0

            def post(self, _url, **_kwargs):
                resp = login_response if self._call_idx == 0 else key_response
                self._call_idx += 1
                return FakeCtxManager(resp)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_TENANT_ID": "tenant_acme"},
                clear=True,
            ),
            patch("aiohttp.ClientSession", return_value=FakeSession()),
        ):
            cli = object.__new__(TraigentAuthCLI)
            cli.backend_api_url = "http://test/api/v1"
            cli.backend_url = "http://test"
            result = await cli._authenticate_with_backend("a@b.com", "pass123")

        assert result["jwt_token"] == "fake_jwt"
        assert result["refresh_token"] == "real_refresh_token"
        assert result["api_key"] == "tg_created_key"  # pragma: allowlist secret


class TestCliAuthEnvFileGuard:
    """CLI should only write API keys to a local .env file."""

    def test_resolve_env_file_path_requires_dotenv_name(self, tmp_path):
        from traigent.cli.auth_commands import TraigentAuthCLI

        with patch("pathlib.Path.cwd", return_value=tmp_path):
            with pytest.raises(ValueError, match="must point to a .env file"):
                TraigentAuthCLI._resolve_env_file_path(tmp_path / "secrets.txt")

    def test_resolve_env_file_path_stays_within_cwd(self, tmp_path):
        from traigent.cli.auth_commands import TraigentAuthCLI

        outside = tmp_path.parent / ".env"
        with patch("pathlib.Path.cwd", return_value=tmp_path):
            with pytest.raises(ValueError, match="must remain within the current"):
                TraigentAuthCLI._resolve_env_file_path(outside)


class TestCentralizedCredentialHints:
    """Verify SIGNUP_URL is derived from DEFAULT_CLOUD_URL and appears in warnings."""

    def test_signup_url_is_portal_root(self):
        """SIGNUP_URL must equal the portal base (users register or login there)."""
        assert SIGNUP_URL == DEFAULT_CLOUD_URL

    def test_hint_contains_signup_url(self):
        """get_no_credentials_hint() must include the signup URL."""
        hint = get_no_credentials_hint()
        assert SIGNUP_URL in hint

    def test_class_constant_matches_module_constant(self):
        """BackendConfig.DEFAULT_PROD_URL must equal module-level DEFAULT_CLOUD_URL."""
        assert BackendConfig.DEFAULT_PROD_URL == DEFAULT_CLOUD_URL

    def test_get_api_key_debug_hint_includes_signup_url(self, caplog):
        """get_api_key() debug hint must contain the signup URL."""
        import logging

        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "traigent.cloud.credential_manager.CredentialManager.get_stored_api_key_only",
                return_value=None,
            ),
            patch("traigent.utils.env_config.is_backend_offline", return_value=False),
            caplog.at_level(logging.DEBUG, logger="traigent.config.backend_config"),
        ):
            BackendConfig.get_api_key()

        assert any(
            SIGNUP_URL in record.message and record.levelno == logging.DEBUG
            for record in caplog.records
        ), f"Expected {SIGNUP_URL!r} in debug messages: {caplog.messages}"

    def test_get_api_key_happy_path_does_not_log_key_length(self, caplog):
        import logging

        with (
            patch.dict(
                "os.environ",
                {"TRAIGENT_API_KEY": "tg_test_key"},  # pragma: allowlist secret
                clear=True,
            ),
            caplog.at_level(logging.INFO, logger="traigent.config.backend_config"),
        ):
            assert BackendConfig.get_api_key() == "tg_test_key"

        assert "length" not in caplog.text
        assert "TRAIGENT_API_KEY" not in caplog.text


class TestCliLoginProjectNotice:
    """Login tells the user when the new key is not tied to a project."""

    @staticmethod
    def _login_output(env: dict[str, str]) -> str:
        from traigent.cli import auth_commands

        cli = object.__new__(auth_commands.TraigentAuthCLI)
        with (
            patch.dict("os.environ", env, clear=True),
            patch.object(auth_commands, "console") as console,
            patch.object(cli, "_display_storage_location", create=True),
        ):
            cli._display_login_success(
                {"api_key": "k"},
                "a@b.com",
                "secure_store",  # pragma: allowlist secret
            )
        return "\n".join(str(c.args[0]) for c in console.print.call_args_list)

    def test_notice_shown_for_key_without_project(self):
        output = self._login_output({})

        assert "This API key is limited" in output
        assert "not tied to a project" in output
        assert (
            "it cannot start runs, or see the project's existing agents and runs, "
            "until you choose one." in output
        )
        assert "datasets" not in output
        assert "traigent auth logout" in output
        assert "TRAIGENT_PROJECT_ID" in output

    def test_no_notice_for_key_with_project(self):
        output = self._login_output({"TRAIGENT_PROJECT_ID": "project_alpha"})

        assert "API key generated" in output
        assert "limited" not in output
        assert "TRAIGENT_PROJECT_ID" not in output


class TestCliKeyRefusalMessage:
    """A refused key creation says why, without echoing anything the server sent."""

    @staticmethod
    def _output(status: int, body: str) -> str:
        from traigent.cli import auth_commands

        with patch.object(auth_commands, "console") as console:
            result = auth_commands._interpret_api_key_response(status, body)
        assert result == (None, None)
        return "\n".join(str(c.args[0]) for c in console.print.call_args_list)

    @pytest.mark.parametrize(
        ("error_code", "sentence"),
        [
            (
                "API_KEY_EXCEEDS_OWNER_ROLE",
                "Your role does not allow a key that can write.",
            ),
            (
                "PROJECT_FORBIDDEN",
                "Your role does not allow creating a key for this project.",
            ),
        ],
    )
    def test_viewer_refusal_names_the_role(self, error_code, sentence):
        body = json.dumps({"error_code": error_code, "message": "RAW-SERVER-TEXT"})

        output = self._output(403, body)

        assert sentence in output
        assert "Ask a project admin for the editor role." in output
        assert "Continuing with the login token only." in output
        assert "RAW-SERVER-TEXT" not in output

    @pytest.mark.parametrize(
        "body",
        [
            json.dumps(
                {
                    "error_code": "SOMETHING_NEW",
                    "message": "RAW-SERVER-TEXT",
                    "data": {"key": "SECRET-VALUE"},
                }
            ),
            json.dumps({"error_code": ["SECRET-VALUE"]}),
            json.dumps(["SECRET-VALUE"]),
            "<html>RAW-SERVER-TEXT SECRET-VALUE</html>",
        ],
    )
    def test_unknown_refusal_gives_status_and_no_server_text(self, body):
        output = self._output(418, body)

        assert "The server did not create an API key (HTTP 418)." in output
        assert "Continuing with the login token only." in output
        assert "RAW-SERVER-TEXT" not in output
        assert "SECRET-VALUE" not in output
        assert "SOMETHING_NEW" not in output
