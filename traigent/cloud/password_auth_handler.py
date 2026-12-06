"""Password authentication handler for Traigent.

This module handles email/password authentication with rate limiting and
resilient backend communication.
Extracted from AuthManager to follow Single Responsibility Principle.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Security FUNC-SECURITY REQ-SEC-010

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import secrets
import time
import uuid
from typing import TYPE_CHECKING, Any, cast

from traigent.cloud._aiohttp_compat import AIOHTTP_AVAILABLE, aiohttp
from traigent.cloud.url_security import validate_cloud_base_url_async
from traigent.core.constants import MAX_RETRIES
from traigent.labels.transport_gate import TransportGateRefusal, gate_session
from traigent.utils.exceptions import NonRetryableError, RateLimitError
from traigent.utils.optimization_only_egress import OptimizationOnlyRefusal

if TYPE_CHECKING:
    from traigent.cloud.auth import AuthResult

logger = logging.getLogger(__name__)


class LoginRefused(NonRetryableError):
    """The login POST was refused before or instead of a normal answer.

    Terminal: the development mock-token fallback never runs after it.
    """


class RedirectRefused(LoginRefused):
    """The login endpoint answered with a 3xx; the credentials were not replayed."""


class PasswordAuthHandler:
    """Handles password-based authentication with rate limiting.

    This class manages:
    - Email/password validation
    - Rate limiting of login attempts
    - Backend authentication calls
    - Explicit development-only mock fallback
    """

    def __init__(self, *, no_egress: bool = False) -> None:
        """Initialize password auth handler."""
        self.no_egress = bool(no_egress)
        self._failed_attempts = 0
        self._last_failure_time = 0.0

        # Callbacks
        self._build_credentials_fn: Any = None
        self._store_tokens_fn: Any = None

    def set_callbacks(
        self,
        *,
        build_credentials: Any,
        store_tokens: Any,
    ) -> None:
        """Set callback functions for credential operations.

        Args:
            build_credentials: Callback to build credentials from token data
            store_tokens: Callback to store secure tokens
        """
        self._build_credentials_fn = build_credentials
        self._store_tokens_fn = store_tokens

    async def authenticate(self, credentials: dict[str, str]) -> AuthResult:
        """Authenticate using interactive login credentials.

        Args:
            credentials: Dictionary containing 'email' and 'password'

        Returns:
            AuthResult with authentication status
        """
        # Import at runtime to avoid circular import
        from traigent.cloud.auth import AuthResult, AuthStatus, InvalidCredentialsError

        try:
            if self._should_rate_limit():
                wait_time = self._get_rate_limit_wait()
                logger.warning(
                    f"Rate limited: waiting {wait_time}s after failed attempts"
                )
                await asyncio.sleep(wait_time)

            if not self._validate_credentials(credentials):
                self._record_failure()
                return AuthResult(
                    success=False,
                    status=AuthStatus.INVALID,
                    error_message="Invalid credential format",
                )

            token_data = await self._perform_authentication(credentials)
            if not token_data:
                self._record_failure()
                return AuthResult(
                    success=False,
                    status=AuthStatus.UNAUTHENTICATED,
                    error_message="Authentication failed",
                )

            # Success path
            auth_credentials = None
            if self._build_credentials_fn:
                auth_credentials = self._build_credentials_fn(token_data)

            if self._store_tokens_fn:
                self._store_tokens_fn(token_data)

            self._reset_failure_tracking()

            headers: dict[str, str] = {}
            if auth_credentials:
                if auth_credentials.jwt_token:
                    headers["Authorization"] = f"Bearer {auth_credentials.jwt_token}"
                if auth_credentials.api_key:
                    headers["X-API-Key"] = auth_credentials.api_key

            return AuthResult(
                success=True,
                status=AuthStatus.AUTHENTICATED,
                credentials=auth_credentials,
                headers=headers,
                expires_in=token_data.get("expires_in"),
            )

        except InvalidCredentialsError as exc:
            self._record_failure()
            return AuthResult(
                success=False, status=AuthStatus.INVALID, error_message=str(exc)
            )
        except Exception as exc:
            logger.error(f"Authentication error: {type(exc).__name__}: {exc}")
            self._record_failure()
            return AuthResult(
                success=False, status=AuthStatus.INVALID, error_message=str(exc)
            )

    def _should_rate_limit(self) -> bool:
        """Check if login attempts should be rate limited."""
        if self._failed_attempts >= 3:
            if time.time() - self._last_failure_time < 60:
                return True
        return False

    def _get_rate_limit_wait(self) -> float:
        """Calculate exponential backoff delay with jitter."""
        wait_time = min(2**self._failed_attempts, 60)
        jitter = secrets.randbelow(1000) / 1000
        return cast(float, wait_time + jitter)

    def _record_failure(self) -> None:
        """Record failed authentication attempt."""
        self._failed_attempts += 1
        self._last_failure_time = time.time()
        logger.warning(f"Authentication failure #{self._failed_attempts}")

    def _reset_failure_tracking(self) -> None:
        """Reset failure tracking after successful login."""
        self._failed_attempts = 0
        self._last_failure_time = 0.0

    def _validate_credentials(self, credentials: dict[str, str]) -> bool:
        """Validate email/password credentials without logging sensitive values."""
        if self._is_dev_mode_enabled():
            logger.warning(
                "Development mode enabled - credential format is still enforced"
            )

        required_fields = {"email", "password"}
        if not all(field in credentials for field in required_fields):
            logger.error("Missing required credential fields")
            return False

        email = credentials.get("email", "")
        if "@" not in email or len(email) < 5:
            logger.error("Invalid email format")
            return False

        password = credentials.get("password", "")
        if len(password) < 8:
            logger.error("Password does not meet minimum requirements")
            return False

        return True

    def _is_dev_mode_enabled(self) -> bool:
        """Return True when running in an explicitly non-production mode.

        Production detection wins: if ENVIRONMENT names the deployment as
        production, the dev/mock-auth bypass is refused even when callers
        set TRAIGENT_DEV_MODE=1 or TRAIGENT_ENV=dev. This protects against
        a stale dev env var leaking into a production deployment.
        """
        try:
            from traigent.utils.env_config import (
                resolve_environment_name,
                treat_as_production_policy,
            )

            if treat_as_production_policy():
                return False
        except Exception as e:  # pragma: no cover - defensive guard
            logger.debug(f"Could not resolve production env: {e}")
            return False

        # The resolver import succeeded above; otherwise this method already
        # failed closed before any dev/mock-auth checks.
        env = resolve_environment_name(default="") or ""
        if env in {"dev", "development", "local"}:
            return True

        if os.getenv("TRAIGENT_DEV_MODE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return True

        try:
            from traigent.config.backend_config import BackendConfig

            configured_backend = BackendConfig.get_configured_backend_url()
            if configured_backend and BackendConfig.is_local_origin(configured_backend):
                return True
        except Exception as e:
            logger.debug(f"Could not check local backend status: {e}")

        return False

    def _is_mock_auth_fallback_enabled(self) -> bool:
        """Return True only for explicit development mock-auth fallback."""
        if not self._is_dev_mode_enabled():
            return False
        return os.getenv("TRAIGENT_ALLOW_MOCK_PASSWORD_AUTH", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    async def _perform_authentication(
        self, credentials: dict[str, str]
    ) -> dict[str, Any] | None:
        """Perform backend authentication using resilient HTTP client."""
        from traigent.cloud.client import cloud_backend_egress_disabled

        if cloud_backend_egress_disabled(self.no_egress):
            logger.debug("Skipping password authentication: backend egress disabled")
            return None

        if not AIOHTTP_AVAILABLE:
            raise RuntimeError("aiohttp not available for authentication") from None

        # Import at runtime to avoid circular import
        from traigent.cloud.auth import InvalidCredentialsError
        from traigent.cloud.resilient_client import (
            ResilientClient,
            single_shot_unkeyed_auth_call,
        )
        from traigent.config.backend_config import BackendConfig

        try:
            backend_api_url = await validate_cloud_base_url_async(
                BackendConfig.get_cloud_api_url(),
                purpose="password authentication backend_url",
            )
        except ValueError as exc:
            logger.warning(
                "Rejected unsafe password authentication backend_url: %s", exc
            )
            return None

        login_url = f"{backend_api_url}/auth/login"

        client = ResilientClient(
            max_retries=MAX_RETRIES,
            base_delay=1.0,
            max_delay=10.0,
            jitter_factor=0.1,
        )

        async def perform_login():
            async with gate_session(aiohttp.ClientSession(trust_env=True)) as session:
                async with session.post(
                    login_url,
                    json={
                        "email": credentials["email"],
                        "password": credentials["password"],
                    },
                    headers={"Content-Type": "application/json"},
                    timeout=aiohttp.ClientTimeout(total=30),
                    # Never let aiohttp replay the credentials POST on a
                    # 307/308; a 3xx is a failure (#1975).
                    allow_redirects=False,
                ) as response:
                    await PasswordAuthHandler._check_login_response(
                        response, InvalidCredentialsError
                    )

                    data = await response.json()
                    if not data.get("success"):
                        raise ValueError("Authentication failed")

                    token_data = data.get("data", {})
                    access_token = token_data.get("access_token", "")
                    expires_in = token_data.get("expires_in", 3600)

                    if access_token and "." in access_token:
                        try:
                            expires_in = PasswordAuthHandler._jwt_expiry(
                                access_token, expires_in
                            )
                        except Exception as exc:
                            logger.debug(f"Failed to parse JWT expiry: {exc}")

                    token_data["expires_in"] = expires_in
                    return token_data

        async def login_refusal_terminal():
            try:
                return await perform_login()
            except (TransportGateRefusal, OptimizationOnlyRefusal):
                raise LoginRefused("Backend authentication refused") from None

        try:
            # Login is a non-idempotent POST with no Idempotency-Key: never
            # replay it on an ambiguous failure (#1975).
            result = await client.execute_with_retry(
                single_shot_unkeyed_auth_call(
                    login_refusal_terminal, passthrough=(InvalidCredentialsError,)
                ),
                operation_name="backend_authentication",
            )
            return cast(dict[str, Any] | None, result)
        except (InvalidCredentialsError, LoginRefused):
            raise
        except Exception as exc:
            if self._is_mock_auth_fallback_enabled():
                logger.warning(
                    "Explicit mock password auth enabled - using mock tokens because backend login failed: %s",
                    type(exc).__name__,
                )
                return self._build_dev_token_payload(credentials)

            logger.error("Authentication error: %s", type(exc).__name__)
            return None

    @staticmethod
    def _jwt_expiry(access_token: str, expires_in: Any) -> Any:
        parts = access_token.split(".")
        if len(parts) >= 2:
            payload = parts[1] + "=" * (4 - len(parts[1]) % 4)
            decoded = base64.urlsafe_b64decode(payload)
            jwt_data = json.loads(decoded)
            if "exp" in jwt_data:
                expires_in = max(0, jwt_data["exp"] - time.time())
        return expires_in

    @staticmethod
    async def _check_login_response(
        response: Any, invalid_credentials_error: type[Exception]
    ) -> None:
        if response.status == 401:
            raise invalid_credentials_error("Invalid credentials")
        if response.status == 429:
            await response.text()
            raise RateLimitError("Backend authentication rate limited")
        if 300 <= response.status < 400:
            # Terminal before the body is touched: a failing body read must not
            # turn the redirect into a generic, mock-fallback-eligible error.
            raise RedirectRefused("Backend authentication refused an HTTP redirect")
        if response.status != 200:
            await response.text()
            raise RuntimeError(
                f"Backend authentication failed with HTTP {response.status}"
            )

    def _build_dev_token_payload(
        self, credentials: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Generate mock tokens for development-only fallback."""
        email = (credentials or {}).get("email") or "dev@traigent.local"
        user_id = (credentials or {}).get("user_id") or f"dev-{uuid.uuid4()}"
        dev_key_suffix = "".join(
            secrets.choice(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"  # pragma: allowlist secret
            )
            for _ in range(61)
        )
        return {
            "access_token": f"dev-access-{uuid.uuid4()}",
            "refresh_token": f"dev-refresh-{uuid.uuid4()}",
            "api_key": f"tg_{dev_key_suffix}",
            "user": {"email": email, "id": user_id},
            "expires_in": 3600,
            "dev_mode": True,
        }
