"""Centralized backend configuration for Traigent SDK.

This module provides a single source of truth for backend URL and API key configuration,
replacing hardcoded URLs scattered throughout the codebase.
"""

# Traceability: CONC-CloudService CONC-Security FUNC-CLOUD-HYBRID FUNC-SECURITY REQ-CLOUD-009 REQ-SEC-010 SYNC-CloudHybrid CONC-Layer-Core

from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlparse, urlunparse

from traigent.utils.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

#: Single source of truth for the default local backend URL.
#: Import this constant instead of repeating the literal string.
DEFAULT_LOCAL_URL = "http://localhost:5000"

#: Single source of truth for the default cloud portal URL.
#: Import this constant instead of repeating the literal string.
DEFAULT_CLOUD_URL = "https://portal.traigent.ai"

#: Portal URL shown in user-facing warnings (register or login).
SIGNUP_URL = DEFAULT_CLOUD_URL

#: Single source of truth for the pricing / plans page that every plan-limit,
#: licence-tier or quota error points to. The no-slash form is the one in the
#: marketing site's sitemap and canonical tag; the live site redirects it to
#: ``/pricing/`` (308), and both work.
PRICING_URL = "https://traigent.ai/pricing"


#: Environment variable that enables strict-endpoint (self-hosted) mode.
REQUIRE_EXPLICIT_ENDPOINT_ENV = "TRAIGENT_REQUIRE_EXPLICIT_ENDPOINT"
#: Environment variable selecting a deployment profile (``self_hosted``).
DEPLOYMENT_PROFILE_ENV = "TRAIGENT_DEPLOYMENT_PROFILE"

_TRUTHY = frozenset({"1", "true", "yes"})


class EndpointNotConfiguredError(ConfigurationError):
    """Raised in strict-endpoint mode when no backend endpoint is configured.

    Strict-endpoint (self-hosted) mode never falls back to the vendor-cloud
    default URL; the endpoint must be set explicitly.
    """


def is_strict_endpoint_mode() -> bool:
    """Return True when the SDK must not fall back to any vendor-cloud URL.

    Enabled by ``TRAIGENT_REQUIRE_EXPLICIT_ENDPOINT`` (``1``/``true``/``yes``)
    or ``TRAIGENT_DEPLOYMENT_PROFILE=self_hosted``. Default mode is unchanged.
    """
    if os.environ.get(REQUIRE_EXPLICIT_ENDPOINT_ENV, "").strip().lower() in _TRUTHY:
        return True
    profile = os.environ.get(DEPLOYMENT_PROFILE_ENV, "").strip().lower()
    return profile.replace("-", "_") == "self_hosted"


def _endpoint_required_error() -> EndpointNotConfiguredError:
    return EndpointNotConfiguredError(
        "No Traigent backend endpoint is configured and strict-endpoint "
        "(self-hosted) mode forbids the vendor-cloud default. Set "
        "TRAIGENT_BACKEND_URL (or TRAIGENT_API_URL) to your backend."
    )


def endpoint_missing_message(operation: str) -> str:
    """Warning text naming the setting a skipped backend operation needs."""
    return (
        f"Skipping {operation}: no Traigent backend endpoint is configured. "
        "Set TRAIGENT_BACKEND_URL (or TRAIGENT_API_URL); strict-endpoint "
        "(self-hosted) mode has no default."
    )


def get_signup_url() -> str | None:
    """Return the vendor signup URL, or None in strict-endpoint mode."""
    return None if is_strict_endpoint_mode() else SIGNUP_URL


def get_no_credentials_hint() -> str:
    """One-liner appended to missing-credentials warnings."""
    if is_strict_endpoint_mode():
        return "Run 'traigent auth login' against your configured backend."
    return f"Get started at {SIGNUP_URL} or run 'traigent auth login'."


class BackendConfig:
    """Centralized backend configuration management.

    This class provides a single source of truth for backend configuration,
    prioritizing environment variables and providing sensible defaults.
    """

    # Default backend URLs (overridable via environment variables)
    _FALLBACK_LOCAL_URL = DEFAULT_LOCAL_URL
    DEFAULT_PROD_URL = DEFAULT_CLOUD_URL
    _DEFAULT_API_PATH = "/api/v1"

    @classmethod
    def _get_default_local_url(cls) -> str:
        """Resolve default local URL with environment overrides."""
        return os.environ.get("TRAIGENT_DEFAULT_LOCAL_URL") or cls._FALLBACK_LOCAL_URL

    @classmethod
    def get_default_local_url(cls) -> str:
        """Public accessor for the default local backend URL."""
        return cls._get_default_local_url()

    @classmethod
    def _normalize_origin(cls, value: str | None) -> str | None:
        """Return sanitized origin (scheme + host) for the backend."""

        if not value:
            return None

        value = value.strip()
        if not value:
            return None

        # Ensure scheme is present; default to https
        if "://" not in value:
            value = f"https://{value}"

        parsed = urlparse(value)

        # If parsing failed to produce a netloc (e.g., value was bare host)
        if not parsed.netloc and parsed.path:
            parsed = urlparse(f"https://{parsed.path}")

        if not parsed.scheme or not parsed.netloc:
            logger.warning("Failed to normalize configured backend origin")
            return None

        normalized = urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))
        return normalized.rstrip("/")

    @classmethod
    def _extract_origin_and_path(
        cls, value: str | None
    ) -> tuple[str | None, str | None]:
        """Return origin and path components from a URL value."""

        if not value:
            return (None, None)

        value = value.strip()
        if not value:
            return (None, None)

        if "://" not in value:
            value = f"https://{value}"

        try:
            parsed = urlparse(value)
            if not parsed.netloc and parsed.path:
                parsed = urlparse(f"https://{parsed.path}")
            _ = parsed.port  # a malformed port raises ValueError here
        except ValueError:
            raise ValueError("configured backend URL could not be parsed") from None

        if not parsed.scheme or not parsed.netloc:
            logger.warning("Failed to parse configured backend URL")
            return (None, None)

        origin = urlunparse((parsed.scheme, parsed.netloc, "", "", "", "")).rstrip("/")
        path = parsed.path.rstrip("/") or None
        return (origin, path)

    @classmethod
    def _get_configured_backend_origin(cls) -> str | None:
        """Return an explicitly configured backend origin, if any."""
        backend_env = os.environ.get("TRAIGENT_BACKEND_URL")
        api_env = os.environ.get("TRAIGENT_API_URL")

        origin = cls._normalize_origin(backend_env)
        if origin:
            cls._log_env_backend_override_if_different("TRAIGENT_BACKEND_URL", origin)
            logger.debug("Using TRAIGENT_BACKEND_URL: %s", origin)
            return origin

        api_origin, _ = cls._extract_origin_and_path(api_env)
        if api_origin:
            cls._log_env_backend_override_if_different("TRAIGENT_API_URL", api_origin)
            logger.debug("Using TRAIGENT_API_URL origin: %s", api_origin)
            return api_origin

        # Check stored CLI credentials for backend URL
        try:
            from traigent.cloud.credential_manager import CredentialManager

            raw_url = CredentialManager.get_stored_backend_url()
            stored_url = cls._normalize_origin(raw_url) if raw_url else None
            if stored_url:
                logger.debug(
                    "Using backend URL from stored CLI credentials: %s", stored_url
                )
                return stored_url
        except (ImportError, AttributeError):
            # narrow: only expected on missing optional dep
            pass

        return None

    @classmethod
    def _log_env_backend_override_if_different(
        cls, env_name: str, env_origin: str
    ) -> None:
        """Log when an env backend URL intentionally overrides stored CLI state."""

        try:
            from traigent.cloud.credential_manager import CredentialManager

            raw_url = CredentialManager.get_stored_backend_url()
        except (ImportError, AttributeError):
            return

        stored_url = cls._normalize_origin(raw_url) if raw_url else None
        if stored_url and stored_url != env_origin:
            logger.info(
                "%s overrides stored CLI backend_url: stored=%s env=%s",
                env_name,
                stored_url,
                env_origin,
            )

    @classmethod
    def get_configured_backend_url(cls) -> str | None:
        """Return an explicitly configured backend origin, if available."""

        return cls._get_configured_backend_origin()

    @classmethod
    def get_backend_url(cls) -> str:
        """Get backend origin URL from environment, stored credentials, or local default.

        Priority:
            1. TRAIGENT_BACKEND_URL environment variable
            2. TRAIGENT_API_URL environment variable (origin extracted)
            3. Stored CLI credentials (backend_url from ``traigent auth login``)
            4. Local default URL
        """

        configured_origin = cls._get_configured_backend_origin()
        if configured_origin:
            return configured_origin

        if is_strict_endpoint_mode():
            raise _endpoint_required_error()

        # Default to cloud for end-users; SDK devs should set
        # TRAIGENT_BACKEND_URL=http://localhost:5000 explicitly.
        logger.debug("Using default cloud URL: %s", cls.DEFAULT_PROD_URL)
        return cls.DEFAULT_PROD_URL

    @classmethod
    def get_cloud_backend_url(cls) -> str:
        """Get backend origin URL for cloud-facing entry points."""

        configured_origin = cls._get_configured_backend_origin()
        if configured_origin:
            return configured_origin

        if is_strict_endpoint_mode():
            raise _endpoint_required_error()

        logger.debug("Using default cloud URL: %s", cls.DEFAULT_PROD_URL)
        return cls.DEFAULT_PROD_URL

    @classmethod
    def _build_api_url(cls, backend_origin: str) -> str:
        """Return the API base URL, respecting explicit API-path overrides."""

        api_env = os.environ.get("TRAIGENT_API_URL")
        if api_env:
            origin, path = cls._extract_origin_and_path(api_env)
            if origin:
                api_path = path or cls._DEFAULT_API_PATH
                return f"{origin}{api_path}"

        return f"{backend_origin}{cls._DEFAULT_API_PATH}"

    @classmethod
    def _derive_web_origin_from_api_origin(cls, origin: str | None) -> str | None:
        """Derive the portal/web origin from a backend API origin.

        In split-host deployments the API lives on ``api-*.traigent.ai`` while
        the portal SPA lives on ``portal-*.traigent.ai``.  This helper rewrites
        the ``api``/``api.``/``api-`` prefix to ``portal`` so that experiment
        view URLs resolve to the correct frontend host.

        Falls back to the original origin when no ``api`` prefix is found (e.g.
        single-origin dev stacks or prod where DEFAULT_PROD_URL already starts
        with ``portal``).
        """
        parsed_origin = cls._normalize_origin(origin)
        if not parsed_origin:
            return None
        parsed = urlparse(parsed_origin)
        host = parsed.hostname or ""
        if host == "api" or host.startswith("api.") or host.startswith("api-"):
            web_host = f"portal{host[3:]}"
            # Rebuild the authority from parsed parts (preserving any userinfo and
            # port) instead of string-replacing in the original-case netloc — the
            # latter misses uppercase hosts because ``parsed.hostname`` is
            # lowercased (e.g. ``API-DEV.traigent.ai`` would not be rewritten).
            userinfo = ""
            if parsed.username:
                userinfo = parsed.username
                if parsed.password:
                    userinfo += f":{parsed.password}"
                userinfo += "@"
            port = f":{parsed.port}" if parsed.port else ""
            netloc = f"{userinfo}{web_host}{port}"
            return urlunparse((parsed.scheme, netloc, "", "", "", "")).rstrip("/")
        return parsed_origin

    @classmethod
    def get_cloud_web_url(cls) -> str:
        """Return the portal/web origin used for user-facing experiment view URLs.

        Priority:
            1. ``TRAIGENT_WEB_URL`` environment variable (explicit override)
            2. ``TRAIGENT_PORTAL_URL`` environment variable (explicit override)
            3. Derive portal origin from the configured backend API origin by
               rewriting the ``api``/``api.``/``api-`` host prefix to ``portal``
               (handles split-host dev environments transparently).
            4. ``DEFAULT_PROD_URL`` (``https://portal.traigent.ai``)

        Prod installations have no ``api`` prefix in their configured origin so
        the derivation step is a no-op and the default is returned unchanged.
        """
        for env_var in ("TRAIGENT_WEB_URL", "TRAIGENT_PORTAL_URL"):
            origin = cls._normalize_origin(os.environ.get(env_var))
            if origin:
                return origin
        configured_origin = cls._get_configured_backend_origin()
        if configured_origin:
            return (
                cls._derive_web_origin_from_api_origin(configured_origin)
                or configured_origin
            )
        if is_strict_endpoint_mode():
            raise _endpoint_required_error()
        return cls.DEFAULT_PROD_URL

    @classmethod
    def get_default_cloud_url_or_raise(cls) -> str:
        """Return the vendor-cloud default URL; raise in strict-endpoint mode."""
        if is_strict_endpoint_mode():
            raise _endpoint_required_error()
        return DEFAULT_CLOUD_URL

    @classmethod
    def get_backend_api_url(cls) -> str:
        """Return the base API URL (including version path)."""

        return cls._build_api_url(cls.get_backend_url())

    @classmethod
    def get_cloud_api_url(cls) -> str:
        """Return the cloud API base URL (including version path)."""

        return cls._build_api_url(cls.get_cloud_backend_url())

    @classmethod
    def normalize_backend_origin(cls, value: str | None) -> str | None:
        """Public accessor for origin normalization."""

        return cls._normalize_origin(value)

    @classmethod
    def get_default_api_path(cls) -> str:
        """Return the default API path segment."""

        return cls._DEFAULT_API_PATH

    @classmethod
    def build_api_base(cls, origin: str | None = None) -> str:
        """Compose an API base URL from an origin."""

        resolved_origin = (origin or cls.get_backend_url()).rstrip("/")
        return f"{resolved_origin}{cls._DEFAULT_API_PATH}"

    @classmethod
    def split_api_url(cls, value: str | None) -> tuple[str | None, str | None]:
        """Public helper returning origin/path components for an API URL."""

        return cls._extract_origin_and_path(value)

    @classmethod
    def is_local_origin(cls, value: str | None) -> bool:
        """Return True when the provided backend origin targets localhost."""

        normalized = cls._normalize_origin(value)
        if not normalized:
            return False

        parsed = urlparse(normalized)
        hostname = (parsed.hostname or "").lower()
        return hostname in {"localhost", "127.0.0.1", "::1"}

    @classmethod
    def get_api_key(cls) -> str | None:
        """Get API key from environment or stored CLI credentials.

        Priority:
            1. TRAIGENT_API_KEY environment variable
            2. Stored CLI credentials (api_key only, not JWT)

        Returns:
            str | None: API key if configured, None otherwise
        """
        # Blank/whitespace-only values count as unset; padding (e.g. a trailing
        # newline from a CI secret) is stripped so it never reaches a header.
        api_key = (os.environ.get("TRAIGENT_API_KEY") or "").strip()
        if api_key:
            logger.debug("Using API key from TRAIGENT_API_KEY")
            return api_key

        # Fall through to CLI-stored credentials — api_key only, not JWT
        try:
            from traigent.cloud.credential_manager import CredentialManager

            stored_key = (CredentialManager.get_stored_api_key_only() or "").strip()
            if stored_key:
                logger.debug("Using API key from stored CLI credentials")
                return stored_key
        except (ImportError, AttributeError):
            # narrow: only expected on missing optional dep
            pass

        # Missing credentials are expected for local/mock runs. Keep the
        # actionable user-facing notice in the session fallback path; this
        # lower-level probe stays debug-only to avoid duplicate happy-path
        # warnings.
        from traigent.utils.env_config import is_backend_offline

        if not is_backend_offline():
            logger.debug(
                "No API key found (checked TRAIGENT_API_KEY and stored credentials). %s",
                get_no_credentials_hint(),
            )
        return None

    @classmethod
    def has_auth_credentials(cls) -> bool:
        """Check whether any non-empty backend credentials are available.

        This broader predicate is intended for UX warnings that should stay
        silent when the user is already authenticated via either API key or JWT.
        """
        if os.environ.get("TRAIGENT_API_KEY") or os.environ.get("TRAIGENT_JWT_TOKEN"):
            return True

        try:
            from traigent.cloud.credential_manager import CredentialManager

            stored_creds = CredentialManager.get_credentials()
        except (ImportError, OSError):
            # narrow: import/IO errors mean no stored creds
            return False

        return bool(stored_creds.get("api_key") or stored_creds.get("jwt_token"))

    @classmethod
    def is_local_backend(cls) -> bool:
        """Check if using local backend URL.

        Returns:
            bool: True if backend URL points to localhost
        """
        return cls.is_local_origin(cls.get_backend_url())

    @classmethod
    def requires_authentication(cls) -> bool:
        """Check if backend requires authentication.

        Local backends typically don't require authentication,
        while production backends always do.

        Returns:
            bool: True if authentication is required
        """
        # Local backends may not require authentication
        if cls.is_local_backend():
            # Check if explicitly enabled
            return os.environ.get("REQUIRE_LOCAL_AUTH", "false").lower() == "true"

        # Production always requires authentication
        return True

    @classmethod
    def get_config_summary(cls) -> dict[str, Any]:
        """Get current configuration summary for debugging.

        Returns:
            dict: Configuration summary (sanitized for logging)
        """
        api_key = cls.get_api_key()
        return {
            "backend_url": cls.get_backend_url(),
            "backend_api_url": cls.get_backend_api_url(),
            "api_key_configured": api_key is not None,
            "api_key_prefix": api_key[:8] + "..." if api_key else None,
            "is_local": cls.is_local_backend(),
            "requires_auth": cls.requires_authentication(),
            "environment": os.environ.get("TRAIGENT_ENV", "production"),
            "configured_via": next(
                (
                    env_var
                    for env_var in (
                        "TRAIGENT_BACKEND_URL",
                        "TRAIGENT_API_URL",
                    )
                    if os.environ.get(env_var)
                ),
                "default",
            ),
            "api_key_env": next(
                (
                    env_var
                    for env_var in ("TRAIGENT_API_KEY",)
                    if os.environ.get(env_var)
                ),
                None,
            ),
        }
