"""CI/CD approval checks for optimization runs.

Functions to detect CI environments, validate approval tokens (legacy and
HMAC-signed), and gate optimization runs behind approvals.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import shlex
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from traigent.config.types import TraigentConfig
from traigent.security.fingerprint import keyed_fingerprint
from traigent.utils.exceptions import ConfigurationError, OptimizationError
from traigent.utils.logging import get_logger
from traigent.utils.secure_path import safe_open, validate_path

logger = get_logger(__name__)

# ISO 8601 timezone suffix for UTC (used in token validation)
_UTC_TIMEZONE_SUFFIX = "+00:00"
_LEGACY_TOKEN_MAX_TTL = timedelta(hours=24)


def _parse_expiry_utc(expires_str: Any) -> datetime:
    """Parse an ISO 8601 expiry timestamp that carries an explicit offset.

    Fails closed: only a string with an explicit UTC offset (or ``Z``) is
    accepted. A number, ``None``, a naive timestamp, a bare date or garbage
    raises ``ValueError`` so the caller denies approval (Traigent#3164). A
    naive timestamp is not guessed to be UTC: that would grant approval on an
    ambiguous instant.
    """
    if not isinstance(expires_str, str):
        raise ValueError("expiry must be an ISO-8601 string with an offset")
    text = expires_str
    if text.endswith("Z"):
        text = text[:-1] + _UTC_TIMEZONE_SUFFIX
    expires_at = datetime.fromisoformat(text)
    if expires_at.tzinfo is None or expires_at.utcoffset() is None:
        raise ValueError("expiry must carry an explicit UTC offset")
    try:
        return expires_at.astimezone(UTC)
    except OverflowError as exc:
        raise ValueError("expiry is out of range") from exc


def _is_ci_environment() -> bool:
    """Detect if running in a CI environment (robust detection - 10 providers)."""
    return (
        os.getenv("CI") in ("true", "1")
        or os.getenv("GITHUB_ACTIONS") in ("true", "1")
        or os.getenv("JENKINS_URL") is not None
        or os.getenv("GITLAB_CI") in ("true", "1")
        or os.getenv("CIRCLECI") in ("true", "1")
        or os.getenv("TRAVIS") in ("true", "1")
        or os.getenv("BUILDKITE") in ("true", "1")
        or os.getenv("TEAMCITY_VERSION") is not None
        or os.getenv("AZURE_HTTP_USER_AGENT") is not None
        or os.getenv("BITBUCKET_BUILD_NUMBER") is not None
    )


def _check_env_var_approval() -> bool:
    """Check if CI run is approved via environment variable."""
    if os.getenv("TRAIGENT_RUN_APPROVED") == "1":
        approved_by = os.getenv("TRAIGENT_APPROVED_BY", "environment_variable")
        # #2270: log a stable hash of the approver, never the raw principal —
        # matching the token-approval paths (9129247f).
        logger.info(
            "CI optimization approved by environment variable for approver_id=%s",
            _identifier_for_log(approved_by, prefix="env-approver"),
        )
        return True
    return False


def _sanitize_for_log(value: str, max_len: int = 50) -> str:
    """Sanitize user-controlled data for safe logging.

    Removes any characters that could be used for log injection attacks,
    keeping only alphanumeric characters and common safe symbols.
    """
    return "".join(c for c in str(value)[:max_len] if c.isalnum() or c in "-_@.")


def _identifier_for_log(value: Any, *, prefix: str) -> str:
    """Return a keyed non-reversible identifier for user-controlled log fields.

    Log-only; stable within a process (and across runs when
    ``TRAIGENT_PSEUDONYM_KEY`` is set).
    """
    try:
        digest = keyed_fingerprint(
            str(value)
            .encode("utf-8", errors="replace")
            .decode("utf-8", errors="replace"),
            "ci-approval-log",
            hex_chars=12,
        )
    except ValueError as exc:
        # A malformed key is a deployment error, not a bad token: raise a
        # ConfigurationError (not a ValueError) so the token-validation
        # ``except ValueError`` blocks cannot swallow or misattribute it.
        raise ConfigurationError(  # no-echo-ok: key env var name and length rule, never the key
            f"Invalid TRAIGENT_PSEUDONYM_KEY (needed to log approver ids): {exc}"
        ) from exc
    return f"{prefix}:{digest}"


def _validate_legacy_token(token_data: dict[str, Any]) -> bool:
    """Validate a legacy format approval token with a migration TTL cap."""
    if "approved_by" not in token_data or "expires_at" not in token_data:
        return False
    try:
        expires_at = _parse_expiry_utc(token_data["expires_at"])
        now = datetime.now(UTC)
        if expires_at - now > _LEGACY_TOKEN_MAX_TTL:
            logger.warning(
                "Legacy CI approval token rejected: expires_at is more than "
                "24 hours ahead (the maximum lifetime is 24 hours)."
            )
            return False
        if expires_at > now:
            logger.warning(
                "CI optimization approved by unsigned legacy token for approver_id=%s; "
                "migrate to HMAC-signed approval tokens",
                _identifier_for_log(
                    token_data.get("approved_by", "unknown"),
                    prefix="legacy-approver",
                ),
            )
            return True
        logger.warning(
            "Legacy CI approval token rejected: it expired at %s. Write a new "
            "token whose expires_at is in the future and at most 24 hours ahead.",
            expires_at.isoformat(),
        )
    except (ValueError, KeyError):
        logger.warning(
            "Legacy CI approval token rejected: expires_at is missing or not an "
            "ISO-8601 timestamp with an explicit offset (for example "
            "2030-01-01T00:00:00Z)."
        )
    return False


def _validate_hmac_token(token_data: dict[str, Any]) -> bool:
    """Validate an HMAC-signed approval token."""
    required_fields = ["approver", "expires_iso", "nonce", "signature"]
    if not all(field in token_data for field in required_fields):
        return False

    secret = os.getenv("TRAIGENT_APPROVAL_SECRET", "").encode()
    if not secret:
        logger.warning(
            "TRAIGENT_APPROVAL_SECRET not set; rejecting HMAC approval token "
            "because its signature cannot be verified"
        )
        return False

    # Compute expected signature
    payload = f"{token_data['approver']}|{token_data['expires_iso']}|{token_data['nonce']}".encode()
    expected_sig = base64.b64encode(
        hmac.new(secret, payload, hashlib.sha256).digest()
    ).decode()

    # Constant-time comparison
    signature = token_data.get("signature", "")
    if not (
        isinstance(signature, str)
        and signature.isascii()
        and hmac.compare_digest(signature, expected_sig)
    ):
        logger.warning("Token signature validation failed")
        return False

    # Check expiration
    try:
        expires_at = _parse_expiry_utc(token_data["expires_iso"])
        now = datetime.now(UTC)

        # Enforce max TTL of 24 hours from creation
        if expires_at - now > _LEGACY_TOKEN_MAX_TTL:
            logger.warning("Token TTL exceeds 24 hours, rejecting")
            return False
        if expires_at > now:
            logger.info(
                "CI optimization approved by HMAC token for approver_id=%s",
                _identifier_for_log(
                    token_data.get("approver", "unknown"),
                    prefix="hmac-approver",
                ),
            )
            return True
        logger.debug("Token expired")
    except (ValueError, KeyError):
        pass
    return False


def _check_token_file_approval(token_file: Path, base_dir: Path) -> bool:
    """Check if CI run is approved via token file."""
    if not token_file.exists():
        return False

    try:
        with safe_open(token_file, base_dir, mode="r", encoding="utf-8") as f:
            token_data = json.load(f)

        # A token that carries a signature is validated by its signature only.
        if isinstance(token_data, dict) and "signature" in token_data:
            return _validate_hmac_token(token_data)
        if _validate_hmac_token(token_data):
            return True
        if _validate_legacy_token(token_data):
            return True
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as e:  # JSONDecodeError is a ValueError; malformed shapes deny, never raise
        logger.debug(f"Invalid approval token: {e}")

    return False


def _approval_required_message(token_file: Path) -> str:
    """Build the CI approval error with an example that validates when copied.

    The example expiry is generated now (two hours ahead, inside the 24 hour
    cap) and the path is the one the gate actually reads, which follows
    ``TRAIGENT_RESULTS_FOLDER`` (#2834).
    """
    example_expiry = (datetime.now(UTC) + timedelta(hours=2)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    max_hours = int(_LEGACY_TOKEN_MAX_TTL.total_seconds() // 3600)
    return f"""
CI/CD Approval Required

This optimization was triggered in a CI environment and requires approval.
Mock and offline runs in CI are also covered; TRAIGENT_RUN_APPROVED=1 is the intended explicit approval signal.

To approve, use one of these methods:

1. Environment variable (recommended for CI):
   export TRAIGENT_RUN_APPROVED=1
   export TRAIGENT_APPROVED_BY="your_name"

2. Approval token file (expires_at must be an ISO-8601 string with an explicit
   offset such as Z, in the future and at most {max_hours} hours ahead):
   mkdir -p {shlex.quote(str(token_file.parent))} && echo '{{"approved_by": "your_name", "expires_at": "{example_expiry}"}}' > {shlex.quote(str(token_file))}

3. GitHub Actions with environment protection: protection only holds the job
   until reviewers approve. The job must still export TRAIGENT_RUN_APPROVED=1
   (method 1) after approval; Traigent does not read the protection state.
        """


def check_ci_approval(traigent_config: TraigentConfig) -> None:
    """Check if approval is required and granted for CI runs.

    This SDK-side gate applies to ``local`` execution mode only; in any other
    mode it returns immediately and approval is not checked here.

    Args:
        traigent_config: Traigent configuration

    Raises:
        OptimizationError: If running in CI without proper approval
    """
    if not traigent_config.is_local_mode():
        return

    # NOTE: ``TRAIGENT_MOCK_LLM`` no longer bypasses the CI approval gate
    # (S2-B retirement). Bypassing a security control based on an env var
    # was unsafe in production deployments where the variable could leak in.
    # Owner-affirmed on 2026-07-03: mock/offline runs are intentionally
    # included under a uniform CI-approval rule; do not re-add a mock-shaped
    # exemption.
    # CI runs that legitimately need to skip approval should use
    # ``TRAIGENT_RUN_APPROVED=1`` (signed token) explicitly.

    if not _is_ci_environment():
        return

    if _check_env_var_approval():
        return

    storage_path = traigent_config.get_local_storage_path()
    if storage_path is None:
        raise ConfigurationError("Storage path not configured")
    storage_root = Path(storage_path).expanduser().resolve()
    token_file = validate_path(
        storage_root / "approval.token", storage_root, must_exist=False
    )
    if _check_token_file_approval(token_file, storage_root):
        return

    raise OptimizationError(_approval_required_message(token_file))
