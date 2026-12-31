"""Secure JWT token validation for Traigent SDK - Production Hardened Version."""

# Traceability: CONC-Security CONC-Quality-Security FUNC-SECURITY FUNC-SEC-TOKEN-MGMT REQ-SEC-010 REQ-CLOUD-009 SYNC-CloudHybrid

from __future__ import annotations

import hashlib
import heapq
import hmac
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from traigent.security.redaction import redact_sensitive_text

try:
    import jwt

    from traigent.security.jwks_client import CappedPyJWKClient

    # Same module-level name as before; the subclass caps and depth-guards the
    # JWKS fetch.
    PyJWKClient: Any = CappedPyJWKClient
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False

logger = logging.getLogger(__name__)

# Error message constants
_TOKEN_EXPIRED_ERROR = "Token has expired"


def _safe_error_detail(error: object, token: str) -> str:
    """Return parser detail without exposing a token or its leading bytes."""
    detail = redact_sensitive_text(str(error)) or "validation error"
    # Exceptions are not expected to echo the input token, but keep this
    # boundary defensive: some parsers include the complete value or a short
    # prefix in their diagnostic text.
    for prefix_length in (len(token), 16, 12, 8):
        if prefix_length <= len(token):
            detail = detail.replace(token[:prefix_length], "[REDACTED]")
    return detail


class JWTValidationError(Exception):
    """Base class for JWT validation errors."""


class JWTSignatureError(JWTValidationError):
    """JWT signature validation failed."""


class JWTExpiredError(JWTValidationError):
    """JWT token has expired."""


class JWTInvalidError(JWTValidationError):
    """JWT token is invalid."""


class JWTSecurityError(JWTValidationError):
    """JWT security check failed."""


class ValidationMode(Enum):
    """JWT validation modes - production hardened."""

    PRODUCTION = "production"  # Full verification, no bypass allowed
    STAGING = "staging"  # Full verification with extended logging
    DEVELOPMENT = "development"  # Verified with configured key; relaxed claims


@dataclass
class JWTValidationResult:
    """Result of JWT validation with security metadata."""

    valid: bool
    payload: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] | None = None
    expires_at: float | None = None
    security_metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []
        if self.security_metadata is None:
            self.security_metadata = {}


def _validate_production_configuration(self: Any) -> None:
    if not self.jwks_url:
        raise JWTSecurityError("JWKS URL required for production mode JWT validation")
    if not self.issuer:
        raise JWTSecurityError("Issuer required for production mode JWT validation")
    if not self.audience:
        raise JWTSecurityError("Audience required for production mode JWT validation")


def _validate_staging_configuration(self: Any) -> None:
    # Staging is production-equivalent for trust decisions.  It may add
    # diagnostics, but it must never accept a token without the same
    # trust anchors and claim configuration as production.
    if not self.jwks_url:
        raise JWTSecurityError("JWKS URL required for staging mode JWT validation")
    if not self.issuer:
        raise JWTSecurityError("Issuer required for staging mode JWT validation")
    if not self.audience:
        raise JWTSecurityError("Audience required for staging mode JWT validation")


def _validate_signing_key_strength(
    min_key_sizes: dict[str, int], signing_key: Any
) -> None:
    if hasattr(signing_key.key, "key_size"):
        algorithm = signing_key.algorithm_name
        min_size = min_key_sizes.get(algorithm)
        if min_size is not None:
            actual_size = signing_key.key.key_size
            if actual_size < min_size:
                raise JWTSecurityError(
                    f"Key size {actual_size} bits below minimum {min_size} bits for {algorithm}"
                )
        else:
            # Unknown algorithm - log warning but allow PyJWT to validate
            logger.warning(
                f"Unknown algorithm '{algorithm}' - key size validation skipped, "
                f"relying on PyJWT built-in validation"
            )


def _elapsed_seconds() -> float:
    """Elapsed-time clock that keeps counting across suspend where possible.

    ``CLOCK_BOOTTIME`` (Linux) includes suspend; elsewhere fall back to
    ``time.monotonic()``, which on some platforms pauses during suspend (that
    only lengthens record retention: the safe direction).
    """
    boottime = getattr(time, "CLOCK_BOOTTIME", None)
    if boottime is not None:
        return time.clock_gettime(boottime)
    return time.monotonic()


class SecureJWTValidator:
    """Production-hardened JWT token validator with enhanced security.

    Thread Safety:
        This class is thread-safe. The JWT ID replay detection mechanism
        uses a lock (_jti_lock) to protect concurrent access to the
        _seen_jti set, preventing race conditions during token validation.
    """

    # Security constants
    MAX_TOKEN_AGE_SECONDS = 3600  # 1 hour max token age
    ALLOWED_ALGORITHMS = ["RS256", "ES256"]  # Only secure algorithms
    DEVELOPMENT_TOKEN_LIFETIME = 300  # 5 minutes for dev tokens

    # Algorithm-specific minimum key sizes (in bits)
    # RS256: RSA with SHA-256, minimum 2048 bits per NIST recommendations
    # ES256: ECDSA with P-256 curve, key size is fixed at 256 bits
    MIN_KEY_SIZES = {
        "RS256": 2048,
        "RS384": 2048,
        "RS512": 2048,
        "PS256": 2048,
        "PS384": 2048,
        "PS512": 2048,
        "ES256": 256,  # P-256 curve - fixed size
        "ES384": 384,  # P-384 curve - fixed size
        "ES512": 521,  # P-521 curve - fixed size (521 bits, not 512)
    }

    def __init__(
        self,
        jwks_url: str | None = None,
        issuer: str | None = None,
        audience: str | None = None,
        validation_mode: ValidationMode = ValidationMode.PRODUCTION,
        require_nbf: bool = True,
        require_jti: bool = True,
        max_clock_skew: int = 30,
        development_public_key: str | None = None,
    ) -> None:
        """Initialize secure JWT validator.

        Args:
            jwks_url: URL for JSON Web Key Set
            issuer: Expected token issuer
            audience: Expected token audience
            validation_mode: Validation mode (production by default)
            require_nbf: Require 'not before' claim
            require_jti: Require JWT ID for replay protection
            max_clock_skew: Maximum allowed clock skew in seconds
            development_public_key: Optional PEM public key for development validation.
                Development validation fails closed when neither this key nor a JWKS
                URL is configured; signatures are always verified.
        """
        self.jwks_url = jwks_url
        self.issuer = issuer
        self.audience = audience
        self.validation_mode = validation_mode
        self.require_nbf = require_nbf
        self.require_jti = require_jti
        self.max_clock_skew = max_clock_skew
        self.development_public_key = development_public_key or os.getenv(
            "TRAIGENT_DEV_JWT_PUBLIC_KEY"
        )
        self._jwks_client = None
        self._seen_jti: set[Any] = set()  # Track JWT IDs for replay protection
        self._jti_lock = threading.Lock()  # Protect _seen_jti from race conditions
        self._jti_heap: list[tuple[float, str]] = []  # (eviction time, jti)
        # High-water mark of eviction deadlines already popped. A token whose
        # retention ends at or before it may have had its record evicted, so
        # it is refused. Monotonic by construction (``max``), hence immune to
        # wall-clock steps backwards; clear_jti_cache() keeps it (fail-safe).
        self._jti_evicted_through = float("-inf")
        # (wall, elapsed) pair the eviction clock is derived from, taken once
        # at construction (never re-anchored). Only wall-clock steps after
        # this point are bounded; a wall clock already wrong now is the anchor.
        self._clock_anchor: tuple[float, float] = (time.time(), _elapsed_seconds())
        self._clock_step_warned = False
        self._validation_metrics: dict[str, Any] = {
            "total_validations": 0,
            "successful_validations": 0,
            "failed_validations": 0,
            "security_violations": 0,
        }

        # Security checks on initialization
        self._validate_configuration()

        if not JWT_AVAILABLE:
            if self.validation_mode == ValidationMode.PRODUCTION:
                raise JWTSecurityError(
                    "PyJWT not available - JWT validation is required for production security"
                )
            else:
                logger.warning(
                    "PyJWT not available - JWT validation will use minimal security checks only. "
                    "Install PyJWT for full security validation."
                )

    def _validate_configuration(self) -> None:
        """Validate security configuration."""
        # Check if running in production without proper configuration
        if self.validation_mode == ValidationMode.PRODUCTION:
            _validate_production_configuration(self)
        elif self.validation_mode == ValidationMode.STAGING:
            _validate_staging_configuration(self)
        elif self.validation_mode == ValidationMode.DEVELOPMENT:
            # Development may relax issuer/audience requirements, but still
            # requires a configured asymmetric verification key (or JWKS URL)
            # at validation time.
            missing_configs = []
            if not self.jwks_url and not self.development_public_key:
                missing_configs.append("JWKS URL or development public key")
            if not self.issuer:
                missing_configs.append("issuer")
            if not self.audience:
                missing_configs.append("audience")

            if missing_configs:
                logger.warning(
                    f"JWT validation in {self.validation_mode.value} mode without: {', '.join(missing_configs)}. "
                    f"This is acceptable for testing but not for production."
                )

        # Warn about non-production modes
        if self.validation_mode != ValidationMode.PRODUCTION:
            logger.warning(
                f"JWT validation running in {self.validation_mode.value} mode - "
                f"NOT suitable for production use"
            )

        # Check environment for security bypass attempts
        if os.getenv("TRAIGENT_JWT_BYPASS"):
            raise JWTSecurityError(
                "JWT bypass environment variable detected - this is not allowed"
            )

    def _get_jwks_client(self) -> Any:
        """Get JWKS client for signature verification."""
        if not self.jwks_url:
            if self.validation_mode != ValidationMode.PRODUCTION:
                return None
            raise JWTSecurityError("JWKS URL not configured")

        if self._jwks_client is None:
            try:
                self._jwks_client = PyJWKClient(
                    self.jwks_url,
                    cache_keys=True,
                    max_cached_keys=16,
                    cache_jwk_set=True,
                )
            except Exception as e:
                if self.validation_mode != ValidationMode.PRODUCTION:
                    logger.error(f"Failed to initialize JWKS client: {e}")
                    return None
                raise JWTSecurityError(f"Failed to initialize JWKS client: {e}") from e

        return self._jwks_client

    def validate_token(self, token: str) -> JWTValidationResult:
        """Validate JWT token with comprehensive security checks."""
        self._validation_metrics["total_validations"] += 1

        try:
            # Input validation
            if not token or not isinstance(token, str):
                raise JWTInvalidError("Invalid token format")

            # Check token length (prevent DoS)
            if len(token) > 10000:  # Reasonable max JWT size
                raise JWTSecurityError("Token exceeds maximum allowed size")

            # Route to appropriate validation method
            if self.validation_mode == ValidationMode.PRODUCTION:
                result = self._validate_strict(token)
            elif self.validation_mode == ValidationMode.STAGING:
                result = self._validate_staging(token)
            elif self.validation_mode == ValidationMode.DEVELOPMENT:
                result = self._validate_development_secure(token)
            else:
                raise JWTSecurityError(
                    f"Invalid validation mode: {self.validation_mode}"
                )

            if result.valid:
                self._validation_metrics["successful_validations"] += 1
            else:
                self._validation_metrics["failed_validations"] += 1

            return result

        except JWTSecurityError:
            self._validation_metrics["security_violations"] += 1
            raise
        except Exception as e:
            self._validation_metrics["failed_validations"] += 1
            return JWTValidationResult(
                valid=False, error=f"Token validation failed: {e}"
            )

    def _required_claims(self) -> list[str]:
        """Claims that must be present, in PyJWT 2.x ``options["require"]`` form."""
        required = ["exp", "iat"]
        if self.require_nbf:
            required.append("nbf")
        if self.require_jti:
            required.append("jti")
        return required

    def _eviction_now(self) -> float:
        """Clock for jti eviction: ``min(wall, wall_anchor + elapsed delta)``.

        The anchor is fixed at construction. A forward wall-clock step cannot
        evict records early nor inflate the eviction watermark (the derived
        clock keeps real elapsed time), and ``min`` keeps the result from ever
        running ahead of the wall clock, so after a backward step the
        watermark, which only grows, still refuses replays. Caller holds
        ``_jti_lock``.
        """
        wall = time.time()
        wall_anchor, elapsed_anchor = self._clock_anchor
        derived = wall_anchor + (_elapsed_seconds() - elapsed_anchor)
        ahead = wall - derived > self.max_clock_skew
        if ahead and not self._clock_step_warned:
            logger.warning(  # no-echo-ok: clock difference in seconds only
                "System wall clock is %.0f s ahead of elapsed time (clock step "
                "or suspend); JWT replay records are evicted on elapsed time, "
                "not the wall clock",
                wall - derived,
            )
        self._clock_step_warned = ahead
        return min(wall, derived)

    def _register_jti(self, payload: dict[str, Any], iat: float) -> None:
        """Record a token's jti, rejecting a missing, malformed or replayed one.

        Entries are evicted once the token that carried them has expired, so
        the set stays bounded by the number of live tokens.
        """
        jti = payload.get("jti")
        if not isinstance(jti, str) or not jti:
            raise JWTInvalidError("Token jti claim must be a non-empty string")
        exp = payload.get("exp")
        # A token is usable only until exp (PyJWT, plus leeway) and until
        # iat + MAX_TOKEN_AGE_SECONDS (age check). Keep the jti until the
        # earlier of the two, plus skew, so a far-future exp cannot pin it.
        retain_until = iat + self.MAX_TOKEN_AGE_SECONDS
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            retain_until = min(retain_until, float(exp))
        expires_at = retain_until + self.max_clock_skew
        with self._jti_lock:
            now = self._eviction_now()
            # Evict only what is due: O(k log n) for k stale entries.
            # A jti is pushed only when absent from _seen_jti and leaves it
            # only when its single heap entry is popped (clear_jti_cache
            # resets both structures together), so each jti has at most
            # one heap entry and no staleness check is needed.
            while self._jti_heap and self._jti_heap[0][0] <= now:
                stale_at, stale = heapq.heappop(self._jti_heap)
                self._jti_evicted_through = max(self._jti_evicted_through, stale_at)
                self._seen_jti.discard(stale)
            # A concurrent validation (or an earlier one before a backward
            # wall-clock step) may have evicted this very jti once its
            # retention ended. If the eviction watermark has reached this
            # token's retention the entry could be gone, so a replay would
            # look new: reject instead. Compares against the watermark, not
            # time.time(), so a clock step back cannot reopen the window.
            if expires_at <= self._jti_evicted_through:
                raise JWTExpiredError("Token jti retention window has ended")
            if jti in self._seen_jti:
                raise JWTSecurityError("Token replay detected")
            self._seen_jti.add(jti)
            heapq.heappush(self._jti_heap, (expires_at, jti))

    def _validate_production(self, token: str) -> JWTValidationResult:
        """Production validation with maximum security."""
        try:
            # Get signing key with verification
            jwks_client = self._get_jwks_client()
            if jwks_client is None:
                return JWTValidationResult(
                    valid=False,
                    error="Cannot verify signature - JWKS client unavailable",
                )
            signing_key = jwks_client.get_signing_key_from_jwt(token)

            # Verify key strength (algorithm-aware)
            _validate_signing_key_strength(self.MIN_KEY_SIZES, signing_key)

            # One instant for the age check and replay eviction, taken before
            # decode so it is not later than the time PyJWT validated against.
            current_time = time.time()

            # Comprehensive token validation
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=self.ALLOWED_ALGORITHMS,
                issuer=self.issuer,
                audience=self.audience,
                leeway=self.max_clock_skew,
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    # Validate nbf whenever present; presence is enforced below
                    # via "require" when configured.
                    "verify_nbf": True,
                    # PyJWT 2.x only honours the "require" list; ``require_*``
                    # keys are silently ignored.
                    "require": self._required_claims(),
                },
            )

            # Additional security checks
            self._perform_security_checks(payload)

            # Check token age
            iat = payload.get("iat")
            if isinstance(iat, bool) or not isinstance(iat, (int, float)):
                raise JWTInvalidError("Token iat claim must be numeric")
            if current_time - iat > self.MAX_TOKEN_AGE_SECONDS:
                raise JWTExpiredError("Token exceeds maximum age")

            # Replay protection runs last so a rejected token never records
            # its jti (thread-safe).
            if self.require_jti:
                self._register_jti(payload, float(iat))

            return JWTValidationResult(
                valid=True,
                payload=payload,
                expires_at=payload.get("exp"),
                security_metadata={
                    "mode": "production",
                    "algorithm": signing_key.algorithm_name,
                    "key_id": signing_key.key_id,
                    "validated_at": current_time,
                },
            )

        except jwt.ExpiredSignatureError:
            return JWTValidationResult(valid=False, error=_TOKEN_EXPIRED_ERROR)
        except jwt.InvalidSignatureError:
            return JWTValidationResult(valid=False, error="Invalid token signature")
        except JWTSecurityError as e:
            return JWTValidationResult(valid=False, error=str(e))
        except (JWTInvalidError, JWTExpiredError) as e:
            # Our own claim checks (iat type, age, jti shape): an invalid
            # token, not an unexpected failure.
            logger.warning(
                "JWT validation rejected token: %s", e
            )  # no-echo-ok: fixed claim-check texts raised in this module
            return JWTValidationResult(valid=False, error=f"Invalid token: {e}")
        except jwt.InvalidTokenError as e:
            return JWTValidationResult(
                valid=False,
                error=f"Invalid token: {_safe_error_detail(e, token)}",
            )
        except Exception as e:
            detail = _safe_error_detail(e, token)
            logger.error("Unexpected error in JWT validation: %s", detail)
            return JWTValidationResult(
                valid=False, error=f"Token validation failed: {detail}"
            )

    def _validate_staging(self, token: str) -> JWTValidationResult:
        """Staging validation - same as production with extended logging."""
        logger.info("Staging JWT validation initiated")
        result = self._validate_production(token)

        # Extended logging for debugging
        if not result.valid:
            # Keep failure diagnostics token-free.  The detailed result is
            # still returned to the caller, but must not be copied to logs.
            logger.warning("Staging JWT validation failed")
        else:
            logger.info("Staging JWT validation successful")

        return result

    @staticmethod
    def _development_warnings() -> list[str]:
        """Return standard warnings for development mode validation."""
        return [
            "DEVELOPMENT MODE: Limited to 5-minute token lifetime (Development mode only)",
            "NOT suitable for production use",
            "Claim requirements may be relaxed; signature and time checks remain enforced",
        ]

    @staticmethod
    def _load_development_public_key(key: Any) -> Any:
        """Load an explicitly configured PEM public key without accepting private keys."""
        if isinstance(key, str):
            key = key.encode("utf-8")
        if isinstance(key, bytes):
            return serialization.load_pem_public_key(key)
        return key

    @staticmethod
    def _algorithm_for_key(key: Any) -> str | None:
        """Derive the only permitted JWT algorithm from a configured key type."""
        if isinstance(key, rsa.RSAPublicKey):
            return "RS256"
        if isinstance(key, ec.EllipticCurvePublicKey) and key.curve.name == "secp256r1":
            return "ES256"
        return None

    def _resolve_development_verification_key(
        self, jwt_value: str
    ) -> tuple[Any, str] | None:
        """Resolve a configured verification key and algorithm for development JWTs.

        The algorithm is derived from the configured key (or trusted JWK metadata),
        never from the unverified JWT header.  Development intentionally has no
        symmetric-secret contract, so HS* algorithms are not accepted here.
        """
        key: Any
        configured_algorithm: str | None = None

        if self.development_public_key:
            key = self._load_development_public_key(self.development_public_key)
        else:
            jwks_client = self._get_jwks_client()
            if jwks_client is None:
                return None
            signing_key = jwks_client.get_signing_key_from_jwt(jwt_value)
            key = signing_key.key
            configured_algorithm = getattr(signing_key, "algorithm_name", None)

        derived_algorithm = self._algorithm_for_key(key)
        algorithm = derived_algorithm or configured_algorithm
        if algorithm not in self.ALLOWED_ALGORITHMS:
            return None
        if (
            configured_algorithm
            and derived_algorithm
            and configured_algorithm != derived_algorithm
        ):
            return None

        if hasattr(key, "key_size"):
            minimum = self.MIN_KEY_SIZES.get(algorithm)
            if minimum is not None and key.key_size < minimum:
                return None
        return key, algorithm

    def _check_token_lifetime(
        self, payload: dict[str, Any], warnings: list[str]
    ) -> JWTValidationResult | None:
        """Check token lifetime constraints. Returns error result or None if valid."""
        iat = payload.get("iat")
        current_time = time.time()

        if isinstance(iat, bool) or not isinstance(iat, (int, float)):
            return JWTValidationResult(
                valid=False,
                error="Development tokens must include an iat claim",
                warnings=warnings,
            )

        if iat - current_time > self.max_clock_skew:
            return JWTValidationResult(
                valid=False,
                error="Development token iat is in the future",
                warnings=warnings,
            )

        exp = payload.get("exp")
        if isinstance(exp, (int, float)) and current_time > exp:
            return JWTValidationResult(
                valid=False, error=_TOKEN_EXPIRED_ERROR, warnings=warnings
            )

        if current_time - iat > self.DEVELOPMENT_TOKEN_LIFETIME:
            return JWTValidationResult(
                valid=False, error=_TOKEN_EXPIRED_ERROR, warnings=warnings
            )
        return None

    def _validate_development_secure(self, token: str) -> JWTValidationResult:
        """Development mode with time-limited tokens and security warnings."""
        warnings = self._development_warnings()

        if not JWT_AVAILABLE:
            warnings.append("Install PyJWT to enable JWT validation")
            return JWTValidationResult(
                valid=False, error="JWT validation unavailable", warnings=warnings
            )

        try:
            resolved_key = self._resolve_development_verification_key(token)
            if resolved_key is None:
                return JWTValidationResult(
                    valid=False,
                    error="Development JWT signature verification key is not configured or supported",
                    warnings=warnings,
                )
            verification_key, algorithm = resolved_key

            payload = jwt.decode(
                token,
                verification_key,
                algorithms=[algorithm],
                leeway=self.max_clock_skew,
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_nbf": True,
                    # Issuer/audience remain optional in development; if present,
                    # their integrity is still protected by the verified signature.
                    "verify_iss": False,
                    "verify_aud": False,
                    # Development may omit optional claims (no "require" list),
                    # but never bypasses validation of any supplied time claim.
                },
            )

            lifetime_error = self._check_token_lifetime(payload, warnings)
            if lifetime_error:
                return lifetime_error

            payload = self._mark_development_payload(payload)
            exp = payload.get("exp")

            return JWTValidationResult(
                valid=True,
                payload=payload,
                expires_at=exp if isinstance(exp, (int, float)) else None,
                warnings=warnings,
                security_metadata={
                    "mode": "development",
                    "algorithm": algorithm,
                    "validated_at": time.time(),
                    "max_lifetime": self.DEVELOPMENT_TOKEN_LIFETIME,
                },
            )

        except Exception as e:
            return JWTValidationResult(
                valid=False,
                error=f"Invalid development JWT: {_safe_error_detail(e, token)}",
                warnings=warnings,
            )

    def _mark_development_payload(
        self, verified_payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Mark a verified development payload with mode metadata."""
        payload = dict(verified_payload)
        payload["_development_mode"] = True
        payload["_max_validity"] = self.DEVELOPMENT_TOKEN_LIFETIME
        return payload

    def _validate_strict(self, token: str) -> JWTValidationResult:
        """Strict validation - compatibility wrapper for production validation."""
        return self._validate_production(token)

    def _validate_development(self, token: str) -> JWTValidationResult:
        """Development validation - legacy compatibility wrapper."""
        return self._validate_development_secure(token)

    def _perform_security_checks(self, payload: dict[str, Any]) -> None:
        """Perform additional security checks on token payload."""
        self._warn_on_suspicious_claims(payload)

        # Validate scope if present
        if "scope" in payload:
            self._enforce_allowed_scopes(payload)

    @staticmethod
    def _warn_on_suspicious_claims(payload: dict[str, Any]) -> None:
        """Log a warning for each privileged-looking claim set to True."""
        suspicious_claims = ["admin", "root", "superuser", "bypass"]
        for claim in suspicious_claims:
            if claim in payload and payload[claim] is True:
                logger.warning(f"Suspicious claim detected: {claim}")

    @staticmethod
    def _enforce_allowed_scopes(payload: dict[str, Any]) -> None:
        """Deny any token scope outside the configured allowlist."""
        allowed_scopes_str = os.getenv("TRAIGENT_ALLOWED_SCOPES", "").strip()
        # Filter out empty strings to handle unset/empty env var
        allowed_scopes = [s.strip() for s in allowed_scopes_str.split(",") if s.strip()]
        if not allowed_scopes:
            return
        token_scopes = (
            payload["scope"].split()
            if isinstance(payload["scope"], str)
            else payload["scope"]
        )
        for scope in token_scopes:
            if scope not in allowed_scopes:
                raise JWTSecurityError(f"Invalid scope: {scope}") from None

    def constant_time_validate(self, token: str, expected_result: bool = True) -> bool:
        """Validate token with constant time to prevent timing attacks."""
        # Generate random delay to mask timing
        delay = secrets.randbits(16) / 1000000  # 0-65μs random delay
        time.sleep(delay)

        # Perform validation
        result = self.validate_token(token)

        # Use constant-time comparison
        actual_bytes = str(result.valid).encode()
        expected_bytes = str(expected_result).encode()

        # Always perform the same amount of work
        hmac.compare_digest(actual_bytes, expected_bytes)

        # Additional constant-time work
        hashlib.sha256(token.encode()).hexdigest()

        return result.valid

    def get_validation_metrics(self) -> dict[str, Any]:
        """Get validation metrics for monitoring."""
        return self._validation_metrics.copy()

    def clear_jti_cache(self) -> None:
        """Clear JWT ID cache (for testing or scheduled cleanup).

        The eviction watermark is deliberately kept: tokens whose retention
        had already ended stay refused (fail-safe), never re-admitted.
        """
        with self._jti_lock:
            self._seen_jti.clear()
            self._jti_heap.clear()
        logger.info("JWT ID cache cleared")


def get_secure_jwt_validator(mode: ValidationMode | None = None) -> SecureJWTValidator:
    """Get production-ready JWT validator with secure defaults."""
    # Detect environment
    environment = os.getenv("TRAIGENT_ENVIRONMENT", "production").lower()

    # Use explicit mode if provided, otherwise detect from environment
    if mode is None:
        if environment == "production":
            mode = ValidationMode.PRODUCTION
        elif environment == "staging":
            mode = ValidationMode.STAGING
        elif environment == "development":
            mode = ValidationMode.DEVELOPMENT
        else:
            # Default to production for safety
            logger.warning(
                f"Unknown environment '{environment}' - defaulting to production mode"
            )
            mode = ValidationMode.PRODUCTION

    # Log mode selection accurately: only development has the five-minute
    # local token lifetime; staging is production-equivalent for lifetime and
    # claim validation.
    if mode == ValidationMode.DEVELOPMENT:
        logger.warning(
            "JWT validator in DEVELOPMENT mode - tokens limited to 5 minutes"
        )
    elif mode == ValidationMode.STAGING:
        logger.warning(
            "JWT validator in STAGING mode - production-equivalent token lifetime and claims"
        )

    # Get configuration
    jwks_url = os.getenv("TRAIGENT_JWKS_URL")
    issuer = os.getenv("TRAIGENT_JWT_ISSUER")
    audience = os.getenv("TRAIGENT_JWT_AUDIENCE")

    # Security check - prevent bypass attempts
    if os.getenv("TRAIGENT_JWT_DISABLE_SECURITY"):
        raise JWTSecurityError(
            "Security bypass attempt detected - JWT_DISABLE_SECURITY not allowed"
        )

    return SecureJWTValidator(
        jwks_url=jwks_url,
        issuer=issuer,
        audience=audience,
        validation_mode=mode,
        require_nbf=True,
        require_jti=True,
        max_clock_skew=30,
    )
