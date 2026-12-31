"""OpenID Connect authentication provider implementation."""

# Traceability: CONC-Layer-Infra CONC-Quality-Security FUNC-SECURITY

from __future__ import annotations

import hashlib
import heapq
import hmac
import math
import secrets
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from traigent.utils.exceptions import AuthenticationError
from traigent.utils.logging import get_logger

from .helpers import sanitize_email, sanitize_roles, sanitize_string
from .models import User

logger = get_logger(__name__)
_OIDC_SUB_HASH_PREFIX = "sha256:"


class _CachedEntryExpired(Exception):
    """A cached token entry is past its lifetime or the token's expiry."""


# Optional JWT dependency
try:
    import jwt

    from traigent.security.jwks_client import CappedPyJWKClient

    # Same module-level name as before; the subclass caps and depth-guards the
    # JWKS fetch.
    PyJWKClient: Any = CappedPyJWKClient

    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False
    jwt = None
    PyJWKClient = None


def _revocation_key(token: str) -> str:
    """Revocation key for a JWT: hash of its signed portion only.

    ECDSA signatures are malleable (``s`` and ``n - s`` both verify), so a
    hash of the full token string would let a revoked token through with a
    re-encoded signature.  The header and payload are what the signature
    covers, so key on those.
    """
    signed_portion = token.rsplit(".", 1)[0]
    return hashlib.sha256(signed_portion.encode()).hexdigest()


# Revocations are kept until the revoked token could no longer verify anyway
# (its ``exp`` plus this slack, within the retention cap below), never dropped
# on size alone.
_REVOCATION_EXP_SLACK_SECONDS = 60.0
# Default for ``max_token_lifetime``: the longest remaining (``exp - now``) and
# total (``exp - iat``) lifetime, plus 60 s skew, that a token may have and
# still be accepted.  It also sets the retention cap below.  ``exp`` is read from a
# revoked token without verifying it, so it cannot be trusted to bound
# retention.  A revocation is kept until the token's ``exp`` + 60 s, capped at
# ``2 * max_token_lifetime + 60 s`` (so a token from an IdP whose clock is
# ahead by up to ``max_token_lifetime`` is still covered); when ``exp`` cannot
# be read it is kept ``max_token_lifetime + 120 s``.  Tokens from an IdP whose
# clock is ahead by more than ``max_token_lifetime`` are not covered.
_DEFAULT_MAX_TOKEN_LIFETIME_SECONDS = 24 * 3600.0
# Hard bound on live revocations.  Once this many are held, revoke_token raises
# for any token not already in the live set (keeping it in a small overflow set
# while there is room, so it stays rejected) and never evicts live entries; see
# there.
_MAX_LIVE_REVOCATIONS = 100_000
# Small bounded spill-over for revocations that arrive when the main set is full.
_MAX_OVERFLOW_REVOCATIONS = 1_000
# Per-process key: claim fingerprints (in User.metadata and any log that
# includes it) correlate records within one process and cannot be reversed by
# hashing guessed values (e.g. emails).
_FINGERPRINT_KEY = secrets.token_bytes(32)


def _prune_token_cache(self: Any) -> None:
    if len(self._token_cache) > 1000:
        oldest = sorted(self._token_cache.items(), key=lambda x: x[1]["expires_at"])[
            :500
        ]
        for key, _ in oldest:
            del self._token_cache[key]


class OIDCAuthProvider:
    """OpenID Connect authentication provider with full implementation."""

    @staticmethod
    def _positive_finite_seconds(value: Any, name: str) -> float:
        """``value`` as seconds; ``ValueError`` unless a positive finite number."""
        try:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("not a number")
            seconds = float(value)  # OverflowError for huge ints
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("not positive and finite")
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValueError(
                f"{name} must be a positive finite number"
            ) from exc  # no-echo-ok: own setting name only, never the value
        return seconds

    def __init__(self, settings: dict[str, Any]) -> None:
        """Initialize OIDC provider with settings.

        Args:
            settings: OIDC configuration including client credentials and endpoints
        """
        if not JWT_AVAILABLE:
            raise ImportError(
                "PyJWT is required for OIDC authentication. "
                "Install it with: pip install pyjwt[crypto]"
            )

        self.client_id = settings.get("client_id")
        self.client_secret = settings.get("client_secret")
        self.issuer = settings.get("issuer")
        self.jwks_uri = settings.get("jwks_uri")
        self.authorization_endpoint = settings.get("authorization_endpoint")
        self.token_endpoint = settings.get("token_endpoint")
        self.userinfo_endpoint = settings.get("userinfo_endpoint")

        self.allowed_algorithms = settings.get("allowed_algorithms", ["RS256"])
        # Maximum age (now - iat) of an accepted ID token; a NaN or infinite
        # value would make the freshness comparison never fire.
        self.max_token_age = self._positive_finite_seconds(
            settings.get("max_token_age", 3600), "max_token_age"
        )
        # Hard limit on the remaining (exp - now) and total (exp - iat) lifetime,
        # in seconds, of an accepted ID or access token, with 60 s of
        # clock-skew slack; tokens issued for longer are rejected.  Revocation
        # retention is the token's exp + 60 s, capped at 2 * this value + 60 s
        # (this value + 120 s if exp is unreadable).
        # Providers that issue longer tokens (e.g. Auth0 allows access tokens
        # up to 30 days; its default access-token lifetime is 24 h) need this
        # raised explicitly.
        self.max_token_lifetime = self._positive_finite_seconds(
            settings.get("max_token_lifetime", _DEFAULT_MAX_TOKEN_LIFETIME_SECONDS),
            "max_token_lifetime",
        )
        self.require_https = settings.get("require_https", True)

        if not all([self.client_id, self.issuer, self.jwks_uri]):
            raise ValueError("OIDC settings missing required configuration")

        if self.require_https:
            for url in [
                self.jwks_uri,
                self.authorization_endpoint,
                self.token_endpoint,
                self.userinfo_endpoint,
            ]:
                if url and not url.startswith("https://"):
                    raise ValueError(f"OIDC endpoint must use HTTPS: {url}")

        self.jwks_client = PyJWKClient(self.jwks_uri)
        # revocation key -> epoch second until which the entry must be kept
        self._revoked_tokens: dict[str, float] = {}
        # Min-heap of (retain_until, key) mirroring _revoked_tokens so expired
        # entries are evicted in O(log n) instead of scanning the whole set.
        # Stale items (key re-revoked with a later expiry) are skipped on pop.
        self._revocation_heap: list[tuple[float, str]] = []
        # Revocations that arrived while the main set was full of live entries.
        self._revocation_overflow: dict[str, float] = {}
        self._revocation_lock = threading.Lock()
        self._token_cache: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _numeric_exp(exp: Any) -> float | None:
        """Return ``exp`` as PyJWT's integer cutoff, else None (unknown).

        PyJWT compares ``exp`` as an integer, so the cache floors a fractional
        ``exp`` too; otherwise it could serve a token after PyJWT's cutoff.
        """
        if isinstance(exp, bool) or not isinstance(exp, (int, float)):
            return None
        try:
            if not math.isfinite(exp):
                return None
            return float(int(exp))
        except (OverflowError, ValueError):
            return None

    @classmethod
    def _cache_lifetime_seconds(cls, exp: Any) -> float:
        """Cache for at most 300 s and never past the token's own expiry."""
        numeric = cls._numeric_exp(exp)
        if numeric is None:
            return 300.0
        return min(300.0, max(numeric - time.time(), 0.0))

    @classmethod
    def _cache_entry_usable(cls, cached: dict[str, Any]) -> bool:
        """A cached entry is usable until its lifetime or the token expires."""
        if datetime.now(UTC) >= cached["expires_at"]:
            return False
        numeric = cls._numeric_exp(cached.get("exp"))
        return numeric is None or time.time() < numeric

    def authenticate_oidc(self, id_token: str) -> User | None:
        """Authenticate user via OIDC ID token."""
        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(id_token)
            token_hash = hashlib.sha256(id_token.encode()).hexdigest()

            if self._is_revoked(id_token):
                logger.warning("Attempted to use revoked token")
                return None

            if token_hash in self._token_cache:
                cached = self._token_cache[token_hash]
                if not self._cache_entry_usable(cached):
                    del self._token_cache[token_hash]
                    raise _CachedEntryExpired()
                claims = cached["claims"]
            else:
                claims = jwt.decode(
                    id_token,
                    signing_key.key,
                    algorithms=self.allowed_algorithms,
                    audience=self.client_id,
                    issuer=self.issuer,
                    options={
                        "verify_exp": True,
                        "verify_aud": True,
                        "verify_iss": True,
                        "verify_iat": True,
                        "require": ["exp", "iat", "iss", "sub"],
                    },
                )

                self._check_lifetime(claims)

                iat = claims.get("iat", 0)
                if time.time() - iat > self.max_token_age:
                    logger.warning("Token too old")
                    return None

                exp = claims.get("exp")
                lifetime = self._cache_lifetime_seconds(exp)
                self._token_cache[token_hash] = {
                    "claims": claims,
                    "exp": exp,
                    "expires_at": datetime.now(UTC) + timedelta(seconds=lifetime),
                }

                _prune_token_cache(self)

            if "sub" not in claims:
                logger.warning("OIDC token missing 'sub' claim")
                return None

            user_id = sanitize_string(claims["sub"], max_length=255)
            username = sanitize_string(
                claims.get("preferred_username", claims.get("name", claims["sub"])),
                max_length=32,
            )
            # PII: email/profile claims are used for provisioning only; they are
            # not stored in oidc_claims metadata after the User is created.
            email = sanitize_email(
                claims.get("email", f"{claims['sub']}@oidc"),
                default_domain="oidc.local",
            )
            try:
                roles = sanitize_roles(
                    claims.get("roles", claims.get("groups", ["user"])), strict=True
                )
            except ValueError as exc:
                logger.warning("OIDC token contains invalid role claims: %s", exc)
                return None

            user = User(
                user_id=user_id,
                username=username,
                email=email,
                roles=roles,
                metadata={
                    "oidc_claims": self._sanitize_claims(claims),
                    "authenticated_at": datetime.now(UTC).isoformat(),
                    "token_issued_at": datetime.fromtimestamp(
                        claims.get("iat", 0), tz=UTC
                    ).isoformat(),
                    "token_expires_at": datetime.fromtimestamp(
                        claims.get("exp", 0), tz=UTC
                    ).isoformat(),
                    "auth_method": "oidc",
                    "token_hash": token_hash[:16],
                },
            )

            logger.info(f"OIDC authentication successful for user: {user.username}")
            return user

        except jwt.ExpiredSignatureError:
            logger.warning("OIDC token has expired")
            return None
        except jwt.InvalidTokenError as e:
            # The library's message can quote token fields: log the type only.
            logger.warning(  # no-echo-ok: exception class name only
                "Invalid OIDC token (%s)", type(e).__name__
            )
            return None
        except _CachedEntryExpired:
            logger.warning("Cached OIDC token entry expired")
            raise AuthenticationError(
                "OIDC authentication failed: cached token entry expired"
            ) from None
        except Exception as e:
            logger.error(  # no-echo-ok: exception class name only
                "OIDC authentication error (%s)", type(e).__name__
            )
            raise AuthenticationError(  # no-echo-ok: exception class name only
                f"OIDC authentication failed ({type(e).__name__})"
            ) from None

    def verify_access_token(self, access_token: str) -> dict[str, Any] | None:
        """Verify an OIDC access token."""
        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(access_token)
            if self._is_revoked(access_token):
                raise AuthenticationError("Access token has been revoked")
            claims = jwt.decode(
                access_token,
                signing_key.key,
                algorithms=self.allowed_algorithms,
                audience=self.client_id,
                issuer=self.issuer,
                options={
                    "verify_exp": True,
                    "verify_aud": True,
                    "verify_iss": True,
                    "require": ["exp", "iss", "sub"],
                },
            )
            self._check_lifetime(claims)
            return cast(dict[str, Any] | None, claims)
        except Exception as e:
            raise AuthenticationError(f"Access token verification failed: {e}") from e

    def _check_lifetime(self, claims: dict[str, Any]) -> None:
        """Enforce ``max_token_lifetime`` on a verified token's claims.

        Both the remaining life (``exp - now``) and the total life
        (``exp - iat``) must be within ``max_token_lifetime`` (plus
        clock-skew slack).  The total-life check is what lets a revocation,
        kept until the token's ``exp`` + 60 s and at most
        ``2 * max_token_lifetime + 60 s``, outlast the token for
        an IdP clock ahead by at most ``max_token_lifetime``; ``iat`` is
        therefore required (a missing or non-numeric ``iat`` is rejected).
        Access tokens without ``iat`` are rejected.
        """
        limit = self.max_token_lifetime + _REVOCATION_EXP_SLACK_SECONDS
        exp = self._numeric_exp(claims.get("exp"))
        iat = self._numeric_exp(claims.get("iat"))
        if exp is None or iat is None:
            raise jwt.InvalidTokenError("token requires numeric exp and iat")
        if exp - time.time() > limit or exp - iat > limit:
            raise jwt.InvalidTokenError("token lifetime exceeds max_token_lifetime")

    def revoke_token(self, token: str) -> None:
        """Revoke a token to prevent further use.

        The entry is kept until the token's ``exp`` + 60 s, capped at
        ``2 * max_token_lifetime + 60 s`` (``max_token_lifetime + 120 s`` if
        ``exp`` cannot be read), and only expired entries are ever evicted, so
        it outlasts every token this provider accepts unless the IdP clock is
        ahead by more than ``max_token_lifetime``.  If the live-revocation
        bound is reached with nothing expired, revoking a token that is not
        already in the live set raises ``AuthenticationError`` (including
        re-revoking one held only in the overflow set); the token is still kept
        in a small bounded overflow set so it stays rejected, and other tokens
        are never affected.  If even that set is full, the token is not
        recorded and the error is the only signal.  Only revoke tokens you
        have verified: the unverified ``exp`` is clamped to the retention cap,
        but a forged token still occupies a slot.  State is in-process only;
        it is not shared across replicas and is lost on restart.

        ``AuthenticationError`` means the revocation is NOT guaranteed (the
        token may remain valid in the overflow-full case): terminate the
        session by other means.
        """
        now = time.time()
        retain_until, own_until = self._retain_until(token, now)
        key = _revocation_key(token)
        with self._revocation_lock:
            if (
                key not in self._revoked_tokens
                and len(self._revoked_tokens) >= _MAX_LIVE_REVOCATIONS
            ):
                self._evict_expired_revocations(now)
            if (
                key not in self._revoked_tokens
                and len(self._revoked_tokens) >= _MAX_LIVE_REVOCATIONS
            ):
                for k in [k for k, u in self._revocation_overflow.items() if u <= now]:
                    del self._revocation_overflow[k]
                if (
                    key in self._revocation_overflow
                    or len(self._revocation_overflow) < _MAX_OVERFLOW_REVOCATIONS
                ):
                    self._revocation_overflow[key] = retain_until
                    logger.error("Revocation list full; token kept in overflow set")
                    raise AuthenticationError("Revocation list full")
                logger.error("Revocation list and overflow full; token not recorded")
                raise AuthenticationError("Revocation list full; token not recorded")
            # Re-revoking never extends from the moving cap (that would
            # grow the heap on every call).  It raises the stored retention
            # only to the token's own exp + slack, and only when that fits
            # under the current cap, so it happens at most once per key.
            # This covers a token revoked before it was issued, whose first
            # retention was clamped too early.
            stored = self._revoked_tokens.get(key)
            if stored is not None and own_until is not None:
                if stored < own_until <= retain_until:
                    self._revoked_tokens[key] = own_until
                    heapq.heappush(self._revocation_heap, (own_until, key))
            if stored is None:
                self._revoked_tokens[key] = retain_until
                heapq.heappush(self._revocation_heap, (retain_until, key))
            if len(self._revocation_heap) > 2 * len(self._revoked_tokens) + 16:
                self._revocation_heap = [
                    (u, k) for k, u in self._revoked_tokens.items()
                ]
                heapq.heapify(self._revocation_heap)

    def _retain_until(self, token: str, now: float) -> tuple[float, float | None]:
        """Return ``(retain_until, own_until)`` for a revocation of ``token``.

        ``retain_until`` is the epoch second the revocation must be kept until
        (clamped to ``now + 2 * max_token_lifetime + 60 s``; exactly
        ``now + max_token_lifetime + 120 s`` when ``exp`` is not numeric);
        ``own_until`` is the token's own ``exp`` plus slack when ``exp`` is
        numeric, unclamped (``None`` otherwise).
        """
        try:
            exp = jwt.decode(token, options={"verify_signature": False}).get("exp")
        except Exception:
            exp = None
        numeric = OIDCAuthProvider._numeric_exp(exp)
        ceiling = now + self.max_token_lifetime + 2 * _REVOCATION_EXP_SLACK_SECONDS
        if numeric is None:
            return ceiling, None
        own = numeric + _REVOCATION_EXP_SLACK_SECONDS
        # A token revoked before it is valid (IdP clock ahead of ours) can
        # legitimately outlive the unreadable-exp ceiling (L + 120 s) by the
        # skew; allow retention up to ``2 * max_token_lifetime + 60 s`` so the
        # first revocation already covers it.
        wide = now + 2 * self.max_token_lifetime + _REVOCATION_EXP_SLACK_SECONDS
        return min(own, wide), own

    def _evict_expired_revocations(self, now: float) -> None:
        """Drop only expired entries (caller holds ``_revocation_lock``)."""
        heap = self._revocation_heap
        while heap and heap[0][0] <= now:
            until, key = heapq.heappop(heap)
            if self._revoked_tokens.get(key) == until:
                del self._revoked_tokens[key]

    def _is_revoked(self, token: str) -> bool:
        """True if ``token`` has been revoked."""
        key = _revocation_key(token)
        with self._revocation_lock:
            return key in self._revoked_tokens or key in self._revocation_overflow

    def _sanitize_claims(self, claims: dict[str, Any]) -> dict[str, Any]:
        """Sanitize OIDC claims for storage/logging without profile PII."""
        if not isinstance(claims, dict):
            return {}

        safe_claims: dict[str, Any] = {}
        if isinstance(claims.get("sub"), str):
            safe_claims["sub"] = self._claim_fingerprint(claims["sub"])

        for key in ("iss", "exp", "iat", "nbf"):
            if key in claims:
                value = claims[key]
                if isinstance(value, (str, int, float, bool)):
                    safe_claims[key] = value

        for key in ("roles", "groups"):
            if key not in claims:
                continue
            claim_value = claims[key]
            if isinstance(claim_value, list):
                count = len(claim_value)
            elif claim_value:
                count = 1
            else:
                count = 0
            safe_claims[key] = {"present": True, "count": count}

        return safe_claims

    @staticmethod
    def _claim_fingerprint(value: str) -> str:
        """Return a short keyed fingerprint for sensitive claim values.

        HMAC-SHA256 under a per-process random key: it correlates records
        (User.metadata, and any log that includes it) within one process, is
        not stable across restarts, and cannot be confirmed by hashing a
        guessed value such as an email address.
        """
        digest = hmac.new(_FINGERPRINT_KEY, value.encode(), hashlib.sha256)
        return _OIDC_SUB_HASH_PREFIX + digest.hexdigest()[:16]
