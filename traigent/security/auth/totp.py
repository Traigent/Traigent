"""Time-based One-Time Password (TOTP) authentication provider implementation."""

# Traceability: CONC-Layer-Infra CONC-Quality-Security FUNC-SECURITY

from __future__ import annotations

import base64
import heapq
import re
import secrets
import threading
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import cast

from traigent.utils.logging import get_logger

from .helpers import sanitize_string

logger = get_logger(__name__)

# Optional pyotp dependency
try:
    import pyotp

    PYOTP_AVAILABLE = True
except ImportError:
    PYOTP_AVAILABLE = False
    pyotp = None


# Used codes are only recorded after a successful verification and each is
# replay-relevant for up to 150 s, so a user cannot legitimately hold more than
# a handful at once.  Reaching this bound with live history means something is
# wrong; verification then fails closed instead of forgetting a code that
# could still be replayed.
_MAX_LIVE_USED_CODES_PER_USER = 16
# (2 * max window + 1) steps of 30 s: how long an accepted code can still verify.
_CODE_RETENTION_SECONDS = (2 * 2 + 1) * 30


class TOTPAuthProvider:
    """Time-based One-Time Password (TOTP) authentication provider."""

    def __init__(self, issuer_name: str = "Traigent", secret_length: int = 32) -> None:
        """Initialize TOTP provider.

        Args:
            issuer_name: Name to display in authenticator apps
            secret_length: Length of generated secrets in bytes (default 32 = 256 bits)
        """
        if not PYOTP_AVAILABLE:
            raise ImportError(
                "pyotp is required for TOTP authentication. "
                "Install it with: pip install pyotp"
            )

        self.issuer_name = sanitize_string(issuer_name, max_length=50)
        self.secret_length = min(max(secret_length, 16), 64)
        self._used_codes: dict[str, set[str]] = {}
        self._code_expiry: dict[str, datetime] = {}
        # user -> code -> when that code stops mattering for replay.  Entries
        # without one (not recorded by this class) are treated as live.
        self._code_expires: dict[str, dict[str, datetime]] = {}
        self._lock = threading.Lock()
        # Min-heap of (expiry, user) so expired users are dropped without
        # scanning every user on each success; stale items are skipped.
        self._expiry_heap: list[tuple[datetime, str]] = []

    def generate_totp_secret(self) -> str:
        """Generate a new TOTP secret for a user."""
        random_bytes = secrets.token_bytes(self.secret_length)
        secret = base64.b32encode(random_bytes).decode("utf-8")
        return secret

    def generate_provisioning_uri(self, username: str, secret: str) -> str:
        """Generate provisioning URI for QR code."""
        totp = pyotp.TOTP(secret)
        return cast(
            str, totp.provisioning_uri(name=username, issuer_name=self.issuer_name)
        )

    def verify_totp_code(
        self, code: str, secret: str, user_id: str, window: int = 1
    ) -> bool:
        """Verify a TOTP code.

        Args:
            code: 6-digit TOTP code from user
            secret: User's TOTP secret
            user_id: User identifier for replay prevention
            window: Number of time windows to check (for clock skew)

        Returns:
            True if code is valid, False otherwise
        """
        try:
            # Compatibility-fold the code first (e.g. fullwidth digits) so replay
            # tracking and verification see the same value, then require ASCII
            # digits only; surrounding whitespace is not accepted.
            if code:
                code = unicodedata.normalize("NFKC", code)
            if not code or not re.fullmatch(r"[0-9]{6,8}", code):
                logger.warning("Invalid TOTP code format")
                return False

            if not secret or not re.match(r"^[A-Z2-7]+=*\Z", secret):
                logger.warning("Invalid TOTP secret format")
                return False

            # check -> verify -> record is one atomic step: otherwise two
            # concurrent submissions of the same code both pass the replay check.
            with self._lock:
                self._evict_expired_codes(user_id)
                if self._is_replay_and_prune(user_id, code):
                    logger.warning(
                        f"TOTP code replay attempt for user {user_id}"
                    )  # no-echo-ok: the operator's own server log; the caller gets only a boolean
                    return False

                if (
                    len(self._used_codes.get(user_id, ()))
                    >= _MAX_LIVE_USED_CODES_PER_USER
                ):
                    logger.error(  # no-echo-ok: the operator's own server log; the caller gets only a boolean
                        f"TOTP used-code history full for user {user_id}; "
                        "refusing verification"
                    )
                    return False

                totp = pyotp.TOTP(secret)
                is_valid = totp.verify(code, valid_window=min(window, 2))

                if is_valid:
                    self._record_used_code(user_id, code)

                    logger.info(
                        f"TOTP verification successful for user {user_id}"
                    )  # no-echo-ok: the operator's own server log; the caller gets only a boolean
                else:
                    logger.warning(
                        f"TOTP verification failed for user {user_id}"
                    )  # no-echo-ok: the operator's own server log; the caller gets only a boolean

            return cast(bool, is_valid)

        except Exception as e:
            logger.error(f"TOTP verification error: {e}")
            return False

    def _is_replay_and_prune(self, user_id: str, code: str) -> bool:
        """Return True when ``code`` was already used by ``user_id``.

        Expired history is cleared only when the code is not a replay.
        """
        if user_id not in self._used_codes:
            return False
        if code in self._used_codes[user_id]:
            return True
        if (
            user_id in self._code_expiry
            and datetime.now(UTC) > self._code_expiry[user_id]
        ):
            self._used_codes[user_id].clear()
        return False

    def _record_used_code(self, user_id: str, code: str) -> None:
        """Remember an accepted code (caller holds ``self._lock``).

        History is never trimmed arbitrarily: entries are dropped only once
        expired (``_is_replay_and_prune``, ``_evict_expired_codes`` and
        ``_drop_expired_users``) and the size bound is enforced
        fail-closed by the caller.
        """
        if user_id not in self._used_codes:
            self._used_codes[user_id] = set()
        self._used_codes[user_id].add(code)
        # Always retain for the widest acceptance window (window is clamped to
        # at most 2, so a code is acceptable for 5 x 30 s steps), whatever window this
        # call used: a caller may verify the same user with different windows.
        now = datetime.now(UTC)
        retain = timedelta(seconds=_CODE_RETENTION_SECONDS)
        self._code_expiry[user_id] = max(
            now + retain, self._code_expiry.get(user_id, now)
        )
        self._code_expires.setdefault(user_id, {})[code] = now + retain
        heapq.heappush(self._expiry_heap, (self._code_expiry[user_id], user_id))
        self._drop_expired_users()

    def _evict_expired_codes(self, user_id: str) -> None:
        """Drop this user's codes whose own replay window has ended.

        Eviction is per code, so a user who logs in often never accumulates
        stale history that counts toward the size bound.
        """
        expires = self._code_expires.get(user_id)
        if not expires:
            return
        now = datetime.now(UTC)
        for code in [c for c, exp in expires.items() if now > exp]:
            del expires[code]
            self._used_codes.get(user_id, set()).discard(code)
        if not expires:
            del self._code_expires[user_id]

    def _drop_expired_users(self) -> None:
        """Forget users whose whole history has expired (keeps state bounded)."""
        now = datetime.now(UTC)
        heap = self._expiry_heap
        while heap and now > heap[0][0]:
            _, uid = heapq.heappop(heap)
            current = self._code_expiry.get(uid)
            if current is not None and now > current:
                del self._code_expiry[uid]
                self._used_codes.pop(uid, None)
                self._code_expires.pop(uid, None)

    def generate_backup_codes(self, count: int = 10, code_length: int = 8) -> list[str]:
        """Generate backup codes for account recovery."""
        count = min(max(count, 1), 20)
        code_length = min(max(code_length, 8), 16)

        codes: set[str] = set()
        attempts = 0
        max_attempts = count * 10

        while len(codes) < count and attempts < max_attempts:
            bytes_needed = (code_length * 3) // 4 + 1
            raw_code = base64.urlsafe_b64encode(secrets.token_bytes(bytes_needed))[
                :code_length
            ]
            code_str = (
                raw_code.decode("ascii").upper().replace("-", "").replace("_", "")
            )

            if len(code_str) >= code_length:
                codes.add(code_str[:code_length])
            attempts += 1

        codes_list = list(codes)
        logger.info(f"Generated {len(codes_list)} unique backup codes")
        return codes_list
