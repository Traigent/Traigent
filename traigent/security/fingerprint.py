"""Keyed fingerprints for sensitive identifiers.

Unkeyed truncated hashes of low-entropy values (SSNs, phone numbers, user ids)
can be recovered by enumeration. Fingerprints here are HMAC-SHA256 under a
secret, domain-separated per ``purpose``.

Key resolution (shared by every caller): an explicit key, else the
``TRAIGENT_PSEUDONYM_KEY`` environment variable (empty counts as unset), else a random per-process key.
With the random key, fingerprints are stable only inside one process and are
NOT joinable across runs or restarts. The key check rejects short or
very-low-diversity keys (at least 32 bytes and 8 distinct byte values); it
cannot measure entropy, so use a random secret.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading

from ..utils.logging import get_logger

logger = get_logger(__name__)

PSEUDONYM_KEY_ENV = "TRAIGENT_PSEUDONYM_KEY"
MIN_KEY_BYTES = 32
MIN_DISTINCT_BYTES = 8
DEFAULT_HEX_CHARS = 24
_DOMAIN = b"traigent.fingerprint.v1"

_process_key: bytes | None = None
_process_key_lock = threading.Lock()


def validate_key(key: bytes | str, source: str) -> bytes:
    """Return ``key`` as bytes; raise ``ValueError`` if it is short or low-diversity.

    Rejects keys under 32 bytes or with fewer than 8 distinct byte values. It
    cannot measure entropy, so use a random secret.
    """
    if isinstance(key, str):
        try:
            raw = key.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                f"{source} must be valid UTF-8 text"
            ) from None  # no-echo-ok: source is a fixed label, never the key
    else:
        raw = bytes(key)
    if len(raw) < MIN_KEY_BYTES:
        raise ValueError(
            f"{source} must be at least {MIN_KEY_BYTES} bytes long"
        )  # no-echo-ok: fixed label and own minimum length
    if len(set(raw)) < MIN_DISTINCT_BYTES:
        raise ValueError(  # no-echo-ok: fixed label and own minimum count
            f"{source} must have at least "
            f"{MIN_DISTINCT_BYTES} distinct byte values; use a random secret, e.g. "
            'python -c "import secrets;print(secrets.token_hex(32))"'
        )
    return raw


def env_key_or_none() -> bytes | None:
    """Validated ``TRAIGENT_PSEUDONYM_KEY``; unset or empty (``${VAR:-}``) is None."""
    env_value = os.environ.get(PSEUDONYM_KEY_ENV)
    if not env_value:
        return None
    return validate_key(env_value, PSEUDONYM_KEY_ENV)


def resolve_key(explicit: bytes | None = None) -> bytes:
    """Explicit (already validated) key, else env key, else per-process key."""
    global _process_key
    if explicit is not None:
        return explicit
    env_key = env_key_or_none()
    if env_key is not None:
        return env_key
    with _process_key_lock:
        if _process_key is None:
            _process_key = secrets.token_bytes(32)
            logger.info(  # no-echo-ok: own env var name and minimum length
                "No %s set: using a random per-process key. Pseudonyms and "
                "redacted audit digests are not stable across processes or "
                "restarts; set %s to a high-entropy secret (>= %d bytes) to "
                "make them stable.",
                PSEUDONYM_KEY_ENV,
                PSEUDONYM_KEY_ENV,
                MIN_KEY_BYTES,
            )
        return _process_key


def keyed_fingerprint(
    value: str,
    purpose: str,
    *,
    key: bytes | str | None = None,
    hex_chars: int = DEFAULT_HEX_CHARS,
) -> str:
    """HMAC-SHA256 fingerprint of ``value``, domain-separated by ``purpose``."""
    resolved = resolve_key(None if key is None else validate_key(key, "key"))
    subkey = hmac.new(
        resolved, _DOMAIN + b"\x00" + purpose.encode("utf-8"), hashlib.sha256
    ).digest()
    return hmac.new(subkey, value.encode("utf-8"), hashlib.sha256).hexdigest()[
        :hex_chars
    ]


__all__ = [
    "PSEUDONYM_KEY_ENV",
    "env_key_or_none",
    "keyed_fingerprint",
    "resolve_key",
    "validate_key",
]
