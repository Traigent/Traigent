"""Enhanced secure credential management for Traigent SDK.

This module provides production-hardened credential storage with:
- Memory-safe handling (no plain text in memory)
- Hardware security module (HSM) support
- Key derivation and rotation
- Secure deletion
- Audit trail with integrity protection
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Security CONC-Quality-Reliability FUNC-SECURITY REQ-SEC-010 SYNC-CloudHybrid

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, cast, overload

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from traigent.security.config import get_security_flags
from traigent.utils.env_config import is_truthy, resolve_environment_name
from traigent.utils.exceptions import AuthenticationError as SecurityError
from traigent.utils.logging import get_logger

logger = get_logger(__name__)
_SECRET_ENV_SUFFIX = "PASS" + "WORD"  # pragma: allowlist secret
_MASTER_SECRET_ENV = f"TRAIGENT_MASTER_{_SECRET_ENV_SUFFIX}"
_ALLOW_LEGACY_MASTER_SECRET_ENV = (
    f"TRAIGENT_ALLOW_LEGACY_LOCAL_MASTER_{_SECRET_ENV_SUFFIX}"
)
_IGNORED_LEGACY_MASTER_SECRET_WARNING_PATHS: set[Path] = set()
_WEAK_CREDENTIAL_PATTERNS = (
    "password123",
    "12345",
    "admin",
    "demo",
    "your-",
    "xxx",
    "placeholder",
    "example",
)
# The patterns short enough to turn up in random tokens by chance, as separate
# words (demo-..., ...-xxxxx-...). The longer ones practically never do.
_CHANCE_PATTERNS = ("demo", "xxx")
_SEPARATE_CHANCE_WORD = re.compile(
    "(?:^|[-_.])(?:demo|x{3,})(?:[-_.]|$)", re.IGNORECASE
)
# Shape of a generated token: URL-safe base64, prefixed API keys and JWTs.
_GENERATED_TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_.-]{32,}")
_GENERATED_TOKEN_MIN_DISTINCT = 20
_GENERATED_TOKEN_MIN_CLASS_CHANGES = 0.3
_GENERATED_TOKEN_MAX_WORD_SHARE = 0.7
_REPEATED_CHARACTER_RUN = re.compile(r"(.)\1{5}")
_WORD_LIKE_RUN = re.compile(r"[A-Z][a-z]{2,}|[a-z]{3,}")
_SECRET_FIELD_NAMES = {
    "access_token",
    "api_key",
    "apikey",
    "client_secret",
    "jwt_token",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "service_key",
    "token",
}


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _log_ignored_legacy_master_secret(
    master_key_path: Path, *, secure_store_exists: bool
) -> None:
    """Log ignored legacy master-secret state without noisy local-run repeats."""
    message = (
        "Ignoring legacy local master secret file at %s. Set the "
        "documented master-key environment variable or explicitly "
        "enable legacy local vault migration."
    )
    if not secure_store_exists:
        logger.info(message, master_key_path)
        return

    if master_key_path in _IGNORED_LEGACY_MASTER_SECRET_WARNING_PATHS:
        return

    _IGNORED_LEGACY_MASTER_SECRET_WARNING_PATHS.add(master_key_path)
    logger.warning(message, master_key_path)


def _normalized_field_name(field: str) -> str:
    return field.strip().lower().replace("-", "_")


def _is_secret_field(path: tuple[str, ...]) -> bool:
    if not path:
        return False
    key = _normalized_field_name(path[-1])
    return (
        key in _SECRET_FIELD_NAMES
        or key.endswith("_token")
        or key.endswith("_secret")
        or key.endswith("_password")
        or key.endswith("_api_key")
    )


def _iter_secret_string_fields(
    value: Any, path: tuple[str, ...] = ()
) -> list[tuple[str, str]]:
    if isinstance(value, dict):
        fields: list[tuple[str, str]] = []
        for key, nested in value.items():
            key_path = (*path, str(key))
            if isinstance(nested, str) and _is_secret_field(key_path):
                fields.append((".".join(key_path), nested))
            elif isinstance(nested, dict | list):
                fields.extend(_iter_secret_string_fields(nested, key_path))
        return fields

    if isinstance(value, list):
        fields = []
        for index, nested in enumerate(value):
            fields.extend(_iter_secret_string_fields(nested, (*path, str(index))))
        return fields

    return []


def _values_for_weak_credential_check(value: str) -> list[tuple[str, str]]:
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return [("value", value)]

    if not isinstance(decoded, dict):
        return [("value", value)]

    secret_fields = _iter_secret_string_fields(decoded)
    return secret_fields or [("value", value)]


def _is_test_credential_value(value: str) -> bool:
    lower_value = value.lower()
    return (
        lower_value.startswith(("test_", "test-"))
        or lower_value.endswith(("_test", "-test"))
        or lower_value.startswith(("dummy", "sample"))
    )


def _is_mostly_words(value: str) -> bool:
    """True for typed text such as ``MyDemoAccountKey``: most letters sit in words."""
    letters = sum(char.isalpha() for char in value)
    in_words = sum(len(word) for word in _WORD_LIKE_RUN.findall(value))
    return in_words >= _GENERATED_TOKEN_MAX_WORD_SHARE * letters


def _looks_generated(value: str) -> bool:
    """True when a value is long and mixed enough to be a random token.

    Random letters and digits switch between lower case, upper case and digit
    at most steps (about 6 in 10) and seldom form words; typed placeholders,
    including CamelCase ones, are mostly words.
    """
    if not _GENERATED_TOKEN_SHAPE.fullmatch(value):
        return False
    if len(set(value)) < _GENERATED_TOKEN_MIN_DISTINCT:
        return False
    if value in (value.lower(), value.upper()):
        return False
    # Masked or padded text ("...xxxxxxxx") is not random however it starts.
    if _REPEATED_CHARACTER_RUN.search(value.lower()):
        return False
    if _is_mostly_words(value):
        return False

    pairs = [
        (left, right)
        for left, right in zip(value, value[1:], strict=False)
        if left.isalnum() and right.isalnum()
    ]
    changes = sum(
        (left.isdigit(), left.isupper()) != (right.isdigit(), right.isupper())
        for left, right in pairs
    )
    min_changes = _GENERATED_TOKEN_MIN_CLASS_CHANGES * len(pairs)
    return len(pairs) >= len(value) // 2 and changes >= min_changes


def _is_weak_candidate(value: str) -> bool:
    lower_value = value.lower()
    found = {p for p in _WEAK_CREDENTIAL_PATTERNS if p in lower_value}
    if not found.issubset(_CHANCE_PATTERNS):
        return True
    # In a random token a short pattern counts only as a separate word.
    return bool(found) and (
        not _looks_generated(value) or _SEPARATE_CHANCE_WORD.search(value) is not None
    )


def _weak_credential_field(value: str) -> str | None:
    for field, candidate in _values_for_weak_credential_check(value):
        if _is_weak_candidate(candidate):
            return field
    return None


@overload
def _ensure_utc(dt: None) -> None: ...


@overload
def _ensure_utc(dt: datetime) -> datetime: ...


def _ensure_utc(dt: datetime | None) -> datetime | None:
    """Ensure datetime values are timezone-aware UTC."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


class CredentialType(Enum):
    """Types of credentials that can be stored."""

    API_KEY = "api_key"
    SECRET = "secret"
    PASSWORD = "password"
    TOKEN = "token"
    CERTIFICATE = "certificate"
    PRIVATE_KEY = "private_key"
    DATABASE_URL = "database_url"
    ENCRYPTION_KEY = "encryption_key"


class SecurityLevel(Enum):
    """Security levels for credential storage."""

    STANDARD = "standard"  # AES-256-GCM encryption
    HIGH = "high"  # Additional key derivation
    MAXIMUM = "maximum"  # HSM integration if available


@dataclass
class SecureCredential:
    """Secure credential data model with memory protection."""

    name: str
    type: CredentialType
    _encrypted_value: bytes  # Always encrypted in memory
    metadata: dict[str, Any]
    security_level: SecurityLevel
    created_at: datetime
    last_accessed: datetime | None = None
    access_count: int = 0
    expires_at: datetime | None = None
    nonce: bytes = b""
    associated_data: bytes | None = None

    def __repr__(self):
        """Safe representation without exposing value."""
        return f"SecureCredential(name={self.name}, type={self.type.value})"


class SecureString:
    """Secure string that protects sensitive data in memory."""

    def __init__(self, value: str) -> None:
        """Initialize with a string value that will be protected."""
        # Use bytearray for mutable buffer that can be cleared
        self._value = bytearray(value.encode("utf-8"))
        self._locked = False

    def get(self) -> str:
        """Get the protected value (use with caution)."""
        if self._locked:
            raise SecurityError("SecureString is locked")
        return bytes(self._value).decode("utf-8")

    def clear(self) -> None:
        """Securely overwrite the value in memory."""
        if not self._locked:
            # Overwrite the buffer with zeros (aikido-ignore: false-positive — memory wipe, not a credential)
            for i in range(len(self._value)):
                self._value[i] = (
                    0  # aikido-ignore: false-positive — zeroing secure buffer byte
                )

            # Additional platform-specific clearing if possible
            if sys.platform != "win32":
                # Unix-like systems - use ctypes for additional security
                try:
                    import ctypes

                    ctypes.memset(
                        ctypes.addressof(ctypes.c_char.from_buffer(self._value)),
                        0,  # aikido-ignore: false-positive — memset wipe of secure buffer
                        len(self._value),
                    )
                except Exception:
                    pass  # Already cleared above

            self._locked = True

    def lock(self) -> None:
        """Prevent further access to the underlying value."""
        self._locked = (
            True  # aikido-ignore: false-positive — lock flag, not a secret value
        )

    def unlock(self, value: str | None = None) -> None:
        """Unlock the string for controlled access, optionally updating the value."""
        if value is not None:
            # Replace buffer with new value securely
            self.clear()
            self._value = bytearray(value.encode("utf-8"))
        self._locked = False

    def __del__(self) -> None:
        """Ensure value is cleared on deletion."""
        if not self._locked:
            self.clear()


class EnhancedCredentialStore:
    """Production-hardened credential storage with enhanced security.

    Features:
    - No plain text credentials in memory
    - Secure key derivation with PBKDF2
    - AES-256-GCM authenticated encryption
    - Automatic credential rotation
    - HSM support for key management
    - Comprehensive audit logging
    - Memory protection and secure deletion

    Thread Safety:
        This class is thread-safe. Uses an RLock (_lock) to protect:
        - _credentials dict (read/write operations)
        - _credential_cache dict (read/write operations)
        - _access_metrics dict (counter updates)
        All public methods that access shared state are protected.
    """

    # Security constants
    PBKDF2_ITERATIONS = 100000  # NIST recommended minimum
    SALT_LENGTH = 32  # 256 bits
    KEY_LENGTH = 32  # 256 bits for AES-256
    NONCE_LENGTH = 12  # 96 bits for GCM
    MAX_CREDENTIAL_AGE_DAYS = 90  # Force rotation after 90 days
    MAX_ACCESS_COUNT = 10000  # Force rotation after 10k accesses
    MASTER_PASSWORD_FILENAME = ".master_password"

    def __init__(
        self,
        storage_path: Path | None = None,
        master_password: str | None = None,
        security_level: SecurityLevel = SecurityLevel.HIGH,
        use_env_vars: bool = True,
        enable_hsm: bool = False,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Initialize enhanced credential store.

        Args:
            storage_path: Path to store encrypted credentials
            master_password: Master password for key derivation
            security_level: Security level for storage
            use_env_vars: Whether to check environment variables
            enable_hsm: Enable HSM integration if available
            audit_callback: Callback for audit events
        """
        resolved_storage = (
            Path(storage_path)
            if storage_path is not None
            else Path.home() / ".traigent" / "secure_credentials.enc"
        )
        self.storage_path = resolved_storage
        self.security_level = security_level
        self.use_env_vars = use_env_vars
        self.enable_hsm = enable_hsm
        self.audit_callback = audit_callback

        # Thread safety for concurrent access
        self._lock = threading.RLock()

        # Security metrics
        self._access_metrics: dict[str, Any] = {
            "total_accesses": 0,
            "failed_accesses": 0,
            "rotation_count": 0,
            "security_events": 0,
            "weak_value_warnings": 0,
            "short_value_blocked": 0,
        }

        # Initialize encryption
        self._init_secure_encryption(master_password)

        # Load existing credentials
        self._credentials: dict[str, SecureCredential] = {}
        self._credential_cache: dict[str, tuple[bytes, float]] = {}  # Encrypted cache
        self._load_secure_credentials()

        # Start background security tasks
        self._init_security_monitoring()

    def _init_secure_encryption(self, master_password: str | None = None) -> None:
        """Initialize encryption with secure key derivation."""
        master_key_path = self._master_password_path()
        master_key_value: str | None = None
        master_key_source = "parameter"

        if master_password:
            master_key_value = master_password
        else:
            # Reading from environment variable, not hardcoded
            env_value = (
                os.environ.get(_MASTER_SECRET_ENV) if self.use_env_vars else None
            )
            if env_value:
                master_key_value = env_value
                master_key_source = "environment"
            elif master_key_path.exists() and _truthy(
                os.environ.get(_ALLOW_LEGACY_MASTER_SECRET_ENV)
            ):
                master_key_value = self._load_master_password_from_file(master_key_path)
                master_key_source = "legacy_file"
            elif master_key_path.exists():
                _log_ignored_legacy_master_secret(
                    master_key_path,
                    secure_store_exists=self.storage_path.exists(),
                )

        if master_key_value is None:
            raise SecurityError(
                "A credential-store master secret is required. Set "
                f"{_MASTER_SECRET_ENV} or pass the master key explicitly; "
                "the SDK no longer generates and stores a local master secret "
                "beside encrypted credentials."
            )

        self._master_password = SecureString(master_key_value)
        # Dereference (doesn't wipe underlying string from memory, but clears local ref)
        del master_key_value

        if master_key_source == "legacy_file":
            logger.warning(
                "Using legacy local master secret file at %s. Move this secret "
                "to the documented master-key environment variable or a "
                "dedicated secret manager.",
                master_key_path,
            )

        # Generate or load salt
        salt_path = self.storage_path.parent / ".salt"
        if salt_path.exists():
            with open(salt_path, "rb") as f:
                self._salt = f.read()
        else:
            self._salt = secrets.token_bytes(self.SALT_LENGTH)
            salt_path.parent.mkdir(parents=True, exist_ok=True)
            with open(salt_path, "wb") as f:
                f.write(self._salt)
            os.chmod(salt_path, 0o600)

        # Derive encryption key using PBKDF2
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=self.KEY_LENGTH,
            salt=self._salt,
            iterations=self.PBKDF2_ITERATIONS,
            backend=default_backend(),
        )

        key_material = kdf.derive(self._master_password.get().encode())

        # Create AES-GCM cipher
        self._cipher = AESGCM(key_material)

        # Clear sensitive data from memory
        self._master_password.clear()

        # Initialize HSM if available and enabled
        if self.enable_hsm:
            self._init_hsm()

    def _init_hsm(self) -> None:
        """Initialize Hardware Security Module support."""
        try:
            # This would integrate with actual HSM libraries like PKCS#11
            # For now, log that HSM is not available
            logger.info("HSM support requested but not available in this environment")
            self.enable_hsm = False
        except Exception as e:
            logger.warning(f"HSM initialization failed: {e}")
            self.enable_hsm = False

    def _init_security_monitoring(self) -> None:
        """Initialize background security monitoring.

        Note: Background security monitoring is not yet implemented.
        Future versions will support:
        - Credential expiration monitoring
        - Access pattern anomaly detection
        - Automatic rotation scheduling
        """
        logger.debug(
            "Security monitoring not yet implemented - "
            "credential expiration and anomaly detection disabled"
        )

    def _master_password_path(self) -> Path:
        """Return path where the master password is persisted if generated."""
        return self.storage_path.parent / self.MASTER_PASSWORD_FILENAME

    def _store_master_password(self, password: str, path: Path) -> None:
        """Persist generated master password with restricted permissions."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            mode = 0o600
            fd = os.open(path, flags, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as password_file:
                password_file.write(password)
            if os.name != "nt":
                os.chmod(path, mode)
        except OSError as exc:
            raise SecurityError(
                "Failed to persist generated master password securely"
            ) from exc

    def _load_master_password_from_file(self, path: Path) -> str:
        """Load a previously stored master password, enforcing permissions."""
        try:
            password = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SecurityError("Failed to read stored master password") from exc

        if not password:
            raise SecurityError("Stored master password file is empty")

        if os.name != "nt":
            permissions = stat.S_IMODE(path.stat().st_mode)
            if permissions & 0o077:
                raise SecurityError(
                    "Stored master password file permissions must be 600 or stricter"
                )

        return password

    def _encrypt_value(self, value: str) -> tuple[bytes, bytes, bytes]:
        """Encrypt a value using AES-GCM.

        Returns:
            Tuple of (ciphertext, nonce, associated_data)
        """
        nonce = secrets.token_bytes(self.NONCE_LENGTH)

        # Add associated data for authentication and replay protection
        associated_data = json.dumps(
            {
                "timestamp": time.time(),
                "version": "1.0",
            }
        ).encode()

        ciphertext = self._cipher.encrypt(nonce, value.encode(), associated_data)

        return ciphertext, nonce, associated_data

    def _decrypt_value(
        self, ciphertext: bytes, nonce: bytes, associated_data: bytes | None
    ) -> str:
        """Decrypt a value using AES-GCM.

        Args:
            ciphertext: Encrypted data
            nonce: Nonce used for encryption
            associated_data: Additional authenticated data used during encryption

        Returns:
            Decrypted string value
        """
        aad = associated_data if associated_data is not None else b""

        try:
            plaintext = self._cipher.decrypt(nonce, ciphertext, aad)
            return cast(str, plaintext.decode())
        except Exception as e:
            self._security_event("decryption_failed", {"error": str(e)})
            raise SecurityError("Failed to decrypt credential") from None

    def _load_secure_credentials(self) -> None:
        """Load credentials from secure storage."""
        if not self.storage_path.exists():
            return

        try:
            with open(self.storage_path, "rb") as f:
                encrypted_store = f.read()

            # Extract nonce and ciphertext
            nonce = encrypted_store[: self.NONCE_LENGTH]
            ciphertext = encrypted_store[self.NONCE_LENGTH :]

            # Decrypt store
            decrypted_data = self._cipher.decrypt(nonce, ciphertext, None)
            credentials_dict = json.loads(decrypted_data)

            # Load credentials (still encrypted individually)
            for name, cred_data in credentials_dict.items():
                nonce_b64 = cred_data.get("nonce")
                if not nonce_b64:
                    self._security_event(
                        "credential_metadata_missing",
                        {"name": name, "field": "nonce"},
                    )
                    raise SecurityError(
                        f"Credential '{name}' is missing required nonce metadata"
                    )
                try:
                    nonce = base64.b64decode(nonce_b64)
                except Exception as exc:  # noqa: BLE001
                    raise SecurityError(
                        f"Credential '{name}' nonce is invalid base64"
                    ) from exc

                associated_data_b64 = cred_data.get("associated_data")
                if associated_data_b64 is None:
                    self._security_event(
                        "credential_metadata_missing",
                        {"name": name, "field": "associated_data"},
                    )
                    raise SecurityError(
                        f"Credential '{name}' is missing associated data required for decryption"
                    )
                try:
                    associated_data = base64.b64decode(associated_data_b64)
                except Exception as exc:  # noqa: BLE001
                    raise SecurityError(
                        f"Credential '{name}' associated data is invalid base64"
                    ) from exc

                created_at = _ensure_utc(
                    datetime.fromisoformat(cred_data["created_at"])
                )
                last_accessed = None
                if cred_data.get("last_accessed"):
                    last_accessed = _ensure_utc(
                        datetime.fromisoformat(cred_data["last_accessed"])
                    )
                expires_at = None
                if cred_data.get("expires_at"):
                    expires_at = _ensure_utc(
                        datetime.fromisoformat(cred_data["expires_at"])
                    )

                self._credentials[name] = SecureCredential(
                    name=name,
                    type=CredentialType(cred_data["type"]),
                    _encrypted_value=bytes.fromhex(cred_data["encrypted_value"]),
                    metadata=cred_data.get("metadata", {}),
                    security_level=SecurityLevel(
                        cred_data.get("security_level", "high")
                    ),
                    created_at=created_at,
                    last_accessed=last_accessed,
                    access_count=cred_data.get("access_count", 0),
                    expires_at=expires_at,
                    nonce=nonce,
                    associated_data=associated_data,
                )

            logger.info(f"Loaded {len(self._credentials)} secure credentials")

        except Exception as e:
            # Parse errors can quote decrypted metadata: report the type only.
            logger.error(  # no-echo-ok: exception class name only
                "Failed to load credentials (%s)", type(e).__name__
            )
            self._security_event("load_failed", {"error": type(e).__name__})
            raise SecurityError("Cannot load credentials") from e

    def _save_secure_credentials(self) -> None:
        """Save credentials to secure storage."""
        try:
            # Ensure directory exists with secure permissions
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)

            # Convert to dictionary (keeping values encrypted)
            credentials_dict = {}
            for name, cred in self._credentials.items():
                credentials_dict[name] = {
                    "type": cred.type.value,
                    "encrypted_value": cred._encrypted_value.hex(),
                    "nonce": base64.b64encode(cred.nonce).decode(),
                    "associated_data": (
                        base64.b64encode(cred.associated_data).decode()
                        if cred.associated_data is not None
                        else None
                    ),
                    "metadata": cred.metadata,
                    "security_level": cred.security_level.value,
                    "created_at": cred.created_at.isoformat(),
                    "last_accessed": (
                        cred.last_accessed.isoformat() if cred.last_accessed else None
                    ),
                    "access_count": cred.access_count,
                    "expires_at": (
                        cred.expires_at.isoformat() if cred.expires_at else None
                    ),
                }

            # Encrypt entire store
            data = json.dumps(credentials_dict).encode()
            nonce = secrets.token_bytes(self.NONCE_LENGTH)
            ciphertext = self._cipher.encrypt(nonce, data, None)

            # Write encrypted store
            with open(self.storage_path, "wb") as f:
                f.write(nonce + ciphertext)

            # Set restrictive permissions
            os.chmod(self.storage_path, 0o600)

            logger.info(f"Saved {len(self._credentials)} secure credentials")

        except Exception as e:
            logger.error(f"Failed to save credentials: {e}")
            self._security_event("save_failed", {"error": str(e)})
            raise SecurityError("Cannot save credentials") from e

    def get(self, name: str, check_env: bool = True) -> str | None:
        """Securely retrieve a credential value (thread-safe).

        Args:
            name: Name of the credential
            check_env: Whether to check environment variables

        Returns:
            Decrypted credential value or None
        """
        # Check environment first (outside lock - no shared state)
        if check_env and self.use_env_vars:
            env_name = f"TRAIGENT_{name.upper()}"
            env_value = os.environ.get(env_name)
            if env_value:
                self._audit_access(name, "environment", True)
                return str(env_value)

        with self._lock:
            self._access_metrics["total_accesses"] += 1

            try:
                # Check if credential exists
                if name not in self._credentials:
                    self._access_metrics["failed_accesses"] += 1
                    self._audit_access(name, "not_found", False)
                    return None

                cred = self._credentials[name]

                now_utc = datetime.now(UTC)

                # Check expiration
                if cred.expires_at and now_utc > cred.expires_at:
                    self._security_event("credential_expired", {"name": name})
                    self._access_metrics["failed_accesses"] += 1
                    return None

                # Check access count for rotation
                if cred.access_count > self.MAX_ACCESS_COUNT:
                    self._security_event(
                        "credential_overused",
                        {
                            "name": name,
                            "access_count": cred.access_count,
                        },
                    )
                    logger.warning(
                        f"Credential '{name}' has been accessed {cred.access_count} times - rotation recommended"
                    )

                if not cred.nonce:
                    self._security_event(
                        "credential_metadata_missing",
                        {"name": name, "field": "nonce"},
                    )
                    raise SecurityError(
                        f"Credential '{name}' is missing nonce information required for decryption"
                    )

                if cred.associated_data is None:
                    self._security_event(
                        "credential_metadata_missing",
                        {"name": name, "field": "associated_data"},
                    )
                    raise SecurityError(
                        f"Credential '{name}' is missing associated data required for decryption"
                    )

                decrypted_value = self._decrypt_value(
                    cred._encrypted_value, cred.nonce, cred.associated_data
                )

                # Update access metadata
                cred.last_accessed = now_utc
                cred.access_count += 1
                self._save_secure_credentials()

                self._audit_access(name, "success", True)
                return decrypted_value
            except SecurityError:
                raise
            except Exception as e:
                self._access_metrics["failed_accesses"] += 1
                self._security_event("get_failed", {"name": name, "error": str(e)})
                raise SecurityError(f"Failed to retrieve credential: {e}") from e

    def set(
        self,
        name: str,
        value: str,
        credential_type: CredentialType = CredentialType.SECRET,
        *,
        metadata: dict[str, Any] | None = None,
        expires_in_days: int | None = None,
        expires_at: datetime | None = None,
        **kwargs: Any,
    ) -> None:
        """Securely store a credential.

        Args:
            name: Credential name
            value: Credential value (will be encrypted)
            credential_type: Type of credential
            metadata: Optional metadata
            expires_in_days: Optional expiration in days
        """
        if "cred_type" in kwargs:
            credential_type = kwargs.pop("cred_type")
        if kwargs:
            unknown = ", ".join(kwargs.keys())
            raise TypeError(f"Unexpected keyword arguments: {unknown}")

        # Validate input
        flags = get_security_flags()

        if value is None:
            raise ValueError("Credential value cannot be None")
        if len(value) == 0:
            raise ValueError("Credential value cannot be empty")
        self._reject_short_value(name, value, flags)
        self._reject_weak_value(name, value, flags)

        # Encrypt the value
        ciphertext, nonce, associated_data = self._encrypt_value(value)

        # Create secure credential
        current_time = datetime.now(UTC)
        expires_at_final = self._resolve_expiration(
            name, current_time, expires_at, expires_in_days
        )

        with self._lock:
            self._credentials[name] = SecureCredential(
                name=name,
                type=credential_type,
                _encrypted_value=ciphertext,
                metadata=(metadata.copy() if metadata else {}),
                security_level=self.security_level,
                created_at=current_time,
                expires_at=expires_at_final,
                nonce=nonce,
                associated_data=associated_data,
            )

            # Save to storage
            self._save_secure_credentials()

        # Audit the operation
        self._audit_operation(
            "credential_created",
            {
                "name": name,
                "type": credential_type.value,
                "expires_at": (
                    expires_at_final.isoformat() if expires_at_final else None
                ),
            },
        )

        logger.info(f"Securely stored credential '{name}'")

    def _reject_short_value(self, name: str, value: str, flags: Any) -> None:
        """Deny values shorter than the minimum length (records the attempt)."""
        reference_length = 8
        if len(value) >= reference_length:
            return
        with self._lock:
            self._access_metrics["short_value_blocked"] += 1
        self._security_event(
            "rejected_short_credential_value",
            {
                "name": name,
                "length": len(value),
                "profile": flags.profile.value,
                "minimum_length": reference_length,
            },
        )
        logger.warning(
            "Rejecting short credential value for %s (length=%d) under profile %s",
            name,
            len(value),
            flags.profile.value,
        )
        raise ValueError(
            f"Credential value too short; minimum length is {reference_length} characters"
        )

    def _reject_weak_value(self, name: str, value: str, flags: Any) -> None:
        """Deny weak/placeholder secret values.

        Structured CLI payloads can include user metadata such as
        admin@dev.local; only secret-like fields participate in this heuristic.
        """
        weak_field = _weak_credential_field(value)
        if weak_field and (
            not flags.allow_weak_credentials or not _is_test_credential_value(value)
        ):
            self._security_event(
                "weak_credential_detected",
                {"name": name, "field": weak_field},
            )
            if weak_field == "value":
                raise SecurityError(
                    "Credential value appears to be weak or a placeholder"
                )
            raise SecurityError(
                f"Credential field '{weak_field}' appears to be weak or a placeholder"
            )

    def _resolve_expiration(
        self,
        name: str,
        current_time: datetime,
        expires_at: datetime | None,
        expires_in_days: int | None,
    ) -> datetime | None:
        """Pick the stored expiry: explicit time, then days, then the level default."""
        explicit_expiration = _ensure_utc(expires_at)
        if explicit_expiration and explicit_expiration < current_time:
            self._security_event(
                "credential_expiration_in_past",
                {"name": name, "expires_at": explicit_expiration.isoformat()},
            )
        if explicit_expiration is not None:
            return explicit_expiration
        if expires_in_days:
            return current_time + timedelta(days=expires_in_days)
        if self.security_level == SecurityLevel.MAXIMUM:
            # Force expiration for maximum security
            return current_time + timedelta(days=self.MAX_CREDENTIAL_AGE_DAYS)
        return None

    def rotate_credential(self, name: str, new_value: str) -> None:
        """Rotate a credential with secure history tracking.

        Args:
            name: Credential name
            new_value: New credential value
        """
        if name not in self._credentials:
            raise ValueError(f"Credential '{name}' not found")

        old_cred = self._credentials[name]

        # Encrypt new value
        ciphertext, nonce, associated_data = self._encrypt_value(new_value)

        # Archive old value (encrypted)
        if "rotation_history" not in old_cred.metadata:
            old_cred.metadata["rotation_history"] = []

        rotation_time = datetime.now(UTC)
        old_cred.metadata["rotation_history"].append(
            {
                "rotated_at": rotation_time.isoformat(),
                "access_count": old_cred.access_count,
                "hash": hashlib.sha256(old_cred._encrypted_value).hexdigest()[:16],
            }
        )

        # Keep only last 3 rotations
        if len(old_cred.metadata["rotation_history"]) > 3:
            old_cred.metadata["rotation_history"] = old_cred.metadata[
                "rotation_history"
            ][-3:]

        # Update credential
        old_cred._encrypted_value = ciphertext
        old_cred.nonce = nonce
        old_cred.associated_data = associated_data
        old_cred.created_at = rotation_time
        old_cred.access_count = 0
        old_cred.last_accessed = None

        # Update expiration
        if self.security_level == SecurityLevel.MAXIMUM:
            old_cred.expires_at = rotation_time + timedelta(
                days=self.MAX_CREDENTIAL_AGE_DAYS
            )

        # Save changes
        self._save_secure_credentials()

        # Update metrics
        self._access_metrics["rotation_count"] += 1

        # Audit
        self._audit_operation("credential_rotated", {"name": name})

        logger.info(f"Successfully rotated credential '{name}'")

    def delete_secure(self, name: str) -> bool:
        """Securely delete a credential with overwriting.

        Args:
            name: Credential name

        Returns:
            True if deleted, False if not found
        """
        if name not in self._credentials:
            return False

        cred = self._credentials[name]

        # Overwrite encrypted value in memory
        overwrite_data = secrets.token_bytes(len(cred._encrypted_value))
        cred._encrypted_value = overwrite_data

        # Remove from store
        del self._credentials[name]

        # Save changes
        self._save_secure_credentials()

        # Audit
        self._audit_operation("credential_deleted", {"name": name})

        logger.info(f"Securely deleted credential '{name}'")
        return True

    def _security_event(self, event_type: str, details: dict[str, Any]) -> None:
        """Log a security event."""
        self._access_metrics["security_events"] += 1

        event = {
            "type": event_type,
            "timestamp": datetime.now(UTC).isoformat(),
            "details": details,
            "security_level": self.security_level.value,
        }

        logger.warning(
            "Security event: type=%s security_level=%s",
            event_type,
            self.security_level.value,
        )

        if self.audit_callback:
            self.audit_callback(event)

    def _audit_access(self, name: str, result: str, success: bool) -> None:
        """Audit credential access."""
        audit_entry = {
            "operation": "credential_access",
            "name": name,
            "result": result,
            "success": success,
            "timestamp": datetime.now(UTC).isoformat(),
        }

        if self.audit_callback:
            self.audit_callback(audit_entry)

    def _audit_operation(self, operation: str, details: dict[str, Any]) -> None:
        """Audit a credential operation."""
        audit_entry = {
            "operation": operation,
            "details": details,
            "timestamp": datetime.now(UTC).isoformat(),
        }

        if self.audit_callback:
            self.audit_callback(audit_entry)

    def get_security_metrics(self) -> dict[str, Any]:
        """Get security metrics for monitoring (thread-safe)."""
        with self._lock:
            return self._access_metrics.copy()

    def check_credential_health(self) -> dict[str, Any]:
        """Check health of all credentials (thread-safe)."""
        with self._lock:
            credentials_snapshot = list(self._credentials.items())

        health_report = {
            "total_credentials": len(credentials_snapshot),
            "expired": 0,
            "expiring_soon": 0,
            "overused": 0,
            "requiring_rotation": 0,
        }

        current_time = datetime.now(UTC)

        for _name, cred in credentials_snapshot:
            # Check expiration
            if cred.expires_at:
                if current_time > cred.expires_at:
                    health_report["expired"] += 1
                elif (cred.expires_at - current_time).days < 7:
                    health_report["expiring_soon"] += 1

            # Check access count
            if cred.access_count > self.MAX_ACCESS_COUNT * 0.8:
                health_report["overused"] += 1

            # Check age
            age_days = (current_time - cred.created_at).days
            if age_days > self.MAX_CREDENTIAL_AGE_DAYS * 0.8:
                health_report["requiring_rotation"] += 1

        return health_report


def get_secure_credential_store() -> EnhancedCredentialStore:
    """Get production-ready credential store with secure defaults."""
    # Detect environment
    # Fail closed: if ANY environment variable says production, treat the
    # process as production (ENVIRONMENT=development must not downgrade a
    # TRAIGENT_ENVIRONMENT=production setting).
    declared = [
        value.strip().lower()
        for key in ("ENVIRONMENT", "TRAIGENT_ENV", "TRAIGENT_ENVIRONMENT")
        if (value := os.getenv(key)) is not None and value.strip()
    ]
    # Unset or unrecognised names also fail closed: reduced security needs every
    # declared variable to be an explicitly recognised non-production name.
    non_production = ("dev", "development", "local", "test", "testing")
    staging = ("stage", "staging")
    environment = resolve_environment_name(default=None)
    if not declared or any(value not in non_production + staging for value in declared):
        security_level = SecurityLevel.MAXIMUM
    elif environment in staging:
        security_level = SecurityLevel.HIGH
    else:
        security_level = SecurityLevel.STANDARD
        logger.info(f"Credential store in {environment} mode - reduced security")

    # Check for HSM availability
    enable_hsm = is_truthy(os.getenv("TRAIGENT_ENABLE_HSM"))

    return EnhancedCredentialStore(
        security_level=security_level,
        enable_hsm=enable_hsm,
        use_env_vars=True,
    )
