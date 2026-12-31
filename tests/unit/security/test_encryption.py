"""Tests for encryption and data protection systems"""

import base64
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime, timedelta

import pytest

from traigent.security.credentials import SecurityError
from traigent.security.encryption import (
    DataClassification,
    DataClassifier,
    DataProtectionManager,
    EncryptionKeyNotFoundError,
    EncryptionManager,
    KeyManager,
    PIIDetector,
    PIIType,
    SecureStorage,
)


class TestKeyManager:
    """Test KeyManager class"""

    def test_key_generation(self):
        """Test encryption key generation"""
        key_manager = KeyManager()

        # Generate AES-256 key
        key_id = key_manager.generate_key("AES-256")
        assert key_id is not None

        # Retrieve key
        key = key_manager.get_key(key_id)
        assert key is not None
        assert len(key) == 32  # 256 bits / 8 = 32 bytes

        # Check metadata
        metadata = key_manager.key_metadata[key_id]
        assert metadata.algorithm == "AES-256"
        assert metadata.key_length == 256
        assert metadata.is_valid()

    def test_key_expiration(self):
        """Test key expiration"""
        key_manager = KeyManager()

        # Generate key with expiration
        key_id = key_manager.generate_key("AES-256", expires_in_days=1)
        metadata = key_manager.key_metadata[key_id]

        assert metadata.expires_at is not None
        assert not metadata.is_expired()

        # Mock expiration
        metadata.expires_at = datetime.now(UTC) - timedelta(days=1)
        assert metadata.is_expired()
        assert not metadata.is_valid()

        # Should not be able to retrieve expired key
        assert key_manager.get_key(key_id) is None

    def test_key_rotation(self):
        """Test key rotation"""
        key_manager = KeyManager()

        # Generate original key
        old_key_id = key_manager.generate_key("AES-256")
        old_key = key_manager.get_key(old_key_id)

        # Rotate key
        new_key_id = key_manager.rotate_key(old_key_id)
        new_key = key_manager.get_key(new_key_id)

        assert new_key_id != old_key_id
        assert new_key != old_key
        assert not key_manager.key_metadata[old_key_id].is_active
        assert key_manager.key_metadata[new_key_id].is_active

    def test_key_deletion(self):
        """Test secure key deletion"""
        key_manager = KeyManager()

        key_id = key_manager.generate_key("AES-256")
        assert key_manager.get_key(key_id) is not None

        # Delete key
        assert key_manager.delete_key(key_id)
        assert key_manager.get_key(key_id) is None
        assert key_id not in key_manager.keys
        assert key_id not in key_manager.key_metadata

    def test_configured_key_store_persists_keys_across_instances(
        self, tmp_path, monkeypatch
    ):
        """Configured key stores must survive process-local manager lifetimes."""
        monkeypatch.setenv(
            "TRAIGENT_KEY_MANAGER_MASTER_PASSWORD", "test-key-store-passphrase"
        )
        storage_path = tmp_path / "keys.json"
        key_manager = KeyManager(storage_path=storage_path)

        key_id = key_manager.generate_key("AES-256")
        key = key_manager.get_key(key_id)
        raw_key = base64.b64encode(key).decode("ascii")
        stored_payload = storage_path.read_text(encoding="utf-8")

        reloaded = KeyManager(storage_path=storage_path)

        assert reloaded.get_key(key_id) == key
        assert reloaded.key_metadata[key_id].algorithm == "AES-256"
        assert raw_key not in stored_payload
        assert '"payload"' in stored_payload
        assert '"keys"' not in stored_payload
        if os.name != "nt":
            assert oct(storage_path.stat().st_mode & 0o777) == "0o600"

    def test_configured_key_store_requires_wrapping_secret(self, tmp_path, monkeypatch):
        """Persistent key stores must not fall back to plaintext key material."""
        monkeypatch.delenv("TRAIGENT_KEY_MANAGER_MASTER_PASSWORD", raising=False)
        monkeypatch.delenv("TRAIGENT_MASTER_PASSWORD", raising=False)

        with pytest.raises(ValueError, match="wrapping secret"):
            KeyManager(storage_path=tmp_path / "keys.json")


class TestEncryptionManager:
    """Test EncryptionManager class"""

    def test_encrypt_decrypt_string(self):
        """Test string encryption and decryption"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)

        original_data = "This is sensitive data"

        # Encrypt data
        encrypted_result = encryption_manager.encrypt(original_data)

        assert "ciphertext" in encrypted_result
        assert "iv" in encrypted_result
        assert "tag" in encrypted_result
        assert "key_id" in encrypted_result
        assert encrypted_result["algorithm"] == "AES-256-GCM"
        assert encrypted_result["classification"] == DataClassification.INTERNAL.value

        # Decrypt data
        decrypted_data = encryption_manager.decrypt(encrypted_result)
        assert decrypted_data.decode("utf-8") == original_data

    def test_encrypt_decrypt_bytes(self):
        """Test bytes encryption and decryption"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)

        original_data = b"Binary data content"

        # Encrypt data
        encrypted_result = encryption_manager.encrypt(original_data)

        # Decrypt data
        decrypted_data = encryption_manager.decrypt(encrypted_result)
        assert decrypted_data == original_data

    def test_encryption_with_classification(self):
        """Test encryption with data classification"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)

        data = "Confidential information"

        # Encrypt with specific classification
        encrypted_result = encryption_manager.encrypt(
            data, classification=DataClassification.CONFIDENTIAL
        )

        assert (
            encrypted_result["classification"] == DataClassification.CONFIDENTIAL.value
        )

    def test_zeroize_key_buffer_mutates_buffer_in_place(self):
        """Key buffer zeroization should clear all bytes."""
        key_buffer = bytearray(b"secret")

        EncryptionManager._zeroize_key_buffer(key_buffer)

        assert key_buffer == bytearray(b"\x00" * 6)

    def test_encrypt_invokes_key_buffer_zeroization(self, monkeypatch):
        """Encrypt path should invoke best-effort key buffer zeroization."""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        observed_buffers: list[bytes] = []

        def capture_and_zeroize(key_buffer: bytearray | None) -> None:
            if key_buffer is not None:
                observed_buffers.append(bytes(key_buffer))
                for idx in range(len(key_buffer)):
                    key_buffer[idx] = 0

        monkeypatch.setattr(
            EncryptionManager,
            "_zeroize_key_buffer",
            staticmethod(capture_and_zeroize),
        )

        encryption_manager.encrypt("buffer wipe check")

        assert observed_buffers
        assert any(any(byte != 0 for byte in before) for before in observed_buffers)

    def test_decrypt_invokes_key_buffer_zeroization(self, monkeypatch):
        """Decrypt path should invoke best-effort key buffer zeroization."""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        encrypted_result = encryption_manager.encrypt("decrypt wipe check")
        observed_buffers: list[bytes] = []

        def capture_and_zeroize(key_buffer: bytearray | None) -> None:
            if key_buffer is not None:
                observed_buffers.append(bytes(key_buffer))
                for idx in range(len(key_buffer)):
                    key_buffer[idx] = 0

        monkeypatch.setattr(
            EncryptionManager,
            "_zeroize_key_buffer",
            staticmethod(capture_and_zeroize),
        )

        decrypted = encryption_manager.decrypt(encrypted_result)

        assert decrypted == b"decrypt wipe check"
        assert observed_buffers
        assert any(any(byte != 0 for byte in before) for before in observed_buffers)

    def test_file_encryption(self):
        """Test file encryption and decryption"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)

        # Create temporary file
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("File content to encrypt")
            temp_file = f.name

        try:
            # Encrypt file
            encrypted_file = encryption_manager.encrypt_file(temp_file)
            assert os.path.exists(encrypted_file)
            assert encrypted_file.endswith(".encrypted")

            # Verify encrypted file contains JSON
            with open(encrypted_file) as f:
                encrypted_data = json.load(f)
                assert "ciphertext" in encrypted_data

            # Decrypt file
            decrypted_file = encryption_manager.decrypt_file(encrypted_file)
            assert os.path.exists(decrypted_file)

            # Verify content
            with open(decrypted_file) as f:
                content = f.read()
                assert content == "File content to encrypt"

        finally:
            # Cleanup
            for file_path in [temp_file, encrypted_file, decrypted_file]:
                if os.path.exists(file_path):
                    os.unlink(file_path)

    def test_encrypt_input_validation(self):
        """Encrypt should validate payloads and classifications."""
        encryption_manager = EncryptionManager(KeyManager())

        with pytest.raises(TypeError):
            encryption_manager.encrypt(123)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            encryption_manager.encrypt("")

        with pytest.raises(ValueError):
            encryption_manager.encrypt("data", classification="public")  # type: ignore[arg-type]

    def test_decrypt_structure_validation(self):
        """Decrypt should reject malformed payloads."""
        encryption_manager = EncryptionManager(KeyManager())

        with pytest.raises(TypeError):
            encryption_manager.decrypt("not a dict")  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            encryption_manager.decrypt({})

        malformed = {
            "ciphertext": b"abc",
            "iv": b"short",
            "tag": b"tag",
            "key_id": "",
        }
        with pytest.raises(ValueError):
            encryption_manager.decrypt(malformed)


_KEY1 = hashlib.sha256(b"k1").hexdigest().encode()
_KEY_A = hashlib.sha256(b"a").hexdigest().encode()
_KEY_B = hashlib.sha256(b"b").hexdigest().encode()
_ENV_KEY = hashlib.sha256(b"env").hexdigest()


class TestPIIDetector:
    """Test PIIDetector class"""

    def test_email_detection(self):
        """Test email PII detection"""
        detector = PIIDetector()

        text = "Contact us at support@example.com or admin@test.org"
        detections = detector.detect_pii(text)

        email_detections = [d for d in detections if d.pii_type == PIIType.EMAIL]
        assert len(email_detections) == 2
        assert "support@example.com" in [d.value for d in email_detections]
        assert "admin@test.org" in [d.value for d in email_detections]

    def test_phone_detection(self):
        """Test phone number PII detection"""
        detector = PIIDetector()

        text = "Call me at 555-123-4567 or (555) 987-6543"
        detections = detector.detect_pii(text)

        phone_detections = [d for d in detections if d.pii_type == PIIType.PHONE]
        assert len(phone_detections) == 2
        assert "555-123-4567" in [d.value for d in phone_detections]
        assert "(555) 987-6543" in [d.value for d in phone_detections]

    def test_ssn_detection(self):
        """Test SSN PII detection"""
        detector = PIIDetector()

        text = "SSN: 123-45-6789"
        detections = detector.detect_pii(text)

        ssn_detections = [d for d in detections if d.pii_type == PIIType.SSN]
        assert len(ssn_detections) == 1
        assert ssn_detections[0].value == "123-45-6789"

    def test_credit_card_detection(self):
        """Test credit card PII detection"""
        detector = PIIDetector()

        text = "Card number: 1234 5678 9012 3456 or 1234-5678-9012-3456"
        detections = detector.detect_pii(text)

        cc_detections = [d for d in detections if d.pii_type == PIIType.CREDIT_CARD]
        assert len(cc_detections) == 2

    def test_ip_address_detection(self):
        """Test IP address PII detection"""
        detector = PIIDetector()

        text = "Server IP: 192.168.1.1"
        detections = detector.detect_pii(text)

        ip_detections = [d for d in detections if d.pii_type == PIIType.IP_ADDRESS]
        assert len(ip_detections) == 1
        assert ip_detections[0].value == "192.168.1.1"

    def test_declared_name_and_address_detection(self):
        """Declared NAME and ADDRESS PII types must have detectors."""
        detector = PIIDetector()

        text = "name: Ada Lovelace; address: 123 Main Street"
        detections = detector.detect_pii(text)

        assert any(d.pii_type == PIIType.NAME for d in detections)
        assert any(d.pii_type == PIIType.ADDRESS for d in detections)

    def test_anonymize_text(self):
        """Test text anonymization"""
        detector = PIIDetector()

        text = "Contact support@example.com or call 555-123-4567"
        anonymized = detector.anonymize_text(text)

        assert "support@example.com" not in anonymized
        assert "555-123-4567" not in anonymized
        assert "[EMAIL_REDACTED]" in anonymized
        assert "[PHONE_REDACTED]" in anonymized

    def test_pseudonymize_text(self):
        """Test text pseudonymization"""
        detector = PIIDetector()

        text = "Email: test@example.com"
        pseudonymized = detector.pseudonymize_text(text)

        assert "test@example.com" not in pseudonymized
        assert "[EMAIL_" in pseudonymized

        # Same email should produce same pseudonym
        pseudonymized2 = detector.pseudonymize_text(text)
        assert pseudonymized == pseudonymized2

    def test_pseudonym_is_keyed_not_plain_sha256(self):
        import hashlib

        detector = PIIDetector(pseudonym_key=_KEY1)
        out = detector.pseudonymize_text("ssn 123-45-6789")
        plain = hashlib.sha256(b"123-45-6789").hexdigest()
        assert plain[:8] not in out
        pseudo_tag = out.split("[SSN_")[1].rstrip("]")
        assert len(pseudo_tag) >= 16
        assert not plain.startswith(pseudo_tag)

    def test_pseudonym_depends_on_key_and_is_stable_per_key(self):
        text = "ssn 123-45-6789"
        a1 = PIIDetector(pseudonym_key=_KEY_A).pseudonymize_text(text)
        a2 = PIIDetector(pseudonym_key=_KEY_A).pseudonymize_text(text)
        b = PIIDetector(pseudonym_key=_KEY_B).pseudonymize_text(text)
        assert a1 == a2
        assert a1 != b

    def test_pseudonym_domain_separated_per_type(self):
        detector = PIIDetector(pseudonym_key=_KEY1)
        t_ssn = detector._pseudonym_token(PIIType.SSN, "123456789")
        t_phone = detector._pseudonym_token(PIIType.PHONE, "123456789")
        assert t_ssn != t_phone

    def test_pseudonym_key_from_env_and_validation(self, monkeypatch):
        monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", _ENV_KEY)
        text = "ssn 123-45-6789"
        assert PIIDetector().pseudonymize_text(text) == PIIDetector(
            pseudonym_key=_ENV_KEY
        ).pseudonymize_text(text)
        with pytest.raises(ValueError):
            PIIDetector(pseudonym_key=b"short")
        with pytest.raises(ValueError):
            PIIDetector(pseudonym_key=b"\x00" * 32)
        with pytest.raises(ValueError):
            PIIDetector(pseudonym_key="passwordpasswordpasswordpassword")
        with pytest.raises(ValueError):
            PIIDetector(pseudonym_key="01234567" + "89abcdef")  # 16 bytes: too short
        monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", "short")
        with pytest.raises(ValueError):
            PIIDetector().pseudonymize_text(text)

    def test_bad_env_key_does_not_break_non_pseudonym_paths(self, monkeypatch):
        monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", "short")
        detector = PIIDetector()
        assert detector.detect_pii("mail a@example.com")
        assert detector.anonymize_text("mail a@example.com")
        classifier = DataClassifier()
        classifier.classify_data("mail a@example.com", {})
        with pytest.raises(ValueError):
            detector.pseudonymize_text("ssn 123-45-6789")

    def test_process_key_created_once_under_threads(self, monkeypatch):
        import threading

        from traigent.security import fingerprint

        monkeypatch.delenv("TRAIGENT_PSEUDONYM_KEY", raising=False)
        monkeypatch.setattr(fingerprint, "_process_key", None)
        keys = []
        barrier = threading.Barrier(16)

        def worker():
            barrier.wait()
            keys.append(fingerprint.resolve_key())

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert len(keys) == 16 and len(set(keys)) == 1

    def test_default_pseudonym_not_recomputable_from_value(self):
        """Default construction (no key): tag must not be derivable from the value."""
        import hashlib
        import os
        import subprocess
        import sys

        value = "123-45-6789"
        out = PIIDetector().pseudonymize_text(f"ssn {value}")
        pseudo_tag = out.split("[SSN_")[1].rstrip("]")
        assert pseudo_tag != hashlib.sha256(value.encode()).hexdigest()[:8]
        assert len(pseudo_tag) >= 24

        code = (
            "from traigent.security.encryption import PIIDetector;"
            "print(PIIDetector().pseudonymize_text('ssn 123-45-6789'))"
        )
        env = {k: v for k, v in os.environ.items() if k != "TRAIGENT_PSEUDONYM_KEY"}
        runs = {
            subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            for _ in range(2)
        }
        assert len(runs) == 2, "independent processes must not share pseudonyms"

    def test_selective_anonymization(self):
        """Test selective PII anonymization"""
        detector = PIIDetector()

        text = "Contact test@example.com or call 555-123-4567"

        # Only anonymize emails
        anonymized = detector.anonymize_text(text, pii_types=[PIIType.EMAIL])

        assert "test@example.com" not in anonymized
        assert "555-123-4567" in anonymized  # Phone should remain
        assert "[EMAIL_REDACTED]" in anonymized

    @pytest.mark.parametrize(
        "text",
        [
            "card 4111111111111111 end",
            "card 4111-1111-1111-1112 end",  # fails the checksum
            "ssn 123456789 end",
            "acct 1234567890123 x",
        ],
    )
    def test_anonymize_text_overlapping_matches_leave_no_digits(self, text):
        detector = PIIDetector()

        anonymized = detector.anonymize_text(text)

        assert not any(ch.isdigit() for ch in anonymized.replace("[", ""))
        assert anonymized.startswith(text.split()[0])
        assert anonymized.endswith(text.split()[-1])
        # Exactly one placeholder, never a cut-into one.
        assert anonymized.count("_REDACTED]") == 1
        assert anonymized.count("[") == 1

    def test_custom_pattern_validation(self):
        """Invalid custom patterns should raise ValueError."""
        detector = PIIDetector()

        with pytest.raises(ValueError):
            detector.add_custom_pattern("bad", "(abc")


class TestDataProtectionManager:
    """Test DataProtectionManager class"""

    def test_protect_data_with_encryption(self):
        """Test data protection with encryption"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)

        data = "User email: test@example.com, phone: 555-123-4567"

        # Protect data
        protected_result = protection_manager.protect_data(
            data=data,
            classification=DataClassification.CONFIDENTIAL,
            anonymize_pii=True,
            encrypt=True,
        )

        assert protected_result["is_encrypted"]
        assert "encryption" in protected_result["metadata"]
        assert protected_result["metadata"]["pii_detected"] > 0
        assert "pii_anonymization" in protected_result["metadata"]["protection_applied"]
        assert "encryption" in protected_result["metadata"]["protection_applied"]

        # Unprotect data
        unprotected_data = protection_manager.unprotect_data(protected_result)

        # Should be anonymized but decrypted
        assert "test@example.com" not in unprotected_data
        assert "555-123-4567" not in unprotected_data
        assert "[EMAIL_REDACTED]" in unprotected_data
        assert "[PHONE_REDACTED]" in unprotected_data

    def test_protect_data_encrypted_result_holds_no_plaintext(self):
        """is_encrypted=True must never carry the plaintext (#3058)."""
        manager = DataProtectionManager(EncryptionManager(KeyManager()), PIIDetector())
        sensitive = "patient record 4471 diagnosis X"

        result = manager.protect_data(sensitive, encrypt=True)

        assert result["is_encrypted"] is True
        assert sensitive not in repr(result)
        assert result["protected_data"] != sensitive
        assert manager.unprotect_data(result) == sensitive

    def test_unprotect_data_rejects_tampered_ciphertext(self):
        """Tampered ciphertext must fail closed rather than return data."""
        manager = DataProtectionManager(EncryptionManager(KeyManager()), PIIDetector())
        result = manager.protect_data("some secret value", encrypt=True)
        payload = json.loads(result["protected_data"])
        first = payload["ciphertext"]
        payload["ciphertext"] = ("0" if first[0] != "0" else "1") + first[1:]
        result["protected_data"] = json.dumps(payload)

        with pytest.raises(RuntimeError, match="Decryption operation failed"):
            manager.unprotect_data(result)

    def test_unprotect_data_unencrypted_json_with_envelope_keys_round_trips(self):
        manager = DataProtectionManager(EncryptionManager(KeyManager()), PIIDetector())
        payload = '{"ciphertext": "ab", "iv": "cd", "tag": "ef", "key_id": "k"}'

        result = manager.protect_data(payload, encrypt=False)

        assert manager.unprotect_data(result) == payload

    def test_unprotect_data_require_encrypted_rejects_flipped_flag(self):
        manager = DataProtectionManager(EncryptionManager(KeyManager()), PIIDetector())
        result = manager.protect_data("patient record 4471", encrypt=True)
        no_tag = json.loads(result["protected_data"])
        del no_tag["tag"]

        flipped = {**result, "is_encrypted": False}
        flipped_no_tag = {
            **result,
            "is_encrypted": False,
            "protected_data": json.dumps(no_tag),
        }
        removed = {k: v for k, v in result.items() if k != "is_encrypted"}

        for record in (flipped, flipped_no_tag, removed):
            with pytest.raises(SecurityError, match="Expected encrypted data"):
                manager.unprotect_data(record, require_encrypted=True)
        assert manager.unprotect_data(result, require_encrypted=True) == (
            "patient record 4471"
        )

    def test_unprotect_data_encrypted_flag_without_envelope_raises(self):
        manager = DataProtectionManager(EncryptionManager(KeyManager()), PIIDetector())
        forged = {"is_encrypted": True, "protected_data": "plain text"}

        with pytest.raises(ValueError, match="not a valid encryption envelope"):
            manager.unprotect_data(forged)

    def test_unprotect_data_unknown_key_names_key_id(self):
        """A different key store must raise a typed error naming the key."""
        sensitive = "patient record 4471 diagnosis X"
        result = DataProtectionManager(
            EncryptionManager(KeyManager()), PIIDetector()
        ).protect_data(sensitive, encrypt=True)
        key_id = json.loads(result["protected_data"])["key_id"]
        other = DataProtectionManager(EncryptionManager(KeyManager()), PIIDetector())

        with pytest.raises(EncryptionKeyNotFoundError, match=key_id) as exc_info:
            other.unprotect_data(result)
        assert exc_info.value.key_id == key_id

    def test_protect_data_without_encryption(self):
        """Test data protection without encryption"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)

        data = "User email: test@example.com"

        # Protect data without encryption
        protected_result = protection_manager.protect_data(
            data=data,
            classification=DataClassification.PUBLIC,
            anonymize_pii=True,
            encrypt=False,
        )

        assert not protected_result["is_encrypted"]
        assert "encryption" not in protected_result["metadata"]
        assert protected_result["metadata"]["pii_detected"] > 0

        # Unprotect data
        unprotected_data = protection_manager.unprotect_data(protected_result)
        assert "test@example.com" not in unprotected_data
        assert "[EMAIL_REDACTED]" in unprotected_data

    def test_retention_policies(self):
        """Test data retention policies"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)

        # Check retention periods
        assert (
            protection_manager.get_retention_period(DataClassification.PUBLIC) == 3650
        )
        assert (
            protection_manager.get_retention_period(DataClassification.CONFIDENTIAL)
            == 1825
        )
        assert (
            protection_manager.get_retention_period(DataClassification.TOP_SECRET)
            == 365
        )

        # Test expiration checking
        old_date = datetime.now(UTC) - timedelta(days=400)

        # Should be expired for TOP_SECRET (365 days retention)
        assert protection_manager.is_retention_expired(
            old_date, DataClassification.TOP_SECRET
        )

        # Should not be expired for CONFIDENTIAL (1825 days retention)
        assert not protection_manager.is_retention_expired(
            old_date, DataClassification.CONFIDENTIAL
        )


class TestSecureStorage:
    """Test SecureStorage class"""

    def test_store_and_retrieve_data(self):
        """Test storing and retrieving data"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)
        storage = SecureStorage(protection_manager)

        data = {"username": "testuser", "email": "test@example.com"}

        # Store data
        storage.store("user123", data, DataClassification.INTERNAL)

        # Retrieve data
        retrieved_data = storage.retrieve("user123")

        assert retrieved_data is not None
        assert retrieved_data["username"] == "testuser"
        # Email should be anonymized
        assert "test@example.com" not in str(retrieved_data)

    def test_nested_structured_data_is_recursively_anonymized(self):
        """Nested fields must be scanned without flattening the payload."""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)
        storage = SecureStorage(protection_manager)

        storage.store(
            "nested-user",
            {
                "profile": {
                    "name": "Ada Lovelace",
                    "contacts": [{"email": "ada@example.com"}],
                    "address": "123 Main Street",
                }
            },
            DataClassification.INTERNAL,
        )

        retrieved_data = storage.retrieve("nested-user")

        assert isinstance(retrieved_data, dict)
        assert retrieved_data["profile"]["name"] == "[NAME_REDACTED]"
        assert retrieved_data["profile"]["contacts"][0]["email"] == "[EMAIL_REDACTED]"
        assert retrieved_data["profile"]["address"] == "[ADDRESS_REDACTED]"
        assert "Ada Lovelace" not in str(retrieved_data)
        assert "ada@example.com" not in str(retrieved_data)
        assert "123 Main Street" not in str(retrieved_data)

    def test_data_not_found(self):
        """Test retrieving non-existent data"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)
        storage = SecureStorage(protection_manager)

        assert storage.retrieve("nonexistent") is None

    def test_delete_data(self):
        """Test secure data deletion"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)
        storage = SecureStorage(protection_manager)

        data = {"test": "data"}
        storage.store("test_key", data)

        # Verify data exists
        assert storage.retrieve("test_key") is not None

        # Delete data
        assert storage.delete("test_key")
        assert storage.retrieve("test_key") is None

        # Delete non-existent key
        assert not storage.delete("nonexistent")

    def test_list_keys(self):
        """Test listing stored keys"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)
        storage = SecureStorage(protection_manager)

        # Store data with different classifications
        storage.store("public1", {"data": "public"}, DataClassification.PUBLIC)
        storage.store("internal1", {"data": "internal"}, DataClassification.INTERNAL)
        storage.store(
            "confidential1", {"data": "confidential"}, DataClassification.CONFIDENTIAL
        )

        # List all keys
        all_keys = storage.list_keys()
        assert len(all_keys) == 3
        assert "public1" in all_keys
        assert "internal1" in all_keys
        assert "confidential1" in all_keys

        # List by classification
        public_keys = storage.list_keys(DataClassification.PUBLIC)
        assert len(public_keys) == 1
        assert "public1" in public_keys

        confidential_keys = storage.list_keys(DataClassification.CONFIDENTIAL)
        assert len(confidential_keys) == 1
        assert "confidential1" in confidential_keys

    def test_retention_cleanup(self):
        """Test automatic cleanup of expired data"""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        pii_detector = PIIDetector()
        protection_manager = DataProtectionManager(encryption_manager, pii_detector)
        storage = SecureStorage(protection_manager)

        # Store data
        storage.store("test_key", {"data": "test"}, DataClassification.TOP_SECRET)

        # Mock old creation time to simulate expiration
        record = storage.storage["test_key"]
        old_time = datetime.now(UTC) - timedelta(
            days=400
        )  # Older than TOP_SECRET retention (365 days)
        record["created_at"] = old_time.isoformat()

        # Try to retrieve - should auto-delete expired data
        retrieved_data = storage.retrieve("test_key")
        assert retrieved_data is None
        assert "test_key" not in storage.storage

        # Test cleanup_expired method
        storage.store("test_key2", {"data": "test2"}, DataClassification.TOP_SECRET)
        record2 = storage.storage["test_key2"]
        record2["created_at"] = old_time.isoformat()

        cleaned_count = storage.cleanup_expired()
        assert cleaned_count == 1
        assert "test_key2" not in storage.storage

    def test_store_data_encrypts_payload(self):
        """Ensure store_data uses encryption manager and records metadata."""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        storage = SecureStorage(encryption_manager)

        record = storage.store_data(
            data="Highly Confidential Payload",
            record_id="record-1",
            classification=DataClassification.CONFIDENTIAL,
            metadata={"source": "unit-test"},
        )

        assert record.record_id == "record-1"
        assert record.encryption_key_id is not None
        assert record.data != b"Highly Confidential Payload"
        assert record.metadata["source"] == "unit-test"
        encryption_metadata = record.metadata["encryption_metadata"]
        assert isinstance(encryption_metadata["iv"], bytes)
        assert isinstance(encryption_metadata["tag"], bytes)
        assert encryption_metadata["algorithm"] == "AES-256-GCM"

    def test_retrieve_data_decrypts_payload(self):
        """Ensure retrieve_data rebuilds encryption payload for decryption."""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        storage = SecureStorage(encryption_manager)

        storage.store_data(
            data="Secret One-Time Token",
            record_id="record-2",
            classification=DataClassification.RESTRICTED,
        )

        decrypted = storage.retrieve_data("record-2")
        assert decrypted == "Secret One-Time Token"

    def test_retrieve_data_raises_on_decryption_failure(self):
        """Decryption failures must not look like missing records."""
        key_manager = KeyManager()
        encryption_manager = EncryptionManager(key_manager)
        storage = SecureStorage(encryption_manager)

        record = storage.store_data(
            data="Secret One-Time Token",
            record_id="record-3",
            classification=DataClassification.RESTRICTED,
        )
        record.data = b"tampered-ciphertext"

        with pytest.raises(SecurityError, match="Decryption failed for record-3"):
            storage.retrieve_data("record-3")


class TestEncryptionFailsClosedWithoutCrypto:
    """Encryption must fail closed when ``cryptography`` is unavailable.

    Previously the encrypt()/decrypt() methods had a TRAIGENT_MOCK_LLM-gated
    fallback that returned ``b"mock_" + plaintext`` (encrypt) and stripped
    that prefix on decrypt — which is not encryption at all and silently
    leaked plaintext-as-ciphertext if the env var was set in production.
    The fallback is now removed entirely; both methods raise RuntimeError
    when crypto is not available, regardless of any env var.
    """

    def test_encrypt_raises_without_crypto(self):
        """encrypt() must raise when cryptography is unavailable, no env override."""
        key_manager = KeyManager()
        em = EncryptionManager(key_manager)
        em.crypto_available = False
        with pytest.raises(RuntimeError, match="requires the 'cryptography' package"):
            em.encrypt("sensitive data")

    def test_decrypt_raises_without_crypto(self):
        """decrypt() must raise when cryptography is unavailable, no env override."""
        key_manager = KeyManager()
        em = EncryptionManager(key_manager)
        em.crypto_available = False
        key_id = key_manager.generate_key("AES-256")
        encrypted = {
            "ciphertext": b"mock_test",
            "iv": os.urandom(12),
            "tag": os.urandom(16),
            "key_id": key_id,
        }
        with pytest.raises(RuntimeError, match="requires the 'cryptography' package"):
            em.decrypt(encrypted)

    def test_encrypt_ignores_traigent_mock_llm(self):
        """Setting TRAIGENT_MOCK_LLM=true must NOT enable mock encryption."""
        import unittest.mock

        key_manager = KeyManager()
        with unittest.mock.patch.dict(
            os.environ, {"TRAIGENT_MOCK_LLM": "true"}, clear=False
        ):
            em = EncryptionManager(key_manager)
            em.crypto_available = False
            with pytest.raises(
                RuntimeError, match="requires the 'cryptography' package"
            ):
                em.encrypt("sensitive data")

    def test_decrypt_ignores_traigent_mock_llm(self):
        """Setting TRAIGENT_MOCK_LLM=true must NOT enable mock decryption."""
        import unittest.mock

        key_manager = KeyManager()
        with unittest.mock.patch.dict(
            os.environ, {"TRAIGENT_MOCK_LLM": "true"}, clear=False
        ):
            em = EncryptionManager(key_manager)
            em.crypto_available = False
            key_id = key_manager.generate_key("AES-256")
            encrypted = {
                "ciphertext": b"mock_test",
                "iv": os.urandom(12),
                "tag": os.urandom(16),
                "key_id": key_id,
            }
            with pytest.raises(
                RuntimeError, match="requires the 'cryptography' package"
            ):
                em.decrypt(encrypted)


def test_empty_env_key_treated_as_unset(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", "")
    out = PIIDetector().pseudonymize_text("ssn 123-45-6789")
    assert "[SSN_" in out


def test_cache_not_stale_after_env_key_change(monkeypatch):
    detector = PIIDetector()
    text = "ssn 123-45-6789"
    monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", _KEY_A.decode())
    first = detector.pseudonymize_text(text)
    monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", _KEY_B.decode())
    second = detector.pseudonymize_text(text)
    assert first != second
    assert second == PIIDetector(pseudonym_key=_KEY_B.decode()).pseudonymize_text(text)


def test_pii_detector_explicit_key_beats_env_key(monkeypatch):
    text = "ssn 123-45-6789"
    monkeypatch.delenv("TRAIGENT_PSEUDONYM_KEY", raising=False)
    only_b = PIIDetector(pseudonym_key=_KEY_B).pseudonymize_text(text)
    only_a = PIIDetector(pseudonym_key=_KEY_A).pseudonymize_text(text)
    monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", _KEY_A.decode())
    out = PIIDetector(pseudonym_key=_KEY_B).pseudonymize_text(text)
    assert out == only_b
    assert out != only_a


_LONE_SURROGATE = "\ud800" * 40
_AUDIT_SECRET = "StrongAuditSecretKey123!@#ABC4567890"  # pragma: allowlist secret


def test_validate_key_non_utf8_str_raises_without_key_bytes():
    from traigent.security.fingerprint import validate_key

    with pytest.raises(ValueError, match="must be valid UTF-8 text") as ei:
        validate_key(_LONE_SURROGATE, "pseudonym_key")
    assert "ud800" not in str(ei.value).lower() and "\ud800" not in str(ei.value)
    assert ei.value.__cause__ is None and ei.value.__suppress_context__


def test_validate_key_accepts_exactly_the_minimum_distinct_bytes():
    from traigent.security.fingerprint import MIN_DISTINCT_BYTES, validate_key

    assert MIN_DISTINCT_BYTES == 8
    at_limit = bytes(range(MIN_DISTINCT_BYTES)) * 4  # 32 bytes, 8 distinct
    assert validate_key(at_limit, "pseudonym_key") == at_limit
    below = bytes(range(MIN_DISTINCT_BYTES - 1)) * 5  # 35 bytes, 7 distinct
    with pytest.raises(ValueError, match="distinct byte values"):
        validate_key(below, "pseudonym_key")


def test_pii_detector_non_utf8_str_key_raises_value_error():
    with pytest.raises(ValueError, match="pseudonym_key must be valid UTF-8 text"):
        PIIDetector(pseudonym_key=_LONE_SURROGATE)


def _patch_env_key(monkeypatch, value):
    real_get = os.environ.get

    def fake_get(name, default=None):
        if name == "TRAIGENT_PSEUDONYM_KEY":
            return value
        return real_get(name, default)

    monkeypatch.setattr(os.environ, "get", fake_get)


def test_audit_logger_non_utf8_env_key_raises_value_error(monkeypatch):
    from traigent.security.audit import AuditLogger

    _patch_env_key(monkeypatch, _LONE_SURROGATE)
    with pytest.raises(ValueError, match="must be valid UTF-8 text") as ei:
        AuditLogger(secret_key=_AUDIT_SECRET)
    assert "\ud800" not in str(ei.value)


def test_random_process_key_logged_once_without_key_material(monkeypatch, caplog):
    import logging

    from traigent.security import fingerprint

    monkeypatch.delenv("TRAIGENT_PSEUDONYM_KEY", raising=False)
    monkeypatch.setattr(fingerprint, "_process_key", None)
    with caplog.at_level(logging.INFO):
        fingerprint.resolve_key()
        key = fingerprint.resolve_key()
    msgs = [r for r in caplog.records if "TRAIGENT_PSEUDONYM_KEY" in r.getMessage()]
    assert len(msgs) == 1
    assert msgs[0].levelno == logging.INFO
    assert key.hex() not in msgs[0].getMessage()


def test_pseudonym_cache_no_error_or_foreign_output_under_concurrent_key_change(
    monkeypatch,
):
    """No error and no foreign output under concurrent key flips.

    The post-join assert is a smoke check; freshness is proven by
    ``test_cache_not_stale_after_env_key_change``.
    """
    import threading

    detector = PIIDetector()
    keys = [_KEY_A.decode(), _KEY_B.decode()]
    text = "ssn 123-45-6789"
    expected = {k: PIIDetector(pseudonym_key=k).pseudonymize_text(text) for k in keys}
    stop = threading.Event()
    bad = []
    errors: list[BaseException] = []

    def flipper():
        i = 0
        while not stop.is_set():
            monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", keys[i % 2])
            i += 1

    def worker():
        try:
            for _ in range(300):
                out = detector.pseudonymize_text(text)
                if out not in expected.values():
                    bad.append(out)
        except BaseException as e:  # noqa: BLE001 - surfaced by the assert below
            errors.append(e)

    monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", keys[0])
    flip = threading.Thread(target=flipper)
    workers = [threading.Thread(target=worker) for _ in range(8)]
    flip.start()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    flip.join()
    assert not errors
    assert not bad
    monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", keys[1])
    assert detector.pseudonymize_text(text) == expected[keys[1]]


def test_pseudonym_cache_initialised_in_init():
    assert PIIDetector()._pseudonym_cache[1] == {}


def test_pseudonym_cache_bounded_across_key_rotations(monkeypatch):
    detector = PIIDetector()
    values = [f"{100 + i:03d}-45-6789" for i in range(100)]
    text = " ".join(f"ssn {v}" for v in values)
    for n in range(50):
        key = hashlib.sha256(f"rotation-{n}".encode()).hexdigest()
        monkeypatch.setenv("TRAIGENT_PSEUDONYM_KEY", key)
        out = detector.pseudonymize_text(text)
        cache = detector._pseudonym_cache
        entries = cache[1] if isinstance(cache, tuple) else cache
        assert len(entries) <= 100
    assert out == PIIDetector(pseudonym_key=key).pseudonymize_text(text)
