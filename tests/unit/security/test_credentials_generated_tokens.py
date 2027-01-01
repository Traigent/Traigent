"""Weak-value detection must not refuse random tokens for words spelled by chance."""

from __future__ import annotations

import base64
import json
import random
import secrets

import pytest

from traigent.security.credentials import (
    _WEAK_CREDENTIAL_PATTERNS,
    CredentialType,
    EnhancedCredentialStore,
    _weak_credential_field,
)
from traigent.utils.exceptions import AuthenticationError

SEED = 20260101
SAMPLES = 40_000


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _url_token(rng: random.Random) -> str:
    """Same format as ``secrets.token_urlsafe(32)``."""
    return _b64(rng.randbytes(32))


def _jwt(rng: random.Random) -> str:
    header = _b64(b'{"alg":"HS256","typ":"JWT"}')
    claims = {"sub": str(rng.randrange(10**9)), "exp": 1_900_000_000}
    return ".".join([header, _b64(json.dumps(claims).encode()), _url_token(rng)])


TOKEN_FORMATS = {
    "url-safe": _url_token,
    "sk-key": lambda rng: "sk_" + _url_token(rng),
    "uk-key": lambda rng: "uk_" + _url_token(rng),
    "tg-key": lambda rng: "tg_" + _b64(rng.randbytes(46))[:61],
    "jwt": _jwt,
}

# Random-looking tokens that happen to spell a pattern in the middle.
CHANCE_BODIES = [
    "q7RkT2mZpLw9" + "xxx" + "Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "Hn3vWq8ZrT1y" + "DeMo" + "Lp6XcB9mKs2JgF7dRa4EuY0",  # pragma: allowlist secret
]

WEAK_VALUES = [
    "xxxxxxxx",
    "xxxxxxxxxxxxxxxx",
    "x" * 43,
    "X" * 20 + "x" * 20,
    "demo-key",
    "demo-key-123",
    "demo-secret1",
    "changeme-example",
    "your-api-key",
    "your-api-key-here",
    "your-very-long-secret-api-key-goes-here",
    "password123",
    "password123password123password123",
    "MyDemoAccountPassword2024ForProd",
    "ThisIsAnExamplePasswordForTheAdmin1",
    "sk_demo" + "0" * 40,
    "sk_" + "x" * 43,
    "ThisIsAnExampleKeyForTheDemoAppV2",
    "DemoAPIKeyForAWSProductionUseOnly2027",  # pragma: allowlist secret
    "ExampleAPIKeyForGCPAndAWSUseOnly2027",  # pragma: allowlist secret
    "key.demo.A1B2C3D4E5F6G7H8I9J0K1L2",  # pragma: allowlist secret
    "demo1a2b3c4d5e6f7g8h9i0j1k2l3m4n5",  # pragma: allowlist secret
    "ReplaceThisXxxWithYourRealKey2024",
    "MYADMINPASSWORDFORPRODUCTION2024x",
    "password123-for-the-production-database",
    "MyAdminPasswordIsNotSoSecret123456789012",  # pragma: allowlist secret
    "SuperSecretAdminPasswordForTheAWSAccount99",
    "Demo1Key2For3Prod4Use5App6Version7Final8",  # pragma: allowlist secret
    "abc12345xyz",
    "my-admin-key",
    "placeholder1",
    "an-example-k",
    "UPPER-ADMIN-1",
    # A separate placeholder word is refused even beside a random-looking part.
    "XxX-q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "YoUr-api-key-A1B2C3D4E5F6G7H8I9J0",  # pragma: allowlist secret
    "key-xxxxx-A1B2C3D4E5F6G7H8I9J0K1L2",  # pragma: allowlist secret
    "sk_live_demo_A1B2C3D4E5F6G7H8I9J0",  # pragma: allowlist secret
    "q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5-demo",  # pragma: allowlist secret
    "demo-q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "xxx_q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "your-q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "sk_admin-q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "XXX-q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    "Demo_q7RkT2mZpLw9Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
    # A longer pattern is refused anywhere, also inside a random-looking value.
    "Zk5pQw2NvR8t" + "12345" + "hLm9CyS4bXj7GdA1fUe6TqW",  # pragma: allowlist secret
    "Mf4sJx9LcP2w" + "AdMiN" + "r7KtB3nVz8HyD5gQa1EoU6i",  # pragma: allowlist secret
    "key-placeholder" + "A1B2C3D4E5F6G7H8I9J0",  # pragma: allowlist secret
    # Masked or padded keys.
    "tg_q7RkT2mZpLw9Vb4NcY8sHd3J" + "x" * 24,  # pragma: allowlist secret
    "q7RkT2mZpLw9" + "X" * 8 + "Vb4NcY8sHd3JfG6aQe1UtK5",  # pragma: allowlist secret
]


@pytest.fixture
def store(tmp_path):
    return EnhancedCredentialStore(
        master_password=secrets.token_urlsafe(32),
        storage_path=tmp_path / "creds",
        use_env_vars=False,
    )


@pytest.mark.parametrize("token_format", sorted(TOKEN_FORMATS))
def test_generated_tokens_are_almost_never_refused(token_format):
    rng = random.Random(SEED)
    make = TOKEN_FORMATS[token_format]
    tokens = [make(rng) for _ in range(SAMPLES)]

    # The run is only meaningful if some tokens spell a pattern by chance.
    assert any(
        pattern in token.lower()
        for token in tokens
        for pattern in _WEAK_CREDENTIAL_PATTERNS
    )
    refused = sum(_weak_credential_field(token) is not None for token in tokens)
    # About 1 in 75,000 still is; matching a pattern anywhere refused 1 in 800.
    assert refused <= 1


@pytest.mark.parametrize("prefix", ["", "sk_", "uk_", "tg_"])
@pytest.mark.parametrize("body", CHANCE_BODIES)
def test_token_spelling_a_pattern_is_stored(store, prefix, body):
    token = prefix + body

    store.set("raw", token, CredentialType.API_KEY)
    store.set("payload", json.dumps({"token": token}), CredentialType.TOKEN)

    assert store.get("raw", check_env=False) == token


@pytest.mark.parametrize("value", WEAK_VALUES)
def test_weak_values_stay_refused(store, value):
    with pytest.raises(AuthenticationError, match="weak or a placeholder"):
        store.set("raw", value, CredentialType.API_KEY)
    with pytest.raises(AuthenticationError, match="weak or a placeholder"):
        store.set("payload", json.dumps({"api_key": value}), CredentialType.TOKEN)
