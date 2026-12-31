"""verify_access_token enforces what authenticate_oidc enforces."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

jwt = pytest.importorskip("jwt")
rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")

from traigent.security.auth.oidc import OIDCAuthProvider  # noqa: E402
from traigent.utils.exceptions import AuthenticationError  # noqa: E402

ISSUER = "https://issuer.example.com"
CLIENT = "client"


@pytest.fixture(scope="module")
def key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def provider(key) -> OIDCAuthProvider:
    p = OIDCAuthProvider(
        {
            "client_id": CLIENT,
            "issuer": ISSUER,
            "jwks_uri": "https://issuer.example.com/jwks.json",
        }
    )
    signing_key = SimpleNamespace(key=key.public_key())
    p.jwks_client = SimpleNamespace(get_signing_key_from_jwt=lambda _t: signing_key)
    return p


def _token(key, **over) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": CLIENT,
        "sub": "u",
        "iat": now - 5,
        "exp": now + 600,
    }
    claims.update(over.get("extra", {}))
    for name in over.get("without", ()):
        claims.pop(name)
    return jwt.encode(claims, key, algorithm="RS256")


def test_valid_access_token_verifies(provider, key):
    claims = provider.verify_access_token(_token(key))
    assert claims["sub"] == "u"


def test_wrong_issuer_rejected(provider, key):
    with pytest.raises(AuthenticationError):
        provider.verify_access_token(_token(key, extra={"iss": "https://evil"}))


@pytest.mark.parametrize("missing", ["exp", "iss", "sub"])
def test_missing_required_claim_rejected(provider, key, missing):
    with pytest.raises(AuthenticationError):
        provider.verify_access_token(_token(key, without=[missing]))


def test_revoked_access_token_rejected(provider, key):
    token = _token(key)
    assert provider.verify_access_token(token)
    provider.revoke_token(token)
    with pytest.raises(AuthenticationError):
        provider.verify_access_token(token)


def test_revocation_survives_ecdsa_signature_malleation():
    """ECDSA (r, s) and (r, n - s) both verify; revocation must not be bypassed."""
    import base64

    from cryptography.hazmat.primitives.asymmetric import ec

    ec_key = ec.generate_private_key(ec.SECP256R1())
    p = OIDCAuthProvider(
        {
            "client_id": CLIENT,
            "issuer": ISSUER,
            "jwks_uri": "https://issuer.example.com/jwks.json",
            "allowed_algorithms": ["ES256"],
        }
    )
    signing_key = SimpleNamespace(key=ec_key.public_key())
    p.jwks_client = SimpleNamespace(get_signing_key_from_jwt=lambda _t: signing_key)
    now = int(time.time())
    token = jwt.encode(
        {
            "iss": ISSUER,
            "aud": CLIENT,
            "sub": "u",
            "iat": now - 5,
            "exp": now + 600,
        },
        ec_key,
        algorithm="ES256",
    )
    signed, sig_b64 = token.rsplit(".", 1)
    raw = base64.urlsafe_b64decode(sig_b64 + "=" * (-len(sig_b64) % 4))
    r = int.from_bytes(raw[:32], "big")
    s = int.from_bytes(raw[32:], "big")
    order = int("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551", 16)
    malleated_sig = r.to_bytes(32, "big") + (order - s).to_bytes(32, "big")
    malleated = (
        signed + "." + base64.urlsafe_b64encode(malleated_sig).rstrip(b"=").decode()
    )
    assert malleated != token

    # Both encodings verify before revocation.
    assert p.verify_access_token(token)
    assert p.verify_access_token(malleated)

    p.revoke_token(token)
    with pytest.raises(AuthenticationError):
        p.verify_access_token(token)
    with pytest.raises(AuthenticationError):
        p.verify_access_token(malleated)
    assert p.authenticate_oidc(token) is None
    assert p.authenticate_oidc(malleated) is None
