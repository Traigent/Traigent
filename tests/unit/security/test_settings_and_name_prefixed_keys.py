"""Settings stay as written; named credentials and keys are masked."""

from __future__ import annotations

import pytest

from traigent.security.redaction import redact_credential_text, redact_sensitive_text
from traigent.utils.optimization_logger import _masking_changed, sanitize_for_logging


def _join(*pieces: str) -> str:
    return "".join(pieces)


@pytest.mark.parametrize(
    "config",
    [
        {"model": "together_ai/meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo"},
        {"stop_token": "</s>"},
        {"auth_mode": "strict"},
        {"tokens": ["a"]},
        {"model": "together_ai/mistralai/Mixtral-8x22B-Instruct-v0.1"},
        {"model": "together_ai/mistralai/Mixtral-8x7B-Instruct-v0.1"},
    ],
    ids=["model-id", "stop-token", "auth-mode", "tokens", "8x22B", "8x7B"],
)
def test_a_setting_is_stored_as_written(config: dict) -> None:
    assert sanitize_for_logging(config) == config
    assert not _masking_changed(config)


def _real_credentials() -> list[dict]:
    opaque = _join("opaque", "Value", "99")
    return [
        {"password": opaque},
        {"password": opaque.encode()},
        {"api_key": bytearray(opaque.encode())},
        {"tokens": [opaque]},
        {"session_token": opaque},
        {"stop_token": _join("sk", "-", "aB3xQ9mZ7kLp" * 2)},
        {"note": _join("Authorization", ": Basic ", opaque)},
        {"note": _join("Authorization", ": ", opaque)},
        {"blob": _join("wJalrXUtnFEMI/K7MDENG/", "bPxRfiCY", "EXAMPLEKEY")},
    ]


@pytest.mark.parametrize("index", range(len(_real_credentials())))
def test_a_credential_is_still_masked(index: int) -> None:
    config = _real_credentials()[index]
    stored = str(sanitize_for_logging(config))
    leaked = _join("opaque", "Value") in stored or "EXAMPLEKEY" in stored
    leaked = leaked or "aB3xQ9mZ7kLp" in stored
    assert not leaked, f"case {index} survived"
    assert _masking_changed(config)


def _prefixed_keys() -> list[str]:
    letters = _join("QwErTy", "UiOpAs")
    return [
        _join("sk", "_", "abcdefgh" * 2),
        _join("pk", "-", letters),
        _join("api", "-", letters),
        _join("ak", "-", "-".join(["a1b2", "c3d4", "e5f6"])),
        _join("ak", "-", "-".join(["a1b2", "c3d4"]), "-e5"),
    ]


@pytest.mark.parametrize("index", range(len(_prefixed_keys())))
def test_a_key_of_key_like_length_is_masked(index: int) -> None:
    key = _prefixed_keys()[index]
    for redact in (redact_sensitive_text, redact_credential_text):
        leaked = key in redact(f"call failed for {key} today")
        assert not leaked, f"key {index} survived"


@pytest.mark.parametrize(
    "name", ["api-documentation", "pk-index", "api-authentication", "sk_only-plain"]
)
def test_an_ordinary_word_stays_readable(name: str) -> None:
    assert redact_sensitive_text(f"see {name} now") == f"see {name} now"
