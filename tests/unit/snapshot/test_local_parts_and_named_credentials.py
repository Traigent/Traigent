"""Stored snapshot parts have no remote depth limit; named credentials are left out."""

from __future__ import annotations

from collections import UserDict
from types import SimpleNamespace

import pytest

from traigent.security.redaction import holds_named_credential
from traigent.snapshot import capture, values
from traigent.snapshot.capture import build_execution_snapshot
from traigent.snapshot.completeness import snapshot_reasons
from traigent.utils.bounded_read import (
    ResponseDepthError,
    loads_json_depth_safe,
    loads_stored_json,
)

_DEPTH = 300


def _nested(depth: int) -> list:
    value: list = [0]
    for _ in range(depth):
        value = [value]
    return value


def _opaque() -> str:
    return "-".join(["fixture", "opaque", "value"])


def test_a_deep_config_space_is_read_back() -> None:
    space = {"knob": [_nested(_DEPTH)]}
    snapshot = build_execution_snapshot(config={"k": 1}, config_space=space)
    assert values.rebuild_config_space(snapshot) == space
    snapshot_reasons(snapshot.manifest, snapshot.parts)


def test_a_deep_dataset_row_is_stored() -> None:
    dataset = [{"input": _nested(_DEPTH), "expected": "a"}]
    snapshot = build_execution_snapshot(dataset=dataset)
    assert capture.DATASET_PATH in snapshot.parts


def test_remote_responses_keep_their_limit() -> None:
    text = "[" * _DEPTH + "]" * _DEPTH
    with pytest.raises(ResponseDepthError):
        loads_json_depth_safe(text)
    assert loads_stored_json(text)


def test_json_too_deep_to_parse_is_a_closed_error() -> None:
    with pytest.raises(ValueError, match="nested too deeply"):
        loads_stored_json("[" * 200_000 + "]" * 200_000)


def test_json_too_deep_to_read_back_is_a_closed_error() -> None:
    data = ('{"knob":' + "[" * 3000 + "]" * 3000 + "}").encode()
    held = SimpleNamespace(parts={capture.CONFIG_SPACE_PATH: data})
    with pytest.raises(ValueError, match="nested too deeply"):
        values.rebuild_config_space(held)


@pytest.mark.parametrize(
    "name",
    ["api_key", "password", "clientSecret", "APIKey", "access_token", "token"]
    + ["auth_token", "AWS_SECRET_ACCESS_KEY", "private_key", "api_key_2"],
)
def test_a_string_under_a_credential_name_is_not_stored(name: str) -> None:
    secret = _opaque()
    trial = SimpleNamespace(
        trial_id="t1", config={name: secret}, status="completed", metrics={}
    )
    snapshot = build_execution_snapshot(
        config={name: secret},
        config_space={name: [secret]},
        settings={"options": {"default_config": {name: secret}}},
        trials=[trial],
    )
    paths = (
        capture.CONFIG_PATH,
        capture.CONFIG_SPACE_PATH,
        capture.SETTINGS_PATH,
        capture.TRIALS_PATH,
    )
    assert not [path for path in paths if path in snapshot.parts]
    assert not any(secret.encode() in data for data in snapshot.parts.values())
    assert "SECRET_DETECTED" in snapshot_reasons(snapshot.manifest, snapshot.parts)


@pytest.mark.parametrize(
    "config",
    [
        {"password": _opaque().encode()},
        {"client": {"client_secret": _opaque()}},
        {"openai_api_key": [_opaque()]},
        {"hosts": [{"passwd": _opaque()}]},
    ],
    ids=["bytes", "nested", "list", "list-of-dicts"],
)
def test_a_nested_named_credential_is_found(config: dict) -> None:
    assert holds_named_credential(config)
    snapshot = build_execution_snapshot(config=config)
    assert capture.CONFIG_PATH not in snapshot.parts


@pytest.mark.parametrize(
    "name",
    ["token_strategy", "token_count_method", "auth_flow", "secret_word"]
    + ["password_policy", "passphrase_style", "cookie_style", "credentials_prompt"]
    + ["authorization_prompt", "api_key_source", "tokens"],
)
def test_a_name_that_only_mentions_a_credential_is_stored(name: str) -> None:
    config = {name: "an-ordinary-setting"}
    snapshot = build_execution_snapshot(config=config, config_space={name: ["a"]})
    assert capture.CONFIG_PATH in snapshot.parts
    assert capture.CONFIG_SPACE_PATH in snapshot.parts


def test_settings_with_credential_like_names_are_stored() -> None:
    config = {
        "stop_token": "</s>",
        "eos_token": "<|endoftext|>",
        "special_tokens": ["<|im_start|>"],
        "token_healing": True,
        "max_tokens": 100,
        "auth_mode": "strict",
        "tokenizer_name": "cl100k_base",
        "tokens": ["a", "b"],
        "api_key": None,
        "password": "",
    }
    snapshot = build_execution_snapshot(config=config, config_space={"k": [1]})
    assert capture.CONFIG_PATH in snapshot.parts


@pytest.mark.parametrize("name", ["password", "api_key"])
def test_settings_given_as_a_mapping_are_checked_as_stored(name: str) -> None:
    snapshot = build_execution_snapshot(settings=UserDict({name: _opaque()}))
    assert capture.SETTINGS_PATH not in snapshot.parts
    assert not any(_opaque().encode() in data for data in snapshot.parts.values())


def test_a_nested_mapping_type_is_not_stored() -> None:
    settings = {"options": UserDict({"password": _opaque()})}
    snapshot = build_execution_snapshot(settings=settings)
    assert capture.SETTINGS_PATH not in snapshot.parts
