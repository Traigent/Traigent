"""Mock-mode output is masked before it is cut and returned."""

from __future__ import annotations

import pytest

from traigent.mcp import tools


def _value() -> str:
    return "-".join(["fixture", "provider", "value"])


def test_environment_credentials_are_masked_before_the_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = _value()
    monkeypatch.setenv("OPENAI_API_KEY", value)
    monkeypatch.setenv("FIXTURE_PASSWORD", value + "-longer")
    # The cut at 4,000 characters lands inside the first copy.
    text = f"{value} {value}-longer " + "x" * (4000 - len(value))

    for payload in tools._optimization_output("mock", text, text):
        assert "fixture" not in payload
        assert "value" not in payload
        assert len(payload) == 4000


def test_key_shapes_are_masked_and_plain_settings_stay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_TOKENS", "123456789")
    key = "".join(["sk", "-", "aB3xQ9mZ7kLp" * 2])
    stdout, _ = tools._optimization_output("mock", f"{key} 123456789", "")
    leaked = key in stdout
    assert not leaked
    assert "123456789" in stdout


def test_a_short_password_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    value = "".join(["q7", "zk", "m"])
    monkeypatch.setenv("FIXTURE_PASSWORD", value)

    stdout, _ = tools._optimization_output("mock", f"login {value} done", "")

    assert value not in stdout


@pytest.mark.parametrize("value", [None, "", "q", "q7", "q7z"])
def test_an_unset_or_tiny_value_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("FIXTURE_PASSWORD", raising=False)
    else:
        monkeypatch.setenv("FIXTURE_PASSWORD", value)
    text = "quiz q7z q7 q done"

    assert tools._optimization_output("mock", text, "")[0] == text
