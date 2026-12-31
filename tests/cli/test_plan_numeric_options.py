"""traigent plan rejects non-positive / non-finite numeric options locally."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from traigent.cli.main import cli

_BASE = [
    "plan",
    "--task-description",
    "x",
    "--objective",
    "accuracy",
    "--json",
    "--backend-url",
    "http://127.0.0.1:1",
]


def _args(**over: str) -> list[str]:
    vals = {"--dataset-size": "10", "--max-trials": "5", "--cost-limit": "1.0"}
    vals.update(over)
    out = list(_BASE)
    for k, v in vals.items():
        out += [k, v]
    return out


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--dataset-size", "0"),
        ("--dataset-size", "-3"),
        ("--max-trials", "0"),
        ("--max-trials", "-5"),
        ("--cost-limit", "-1"),
        ("--cost-limit", "0"),
        ("--cost-limit", "nan"),
        ("--cost-limit", "inf"),
    ],
)
def test_plan_rejects_bad_numeric_option_naming_flag(flag: str, value: str) -> None:
    result = CliRunner().invoke(cli, _args(**{flag: value}))
    assert result.exit_code == 2, result.output
    assert flag in result.output


CANARY = "CANARY_ALICE_HAS_DIABETES"
CANARY_NUM = "987654321"


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--dataset-size", CANARY),
        ("--dataset-size", "-" + CANARY_NUM),
        ("--max-trials", CANARY),
        ("--max-trials", "-" + CANARY_NUM),
        ("--cost-limit", CANARY),
        ("--cost-limit", "-" + CANARY_NUM),
        ("--cost-limit", CANARY_NUM + "e999"),
    ],
)
def test_plan_option_error_never_echoes_value(flag: str, value: str) -> None:
    result = CliRunner().invoke(cli, _args(**{flag: value}))
    assert result.exit_code == 2, result.output
    assert flag in result.output
    found = CANARY in result.output or CANARY_NUM in result.output
    assert not found


def _fake_fetch(captured: dict):
    async def fake(**kwargs):
        captured.update(kwargs)
        return {"phase": "p", "plan": {}}

    return fake


@pytest.mark.parametrize(
    ("flag", "value", "key", "expected"),
    [
        ("--dataset-size", "7", "dataset_size", 7),
        ("--max-trials", "3", "max_trials", 3),
        ("--cost-limit", "0.5", "cost_limit_usd", 0.5),
        ("--dataset-size", "1" + "0" * 400, "dataset_size", 10**400),
    ],
)
def test_plan_accepts_valid_numeric_option(
    monkeypatch, flag: str, value: str, key: str, expected: float
) -> None:
    """Valid values pass validation AND reach the backend call, with their type."""
    captured: dict = {}
    monkeypatch.setattr(
        "traigent.cli.plan_command._fetch_optimization_plan", _fake_fetch(captured)
    )
    result = CliRunner().invoke(cli, _args(**{flag: value}))
    assert result.exit_code == 0, result.output
    assert captured[key] == expected
    assert type(captured[key]) is type(expected)


def test_plan_huge_values_rejected_with_fixed_text_not_a_crash() -> None:
    for flag, value in (
        ("--cost-limit", "1" + "0" * 400),  # float overflow -> inf
        ("--cost-limit", "-" + "1" + "0" * 400),
        ("--dataset-size", "-" + "1" + "0" * 400),
    ):
        result = CliRunner().invoke(cli, _args(**{flag: value}))
        assert result.exit_code == 2, result.output
        assert flag in result.output
        assert "0000" not in result.output


@pytest.mark.parametrize("flag", ["--dataset-size", "--max-trials", "--cost-limit"])
def test_plan_option_failure_carries_no_exception_context(flag: str) -> None:
    """The rejected text must not survive in __context__/__cause__ of the usage error."""
    import click

    from traigent.cli.plan_command import _PositiveFiniteFloat, _PositiveInt

    conv = _PositiveFiniteFloat() if flag == "--cost-limit" else _PositiveInt()
    with pytest.raises(click.BadParameter) as ei:
        conv.convert(CANARY, None, None)
    assert ei.value.__context__ is None
    assert ei.value.__cause__ is None
    assert CANARY not in str(ei.value.format_message())
