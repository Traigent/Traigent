"""Hooks init template only advertises read keys; check warns on unknown keys (#2640)."""

# Traceability: CONC-Quality-Reliability REQ-CONFIG-001

from __future__ import annotations

from pathlib import Path

import yaml
from click.testing import CliRunner

from traigent.cli.hooks_commands import hooks
from traigent.core.constants import DEFAULT_MODEL
from traigent.hooks.config import (
    create_default_config,
    find_unknown_config_keys,
    load_hooks_config,
)
from traigent.hooks.validator import AgentInfo, AgentValidator

UNREAD = ["min_accuracy", "max_latency_ms", "max_monthly_budget", "environments"]


def test_init_template_has_no_unread_keys(tmp_path: Path) -> None:
    path = create_default_config(tmp_path / "traigent.yml")
    text = path.read_text(encoding="utf-8")
    for key in UNREAD:
        assert key not in text
    assert "traigent-performance" not in text
    assert "traigent-config-check" not in text
    assert find_unknown_config_keys(yaml.safe_load(text)) == []


def test_init_template_allows_the_default_model(tmp_path: Path) -> None:
    path = create_default_config(tmp_path / "traigent.yml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert DEFAULT_MODEL in data["constraints"]["allowed_models"]


def test_init_template_accepts_an_agent_on_the_default_model(tmp_path: Path) -> None:
    config = load_hooks_config(create_default_config(tmp_path / "traigent.yml"))
    validator = AgentValidator(config)

    def codes(model: str) -> set[str]:
        agent = AgentInfo("f", "f.py", {"model": [model]}, ["accuracy"], [])
        return {i.code for i in validator.validate_agent(agent).issues}

    assert codes(DEFAULT_MODEL) == set()
    assert codes("no-such-model-xyz") == {"MODEL_NOT_ALLOWED", "COST_UNKNOWN"}


def test_unknown_keys_with_did_you_mean() -> None:
    found = dict(
        find_unknown_config_keys(
            {"constrains": {"blocked_model": ["gpt-4o"]}, "validation": {"enabled": 1}}
        )
    )
    assert found == {"constrains": "constraints"}
    nested = dict(
        find_unknown_config_keys({"constraints": {"blocked_model": ["gpt-4o"]}})
    )
    assert nested == {"constraints.blocked_model": "constraints.blocked_models"}
    assert dict(find_unknown_config_keys({"zzz": 1})) == {"zzz": None}


def test_non_mapping_is_not_scanned() -> None:
    assert find_unknown_config_keys(None) == []
    assert find_unknown_config_keys({"constraints": ["x"]}) == []


def test_check_fails_on_unknown_keys_without_value_and_never_says_valid() -> None:
    runner = CliRunner()
    with runner.isolated_filesystem():
        Path("traigent.yml").write_text(
            "constrains:\n  blocked_model: [SECRET-VALUE-123]\n", encoding="utf-8"
        )
        result = runner.invoke(hooks, ["check", "--quick"])
    assert result.exit_code == 1
    assert "Configuration valid" not in result.output
    assert "constrains" in result.output
    assert "constraints" in result.output
    assert "SECRET-VALUE-123" not in result.output


def test_check_exits_zero_when_all_keys_known() -> None:
    runner = CliRunner()
    with runner.isolated_filesystem():
        Path("traigent.yml").write_text(
            "constraints:\n  blocked_models: [x]\n", encoding="utf-8"
        )
        result = runner.invoke(hooks, ["check", "--quick"])
    assert result.exit_code == 0
    assert "Configuration valid" in result.output
