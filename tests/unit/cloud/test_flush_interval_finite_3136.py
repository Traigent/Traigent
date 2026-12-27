"""Non-finite watch intervals are rejected (#3136)."""

import pytest
from click.testing import CliRunner

from traigent.cli.requirements_commands import requirements


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_requirements_watch_rejects_non_finite_interval(tmp_path, bad):
    src = tmp_path / "agent.py"
    src.write_text("def fn():\n    pass\n")
    result = CliRunner().invoke(
        requirements, ["watch", str(src), "-f", "fn", "--interval", bad]
    )
    assert result.exit_code == 2
    assert "--interval" in result.output
    assert not isinstance(result.exception, ValueError)
