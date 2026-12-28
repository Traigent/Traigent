"""Code counts as stored only when the file that was loaded is stored."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot import helpers
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot import build_execution_snapshot, capture
from traigent.snapshot.completeness import snapshot_reasons

_HELPER = "VALUE = 'x'\n"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An agent with one helper; ``copy_mod`` outside has the helper's bytes."""
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    (repo / "same_helper.py").write_text(_HELPER, encoding="utf-8")
    (repo / "same_unloaded.py").write_text(_HELPER, encoding="utf-8")
    (repo / "same_agent.py").write_text(
        "import same_helper\n\n\ndef agent(q):\n    return same_helper.VALUE\n",
        encoding="utf-8",
    )
    (outside / "same_copy.py").write_text(_HELPER, encoding="utf-8")
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", ".")
    helpers.git(repo, "commit", "-q", "-m", "init")
    monkeypatch.syspath_prepend(str(outside))
    monkeypatch.syspath_prepend(str(repo))
    yield repo
    for name in ("same_agent", "same_helper", "same_copy"):
        sys.modules.pop(name, None)


def _capture(agent: Any) -> tuple[dict[str, Any], tuple[str, ...]]:
    snapshot = build_execution_snapshot(agent=agent)
    data = snapshot.parts.get(capture.UNSTORED_CODE_PATH)
    unstored = {"modules": {}} if data is None else json.loads(data)
    return unstored["modules"], snapshot_reasons(snapshot.manifest, snapshot.parts)


def test_an_outside_module_with_a_stored_files_bytes_is_reported(
    project: Path,
) -> None:
    import same_agent  # type: ignore[import-not-found]
    import same_copy  # type: ignore[import-not-found]  # noqa: F401

    modules, reasons = _capture(same_agent.agent)
    assert "same_copy" in modules
    assert "AGENT_SOURCE_UNAVAILABLE" in reasons


@pytest.mark.parametrize(
    "name, stored",
    [("same_helper.py", True), ("same_unloaded.py", False), ("a-label", True)],
)
def test_a_declared_helper_that_names_a_file_needs_that_file_stored(
    project: Path, name: str, stored: bool
) -> None:
    import same_agent

    digest = "sha256:" + hashlib.sha256(_HELPER.encode()).hexdigest()
    declare_agent_assets(same_agent.agent, helper_modules={name: digest})
    _, reasons = _capture(same_agent.agent)
    assert ("AGENT_SOURCE_UNAVAILABLE" not in reasons) is stored
