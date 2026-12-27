"""Fixtures for tests that run an optimization with a snapshot store."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.unit.snapshot import helpers
from traigent.identity.agent_build import declare_agent_assets, loaded_outside_files
from traigent.snapshot import capture
from traigent.snapshot.backends import LocalDirStore

_REPOSITORY = Path(__file__).resolve().parents[3]


# Package scope: set up before the module fixtures that run an optimization.
@pytest.fixture(autouse=True, scope="package")
def _without_the_test_harness() -> Any:
    """Code of this repository is not code of the agent under test.

    Other test files of the same process leave test modules, scripts and examples
    loaded; the agent projects of these tests are in temporary folders.
    """

    def scan(project_root: Path) -> dict[str, Path]:
        return {
            name: path
            for name, path in loaded_outside_files(project_root).items()
            if not path.is_relative_to(_REPOSITORY)
        }

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capture, "loaded_outside_files", scan)
        yield


@pytest.fixture
def run_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An isolated home and results folder, with costs approved."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "100.0")
    monkeypatch.delenv("TRAIGENT_REQUIRE_CLOUD", raising=False)


@pytest.fixture
def project(tmp_path: Path, request: pytest.FixtureRequest) -> Any:
    """A clean, committed agent project with a lockfile and declared assets."""
    repo = tmp_path / "project"
    repo.mkdir()
    suffix = str(abs(hash(request.node.nodeid)))
    names = (f"run_agent_{suffix}", f"run_scorer_{suffix}")
    (repo / f"{names[0]}.py").write_text(helpers.AGENT, encoding="utf-8")
    (repo / f"{names[1]}.py").write_text(helpers.SCORER, encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", ".")
    helpers.git(repo, "commit", "-q", "-m", "init")
    agent_module, scorer_module = (helpers.load_module(repo, name) for name in names)
    declare_agent_assets(
        agent_module.run, prompts={"system": "be brief"}, tool_definitions={}
    )
    yield Mock(
        repo=repo,
        module=agent_module,
        agent=agent_module.run,
        scorer=scorer_module.scorer,
        agent_file=repo / f"{names[0]}.py",
        scorer_file=repo / f"{names[1]}.py",
    )
    for name in names:
        sys.modules.pop(name, None)


@pytest.fixture
def store(tmp_path: Path) -> LocalDirStore:
    return LocalDirStore(tmp_path / "store")
