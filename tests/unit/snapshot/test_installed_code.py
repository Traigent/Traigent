"""A function that comes from an installed package brings unstored code."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot import helpers
from traigent.snapshot import EvaluatorInputs, build_execution_snapshot, capture
from traigent.snapshot.completeness import snapshot_reasons

_AGENT = """\
from snapinstalled import helper


def agent(question):
    return helper.VALUE


class Agent:
    def __call__(self, question):
        return helper.VALUE
"""


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A committed project with packages installed in its own virtualenv."""
    repo = tmp_path / "repo"
    site = repo / ".venv" / "lib" / "site-packages"
    package = site / "snapinstalled"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(_AGENT, encoding="utf-8")
    (package / "helper.py").write_text("VALUE = 'x'\n", encoding="utf-8")
    (site / "snapsingle.py").write_text(
        "def scorer(output, expected):\n    return 1.0\n", encoding="utf-8"
    )
    (repo / "snapuser.py").write_text(
        "import snapinstalled\nimport snapsingle\n\n\n"
        "def agent(question):\n    return snapinstalled.agent(question)\n",
        encoding="utf-8",
    )
    # A scorer of this project: one of this repository would bring all of it.
    (repo / "snapscorer.py").write_text(helpers.SCORER, encoding="utf-8")
    (repo / ".gitignore").write_text(".venv\n", encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", ".")
    helpers.git(repo, "commit", "-q", "-m", "init")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.syspath_prepend(str(repo))
    yield repo
    for name in [m for m in sys.modules if m.startswith("snap")]:
        if name.split(".")[0] in (
            "snapinstalled",
            "snapsingle",
            "snapuser",
            "snapscorer",
        ):
            del sys.modules[name]


def _capture(agent: Any, scorer: Any = None) -> tuple[Any, Any]:
    scorer = scorer or importlib.import_module("snapscorer").scorer
    snapshot = build_execution_snapshot(
        agent=agent, evaluator=EvaluatorInputs(scoring_function=scorer)
    )
    data = snapshot.parts.get(capture.UNSTORED_CODE_PATH)
    modules = {} if data is None else json.loads(data)["modules"]
    return set(modules), snapshot_reasons(snapshot.manifest, snapshot.parts)


@pytest.mark.parametrize("kind", ["function", "instance"])
def test_an_installed_agent_reports_its_package(repo: Path, kind: str) -> None:
    package = importlib.import_module("snapinstalled")
    importlib.import_module("snapsingle")
    agent = package.agent if kind == "function" else package.Agent()
    modules, reasons = _capture(agent)
    assert modules == {"snapinstalled", "snapinstalled.helper"}
    assert "AGENT_SOURCE_UNAVAILABLE" in reasons


def test_an_installed_scorer_is_reported(repo: Path) -> None:
    user = importlib.import_module("snapuser")
    single = importlib.import_module("snapsingle")
    modules, reasons = _capture(user.agent, single.scorer)
    assert "EVALUATOR_NOT_CAPTURED" in reasons
    assert "AGENT_SOURCE_UNAVAILABLE" not in reasons
    assert modules == set()


def test_an_ordinary_dependency_is_not_reported(repo: Path) -> None:
    user = importlib.import_module("snapuser")
    modules, reasons = _capture(user.agent)
    assert modules == set()
    assert not {"AGENT_SOURCE_UNAVAILABLE", "EVALUATOR_NOT_CAPTURED"} & set(reasons)
