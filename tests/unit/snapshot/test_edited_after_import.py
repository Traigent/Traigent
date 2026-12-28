"""A source file edited after it was imported is not the code that runs."""

from __future__ import annotations

import importlib
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot import helpers
from traigent.snapshot import EvaluatorInputs, build_execution_snapshot
from traigent.snapshot.completeness import snapshot_reasons

_NAMES = ("late_agent", "late_helper", "late_scorer")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "late_helper.py").write_text("VALUE = 'x'\n", encoding="utf-8")
    (repo / "late_scorer.py").write_text(helpers.SCORER, encoding="utf-8")
    (repo / "late_agent.py").write_text(
        "import late_helper\n\n\ndef agent(q):\n    return late_helper.VALUE\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(repo))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    importlib.invalidate_caches()
    yield repo
    for name in _NAMES:
        sys.modules.pop(name, None)


def _edit(path: Path) -> None:
    path.write_text(path.read_text() + "# edited\n", encoding="utf-8")
    later = time.time() + 5
    os.utime(path, (later, later))


def _reasons() -> set[str]:
    agent = importlib.import_module("late_agent")
    scorer = importlib.import_module("late_scorer")
    snapshot: Any = build_execution_snapshot(
        agent=agent.agent,
        evaluator=EvaluatorInputs(scoring_function=scorer.scorer),
    )
    return set(snapshot_reasons(snapshot.manifest, snapshot.parts))


_CODE_GAPS = {"AGENT_SOURCE_UNAVAILABLE", "EVALUATOR_NOT_CAPTURED"}


def test_files_left_as_imported_are_not_reported(project: Path) -> None:
    assert not _CODE_GAPS & _reasons()


@pytest.mark.parametrize(
    "name, code",
    [
        ("late_helper", "AGENT_SOURCE_UNAVAILABLE"),
        ("late_agent", "AGENT_SOURCE_UNAVAILABLE"),
        ("late_scorer", "EVALUATOR_NOT_CAPTURED"),
    ],
)
def test_a_file_edited_after_import_is_reported(
    project: Path, name: str, code: str
) -> None:
    _reasons()
    _edit(project / f"{name}.py")
    assert code in _reasons()


def test_without_bytecode_a_later_file_is_reported(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    _reasons()
    _edit(project / "late_helper.py")
    assert "AGENT_SOURCE_UNAVAILABLE" in _reasons()


def test_a_module_imported_again_after_the_edit_is_not_reported(
    project: Path,
) -> None:
    _reasons()
    _edit(project / "late_helper.py")
    importlib.reload(sys.modules["late_helper"])
    assert "AGENT_SOURCE_UNAVAILABLE" not in _reasons()
