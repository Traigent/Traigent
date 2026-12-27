"""Uncommitted project files are stored by default, and can be left out."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

import traigent
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import AGENT as _AGENT
from tests.unit.snapshot.helpers import load_module as _load
from tests.unit.snapshot.test_run_capture import _build, _dataset, _run
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot import build_execution_snapshot, load_snapshot
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.run_capture import snapshot_status

pytestmark = pytest.mark.usefixtures("run_env")

_UNTRACKED = "UNTRACKED_FILES_NOT_CAPTURED"
_UNCOMMITTED = "UNCOMMITTED_CODE_NOT_CAPTURED"
_MARKERS = ("MARK-UNTRACKED-41", "MARK-EDITED-42", "MARK-AGENT-43", "MARK-DEFAULT-44")


@pytest.fixture
def changed(project: Any) -> Any:
    """A loaded untracked helper, a loaded edited helper and an edited agent."""
    suffix = project.agent_file.stem
    tracked = project.repo / f"tracked_{suffix}.py"
    tracked.write_text("VALUE = 1\n", encoding="utf-8")
    helpers.git(project.repo, "add", tracked.name)
    helpers.git(project.repo, "commit", "-q", "-m", "helper")
    tracked.write_text(f"VALUE = '{_MARKERS[1]}'\n", encoding="utf-8")
    untracked = project.repo / f"untracked_{suffix}.py"
    untracked.write_text(f"VALUE = '{_MARKERS[0]}'\n", encoding="utf-8")
    project.agent_file.write_text(
        _AGENT.replace(
            "def run(text):",
            f'def run(text, note="{_MARKERS[3]}"):\n    # {_MARKERS[2]}',
        ),
        encoding="utf-8",
    )
    module = _load(project.repo, project.agent_file.stem)
    declare_agent_assets(module.run, prompts={}, tool_definitions={})
    for path in (tracked, untracked):
        _load(project.repo, path.stem)
    project.agent = module.run
    project.untracked = untracked
    yield project
    for path in (tracked, untracked):
        sys.modules.pop(path.stem, None)


def _optimize(project: Any, store: Any, **execution: Any) -> Any:
    return traigent.optimize(
        eval_dataset=_dataset(),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=project.scorer,
        execution={"offline": True, "snapshot_store": store, **execution},
    )(project.agent)


def _everything(root: Path) -> bytes:
    """Every stored byte and file name."""
    return b"".join(
        path.as_posix().encode() + path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    )


def test_uncommitted_files_are_stored_by_default(
    changed: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _run(_optimize(changed, store))
    stored = _everything(tmp_path / "store")
    assert all(marker.encode() in stored for marker in _MARKERS)
    # Every file the run loaded is stored, so nothing is reported as left out.
    assert result.snapshot_reasons == ()


def test_other_changed_and_untracked_files_are_still_reported(changed: Any) -> None:
    (changed.repo / "notes.txt").write_text("x", encoding="utf-8")
    assert _UNTRACKED in snapshot_status(_build(changed))[1]
    helpers.git(changed.repo, "add", "notes.txt")
    assert _UNCOMMITTED in snapshot_status(_build(changed))[1]


def test_switched_off_no_uncommitted_content_is_stored(
    changed: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _run(_optimize(changed, store, snapshot_uncommitted_files=False))
    stored = _everything(tmp_path / "store")
    assert [marker for marker in _MARKERS if marker.encode() in stored] == []
    assert changed.untracked.name.encode() not in stored
    for reasons in (result.snapshot_start_reasons, result.snapshot_reasons):
        assert {
            _UNTRACKED,
            _UNCOMMITTED,
            "AGENT_SOURCE_UNAVAILABLE",
            "AGENT_STATE_UNAVAILABLE",
            "EVALUATOR_NOT_CAPTURED",
        } <= set(reasons)
    assert "NO_LOCKFILE" not in result.snapshot_reasons
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    # Committed, unchanged files are still stored.
    assert changed.scorer_file.read_bytes() in end.parts.values()
    assert end.parts["environment/lock/uv.lock"]


@pytest.mark.parametrize(
    ("change", "code", "other"),
    [("untracked", _UNTRACKED, _UNCOMMITTED), ("edited", _UNCOMMITTED, _UNTRACKED)],
)
def test_switched_off_each_kind_has_its_own_code(
    project: Any, change: str, code: str, other: str
) -> None:
    name = f"helper_{change}_{project.agent_file.stem}"
    path = project.repo / f"{name}.py"
    path.write_text("VALUE = 1\n", encoding="utf-8")
    if change == "edited":
        helpers.git(project.repo, "add", path.name)
        helpers.git(project.repo, "commit", "-q", "-m", "helper")
        path.write_text("VALUE = 2\n", encoding="utf-8")
    _load(project.repo, name)
    try:
        reasons = snapshot_status(_build(project, capture_uncommitted_files=False))[1]
    finally:
        sys.modules.pop(name, None)
    assert code in reasons and other not in reasons
    assert "AGENT_SOURCE_UNAVAILABLE" in reasons


@pytest.mark.parametrize("name", ["uv.lock", "requirements.txt"])
def test_switched_off_the_lockfile_and_metadata_follow_the_rule(
    project: Any, name: str
) -> None:
    marker = "MARK-LOCK-45"
    (project.repo / name).write_text(f"# {marker}\n", encoding="utf-8")
    snapshot = _build(project, capture_uncommitted_files=False)
    assert marker.encode() not in b"".join(snapshot.parts.values())
    reasons = snapshot_status(snapshot)[1]
    assert (_UNCOMMITTED if name == "uv.lock" else _UNTRACKED) in reasons
    assert "NO_LOCKFILE" not in reasons


def test_switched_off_without_git_every_file_is_uncommitted(changed: Any) -> None:
    (changed.repo / ".git").rename(changed.repo.parent / "not-git")
    snapshot = _build(changed, capture_uncommitted_files=False)
    stored = snapshot.manifest_bytes + b"".join(snapshot.parts.values())
    assert [marker for marker in _MARKERS if marker.encode() in stored] == []
    assert b"def scorer" not in stored and b"version = 1" not in stored
    reasons = set(snapshot_status(snapshot)[1])
    assert {_UNCOMMITTED, "GIT_UNAVAILABLE", "AGENT_SOURCE_UNAVAILABLE"} <= reasons


def test_the_diff_cannot_be_combined_with_leaving_uncommitted_files_out() -> None:
    with pytest.raises(ValueError, match="capture_dirty_diff"):
        build_execution_snapshot(
            agent=helpers.sample_agent,
            capture_dirty_diff=True,
            capture_uncommitted_files=False,
        )
