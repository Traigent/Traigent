"""Committed files that are not stored: recorded, named and compared."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import traigent
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import WRITE
from tests.unit.snapshot.test_run_links import _Backend
from traigent.cli.main import cli
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot import build_execution_snapshot, capture, publish_snapshot
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import CheckoutError, checkout_snapshot
from traigent.snapshot.completeness import snapshot_reasons
from traigent.snapshot.manifest import (
    ExecutionSnapshot,
    canonical_manifest_bytes,
    digest_of,
)

#: A file name that must show up only where it belongs.
_NAME = "PROMPTCANARY.txt"
_LIST = "committed_files_not_stored"


def _commit(repo: Path, message: str, *names: str) -> str:
    # By name: importing the agent writes bytecode that must not be committed.
    helpers.git(repo, "add", *names)
    helpers.git(repo, "commit", "-q", "-m", message)
    return helpers.git(repo, "rev-parse", "HEAD").strip()


def _init(repo: Path) -> None:
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")


@pytest.fixture
def project(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Any]:
    """A committed agent that reads a committed text file."""
    repo = tmp_path / "repo"
    repo.mkdir()
    name = f"textagent_{abs(hash(request.node.nodeid))}"
    (repo / f"{name}.py").write_text(
        "from traigent.api.functions import with_usage\n\n\n"
        "def run(text):\n    return with_usage('YES', total_cost=0.0)\n",
        encoding="utf-8",
    )
    (repo / _NAME).write_text("be brief\n", encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _init(repo)
    _commit(repo, "init", f"{name}.py", _NAME, "uv.lock")
    module = helpers.load_module(repo, name)

    class Project:
        root = repo
        agent = staticmethod(module.run)

    yield Project
    sys.modules.pop(name, None)


def _snapshot(project: Any) -> ExecutionSnapshot:
    return build_execution_snapshot(agent=project.agent)


def _git_part(snapshot: ExecutionSnapshot) -> dict[str, Any]:
    return json.loads(snapshot.parts[capture.GIT_PATH])


def _reasons(snapshot: ExecutionSnapshot) -> set[str]:
    return set(snapshot_reasons(snapshot.manifest, snapshot.parts))


def _publish(tmp_path: Path, snapshot: ExecutionSnapshot) -> str:
    store = LocalDirStore(tmp_path / "store")
    return publish_snapshot(store, snapshot, **WRITE).manifest_digest


def _cli(tmp_path: Path, *args: str) -> Any:
    store = LocalDirStore(tmp_path / "store").locator()
    return CliRunner().invoke(cli, [*args, "--store", store])


_GIT_CODES = {
    "UNCOMMITTED_CODE_NOT_CAPTURED",
    "UNTRACKED_FILES_NOT_CAPTURED",
    "GIT_UNAVAILABLE",
}


def test_the_git_part_names_the_committed_files_not_stored(project: Any) -> None:
    snapshot = _snapshot(project)
    blob = helpers.git(project.root, "rev-parse", f"HEAD:{_NAME}").strip()
    assert _git_part(snapshot)[_LIST] == {"count": 1, "files": [[_NAME, blob]]}
    assert not _GIT_CODES & _reasons(snapshot)


@pytest.mark.parametrize("staged", [False, True])
def test_a_changed_committed_file_makes_the_snapshot_partial(
    project: Any, staged: bool
) -> None:
    (project.root / _NAME).write_text("be long\n", encoding="utf-8")
    if staged:
        helpers.git(project.root, "add", _NAME)
    assert "UNCOMMITTED_CODE_NOT_CAPTURED" in _reasons(_snapshot(project))


def test_an_untracked_file_makes_the_snapshot_partial(project: Any) -> None:
    (project.root / "new.txt").write_text("x\n", encoding="utf-8")
    assert "UNTRACKED_FILES_NOT_CAPTURED" in _reasons(_snapshot(project))


@pytest.mark.parametrize("committed", [False, True])
def test_without_a_commit_the_snapshot_is_partial(
    tmp_path: Path, committed: bool
) -> None:
    # No git project at all, and one with nothing committed.
    repo = tmp_path / "bare"
    repo.mkdir()
    if committed:
        _init(repo)
    (repo / "nogit_agent.py").write_text(helpers.AGENT, encoding="utf-8")
    module = helpers.load_module(repo, "nogit_agent")
    try:
        snapshot = build_execution_snapshot(agent=module.run)
    finally:
        sys.modules.pop("nogit_agent", None)
    assert "GIT_UNAVAILABLE" in _reasons(snapshot)


def test_checkout_and_readme_name_the_files_and_the_commit(
    tmp_path: Path, project: Any
) -> None:
    commit = helpers.git(project.root, "rev-parse", "HEAD").strip()
    snapshot_id = _publish(tmp_path, _snapshot(project))
    out = tmp_path / "out"
    said = _cli(tmp_path, "checkout", snapshot_id, "--to", str(out)).output
    readme = (out / "README.md").read_text(encoding="utf-8")
    for text in (said, readme):
        assert "1 committed file" in text
        assert commit in text
        assert _NAME in text
        assert "squashed or never-pushed" in text


def test_checkout_caps_the_printed_list_and_the_readme_holds_it_all(
    tmp_path: Path, project: Any
) -> None:
    names = [f"data_{n:02}.txt" for n in range(30)]
    for name in names:
        (project.root / name).write_text(name, encoding="utf-8")
    _commit(project.root, "data", *names)
    snapshot_id = _publish(tmp_path, _snapshot(project))
    out = tmp_path / "out"
    said = _cli(tmp_path, "checkout", snapshot_id, "--to", str(out)).output
    assert "31 committed file" in said
    assert "data_29.txt" not in said
    assert "11 more" in said
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert all(name in readme for name in names)


def test_a_long_list_is_cut_and_says_so(
    tmp_path: Path, project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capture, "MAX_LISTED_COMMITTED_FILES", 1)
    (project.root / "second.txt").write_text("x\n", encoding="utf-8")
    _commit(project.root, "second", "second.txt")
    held = _git_part(_snapshot(project))[_LIST]
    assert held["count"] == 2
    assert len(held["files"]) == 1
    snapshot_id = _publish(tmp_path, _snapshot(project))
    out = tmp_path / "out"
    said = _cli(tmp_path, "checkout", snapshot_id, "--to", str(out)).output
    assert "2 committed file" in said
    assert "list is cut" in said
    assert "list is cut" in (out / "README.md").read_text(encoding="utf-8")


def _diff(tmp_path: Path, first: ExecutionSnapshot, second: ExecutionSnapshot) -> Any:
    return _cli(
        tmp_path,
        "snapshot-diff",
        _publish(tmp_path, first),
        _publish(tmp_path, second),
    )


def _other_commit(project: Any, name: str, text: str) -> None:
    (project.root / name).write_text(text, encoding="utf-8")
    _commit(project.root, "more", name)


def _without_list(snapshot: ExecutionSnapshot) -> ExecutionSnapshot:
    """As a snapshot taken before the list was recorded."""
    git = _git_part(snapshot)
    del git[_LIST]
    data = json.dumps(git).encode()
    manifest = dict(snapshot.manifest)
    manifest["parts"][capture.GIT_PATH].update(sha256=digest_of(data), size=len(data))
    return ExecutionSnapshot(
        canonical_manifest_bytes(manifest),
        {**snapshot.parts, capture.GIT_PATH: data},
    )


def test_diff_names_a_committed_file_that_differs(tmp_path: Path, project: Any) -> None:
    first = _snapshot(project)
    _other_commit(project, _NAME, "be long\n")
    found = _diff(tmp_path, first, _snapshot(project))
    assert found.exit_code == 1, found.output
    assert "committed files: differs" in found.output
    assert _NAME in found.output


def test_diff_finds_no_difference_in_the_same_files(
    tmp_path: Path, project: Any, run_env: None
) -> None:
    # A scorer of this project: one of this repository would bring all of it.
    (project.root / "text_scorer.py").write_text(helpers.SCORER, encoding="utf-8")
    _commit(project.root, "scorer", "text_scorer.py")
    scorer = helpers.load_module(project.root, "text_scorer").scorer
    declare_agent_assets(project.agent, prompts={}, tool_definitions={})
    store = LocalDirStore(tmp_path / "store")
    first = _optimize(project.agent, store, scorer).snapshot_ref.manifest_digest
    helpers.git(project.root, "commit", "-q", "--allow-empty", "-m", "empty")
    second = _optimize(project.agent, store, scorer).snapshot_ref.manifest_digest
    sys.modules.pop("text_scorer", None)
    found = _cli(tmp_path, "snapshot-diff", first, second)
    assert found.exit_code == 0, found.output
    assert "committed files: same" in found.output


@pytest.mark.parametrize("case", ["no list", "cut list", "one without git"])
def test_diff_cannot_tell_when_it_cannot_see_the_files(
    tmp_path: Path, project: Any, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    if case == "cut list":
        monkeypatch.setattr(capture, "MAX_LISTED_COMMITTED_FILES", 0)
    first = _snapshot(project)
    helpers.git(project.root, "commit", "-q", "--allow-empty", "-m", "empty")
    second = _snapshot(project)
    if case == "no list":
        first = _without_list(first)
    if case == "one without git":
        second = build_execution_snapshot(
            agent=project.agent, capture_git_metadata=False
        )
    found = _diff(tmp_path, first, second)
    assert found.exit_code == 3, found.output
    assert "committed files: cannot tell" in found.output


def _optimize(agent: Any, store: LocalDirStore, scorer: Any = None) -> Any:
    return traigent.optimize(
        eval_dataset=Dataset(
            [EvaluationExample({"text": "question"}, "YES")], name="committed"
        ),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=scorer or helpers.scorer,
        execution={"snapshot_store": store},
    )(agent).optimize_sync(algorithm="grid", max_trials=2, random_seed=7)


def test_the_list_is_not_sent_to_the_server(
    tmp_path: Path, project: Any, monkeypatch: pytest.MonkeyPatch, run_env: None
) -> None:
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE", raising=False)
    monkeypatch.chdir(tmp_path)
    backend = _Backend(monkeypatch)
    result = _optimize(project.agent, LocalDirStore(tmp_path / "store"))
    assert result.snapshot_ref is not None
    assert len(backend.bodies) == 2
    sent = "".join(url + json.dumps(body) for url, body, _ in backend.requests)
    assert "PROMPTCANARY" not in sent
    assert _LIST not in sent
    for body in backend.bodies:
        assert set(body) == {"phase", "snapshot_id", "status", "reasons"}


def test_the_list_is_in_no_log_line_and_no_error(
    tmp_path: Path,
    project: Any,
    run_env: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    store = LocalDirStore(tmp_path / "store")
    result = _optimize(project.agent, store)
    snapshot_id = result.snapshot_ref.manifest_digest
    restored = checkout_snapshot(snapshot_id, store=store.locator(), to=tmp_path / "a")
    _cli(tmp_path, "checkout", snapshot_id, "--to", str(tmp_path / "b"))
    _cli(
        tmp_path,
        "snapshot-diff",
        result.snapshot_start_ref.manifest_digest,
        snapshot_id,
    )
    errors = []
    for extra in ({"max_parts": 1}, {"max_total_bytes": 1}):
        with pytest.raises(CheckoutError) as caught:
            checkout_snapshot(
                snapshot_id, store=store.locator(), to=tmp_path / "c", **extra
            )
        errors.append(str(caught.value))
    logged = caplog.text + "".join(r.getMessage() for r in caplog.records)
    assert "PROMPTCANARY" not in logged + "".join(errors)
    assert "PROMPTCANARY" not in repr(restored)
    assert "PROMPTCANARY" in (tmp_path / "a" / "README.md").read_text("utf-8")


def test_a_file_name_that_holds_a_key_is_not_listed(project: Any) -> None:
    key = "sk-proj-" + "a1B2" * 12  # pragma: allowlist secret
    _other_commit(project, f"{key}.txt", "x\n")
    snapshot = _snapshot(project)
    held = _git_part(snapshot)[_LIST]
    assert held["count"] == 2
    assert [name for name, _ in held["files"]] == [_NAME]
