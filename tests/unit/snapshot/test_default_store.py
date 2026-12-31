"""The default snapshot store: on unless turned off, private, never in the way."""

from __future__ import annotations

import asyncio
import copy
import errno
import json
import logging
import os
import signal
import socket
import stat
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import traigent
from tests._git_isolation import scrubbed_git_env
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import WRITE
from tests.unit.snapshot.test_run_links import _Backend
from traigent.api.decorators import ExecutionOptions
from traigent.api.functions import with_usage
from traigent.cli.main import cli
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.snapshot import (
    CreateResult,
    SnapshotErrorCode,
    SnapshotStoreError,
    capture,
    load_snapshot,
    lookup_run,
    run_capture,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.backends import local as local_backend
from traigent.utils import snapshot_default

_ROW = "DEFAULTSTORE question"


@pytest.fixture(autouse=True)
def _on(run_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The default on, against the temporary folders of ``run_env``."""
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", "on")
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    monkeypatch.setattr(run_capture, "_announced", False)
    monkeypatch.setattr(snapshot_default, "_warned", False)
    monkeypatch.setattr(snapshot_default, "_announced_content_off", False)
    monkeypatch.delenv("TRAIGENT_LOG_EXAMPLE_CONTENT", raising=False)
    monkeypatch.chdir(tmp_path)

    def _no_socket(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("real network access")

    monkeypatch.setattr(socket.socket, "connect", _no_socket)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path / "results" / "execution-snapshots"


def _agent(text: str) -> Any:
    return with_usage("YES", total_cost=0.0)


def _optimized(agent: Any = _agent, **execution: Any) -> Any:
    return traigent.optimize(
        eval_dataset=Dataset(
            [EvaluationExample({"text": _ROW}, "YES")], name="default"
        ),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=lambda prediction, expected: float(prediction == expected),
        execution={"offline": True, **execution},
    )(agent)


def _run(**execution: Any) -> Any:
    return _optimized(**execution).optimize_sync(
        algorithm="grid", max_trials=2, random_seed=7
    )


def _succeeded(result: Any) -> None:
    assert [str(trial.status) for trial in result.trials] == ["completed"] * 2


def _warnings(caplog: pytest.LogCaptureFixture, text: str) -> int:
    return sum(
        record.levelno == logging.WARNING and text in record.getMessage()
        for record in caplog.records
    )


# ---- on by default


def test_a_run_with_nothing_configured_is_stored(folder: Path) -> None:
    result = _run()
    _succeeded(result)
    assert result.snapshot_status in ("complete", "partial")
    store = LocalDirStore(folder)
    found = lookup_run(store, result.optimization_id)
    assert found.end is not None
    assert found.end.snapshot_id == result.snapshot_ref.manifest_digest
    assert result.snapshot_ref.locator == store.locator()


def test_the_folder_follows_the_functions_local_storage_path(tmp_path: Path) -> None:
    result = _run(local_storage_path=str(tmp_path / "own"))
    assert (
        result.snapshot_ref.locator
        == f"file://{tmp_path / 'own' / 'execution-snapshots'}"
    )


def test_the_folder_is_under_home_without_a_results_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("TRAIGENT_RESULTS_FOLDER")
    result = _run()
    home = tmp_path / "home" / ".traigent" / "execution-snapshots"
    assert result.snapshot_ref.locator == f"file://{home}"


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_the_folder_and_everything_in_it_is_private(folder: Path) -> None:
    previous = os.umask(0o002)
    try:
        _run()
    finally:
        os.umask(previous)
    paths = [folder, *folder.rglob("*")]
    assert any(path.name == "blobs" for path in paths)
    for path in paths:
        expected = 0o700 if path.is_dir() else 0o600
        assert stat.S_IMODE(path.stat().st_mode) == expected, path.name


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_wider_default_folder_is_narrowed(folder: Path) -> None:
    folder.mkdir(parents=True)
    folder.chmod(0o755)
    assert _run().snapshot_ref is not None
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_folder_of_another_user_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    folder.mkdir(parents=True)
    folder.chmod(0o755)
    owner = folder.stat().st_uid
    monkeypatch.setattr(os, "geteuid", lambda: owner + 1)
    run_capture._make_private(folder)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o755


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_given_store_keeps_its_permissions(tmp_path: Path) -> None:
    given = tmp_path / "given"
    given.mkdir()
    given.chmod(0o755)
    assert _run(snapshot_store=LocalDirStore(given)).snapshot_ref is not None
    assert stat.S_IMODE(given.stat().st_mode) == 0o755


def test_windows_flushes_no_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _refused(*_args: Any) -> Any:
        raise PermissionError("Windows cannot open a directory")

    # Only the module's view of ``os``: pathlib must stay what this system is.
    windows = SimpleNamespace(name="nt", open=_refused)
    monkeypatch.setattr(local_backend, "os", windows)
    local_backend._fsync_dir(tmp_path)


def test_one_info_line_says_where_and_how_to_turn_it_off(
    folder: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.INFO, logger=run_capture.__name__)
    _run()
    _run()
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == run_capture.__name__ and record.levelno == logging.INFO
    ]
    assert len(lines) == 1
    assert str(folder) not in lines[0]
    assert "execution-snapshots" in lines[0]
    assert "TRAIGENT_SNAPSHOTS=off" in lines[0]
    assert "snapshot_store=False" in lines[0]
    assert str(folder) not in capsys.readouterr().out


@pytest.mark.backend_online
def test_a_connected_run_sends_the_link_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _Backend(monkeypatch)
    result = _optimized(offline=False).optimize_sync(algorithm="grid", max_trials=2)
    assert [body["phase"] for body in backend.bodies] == ["start", "end"]
    assert set(backend.bodies[1]) == {"phase", "snapshot_id", "status", "reasons"}
    assert result.snapshot_end_link_status == "recorded"


# ---- off


@pytest.mark.parametrize("value", ["off", "0", "false", "no", "OFF", "False", " No "])
def test_the_environment_turns_the_default_off(
    monkeypatch: pytest.MonkeyPatch, folder: Path, value: str
) -> None:
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", value)
    result = _run()
    _succeeded(result)
    assert result.snapshot_status is None and result.snapshot_ref is None
    assert not folder.exists()


@pytest.mark.parametrize("value", ["", "on", "1", "TRUE", "yes"])
def test_these_values_leave_the_default_on(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", value)
    assert _run().snapshot_ref is not None


def test_an_unrecognised_value_is_off_and_warned_once(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", "of-SECRETVALUE")
    for _ in range(2):
        result = _run()
        _succeeded(result)
        assert result.snapshot_status is None
    assert not folder.exists()
    assert _warnings(caplog, "unrecognised value") == 1
    assert "SECRETVALUE" not in caplog.text


def test_false_turns_one_function_off(folder: Path) -> None:
    result = _run(snapshot_store=False)
    _succeeded(result)
    assert result.snapshot_status is None
    assert not folder.exists()


@pytest.mark.parametrize("value", ["off", "nonsense", "on"])
def test_a_given_store_is_used_whatever_the_variable_says(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folder: Path, value: str
) -> None:
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", value)
    store = LocalDirStore(tmp_path / "given")
    result = _run(snapshot_store=store)
    assert result.snapshot_ref.locator == store.locator()
    assert not folder.exists()
    assert not (tmp_path / "given" / ".gitignore").exists()


def test_true_is_not_a_store() -> None:
    with pytest.raises(ValueError, match="snapshot_store must be a SnapshotStore"):
        ExecutionOptions(snapshot_store=True)


@pytest.mark.parametrize("store", [None, False])
def test_certificate_mode_still_needs_a_given_store(store: Any) -> None:
    with pytest.raises(ValueError, match="requires snapshot_store"):
        ExecutionOptions(snapshot_store=store, snapshot_certificate=True)


_OFF_SCRIPT = """
import sys
import traigent
from traigent.evaluators.base import Dataset, EvaluationExample

def agent(text):
    return text

result = traigent.optimize(
    eval_dataset=Dataset([EvaluationExample({"text": "a"}, "a")], name="off"),
    objectives=["accuracy"],
    configuration_space={"temperature": [0.1]},
    scoring_function=lambda prediction, expected: 1.0,
    execution={"offline": True, **({"snapshot_store": False} if sys.argv[1] == "arg" else {})},
)(agent).optimize_sync(algorithm="grid", max_trials=1)
assert len(result.trials) == 1
print(sorted(m for m in sys.modules if m.startswith("traigent.snapshot")))
"""


@pytest.mark.parametrize("how", ["arg", "environment"])
def test_off_imports_no_snapshot_code(tmp_path: Path, folder: Path, how: str) -> None:
    environment = dict(os.environ, TRAIGENT_SNAPSHOTS="on" if how == "arg" else "off")
    # The script's agent reports no cost, so no limit is set for it.
    del environment["TRAIGENT_RUN_COST_LIMIT"]
    completed = subprocess.run(
        [sys.executable, "-c", _OFF_SCRIPT, how],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        cwd=tmp_path,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert completed.stdout.strip().splitlines()[-1] == "[]"
    assert not folder.exists()


# ---- never in the way


def _unavailable(result: Any, caplog: pytest.LogCaptureFixture) -> None:
    _succeeded(result)
    assert result.snapshot_status == "unavailable"
    assert result.snapshot_ref is None and result.snapshot_start_ref is None
    assert _warnings(caplog, "Execution snapshot") == 1


def test_a_folder_that_cannot_be_made(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder.parent.mkdir(parents=True)
    folder.write_text("a file, not a folder", encoding="utf-8")
    _unavailable(_run(), caplog)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder the user cannot write",
)
def test_a_folder_that_cannot_be_written(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder.mkdir(parents=True)
    folder.chmod(0o500)
    try:
        _unavailable(_run(), caplog)
        assert not list(folder.iterdir())
    finally:
        folder.chmod(0o700)


@pytest.mark.parametrize("after", [0, 1])
def test_a_full_disk(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    after: int,
) -> None:
    real = LocalDirStore._create
    writes: list[Path] = []

    def _full(self: LocalDirStore, dest: Path, data: bytes) -> Any:
        writes.append(dest)
        if len(writes) > after:  # 1: the .gitignore still fits
            raise OSError(errno.ENOSPC, "no space")
        return real(self, dest, data)

    monkeypatch.setattr(LocalDirStore, "_create", _full)
    _unavailable(_run(), caplog)


def test_a_home_that_cannot_be_resolved(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _no_home(*_args: Any) -> Any:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(run_capture, "default_snapshot_folder", _no_home)
    _unavailable(_run(), caplog)


# ---- uncommitted files


def test_uncommitted_files_can_still_be_left_out(folder: Path, project: Any) -> None:
    project.agent_file.write_text(
        helpers.AGENT + "\n# UNCOMMITTEDMARKER\n", encoding="utf-8"
    )
    module = helpers.load_module(project.repo, project.agent_file.stem)
    project.agent = module.run

    def _stored(**execution: Any) -> bool:
        result = traigent.optimize(
            eval_dataset=Dataset([EvaluationExample({"text": "q"}, "YES")], name="u"),
            objectives=["accuracy"],
            configuration_space={"temperature": [0.1, 0.2]},
            scoring_function=project.scorer,
            execution={"offline": True, **execution},
        )(project.agent).optimize_sync(algorithm="grid", max_trials=2)
        loaded = load_snapshot(
            LocalDirStore(folder), result.snapshot_ref.manifest_digest
        )
        return any(b"UNCOMMITTEDMARKER" in part for part in loaded.parts.values())

    assert _stored()
    assert not _stored(snapshot_uncommitted_files=False)


# ---- inside the user's repository


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=scrubbed_git_env(),
    ).stdout


def test_a_default_folder_in_the_repository_changes_nothing(project: Any) -> None:
    # The other things a run keeps there are ignored, the snapshot folder is not.
    (project.repo / ".gitignore").write_text(
        "__pycache__/\nlocal/*\n!local/execution-snapshots/\n", encoding="utf-8"
    )
    helpers.git(project.repo, "add", ".gitignore")
    helpers.git(project.repo, "commit", "-q", "-m", "ignore")
    local = project.repo / "local"

    for _ in range(2):
        result = traigent.optimize(
            eval_dataset=Dataset([EvaluationExample({"text": "q"}, "YES")], name="g"),
            objectives=["accuracy"],
            configuration_space={"temperature": [0.1, 0.2]},
            scoring_function=project.scorer,
            execution={"offline": True, "local_storage_path": str(local)},
        )(project.agent).optimize_sync(algorithm="grid", max_trials=2)
        assert _git(project.repo, "status", "--porcelain", "-uall") == ""

    store = LocalDirStore(local / "execution-snapshots")
    loaded = load_snapshot(store, result.snapshot_ref.manifest_digest)
    state = json.loads(loaded.parts["agent/git.json"])
    assert state["dirty"] is False
    assert state["untracked_files_excluded"] == 0
    assert not {
        "UNTRACKED_FILES_NOT_CAPTURED",
        "INPUT_CHANGED_DURING_RUN",
    } & set(result.snapshot_reasons)


# ---- the commands


def test_checkout_and_diff_need_no_store(tmp_path: Path) -> None:
    first, second = _run(), _run()
    runner = CliRunner()
    restored = runner.invoke(
        cli, ["checkout", first.optimization_id, "--to", str(tmp_path / "out")]
    )
    assert restored.exit_code in (0, 3), restored.output
    assert (tmp_path / "out" / "README.md").is_file()
    compared = runner.invoke(
        cli, ["snapshot-diff", first.optimization_id, second.optimization_id]
    )
    assert compared.exit_code in (0, 3), compared.output
    assert first.snapshot_ref.manifest_digest in compared.output


@pytest.mark.parametrize("stored", [False, True])
def test_a_run_not_found_names_the_folder_searched(
    tmp_path: Path, folder: Path, stored: bool
) -> None:
    if stored:
        _run()
    runner = CliRunner()
    for args in (
        ["checkout", "no-such-run", "--to", str(tmp_path / "out")],
        ["snapshot-diff", "no-such-run", "other-run"],
    ):
        outcome = runner.invoke(cli, args, terminal_width=1000)
        assert outcome.exit_code in (1, 3)
        assert str(folder) in outcome.output
        assert "pass --store" in outcome.output
    assert stored or not folder.exists()


# ---- what a capture costs


def test_installed_packages_read_from_the_headers_are_the_same() -> None:
    expected: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            expected.setdefault(str(name), str(distribution.version))
    assert capture._installed_packages() == dict(sorted(expected.items()))
    assert expected


def test_an_object_already_stored_is_not_written_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = LocalDirStore(tmp_path / "s")
    store.create_if_absent("a/b", b"one", **WRITE)

    def _no_flush(_fd: int) -> None:
        raise AssertionError("written again")

    monkeypatch.setattr(os, "fsync", _no_flush)
    assert (
        store.create_if_absent("a/b", b"one", **WRITE) == CreateResult.EXISTED_IDENTICAL
    )
    with pytest.raises(SnapshotStoreError) as raised:
        store.create_if_absent("a/b", b"two", **WRITE)
    assert raised.value.code == SnapshotErrorCode.CONFLICT


# ---- turned off with example content


@pytest.mark.parametrize("value", ["false", "0", "No", " off ", ""])
def test_content_logging_off_turns_the_default_off(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    caplog: pytest.LogCaptureFixture,
    value: str,
) -> None:
    monkeypatch.setenv("TRAIGENT_LOG_EXAMPLE_CONTENT", value)
    caplog.set_level(logging.INFO, logger=snapshot_default.__name__)
    for _ in range(2):
        result = _run()
        _succeeded(result)
        assert result.snapshot_ref is None
    assert not folder.exists()
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == snapshot_default.__name__ and record.levelno == logging.INFO
    ]
    assert len(lines) == 1
    assert "TRAIGENT_LOG_EXAMPLE_CONTENT" in lines[0]


def test_content_logging_off_keeps_a_given_store(
    monkeypatch: pytest.MonkeyPatch, folder: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("TRAIGENT_LOG_EXAMPLE_CONTENT", "false")
    store = LocalDirStore(tmp_path / "given")
    result = _run(snapshot_store=store)
    assert result.snapshot_ref.locator == store.locator()
    assert not folder.exists()


# ---- what is refused at the default folder


def _unavailable(result: Any, caplog: pytest.LogCaptureFixture) -> None:
    _succeeded(result)
    assert result.snapshot_status == "unavailable"
    assert result.snapshot_ref is None
    assert _warnings(caplog, "snapshot") == 1


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
@pytest.mark.parametrize("target_exists", [True, False])
def test_a_symlinked_default_folder_is_refused(
    folder: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    target_exists: bool,
) -> None:
    target = tmp_path / "target"
    if target_exists:
        target.mkdir()
        target.chmod(0o755)
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(target, target_is_directory=True)
    _unavailable(_run(), caplog)
    if target_exists:
        assert list(target.iterdir()) == []
        assert stat.S_IMODE(target.stat().st_mode) == 0o755
    else:
        assert not target.exists()


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_symlinked_results_folder_is_allowed(folder: Path, tmp_path: Path) -> None:
    real = tmp_path / "elsewhere"
    real.mkdir()
    folder.parent.symlink_to(real, target_is_directory=True)
    assert _run().snapshot_ref is not None
    assert (real / "execution-snapshots" / ".gitignore").is_file()


@pytest.mark.skipif(os.name == "nt", reason="needs a FIFO")
def test_a_special_file_named_gitignore_does_not_block(folder: Path) -> None:
    folder.mkdir(parents=True)
    os.mkfifo(folder / ".gitignore")

    def _blocked(*_args: Any) -> None:
        raise TimeoutError("the run read the FIFO")

    previous = signal.signal(signal.SIGALRM, _blocked)
    signal.alarm(120)
    try:
        result = _run()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    assert result.snapshot_ref is not None
    assert stat.S_ISFIFO((folder / ".gitignore").lstat().st_mode)


def test_a_gitignore_of_the_users_own_is_kept(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / ".gitignore").write_text("mine\n", encoding="utf-8")
    assert _run().snapshot_ref is not None
    assert (folder / ".gitignore").read_text(encoding="utf-8") == "mine\n"


class _NoFiles(metadata.Distribution):
    """A provider that knows its name and version but has no metadata file."""

    def read_text(self, filename: str) -> None:
        return None

    def locate_file(self, path: Any) -> Any:
        return path

    @property
    def metadata(self) -> Any:
        return {"Name": "from-a-custom-provider"}

    @property
    def version(self) -> str:
        return "7.0"


def test_a_provider_with_no_metadata_file_is_still_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(capture.metadata, "distributions", lambda: [_NoFiles()])
    assert capture._installed_packages() == {"from-a-custom-provider": "7.0"}


# ---- every way of starting a run follows the switches


_SWITCHES = ["argument", "TRAIGENT_SNAPSHOTS", "TRAIGENT_LOG_EXAMPLE_CONTENT"]


def _switched_off(monkeypatch: pytest.MonkeyPatch, switch: str) -> Any:
    if switch == "argument":
        return _optimized(snapshot_store=False)
    monkeypatch.setenv(switch, "off")
    return _optimized()


@pytest.mark.parametrize("switch", _SWITCHES)
def test_other_ways_of_starting_a_run_stay_off(
    monkeypatch: pytest.MonkeyPatch, folder: Path, switch: str
) -> None:
    agent = _switched_off(monkeypatch, switch)
    # optimize() with overrides, as the CLI and the MCP tool call it.
    result = asyncio.run(
        agent.optimize(
            algorithm="grid",
            max_trials=2,
            configuration_space={"temperature": [0.3, 0.4]},
            max_total_examples=2,
        )
    )
    _succeeded(result)
    assert result.snapshot_ref is None
    clone = copy.copy(agent)
    assert clone.optimize_sync(algorithm="grid", max_trials=1).snapshot_ref is None
    assert not folder.exists()


# ---- wrapping an optimized function again


def _again(inner: Any, **execution: Any) -> Any:
    return _optimized(inner, **execution)


def test_wrapping_again_keeps_snapshots_off(folder: Path) -> None:
    again = _again(_again(_optimized(snapshot_store=False)))
    result = again.optimize_sync(algorithm="grid", max_trials=2, random_seed=7)
    _succeeded(result)
    assert result.snapshot_status is None
    assert not folder.exists()


def test_wrapping_again_keeps_the_given_store(tmp_path: Path, folder: Path) -> None:
    store = LocalDirStore(tmp_path / "given")
    result = _again(_optimized(snapshot_store=store)).optimize_sync(
        algorithm="grid", max_trials=2, random_seed=7
    )
    assert result.snapshot_ref.locator == store.locator()
    assert not folder.exists()


def test_an_outer_snapshot_store_wins(tmp_path: Path, folder: Path) -> None:
    inner = LocalDirStore(tmp_path / "inner")
    outer = LocalDirStore(tmp_path / "outer")
    result = _again(
        _optimized(snapshot_store=inner), snapshot_store=outer
    ).optimize_sync(algorithm="grid", max_trials=2, random_seed=7)
    assert result.snapshot_ref.locator == outer.locator()
    assert (
        _again(_optimized(snapshot_store=inner), snapshot_store=False).snapshot_store
        is False
    )
    assert _again(_optimized(snapshot_store=False), snapshot_store=outer).snapshot_store


def test_wrapping_again_keeps_uncommitted_files_out() -> None:
    inner = _optimized(snapshot_uncommitted_files=False)
    assert _again(inner).snapshot_uncommitted_files is False
    assert (
        _again(inner, snapshot_uncommitted_files=True).snapshot_uncommitted_files
        is True
    )


def test_wrapping_again_keeps_privacy_off_the_disk(folder: Path) -> None:
    result = _again(_optimized(privacy_enabled=True)).optimize_sync(
        algorithm="grid", max_trials=2, random_seed=7
    )
    assert result.snapshot_status is None
    assert not folder.exists()


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_privacy_mode_turns_the_default_off(
    monkeypatch: pytest.MonkeyPatch, folder: Path, value: str
) -> None:
    monkeypatch.setenv("TRAIGENT_PRIVACY_MODE", value)
    result = _run()
    _succeeded(result)
    assert result.snapshot_status is None
    assert not folder.exists()


def test_privacy_mode_keeps_a_given_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TRAIGENT_PRIVACY_MODE", "true")
    store = LocalDirStore(tmp_path / "given")
    assert _run(snapshot_store=store).snapshot_ref.locator == store.locator()


def test_privacy_mode_off_leaves_the_default_on(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    monkeypatch.setenv("TRAIGENT_PRIVACY_MODE", "false")
    assert _run().snapshot_ref is not None
    assert folder.exists()


# ---- privacy asked for on an outer layer, and certificate settings


def _nothing_is_written(function: Any, *stores: Path) -> None:
    result = function.optimize_sync(algorithm="grid", max_trials=2, random_seed=7)
    _succeeded(result)
    assert result.snapshot_status is None
    assert not [path for store in stores for path in store.rglob("*") if path.is_file()]


def test_outer_privacy_wins_over_an_inherited_store(
    tmp_path: Path, folder: Path
) -> None:
    inner = _optimized(snapshot_store=LocalDirStore(tmp_path / "given"))
    outer = _again(inner, privacy_enabled=True)
    _nothing_is_written(outer, tmp_path / "given", folder)


@pytest.mark.parametrize("private_layer", [1, 2])
def test_outer_privacy_wins_over_three_layers(
    tmp_path: Path, folder: Path, private_layer: int
) -> None:
    function = _optimized(snapshot_store=LocalDirStore(tmp_path / "given"))
    for layer in (1, 2):
        extra = {"privacy_enabled": True} if layer == private_layer else {}
        function = _again(function, **extra)
    _nothing_is_written(function, tmp_path / "given", folder)


def test_privacy_set_after_wrapping_wins_over_an_inherited_store(
    tmp_path: Path, folder: Path
) -> None:
    outer = _again(_optimized(snapshot_store=LocalDirStore(tmp_path / "given")))
    outer.privacy_enabled = True
    _nothing_is_written(outer, tmp_path / "given", folder)


def test_a_store_given_with_privacy_is_still_used_when_wrapped(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "given")
    function = _again(_optimized(snapshot_store=store, privacy_enabled=True))
    result = function.optimize_sync(algorithm="grid", max_trials=2, random_seed=7)
    assert result.snapshot_ref.locator == store.locator()


@pytest.mark.parametrize(
    "name, value",
    [
        ("TRAIGENT_PRIVACY_MODE", "true"),
        ("TRAIGENT_SNAPSHOTS", "off"),
        ("TRAIGENT_LOG_EXAMPLE_CONTENT", "false"),
    ],
)
def test_an_inherited_store_follows_the_variables_as_the_inner_one_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    store = LocalDirStore(tmp_path / "given")
    for function in (
        _optimized(snapshot_store=store),
        _again(_optimized(snapshot_store=store)),
    ):
        result = function.optimize_sync(algorithm="grid", max_trials=2, random_seed=7)
        assert result.snapshot_ref.locator == store.locator()


def _certified(tmp_path: Path) -> Any:
    return _optimized(
        snapshot_store=LocalDirStore(tmp_path / "given"),
        snapshot_certificate=True,
        snapshot_g1_deadline_days=5,
    )


def _certificate(function: Any) -> tuple[Any, Any]:
    return function.snapshot_certificate, function.snapshot_g1_deadline_days


def test_an_inherited_store_brings_the_certificate_settings(tmp_path: Path) -> None:
    outer = _again(_again(_certified(tmp_path)))
    assert _certificate(outer) == (True, 5)
    assert type(outer._new_snapshot_run()).__name__ == "SnapshotRun"
    assert _certificate(_again(_certified(tmp_path), snapshot_certificate=False)) == (
        False,
        None,
    )
    own = LocalDirStore(tmp_path / "own")
    assert _certificate(_again(_certified(tmp_path), snapshot_store=own)) == (
        False,
        None,
    )


def test_outer_privacy_wins_over_an_inherited_certificate(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    outer = _again(_certified(tmp_path), privacy_enabled=True)
    assert outer._new_snapshot_run() is None
    assert _warnings(caplog, "certificate") == 1


@pytest.mark.parametrize("value", ["ture", "enabled", "2", "offf"])
def test_an_unclear_privacy_mode_turns_the_default_off(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    caplog: pytest.LogCaptureFixture,
    value: str,
) -> None:
    monkeypatch.setenv("TRAIGENT_PRIVACY_MODE", value)
    caplog.set_level(logging.DEBUG)
    assert _run().snapshot_status is None
    assert not folder.exists()
    assert not snapshot_default.default_snapshots_enabled()
    assert not [
        record
        for record in caplog.records
        if value in record.getMessage() and "PRIVACY" in record.getMessage()
    ]


@pytest.mark.parametrize("value", ["", "0", " False ", "NO", "off"])
def test_a_clearly_off_privacy_mode_leaves_the_default_on(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("TRAIGENT_PRIVACY_MODE", value)
    assert snapshot_default.default_snapshots_enabled()
