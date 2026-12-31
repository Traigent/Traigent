"""delete_result is confined to the store; saved results and run logs are owner-only."""

from __future__ import annotations

import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from traigent.api.types import (
    OptimizationResult,
    OptimizationStatus,
    TrialResult,
    TrialStatus,
)
from traigent.storage.local_storage import LocalStorageManager
from traigent.utils import private_files
from traigent.utils.optimization_logger import OptimizationLogger
from traigent.utils.persistence import PersistenceManager
from traigent.utils.private_files import mkdir_private, open_private
from traigent.utils.secure_path import PathTraversalError

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")

needs_proc = pytest.mark.skipif(
    not Path("/proc/self/fd").exists(), reason="needs /proc"
)

MARKER = "DATASET_ROW_MARKER_7731"


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def _trial() -> TrialResult:
    return TrialResult(
        trial_id="t1",
        config={"model": "m"},
        metrics={"accuracy": 1.0},
        status=TrialStatus.COMPLETED,
        duration=1.0,
        timestamp=datetime.now(UTC),
        metadata={
            "example_results": [
                {
                    "example_id": "e1",
                    "actual_output": {"query": MARKER, "response": MARKER},
                    "expected_output": MARKER,
                    "metrics": {"accuracy": 1.0},
                }
            ]
        },
    )


def _result() -> OptimizationResult:
    return OptimizationResult(
        trials=[_trial()],
        best_config={"model": "m"},
        best_score=1.0,
        optimization_id="opt-priv",
        duration=1.0,
        convergence_info={},
        status=OptimizationStatus.COMPLETED,
        objectives=["accuracy"],
        algorithm="grid",
        timestamp=datetime.now(UTC),
        metadata={"function_name": "fn", "configuration_space": {"model": ["m"]}},
    )


@pytest.fixture
def umask022():
    old = os.umask(0o022)
    yield
    os.umask(old)


# --- delete_result confinement --------------------------------------------


def _victim(tmp_path: Path) -> Path:
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("precious")
    return victim


@pytest.mark.parametrize("name", ["../victim", ".", "", "a/../.."])
def test_delete_result_refuses_escape(tmp_path, name):
    victim = _victim(tmp_path)
    pm = PersistenceManager(tmp_path / "store")
    pm.save_result(_result(), name="r")
    with pytest.raises(PathTraversalError):
        pm.delete_result(name)
    assert (victim / "keep.txt").read_text() == "precious"
    assert (tmp_path / "store" / "r").is_dir()


def test_delete_result_refuses_absolute_path(tmp_path):
    victim = _victim(tmp_path)
    pm = PersistenceManager(tmp_path / "store")
    with pytest.raises(PathTraversalError):
        pm.delete_result(str(victim))
    assert (victim / "keep.txt").exists()


@posix_only
def test_delete_result_refuses_symlink_out_of_store(tmp_path):
    victim = _victim(tmp_path)
    store = tmp_path / "store"
    pm = PersistenceManager(store)
    (store / "link").symlink_to(victim, target_is_directory=True)
    with pytest.raises(PathTraversalError):
        pm.delete_result("link")
    assert (victim / "keep.txt").exists()


@posix_only
def test_delete_result_refuses_in_store_alias(tmp_path):
    pm = PersistenceManager(tmp_path / "store")
    pm.save_result(_result(), name="r")
    (tmp_path / "store" / "alias").symlink_to("r", target_is_directory=True)
    with pytest.raises(PathTraversalError):
        pm.delete_result("alias")
    assert (tmp_path / "store" / "r").is_dir()
    assert any((tmp_path / "store" / "r").iterdir())
    assert (tmp_path / "store" / "alias").is_symlink()
    assert pm.delete_result("r") is True


def test_delete_result_still_deletes_normal_result(tmp_path):
    pm = PersistenceManager(tmp_path / "store")
    pm.save_result(_result(), name="r")
    assert pm.delete_result("r") is True
    assert not (tmp_path / "store" / "r").exists()
    assert pm.delete_result("r") is False


# --- owner-only private data ----------------------------------------------


@posix_only
def test_saved_result_files_are_owner_only(tmp_path, umask022):
    store = tmp_path / "store"
    pm = PersistenceManager(store)
    result_dir = Path(pm.save_result(_result(), name="r"))
    files = [p for p in result_dir.rglob("*") if p.is_file()]
    assert files
    assert _mode(store) == 0o700
    assert _mode(result_dir) == 0o700
    for f in files:
        assert _mode(f) == 0o600, f


@posix_only
def test_existing_store_dir_mode_is_not_changed(tmp_path, umask022):
    store = tmp_path / "store"
    store.mkdir(mode=0o755)
    os.chmod(store, 0o755)
    PersistenceManager(store)
    assert _mode(store) == 0o755


@posix_only
def test_run_log_files_are_owner_only(tmp_path, umask022):
    lg = OptimizationLogger(
        experiment_name="exp",
        session_id="sess12345678",
        execution_mode="local",
        base_path=tmp_path,
        buffer_size=1,
    )
    lg.log_trial_result(_trial())
    lg.generate_manifest()
    run = lg.run_path
    files = [p for p in run.rglob("*") if p.is_file()]
    assert any(MARKER in p.read_text(errors="ignore") for p in files)
    assert _mode(run) == 0o700
    for d in (p for p in run.rglob("*") if p.is_dir()):
        assert _mode(d) == 0o700, d
    for f in files:
        assert _mode(f) == 0o600, f


@posix_only
def test_local_storage_sessions_are_owner_only(tmp_path, umask022):
    sm = LocalStorageManager(str(tmp_path / "ls"))
    sid = sm.create_session(
        function_name="fn",
        optimization_config={},
    )
    sm.add_trial_result(sid, config={"m": 1}, score=1.0, metadata={"row": MARKER})
    sess_dir = tmp_path / "ls" / "sessions"
    assert _mode(sess_dir) == 0o700
    files = [p for p in tmp_path.joinpath("ls").rglob("*") if p.is_file()]
    assert any(MARKER in p.read_text(errors="ignore") for p in files)
    for f in files:
        if f.suffix == ".json":
            assert _mode(f) == 0o600, f


# --- helper ---------------------------------------------------------------


@posix_only
def test_open_private_creates_and_tightens(tmp_path, umask022):
    p = tmp_path / "f.txt"
    with open_private(p, "w") as f:
        f.write("x")
    assert _mode(p) == 0o600
    os.chmod(p, 0o644)
    with open_private(p, "a") as f:
        f.write("y")
    assert _mode(p) == 0o600 and p.read_text() == "xy"


@posix_only
def test_open_private_does_not_follow_symlink(tmp_path):
    target = tmp_path / "t.txt"
    target.write_text("orig")
    link = tmp_path / "l.txt"
    link.symlink_to(target)
    with pytest.raises(OSError):
        open_private(link, "w")
    assert target.read_text() == "orig"


@posix_only
@pytest.mark.timeout(20)
def test_open_private_refuses_fifo_without_hanging(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(OSError):
        open_private(fifo, "w")


@posix_only
@pytest.mark.timeout(20)
def test_open_private_refuses_fifo_with_reader_attached(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(OSError, match="non-regular"):
            open_private(fifo, "w")
    finally:
        os.close(reader)


@posix_only
def test_open_private_refuses_device_node():
    with pytest.raises(OSError, match="non-regular"):
        open_private("/dev/null", "a")


@posix_only
@pytest.mark.parametrize("mode", ["w", "a"])
def test_open_private_refuses_hardlinked_file_untouched(tmp_path, mode):
    outside = tmp_path / "outside.txt"
    outside.write_text("precious")
    os.chmod(outside, 0o644)
    inside = tmp_path / "inside.txt"
    os.link(outside, inside)
    with pytest.raises(OSError):
        open_private(inside, mode)
    assert outside.read_text() == "precious"
    assert _mode(outside) == 0o644


@posix_only
def test_open_private_w_truncates_existing_regular_file(tmp_path):
    p = tmp_path / "f"
    p.write_text("longer content")
    with open_private(p, "w") as f:
        f.write("s")
    assert p.read_text() == "s"


@posix_only
def test_open_private_survives_chmod_failure(tmp_path, monkeypatch):
    def deny(fd, mode):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "fchmod", deny)
    p = tmp_path / "f"
    with open_private(p, "w") as f:
        f.write("ok")
    assert p.read_text() == "ok"


@posix_only
def test_open_private_hardlink_message_names_remedy(tmp_path):
    a = tmp_path / "a"
    a.write_text("x")
    b = tmp_path / "b"
    os.link(a, b)
    with pytest.raises(OSError, match="break the hard link"):
        open_private(b, "w")


@posix_only
def test_open_private_without_nonblock_never_calls_set_blocking(tmp_path, monkeypatch):
    # Windows: O_NONBLOCK is absent and os.set_blocking raises on file handles.
    def boom(fd, blocking):
        raise OSError("set_blocking unsupported on this handle")

    monkeypatch.setattr(private_files, "_NONBLOCK", 0)
    monkeypatch.setattr(os, "set_blocking", boom)
    p = tmp_path / "f"
    with open_private(p, "w") as f:
        f.write("ok")
    assert p.read_text() == "ok"
    assert _mode(p) == 0o600


def test_open_private_rejects_read_mode(tmp_path):
    with pytest.raises(ValueError):
        open_private(tmp_path / "f", "r")


@posix_only
def test_mkdir_private_leaves_existing_dir_alone(tmp_path):
    d = tmp_path / "d"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    mkdir_private(d)
    assert _mode(d) == 0o755
    n = tmp_path / "new"
    mkdir_private(n)
    assert _mode(n) == 0o700


@posix_only
@needs_proc
def test_open_private_bad_encoding_leaks_no_fd_and_keeps_real_error(tmp_path):
    before = len(os.listdir("/proc/self/fd"))
    with pytest.raises(LookupError):
        open_private(tmp_path / "e", "w", encoding="bogus-enc")
    assert len(os.listdir("/proc/self/fd")) == before


@posix_only
@pytest.mark.parametrize(
    "name",
    [
        "nonexist/../alias",
        "alias2/..",
        "alias/sub",
        "alias/.",
        "./alias",
        "alias/",
        "/etc",
        "",
        ".",
        "..",
        "../outside",
        "r1/sub",
    ],
)
def test_delete_result_refuses_non_plain_names_via_alias(tmp_path, name):
    store = tmp_path / "store"
    pm = PersistenceManager(store)
    pm.save_result(_result(), name="r")
    (store / "r" / "inner").mkdir()
    (store / "r" / "sub").mkdir()
    (store / "r1").mkdir()
    (store / "r1" / "sub").mkdir()
    (store / "alias").symlink_to("r", target_is_directory=True)
    (store / "alias2").symlink_to("r/inner", target_is_directory=True)
    before = sorted(p.name for p in (store / "r").iterdir())
    with pytest.raises(PathTraversalError):
        pm.delete_result(name)
    assert sorted(p.name for p in (store / "r").iterdir()) == before
    assert (store / "r1" / "sub").is_dir()


@posix_only
@pytest.mark.parametrize("name", ["A:baseline", "a\\b"])
def test_delete_result_deletes_posix_names_with_colon_or_backslash(tmp_path, name):
    store = tmp_path / "store"
    pm = PersistenceManager(store)
    pm.save_result(_result(), name=name)
    assert (store / name).is_dir()
    assert pm.delete_result(name) is True
    assert not (store / name).exists()


@posix_only
@needs_proc
@pytest.mark.parametrize(
    ("mode", "kwargs", "error"),
    [("wbt", {}, ValueError), ("w", {"nosuchkw": 1}, TypeError)],
)
def test_open_private_bad_mode_or_kwarg_leaks_no_fd(tmp_path, mode, kwargs, error):
    before = len(os.listdir("/proc/self/fd"))
    with pytest.raises(error):
        open_private(tmp_path / "e", mode, **kwargs)
    assert len(os.listdir("/proc/self/fd")) == before


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
@pytest.mark.parametrize("umask", [0o022, 0o277])
def test_new_private_directory_is_owner_only_whatever_the_umask(
    tmp_path: Path, umask: int
) -> None:
    from traigent.utils.private_files import mkdir_private

    previous = os.umask(umask)
    try:
        created = mkdir_private(tmp_path / "private")
    finally:
        os.umask(previous)
    assert created.stat().st_mode & 0o777 == 0o700
