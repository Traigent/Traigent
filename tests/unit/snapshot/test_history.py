"""``snapshot-log`` and ``snapshot-copy``: find stored runs and keep some."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from tests.unit.snapshot.test_own_store import DictStore
from traigent.cli.main import cli
from traigent.snapshot import (
    build_execution_snapshot,
    copy_snapshots,
)
from traigent.snapshot import history
from traigent.snapshot import history as snapshot_history_module
from traigent.snapshot import (
    list_runs,
    load_snapshot,
    locator,
    lookup_run,
    publish_snapshot,
)
from traigent.snapshot import runs as snapshot_runs_module
from traigent.snapshot import snapshot_history
from traigent.snapshot import store as snapshot_store
from traigent.snapshot import verify_snapshot
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.completeness import REASON_PARTS
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.lineage import CHECKOUT_FILE, read_checkout_parent
from traigent.snapshot.runs import record_run_snapshot
from traigent.snapshot.store import CreateResult, blob_key, manifest_key

_CANARY = "HISTORYCANARY"
_SERVER = "experiment_run_" + "d4" * 16
_FAR = float("inf")


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))


@pytest.fixture
def store(tmp_path: Path) -> LocalDirStore:
    return LocalDirStore(tmp_path / "store")


def _publish(
    store: Any,
    *,
    end: bool = True,
    parent: str | None = None,
    old: bool = False,
    text: str = "a",
) -> str:
    """One snapshot; ``old``: as an earlier version wrote it, with no lineage."""
    lineage = {"parent_snapshot_id": parent, "parent_run_ref": None}
    snapshot = build_execution_snapshot(
        dataset=[{"input": {"q": f"{_CANARY} {text}"}, "expected": "b"}],
        trials=[] if end else None,
        trials_pending=not end,
        capture_git_metadata=False,
        lineage=None if old else lineage,
    )
    return publish_snapshot(store, snapshot, deadline=_FAR).manifest_digest


def _record(
    store: Any, run_id: str, phase: str, snapshot_id: str, server: str | None = None
) -> None:
    for key in (run_id, server):
        if key is not None:
            record_run_snapshot(
                store,
                key,
                phase,
                snapshot_id=snapshot_id,
                status="complete",
                reasons=(),
                server_run_id=server,
                deadline=_FAR,
            )


def _run(
    store: Any, run_id: str, *, server: str | None = None, **kwargs: Any
) -> tuple[str, str]:
    start = _publish(store, end=False, **kwargs)
    end = _publish(store, end=True, **kwargs)
    _record(store, run_id, "start", start, server)
    _record(store, run_id, "end", end, server)
    return start, end


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _root(store: LocalDirStore) -> Path:
    return Path(store.locator().removeprefix("file://"))


def _cli(*args: str) -> Any:
    result = CliRunner().invoke(cli, list(args))
    assert _CANARY not in result.output
    return result


# ---- history


@pytest.mark.parametrize("make", ["folder", "other"])
def test_history_follows_parents_in_any_store(tmp_path: Path, make: str) -> None:
    store: Any = DictStore() if make == "other" else LocalDirStore(tmp_path / "s")
    _, first = _run(store, "one", server=_SERVER)
    _, second = _run(store, "two", parent=first)

    found = snapshot_history("two", store=store)

    assert [e.snapshot_id for e in found.entries] == [second, first]
    assert [e.phase for e in found.entries] == ["end", "end"]
    assert found.ending == "no_parent"
    if make == "folder":  # the records can be searched for a server run ID
        assert found.entries[1].server_run_id == _SERVER
    assert snapshot_history(second, store=store).entries == found.entries


def test_history_says_why_it_ends(tmp_path: Path, store: LocalDirStore) -> None:
    old = _publish(store, old=True)
    child = _publish(store, parent=old)
    assert snapshot_history(child, store=store).ending == "not_recorded"

    absent = "sha256:" + "0" * 64
    orphan = _publish(store, parent=absent)
    found = snapshot_history(orphan, store=store)
    assert (found.ending, found.parent_id) == ("missing", absent)

    (_root(store) / manifest_key(old)).write_bytes(b"{}")
    found = snapshot_history(child, store=store)
    assert (found.ending, found.parent_id) == ("unreadable", old)

    limited = snapshot_history(_publish(store, parent=child), store=store, limit=1)
    assert (limited.ending, limited.parent_id) == ("limit", child)


def test_history_stops_at_a_loop(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    # A digest cannot name its own descendant, so the reader is what loops.
    a, b = _publish(store), _publish(store)
    real = history._checked_manifest

    def looping(read: Any, snapshot_id: str) -> Any:
        other = b if snapshot_id == a else a
        lineage = {"parent_snapshot_id": other, "parent_run_ref": None}
        return {**real(read, snapshot_id), "lineage": lineage}

    monkeypatch.setattr(history, "_checked_manifest", looping)
    found = snapshot_history(a, store=store)
    assert (found.ending, found.parent_id) == ("loop", a)
    assert [e.snapshot_id for e in found.entries] == [a, b]


def test_log_command_exit_codes(store: LocalDirStore) -> None:
    _, first = _run(store, "one")
    at = ["--store", store.locator()]
    shown = _cli("snapshot-log", "one", *at)
    assert shown.exit_code == 0, shown.output
    assert first in shown.output and "started without a parent" in shown.output

    orphan = _publish(store, parent="sha256:" + "0" * 64)
    lost = _cli("snapshot-log", orphan, *at)
    assert lost.exit_code == 3 and "is not in this store" in lost.output
    assert _cli("snapshot-log", "nothing-here", *at).exit_code == 3
    assert _cli("snapshot-log", "sha256:short", *at).exit_code == 2
    assert _cli("snapshot-log", "no spaces allowed", *at).exit_code == 2


# ---- listing


def test_listing_of_a_mixed_store(tmp_path: Path, store: LocalDirStore) -> None:
    connected = _run(store, "connected", server=_SERVER)
    local = _run(store, "local")
    stopped = _publish(store, end=False, old=True)
    _record(store, "stopped", "start", stopped)
    loose = _publish(store)
    root = _root(store)
    (root / "runs" / ("e" * 64)).mkdir()
    (root / "runs" / ("e" * 64) / "end.json").write_bytes(b"not a record")
    (root / "snapshots" / ("f" * 64)).mkdir()
    (root / "snapshots" / ("f" * 64) / "manifest.json").write_bytes(b"{}")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "runs" / ("a" * 64)).symlink_to(elsewhere)
    before = _tree(root)

    found = list_runs(store)

    by_id = {run.snapshot_id: run for run in found.runs}
    assert set(by_id) == {connected[1], local[1], stopped, loose}
    assert found.total == 4  # the two records of the connected run are one run
    assert by_id[connected[1]].server_run_id == _SERVER
    assert by_id[connected[1]].start_id == connected[0]
    assert by_id[local[1]].phase == "start and end"
    assert by_id[stopped].phase == "start only"
    assert not by_id[loose].indexed
    assert len(found.damaged) == 3
    assert found.disk_bytes == sum(len(data) for data in before.values())
    assert found.shared_bytes > 0  # equal parts are stored once
    assert _tree(root) == before

    shown = _cli("snapshot-log", "--store", store.locator())
    assert shown.exit_code == 3, shown.output
    for text in (_SERVER, "local run", "no run record", "3 damaged entries"):
        assert text in shown.output


def test_listing_reads_no_part_and_creates_nothing(
    tmp_path: Path, store: LocalDirStore
) -> None:
    _run(store, "one")
    shutil.rmtree(_root(store) / "blobs")
    assert list_runs(store).total == 1

    missing = tmp_path / "missing"
    with pytest.raises(SnapshotStoreError):
        list_runs(str(missing))
    gone = _cli("snapshot-log", "--store", str(missing))
    assert gone.exit_code == 1 and "does not exist" in gone.output
    assert not missing.exists()
    fresh = _cli("snapshot-log")  # no default folder yet
    assert fresh.exit_code == 0 and "No snapshots in " in fresh.output
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_listing_of_an_empty_folder(tmp_path: Path, explicit: bool) -> None:
    folder = tmp_path / "results" / "execution-snapshots"
    folder.mkdir(parents=True)
    shown = _cli("snapshot-log", *(["--store", str(folder)] if explicit else []))
    assert shown.exit_code == 0, shown.output
    assert shown.output == f"No snapshots in {folder} yet.\n"
    assert list(folder.iterdir()) == []


def test_listing_needs_a_local_folder() -> None:
    with pytest.raises(ValueError, match="needs a local folder"):
        list_runs(DictStore())


# ---- copy


def test_a_copied_run_restores_after_the_old_folder_is_gone(
    tmp_path: Path, store: LocalDirStore
) -> None:
    start, end = _run(store, "connected", server=_SERVER)
    _run(store, "other", text="other")
    before = _tree(_root(store))
    new = tmp_path / "new"

    result = copy_snapshots([end], to=str(new), store=store)

    assert result.problems == ()
    assert set(result.snapshot_ids) == {start, end}
    assert result.records == 4  # two phases, under both IDs
    assert _tree(_root(store)) == before
    for name, data in _tree(new).items():
        assert before[name] == data
    shutil.rmtree(_root(store))
    for run_id in ("connected", _SERVER):
        assert lookup_run(str(new), run_id).end.snapshot_id == end
    assert verify_snapshot(str(new), end).ok
    restored = checkout_snapshot("connected", store=str(new), to=tmp_path / "r")
    assert restored.snapshot_id == end


def test_copy_through_another_kind_of_store(
    tmp_path: Path, store: LocalDirStore
) -> None:
    start, end = _run(store, "connected", server=_SERVER)
    middle = DictStore()
    assert copy_snapshots(["connected"], to=middle, store=store).problems == ()

    back = tmp_path / "back"
    result = copy_snapshots([_SERVER], to=back, store=middle)

    assert not result.complete and set(result.snapshot_ids) == {start, end}
    assert lookup_run(str(back), _SERVER).start.snapshot_id == start
    # The records under the local run ID cannot be searched for: it is said.
    assert lookup_run(str(back), "connected").end is None
    assert any("server run ID and snapshot IDs only" in n for n in result.problems)
    said = copy_snapshots([_SERVER, "connected"], to=DictStore(), store=middle)
    assert said.complete and said.notes == ()

    both = tmp_path / "both"
    by_local = copy_snapshots(["connected"], to=both, store=middle)
    assert by_local.problems == () and by_local.notes == ()
    for run_id in ("connected", _SERVER):
        found = lookup_run(str(both), run_id)
        assert (found.start.snapshot_id, found.end.snapshot_id) == (start, end)
    by_id = copy_snapshots([end], to=tmp_path / "one", store=middle)
    assert by_id.snapshot_ids == (end,) and by_id.records == 0 and by_id.notes


class _Failing(DictStore):
    """Takes ``left`` objects, then stops answering."""

    def __init__(self, left: int) -> None:
        super().__init__()
        self.left = left

    def create_if_absent(self, key: str, data: bytes, *, deadline: float) -> Any:
        if key not in self.objects:
            if not self.left:
                raise SnapshotStoreError(SnapshotErrorCode.BACKEND_UNAVAILABLE)
            self.left -= 1
        return super().create_if_absent(key, data, deadline=deadline)


def test_an_interrupted_copy_can_be_run_again(store: LocalDirStore) -> None:
    start, end = _run(store, "one")
    whole = DictStore()
    copy_snapshots(["one"], to=whole, store=store)

    for left in range(len(whole.objects)):
        new = _Failing(left)
        assert copy_snapshots(["one"], to=new, store=store).problems
        for key in new.objects:  # never a record without its snapshot
            if key.startswith("runs/"):
                phase = start if key.endswith("start.json") else end
                assert manifest_key(phase) in new.objects
        new.left = len(whole.objects)
        assert copy_snapshots(["one"], to=new, store=store).problems == ()
        assert new.objects == whole.objects


def test_copy_says_what_is_missing(tmp_path: Path, store: LocalDirStore) -> None:
    only_start = _publish(store, end=False)
    _record(store, "stopped", "start", only_start)
    result = copy_snapshots(["stopped"], to=tmp_path / "a", store=store)
    assert result.problems == () and result.snapshot_ids == (only_start,)

    _, end = _run(store, "one", text="one")
    dataset = load_snapshot(store, end).manifest["parts"]["dataset/examples.jsonl"]
    (_root(store) / blob_key(dataset["sha256"])).unlink()
    args = ["--store", store.locator(), "--to", str(tmp_path / "b")]
    broken = _cli("snapshot-copy", "one", "stopped", *args)
    assert broken.exit_code == 3, broken.output
    assert f"snapshot {end} was not copied and checked: not_found" in broken.output

    none = _cli("snapshot-copy", f"{_CANARY}-unknown", *args)
    assert none.exit_code == 1 and "target 1: not found" in none.output


def test_copy_with_parents_and_all(tmp_path: Path, store: LocalDirStore) -> None:
    first = _run(store, "one")
    second = _run(store, "two", parent=first[1])
    loose = _publish(store, text="loose")

    alone = copy_snapshots(["two"], to=tmp_path / "a", store=store)
    assert set(alone.snapshot_ids) == set(second)
    chain = copy_snapshots(["two"], to=tmp_path / "b", store=store, with_parents=True)
    assert set(chain.snapshot_ids) == {*first, *second}
    assert snapshot_history("two", store=str(tmp_path / "b")).ending == "no_parent"
    every = copy_snapshots(to=tmp_path / "c", store=store, all_runs=True)
    assert set(every.snapshot_ids) == {*first, *second, loose}
    assert every.problems == ()
    assert _tree(tmp_path / "c") == _tree(_root(store))

    orphan = _publish(store, parent="sha256:" + "0" * 64)
    lost = copy_snapshots([orphan], to=tmp_path / "d", store=store, with_parents=True)
    assert lost.snapshot_ids == (orphan,) and lost.problems


@pytest.mark.parametrize("where", ["same", "inside", "around", "link"])
def test_copy_refuses_nested_folders(
    tmp_path: Path, store: LocalDirStore, where: str
) -> None:
    _run(store, "one")
    root = _root(store)
    (tmp_path / "alias").symlink_to(root)
    to = {
        "same": root,
        "inside": root / "new",
        "around": root.parent,
        "link": tmp_path / "alias" / "new",
    }[where]
    before = _tree(root)
    result = _cli("snapshot-copy", "one", "--store", str(root), "--to", str(to))
    assert result.exit_code == 2 and "another folder" in result.output
    assert _tree(root) == before


class _Addressed(DictStore):
    def __init__(self, address: str) -> None:
        super().__init__()
        self.address = address

    def locator(self) -> str:
        return self.address


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("s3://bucket/a", "s3://bucket/a"),
        ("s3://bucket/a", "s3://bucket/a/b"),
        ("s3://bucket/a/b", "s3://bucket"),
        ("gs://bucket/a/", "gs://bucket/a"),
        ("azblob://Host.example/c/a", "azblob://host.example/c/a/b"),
        ("github://me/repo@main", "github+v2://me/Repo@main/a"),
        ("github+v2://me/repo@x%2Fy/a", "github+v2://me/repo@x%2fy/a/b"),
    ],
)
def test_copy_refuses_an_overlapping_remote_store(
    monkeypatch: pytest.MonkeyPatch, old: str, new: str
) -> None:
    def never(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a store was opened")

    monkeypatch.setattr(locator, "open_store_from_locator", never)
    digest = "sha256:" + "1" * 64
    for first, second in ((old, new), (new, old), (old, _Addressed(new))):
        with pytest.raises(ValueError, match="must not overlap"):
            copy_snapshots([digest], store=first, to=second)


@pytest.mark.parametrize(
    "other",
    [
        "s3://bucket/ab",
        "s3://bucket/b",
        "s3://bucket2/a",
        "gs://bucket/a",
        "file:///srv/a",
    ],
)
def test_stores_apart_do_not_overlap(other: str) -> None:
    assert not locator.stores_overlap("s3://bucket/a", other)


def test_copy_usage_errors(tmp_path: Path, store: LocalDirStore) -> None:
    to = ["--to", str(tmp_path / "n")]
    at = ["--store", store.locator()]
    assert _cli("snapshot-copy", *at, *to).exit_code == 2
    assert _cli("snapshot-copy", "x", "--all", *at, *to).exit_code == 2
    assert _cli("snapshot-copy", "sha256:short", *at, *to).exit_code == 2
    with pytest.raises(ValueError, match="local folder"):
        copy_snapshots(to=tmp_path / "n", store=DictStore(), all_runs=True)
    assert not (tmp_path / "n").exists()


# ---- copy fails closed


class _Forgets(DictStore):
    """Says it stored an object, and keeps nothing or other bytes."""

    def __init__(self, prefix: str, *, instead: bytes | None = None) -> None:
        super().__init__()
        self.prefix, self.instead = prefix, instead

    def create_if_absent(self, key: str, data: bytes, *, deadline: float) -> Any:
        if not key.startswith(self.prefix):
            return super().create_if_absent(key, data, deadline=deadline)
        if self.instead is not None:
            self.objects[key] = self.instead
        return CreateResult.CREATED


@pytest.mark.parametrize("instead", [None, b"other"])
@pytest.mark.parametrize("prefix", ["blobs/", "snapshots/", "runs/"])
def test_only_what_is_read_back_counts(
    store: LocalDirStore, prefix: str, instead: bytes | None
) -> None:
    _run(store, "one")

    result = copy_snapshots(["one"], to=_Forgets(prefix, instead=instead), store=store)

    assert result.problems and not result.complete
    assert result.records == 0
    if prefix != "runs/":
        assert result.snapshot_ids == ()


def test_a_damaged_index_is_not_a_successful_copy(
    tmp_path: Path, store: LocalDirStore
) -> None:
    _, end = _run(store, "one")
    record = next((_root(store) / "runs").glob("*/end.json"))
    record.write_bytes(b"damaged")

    args = ["--store", store.locator(), "--to", str(tmp_path / "new")]
    result = _cli("snapshot-copy", end, *args)

    assert result.exit_code == 3, result.output
    assert "may not have been copied" in result.output


def test_a_snapshot_with_no_record_is_said(
    tmp_path: Path, store: LocalDirStore
) -> None:
    loose = _publish(store)
    result = copy_snapshots([loose], to=tmp_path / "new", store=store)
    assert result.complete
    assert result.notes == (
        f"{loose}: no run record names it; only this snapshot was copied",
    )


@pytest.mark.parametrize("kind", ["folder", "other"])
def test_a_record_of_the_wrong_phase_is_not_copied(
    tmp_path: Path, store: LocalDirStore, kind: str
) -> None:
    start, _ = _run(store, "one")
    record = next((_root(store) / "runs").glob("*/end.json"))
    record.unlink()
    _record(store, "one", "end", start)  # the end names a start snapshot
    old: Any = store
    if kind == "other":
        old = DictStore()
        old.objects = dict(_tree(_root(store)))
    new = tmp_path / "new"

    result = copy_snapshots(["one"], to=new, store=old)

    assert result.problems
    assert not list(new.glob("runs/*/end.json"))


@pytest.mark.parametrize("kind", ["folder", "other"])
def test_two_runs_claiming_one_server_id_are_not_merged(
    tmp_path: Path, store: LocalDirStore, kind: str
) -> None:
    first = _run(store, "one", server=_SERVER)
    second = (_publish(store, end=False, text="two"), _publish(store, text="two"))
    for phase, snapshot_id in zip(("start", "end"), second, strict=True):
        record_run_snapshot(  # under its own ID only: the server ID is taken
            store,
            "two",
            phase,
            snapshot_id=snapshot_id,
            status="complete",
            reasons=(),
            server_run_id=_SERVER,
            deadline=_FAR,
        )

    listing = list_runs(store)
    assert listing.total == 2 and listing.conflicting == 2
    assert {run.snapshot_id for run in listing.runs} == {first[1], second[1]}
    assert _cli("snapshot-log", "--store", store.locator()).exit_code == 3

    old: Any = store
    if kind == "other":
        old = DictStore()
        old.objects = _tree(_root(store))
    result = copy_snapshots(["two"], to=tmp_path / "new", store=old)
    assert any("disagree" in problem for problem in result.problems)


def test_a_snapshot_too_large_to_load_is_not_copied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store: LocalDirStore
) -> None:
    only = _publish(store)
    monkeypatch.setattr(snapshot_store, "MAX_SNAPSHOT_TOTAL_BYTES", 10)
    result = copy_snapshots([only], to=tmp_path / "new", store=store)
    assert result.snapshot_ids == () and result.problems
    assert not list((tmp_path / "new").glob("blobs/*/*"))


def test_the_guide_deletes_only_after_a_copy_that_exited_0() -> None:
    guide = Path(__file__).parents[3] / "docs/user-guide/execution-snapshot.md"
    section = guide.read_text().split("## Free up space")[1].split("\n## ")[0]
    commands = section.split("```bash")[1].split("```")[0]
    assert "echo" not in commands and "safe to delete" not in section
    assert "command did not copy is lost" in " ".join(section.split())
    assert "--store /data/snapshots-kept" not in commands
    assert "exited 0" in section and "is not the check" in section


# ---- history by run ID


def _no_gaps_of_their_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """These small snapshots lack much; only what the records say is tested."""
    for module in (snapshot_history_module, snapshot_runs_module):
        monkeypatch.setattr(module, "snapshot_reasons", lambda *_: ())


@pytest.mark.parametrize("damage", ["no start", "bad record", "no manifest"])
def test_history_of_a_run_counts_its_start(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore, damage: str
) -> None:
    _no_gaps_of_their_own(monkeypatch)
    start, _ = _run(store, "one")
    assert snapshot_history("one", store=store).entries[0].completeness == "complete"
    record = next((_root(store) / "runs").glob("*/start.json"))
    if damage == "no start":
        record.unlink()
    elif damage == "bad record":
        record.write_bytes(b"damaged")
    else:
        (_root(store) / manifest_key(start)).unlink()

    found = snapshot_history("one", store=store)
    result = _cli("snapshot-log", "one", "--store", store.locator())

    assert found.entries[0].completeness == "partial"
    assert result.exit_code == (0 if damage == "no start" else 3), result.output


def test_history_of_a_run_keeps_the_start_reasons(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    _no_gaps_of_their_own(monkeypatch)
    start, end = _publish(store, end=False), _publish(store)
    _record(store, "one", "end", end)
    record_run_snapshot(
        store,
        "one",
        "start",
        snapshot_id=start,
        status="partial",
        reasons=("SECRET_DETECTED",),
        server_run_id=None,
        deadline=_FAR,
    )
    other: Any = DictStore()
    other.objects = dict(_tree(_root(store)))
    assert snapshot_history("one", store=other).entries[0].completeness == "partial"


def test_history_says_when_a_part_cannot_be_read(store: LocalDirStore) -> None:
    only = _publish(store)
    parts = load_snapshot(store, only).manifest["parts"]
    (_root(store) / blob_key(parts["trials/trials.jsonl"]["sha256"])).unlink()

    result = _cli("snapshot-log", only, "--store", store.locator())

    assert result.exit_code == 3, result.output
    assert f"parts of snapshot {only}" in result.output


def test_history_reads_within_a_budget(
    monkeypatch: pytest.MonkeyPatch, store: LocalDirStore
) -> None:
    only = _publish(store, text="budget")
    parts = load_snapshot(store, only).manifest["parts"]
    for path in REASON_PARTS:
        if "sha256" in parts.get(path, {}):
            (_root(store) / blob_key(parts[path]["sha256"])).unlink()
    monkeypatch.setattr(snapshot_history_module, "_HISTORY_READ_BYTES", -1)

    result = _cli("snapshot-log", only, "--store", store.locator())

    assert result.exit_code == 0, result.output
    assert "unknown" in result.output and "over the size" in result.output


def test_a_target_with_a_missing_store_folder_exits_1(tmp_path: Path) -> None:
    result = _cli("snapshot-log", "one", "--store", str(tmp_path / "none"))
    assert result.exit_code == 1 and "does not exist" in result.output


@pytest.mark.parametrize("phase", ["start", "end"])
@pytest.mark.parametrize("kind", ["folder", "other"])
def test_a_run_with_one_phase_recorded_is_said(
    tmp_path: Path, store: LocalDirStore, phase: str, kind: str
) -> None:
    only = _publish(store, end=phase == "end")
    _record(store, "one", phase, only)
    old: Any = store
    if kind == "other":
        old = DictStore()
        old.objects = dict(_tree(_root(store)))

    result = copy_snapshots(["one"], to=tmp_path / "a", store=old)

    assert result.complete
    assert result.notes == (f"target 1: only its {phase} snapshot has a run record",)


def _half(store: Any, phase: str, text: str = "a") -> str:
    """A run "one" with a record for its ``phase`` snapshot only, under two IDs."""
    only = _publish(store, end=phase == "end", text=text)
    _record(store, "one", phase, only, _SERVER)
    return only


def _select(store: Any, how: str, snapshot_id: str) -> tuple[list[str], dict[str, Any]]:
    """The targets and options that copy the run or snapshot in one ``how`` way."""
    if how == "parents":  # reached from a whole run restored from it
        child = _child_of(store, snapshot_id, None)
        _record(store, "child", "end", child)
        _record(store, "child", "start", _publish(store, end=False, text="child"))
        return [child], {"with_parents": True}
    if how == "all":
        return [], {"all_runs": True}
    named = {"local id": "one", "server id": _SERVER, "snapshot": snapshot_id}
    return [named[how]], {}


_HOWS = ["local id", "server id", "snapshot", "parents"]


def _left(result: Any, *names: str) -> None:
    """Incomplete, and one message names what may be missing."""
    assert not result.complete
    said = [p for p in result.problems if "not known to be whole" in p]
    assert len(said) == 1, result.problems
    assert all(name.removeprefix("sha256:") in said[0] for name in names), said


@pytest.mark.parametrize("how", _HOWS)
@pytest.mark.parametrize("phase", ["start", "end"])
def test_a_half_run_beside_a_possible_other_half_is_incomplete(
    tmp_path: Path, store: LocalDirStore, phase: str, how: str
) -> None:
    only = _half(store, phase)
    others = [
        _publish(store, end=phase == "start", text=f"loose {n}") for n in range(2)
    ]
    targets, options = _select(store, how, only)

    def copy(asked: list[str], to: str) -> Any:
        return copy_snapshots(asked, to=tmp_path / to, store=store, **options)

    _left(copy(targets, "a"), *others)
    one_left = copy([*targets, others[0]], "b")
    _left(one_left, others[1])
    assert others[0] not in one_left.problems[0].split("not copied: ")[1]
    for number, asked in enumerate(([*targets, *others], [*others, *targets])):
        both = copy(asked, f"c{number}")
        assert both.complete, both.problems
    every = copy_snapshots(to=tmp_path / "d", store=store, all_runs=True)
    assert every.complete, every.problems


@pytest.mark.parametrize("how", ["snapshot", "parents"])
@pytest.mark.parametrize("phase", ["start", "end"])
def test_two_snapshots_without_records_may_be_halves_of_one_run(
    tmp_path: Path, store: LocalDirStore, phase: str, how: str
) -> None:
    first = _publish(store, end=phase == "end")
    second = _publish(store, end=phase == "start", text="second")
    targets, options = _select(store, how, first)

    def copy(asked: list[str], to: str) -> Any:
        return copy_snapshots(asked, to=tmp_path / to, store=store, **options)

    _left(copy(targets, "a"), second)
    for number, asked in enumerate(([*targets, second], [second, *targets])):
        both = copy(asked, f"b{number}")
        assert both.complete, both.problems
    every = copy_snapshots(to=tmp_path / "c", store=store, all_runs=True)
    assert every.complete, every.problems


@pytest.mark.parametrize("how", ["snapshot", "parents"])
@pytest.mark.parametrize("phase", ["start", "end"])
def test_a_snapshot_without_records_may_be_the_half_of_a_recorded_run(
    tmp_path: Path, store: LocalDirStore, phase: str, how: str
) -> None:
    half = _half(store, phase)
    loose = _publish(store, end=phase == "start", text="loose")
    targets, options = _select(store, how, loose)

    def copy(asked: list[str], to: str) -> Any:
        return copy_snapshots(asked, to=tmp_path / to, store=store, **options)

    _left(copy(targets, "a"), half)
    for number, asked in enumerate(([*targets, "one"], ["one", *targets])):
        both = copy(asked, f"b{number}")
        assert both.complete, both.problems


def test_a_run_whose_records_disagree_explains_no_other_half(
    tmp_path: Path, store: LocalDirStore
) -> None:
    loose = _publish(store, end=False, text="loose")
    start, end = _publish(store, end=False), _publish(store)
    for phase, snapshot_id, server in (
        ("start", start, _SERVER),
        ("end", end, _OTHER_SERVER),
    ):
        record_run_snapshot(
            store,
            "one",
            phase,
            snapshot_id=snapshot_id,
            status="complete",
            reasons=(),
            server_run_id=server,
            deadline=_FAR,
        )

    result = copy_snapshots([loose], to=tmp_path / "new", store=store)

    _left(result, end)


def test_a_long_list_of_possible_halves_is_cut_at_five(
    tmp_path: Path, store: LocalDirStore
) -> None:
    _half(store, "start")
    others = sorted(_publish(store, text=f"loose {n}") for n in range(7))
    args = ["--store", store.locator(), "--to", str(tmp_path / "a")]

    done = _cli("snapshot-copy", "one", *args)

    assert done.exit_code == 3, done.output
    assert all(i in done.output for i in others[:5])
    assert "and 2 more" in done.output and others[5] not in done.output
    assert "or use --all" in done.output
    assert "cannot settle" not in done.output


def test_the_list_names_readable_ones_first_and_counts_every_stray_entry(
    tmp_path: Path, store: LocalDirStore
) -> None:
    _half(store, "start")
    other = _publish(store, text="other")
    for n in range(7):
        (_root(store) / "snapshots" / f"stray{n}").mkdir()

    result = copy_snapshots(["one"], to=tmp_path / "new", store=store)

    _left(result, other)
    said = result.problems[0].split("not copied: ")[1]
    assert said.startswith(
        f"{other}, snapshots/entry that is not a folder of an ID and 6 more."
    ), said


def test_all_does_not_advise_itself(tmp_path: Path, store: LocalDirStore) -> None:
    _half(store, "start")
    other = _publish(store, text="other")
    parts = load_snapshot(store, other).manifest["parts"]
    (_root(store) / blob_key(parts["dataset/examples.jsonl"]["sha256"])).unlink()

    result = copy_snapshots(to=tmp_path / "new", store=store, all_runs=True)

    _left(result, other)
    assert not any("--all" in problem for problem in result.problems)


def _spoil(store: LocalDirStore, snapshot_id: str, how: str) -> str:
    """Make a snapshot unreadable; what the copy calls it then."""
    name = snapshot_id.removeprefix("sha256:")
    manifest = _root(store) / manifest_key(snapshot_id)
    if how == "corrupt":
        manifest.write_bytes(b"{}")
    elif how == "unreadable":  # not a regular file, so nobody can read it
        manifest.unlink()
        manifest.mkdir()
    elif how == "missing":
        manifest.unlink()
    else:  # a folder that is not named by an ID
        new_name = ".renamed" if how == "hidden" else "renamed"
        manifest.parent.rename(manifest.parent.with_name(new_name))
        return "snapshots/entry that is not a folder of an ID"
    return f"snapshots/{name}"


_SPOILED = ["corrupt", "unreadable", "missing", "stray", "hidden"]


@pytest.mark.parametrize("spoil", _SPOILED)
@pytest.mark.parametrize(
    ("recorded", "how"),
    [(True, how) for how in [*_HOWS, "all"]]
    + [(False, how) for how in ["snapshot", "parents", "all"]],
)
def test_what_cannot_be_read_may_be_the_other_half(
    tmp_path: Path, store: LocalDirStore, recorded: bool, how: str, spoil: str
) -> None:
    only = _half(store, "start") if recorded else _publish(store, end=False)
    label = _spoil(store, _publish(store, text="lost"), spoil)
    targets, options = _select(store, how, only)

    result = copy_snapshots(targets, to=tmp_path / "new", store=store, **options)

    assert only in result.snapshot_ids
    _left(result, label)
    assert any("Copying cannot settle" in problem for problem in result.problems)
    assert "renamed" not in "".join(result.problems)


@pytest.mark.parametrize("how", _HOWS)
def test_a_whole_run_is_complete_beside_unrelated_leftovers(
    tmp_path: Path, store: LocalDirStore, how: str
) -> None:
    start, _ = _run(store, "one", server=_SERVER)
    _publish(store, text="loose")
    for spoil in _SPOILED:
        _spoil(store, _publish(store, text=spoil), spoil)
    targets, options = _select(store, how, start)

    result = copy_snapshots(targets, to=tmp_path / "new", store=store, **options)

    assert result.complete, result.problems


@pytest.mark.parametrize("how", _HOWS)
@pytest.mark.parametrize("phase", ["start", "end"])
def test_a_leftover_of_the_copied_phase_is_not_the_other_half(
    tmp_path: Path, store: LocalDirStore, phase: str, how: str
) -> None:
    only = _half(store, phase)
    _publish(store, end=phase == "end", text="loose")
    for hidden in (".DS_Store", ".tmp-0"):  # hidden files are not stray
        (_root(store) / "snapshots" / hidden).write_bytes(b"x")
    targets, options = _select(store, how, only)

    result = copy_snapshots(targets, to=tmp_path / "a", store=store, **options)

    assert result.complete, result.problems
    assert any(f"only its {phase} snapshot" in note for note in result.notes)


def test_all_says_a_folder_with_no_manifest_is_not_copied(
    tmp_path: Path, store: LocalDirStore
) -> None:
    _run(store, "one")
    lost = _publish(store, text="lost")
    label = _spoil(store, lost, "missing")

    result = copy_snapshots(to=tmp_path / "new", store=store, all_runs=True)

    assert result.problems == (
        f"{label}: a snapshot folder with no manifest, not copied (an interrupted "
        "write can leave one)",
    )


# ---- the run reference of a parent

_OTHER_SERVER = "experiment_run_" + "e5" * 16


def _child_of(store: Any, parent: str, run_ref: str | None) -> str:
    lineage = {"parent_snapshot_id": parent, "parent_run_ref": run_ref}
    snapshot = build_execution_snapshot(
        dataset=[{"input": {"q": f"{_CANARY} child"}, "expected": "b"}],
        trials=[],
        capture_git_metadata=False,
        lineage=lineage,
    )
    return publish_snapshot(store, snapshot, deadline=_FAR).manifest_digest


def _disagreement(found: Any) -> list[str]:
    return [n for n in found.notes if "run references recorded for" in n]


@pytest.mark.parametrize("local", [_SERVER, _OTHER_SERVER])
def test_history_shows_the_run_reference_the_child_recorded(
    store: LocalDirStore, local: str
) -> None:
    parent = _publish(store)
    _record(store, "one", "end", parent, local)
    child = _child_of(store, parent, _SERVER)

    found = snapshot_history(child, store=store)

    assert found.entries[1].server_run_id == _SERVER
    assert _disagreement(found) == [
        f"the run references recorded for snapshot {parent} disagree; the one "
        "recorded by the run started from it is shown"
    ] * (local != _SERVER)


def test_history_shows_the_local_reference_when_the_child_recorded_none(
    store: LocalDirStore,
) -> None:
    parent = _publish(store)
    _record(store, "one", "end", parent, _SERVER)

    found = snapshot_history(_child_of(store, parent, None), store=store)

    assert found.entries[1].server_run_id == _SERVER
    assert not _disagreement(found)


@pytest.mark.parametrize("claimed", [None, _SERVER])
def test_history_does_not_pick_between_two_local_records(
    store: LocalDirStore, claimed: str | None
) -> None:
    parent = _publish(store)
    _record(store, "one", "end", parent, _SERVER)
    _record(store, "two", "end", parent, _OTHER_SERVER)
    child = _child_of(store, parent, claimed)

    found = snapshot_history(child, store=store)

    assert found.entries[1].server_run_id == claimed
    assert len(_disagreement(found)) == 1
    shown = _cli("snapshot-log", child, "--store", store.locator())
    assert shown.exit_code == 0 and "run references recorded for" in shown.output


def test_log_says_an_unusable_checkout_file_leaves_no_parent(
    tmp_path: Path, store: LocalDirStore
) -> None:
    (tmp_path / CHECKOUT_FILE).write_bytes(b"damaged")
    lineage = read_checkout_parent(tmp_path)
    assert lineage is None
    snapshot = build_execution_snapshot(  # as a run's capture passes it on
        dataset=[{"input": {"q": _CANARY}, "expected": "b"}],
        trials=[],
        capture_git_metadata=False,
        lineage=lineage,
    )
    only = publish_snapshot(store, snapshot, deadline=_FAR).manifest_digest

    shown = _cli("snapshot-log", only, "--store", store.locator())

    assert "`traigent-checkout.json` could not be used" in shown.output


@pytest.mark.parametrize("damage", ["link", "file", "record folder"])
def test_any_damage_in_the_run_index_fails_a_copy_by_snapshot_id(
    tmp_path: Path, store: LocalDirStore, damage: str
) -> None:
    loose = _publish(store)
    runs = _root(store) / "runs"
    if damage == "link":
        (tmp_path / "elsewhere").mkdir()
        runs.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    elif damage == "file":
        runs.write_bytes(b"not a folder")
    else:  # a record folder's name on something that is not a folder
        runs.mkdir()
        (runs / ("e" * 64)).write_bytes(b"not a folder")

    result = copy_snapshots([loose], to=tmp_path / "new", store=store)

    assert result.snapshot_ids == (loose,) and not result.complete
    assert "may not have been copied" in result.problems[0]


# ---- the scan reads what the store reads


def _linked(path: Path, to: Path) -> None:
    """Move the file at ``path`` to ``to`` and leave a link to it."""
    to.parent.mkdir(parents=True, exist_ok=True)
    path.rename(to)
    path.symlink_to(to)


@pytest.mark.parametrize("where", ["inside", "outside", "nowhere"])
@pytest.mark.parametrize("name", ["runs/*/end.json", "snapshots/*/manifest.json"])
def test_a_linked_record_or_manifest_below_the_root_is_read(
    tmp_path: Path, store: LocalDirStore, name: str, where: str
) -> None:
    _run(store, "one")
    path = sorted(_root(store).glob(name))[0]
    if where == "inside":
        _linked(path, _root(store) / "kept" / "object")
    elif where == "outside":
        _linked(path, tmp_path / "elsewhere" / "object")
    else:
        path.unlink()
        path.symlink_to(_root(store) / "kept" / "gone")

    listing = list_runs(store)
    result = copy_snapshots(["one"], to=tmp_path / "new", store=store)

    assert bool(listing.damaged) is (where != "inside")
    assert result.complete is (where == "inside")


# ---- a damaged record that could belong to what is copied


def _damage_elsewhere(store: LocalDirStore) -> None:
    folder = _root(store) / "runs" / ("f" * 64)
    folder.mkdir()
    (folder / "end.json").write_bytes(b"damaged")


def test_one_phase_and_damage_elsewhere_is_not_a_complete_copy(
    tmp_path: Path, store: LocalDirStore
) -> None:
    start = _publish(store, end=False)
    _record(store, "one", "start", start)
    _damage_elsewhere(store)

    result = copy_snapshots([start], to=tmp_path / "new", store=store)

    assert not result.complete
    assert "could belong to this run" in result.problems[0]


def test_a_named_server_run_without_a_readable_record_is_not_complete(
    tmp_path: Path, store: LocalDirStore
) -> None:
    start, end = _publish(store, end=False), _publish(store)
    for run_id, phase, snapshot_id in (("one", "start", start), ("one", "end", end)):
        record_run_snapshot(  # the server ID is named; nothing is stored under it
            store,
            run_id,
            phase,
            snapshot_id=snapshot_id,
            status="complete",
            reasons=(),
            server_run_id=_SERVER,
            deadline=_FAR,
        )
    alone = copy_snapshots([start], to=tmp_path / "a", store=store)
    assert alone.complete  # nothing is damaged
    server = _root(store) / "runs" / hashlib.sha256(_SERVER.encode()).hexdigest()
    server.mkdir()
    (server / "end.json").write_bytes(b"damaged")

    result = copy_snapshots([start], to=tmp_path / "b", store=store)

    assert not result.complete
    assert "could belong to this run" in result.problems[0]


def test_a_whole_run_is_complete_although_another_folder_is_damaged(
    tmp_path: Path, store: LocalDirStore
) -> None:
    start, _ = _run(store, "one", server=_SERVER)
    _damage_elsewhere(store)

    result = copy_snapshots([start], to=tmp_path / "new", store=store)

    assert result.complete, result.problems
    assert len(result.snapshot_ids) == 2


@pytest.mark.parametrize("target", ["snapshot", "all"])
def test_a_stray_entry_among_the_run_records_fails_no_copy(
    tmp_path: Path, store: LocalDirStore, target: str
) -> None:
    loose = _publish(store)
    (_root(store) / "runs" / "stray").mkdir(parents=True)

    result = copy_snapshots(
        [] if target == "all" else [loose],
        to=tmp_path / "new",
        store=store,
        all_runs=target == "all",
    )

    assert result.complete, result.problems
    assert list_runs(store).damaged


@pytest.mark.parametrize("to", ["itself", "folder", "file", "nowhere"])
def test_a_hidden_link_is_stray_and_is_not_followed(
    tmp_path: Path, store: LocalDirStore, to: str
) -> None:
    _run(store, "one")
    link = _root(store) / "snapshots" / ".link"
    target = link if to == "itself" else tmp_path / "elsewhere"
    if to == "folder":
        target.mkdir()
    elif to == "file":
        target.write_bytes(b"x")
    link.symlink_to(target)

    result = copy_snapshots(to=tmp_path / "new", store=store, all_runs=True)

    assert len(result.snapshot_ids) == 2
    assert result.problems == (
        "snapshots/entry that is not a folder of an ID: damaged, not copied",
    )


def test_all_of_a_store_that_holds_nothing_says_so(
    tmp_path: Path, store: LocalDirStore
) -> None:
    _root(store).mkdir(parents=True, exist_ok=True)

    result = copy_snapshots(to=tmp_path / "a", store=store, all_runs=True)
    done = _cli(
        "snapshot-copy",
        "--all",
        "--store",
        str(_root(store)),
        "--to",
        str(tmp_path / "b"),
    )

    assert not result.complete
    assert done.exit_code == 1, done.output
    assert "there was nothing to copy" in done.output
