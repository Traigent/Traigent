"""From a run ID and the store to the run's snapshots, offline and after exit."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot.test_run_capture import _optimized, _run
from traigent.snapshot import SnapshotStoreError, lookup_run
from traigent.snapshot.backends import LocalDirStore

pytestmark = pytest.mark.usefixtures("run_env")


def _record(root: Path, run_id: str, phase: str) -> Path:
    digest = hashlib.sha256(run_id.encode()).hexdigest()
    return root / "runs" / digest / f"{phase}.json"


def test_a_local_run_is_found_by_its_run_id(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _run(_optimized(project, store))
    found = lookup_run(store, result.optimization_id)
    assert found.start is not None and found.end is not None
    assert (found.start.snapshot_id, found.start.status, found.start.reasons) == (
        result.snapshot_start_ref.manifest_digest,
        "complete",
        (),
    )
    assert found.end.snapshot_id == result.snapshot_ref.manifest_digest
    record = json.loads(
        _record(tmp_path / "store", result.optimization_id, "end").read_bytes()
    )
    assert set(record) == {
        "format",
        "phase",
        "snapshot_id",
        "status",
        "reasons",
        "server_run_id",
        "under_server_id",
    }
    assert record["server_run_id"] is None  # an offline run has none
    assert not any(
        result.optimization_id in path.as_posix()
        for path in (tmp_path / "store").rglob("*")
    )


def test_another_process_finds_the_run(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _run(_optimized(project, store))
    code = (
        "import sys\n"
        "from traigent.snapshot import lookup_run\n"
        "from traigent.snapshot.backends import LocalDirStore\n"
        "found = lookup_run(LocalDirStore(sys.argv[1]), sys.argv[2])\n"
        "print(found.start.snapshot_id, found.end.snapshot_id)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "store"), result.optimization_id],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.split()[-2:] == [
        result.snapshot_start_ref.manifest_digest,
        result.snapshot_ref.manifest_digest,
    ]


def test_an_unknown_run_has_no_snapshots(store: LocalDirStore) -> None:
    found = lookup_run(store, "no-such-run")
    assert (found.start, found.end) == (None, None)


def test_the_record_keeps_a_change_during_the_run(
    project: Any, store: LocalDirStore
) -> None:
    project.module.HOOK = lambda: (project.repo / "uv.lock").write_text(
        "version = 2\n", encoding="utf-8"
    )
    result = _run(_optimized(project, store))
    end = lookup_run(store, result.optimization_id).end
    assert end is not None and "INPUT_CHANGED_DURING_RUN" in end.reasons


def _rewrite(path: Path, **changes: Any) -> None:
    record = {**json.loads(path.read_bytes()), **changes}
    path.chmod(0o600)
    path.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())


def test_a_record_never_hides_what_the_manifest_lists_as_missing(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    (project.repo / "uv.lock").unlink()
    result = _run(_optimized(project, store))
    path = _record(tmp_path / "store", result.optimization_id, "end")
    _rewrite(path, status="complete", reasons=[])
    end = lookup_run(store, result.optimization_id).end
    assert end is not None
    assert end.status == "partial" and "NO_LOCKFILE" in end.reasons


@pytest.mark.parametrize(
    "changes",
    [
        {"format": "other"},
        {"phase": "start"},
        {"snapshot_id": "sha256:zz"},
        {"status": "complete", "reasons": ["NO_SEED"]},
        {"reasons": ["MADE_UP"], "status": "partial"},
        {"extra": 1},
    ],
)
def test_a_malformed_record_is_refused(
    project: Any, store: LocalDirStore, tmp_path: Path, changes: dict[str, Any]
) -> None:
    result = _run(_optimized(project, store))
    _rewrite(_record(tmp_path / "store", result.optimization_id, "end"), **changes)
    with pytest.raises(SnapshotStoreError):
        lookup_run(store, result.optimization_id)


def test_a_record_naming_the_other_phase_snapshot_is_refused(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _run(_optimized(project, store))
    _rewrite(
        _record(tmp_path / "store", result.optimization_id, "end"),
        snapshot_id=result.snapshot_start_ref.manifest_digest,
    )
    with pytest.raises(SnapshotStoreError):
        lookup_run(store, result.optimization_id)


def test_a_store_that_refuses_records_does_not_fail_the_run(
    project: Any, tmp_path: Path
) -> None:
    class NoRecords(LocalDirStore):
        def create_if_absent(self, key: str, data: bytes, **kwargs: Any) -> Any:
            if key.startswith("runs/"):
                raise RuntimeError("RECORD-CANARY")
            return super().create_if_absent(key, data, **kwargs)

    result = _run(_optimized(project, NoRecords(tmp_path / "store")))
    assert result.snapshot_status == "partial"
    assert result.snapshot_ref is not None


class _IndexRefused(LocalDirStore):
    """Refuses the first ``failures`` index writes of each listed phase."""

    def __init__(self, root: Path, failures: int, phases: tuple[str, ...]) -> None:
        super().__init__(root)
        self.failures = failures
        self.phases = phases
        self.refused: dict[str, int] = {}

    def create_if_absent(self, key: str, data: bytes, **kwargs: Any) -> Any:
        phase = key.rsplit("/", 1)[-1].removesuffix(".json")
        if key.startswith("runs/") and phase in self.phases:
            count = self.refused.get(key, 0)
            if count < self.failures:
                self.refused[key] = count + 1
                raise OSError("index refused")
        return super().create_if_absent(key, data, **kwargs)


@pytest.mark.parametrize("phase", ["start", "end"])
def test_an_index_write_that_fails_once_is_tried_again(
    project: Any, tmp_path: Path, phase: str
) -> None:
    store = _IndexRefused(tmp_path / "store", 1, (phase,))
    result = _run(_optimized(project, store))
    assert result.snapshot_status == "complete"
    found = lookup_run(store, result.optimization_id)
    assert found.start is not None and found.end is not None


@pytest.mark.parametrize("phase", ["start", "end"])
def test_a_run_that_cannot_be_indexed_is_not_complete(
    project: Any, tmp_path: Path, phase: str, caplog: pytest.LogCaptureFixture
) -> None:
    store = _IndexRefused(tmp_path / "store", 2, (phase,))
    result = _run(_optimized(project, store))
    assert result.snapshot_status == "partial"
    assert result.snapshot_reasons == ()
    assert result.snapshot_ref is not None
    assert "was not indexed" in caplog.text
    assert list(store.refused.values()) == [2]
