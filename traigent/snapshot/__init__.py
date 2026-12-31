"""Customer-side execution snapshots.

Capture the dataset, configuration, agent and evaluator inputs of an
optimization into one verifiable bundle, and store it in storage you own.
Nothing here talks to Traigent: a snapshot is an unbound client declaration
("these bytes were captured"), not proof of what ran.
"""

from traigent.snapshot.capture import (
    EvaluatorInputs,
    build_execution_snapshot,
    serialize_example,
)
from traigent.snapshot.errors import SnapshotErrorCode, SnapshotStoreError
from traigent.snapshot.history import (
    RunListing,
    RunSummary,
    SnapshotHistory,
    SnapshotInfo,
    list_runs,
    snapshot_history,
)
from traigent.snapshot.manifest import (
    ExecutionSnapshot,
    LoadedSnapshot,
    UnavailableReason,
)
from traigent.snapshot.runs import RunEntries, RunEntry, lookup_run
from traigent.snapshot.store import (
    CAPTURE_PHASE_SECONDS,
    RESTORE_PHASE_SECONDS,
    CreateResult,
    SnapshotRef,
    SnapshotStore,
    SnapshotVerification,
    load_snapshot,
    publish_snapshot,
    verify_snapshot,
)
from traigent.snapshot.transfer import CopyResult, copy_snapshots
from traigent.snapshot.values import (
    decode_value,
    rebuild_config_space,
    rebuild_settings,
)

__all__ = [
    "CAPTURE_PHASE_SECONDS",
    "RESTORE_PHASE_SECONDS",
    "CopyResult",
    "CreateResult",
    "EvaluatorInputs",
    "ExecutionSnapshot",
    "LoadedSnapshot",
    "RunEntries",
    "RunEntry",
    "RunListing",
    "RunSummary",
    "SnapshotErrorCode",
    "SnapshotHistory",
    "SnapshotInfo",
    "SnapshotRef",
    "SnapshotStore",
    "SnapshotStoreError",
    "SnapshotVerification",
    "UnavailableReason",
    "build_execution_snapshot",
    "copy_snapshots",
    "decode_value",
    "list_runs",
    "load_snapshot",
    "lookup_run",
    "publish_snapshot",
    "rebuild_config_space",
    "rebuild_settings",
    "serialize_example",
    "snapshot_history",
    "verify_snapshot",
]
