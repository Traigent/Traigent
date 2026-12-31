"""S0 / S1 capture for ``ExecutionOptions.snapshot_certificate`` (G1 client evidence).

S0 runs before any trial: it captures the dataset, evaluator and configuration
space, applies the presence rules, publishes the snapshot to the customer's
store and (for online G1) requires the Backend readiness probe to say
``available``. S1 runs on the terminal ``result.best_config`` of every
completion path, refuses on drift against S0, publishes the snapshot, writes the
local client-evidence file and attaches local-only handles to the result.

Everything here is local except the readiness probe, which sends no body. A
connected run sends the S0 snapshot ID (``traigent.core.run_snapshot_links``).
Failures raise :class:`~traigent.utils.exceptions.SnapshotBindingError`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

from traigent.certification.bind import BindError, check_g1_readiness
from traigent.certification.client_evidence import (
    ClientEvidenceError,
    LocalFileCustody,
    build_client_evidence,
)
from traigent.certification.transport import G1Transport
from traigent.snapshot import EvaluatorInputs, ExecutionSnapshot, publish_snapshot
from traigent.snapshot.run_capture import (
    RunInputs,
    index_run_snapshot,
    input_states,
    inputs_changed,
    snapshot_status,
    status_as_indexed,
    usable_server_run_id,
    with_start_gaps,
)
from traigent.snapshot.store import CAPTURE_PHASE_SECONDS
from traigent.utils.exceptions import SnapshotBindingError

logger = logging.getLogger(__name__)

__all__ = ["BIND_GUIDANCE", "SnapshotRun", "default_transport"]

#: Shown after a run that declared G1 intent. The deferral deadline is the
#: Backend's (default 7 days from run registration).
BIND_GUIDANCE = (
    "G1 evidence captured locally. Run `certify bind` before the "
    "deferral deadline (default 7 days) or the run's certificate stays plain."
)

_DATASET = "dataset/examples.jsonl"
_CONFIG = "config/config.json"
_CONFIG_SPACE = "config/config_space.json"
_EVALUATOR_PREFIX = "evaluator/"
#: Helper files of the evaluator: stored and drift-checked, not required.
_EVALUATOR_HELPER_PREFIX = "evaluator/source/"


def default_transport(
    api_key: str | None = None, *, no_egress: bool = False
) -> G1Transport:
    """The authenticated, egress-gated Backend transport (replaced in tests).

    ``api_key`` is the caller's explicit credential (e.g. ``traigent sync
    --api-key``); without it the client resolves the ambient one.
    """
    from traigent.certification.transport import BackendG1Transport
    from traigent.cloud.backend_client import BackendIntegratedClient

    return BackendG1Transport(
        BackendIntegratedClient(api_key=api_key, no_egress=no_egress)
    )


def _part_state(snapshot: ExecutionSnapshot, path: str) -> tuple[str, str | None]:
    entry = snapshot.manifest["parts"].get(path)
    if not isinstance(entry, dict):
        return ("absent", None)
    if entry.get("status") == "unavailable":
        return ("unavailable", str(entry.get("reason")))
    return ("present", str(entry.get("sha256")))


def _evaluator_states(snapshot: ExecutionSnapshot) -> dict[str, tuple[str, str | None]]:
    return {
        path: _part_state(snapshot, path)
        for path in sorted(snapshot.manifest["parts"])
        if path.startswith(_EVALUATOR_PREFIX)
        and not path.startswith(_EVALUATOR_HELPER_PREFIX)
    }


def _present(state: tuple[str, str | None]) -> bool:
    return state[0] == "present"


@dataclass
class SnapshotRun:
    """Per-run S0/S1 state. Holds local references only; nothing here is serialized."""

    store: Any
    capture_uncommitted_files: bool = True
    # Only digests and codes of the S0 capture are kept, never its bytes.
    _s0_states: dict[str, tuple[str, str]] | None = field(default=None, repr=False)
    _s0_status: tuple[str, tuple[str, ...]] = field(
        default=("unavailable", ()), repr=False
    )
    _s0_ref: Any = field(default=None, repr=False)
    #: What the S0 phase has left of its time for its index records.
    _s0_left: float = field(default=CAPTURE_PHASE_SECONDS, repr=False)
    _inputs: RunInputs | None = field(default=None, repr=False)
    #: True once S0 passed for an online run: run registration must declare G1.
    g1_required: bool = field(default=False, repr=False)
    #: True once S0 passed for an offline run: the local session is marked so a
    #: later sync registers with G1 intent after the readiness check.
    g1_pending: bool = field(default=False, repr=False)
    start_link_status: str | None = field(default=None, repr=False)
    #: That outcome with the answer's HTTP status: the same failure is said once.
    start_link_settled: tuple[str | None, int | None] | None = field(
        default=None, repr=False
    )
    _server_run_id: str | None = field(default=None, repr=False)
    #: Strict mode takes S1 only on the returned result, so it sends no end link.
    _start_indexed: bool = field(default=True, repr=False)
    sends_end_link: ClassVar[bool] = False

    @property
    def parent_run_ref(self) -> str | None:
        """The run this one was restored from, as the S0 snapshot records it."""
        return None if self._inputs is None else self._inputs.parent_run_ref

    def index_start(self, run_id: str, server_run_id: Any = None) -> None:
        """Index the S0 snapshot under the run's ID and its server ID."""
        self._server_run_id = usable_server_run_id(server_run_id)
        self._start_indexed = index_run_snapshot(
            self.store,
            run_id,
            "start",
            self._s0_ref,
            *self._s0_status,
            server_run_id=self._server_run_id,
            deadline=time.monotonic() + self._s0_left,
        )

    def reset_end(self) -> None:
        """Nothing to forget: S1 is taken only on the returned result."""

    def start_link(self) -> tuple[str, str, tuple[str, ...]] | None:
        """``(snapshot_id, status, reasons)`` of the S0 capture."""
        if self._s0_ref is None:
            return None
        return (self._s0_ref.manifest_digest, *self._s0_status)

    def end_link(self, result: Any) -> None:
        """No end link: S1 and its refusals stay where they are, after the run."""
        del result  # same call as the plain run, which does use it
        return None

    def capture_s0(
        self,
        *,
        dataset: Any,
        configuration_space: Any,
        agent: Callable[..., Any],
        evaluator: EvaluatorInputs,
        offline: bool,
        agent_key: str | None = None,
        settings: dict[str, Any] | None = None,
        transport_factory: Callable[[], G1Transport] | None = None,
    ) -> None:
        """Capture before dispatch; raise ``SnapshotBindingError`` before any spend."""
        self._inputs = RunInputs(
            dataset,
            configuration_space,
            agent,
            evaluator,
            agent_key,
            settings,
            self.capture_uncommitted_files,
        )
        try:
            snapshot = self._inputs.build()
        except Exception:
            raise SnapshotBindingError("SNAPSHOT_CAPTURE_FAILED") from None
        dataset_state = _part_state(snapshot, _DATASET)
        space_state = _part_state(snapshot, _CONFIG_SPACE)
        evaluators = _evaluator_states(snapshot)
        if (
            not _present(dataset_state)
            or not _present(space_state)
            or not evaluators
            or not all(_present(state) for state in evaluators.values())
        ):
            raise SnapshotBindingError("SNAPSHOT_INCOMPLETE")
        deadline = time.monotonic() + CAPTURE_PHASE_SECONDS
        try:
            start_ref = publish_snapshot(self.store, snapshot, deadline=deadline)
            self._s0_left = max(0.0, deadline - time.monotonic())
        except Exception:
            raise SnapshotBindingError("SNAPSHOT_CAPTURE_FAILED") from None
        if not offline:
            try:
                check_g1_readiness((transport_factory or default_transport)())
            except BindError:
                raise SnapshotBindingError("READINESS_UNAVAILABLE") from None
            except Exception:
                raise SnapshotBindingError("READINESS_UNAVAILABLE") from None
        self._s0_states = input_states(snapshot)
        self._s0_status = snapshot_status(snapshot)
        self._s0_ref = start_ref
        # Online and ready: declare G1 intent at run registration.
        self.g1_required = not offline
        # Offline capture cannot declare at registration: keep the intent locally.
        self.g1_pending = offline

    def capture_s1(self, result: Any, *, custody: Any = None) -> None:
        """Capture from the terminal ``result.best_config``; attach local-only handles."""
        if self._s0_states is None or self._inputs is None:
            raise SnapshotBindingError("SNAPSHOT_CAPTURE_FAILED", result=result)
        best_config = getattr(result, "best_config", None)
        if not isinstance(best_config, dict) or not best_config:
            raise SnapshotBindingError("NO_ELIGIBLE_WINNER", result=result)
        try:
            snapshot = self._inputs.build(result=result)
        except Exception:
            raise SnapshotBindingError(
                "SNAPSHOT_CAPTURE_FAILED", result=result
            ) from None
        if inputs_changed(self._s0_states, input_states(snapshot)):
            raise SnapshotBindingError("SNAPSHOT_INPUT_DRIFT", result=result)
        if not _present(_part_state(snapshot, _CONFIG)):
            raise SnapshotBindingError("SNAPSHOT_INCOMPLETE", result=result)
        deadline = time.monotonic() + CAPTURE_PHASE_SECONDS
        try:
            ref = publish_snapshot(self.store, snapshot, deadline=deadline)
        except Exception:
            raise SnapshotBindingError(
                "SNAPSHOT_CAPTURE_FAILED", result=result
            ) from None
        custody = custody if custody is not None else LocalFileCustody()
        try:
            evidence = build_client_evidence(snapshot, custody=custody)
        except ClientEvidenceError:
            raise SnapshotBindingError(
                "EVIDENCE_PERSIST_FAILED", result=result
            ) from None
        except Exception:
            raise SnapshotBindingError(
                "SNAPSHOT_CAPTURE_FAILED", result=result
            ) from None
        path = (
            custody.path_for(evidence.root_hex)
            if hasattr(custody, "path_for")
            else None
        )
        result.snapshot_start_ref = self._s0_ref
        result.snapshot_start_status, result.snapshot_start_reasons = self._s0_status
        result.snapshot_ref = ref
        result.snapshot_status, result.snapshot_reasons = with_start_gaps(
            self._s0_status[1], snapshot_status(snapshot)
        )
        result.client_evidence_path = path
        self.index_start(result.optimization_id, self._server_run_id)
        indexed = index_run_snapshot(
            self.store,
            result.optimization_id,
            "end",
            ref,
            result.snapshot_status,
            result.snapshot_reasons,
            server_run_id=self._server_run_id,
            deadline=deadline,
        )
        result.snapshot_start_status = status_as_indexed(
            cast(str, result.snapshot_start_status), self._start_indexed
        )
        result.snapshot_status = status_as_indexed(
            cast(str, result.snapshot_status), self._start_indexed and indexed
        )
        if self.g1_required:
            logger.warning(BIND_GUIDANCE)
