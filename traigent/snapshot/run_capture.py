"""Snapshots of one optimization run: before the first trial and after the run.

:class:`PlainSnapshotRun` is what ``ExecutionOptions.snapshot_store`` alone
does. The capture is local, never raises into the run, and reports how much it
captured as a status plus closed reason codes (:func:`snapshot_status`).
Certificate mode (``traigent.certification``) reuses the same capture and drift
comparison and adds its own refusals. A connected run sends the snapshot IDs
(``traigent.core.run_snapshot_links``); nothing here sends anything.
"""

from __future__ import annotations

import json
import logging
import math
import os
import stat
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast

from traigent.core.cost_enforcement import (
    DEFAULT_COST_LIMIT_USD,
    resolve_fallback_trial_limit,
)
from traigent.identity.run import _resolve_agent_id
from traigent.security.redaction import is_credential_key_name
from traigent.snapshot import capture
from traigent.snapshot.backends.local import LocalDirStore
from traigent.snapshot.capture import (
    EvaluatorInputs,
    build_execution_snapshot,
    with_settings,
)
from traigent.snapshot.completeness import (
    INPUT_CHANGED,
    REASON_CODES,
    START_NOT_CAPTURED,
    snapshot_reasons,
    status_of,
)
from traigent.snapshot.errors import SnapshotStoreError
from traigent.snapshot.lineage import read_checkout_parent
from traigent.snapshot.manifest import ExecutionSnapshot
from traigent.snapshot.runs import SERVER_RUN_RE, record_run_snapshot
from traigent.snapshot.store import (
    CAPTURE_PHASE_SECONDS,
    SnapshotRef,
    call_within,
    publish_snapshot,
)
from traigent.snapshot.values import encode_value
from traigent.utils.bounded_read import loads_stored_json
from traigent.utils.env_config import (
    is_mock_llm,
    is_strict_cost_accounting,
    is_truthy,
    strict_cost_accounting_origin,
)
from traigent.utils.snapshot_default import SNAPSHOTS_ENV, default_snapshot_folder

logger = logging.getLogger(__name__)

__all__ = [
    "REASON_CODES",
    "PlainSnapshotRun",
    "RunInputs",
    "default_snapshot_run",
    "input_states",
    "inputs_changed",
    "open_default_store",
    "run_settings",
    "snapshot_status",
    "status_as_indexed",
]

_SOURCE_PREFIXES = ("agent/source/", capture.EVALUATOR_SOURCE_PREFIX)
_INPUT_PREFIXES = (
    "agent/",
    "evaluator/",
    capture.LOCK_PATH,
    capture.PROJECT_PREFIX,
)
#: Run options stored in ``run/settings.json``. Any other option a run uses, or a
#: value that cannot be stored, marks the settings as not fully captured.
_STORED_OPTIONS = frozenset(
    {
        "auto_override_frameworks",
        "cache_policy",
        "config_param",
        "cost_approved",
        "cost_limit",
        "default_config",
        "effectuation",
        "estimated_calls_per_example",
        "example_timeout",
        "execution_mode",
        "framework_targets",
        "injection_mode",
        "invocations_per_example",
        "max_examples",
        "max_grid_combinations",
        "max_total_examples",
        "metric_include_pruned",
        "metric_limit",
        "metric_name",
        "offline",
        "order",
        "parameter_order",
        "plateau_epsilon",
        "plateau_window",
        "samples_include_pruned",
        "seed_configs",
        "semantic_saturation",
        "smart_pruning",
        "task_type",
        "tie_breakers",
        "warm_start_from",
        "winner_stability_reps",
    }
)
#: Options holding the user's own configurations: stored only if exact.
_EXACT_OPTIONS = ("default_config", "seed_configs")
#: Text under a key named like this is never stored (nor is any URL).
_UNSTORED_KEY_WORDS = ("url", "uri", "header", "endpoint")
_UNSTORABLE = "unstorable setting"


def snapshot_status(snapshot: ExecutionSnapshot) -> tuple[str, tuple[str, ...]]:
    """``(status, reasons)`` of one snapshot: "complete" only with no reasons."""
    reasons = snapshot_reasons(snapshot.manifest, snapshot.parts)
    return status_of(reasons), reasons


def with_start_gaps(
    start_reasons: tuple[str, ...], end: tuple[str, tuple[str, ...]]
) -> tuple[str, tuple[str, ...]]:
    """The end ``(status, reasons)`` including what the start capture lacked.

    A gap at the start stays one, even when the end capture no longer has it.
    ``TRIALS_NOT_CAPTURED`` is not carried: the start has no trials.
    """
    status, reasons = end
    merged = {*reasons, *start_reasons} - ({"TRIALS_NOT_CAPTURED"} - set(reasons))
    return ("partial" if merged else status), tuple(sorted(merged))


def _is_input(path: str) -> bool:
    if path == capture.GIT_DIFF_PATH:
        return False
    return path in (
        capture.DATASET_PATH,
        capture.CONFIG_SPACE_PATH,
        capture.SETTINGS_PATH,
        capture.PACKAGES_PATH,
        capture.GIT_PATH,
    ) or path.startswith(_INPUT_PREFIXES)


def _unstored_code_states(path: str, found: Any) -> dict[str, tuple[str, str]]:
    states: dict[str, tuple[str, str]] = {}
    # Named as source files: one imported during the run is no change.
    for name, digest in found["modules"].items():
        states[f"{_SOURCE_PREFIXES[0]}{path}:{name}"] = ("present", str(digest))
    # A declaration is the caller's: added, removed or edited is a change.
    for name, digest in found["declared"].items():
        states[f"{path}:{name}"] = ("present", str(digest))
    return states


def input_states(snapshot: ExecutionSnapshot) -> dict[str, tuple[str, str]]:
    """The state of every captured input that must not change during a run.

    Of git only the commit counts: a snapshot store inside the project, or a
    file the run writes, changes the working tree but is no input.
    """
    states: dict[str, tuple[str, str]] = {}
    for path, entry in snapshot.manifest["parts"].items():
        if not _is_input(path):
            continue
        if path == capture.UNSTORED_CODE_PATH and "sha256" in entry:
            states.update(
                _unstored_code_states(path, loads_stored_json(snapshot.parts[path]))
            )
            continue
        if entry.get("status") == "unavailable":
            states[path] = ("unavailable", str(entry["reason"]))
        elif path == capture.GIT_PATH:
            states[path] = (
                "present",
                loads_stored_json(snapshot.parts[path])["commit"],
            )
        elif path == capture.SETTINGS_PATH:
            settings = loads_stored_json(snapshot.parts[path])
            settings.pop("algorithm_ran", None)
            states[path] = ("present", json.dumps(settings, sort_keys=True))
        else:
            states[path] = ("present", str(entry["sha256"]))
    return states


def inputs_changed(
    before: Mapping[str, tuple[str, str]], after: Mapping[str, tuple[str, str]]
) -> bool:
    """True when an input captured at the start differs at the end.

    Takes the :func:`input_states` of the two captures. A helper module that only
    the end capture sees was imported during the run; it is not by itself a
    change, and the end snapshot holds it.
    """
    return any(
        before.get(path) != after.get(path)
        for path in before.keys() | after.keys()
        if path in before or not path.startswith(_SOURCE_PREFIXES)
    )


def _checked_items(value: Mapping[Any, Any]) -> Iterator[tuple[str, Any]]:
    """The items of a mapping; refuses text under a sensitive key name."""
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(_UNSTORABLE)  # no-echo-ok: fixed text
        named = is_credential_key_name(key) or any(
            word in key.lower() for word in _UNSTORED_KEY_WORDS
        )
        if named and not isinstance(item, (bool, int, float, type(None))):
            raise ValueError(_UNSTORABLE)  # no-echo-ok: fixed text
        yield key, item


def _marked(stored: dict[str, Any]) -> dict[str, Any]:
    """``stored``, wrapped when it looks like the form of a tuple or a wrapper."""
    if len(stored) == 1 and ("__tuple__" in stored or "__dict__" in stored):
        return {"__dict__": stored}
    return stored


def _storable(value: Any) -> Any:
    """``value`` as plain JSON; ``TypeError``/``ValueError`` when it must not be."""
    # By type alone first: a user's own class would run its code when read.
    module = str(type(value).__module__).split(".")[0]
    if module not in ("builtins", "traigent"):
        raise TypeError(_UNSTORABLE)  # no-echo-ok: fixed text
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, str) and "://" not in value:
        return value
    if isinstance(value, list):
        return [_storable(item) for item in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_storable(item) for item in value]}
    if isinstance(value, Mapping):
        return _marked({key: _storable(item) for key, item in _checked_items(value)})
    if is_dataclass(value) and not isinstance(value, type):
        return _storable(asdict(value))
    if hasattr(value, "model_dump"):
        return _storable(value.model_dump())
    raise TypeError(_UNSTORABLE)  # no-echo-ok: fixed text


def _stored_options(used: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """The options that can be stored, and whether any other was left out."""
    options: dict[str, Any] = {}
    omitted = False
    for name, value in used.items():
        if value is None:
            continue
        if name not in _STORED_OPTIONS:
            omitted = True
            continue
        try:
            options[name] = _storable(value)
            if name in _EXACT_OPTIONS:
                encode_value(value)  # refuses what would be converted
        except (TypeError, ValueError, RecursionError):
            omitted = True
    return options, omitted


def run_settings(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """The stored ``run/settings.json``: only named, non-secret run settings.

    ``omitted_options`` is true when the run used an option that is not stored.
    Its name and value are recorded nowhere.
    """
    if raw is None:
        return None
    kwargs = dict(raw.get("algorithm_kwargs") or {})
    seed = kwargs.pop("random_seed", None)
    alias = kwargs.pop("seed", None)
    seed = alias if seed is None else seed
    seed_omitted = seed is not None and not isinstance(seed, (int, str))

    used = dict(raw.get("options") or {})
    used.update({name: v for name, v in kwargs.items() if v is not None})
    options, options_omitted = _stored_options(used)
    omitted = seed_omitted or options_omitted

    objectives: list[Any] = list(raw.get("objectives") or ())
    schema = getattr(raw.get("objective_schema"), "objectives", None)
    if schema:
        try:
            objectives = [_storable(objective) for objective in schema]
        except (TypeError, ValueError, RecursionError):
            omitted = True
    return {
        "algorithm": raw.get("algorithm"),
        "max_trials": raw.get("max_trials"),
        # An explicit count waives the unknown-cost trial cap; a default does not.
        "max_trials_explicit": bool(raw.get("max_trials_explicit")),
        "timeout": raw.get("timeout"),
        "objectives": objectives,
        "random_seed": seed if isinstance(seed, (int, str)) else None,
        "parallel": dict(raw.get("parallel") or {}),
        "options": options,
        "omitted_options": omitted or raw.get("limits", {}) is None,
        "limits": raw.get("limits") or {},
    }


#: Environment variables whose JSON or file content changes reported costs.
#: Their values are not stored, so a run that sets one is reported.
_UNSTORED_ENVIRONMENT = (
    "TRAIGENT_CUSTOM_MODEL_PRICING_FILE",
    "TRAIGENT_CUSTOM_MODEL_PRICING_JSON",
    "TRAIGENT_LITELLM_LIVE_PRICES",
)


def _effective_limits() -> dict[str, Any] | None:
    """What the environment sets for a run, as numbers, flags and fixed words.

    Never an environment string. ``None`` when a value cannot be told.
    """
    if any(os.environ.get(name, "").strip() for name in _UNSTORED_ENVIRONMENT):
        return None
    try:
        raw_limit = os.environ.get("TRAIGENT_RUN_COST_LIMIT", "").strip()
        cost_limit = (
            float(raw_limit.removeprefix("$")) if raw_limit else DEFAULT_COST_LIMIT_USD
        )
        retries = os.environ.get("TRAIGENT_VENDOR_MAX_RETRIES", "").strip()
        comparability = os.environ.get("TRAIGENT_COMPARABILITY_MODE", "warn")
        comparability = comparability.strip().lower()
        if not math.isfinite(cost_limit):
            return None
        return {
            "run_cost_limit_usd": cost_limit,
            "cost_approved": os.environ.get("TRAIGENT_COST_APPROVED", "").lower()
            == "true",
            "fallback_trial_limit": resolve_fallback_trial_limit(),
            "require_cost_tracking": is_truthy(
                os.environ.get("TRAIGENT_REQUIRE_COST_TRACKING")
            ),
            # Only what the environment says (``None``: unset). The default a
            # cost objective sets for the run follows from the objectives.
            "strict_cost_accounting": is_strict_cost_accounting()
            if strict_cost_accounting_origin() == "env"
            else None,
            "strict_metrics_nulls": is_truthy(
                os.environ.get("TRAIGENT_STRICT_METRICS_NULLS")
            ),
            "vendor_max_retries": int(retries) if retries else 0,
            "comparability_mode": comparability
            if comparability in ("legacy", "warn", "strict")
            else "warn",
            "mock_llm": is_mock_llm(),
        }
    except ValueError:
        return None


@dataclass
class RunInputs:
    """Local references to what one run uses; captured twice. Never serialized."""

    dataset: Any = field(repr=False)
    configuration_space: Any = field(repr=False)
    agent: Callable[..., Any] = field(repr=False)
    evaluator: EvaluatorInputs = field(repr=False)
    agent_key: str | None = field(default=None, repr=False)
    settings: dict[str, Any] | None = field(default=None, repr=False)
    capture_uncommitted_files: bool = True
    #: The store's limit. ``None``: publishing refuses what does not fit.
    max_part_bytes: int | None = None
    #: The checkout file is read once, here, before the start capture; the start
    #: and end snapshots and the start link all say the same.
    lineage: dict[str, str | None] | None = field(
        default_factory=read_checkout_parent, repr=False
    )

    def __post_init__(self) -> None:
        if self.settings is None:
            return
        # The run takes entries out of these mappings as it goes; keep what it
        # started with. A value changed in place still shows at the end.
        settings = {**self.settings, "limits": _effective_limits()}
        for name in ("algorithm_kwargs", "options", "parallel"):
            settings[name] = dict(settings.get(name) or {})
        self.settings = settings

    @property
    def parent_run_ref(self) -> str | None:
        return None if self.lineage is None else self.lineage["parent_run_ref"]

    def build(self, *, result: Any = None) -> ExecutionSnapshot:
        """Capture before the first trial, or with ``result`` after the run."""
        raw = self.settings
        if result is not None and raw is not None:
            # Read again: a limit changed while the run went on is a change.
            raw = {**raw, "limits": _effective_limits()}
        settings = run_settings(raw)
        config, trials, selected = None, None, None
        best = getattr(result, "best_config", None)
        if result is not None:
            trials = result.trials
            selected = (getattr(result, "metadata", None) or {}).get("best_trial_id")
            # A winner that is not plain data is reported by the capture.
            if issubclass(type(best), dict) and dict.__len__(
                cast("dict[str, Any]", best)
            ):
                config = best
            if settings is not None:
                settings["algorithm_ran"] = _algorithm_name(
                    getattr(result, "algorithm", None)
                )
        return build_execution_snapshot(
            dataset=self.dataset,
            config=config,
            config_space=self.configuration_space,
            agent=self.agent,
            agent_id=_resolve_agent_id(self.agent_key, self.agent)[0],
            evaluator=self.evaluator,
            settings=settings,
            trials=trials,
            trials_pending=result is None,
            selected_trial_id=selected,
            winner_expected=config is not None,
            capture_uncommitted_files=self.capture_uncommitted_files,
            max_part_bytes=self.max_part_bytes,
            lineage=self.lineage,
        )


def _winner_key(best: Any) -> str:
    """Tells one winning configuration from another without calling its code."""
    try:
        return json.dumps(encode_value(best))
    except (TypeError, ValueError, RecursionError):
        return f"object {id(best)}"


#: Optimizers whose sequence the stored settings determine. Any other one (the
#: cloud-guided optimizer, a registered one of your own) leaves what ran unknown.
_ALGORITHM_NAMES = {
    "GridSearchOptimizer": "grid",
    "RandomSearchOptimizer": "random",
}


def _algorithm_name(optimizer: Any) -> str | None:
    return _ALGORITHM_NAMES.get(str(optimizer))


def index_run_snapshot(
    store: Any,
    run_id: Any,
    phase: str,
    ref: SnapshotRef | None,
    status: str,
    reasons: tuple[str, ...],
    server_run_id: str | None = None,
    *,
    deadline: float,
) -> bool:
    """Record ``ref`` in the run index under each ID of the run. Never raises.

    ``False`` when a record could not be written, also on a second try.
    """
    if ref is None:
        return True
    indexed = True
    for key in (run_id, server_run_id):
        if not isinstance(key, str) or not key:
            continue
        record = partial(
            record_run_snapshot,
            store,
            key,
            phase,
            snapshot_id=ref.manifest_digest,
            status=status,
            reasons=reasons,
            server_run_id=server_run_id,
            deadline=deadline,
        )
        try:
            try:
                record()
            except Exception:
                record()
        except Exception:
            indexed = False
            # Content-free on purpose; the snapshot itself is stored.
            logger.warning(  # no-echo-ok: a manifest digest
                "Execution snapshot %s was not indexed; the run continues. "
                "`traigent checkout %s` still works (add --store if it is not "
                "in the default folder).",
                ref.manifest_digest,
                ref.manifest_digest,
            )
    return indexed


def status_as_indexed(status: str, indexed: bool) -> str:
    """A run whose snapshot the index cannot give back is not ``complete``."""
    return "partial" if status == "complete" and not indexed else status


def usable_server_run_id(value: Any) -> str | None:
    """``value`` when it is an ID the server can be asked about, else ``None``."""
    if isinstance(value, str) and SERVER_RUN_RE.fullmatch(value):
        return value
    return None


@dataclass
class PlainSnapshotRun:
    """Start and end snapshots of one run. Never raises into the run."""

    #: A plain snapshot never declares certificate intent.
    g1_required: ClassVar[bool] = False
    g1_pending: ClassVar[bool] = False

    #: ``None``: the default folder could not be used.
    store: Any
    capture_uncommitted_files: bool = True
    #: The default folder, to say once where snapshots go.
    default_folder: str | None = field(default=None, repr=False)
    _inputs: RunInputs | None = field(default=None, repr=False)
    # Only digests and codes of the start capture are kept, never its bytes.
    _start_states: dict[str, tuple[str, str]] | None = field(default=None, repr=False)
    _start_status: tuple[str, tuple[str, ...]] = field(
        default=("unavailable", ()), repr=False
    )
    _start_ref: SnapshotRef | None = field(default=None, repr=False)
    #: A warning about a failed capture was logged.
    _warned: bool = field(default=False, repr=False)
    # The end capture, taken once before the session is finalized.
    _end: tuple[Any, SnapshotRef | None, str, tuple[str, ...]] | None = field(
        default=None, repr=False
    )
    start_link_status: str | None = field(default=None, repr=False)
    #: That outcome with the answer's HTTP status: the same failure is said once.
    start_link_settled: tuple[str | None, int | None] | None = field(
        default=None, repr=False
    )
    #: What the start phase has left of its time for its index records.
    _start_left: float = field(default=CAPTURE_PHASE_SECONDS, repr=False)
    #: What the start link is sent with; both phases are indexed under it.
    _server_run_id: str | None = field(default=None, repr=False)
    _start_indexed: bool = field(default=True, repr=False)
    _end_indexed: bool = field(default=True, repr=False)
    #: The end link request of this attempt, so it is sent once.
    end_delivery: Any = field(default=None, repr=False)
    sends_end_link: ClassVar[bool] = True

    @property
    def parent_run_ref(self) -> str | None:
        """The run this one was restored from, as the start snapshot records it."""
        return None if self._inputs is None else self._inputs.parent_run_ref

    def index_start(self, run_id: str, server_run_id: Any = None) -> None:
        """Index the start snapshot under the run's ID and its server ID."""
        self._server_run_id = usable_server_run_id(server_run_id)
        self._start_indexed = index_run_snapshot(
            self.store,
            run_id,
            "start",
            self._start_ref,
            *self._start_status,
            server_run_id=self._server_run_id,
            # Time between the capture and this call is not the store's.
            deadline=time.monotonic() + self._start_left,
        )

    def reset_end(self) -> None:
        """Forget the end capture of an earlier attempt of this run."""
        self._end = None
        self.end_delivery = None

    def start_link(self) -> tuple[str, str, tuple[str, ...]] | None:
        """``(snapshot_id, status, reasons)`` of the start capture, if it worked."""
        if self._start_ref is None:
            return None
        return (self._start_ref.manifest_digest, *self._start_status)

    def end_link(self, result: Any) -> tuple[str, str, tuple[str, ...]] | None:
        """Capture the end now; ``(snapshot_id, status, reasons)`` if it worked."""
        self.capture_end(result)
        if self._end is None or self._end[1] is None:
            return None
        return (self._end[1].manifest_digest, self._end[2], self._end[3])

    def _warn_unavailable(self, error: Exception | None = None) -> None:
        if not self._warned:
            # Content-free on purpose: no exception text, type or traceback;
            # of a store error only its closed code.
            code = ""
            if isinstance(error, SnapshotStoreError):
                code = f" ({error.code.value})"
            logger.warning(  # no-echo-ok: a closed code
                "Execution snapshot unavailable%s; the run continues.", code
            )
        self._warned = True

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
    ) -> None:
        """Capture before the first trial (``offline`` changes nothing here)."""
        del offline  # same call as the certificate run, which does use it
        if self.store is None:
            self._warn_unavailable()
            return
        self._inputs = RunInputs(
            dataset,
            configuration_space,
            agent,
            evaluator,
            agent_key,
            settings,
            self.capture_uncommitted_files,
        )
        deadline = time.monotonic() + CAPTURE_PHASE_SECONDS
        try:
            self._inputs.max_part_bytes = self.store.max_object_bytes
            start = self._inputs.build()
            ref = publish_snapshot(self.store, start, deadline=deadline)
            self._start_left = max(0.0, deadline - time.monotonic())
            self._start_states = input_states(start)
            self._start_status = snapshot_status(start)
        except Exception as error:
            # The end is captured and recorded all the same.
            self._warn_unavailable(error)
        else:
            self._start_ref = ref
            _announce(self.default_folder)

    def capture_end(self, result: Any) -> None:
        """Capture and publish the end snapshot of ``result``. Never raises.

        A second call for unchanged trials and best configuration keeps the first
        snapshot, so one run has one end snapshot ID.
        """
        end_ref: SnapshotRef | None = None
        status = "unavailable"
        reasons: tuple[str, ...] = ()
        key: Any = None
        changed = False
        deadline = time.monotonic() + CAPTURE_PHASE_SECONDS
        try:
            if self._inputs is None:
                raise RuntimeError("capture_s0 was not called")
            best = getattr(result, "best_config", None)
            key = (
                _winner_key(best),
                tuple((t.trial_id, str(t.status)) for t in result.trials),
            )
            if self._end is not None and self._end[0] == key:
                return
            end = self._inputs.build(result=result)
            if self._start_states is not None and inputs_changed(
                self._start_states, input_states(end)
            ):
                end = with_settings(
                    end,
                    {"input_changed_during_run": True},
                    max_part_bytes=self._inputs.max_part_bytes,
                )
                changed = True
            end_ref = publish_snapshot(self.store, end, deadline=deadline)
            status, reasons = snapshot_status(end)
            # A snapshot without stored settings cannot carry the finding itself.
            if changed:
                status = "partial"
                reasons = tuple(sorted({*reasons, INPUT_CHANGED}))
            status, reasons = with_start_gaps(self._start_status[1], (status, reasons))
        except Exception as error:
            self._warn_unavailable(error)
            end_ref, status, reasons = None, "unavailable", ()
        else:
            run_id = getattr(result, "optimization_id", None)
            self._end_indexed = index_run_snapshot(
                self.store,
                run_id,
                "end",
                end_ref,
                status,
                reasons,
                server_run_id=self._server_run_id,
                deadline=deadline,
            )
        self._end = (key, end_ref, status, reasons)

    def capture_s1(self, result: Any) -> None:
        """Attach the local-only handles to ``result``, capturing the end if needed."""
        if self._end is None:
            self.capture_end(result)
        _, end_ref, status, reasons = self._end or (None, None, "unavailable", ())
        result.snapshot_start_ref = self._start_ref
        start_status, result.snapshot_start_reasons = self._start_status
        result.snapshot_start_status = status_as_indexed(
            start_status, self._start_indexed
        )
        result.snapshot_ref = end_ref
        # Local only: the record and the link keep the end's own status.
        if self._start_ref is None and end_ref is not None:
            status = "partial"
            reasons = tuple(sorted({*reasons, START_NOT_CAPTURED}))
        result.snapshot_status = status_as_indexed(
            status, self._start_indexed and self._end_indexed
        )
        result.snapshot_reasons = reasons


_announced = False


def _announce(folder: str | None) -> None:
    """Once per process: where default snapshots go and how to turn them off."""
    global _announced
    if folder is None or _announced:
        return
    _announced = True
    logger.info(  # no-echo-ok: a constant name, never the folder
        "Execution snapshots are stored on this machine, in the execution-snapshots "
        "folder of the SDK's local storage (result.snapshot_ref.locator gives the "
        "path). To turn this off set %s=off or "
        "ExecutionOptions(snapshot_store=False).",
        SNAPSHOTS_ENV,
    )


def _make_private(folder: Path) -> None:
    """Narrow an existing default folder of this user to 0700 (POSIX only)."""
    if os.name == "nt":
        return
    info = folder.stat()
    if info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) & 0o077:
        folder.chmod(0o700)


def open_default_store(local_storage_path: str | None) -> LocalDirStore:
    """The default folder as a store, private and ignored by git.

    A folder that is itself a symbolic link is refused (``OSError``): content
    must not follow it elsewhere.
    """
    # A folder on a network share can stall in any of these calls.
    deadline = time.monotonic() + CAPTURE_PHASE_SECONDS
    return call_within(lambda: _open_default(local_storage_path, deadline), deadline)


def _open_default(local_storage_path: str | None, deadline: float) -> LocalDirStore:
    folder = default_snapshot_folder(local_storage_path)
    if folder.is_symlink():
        raise OSError("the default snapshot folder is a symbolic link")
    store = LocalDirStore(folder)
    _make_private(folder)
    # Not read first: a special file at that name must not block the run.
    if not os.path.lexists(folder / ".gitignore"):
        store.create_if_absent(".gitignore", b"*\n", deadline=deadline)
    return store


def default_snapshot_run(
    local_storage_path: str | None, capture_uncommitted_files: bool
) -> PlainSnapshotRun:
    """The snapshot run of a run given no store. Never raises.

    The folder ignores itself in git, so a store inside the project is neither
    untracked content nor a change of it.
    """
    try:
        store = open_default_store(local_storage_path)
        folder = str(default_snapshot_folder(local_storage_path))
    except Exception:  # silent-ok: the run says "unavailable" and warns once
        return PlainSnapshotRun(None, capture_uncommitted_files)
    return PlainSnapshotRun(store, capture_uncommitted_files, folder)
