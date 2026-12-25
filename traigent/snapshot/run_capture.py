"""Snapshots of one optimization run: before the first trial and after the run.

:class:`PlainSnapshotRun` is what ``ExecutionOptions.snapshot_store`` alone
does. It is entirely local, never raises into the run, and reports how much it
captured as a status plus closed reason codes (:func:`snapshot_status`).
Certificate mode (``traigent.certification``) reuses the same capture and drift
comparison and adds its own refusals.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, ClassVar

from traigent.identity.run import _resolve_agent_id
from traigent.security.redaction import is_credential_key_name
from traigent.snapshot import capture
from traigent.snapshot.capture import EvaluatorInputs, build_execution_snapshot
from traigent.snapshot.manifest import ExecutionSnapshot, UnavailableReason
from traigent.snapshot.store import SnapshotRef, publish_snapshot

logger = logging.getLogger(__name__)

__all__ = [
    "REASON_CODES",
    "PlainSnapshotRun",
    "RunInputs",
    "input_states",
    "inputs_changed",
    "run_settings",
    "snapshot_status",
]

INPUT_CHANGED = "INPUT_CHANGED_DURING_RUN"

#: Every code ``result.snapshot_reasons`` may hold. Closed list.
REASON_CODES = frozenset(
    {
        "AGENT_SOURCE_UNAVAILABLE",
        "AGENT_STATE_UNAVAILABLE",
        "PROMPTS_NOT_CAPTURED",
        "TOOLS_NOT_CAPTURED",
        "DATASET_NOT_CAPTURED",
        "EVALUATOR_NOT_CAPTURED",
        "CONFIG_SPACE_NOT_CAPTURED",
        "TRIALS_NOT_CAPTURED",
        "SETTINGS_NOT_CAPTURED",
        "NO_LOCKFILE",
        "NO_SEED",
        "GIT_UNAVAILABLE",
        "UNCOMMITTED_CODE_NOT_CAPTURED",
        "UNTRACKED_FILES_NOT_CAPTURED",
        "SECRET_DETECTED",
        INPUT_CHANGED,
    }
)

_UNAVAILABLE_CODES = {
    capture.CALLABLE_PATH: "AGENT_SOURCE_UNAVAILABLE",
    capture.BOUND_STATE_PATH: "AGENT_STATE_UNAVAILABLE",
    "agent/assets/prompts.json": "PROMPTS_NOT_CAPTURED",
    "agent/assets/tool_definitions.json": "TOOLS_NOT_CAPTURED",
    capture.DATASET_PATH: "DATASET_NOT_CAPTURED",
    capture.CONFIG_SPACE_PATH: "CONFIG_SPACE_NOT_CAPTURED",
    capture.TRIALS_PATH: "TRIALS_NOT_CAPTURED",
    capture.SETTINGS_PATH: "SETTINGS_NOT_CAPTURED",
    # Always captured; the closed list has no code of their own for them.
    capture.RUNTIME_PATH: "SETTINGS_NOT_CAPTURED",
    capture.PACKAGES_PATH: "SETTINGS_NOT_CAPTURED",
    capture.GIT_PATH: "GIT_UNAVAILABLE",
    capture.GIT_DIFF_PATH: "UNCOMMITTED_CODE_NOT_CAPTURED",
}
_UNAVAILABLE_PREFIX_CODES = (
    ("agent/source/", "AGENT_SOURCE_UNAVAILABLE"),
    ("evaluator/", "EVALUATOR_NOT_CAPTURED"),
    (capture.LOCK_PATH, "NO_LOCKFILE"),
)
_SOURCE_PREFIXES = ("agent/source/", capture.EVALUATOR_SOURCE_PREFIX)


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
#: Text under a key named like this is never stored (nor is any URL).
_UNSTORED_KEY_WORDS = ("url", "uri", "header", "endpoint")


def _unavailable_code(path: str, reason: str) -> str | None:
    # A run without a winner has no selected configuration; nothing is missing.
    if reason == UnavailableReason.BUILTIN_EVALUATOR:
        # Fully identified by the SDK version and the objectives already stored.
        return None
    if path == capture.CONFIG_PATH:
        if reason == UnavailableReason.NOT_PROVIDED:
            return None
        return "CONFIG_SPACE_NOT_CAPTURED"
    if path in _UNAVAILABLE_CODES:
        return _UNAVAILABLE_CODES[path]
    for prefix, code in _UNAVAILABLE_PREFIX_CODES:
        if path.startswith(prefix):
            return code
    return None


def snapshot_status(
    snapshot: ExecutionSnapshot, *, start: bool = False
) -> tuple[str, tuple[str, ...]]:
    """``(status, reasons)`` of one snapshot: "complete" only with no reasons.

    ``start`` is the capture before the first trial, where no trials exist yet.
    """
    reasons: set[str] = set()
    for path, reason in snapshot.unavailable():
        if start and path == capture.TRIALS_PATH:
            continue
        if reason == UnavailableReason.SECRET_DETECTED:
            reasons.add("SECRET_DETECTED")
        code = _unavailable_code(path, reason)
        if code is not None:
            reasons.add(code)
    manifest = snapshot.manifest
    if capture.SOURCE_GAPS.intersection(manifest["snapshot_coverage"]["agent_gaps"]):
        reasons.add("AGENT_SOURCE_UNAVAILABLE")
    parts = snapshot.parts
    if capture.GIT_PATH in parts:
        git = json.loads(parts[capture.GIT_PATH])
        if git["dirty"] and capture.GIT_DIFF_PATH not in parts:
            reasons.add("UNCOMMITTED_CODE_NOT_CAPTURED")
        if git["untracked_files_excluded"] is None:
            reasons.add("GIT_UNAVAILABLE")
        elif git["untracked_files_excluded"]:
            reasons.add("UNTRACKED_FILES_NOT_CAPTURED")
    if capture.SETTINGS_PATH in parts:
        settings = json.loads(parts[capture.SETTINGS_PATH])
        if settings.get("random_seed") is None:
            reasons.add("NO_SEED")
        if settings.get("omitted_options"):
            reasons.add("SETTINGS_NOT_CAPTURED")
    return ("partial" if reasons else "complete"), tuple(sorted(reasons))


def input_states(snapshot: ExecutionSnapshot) -> dict[str, tuple[str, str]]:
    """The state of every dataset, config space, evaluator and agent part."""
    states: dict[str, tuple[str, str]] = {}
    for path, entry in snapshot.manifest["parts"].items():
        if path in (capture.GIT_PATH, capture.GIT_DIFF_PATH):
            continue
        if path in (capture.DATASET_PATH, capture.CONFIG_SPACE_PATH) or (
            path.startswith(("agent/", "evaluator/"))
        ):
            if entry.get("status") == "unavailable":
                states[path] = ("unavailable", str(entry["reason"]))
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


def _storable(value: Any) -> Any:
    """``value`` as plain JSON; ``TypeError``/``ValueError`` when it must not be."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, str) and "://" not in value:
        return value
    if isinstance(value, (list, tuple)):
        return [_storable(item) for item in value]
    if isinstance(value, Mapping):
        stored = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("unstorable setting")
            named = is_credential_key_name(key) or any(
                word in key.lower() for word in _UNSTORED_KEY_WORDS
            )
            if named and not isinstance(item, (bool, int, float, type(None))):
                raise ValueError("unstorable setting")
            stored[key] = _storable(item)
        return stored
    if is_dataclass(value) and not isinstance(value, type):
        return _storable(asdict(value))
    if hasattr(value, "model_dump"):
        return _storable(value.model_dump())
    raise TypeError("unstorable setting")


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
    omitted = seed is not None and not isinstance(seed, (int, str))

    used = dict(raw.get("options") or {})
    used.update({name: v for name, v in kwargs.items() if v is not None})
    options: dict[str, Any] = {}
    for name, value in used.items():
        if value is None:
            continue
        if name not in _STORED_OPTIONS:
            omitted = True
            continue
        try:
            options[name] = _storable(value)
        except (TypeError, ValueError, RecursionError):
            omitted = True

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
        "timeout": raw.get("timeout"),
        "objectives": objectives,
        "random_seed": seed if isinstance(seed, (int, str)) else None,
        "parallel": dict(raw.get("parallel") or {}),
        "options": options,
        "omitted_options": omitted,
    }


@dataclass
class RunInputs:
    """Local references to what one run uses; captured twice. Never serialized."""

    dataset: Any = field(repr=False)
    configuration_space: Any = field(repr=False)
    agent: Callable[..., Any] = field(repr=False)
    evaluator: EvaluatorInputs = field(repr=False)
    agent_key: str | None = field(default=None, repr=False)
    settings: dict[str, Any] | None = field(default=None, repr=False)

    def build(self, *, config: Any = None, trials: Any = None) -> ExecutionSnapshot:
        return build_execution_snapshot(
            dataset=self.dataset,
            config=config,
            config_space=self.configuration_space,
            agent=self.agent,
            agent_id=_resolve_agent_id(self.agent_key, self.agent)[0],
            evaluator=self.evaluator,
            settings=run_settings(self.settings),
            trials=trials,
        )


@dataclass
class PlainSnapshotRun:
    """Start and end snapshots of one run. Never raises into the run."""

    #: A plain snapshot never declares certificate intent.
    g1_required: ClassVar[bool] = False
    g1_pending: ClassVar[bool] = False

    store: Any
    _inputs: RunInputs | None = field(default=None, repr=False)
    # Only digests and codes of the start capture are kept, never its bytes.
    _start_states: dict[str, tuple[str, str]] | None = field(default=None, repr=False)
    _start_status: tuple[str, tuple[str, ...]] = field(
        default=("unavailable", ()), repr=False
    )
    _start_ref: SnapshotRef | None = field(default=None, repr=False)
    _failed: bool = field(default=False, repr=False)

    def _fail(self) -> None:
        if not self._failed:
            # Content-free on purpose: no exception text, type or traceback.
            logger.warning("Execution snapshot unavailable; the run continues.")
        self._failed = True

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
        self._inputs = RunInputs(
            dataset, configuration_space, agent, evaluator, agent_key, settings
        )
        try:
            start = self._inputs.build()
            self._start_ref = publish_snapshot(self.store, start)
            self._start_states = input_states(start)
            self._start_status = snapshot_status(start, start=True)
        except Exception:
            self._fail()

    def capture_s1(self, result: Any) -> None:
        """Capture after the run and attach the local-only handles to ``result``."""
        end_ref: SnapshotRef | None = None
        status = "unavailable"
        reasons: tuple[str, ...] = ()
        try:
            if self._inputs is None:
                raise RuntimeError("capture_s0 was not called")
            best = getattr(result, "best_config", None)
            end = self._inputs.build(
                config=dict(best) if isinstance(best, dict) and best else None,
                trials=result.trials,
            )
            end_ref = publish_snapshot(self.store, end)
            status, reasons = snapshot_status(end)
            if self._start_states is not None and inputs_changed(
                self._start_states, input_states(end)
            ):
                status = "partial"
                reasons = tuple(sorted({*reasons, INPUT_CHANGED}))
        except Exception:
            self._fail()
        if self._failed:
            status, reasons = "unavailable", ()
        result.snapshot_start_ref = self._start_ref
        result.snapshot_start_status, result.snapshot_start_reasons = self._start_status
        result.snapshot_ref = end_ref
        result.snapshot_status = status
        result.snapshot_reasons = reasons
