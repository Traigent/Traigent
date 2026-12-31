"""Load what a rerun needs from a folder that ``traigent checkout`` restored.

:func:`load_inputs` returns Python values in the form ``traigent.optimize`` and
``optimize()`` take. It reads only the data files named by the snapshot's
manifest, imports and runs nothing from the folder, and says which files were
edited since the restore (editing is allowed) and what you have to supply
yourself. When the snapshot does not hold something that decides the result, it
refuses to hand out rerun arguments unless you say you accept that.
"""

from __future__ import annotations

import os
import stat
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traigent.defaults import DEFAULT_MAX_TRIALS
from traigent.snapshot import capture
from traigent.snapshot.completeness import REASON_CODES, snapshot_reasons
from traigent.snapshot.manifest import (
    ExecutionSnapshot,
    digest_of,
    parse_manifest,
    unsafe_path_reason,
)
from traigent.snapshot.restore import (
    CHECKOUT_FILE,
    MANIFEST_FILE,
    RECORDS_FILE,
    RECORDS_FORMAT,
    escape_text,
)
from traigent.snapshot.run_capture import _effective_limits
from traigent.snapshot.values import (
    decode_value,
    rebuild_config_space,
    rebuild_settings,
)
from traigent.utils.bounded_read import loads_json_depth_safe, loads_stored_json

__all__ = ["InputsError", "RestoredInputs", "load_inputs"]

_MAX_FILE_BYTES = 512 * 1024 * 1024
_PROMPTS_PATH = "agent/assets/prompts.json"
_TOOLS_PATH = "agent/assets/tool_definitions.json"
#: Stored options that are arguments of ``@traigent.optimize``.
_DECORATOR_OPTIONS = (
    "auto_override_frameworks",
    "config_param",
    "default_config",
    "effectuation",
    "example_timeout",
    "framework_targets",
    "injection_mode",
    "offline",
    "smart_pruning",
    "warm_start_from",
    "winner_stability_reps",
)
#: Stored options that are arguments of ``optimize()``. ``cost_approved`` is left
#: out on purpose: approving cost is yours to do again.
_CALL_OPTIONS = (
    "cache_policy",
    "cost_limit",
    "estimated_calls_per_example",
    "invocations_per_example",
    "max_examples",
    "max_grid_combinations",
    "max_total_examples",
    "metric_include_pruned",
    "metric_limit",
    "metric_name",
    "order",
    "parameter_order",
    "plateau_epsilon",
    "plateau_window",
    "samples_include_pruned",
    "seed_configs",
    "semantic_saturation",
    "tie_breakers",
)


#: Completeness codes under which a rerun could use something else than the run
#: did. Prompts and tools count only when declared and not stored (see
#: :func:`_gaps`); a missing seed, lockfile or git information changes none of
#: the values handed out.
_BLOCKING_CODES = frozenset(
    {
        "AGENT_SOURCE_UNAVAILABLE",
        "AGENT_STATE_UNAVAILABLE",
        "CONFIG_SPACE_NOT_CAPTURED",
        "DATASET_NOT_CAPTURED",
        "EVALUATOR_NOT_CAPTURED",
        "INPUT_CHANGED_DURING_RUN",
        "SECRET_DETECTED",
        "SETTINGS_NOT_CAPTURED",
    }
)


class InputsError(Exception):
    """The folder is not a readable checkout, or a rerun would not be the run."""


@dataclass(frozen=True)
class RestoredInputs:
    """What a restored folder holds, as Python values. ``None``: not available."""

    dataset: Any = field(repr=False)
    configuration_space: dict[str, Any] | None = field(repr=False)
    #: The configuration that won, when the snapshot has one.
    best_config: dict[str, Any] | None = field(repr=False)
    default_config: dict[str, Any] | None = field(repr=False)
    objectives: Any = field(repr=False)
    #: The algorithm that ran, else the one asked for.
    algorithm: str | None = None
    random_seed: int | str | None = None
    max_trials: int | None = None
    timeout: float | None = None
    task_type: str | None = None
    #: The stored settings, with their options decoded.
    settings: dict[str, Any] = field(default_factory=dict, repr=False)
    #: ``prompts`` and ``tool_definitions``, for ``declare_agent_assets``.
    declared_assets: dict[str, Any] = field(default_factory=dict, repr=False)
    #: The values the agent and each evaluator carried besides their source.
    agent_state: dict[str, Any] | None = field(default=None, repr=False)
    evaluator_state: dict[str, Any] = field(default_factory=dict, repr=False)
    #: What you have to supply or check yourself.
    missing: tuple[str, ...] = ()
    #: Files that differ from what was restored.
    edited: tuple[str, ...] = ()
    #: What the snapshot does not hold and a rerun depends on: reason codes and
    #: part names. Not empty: the two methods below refuse.
    gaps: tuple[str, ...] = ()

    def _check_gaps(self, accept_gaps: bool) -> None:
        """Refuse on gaps; say which restored files were edited."""
        if self.gaps and not accept_gaps:
            raise InputsError(  # no-echo-ok: closed codes and escaped part names
                "a rerun from this folder could use something else than the run "
                f"did: {', '.join(self.gaps)}. Supply these yourself, check them, "
                "and pass accept_gaps=True."
            )
        if self.edited:
            warnings.warn(  # no-echo-ok: escaped part names
                "these restored files were edited and are used as they are: "
                f"{', '.join(escape_text(path) for path in self.edited)}",
                stacklevel=3,
            )

    def decorator_kwargs(self, *, accept_gaps: bool = False) -> dict[str, Any]:
        """Keyword arguments for ``@traigent.optimize``; add your scorer.

        Raises:
            InputsError: there are ``gaps`` and ``accept_gaps`` is false.
        """
        self._check_gaps(accept_gaps)
        options = self.settings.get("options", {})
        found: dict[str, Any] = {
            "eval_dataset": self.dataset,
            "configuration_space": self.configuration_space,
            "objectives": self.objectives,
        }
        found.update(
            {n: options[n] for n in _DECORATOR_OPTIONS if options.get(n) is not None}
        )
        if self.task_type is not None:
            found["evaluation"] = {"task_type": self.task_type}
        return {name: value for name, value in found.items() if value is not None}

    def optimize_kwargs(self, *, accept_gaps: bool = False) -> dict[str, Any]:
        """Keyword arguments for ``optimize()`` / ``optimize_sync()``.

        Raises:
            InputsError: there are ``gaps`` and ``accept_gaps`` is false.
        """
        self._check_gaps(accept_gaps)
        options = self.settings.get("options", {})
        parallel = self.settings.get("parallel") or {}
        found: dict[str, Any] = {
            "algorithm": self.algorithm,
            # Passing a count the run did not state would waive the trial cap.
            "max_trials": self.max_trials
            if self.settings.get("max_trials_explicit")
            else None,
            "timeout": self.timeout,
            "random_seed": self.random_seed,
        }
        found.update({n: options.get(n) for n in _CALL_OPTIONS})
        used = {name: value for name, value in parallel.items() if value is not None}
        if used:
            found["parallel_config"] = used
        return {name: value for name, value in found.items() if value is not None}


def _read(folder: Path, relative: str) -> bytes | None:
    """The bytes of a regular file below ``folder``; ``None`` when there is none."""
    if unsafe_path_reason(relative) is not None:
        return None
    path = folder.joinpath(*relative.split("/"))
    try:
        if not path.resolve(strict=True).is_relative_to(folder):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            data = handle.read(_MAX_FILE_BYTES + 1)
    except OSError:
        return None
    return data if len(data) <= _MAX_FILE_BYTES else None


def _manifest(folder: Path) -> tuple[bytes, dict[str, Any]]:
    """The restored manifest, checked against the snapshot ID of the checkout."""
    try:
        marker = loads_json_depth_safe(_read(folder, CHECKOUT_FILE) or b"")
        data = _read(folder, MANIFEST_FILE)
        if data is None or digest_of(data) != marker["snapshot_id"]:
            raise ValueError("manifest")
        return data, parse_manifest(data)
    except (ValueError, KeyError, TypeError, RecursionError):
        raise InputsError(  # no-echo-ok: two fixed file names
            f"this is not a readable checkout: {CHECKOUT_FILE} and {MANIFEST_FILE} "
            "must be as `traigent checkout` wrote them"
        ) from None


def _gaps(manifest: dict[str, Any], parts: dict[str, bytes]) -> list[str]:
    """The blocking completeness codes, and the parts behind the code ones."""
    try:
        codes = set(snapshot_reasons(manifest, parts))
    except Exception:  # noqa: BLE001 - an edited record must not read as no gap
        return ["the snapshot's records could not be read"]
    found = sorted(codes & _BLOCKING_CODES)
    found += [
        escape_text(path)
        for path, entry in sorted(manifest["parts"].items())
        if entry.get("status") == "unavailable"
        and entry["reason"] != "BUILTIN_EVALUATOR"
        and path.startswith(("agent/callable.py", "agent/source/", "evaluator/"))
    ]
    # Declared, but not stored; nothing declared is not a gap of a rerun.
    found += [
        path
        for path in (_PROMPTS_PATH, _TOOLS_PATH)
        if manifest["parts"].get(path, {}).get("reason") not in (None, "NOT_PROVIDED")
    ]
    return found


def _searched_here(settings: dict[str, Any]) -> bool:
    """Whether a ``hybrid`` run was searched and evaluated on your machine.

    A connected run is ``hybrid`` also when the SDK runs ``grid`` or ``random``
    itself. ``algorithm_ran`` says what ran (``None``: the service chose). A start
    snapshot has no such entry; then the algorithm asked for decides, because the
    SDK never hands ``grid`` or ``random`` to the service. ``hybrid_api`` is not
    covered: there an external service evaluates.
    """
    mode = settings.get("options", {}).get("execution_mode")
    ran = settings.get("algorithm_ran", settings.get("algorithm"))
    return mode == "hybrid" and ran in ("grid", "random")


def _settings_gaps(settings: dict[str, Any]) -> list[str]:
    """What the arguments handed out cannot repeat of the run's settings."""
    if not settings:
        return []
    found = []
    mode = settings.get("options", {}).get("execution_mode")
    if mode not in (None, "local") and not _searched_here(settings):
        found.append("execution mode: the run's was not local")
    if (
        not settings.get("max_trials_explicit")
        and settings.get("max_trials") != DEFAULT_MAX_TRIALS
    ):
        found.append("max_trials: this SDK's default is not the run's count")
    return found


def _recorded_gaps(folder: Path, snapshot_id: str) -> list[str]:
    """The gaps :data:`RECORDS_FILE` records; an unreadable file is a gap."""
    try:
        record = loads_json_depth_safe(_read(folder, RECORDS_FILE) or b"")
        reasons = record["reasons"]
        unread = record["companion_unread"]
        if (
            set(record) != {"format", "snapshot_id", "reasons", "companion_unread"}
            or type(unread) is not bool
            or record["format"] != RECORDS_FORMAT
            or record["snapshot_id"] != snapshot_id
            or type(reasons) is not list
            or not REASON_CODES.issuperset(reasons)
        ):
            raise ValueError("record")
    except (ValueError, KeyError, TypeError, RecursionError):
        return [f"{RECORDS_FILE} is missing or not as checkout wrote it"]
    found = sorted(_BLOCKING_CODES.intersection(reasons))
    if unread:
        found.append("the run's other snapshot could not be read")
    return found


def _limit_gaps(stored: Any) -> list[str]:
    """The names of the run's environment limits that are set differently now."""
    if not stored:
        return []
    current = _effective_limits()
    if current is None or not isinstance(stored, dict):
        return ["the environment limits cannot be compared"]
    return [
        f"limit {escape_text(name)}"
        for name in sorted(stored.keys() | current.keys())
        if stored.get(name) != current.get(name)
    ]


def _rows(data: bytes) -> Any:
    from traigent.evaluators.base import Dataset, EvaluationExample

    examples = []
    for line in data.split(b"\n"):
        if not line:
            continue
        row = decode_value(loads_stored_json(line))
        example = EvaluationExample(
            row["input"], row.get("expected"), dict(row.get("metadata") or {})
        )
        if "id" in row:  # an ``id`` attribute your own code set on the example
            vars(example)["id"] = row["id"]
        examples.append(example)
    return Dataset(examples, name="restored")


def _objectives(stored: list[Any]) -> Any:
    """Names as they are; stored definitions as an ``ObjectiveSchema``."""
    if not stored:
        return None
    if all(isinstance(item, str) for item in stored):
        return list(stored)
    from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema
    from traigent.tvl.models import BandTarget

    definitions = []
    for item in stored:
        values = dict(decode_value(item))
        if values.get("band") is not None:
            values["band"] = BandTarget(**values["band"])
        definitions.append(ObjectiveDefinition(**values))
    return ObjectiveSchema.from_objectives(definitions)


def load_inputs(folder: str | os.PathLike[str] = ".") -> RestoredInputs:
    """The inputs of the checkout in ``folder``.

    Raises:
        InputsError: the folder is not a checkout, or its manifest was changed.
    """
    root = Path(folder).resolve()
    manifest_bytes, manifest = _manifest(root)
    missing: list[str] = []
    edited: list[str] = []
    parts: dict[str, bytes] = {}
    #: Inputs that are in the snapshot and could not be loaded from the folder.
    lost: list[str] = []
    for path, entry in sorted(manifest["parts"].items()):
        if entry.get("status") == "unavailable":
            continue
        data = _read(root, path)
        if data is None:
            missing.append(f"{escape_text(path)}: the file is no longer there")
            if path.startswith(("agent/", "evaluator/", "dataset/", "config/", "run/")):
                lost.append(escape_text(path))
            continue
        if digest_of(data) != entry["sha256"]:
            edited.append(path)
        parts[path] = data
    held = ExecutionSnapshot(manifest_bytes, parts)
    unavailable = dict(held.unavailable())

    def value(path: str, read: Any, what: str) -> Any:
        if path not in parts:
            if path in unavailable or path not in manifest["parts"]:
                missing.append(f"{what}: not in the snapshot")
            return None
        try:
            return read()
        except Exception:  # noqa: BLE001 - an edited file must not stop the rest
            missing.append(f"{what}: {escape_text(path)} could not be read")
            lost.append(escape_text(path))
            return None

    def as_json(path: str) -> Any:
        return lambda: loads_stored_json(parts[path])

    dataset = value(
        capture.DATASET_PATH,
        lambda: _rows(parts[capture.DATASET_PATH]),
        "the dataset",
    )
    space = value(
        capture.CONFIG_SPACE_PATH,
        lambda: rebuild_config_space(held),
        "the configuration space",
    )
    settings = (
        value(capture.SETTINGS_PATH, lambda: rebuild_settings(held), "the run settings")
        or {}
    )
    best = None
    if capture.CONFIG_PATH in parts:
        best = value(
            capture.CONFIG_PATH,
            lambda: decode_value(loads_stored_json(parts[capture.CONFIG_PATH])),
            "the best configuration",
        )
    declared = {}
    for kind, path in (("prompts", _PROMPTS_PATH), ("tool_definitions", _TOOLS_PATH)):
        found = value(path, as_json(path), f"the {kind.replace('_', ' ')}")
        if found is not None:
            declared[kind] = found
    state = value(
        capture.BOUND_STATE_PATH,
        lambda: decode_value(loads_stored_json(parts[capture.BOUND_STATE_PATH])),
        "the values bound to the agent",
    )
    evaluator_state = {
        path: value(
            path,
            lambda path=path: decode_value(loads_stored_json(parts[path])),
            "the values a scorer carried",
        )
        for path in sorted(parts)
        if path.startswith("evaluator/") and path.endswith(".state.json")
    }
    objectives = None
    try:
        objectives = _objectives(settings.get("objectives") or [])
    except Exception:  # noqa: BLE001 - reported below
        missing.append("the objectives: they could not be read")
        lost.append("the objectives")

    options = settings.get("options", {})
    missing.append(
        "your code: import your agent and scorer yourself, after reviewing the "
        "copies under agent/source/ and evaluator/"
    )

    def held_in(path: str) -> str:
        if path in edited:
            return f"the restored {escape_text(path)} (edited) holds"
        return "the snapshot holds"

    if state:
        missing.append(
            f"{held_in(capture.BOUND_STATE_PATH)} values for the agent besides its "
            "source (such as closure cells, defaults or attributes) that are not "
            "applied: compare inputs.agent_state with your own"
        )
    missing.extend(
        f"{escape_text(path)}: {held_in(path)} values for this scorer besides its "
        "source that are not applied: compare inputs.evaluator_state with your own"
        for path, held_values in evaluator_state.items()
        if held_values
    )
    missing.extend(
        f"{escape_text(path)}: not in the snapshot"
        for path in sorted(unavailable)
        if path.startswith(("agent/source/", "evaluator/"))
        and unavailable[path] != "BUILTIN_EVALUATOR"
    )
    if settings.get("omitted_options"):
        missing.append("run options that were not stored (callbacks and the like)")
    if options.get("cost_approved"):
        missing.append("cost approval: set it again yourself")
    if settings and settings.get("algorithm_ran", "") is None:
        missing.append("the algorithm that ran is not known; the one asked for is used")
    if settings and settings.get("random_seed") is None:
        ran = settings.get("algorithm_ran") or settings.get("algorithm")
        missing.append(
            "a random seed: the run had none, so this random search may choose "
            "other configurations"
            if ran == "random"
            else "a random seed: the run had none"
        )
    if settings.get("limits"):
        missing.append(
            "environment limits of the run (see settings['limits']); set the same "
            "environment variables"
        )
    missing.append(
        "environment variables, keys, and the models and services the code calls"
    )
    return RestoredInputs(
        dataset=dataset,
        configuration_space=space,
        best_config=best,
        default_config=options.get("default_config"),
        objectives=objectives,
        algorithm=settings.get("algorithm_ran") or settings.get("algorithm"),
        random_seed=settings.get("random_seed"),
        max_trials=settings.get("max_trials"),
        timeout=settings.get("timeout"),
        task_type=options.get("task_type"),
        settings=settings,
        declared_assets=declared,
        agent_state=state,
        evaluator_state=evaluator_state,
        missing=tuple(missing),
        edited=tuple(edited),
        gaps=tuple(
            dict.fromkeys(
                _gaps(manifest, parts)
                + _recorded_gaps(root, held.manifest_digest)
                + _limit_gaps(settings.get("limits"))
                + _settings_gaps(settings)
                + lost
            )
        ),
    )
