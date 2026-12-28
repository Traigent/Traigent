"""The one rule for whether a snapshot is complete, and why it is not.

``result.snapshot_status``, ``verify_snapshot`` and the local run index all use
it. It reads only the manifest and the parts it names; whether the stored bytes
are intact is a separate question.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from traigent.snapshot import capture
from traigent.snapshot.manifest import UnavailableReason
from traigent.utils.bounded_read import loads_stored_json

__all__ = ["REASON_CODES", "REASON_PARTS", "snapshot_reasons", "status_of"]

INPUT_CHANGED = "INPUT_CHANGED_DURING_RUN"

#: ``result.snapshot_reasons`` only: the run has no start snapshot. Never stored
#: and never sent, where the missing start record says the same.
START_NOT_CAPTURED = "START_NOT_CAPTURED"

#: The codes of a snapshot, a run record and a link. Closed list;
#: ``result.snapshot_reasons`` may also hold :data:`START_NOT_CAPTURED`.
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

#: The parts whose content the rule reads.
REASON_PARTS = (capture.GIT_PATH, capture.SETTINGS_PATH, capture.TRIALS_PATH)

_UNAVAILABLE_CODES = {
    capture.CALLABLE_PATH: "AGENT_SOURCE_UNAVAILABLE",
    capture.BOUND_STATE_PATH: "AGENT_STATE_UNAVAILABLE",
    capture.UNSTORED_CODE_PATH: "AGENT_SOURCE_UNAVAILABLE",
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
    (capture.PROJECT_PREFIX, "SETTINGS_NOT_CAPTURED"),
)


def _unavailable_code(path: str, reason: str) -> str | None:
    if reason == UnavailableReason.BUILTIN_EVALUATOR:
        # Fully identified by the SDK version and the objectives already stored.
        return None
    # A run without a winner has no selected configuration, and the capture
    # before the first trial has no trials to ask for: nothing is missing.
    if path == capture.CONFIG_PATH:
        if reason == UnavailableReason.NOT_PROVIDED:
            return None
        return "CONFIG_SPACE_NOT_CAPTURED"
    if path == capture.TRIALS_PATH and reason == UnavailableReason.NOT_REQUESTED:
        return None
    # A lockfile left out on request exists; its omission has its own code.
    if path == capture.LOCK_PATH and reason == UnavailableReason.NOT_REQUESTED:
        return None
    if path in _UNAVAILABLE_CODES:
        return _UNAVAILABLE_CODES[path]
    for prefix, code in _UNAVAILABLE_PREFIX_CODES:
        if path.startswith(prefix):
            return code
    return None


def _content_reasons(
    manifest_parts: Mapping[str, Any], parts: Mapping[str, bytes]
) -> set[str]:
    reasons: set[str] = set()
    if capture.GIT_PATH in parts:
        git = loads_stored_json(parts[capture.GIT_PATH])
        # The manifest says what is stored; the caller need not have read it.
        diff = manifest_parts.get(capture.GIT_DIFF_PATH, {})
        if git["uncommitted_files_excluded"] and "sha256" not in diff:
            reasons.add("UNCOMMITTED_CODE_NOT_CAPTURED")
        if None in (
            git["uncommitted_files_excluded"],
            git["untracked_files_excluded"],
            git.get(capture.COMMITTED_NOT_STORED, {}),
        ):
            reasons.add("GIT_UNAVAILABLE")
        if git["untracked_files_excluded"]:
            reasons.add("UNTRACKED_FILES_NOT_CAPTURED")
    if capture.SETTINGS_PATH in parts:
        settings = loads_stored_json(parts[capture.SETTINGS_PATH])
        if settings.get("random_seed") is None:
            reasons.add("NO_SEED")
        if settings.get("omitted_options"):
            reasons.add("SETTINGS_NOT_CAPTURED")
        # ``None``: what ran is not known. Absent: before the run.
        if "algorithm_ran" in settings and settings["algorithm_ran"] is None:
            reasons.add("SETTINGS_NOT_CAPTURED")
        if settings.get("input_changed_during_run"):
            reasons.add(INPUT_CHANGED)
    if capture.TRIALS_PATH in parts:
        rows = [
            loads_stored_json(line)
            for line in parts[capture.TRIALS_PATH].split(b"\n")
            if line
        ]
        # Which examples each trial used, and which trial won, must be known.
        if any(row["examples"] is None or row["selected"] is None for row in rows):
            reasons.add("TRIALS_NOT_CAPTURED")
        # ``None``: a score that is not a finite number.
        if any(None in row["metrics"].values() for row in rows):
            reasons.add("TRIALS_NOT_CAPTURED")
    return reasons


def snapshot_reasons(
    manifest: Mapping[str, Any], parts: Mapping[str, bytes]
) -> tuple[str, ...]:
    """Why the snapshot is not complete; empty when it is.

    ``parts`` needs the present ones among :data:`REASON_PARTS`.
    """
    reasons: set[str] = set()
    for path, entry in manifest["parts"].items():
        if f"/{capture.OMITTED_UNTRACKED}" in path:
            reasons.add("UNTRACKED_FILES_NOT_CAPTURED")
        if f"/{capture.OMITTED_UNCOMMITTED}" in path:
            reasons.add("UNCOMMITTED_CODE_NOT_CAPTURED")
        if entry.get("status") != "unavailable":
            continue
        # A diff nobody asked for says nothing where git.json counts the files.
        if (
            path == capture.GIT_DIFF_PATH
            and entry["reason"] == UnavailableReason.NOT_REQUESTED
            and "sha256" in manifest["parts"].get(capture.GIT_PATH, {})
        ):
            continue
        if entry["reason"] == UnavailableReason.SECRET_DETECTED:
            reasons.add("SECRET_DETECTED")
        code = _unavailable_code(path, entry["reason"])
        if code is not None:
            reasons.add(code)
    if capture.SOURCE_GAPS.intersection(manifest["snapshot_coverage"]["agent_gaps"]):
        reasons.add("AGENT_SOURCE_UNAVAILABLE")
    reasons.update(_content_reasons(manifest["parts"], parts))
    # A winner comes from a trial: with one, an empty list of trials is a gap.
    winner = manifest["parts"].get(capture.CONFIG_PATH)
    if parts.get(capture.TRIALS_PATH) == b"" and winner is not None:
        if winner.get("reason") != UnavailableReason.NOT_PROVIDED:
            reasons.add("TRIALS_NOT_CAPTURED")
    return tuple(sorted(reasons))


def status_of(reasons: tuple[str, ...]) -> str:
    return "partial" if reasons else "complete"
