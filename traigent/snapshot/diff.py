"""Which inputs of two execution snapshots differ.

Only part, setting, parameter, metric and package names, counts, positions,
git commits and scores are reported, never content. A group with a part that was not captured is
"cannot tell", never "same". The manifest's random nonce and capture time, and
the random trial IDs, are not inputs and never count. Scores, and which trial or
configuration won, are results: :func:`compare_scores` reports them on their own
and they never make an input differ. Neither does git, which is context
(:func:`describe_git`): the code groups decide whether code changed.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, cast

from traigent.snapshot import capture
from traigent.snapshot.completeness import snapshot_reasons
from traigent.snapshot.manifest import ExecutionSnapshot, UnavailableReason
from traigent.snapshot.restore import committed_not_stored
from traigent.utils.bounded_read import loads_stored_json

__all__ = [
    "GROUPS",
    "GroupDiff",
    "compare_scores",
    "compare_snapshots",
    "describe_git",
    "ran_outside_git",
]

_AGENT_STATE = "agent state"
_CONFIGURATION_SPACE = "configuration space"
_NOT_RECORDED = "not recorded"
GROUPS = (
    "agent code",
    _AGENT_STATE,
    "prompts",
    "tools",
    "dataset",
    _CONFIGURATION_SPACE,
    "settings",
    "evaluator",
    "environment",
    "install metadata",
    "trials",
    "committed files",
    "other",
)
_MAX_LISTED = 20
_MOVED = "the project folder was found at a different level"
_COMMIT_RE = re.compile(r"[0-9a-f]{40,64}")
_STATUS_RE = re.compile(r"[A-Za-z_.]{1,40}")
#: Configurations listed per metric.
_MAX_CONFIGURATIONS = 100
#: Members of a trial row that are not inputs.
_RESULT_MEMBERS = ("trial_id", "metrics", "selected")
_OTHER_SNAPSHOT = "the run's other snapshot could not be read"
_EXACT_GROUPS = {
    capture.BOUND_STATE_PATH: _AGENT_STATE,
    "agent/assets/prompts.json": "prompts",
    "agent/assets/tool_definitions.json": "tools",
    capture.CONFIG_SPACE_PATH: _CONFIGURATION_SPACE,
    capture.SETTINGS_PATH: "settings",
}
_PREFIX_GROUPS = (
    ("agent/", "agent code"),
    ("dataset/", "dataset"),
    ("evaluator/", "evaluator"),
    (capture.PROJECT_PREFIX, "install metadata"),
    ("environment/", "environment"),
    ("trials/", "trials"),
)
#: Gaps that are not the absence of one named part.
_REASON_GROUPS = {
    "AGENT_SOURCE_UNAVAILABLE": ("agent code",),
    "UNCOMMITTED_CODE_NOT_CAPTURED": ("agent code",),
    "UNTRACKED_FILES_NOT_CAPTURED": ("agent code",),
    "SETTINGS_NOT_CAPTURED": ("settings",),
    "TRIALS_NOT_CAPTURED": ("trials",),
    "INPUT_CHANGED_DURING_RUN": ("settings",),
}
#: Gaps only the run's records know: no part of the snapshot shows them.
_RECORDED_GROUPS = {
    **_REASON_GROUPS,
    "AGENT_STATE_UNAVAILABLE": (_AGENT_STATE,),
    "PROMPTS_NOT_CAPTURED": ("prompts",),
    "TOOLS_NOT_CAPTURED": ("tools",),
    "DATASET_NOT_CAPTURED": ("dataset",),
    "EVALUATOR_NOT_CAPTURED": ("evaluator",),
    "CONFIG_SPACE_NOT_CAPTURED": (_CONFIGURATION_SPACE,),
    "NO_LOCKFILE": ("environment",),
    "SECRET_DETECTED": ("other",),
}


@dataclass(frozen=True)
class GroupDiff:
    """``status`` is ``"same"``, ``"differs"`` or ``"cannot tell"``."""

    group: str
    status: str
    details: tuple[str, ...] = ()


def _group_of(path: str) -> str:
    if path in _EXACT_GROUPS:
        return _EXACT_GROUPS[path]
    for prefix, group in _PREFIX_GROUPS:
        if path.startswith(prefix):
            return group
    return "other"


def _no_gap(path: str, left: str | None, right: str | None) -> bool:
    """Two absences that are not a missing input (see the completeness rule)."""
    if left != right:
        return False
    if left == UnavailableReason.BUILTIN_EVALUATOR:
        return True
    # No lockfile in either run.
    return bool(path == capture.LOCK_PATH and left == UnavailableReason.NO_LOCKFILE)


def _has_no_lockfile_against_one(
    path: str, entries: list[dict[str, Any]], gaps: list[str | None]
) -> bool:
    """One run had no lockfile and the other had one: a difference, not a gap."""
    if path != capture.LOCK_PATH or UnavailableReason.NO_LOCKFILE not in gaps:
        return False
    other = entries[1 - gaps.index(UnavailableReason.NO_LOCKFILE)]
    return any(name.startswith(f"{capture.LOCK_PATH}/") for name in other)


def _folder_shift(first: set[str], second: set[str]) -> tuple[int, str] | None:
    """``(side, folder)``: that side's files lie under ``folder`` on the other.

    Told from the file names alone. Every file of at least one side must have its
    counterpart, and only one folder may do that; ``None`` otherwise, and when
    the names already agree.
    """
    names = (first, second)

    def covers(side: int, folder: str) -> bool:
        shallow = {folder + name for name in names[side]}
        deep = names[1 - side]
        return shallow <= deep or deep <= shallow

    if not first or not second or covers(0, ""):
        return None
    found = [
        (side, folder)
        for side in (0, 1)
        for folder in {
            deep[: -len(name)]
            for name in names[side]
            for deep in names[1 - side]
            if deep.endswith(f"/{name}")
        }
        if covers(side, folder)
    ]
    return found[0] if len(found) == 1 else None


def _renames(
    entries: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], set[str]]:
    """Per side, ``old path -> new path`` of moved source files; and their groups."""
    renames: list[dict[str, str]] = [{}, {}]
    moved: set[str] = set()
    for tree, _ in _TREES:
        names = [
            {
                path.removeprefix(tree)
                for path, entry in side.items()
                if path.startswith(tree) and "sha256" in entry
            }
            for side in entries
        ]
        shift = _folder_shift(*names)
        if shift is None:
            continue
        side, folder = shift
        for name in names[side]:
            if folder + name in names[1 - side] and folder + name not in names[side]:
                renames[side][tree + name] = f"{tree}{folder}{name}"
                moved.add(_group_of(tree))
    return renames, moved


_FUNCTION_PREFIXES = (
    "evaluator/custom_evaluator/",
    "evaluator/scoring_function/",
    "evaluator/metric/",
)
#: The two trees of project files; each holds every project file that was loaded.
_TREES = (
    ("agent/source/", "evaluator/source/"),
    ("evaluator/source/", "agent/source/"),
)


def _copies_of_the_other_side(snapshots: tuple[ExecutionSnapshot, ...]) -> set[str]:
    """Paths that only repeat a file which belongs to the other side.

    The file that holds the evaluator function is the evaluator's, so its copy
    under the agent's files does not count, and the other way round. A file
    holding neither function (a shared helper) counts for both.
    """
    agent: set[bytes] = set()
    scorers: set[bytes] = set()
    for snapshot in snapshots:
        for path, data in snapshot.parts.items():
            if path == capture.CALLABLE_PATH:
                agent.add(data.strip())
            elif path.startswith(_FUNCTION_PREFIXES) and path.endswith(".py"):
                scorers.add(data.strip())
    found: set[str] = set()
    for (tree, other), own, others in zip(
        _TREES, (agent, scorers), (scorers, agent), strict=True
    ):
        for snapshot in snapshots:
            for path, data in snapshot.parts.items():
                twin = other + path.removeprefix(tree)
                if (
                    path.startswith(tree)
                    and twin in snapshot.parts
                    and any(source and source in data for source in others)
                    and not any(source and source in data for source in own)
                ):
                    found.add(path)
    return found


def _listed(items: list[Any]) -> str:
    shown = ", ".join(str(item) for item in items[:_MAX_LISTED])
    return f"{shown}, ..." if len(items) > _MAX_LISTED else shown


def _lines(data: bytes) -> list[bytes]:
    return [line for line in data.split(b"\n") if line]


def _row_details(left: bytes, right: bytes) -> list[str]:
    """Dataset rows by position: changed, added, removed."""
    old, new = _lines(left), _lines(right)
    changed = [n for n, pair in enumerate(zip(old, new)) if pair[0] != pair[1]]  # noqa: B905
    found = []
    for what, positions in (
        ("changed", changed),
        ("added", list(range(len(old), len(new)))),
        ("removed", list(range(len(new), len(old)))),
    ):
        if positions:
            found.append(
                f"{len(positions)} row(s) {what}, at position(s) {_listed(positions)}"
            )
    return found


def _trial_rows(data: bytes) -> list[dict[str, Any]]:
    return [
        {
            name: value
            for name, value in loads_stored_json(line).items()
            if name not in _RESULT_MEMBERS
        }
        for line in _lines(data)
    ]


def _package_details(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    found = []
    for what, names in (
        ("added", sorted(new.keys() - old.keys())),
        ("removed", sorted(old.keys() - new.keys())),
        (
            "with a changed version",
            sorted(n for n in old.keys() & new.keys() if old[n] != new[n]),
        ),
    ):
        if names:
            more = len(names) - _MAX_LISTED
            tail = f" and {more} more" if more > 0 else ""
            found.append(f"package(s) {what}: {', '.join(names[:_MAX_LISTED])}{tail}")
    return found


def _name_details(what: str, old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """The names that differ between two mappings; order alone is said too."""
    names = sorted(
        name
        for name in old.keys() | new.keys()
        if name not in old
        or name not in new
        or json.dumps(old[name]) != json.dumps(new[name])
    )
    if names:
        return [f"{what}(s) {_listed(names)}"]
    return [f"the order of the {what}s"] if list(old) != list(new) else []


def _compare_part(path: str, left: bytes, right: bytes) -> tuple[str, list[str]]:
    """``(status, details)`` of a part both snapshots hold."""
    if left == right:
        return "same", []
    try:
        if path == capture.DATASET_PATH:
            return "differs", _row_details(left, right)
        if path == capture.TRIALS_PATH:
            old, new = _trial_rows(left), _trial_rows(right)
            for one, two in zip(old, new):  # noqa: B905 - lengths compared below
                # A trial that ended differently may have run other examples.
                if one.pop("status", None) != two.pop("status", None):
                    one.pop("examples", None)
                    two.pop("examples", None)
            if json.dumps(old) == json.dumps(new):
                return "same", []
            return "differs", [f"{len(old)} and {len(new)} trial(s)"]
        if path == capture.UNSTORED_CODE_PATH:
            old, new = loads_stored_json(left), loads_stored_json(right)
            return "differs", [
                *_name_details(
                    "declared helper module", old["declared"], new["declared"]
                ),
                *_name_details(
                    "module outside the project", old["modules"], new["modules"]
                ),
            ]
        if path == capture.PACKAGES_PATH:
            details = _package_details(
                loads_stored_json(left), loads_stored_json(right)
            )
            return "differs", details or [path]
        if path == capture.CONFIG_SPACE_PATH:
            return "differs", _name_details(
                "parameter", loads_stored_json(left), loads_stored_json(right)
            )
        if path == capture.SETTINGS_PATH:
            old, new = loads_stored_json(left), loads_stored_json(right)
            # Absent from the snapshot taken before the run.
            one_sided = ("algorithm_ran" in old) != ("algorithm_ran" in new)
            if one_sided:
                old.pop("algorithm_ran", None)
                new.pop("algorithm_ran", None)
            details = _name_details("setting", old, new)
            if details:
                return "differs", details
            return ("cannot tell" if one_sided else "same"), []
    except (ValueError, TypeError, AttributeError, RecursionError):
        return "differs", [f"{path} (not readable)"]
    return "differs", [path]


def _only_results_are_unknown(snapshot: ExecutionSnapshot) -> bool:
    """Whether every trial's examples are known.

    Which trial won, and a score that is not a finite number, are results.
    """
    rows = [
        loads_stored_json(line)
        for line in _lines(snapshot.parts.get(capture.TRIALS_PATH, b""))
    ]
    return bool(rows) and all(row["examples"] is not None for row in rows)


def _commit_of(snapshot: ExecutionSnapshot) -> str | None:
    try:
        commit = loads_stored_json(snapshot.parts[capture.GIT_PATH])["commit"]
    except (KeyError, ValueError, TypeError, RecursionError):
        return None
    return commit if isinstance(commit, str) else None


def _stored_blob(snapshot: ExecutionSnapshot, path: str, length: int) -> str | None:
    """The git blob ID of the project file ``path`` as the snapshot holds it."""
    for prefix in (
        "agent/source/",
        capture.EVALUATOR_SOURCE_PREFIX,
        capture.PROJECT_PREFIX,
        f"{capture.LOCK_PATH}/",
    ):
        data = snapshot.parts.get(f"{prefix}{path}")
        if data is not None:
            kind = "sha1" if length == 40 else "sha256"
            blob = b"blob %d\0" % len(data) + data
            return hashlib.new(kind, blob, usedforsecurity=False).hexdigest()
    return None


def _compare_committed(
    left: ExecutionSnapshot, right: ExecutionSnapshot
) -> GroupDiff | None:
    """The files of the two commits that the snapshots do not both hold.

    ``None`` when there is nothing to say: one commit, or no such files.
    """
    commits = _commit_of(left), _commit_of(right)
    if commits[0] == commits[1]:
        return None
    group = "committed files"
    first, second = committed_not_stored(left), committed_not_stored(right)
    if None in commits:
        # Nothing to compare when the one commit has every file stored.
        known = first if commits[1] is None else second
        if known is not None and not known.count:
            return None
        return GroupDiff(group, "cannot tell", ("one run recorded no commit",))
    if first is None or second is None:
        why = "a snapshot has no list of the committed files it does not hold"
        return GroupDiff(group, "cannot tell", (why,))
    if not first.count and not second.count:
        return None
    sides = (
        (dict(first.files), first, left, "first"),
        (dict(second.files), second, right, "second"),
    )
    differs: list[str] = []
    unknown: list[str] = []
    for name in sorted(sides[0][0].keys() | sides[1][0].keys()):
        blobs = [side[0].get(name) for side in sides]
        if None in blobs:
            here = 0 if blobs[1] is None else 1
            _, other_list, other, _ = sides[1 - here]
            held = _stored_blob(other, name, len(cast(str, blobs[here])))
            if held is None and not other_list.cut:
                differs.append(f"{name} only in the {sides[here][3]} commit")
                continue
            blobs[1 - here] = held
        if None in blobs:
            unknown.append(f"{name} cannot be compared")
        elif blobs[0] != blobs[1]:
            differs.append(f"{name} differs")
    if first.cut or second.cut:
        unknown.append("the list of committed files is cut")
    if len(differs) > _MAX_LISTED:
        differs[_MAX_LISTED:] = [f"and {len(differs) - _MAX_LISTED} more"]
    unknown = unknown[-_MAX_LISTED:]
    if differs:
        rest = [f"cannot tell: {detail}" for detail in unknown]
        return GroupDiff(group, "differs", (*differs, *rest))
    if unknown:
        return GroupDiff(group, "cannot tell", tuple(unknown))
    return GroupDiff(group, "same")


def compare_snapshots(
    left: ExecutionSnapshot,
    right: ExecutionSnapshot,
    *,
    reasons: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
    unread_companions: bool = False,
) -> tuple[GroupDiff, ...]:
    """One :class:`GroupDiff` per group either snapshot has something for.

    ``reasons`` are each side's reasons from
    :func:`~traigent.snapshot.checkout.resolved_reasons`: what the run's records
    add to a snapshot. ``unread_companions``: a run's other snapshot could not
    be read, so whether an input changed during that run is not known.
    """
    original = [left.manifest["parts"], right.manifest["parts"]]
    renames, moved = _renames(original)
    entries, parts = (
        [
            {names.get(path, path): value for path, value in side.items()}
            for names, side in zip(renames, sides, strict=True)
        ]
        for sides in (original, [left.parts, right.parts])
    )
    differs: dict[str, list[str]] = {}
    unknown: dict[str, list[str]] = {}
    seen: set[str] = set()
    copies = _copies_of_the_other_side((left, right))
    skipped = {names.get(path, path) for names in renames for path in copies}
    # The winner is a result (compare_scores); git is context (describe_git).
    skipped |= {capture.CONFIG_PATH, capture.GIT_PATH, capture.GIT_DIFF_PATH}
    for path in sorted((entries[0].keys() | entries[1].keys()) - skipped):
        group = _group_of(path)
        seen.add(group)
        old, new = (side.get(path) for side in entries)
        gaps = [None if entry is None else entry.get("reason") for entry in (old, new)]
        if _has_no_lockfile_against_one(path, entries, gaps):
            seen.add(group)  # the lockfile itself is listed as only on one side
        elif gaps != [None, None]:
            if not _no_gap(path, *gaps):
                unknown.setdefault(group, []).append(f"{path} was not captured")
        elif old is None:
            differs.setdefault(group, []).append(f"{path} only in the second")
        elif new is None:
            differs.setdefault(group, []).append(f"{path} only in the first")
        else:
            status, details = _compare_part(path, parts[0][path], parts[1][path])
            if status == "differs":
                differs.setdefault(group, []).extend(details)
            elif status == "cannot tell":
                unknown.setdefault(group, []).append(
                    f"{path}: only one side has a part"
                )

    def cannot_tell(group: str, why: str) -> None:
        seen.add(group)
        if why not in unknown.setdefault(group, []):
            unknown[group].append(why)

    for snapshot, known in zip((left, right), reasons, strict=True):
        own = snapshot_reasons(snapshot.manifest, snapshot.parts)
        for code in own:
            if code == "TRIALS_NOT_CAPTURED" and _only_results_are_unknown(snapshot):
                continue
            for group in _REASON_GROUPS.get(code, ()):
                cannot_tell(group, code)
        for code in sorted(set(known) - set(own)):
            for group in _RECORDED_GROUPS.get(code, ()):
                cannot_tell(group, code)
    if unread_companions:
        cannot_tell("settings", _OTHER_SNAPSHOT)

    committed = _compare_committed(left, right)
    found = []
    for group in GROUPS:
        if committed is not None and group == committed.group:
            found.append(committed)
        note = (_MOVED,) if group in moved else ()
        if group in differs:
            rest = [f"cannot tell: {detail}" for detail in unknown.get(group, [])]
            found.append(GroupDiff(group, "differs", (*note, *differs[group], *rest)))
        elif group in unknown:
            found.append(GroupDiff(group, "cannot tell", (*note, *unknown[group])))
        elif group in seen:
            found.append(GroupDiff(group, "same", note))
    return tuple(found)


def describe_git(snapshot: ExecutionSnapshot) -> str:
    """The commit and dirty state of one run, or ``"not recorded"``."""
    try:
        git = loads_stored_json(snapshot.parts[capture.GIT_PATH])
        commit, dirty = git["commit"], git["dirty"]
    except (KeyError, ValueError, TypeError, RecursionError):
        return _NOT_RECORDED
    if not (isinstance(commit, str) and _COMMIT_RE.fullmatch(commit)):
        return _NOT_RECORDED
    state = "with" if dirty else "without"
    return f"commit {commit[:12]}, {state} uncommitted changes"


def ran_outside_git(snapshot: ExecutionSnapshot) -> bool:
    """Whether the run found no git commit for the agent's project."""
    entry = snapshot.manifest["parts"].get(capture.GIT_PATH, {})
    return bool(entry.get("reason") == UnavailableReason.GIT_UNAVAILABLE)


def _objective_names(snapshots: tuple[ExecutionSnapshot, ...]) -> set[str]:
    """The names of the objectives the runs' settings store."""
    found: set[str] = set()
    for snapshot in snapshots:
        try:
            settings = loads_stored_json(snapshot.parts[capture.SETTINGS_PATH])
            for item in settings["objectives"]:
                name = item if isinstance(item, str) else item["name"]
                if isinstance(name, str):
                    found.add(name)
        except (KeyError, ValueError, TypeError, RecursionError):
            continue
    return found


def _by_configuration(data: bytes) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    """``(position, metrics)`` of the trials of each configuration."""
    found: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for position, line in enumerate(_lines(data), start=1):
        row = loads_stored_json(line)
        key = json.dumps(row["configuration"], sort_keys=True)
        metrics = row.get("metrics")
        found.setdefault(key, []).append(
            (position, metrics if isinstance(metrics, dict) else {})
        )
    return found


def _numbers(rows: list[tuple[int, dict[str, Any]]], metric: str) -> list[float]:
    values: list[float] = []
    for _, metrics in rows:
        value = metrics.get(metric)
        if type(value) in (int, float):
            values.append(cast(float, value))
    return values


def _side(rows: list[tuple[int, dict[str, Any]]], metric: str) -> str:
    """One side of a group of trials: never paired with the other by order."""
    values = _numbers(rows, metric)
    text = f"{len(rows)} trial(s)"
    if not values:
        return f"{text}, not recorded"
    if len(values) < len(rows):
        text += f", {len(rows) - len(values)} not recorded"
    return f"{text}, min {min(values):.6g}, max {max(values):.6g}"


def _score_line(
    old: list[tuple[int, dict[str, Any]]],
    new: list[tuple[int, dict[str, Any]]],
    metric: str,
) -> str:
    where = (
        f"trial(s) {_listed([n for n, _ in old])} -> "
        f"trial(s) {_listed([n for n, _ in new])}"
    )
    if len(old) > 1 or len(new) > 1:
        return f"{where}: original {_side(old, metric)}; new {_side(new, metric)}"
    values = [_numbers(rows, metric) for rows in (old, new)]
    shown = [f"{v[0]:.6g}" if v else _NOT_RECORDED for v in values]
    line = f"{where}: original {shown[0]}, new {shown[1]}"
    if all(values):
        line += f", difference {values[1][0] - values[0][0]:+.6g}"
    return line


def _statuses(data: bytes) -> dict[str, list[tuple[int, str]]]:
    """``(position, status)`` of the trials of each configuration."""
    found: dict[str, list[tuple[int, str]]] = {}
    for position, line in enumerate(_lines(data), start=1):
        row = loads_stored_json(line)
        key = json.dumps(row["configuration"], sort_keys=True)
        status = str(row.get("status"))
        if _STATUS_RE.fullmatch(status) is None:
            status = _NOT_RECORDED
        found.setdefault(key, []).append((position, status))
    return found


def _status_lines(first: bytes, second: bytes) -> list[str]:
    """Configurations whose trials ended differently in the two runs."""
    old, new = _statuses(first), _statuses(second)
    found = []
    for key in (key for key in old if key in new):
        before, after = (sorted({s for _, s in side[key]}) for side in (old, new))
        if before != after:
            found.append(
                f"status: trial(s) {_listed([n for n, _ in old[key]])} -> "
                f"trial(s) {_listed([n for n, _ in new[key]])}: original "
                f"{_listed(before)}, new {_listed(after)}"
            )
    return found[:_MAX_CONFIGURATIONS]


def _winner(snapshot: ExecutionSnapshot) -> str | None:
    data = snapshot.parts.get(capture.CONFIG_PATH)
    return None if data is None else json.dumps(loads_stored_json(data), sort_keys=True)


def compare_scores(
    left: ExecutionSnapshot, right: ExecutionSnapshot, *, all_metrics: bool = False
) -> tuple[str, ...] | None:
    """The scores of trials with the same configuration, metric by metric.

    Only the runs' objectives, unless ``all_metrics`` or no objective is stored.
    ``None`` unless both snapshots hold trials (are taken after a run).
    Configurations are named by trial position, never by their values.
    """
    data = [side.parts.get(capture.TRIALS_PATH) for side in (left, right)]
    if data[0] is None or data[1] is None:
        return None
    old, new = _by_configuration(data[0]), _by_configuration(data[1])
    shared = [key for key in old if key in new]
    lines = []
    winners = (_winner(left), _winner(right))
    if None in winners:
        lines.append("winning configuration: not recorded")
    else:
        same = winners[0] == winners[1]
        lines.append(f"winning configuration: {'same' if same else 'different'}")
    for which, mine, other in (("original", old, new), ("new", new, old)):
        alone = [n for key, rows in mine.items() if key not in other for n, _ in rows]
        if alone:
            lines.append(
                f"configuration only in the {which}: trial(s) {_listed(alone)}"
            )
    lines += _status_lines(data[0], data[1])
    metrics = sorted(
        {
            name
            for side in (old, new)
            for rows in side.values()
            for _, held in rows
            for name in held
        }
    )
    if not metrics:
        return (*lines, "metrics: not recorded")
    shown = None if all_metrics else _objective_names((left, right))
    others = [name for name in metrics if shown and name not in shown]
    for metric in sorted(shown) if shown else metrics:
        lines.append(f"{metric}:")
        lines += [
            f"  {_score_line(old[key], new[key], metric)}"
            for key in shared[:_MAX_CONFIGURATIONS]
        ]
        if len(shared) > _MAX_CONFIGURATIONS:
            lines.append(f"  ... {len(shared)} configurations in all")
    if others:
        lines.append(f"{len(others)} other metric(s); --all-metrics lists them")
    return tuple(lines)
