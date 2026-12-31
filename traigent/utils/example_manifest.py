"""The closed per-trial report of which dataset rows were owed, and their status.

Sent as ``example_manifest`` next to a trial's results. Integers, one boolean, a
fixed status set and the SDK's own opaque example ids: no dataset text, no error
message, no user-authored id.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from traigent.utils.trial_costs import coerce_finite_cost

EXAMPLE_MANIFEST_KEY = "example_manifest"

MAX_MANIFEST_ENTRIES = 1000
MAX_MANIFEST_DATASET_ROWS = 1_000_000

STATUS_MEASURED = "measured"
STATUS_FAILED = "failed"
STATUS_NOT_RUN = "not_run"
_STATUSES = frozenset({STATUS_MEASURED, STATUS_FAILED, "skipped", STATUS_NOT_RUN})
_EXAMPLE_ID = re.compile(r"(?:ex_[a-f0-9]{8,12}|example)_[0-9]+")


SPLIT_UNDECLARED = "undeclared"
#: Held-out test data is never reported row by row, so it is not a manifest word.
SPLIT_TEST = "test"
_SPLITS = frozenset({"train", "selection", SPLIT_UNDECLARED})

#: Private attribute on a derived ``Dataset``: ``(rows, row_count)``, where
#: ``rows[i]`` is the row of example ``i`` in the full dataset.
DATASET_ROWS_ATTR = "_traigent_dataset_rows"
#: Private attribute on a ``Dataset`` the SDK knows to be one split.
DATASET_SPLIT_ATTR = "_traigent_dataset_split"
#: Private attribute on an example that belongs to a held-out test split. It goes
#: with the example object into copies and combined datasets.
_HELD_OUT_EXAMPLE_ATTR = "_traigent_held_out_example"
#: Private attribute on a ``TrialResult``: ``(owed rows, row count, split)``.
TRIAL_OWED_ROWS_ATTR = "_traigent_owed_rows"


def dataset_rows(dataset: Any) -> tuple[list[int], int] | None:
    """Where each example of ``dataset`` sits in the full dataset, or ``None``.

    A dataset that was not derived from another one is its own full dataset.
    ``None`` means the recorded mapping no longer matches the examples.
    """
    size = len(dataset.examples)
    record = getattr(dataset, DATASET_ROWS_ATTR, None)
    if record is None:
        return list(range(size)), size
    rows, count = record
    if len(rows) != size:
        return None
    return list(rows), count


def dataset_split(dataset: Any) -> str:
    split = getattr(dataset, DATASET_SPLIT_ATTR, None)
    return split if isinstance(split, str) else SPLIT_UNDECLARED


def declare_split(dataset: Any, split: str) -> None:
    """Record which split ``dataset`` is (only where the SDK made or was told it)."""
    setattr(dataset, DATASET_SPLIT_ATTR, split)
    if split == SPLIT_TEST:
        for example in getattr(dataset, "examples", None) or ():
            try:
                setattr(example, _HELD_OUT_EXAMPLE_ATTR, True)
            except AttributeError:  # silent-ok: the dataset mark still holds
                pass


def is_held_out(dataset: Any) -> bool:
    """Whether ``dataset`` is known to be held-out test data.

    For such data the SDK reports only a trial's status, configuration and
    aggregate metrics. Spans from threads the agent starts itself are not covered.
    """
    return dataset_split(dataset) == SPLIT_TEST


def contains_held_out(dataset: Any) -> bool:
    """Whether ``dataset`` is, or holds any example of, held-out test data."""
    return is_held_out(dataset) or any(
        getattr(example, _HELD_OUT_EXAMPLE_ATTR, False) for example in dataset.examples
    )


_HELD_OUT_METADATA = (
    "backend_trial_id_acquired",
    "backend_trial_id_source",
    "_traigent_local",
)
#: The trial's own spend totals, which the upload needs to report its cost.
_HELD_OUT_COSTS = (
    "cost",
    "total_cost",
    "input_cost",
    "output_cost",
    "total_example_cost",
    "cost_lower_bound",
)
#: Flags that say a cost is not exact; losing one would make the cost look measured.
_HELD_OUT_COST_FLAGS = ("cost_unmeasured", "cost_unpriced")
_HELD_OUT_ERROR = "Trial failed on held-out data; the message is kept locally."


def _held_out_costs(source: Any) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for name in _HELD_OUT_COSTS:
        cost = coerce_finite_cost((source or {}).get(name))
        if cost is not None:
            kept[name] = cost
    for name in _HELD_OUT_COST_FLAGS:
        flag = (source or {}).get(name)
        if isinstance(flag, (bool, int, float)):
            kept[name] = flag
    return kept


def held_out_wire_copy(trial_result: Any) -> Any:
    """What may be sent or stored for sync of a held-out trial.

    Its status, configuration, numeric aggregate metrics and cost totals: no
    per-example statistics, no other metadata and no error text. The caller's own result is
    left whole.
    """
    wire = copy.copy(trial_result)
    wire.metrics = {
        name: value
        for name, value in (trial_result.metrics or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    } | _held_out_costs(trial_result.metrics)
    wire.metadata = {
        key: value
        for key, value in (trial_result.metadata or {}).items()
        if key in _HELD_OUT_METADATA
    } | _held_out_costs(trial_result.metadata)
    wire.error = None
    if trial_result.error_message is not None:
        wire.error_message = _HELD_OUT_ERROR
    if getattr(wire, "summary_stats", None) is not None:
        wire.summary_stats = None
    return wire


def mark_rows(dataset: Any, rows: Any, row_count: int) -> None:
    """Record that example ``i`` of ``dataset`` is row ``rows[i]`` of ``row_count``."""
    setattr(dataset, DATASET_ROWS_ATTR, (list(rows), row_count))


def mark_unknown_rows(dataset: Any) -> None:
    """Record that ``dataset`` is part of a larger one, at rows nobody knows."""
    mark_rows(dataset, [], 0)


def mark_selected(child: Any, parent: Any) -> None:
    """Record a selection whose indices are not known, by object identity.

    Equal content is not identity: duplicates exist. Unless every example of
    ``child`` is one distinct object of ``parent``, its rows are unknown. The
    split is kept either way.
    """
    position = {id(example): index for index, example in enumerate(parent.examples)}
    found = [position.get(id(example)) for example in child.examples]
    certain = len(position) == len(parent.examples) and len(set(found)) == len(found)
    if certain and None not in found:
        mark_derived(child, parent, found)
        return
    declare_split(child, dataset_split(parent))
    mark_unknown_rows(child)


def mark_derived(child: Any, parent: Any, indices: Any) -> None:
    """Record that ``child`` holds ``parent``'s examples at ``indices``, in order.

    Composes with whatever ``parent`` was itself derived from, and keeps its
    split. Never raises: without the mapping no row is reported for ``child``.
    """
    # The split first: it decides what may leave the machine.
    declare_split(child, dataset_split(parent))
    try:
        mapping = dataset_rows(parent)
        if mapping is None:
            mark_unknown_rows(child)
        else:
            rows, count = mapping
            mark_rows(child, [rows[i] for i in indices], count)
    except Exception:  # never worth failing a run: a sentinel means "unknown"
        mark_unknown_rows(child)


def _closed_entry(value: Any, row_count: int) -> dict[str, Any] | None:
    if type(value) is not dict or set(value) != {"row", "status", "example_id"}:
        return None
    row, status, example_id = value["row"], value["status"], value["example_id"]
    if type(row) is not int or not 0 <= row < row_count:
        return None
    if type(status) is not str or status not in _STATUSES:
        return None
    if example_id is not None and not (
        type(example_id) is str
        and len(example_id) <= 255
        and _EXAMPLE_ID.fullmatch(example_id)
    ):
        return None
    return {"row": row, "status": status, "example_id": example_id}


def closed_example_manifest(value: Any) -> dict[str, Any] | None:
    """A clean copy of ``value`` when it fits the closed shape, else ``None``."""
    if type(value) is not dict or set(value) != {
        "dataset_row_count",
        "split",
        "complete",
        "entries",
    }:
        return None
    count, split, complete, entries = (
        value["dataset_row_count"],
        value["split"],
        value["complete"],
        value["entries"],
    )
    if type(split) is not str or split not in _SPLITS:
        return None
    if type(count) is not int or not 0 <= count <= MAX_MANIFEST_DATASET_ROWS:
        return None
    if type(complete) is not bool:
        return None
    if type(entries) is not list or len(entries) > MAX_MANIFEST_ENTRIES:
        return None
    closed = [entry for item in entries if (entry := _closed_entry(item, count))]
    if len(closed) != len(entries):
        return None
    if len({entry["row"] for entry in closed}) != len(closed):
        return None
    ids = [entry["example_id"] for entry in closed if entry["example_id"] is not None]
    if len(set(ids)) != len(ids):
        return None
    return {
        "dataset_row_count": count,
        "split": split,
        "complete": complete,
        "entries": closed,
    }
