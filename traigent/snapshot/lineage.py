"""Which snapshot a run was started from.

``traigent checkout`` leaves ``traigent-checkout.json`` in the folder it
restores. A run started in that folder records, in the ``lineage`` member of its
snapshot manifests, the snapshot ID and (when known) the run reference found
there. Both ``None`` means the folder had no such file. A manifest without the
member records nothing about a parent.

A run reads the file once, before its start capture, on purpose: the start and
end snapshots and the start link then all name the same parent, also when the
file changes while the run goes on.
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

__all__ = ["CHECKOUT_FILE", "read_checkout_parent"]

#: Written into a restored working directory; names what it was restored from.
CHECKOUT_FILE = "traigent-checkout.json"
_CHECKOUT_MAX_BYTES = 1024
_RUN_REF = re.compile(r"experiment_run_[0-9a-f]{32}")
_SNAPSHOT_ID = re.compile(r"sha256:[0-9a-f]{64}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate member")
    return dict(pairs)


def read_checkout_parent(directory: Path | None = None) -> dict[str, str | None] | None:
    """The ``lineage`` of a run started in ``directory`` (the current one).

    Both members are ``None`` when there is no checkout file. ``None`` is
    returned when there is one that cannot be used: only a small regular file
    (never a symlink) of exactly the expected shape counts, and its content is
    never reported.
    """
    try:
        path = (directory or Path.cwd()) / CHECKOUT_FILE
        try:
            if stat.S_ISLNK(os.lstat(path).st_mode):
                return None
        except FileNotFoundError:
            return {"parent_snapshot_id": None, "parent_run_ref": None}
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            data = handle.read(_CHECKOUT_MAX_BYTES + 1)
        if len(data) > _CHECKOUT_MAX_BYTES:
            return None
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
    except (OSError, ValueError, RecursionError):
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"format", "snapshot_id", "parent_run_ref"}
        or value["format"] != "tco1"
        or not isinstance(value["snapshot_id"], str)
        or not _SNAPSHOT_ID.fullmatch(value["snapshot_id"])
    ):
        return None
    parent = value["parent_run_ref"]
    if parent is not None and not (
        isinstance(parent, str) and _RUN_REF.fullmatch(parent)
    ):
        return None
    return {"parent_snapshot_id": value["snapshot_id"], "parent_run_ref": parent}
