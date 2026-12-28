"""The default execution snapshot: whether it is on, and where it is stored.

Kept outside :mod:`traigent.snapshot` so that a run with snapshots turned off
imports no snapshot code.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from traigent.storage.local_storage import resolve_local_storage_path

__all__ = [
    "SNAPSHOTS_ENV",
    "default_snapshot_folder",
    "default_snapshots_enabled",
]

logger = logging.getLogger(__name__)

SNAPSHOTS_ENV = "TRAIGENT_SNAPSHOTS"
_ON = frozenset({"", "on", "1", "true", "yes"})
_OFF = frozenset({"off", "0", "false", "no"})
#: Values of ``TRAIGENT_PRIVACY_MODE`` that clearly leave it off.
_PRIVACY_OFF = _OFF | {""}
_warned = False
_announced_content_off = False


def _content_opted_out() -> bool:
    """Whether ``TRAIGENT_LOG_EXAMPLE_CONTENT`` keeps content off the disk."""
    from traigent.utils.optimization_logger import _should_log_example_content

    return not _should_log_example_content()


def default_snapshots_enabled() -> bool:
    """Whether a run with no ``snapshot_store`` is snapshotted.

    ``TRAIGENT_PRIVACY_MODE`` turns the default off, as ``privacy_enabled=True``
    does, unless its value is clearly off. Turning ``TRAIGENT_LOG_EXAMPLE_CONTENT`` off turns the default off too,
    whatever ``TRAIGENT_SNAPSHOTS`` says. A value of ``TRAIGENT_SNAPSHOTS`` that is not recognised counts as off: a
    mistyped opt-out must not store content.
    """
    global _announced_content_off, _warned
    value = os.getenv(SNAPSHOTS_ENV, "").strip().lower()
    if value in _ON:
        # Anything not clearly off counts: a typo must not store content.
        privacy = os.getenv("TRAIGENT_PRIVACY_MODE", "").strip().lower()
        if privacy not in _PRIVACY_OFF:
            return False
        if not _content_opted_out():
            return True
        if not _announced_content_off:
            _announced_content_off = True
            logger.info(  # no-echo-ok: a constant text, no values
                "Default execution snapshots are off because "
                "TRAIGENT_LOG_EXAMPLE_CONTENT is turned off. A snapshot_store "
                "you pass is still used."
            )
        return False
    if value not in _OFF and not _warned:
        _warned = True
        # The value itself is not echoed.
        logger.warning(  # no-echo-ok: a constant variable name, never its value
            "%s has an unrecognised value; execution snapshots are off. Use on or off.",
            SNAPSHOTS_ENV,
        )
    return False


def default_snapshot_folder(local_storage_path: str | None = None) -> Path:
    """``<local storage path>/execution-snapshots``, the default store's folder.

    Raises when the path cannot be resolved, for example with no home folder.
    """
    return resolve_local_storage_path(local_storage_path) / "execution-snapshots"
