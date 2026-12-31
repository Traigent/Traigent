"""Limits of a run snapshot link delivery, shared by the sender and the waiter."""

from __future__ import annotations

#: Wall-clock limit of one link delivery, both attempts included.
SNAPSHOT_LINK_TOTAL_SECONDS = 10.0
