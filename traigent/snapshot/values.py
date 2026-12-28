"""Typed, ordered JSON for the values a run used.

Plain JSON already keeps ``int``, ``float``, ``bool``, ``str``, ``None``,
``list`` and the order of ``dict`` keys. It does not keep tuples, which in a
configuration space mean a range while a list means a set of choices, so a tuple
is written as ``{"__tuple__": [...]}`` and a dict that looks like a tag is
wrapped as ``{"__dict__": {...}}``. Any other type (a subclass included), a
non-text key or a non-finite number is refused: nothing is converted.
"""

from __future__ import annotations

import math
from typing import Any

from traigent.snapshot.manifest import ExecutionSnapshot
from traigent.utils.bounded_read import loads_stored_json

__all__ = [
    "decode_value",
    "encode_value",
    "rebuild_config_space",
    "rebuild_settings",
]

_TUPLE = "__tuple__"
_DICT = "__dict__"


def encode_value(value: Any) -> Any:
    """``value`` as JSON data that :func:`decode_value` turns back into it.

    Raises ``TypeError`` or ``ValueError`` when it cannot be stored faithfully.
    """
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value
    if kind is list:
        return [encode_value(item) for item in value]
    if kind is tuple:
        return {_TUPLE: [encode_value(item) for item in value]}
    if kind is dict:
        stored = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("key is not text")
            stored[key] = encode_value(item)
        if len(stored) == 1 and (_TUPLE in stored or _DICT in stored):
            return {_DICT: stored}
        return stored
    raise TypeError("value cannot be stored faithfully")


def decode_value(data: Any) -> Any:
    """The value :func:`encode_value` stored."""
    if isinstance(data, list):
        return [decode_value(item) for item in data]
    if not isinstance(data, dict):
        return data
    if set(data) == {_TUPLE}:
        return tuple(decode_value(item) for item in data[_TUPLE])
    if set(data) == {_DICT}:
        data = data[_DICT]
    return {key: decode_value(item) for key, item in data.items()}


def _part(snapshot: ExecutionSnapshot, path: str) -> Any:
    data = snapshot.parts.get(path)
    if data is None:
        raise ValueError("the snapshot does not hold this part")
    return loads_stored_json(data.decode("utf-8"))


def _decode_part(data: Any) -> Any:
    try:
        return decode_value(data)
    except RecursionError:
        raise ValueError("stored JSON is nested too deeply to read back") from None


def rebuild_config_space(snapshot: ExecutionSnapshot) -> dict[str, Any]:
    """The configuration space of ``snapshot``, with its types and order."""
    return dict(_decode_part(_part(snapshot, "config/config_space.json")))


def rebuild_settings(snapshot: ExecutionSnapshot) -> dict[str, Any]:
    """The run settings of ``snapshot``; its stored options as they were passed."""
    settings = dict(_part(snapshot, "run/settings.json"))
    settings["options"] = _decode_part(settings["options"])
    return settings
