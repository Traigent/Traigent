"""Read what an object holds without running its own code.

``getattr``, ``hasattr`` and ``isinstance`` can call ``__getattr__``,
``__getattribute__`` or a property. These helpers do not: a descriptor written in
Python is returned as it is, never called.
"""

from __future__ import annotations

import inspect
import types
from typing import Any

__all__ = ["is_class", "is_routine", "static_attr", "static_target"]

# Descriptors implemented in C: reading through one runs no user code.
_C_DESCRIPTORS = (types.GetSetDescriptorType, types.MemberDescriptorType)
_ROUTINES = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.MethodWrapperType,
    types.ClassMethodDescriptorType,
)
_MISSING = object()


def is_class(obj: Any) -> bool:
    return issubclass(type(obj), type)


def is_routine(obj: Any) -> bool:
    return issubclass(type(obj), _ROUTINES)


def static_attr(obj: Any, name: str, default: Any = None) -> Any:
    """``obj.name`` as stored, or ``default``."""
    # A bound method forwards every other name to its function.
    if type(obj) is types.MethodType and name not in ("__self__", "__func__"):
        obj = static_attr(obj, "__func__")
    value = inspect.getattr_static(obj, name, _MISSING)
    if value is _MISSING:
        return default
    if type(value) in _C_DESCRIPTORS:
        try:
            return value.__get__(obj, type(obj))
        except (AttributeError, TypeError):
            return default
    return value


def static_target(obj: Any) -> Any:
    """What ``inspect.getsource`` may read for ``obj``; ``TypeError`` if nothing.

    The object itself or what it wraps, and only a routine or a class: anything
    else would have to run its own code to say where its source is.
    """
    seen: set[int] = set()
    while (wrapped := static_attr(obj, "__wrapped__")) is not None:
        if id(obj) in seen:
            break
        seen.add(id(obj))
        obj = wrapped
    if not (is_routine(obj) or is_class(obj)):
        raise TypeError("no source without running user code")
    return obj
