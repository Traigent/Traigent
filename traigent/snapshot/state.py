"""The state a callable carries besides its source: what an agent or scorer closed over.

Used for the agent and for every evaluator callable. State that cannot be
stored faithfully is reported as missing, never converted or left out.
"""

from __future__ import annotations

import functools
import types
from typing import Any

from traigent.snapshot.values import encode_value
from traigent.utils.static_read import is_class, is_routine, static_attr

__all__ = ["callable_state", "source_object"]

#: Names Python and the SDK put on objects that hold no state of the user's. Any
#: other name, whatever its spelling, is stored or makes the state unavailable.
_KNOWN_NAMES = frozenset(
    {
        # Python
        "__abstractmethods__",
        "__annotations__",
        "__dict__",
        "__doc__",
        "__firstlineno__",
        "__isabstractmethod__",
        "__module__",
        "__name__",
        "__orig_class__",
        "__pydantic_fields_set__",
        "__qualname__",
        "__signature__",
        "__static_attributes__",
        "__text_signature__",
        "__type_params__",
        "__weakref__",
        "__wrapped__",
        "_abc_impl",
        "_is_coroutine",
        "_is_coroutine_marker",
        # The SDK
        "__traigent_agent_asset_content__",
        "__traigent_agent_assets__",
        "__traigent_closure_stripped__",
        "__traigent_effectuation_emit_events__",
        "__traigent_effectuation_self_consistency_wrapped__",
        "__traigent_evaluator_declaration__",
        "_traigent_content_identity",
        "_traigent_surrogate_evaluator",
        "_traigent_surrogate_evaluator_name",
    }
)
#: Base classes whose contents are neither in ``__dict__`` nor in slots.
_CONTAINERS = (dict, list, set, frozenset, tuple, bytearray)
#: Libraries whose attribute hooks only serve what ``__dict__`` and slots hold.
_TRUSTED_HOOKS = ("pydantic", "traigent")


def source_object(func: Any) -> Any:
    """What holds the source of ``func``: a partial's function, an instance's class."""
    while issubclass(type(func), functools.partial):
        func = static_attr(func, "func")
    wrapped = static_attr(func, "__wrapped__") is not None
    if is_routine(func) or is_class(func) or wrapped:
        return func
    return type(func)


def _layers(func: Any) -> list[Any]:
    """``func`` and what it wraps, outermost first."""
    layers = [func]
    seen = {id(func)}
    while True:
        current = layers[-1]
        nxt = static_attr(current, "__wrapped__")
        if nxt is None and type(current).__name__ == "OptimizedFunction":
            nxt = static_attr(current, "func")
        if nxt is None or id(nxt) in seen:
            return layers
        seen.add(id(nxt))
        layers.append(nxt)


def _attributes(instance: Any) -> dict[str, Any]:
    """The instance ``__dict__`` and slot values, known names aside.

    ``ValueError`` when they are not all the object can hold.
    """
    kind = type(instance)
    if issubclass(kind, _CONTAINERS):
        raise ValueError("state held in a container")
    for owner in kind.__mro__:
        module = str(owner.__dict__.get("__module__", "")).split(".")[0]
        if module not in _TRUSTED_HOOKS and any(
            type(owner.__dict__.get(hook)) is types.FunctionType
            for hook in ("__getattr__", "__getattribute__")
        ):
            raise ValueError("state behind attribute hooks")
    namespace = static_attr(instance, "__dict__")
    found = (
        {n: v for n, v in namespace.items() if n not in _KNOWN_NAMES}
        if type(namespace) in (dict, types.MappingProxyType)
        else {}
    )
    for owner in kind.__mro__:
        slots = owner.__dict__.get("__slots__", ())
        for name in (slots,) if type(slots) is str else slots:
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{owner.__name__.lstrip('_')}{name}"
            member = owner.__dict__.get(name)
            if name not in _KNOWN_NAMES and type(member) is types.MemberDescriptorType:
                try:
                    found[name] = member.__get__(instance, kind)
                except AttributeError:  # an unset slot
                    continue
    return found


def _layer_state(layer: Any, wrapped: Any) -> dict[str, Any]:
    """One layer's state; ``ValueError`` when it cannot be observed."""
    state: dict[str, Any] = {}
    function = layer
    if type(layer) is types.MethodType:
        function = static_attr(layer, "__func__")
    if type(function) is types.FunctionType:
        if function.__closure__:
            cells = {}
            names = function.__code__.co_freevars
            for name, cell in zip(names, function.__closure__, strict=False):
                value = cell.cell_contents  # an empty cell raises ValueError
                # The class of a method and references to itself are in the source.
                if name != "__class__" and not any(
                    value is own
                    for own in (layer, function, wrapped)
                    if own is not None
                ):
                    cells[name] = value
            if cells:
                state["closure"] = cells
        if function.__defaults__:
            state["defaults"] = list(function.__defaults__)
        if function.__kwdefaults__:
            state["kwdefaults"] = dict(function.__kwdefaults__)
        attributes = {
            name: value
            for name, value in function.__dict__.items()
            if name not in _KNOWN_NAMES
        }
        if attributes:
            state["attributes"] = attributes
    if type(layer) in (types.MethodType, types.BuiltinFunctionType):
        instance = static_attr(layer, "__self__")
        if instance is not None and not issubclass(type(instance), types.ModuleType):
            held = _attributes(instance)
            if held:
                state["instance"] = held
    elif not is_routine(layer) and not is_class(layer):
        held = _attributes(layer)
        if held:
            state["instance"] = held
    return state


def callable_state(func: Any) -> Any:
    """``func``'s state as storable JSON data (``{}``: none); ``None`` if it is not."""
    try:
        state: dict[str, Any] = {}
        if issubclass(type(func), functools.partial):
            args = static_attr(func, "args")
            keywords = static_attr(func, "keywords")
            if args:
                state["partial_args"] = list(args)
            if keywords:
                state["partial_kwargs"] = dict(keywords)
            func = static_attr(func, "func")
        layers = _layers(func)
        # The SDK's own wrapper holds run machinery, not the user's state.
        wrappers = [
            _layer_state(layer, wrapped)
            for layer, wrapped in zip(layers, layers[1:], strict=False)
            if type(layer).__name__ != "OptimizedFunction"
        ]
        state.update(_layer_state(layers[-1], None))
        if any(wrappers):
            state["wrappers"] = wrappers
        return encode_value(state)
    except Exception:
        return None
