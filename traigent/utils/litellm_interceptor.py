"""LiteLLM response interceptor for capturing token metadata.

This module monkey-patches litellm.completion and litellm.acompletion to
capture response metadata (tokens, cost, timing) that would otherwise be
lost when user functions return only strings.

Without this interceptor, Traigent falls back to estimating tokens via
len(text) // 4 — producing inaccurate cost data.
"""

# Traceability: CONC-Layer-Integration CONC-Quality-Observability FUNC-INTEGRATIONS REQ-INT-008 SYNC-IntegrationHook

import functools
import importlib
import inspect
import sys
import threading
import time
import types
from collections.abc import Callable
from typing import Any

from traigent.utils.langchain_interceptor import (
    capture_langchain_response,
    capture_observed_response,
    classify_import_failure,
    instrumented_provider_call,
)
from traigent.utils.logging import configure_litellm_logging, get_logger
from traigent.utils.mock_provenance import note_real_call
from traigent.utils.mock_transport_guard import UNWRAPPED_PROVIDER_CALLS
from traigent.utils.response_timing import record_response_time_ms

logger = get_logger(__name__)


def _litellm_provider(response: Any) -> str:
    """The upstream provider LiteLLM routed a call to, when it reports one."""
    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, dict):
        provider = hidden.get("custom_llm_provider")
        if isinstance(provider, str) and provider:
            return provider
    return "litellm"


class MockModeBypassError(RuntimeError):
    """A LiteLLM call reached the provider path under mock mode without mock."""


def _mock_mode_pre_call_guard(_input: Any = None) -> bool:
    """LiteLLM ``pre_call_rules`` entry that fails closed under mock mode.

    LiteLLM runs every registered pre-call rule inside ``completion`` /
    ``acompletion`` before any provider transport, for every reference to the
    function (closures, default arguments, stored callables) -- unlike the
    module-global rebinding, which only reaches names still in a namespace
    (#2515). Calls made through the Traigent wrapper return their mock earlier
    and never get here, so a call that does arrive while mock mode is on is a
    bypass and must not reach the provider. The message is content-free.
    """
    _raise_if_mock_bypass()
    return True


def is_guarded_litellm_call(call_type: Any) -> bool:
    """True for every LiteLLM ``@client`` entry point (fail closed).

    Traigent mocks only ``completion``/``acompletion`` and returns before
    ``function_setup``; any other call that arrives here (embedding, rerank,
    image, audio, responses, batches, ...) would use a real provider transport
    and is blocked under mock mode whatever the provider host. A denylist of
    call types let ``embedding``/``aembedding`` through.
    """
    return isinstance(call_type, str)


# Only these are answered by Traigent's mock; text_completion/atext_completion
# are not patched, so they get the "blocked" message like every other call.
_MOCKED_CALLS = frozenset({"completion", "acompletion"})


def _raise_if_mock_bypass(call_name: Any = None) -> None:
    # Cost (~20us/call with mock off) is dominated by ``is_mock_llm``'s live
    # production check, which must stay live; the cached import saves nothing.
    from traigent.integrations.utils.mock_adapter import MockAdapter

    if MockAdapter.is_mock_enabled("litellm"):
        # LiteLLM's ``CallTypes`` enum members carry the plain name in ``.value``.
        enum_value = getattr(call_name, "value", None)
        if isinstance(enum_value, str):
            call_name = enum_value
        if isinstance(call_name, str) and call_name not in _MOCKED_CALLS:
            # Re-fetching a reference never helps these: mock mode only covers
            # completion/acompletion, so say that instead.
            raise MockModeBypassError(  # no-echo-ok: LiteLLM call-type name only
                f"LiteLLM {call_name} calls are blocked in Traigent mock mode; "
                "mock mode covers completion/acompletion only."
            )
        raise MockModeBypassError(
            "A LiteLLM completion call bypassed Traigent mock mode and was "
            "blocked before reaching the provider; it is not mocked. Call "
            "litellm.completion/acompletion after mock mode is enabled (re-fetch "
            "the function reference if you imported it earlier). Calls LiteLLM "
            "makes internally (adapter_completion) are blocked, not mocked."
        )


_guard_install_lock = threading.RLock()


def _install_function_setup_guard(litellm: Any) -> None:
    """Guard ``litellm.utils.function_setup``, the unconditional entry point.

    Every ``@client``-decorated ``completion``/``acompletion`` call looks up
    ``function_setup`` by module-global name before any provider transport,
    whatever the message shape and whether or not ``pre_call_rules`` was
    replaced or skipped (LiteLLM only runs rules for messages that carry a
    ``content`` key). Wrapping it covers stale references of every kind. An
    exception raised here propagates to the caller (verified on 1.100.5 and
    1.103.5). Raises ``RuntimeError`` when the hook point is missing so the
    caller can fail closed.
    """
    utils_mod = getattr(litellm, "utils", None)
    current = getattr(utils_mod, "function_setup", None)
    if utils_mod is None or not callable(current):
        raise RuntimeError(
            "litellm.utils.function_setup is unavailable; cannot guarantee "
            "that mock mode blocks provider calls."
        )
    original_setup: Callable[..., Any] = current
    if getattr(current, "_traigent_mock_guard", False):
        return

    @functools.wraps(current)
    def function_setup_with_mock_guard(
        original_function: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if is_guarded_litellm_call(original_function):
            _raise_if_mock_bypass(original_function)
        return original_setup(original_function, *args, **kwargs)

    function_setup_with_mock_guard._traigent_mock_guard = True  # type: ignore[attr-defined]
    function_setup_with_mock_guard._traigent_original = original_setup  # type: ignore[attr-defined]
    utils_mod.function_setup = function_setup_with_mock_guard


def _is_client_wrapper_raw(obj: Any) -> bool:
    code = getattr(obj, "__code__", None)
    return (
        isinstance(code, types.CodeType)
        and code.co_name in {"wrapper", "wrapper_async"}
        and code.co_filename.replace("\\", "/").endswith("litellm/utils.py")
    )


def _is_client_wrapper(obj: Any) -> bool:
    """True for a function produced by LiteLLM's ``utils.client`` decorator."""
    return _is_client_wrapper_raw(obj) and not getattr(
        obj, "_traigent_mock_guard", False
    )


def _guard_client_entry(original: Any, label: str | None = None) -> Any:
    """Wrap one ``@client`` wrapper so mock mode blocks it before anything runs.

    ``@client`` calls ``function_setup`` only when the caller did not pass its
    own ``litellm_logging_obj``, so that hook is optional; this wrapper is not.
    """
    call_name = label or getattr(original, "__name__", None)
    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def guarded_async(*args: Any, **kwargs: Any) -> Any:
            _raise_if_mock_bypass(call_name)
            return await original(*args, **kwargs)

        guarded: Any = guarded_async
    else:

        @functools.wraps(original)
        def guarded_sync(*args: Any, **kwargs: Any) -> Any:
            _raise_if_mock_bypass(call_name)
            return original(*args, **kwargs)

        guarded = guarded_sync
    guarded._traigent_mock_guard = True
    guarded._traigent_original = original
    return guarded


def _install_client_entry_guards(litellm: Any) -> int:
    """Guard every ``@client`` function bound in an imported ``litellm`` module.

    Identity-based: each wrapper is replaced by one guarded twin in every
    ``litellm*`` module namespace that holds it. References captured before the
    install are covered by the ``function_setup`` and ``Logging.pre_call``
    layers. Returns the number of distinct functions wrapped.
    """
    twins: dict[int, Any] = {}
    already_guarded = 0
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "litellm" or name.startswith("litellm.")):
            continue
        for attr, value in list(vars(module).items()):
            if getattr(value, "_traigent_mock_guard", False) and _is_client_wrapper_raw(
                getattr(value, "_traigent_original", None)
            ):
                already_guarded += 1
                continue
            if not _is_client_wrapper(value):
                continue
            twin = twins.get(id(value))
            if twin is None:
                twin = twins[id(value)] = _guard_client_entry(value)
            try:
                setattr(module, attr, twin)
            except (AttributeError, TypeError):  # pragma: no cover - read-only ns
                logger.debug(
                    "Could not guard %s.%s", name, attr
                )  # no-echo-ok: module and attribute names only
    total = len(twins) + already_guarded
    if total == 0:
        # A LiteLLM release that renames or moves the ``@client`` wrapper would
        # silently drop this layer; refuse rather than run without it.
        raise RuntimeError(
            "No LiteLLM @client entry point was found to guard; cannot "
            "guarantee that mock mode blocks provider calls."
        )
    logger.debug(
        "Guarded %d LiteLLM entry point(s) (%d newly)", total, len(twins)
    )  # no-echo-ok: counts only
    return total


#: Guarded by name; see ``UNWRAPPED_PROVIDER_CALLS`` (single source, also used by
#: the activation banner). A name missing from the installed version is logged.
_UNWRAPPED_PROVIDER_CALLS = UNWRAPPED_PROVIDER_CALLS
#: Provider-reaching functions that ``litellm`` does not export at top level.
_UNWRAPPED_MODULE_CALLS: tuple[tuple[str, str], ...] = (
    ("litellm.main", "replicate_chat_completion"),
    ("litellm.realtime_api.main", "realtime_health_check"),
)


def _install_unwrapped_call_guards(litellm: Any) -> int:
    """Guard the provider-reaching functions in ``_UNWRAPPED_PROVIDER_CALLS``.

    Identity-based like :func:`_install_client_entry_guards`. A listed name the
    installed LiteLLM lacks is logged and skipped; the zero-``@client`` check
    stays the fail-closed signal for a renamed decorator.
    """
    targets: dict[int, Any] = {}
    for fn_name in _UNWRAPPED_PROVIDER_CALLS:
        fn = getattr(litellm, fn_name, None)
        if fn is None:
            logger.warning(
                "LiteLLM %s not found; not guarded by mock mode", fn_name
            )  # no-echo-ok: own constant function name
        elif not getattr(fn, "_traigent_mock_guard", False):
            targets[id(fn)] = fn
    labels: dict[int, str] = {}
    for module_name, fn_name in _UNWRAPPED_MODULE_CALLS:
        try:
            fn = getattr(importlib.import_module(module_name), fn_name, None)
        except ImportError:
            fn = None
        if fn is None:
            logger.warning(  # no-echo-ok: own constant module and function names
                "LiteLLM %s.%s not found; not guarded by mock mode",
                module_name,
                fn_name,
            )
        elif not getattr(fn, "_traigent_mock_guard", False):
            targets[id(fn)] = fn
            labels[id(fn)] = fn_name
    # The label names the call in the error; a handler function whose own name is
    # ``completion`` must not read as the mocked ``litellm.completion``.
    twins = {
        key: _guard_client_entry(fn, labels.get(key)) for key, fn in targets.items()
    }
    if not twins:
        return 0
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "litellm" or name.startswith("litellm.")):
            continue
        for attr, value in list(vars(module).items()):
            twin = twins.get(id(value))
            if twin is None or value is not targets[id(value)]:
                continue
            try:
                setattr(module, attr, twin)
            except (AttributeError, TypeError):  # pragma: no cover - read-only ns
                logger.debug(
                    "Could not guard %s.%s", name, attr
                )  # no-echo-ok: module and attribute names only
    # Names imported into non-litellm modules before the install keep the
    # original function; point them at the guarded twin (as for completion).
    for key, twin in twins.items():
        _rebind_imported_names(targets[key], twin)
    return len(twins)


#: ``NativeBinding`` attributes that only compute locally (no provider egress),
#: so the binding-load guard lets them through.
_LOCAL_NATIVE_BINDINGS = frozenset({"TokenCounter"})


def _install_rust_bridge_guard(litellm: Any) -> None:
    """Block LiteLLM's Rust bridge dispatch (``rust_bridge.runtime.run/arun``).

    Native dispatch bypasses the Python HTTP transports the host guard patches,
    so it is stopped at its entry, and additionally where each native binding is
    loaded (``NativeBinding.load``) in case the dispatch functions are renamed.
    Skipped when the installed LiteLLM has no bridge; a bridge whose
    ``runtime`` lacks ``run``/``arun`` is refused (fail closed).
    """
    try:
        from litellm.rust_bridge import runtime
    except ImportError:
        return
    missing = [a for a in ("run", "arun") if getattr(runtime, a, None) is None]
    if missing:
        raise RuntimeError(  # no-echo-ok: own constant attribute names
            "LiteLLM's Rust bridge no longer exposes runtime."
            + "/".join(missing)
            + "; cannot guarantee that mock mode blocks native provider calls."
        )
    for attr in ("run", "arun"):
        current = getattr(runtime, attr)
        if getattr(current, "_traigent_mock_guard", False):
            continue
        guarded = _guard_client_entry(current, "rust_bridge")
        if attr == "run":
            guarded = _keep_local_routes_in_python(current, guarded)
        setattr(runtime, attr, guarded)
    _install_native_binding_guard()


#: Bridge routes that LiteLLM also implements locally in Python (token counting).
_PYTHON_FALLBACK_BINDINGS = frozenset({"Tokenizer"})


def _keep_local_routes_in_python(original: Any, guarded: Any) -> Any:
    """Serve tokenizer dispatch from its Python implementation in mock mode.

    Native code is never entered: the native tokenizer can also download, outside
    the transports the host guard patches, while the Python one cannot.
    """

    @functools.wraps(original)
    def run_with_mock_guard(*args: Any, **kwargs: Any) -> Any:
        from traigent.integrations.utils.mock_adapter import MockAdapter

        binding = getattr(kwargs.get("binding"), "_attribute", None)
        python = kwargs.get("python")
        if (
            binding in _PYTHON_FALLBACK_BINDINGS
            and callable(python)
            and MockAdapter.is_mock_enabled("litellm")
        ):
            return python()
        return guarded(*args, **kwargs)

    run_with_mock_guard._traigent_mock_guard = True  # type: ignore[attr-defined]
    run_with_mock_guard._traigent_original = original  # type: ignore[attr-defined]
    return run_with_mock_guard


def _install_native_binding_guard() -> None:
    try:
        from litellm.rust_bridge.bindings import NativeBinding
    except ImportError:
        logger.warning("LiteLLM NativeBinding not found; not guarded by mock mode")
        return
    current = getattr(NativeBinding, "load", None)
    if current is None:
        logger.warning("LiteLLM NativeBinding.load not found; not guarded")
        return
    if getattr(current, "_traigent_mock_guard", False):
        return

    @functools.wraps(current)
    def load_with_mock_guard(self: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(self, "_attribute", None) not in _LOCAL_NATIVE_BINDINGS:
            _raise_if_mock_bypass("rust_bridge")
        return current(self, *args, **kwargs)

    load_with_mock_guard._traigent_mock_guard = True  # type: ignore[attr-defined]
    load_with_mock_guard._traigent_original = current  # type: ignore[attr-defined]
    NativeBinding.load = load_with_mock_guard  # type: ignore[method-assign]


def _install_pre_call_guard(litellm: Any) -> None:
    """Block ``Logging.pre_call``, run by most provider handlers before a request.

    This hop is reached even when the caller supplies ``litellm_logging_obj``
    (which skips ``function_setup``) and for references captured before install.
    LiteLLM maps provider-path exceptions, so here the error surfaces wrapped as
    a ``litellm.InternalServerError`` (its message names the mock-mode block);
    LiteLLM may retry that a bounded number of times, each retry blocked again
    before any request is sent, so there is no egress. Request paths that skip
    ``pre_call`` (grep of the installed LiteLLM, not exhaustive: no call in the
    chatgpt, gigachat, github_copilot, ollama and watsonx handler directories;
    huggingface only in embeddings; sagemaker and vertex_ai on some paths)
    are covered only by the entry guards and the transport host list.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging

    current = Logging.pre_call
    if getattr(current, "_traigent_mock_guard", False):
        return

    @functools.wraps(current)
    def pre_call_with_mock_guard(self: Any, *args: Any, **kwargs: Any) -> Any:
        _raise_if_mock_bypass(getattr(self, "call_type", None))
        return current(self, *args, **kwargs)

    pre_call_with_mock_guard._traigent_mock_guard = True  # type: ignore[attr-defined]
    pre_call_with_mock_guard._traigent_original = current  # type: ignore[attr-defined]
    Logging.pre_call = pre_call_with_mock_guard  # type: ignore[method-assign]


def _install_mock_guard(litellm: Any) -> None:
    """Install the fail-closed mock guards (idempotent).

    Layers: every ``@client`` entry point (not skippable), the
    ``function_setup`` boundary, ``Logging.pre_call`` (reached before every real
    provider request) and a ``pre_call_rules`` entry, when LiteLLM exposes it.
    """
    # Serialized: the check-then-wrap in the guard installers must not run
    # concurrently, or a second wrapper is stacked over the first.
    with _guard_install_lock:
        _install_function_setup_guard(litellm)
        _install_pre_call_guard(litellm)
        _install_client_entry_guards(litellm)
        _install_unwrapped_call_guards(litellm)
        _install_rust_bridge_guard(litellm)
        rules = getattr(litellm, "pre_call_rules", None)
        if isinstance(rules, list) and _mock_mode_pre_call_guard not in rules:
            rules.append(_mock_mode_pre_call_guard)


def _rebind_imported_names(original: Any, wrapper: Any) -> int:
    """Point module-level names that still hold ``original`` at ``wrapper``.

    ``from litellm import completion`` copies the function object into the
    importing module at import time, so replacing ``litellm.completion``
    afterwards does not reach it (#2515). The scan is bounded: it looks only
    at the top-level namespace of already-imported modules, matches by object
    identity (never by name), and skips litellm's own submodules so its
    internals keep their original call graph. Names bound after the patch
    already receive the wrapper.

    Returns the number of names rebound.
    """
    rebound = 0
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name.startswith("litellm."):
            continue
        namespace = getattr(mod, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for attr, value in list(namespace.items()):
            if value is original:
                try:
                    namespace[attr] = wrapper
                    rebound += 1
                except Exception:  # noqa: BLE001 - read-only namespaces are skipped
                    logger.debug("Could not rebind an imported litellm name")
    return rebound


def _is_real_stream(kwargs: dict[str, Any]) -> bool:
    """True for a streaming call that will reach the provider (not mock mode)."""
    if not kwargs.get("stream", False):
        return False
    from traigent.integrations.utils.mock_adapter import MockAdapter

    return not MockAdapter.is_mock_enabled("litellm")


def _requested_mock_text(kwargs: dict[str, Any]) -> str | None:
    """The reply the caller asked for with ``mock_response=``, if any (#2798).

    LiteLLM's own ``mock_response`` is the standard way to give a dry run a
    structured reply, so mock mode honours it: a string is the reply and an
    exception (instance or class) is raised, as LiteLLM does. Any other type is
    refused rather than silently replaced by the canned text.
    """
    requested = kwargs.get("mock_response")
    if requested is None or isinstance(requested, str):
        return requested
    if isinstance(requested, BaseException):
        raise requested
    if isinstance(requested, type) and issubclass(requested, BaseException):
        message = "Mock exception raised by mock_response"
        try:
            error = requested(message)
        except TypeError:
            # litellm's own exceptions (RateLimitError, ...) require the
            # provider and model; build them the way litellm's mock does.
            factory: Any = requested
            error = factory(
                message=message,
                llm_provider="mock",
                model=str(kwargs.get("model", "mock-model")),
            )
        raise error
    raise TypeError(
        "Traigent mock mode supports litellm mock_response as a str or an "
        f"Exception, not {type(requested).__name__}."
    )


def _requested_choice_count(kwargs: dict[str, Any]) -> int:
    n = kwargs.get("n")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 1 else 1


#: Request arguments mock mode cannot honour: a tool call or a schema-shaped
#: reply needs content only the caller knows (#2798).
_IGNORED_SHAPE_KWARGS = ("tools", "tool_choice", "response_format")
_WARNED_IGNORED_SHAPE: set[str] = set()
_WARNED_IGNORED_SHAPE_LOCK = threading.Lock()


def _warn_ignored_request_shape(kwargs: dict[str, Any]) -> None:
    """Say once per argument that mock mode ignored it, instead of staying silent.

    Without this a structured-output dry run just gets the canned text and
    fails later, in the caller's parser, with no hint why. ``mock_response=``
    is the supported way to give such a call a reply.
    """
    with _WARNED_IGNORED_SHAPE_LOCK:
        new = [
            name
            for name in _IGNORED_SHAPE_KWARGS
            if kwargs.get(name) is not None and name not in _WARNED_IGNORED_SHAPE
        ]
        _WARNED_IGNORED_SHAPE.update(new)
    if "tools" in new:
        logger.warning(
            "Traigent mock mode ignores tools on a litellm call and returns its "
            "canned text. Pass mock_response='<the reply you want>' to give the "
            "call a structured reply. This is logged once."
        )
    if "tool_choice" in new:
        logger.warning(
            "Traigent mock mode ignores tool_choice on a litellm call and returns "
            "its canned text. Pass mock_response='<the reply you want>' to give "
            "the call a structured reply. This is logged once."
        )
    if "response_format" in new:
        logger.warning(
            "Traigent mock mode ignores response_format on a litellm call and "
            "returns its canned text. Pass mock_response='<the reply you want>' "
            "to give the call a structured reply. This is logged once."
        )


def _mock_litellm_reply(
    args: tuple[Any, ...], kwargs: dict[str, Any], *, apply_delay: bool = True
) -> Any:
    """Mock reply shaped like the request: ``mock_response``, ``n`` and ``stream``.

    Not covered: ``tools``/``tool_choice`` and ``response_format`` still get the
    plain canned message (their reply needs caller-specific content), and a
    warning names them once. Async
    callers await the delay themselves and pass ``apply_delay=False`` (#2809).
    """
    from traigent.integrations.utils.mock_adapter import MockAdapter

    text = _requested_mock_text(kwargs)
    if text is None:
        _warn_ignored_request_shape(kwargs)
    response = MockAdapter.get_mock_response(
        "litellm",
        response_text=text,
        model=kwargs.get("model", args[0] if args else "mock-model"),
        apply_delay=apply_delay,
    )
    response.response_time_ms = 0.0
    MockAdapter.expand_litellm_choices(response, _requested_choice_count(kwargs))
    capture_langchain_response(response)
    if kwargs.get("stream"):
        return MockAdapter.build_litellm_stream(response)
    return response


def _completion_once(
    original: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """One provider attempt: mock response in mock mode, else the real call."""
    from traigent.integrations.utils.mock_adapter import MockAdapter

    if MockAdapter.is_mock_enabled("litellm"):
        return _mock_litellm_reply(args, kwargs)

    note_real_call()
    start_time = time.perf_counter()
    with instrumented_provider_call():
        response = original(*args, **kwargs)
    return _finish_capture(response, start_time, args, kwargs, "completion")


async def _acompletion_once(
    original: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Async twin of :func:`_completion_once`."""
    from traigent.integrations.utils.mock_adapter import MockAdapter

    if MockAdapter.is_mock_enabled("litellm"):
        await MockAdapter.await_mock_delay("litellm")
        return _mock_litellm_reply(args, kwargs, apply_delay=False)

    note_real_call()
    start_time = time.perf_counter()
    with instrumented_provider_call():
        response = await original(*args, **kwargs)
    return _finish_capture(response, start_time, args, kwargs, "acompletion")


def _finish_capture(
    response: Any,
    start_time: float,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    label: str,
) -> Any:
    response_time_ms = (time.perf_counter() - start_time) * 1000

    # Skip capture for streaming responses -- usage is not populated
    # until the stream is fully consumed in user code after we return.
    if kwargs.get("stream", False):
        return response

    # Record timing for the handler chain without mutating a
    # pydantic response (#1812: races LiteLLM's model_dump thread).
    record_response_time_ms(response, response_time_ms)

    capture_observed_response(
        response,
        provider=_litellm_provider(response),
        requested_model=kwargs.get("model", args[0] if args else None),
    )
    logger.debug(
        "Captured litellm.%s response: model=%s, tokens=%s, response_time_ms=%.2f",
        label,
        getattr(response, "model", "unknown"),
        getattr(response, "usage", None),
        response_time_ms,
    )
    return response


def patch_litellm_for_metadata_capture(
    outcomes: dict[str, str] | None = None,
) -> bool:
    """Monkey-patch LiteLLM to automatically capture response metadata.

    Patches litellm.completion and litellm.acompletion to intercept
    ModelResponse objects before the user's function discards them.
    Captured responses flow through the existing OpenAIResponseHandler
    since LiteLLM uses OpenAI-compatible response format.

    Args:
        outcomes: Optional dict filled with ``outcomes["litellm"]`` set to
            ``installed`` / ``already-installed`` / ``not-applicable`` (package
            absent) / ``failed`` (the fail-closed mock guard could not be
            installed). When given, a guard failure is reported there instead
            of raised, so activation code can fail closed itself.

    Returns:
        True if at least one function was patched, False otherwise.
    """
    patched_any = False
    out: dict[str, str] = outcomes if outcomes is not None else {}

    _install_litellm_mock_transport_guard()

    try:
        import litellm
    except ImportError:
        # Absent only when the package itself cannot be found; a present but
        # broken/incompatible install must not be reported as "not applicable".
        out["litellm"] = classify_import_failure("litellm")
        if out["litellm"] == "failed":
            logger.error("LiteLLM is installed but could not be imported")
        else:
            logger.debug("LiteLLM not available, skipping interceptor")
        return False

    configure_litellm_logging(litellm_module=litellm)

    # Safety net for references the rebinding cannot reach (closures, default
    # arguments, stored callables): fail closed inside LiteLLM itself.
    guard_failed = False
    try:
        _install_mock_guard(litellm)
    except Exception:
        guard_failed = True
        out["litellm"] = "failed"
        from traigent.integrations.utils.mock_adapter import MockAdapter

        if outcomes is None and MockAdapter.is_mock_enabled("litellm"):
            raise
        logger.warning("LiteLLM mock guard could not be installed")

    patched_sync = _patch_litellm_sync(litellm)
    patched_async = _patch_litellm_async(litellm)
    patched_any = patched_sync or patched_async

    _rebind_litellm_interceptors(litellm)

    # This invocation's final outcome, assigned explicitly so a successful
    # retry with a reused dict does not keep a stale "failed".
    if guard_failed:
        out["litellm"] = "failed"
    else:
        out["litellm"] = "installed" if patched_any else "already-installed"
    if not patched_any:
        logger.debug("LiteLLM functions already patched, skipping")

    return patched_any


def _install_litellm_mock_transport_guard() -> None:
    # Env-var mock mode (TRAIGENT_MOCK_LLM) never goes through
    # enable_mock_mode_for_quickstart(); install the provider-host transport
    # guard here so raw openai/anthropic clients are blocked too (#2418).
    # Failure is not swallowed: mock mode must fail closed.
    from traigent.integrations.utils.mock_adapter import MockAdapter

    if MockAdapter.is_mock_enabled("litellm"):
        from traigent.utils.mock_transport_guard import install_mock_transport_guard

        install_mock_transport_guard()


def _rebind_litellm_interceptors(litellm: Any) -> None:
    # Names bound by ``from litellm import completion`` before (or between)
    # patch calls keep the original function; rebind them on every call.
    for attr in ("completion", "acompletion"):
        wrapper = getattr(litellm, attr, None)
        # Walk the whole ``_traigent_original`` chain: where LiteLLM's
        # ``completion`` is an ``@client`` wrapper the mock guard wraps it first,
        # so names imported earlier hold the raw wrapper, one link further down.
        original = getattr(wrapper, "_traigent_original", None)
        # Bounded: a real chain is two or three links long.
        for _ in range(4):
            if original is None:
                break
            if _rebind_imported_names(original, wrapper):
                logger.debug(  # no-echo-ok: own constant attribute name
                    "Rebound imported litellm.%s names to the interceptor", attr
                )
            original = getattr(original, "_traigent_original", None)


def _patch_litellm_sync(litellm: Any) -> bool:
    # Patch litellm.completion (sync)
    if not getattr(litellm, "_traigent_patched_completion", False):
        original_completion = getattr(litellm, "completion", None)
        if original_completion is None:
            logger.debug("litellm.completion not available, skipping sync interceptor")
        else:

            def completion_with_capture(*args: Any, **kwargs: Any) -> Any:
                """Wrapped completion that captures response with timing."""
                from traigent.utils.vendor_retry import run_with_vendor_retry

                # Per-call retry (default budget 0 = single attempt).
                return run_with_vendor_retry(
                    lambda: _completion_once(original_completion, args, kwargs),
                    stream=_is_real_stream(kwargs),
                )

            completion_with_capture._traigent_original = original_completion  # type: ignore[attr-defined]
            litellm.completion = completion_with_capture
            litellm._traigent_patched_completion = True
            logger.info("Patched litellm.completion for metadata capture")
            return True

    return False


def _patch_litellm_async(litellm: Any) -> bool:
    # Patch litellm.acompletion (async)
    if not getattr(litellm, "_traigent_patched_acompletion", False):
        original_acompletion = getattr(litellm, "acompletion", None)
        if original_acompletion is None:
            logger.debug(
                "litellm.acompletion not available, skipping async interceptor"
            )
        else:

            async def acompletion_with_capture(*args: Any, **kwargs: Any) -> Any:
                """Wrapped async completion that captures response with timing."""
                from traigent.utils.vendor_retry import run_with_vendor_retry_async

                return await run_with_vendor_retry_async(
                    lambda: _acompletion_once(original_acompletion, args, kwargs),
                    stream=_is_real_stream(kwargs),
                )

            acompletion_with_capture._traigent_original = original_acompletion  # type: ignore[attr-defined]
            litellm.acompletion = acompletion_with_capture
            litellm._traigent_patched_acompletion = True
            logger.info("Patched litellm.acompletion for metadata capture")
            return True

    return False
