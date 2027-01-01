"""Every tuned name that reached a provider on 0.37.2 must still reach it.

``tests/fixtures/framework_method_names_0_37_2.json`` is the released table: class, method, tuned
name, and the provider argument it was sent as. Editing ``METHOD_MAPPINGS`` may
add names; dropping or redirecting one silently stops a customer's tuned value
from being applied, which no error reports.
"""

from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path

import pytest

import traigent
from traigent.config.context import config_context, config_space_context
from traigent.integrations.framework_override import FrameworkOverrideManager
from traigent.utils.exceptions import ConfigurationError

_RELEASED = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "framework_method_names_0_37_2.json"
    ).read_text()
)

# Names the released table listed although the provider method refuses them, so
# tuning one failed every call. ``test_dropped_names_were_refused_...`` proves it.
_PYDANTIC_RUNS = ("run", "run_sync", "run_stream", "run_stream_sync")
_NEVER_WORKED = {
    ("openai.OpenAI", "completions.create", "tools"),
    ("openai.AsyncOpenAI", "completions.create", "tools"),
    ("langchain_openai.ChatOpenAI", "invoke", "streaming"),
    ("langchain_openai.ChatOpenAI", "ainvoke", "streaming"),
    ("langchain_anthropic.ChatAnthropic", "invoke", "streaming"),
} | {
    ("pydantic_ai.Agent", method, name)
    for method in _PYDANTIC_RUNS
    for name in ("temperature", "max_tokens", "top_p")
}


def _released_names():
    for class_name, methods in _RELEASED.items():
        for method, names in methods.items():
            for name, argument in names.items():
                if (class_name, method, name) not in _NEVER_WORKED:
                    yield pytest.param(
                        class_name,
                        method,
                        name,
                        argument,
                        id=f"{class_name}-{method}-{name}",
                    )


def _sent(class_name: str, method: str, config: dict) -> dict:
    """The keyword arguments the wrapped provider method receives."""
    manager = FrameworkOverrideManager()
    received: dict = {}

    def original(instance, **kwargs):
        received.update(kwargs)

    wrapped = manager._create_override_method(original, class_name, method)
    manager._override_active.enabled = True
    config_reset = config_context.set(config)
    space_reset = config_space_context.set({name: [v] for name, v in config.items()})
    try:
        wrapped(object())
        return received
    finally:
        config_context.reset(config_reset)
        config_space_context.reset(space_reset)
        manager._override_active.enabled = False


@pytest.mark.unit
@pytest.mark.parametrize("class_name,method,name,argument", _released_names())
def test_released_name_still_reaches_the_same_argument(
    class_name, method, name, argument
):
    value = object()
    sent = _sent(class_name, method, {name: value})
    assert list(sent) == [argument]
    assert sent[argument] is value


@pytest.mark.unit
def test_dropped_names_were_refused_by_the_openai_method():
    from openai.resources.completions import AsyncCompletions, Completions

    for resource in (Completions, AsyncCompletions):
        assert "tools" not in inspect.signature(resource.create).parameters


@pytest.mark.unit
def test_dropped_names_were_refused_by_pydantic_ai():
    agent = pytest.importorskip("pydantic_ai").Agent
    for method in _PYDANTIC_RUNS:
        parameters = inspect.signature(getattr(agent, method)).parameters
        assert not {"temperature", "max_tokens", "top_p"} & set(parameters)
        assert all(p.kind is not p.VAR_KEYWORD for p in parameters.values())


@pytest.mark.unit
def test_dropped_names_were_refused_behind_langchain_invoke():
    """``invoke`` forwards unknown keywords to the SDK call, which has no such one."""
    from anthropic.resources.messages import Messages
    from openai.resources.chat.completions import AsyncCompletions, Completions

    for resource in (Completions, AsyncCompletions, Messages):
        parameters = inspect.signature(resource.create).parameters
        assert "streaming" not in parameters
        assert all(p.kind is not p.VAR_KEYWORD for p in parameters.values())


# --- Cohere through the public API -------------------------------------------

_ROWS = [{"input": {"q": "a"}, "output": "x"}]


@pytest.fixture
def cohere_calls(monkeypatch):
    """A stand-in ``cohere`` module that records what each client method got."""
    calls: list[dict] = []

    # Like the real constructors: explicit keywords only, no sampling arguments.
    class Client:
        def __init__(
            self,
            api_key=None,  # pragma: allowlist secret
            *,
            base_url=None,
            timeout=None,
        ):
            self.api_key = api_key  # pragma: allowlist secret

        def chat(self, **kwargs):
            calls.append(kwargs)
            return "x"

        def generate(self, **kwargs):
            calls.append(kwargs)
            return "x"

    class AsyncClient:
        def __init__(
            self,
            api_key=None,  # pragma: allowlist secret
            *,
            base_url=None,
            timeout=None,
        ):
            self.api_key = api_key  # pragma: allowlist secret

        async def chat(self, **kwargs):
            calls.append(kwargs)
            return "x"

        async def generate(self, **kwargs):
            calls.append(kwargs)
            return "x"

    module = types.ModuleType("cohere")
    for cls in (Client, AsyncClient):
        cls.__module__ = "cohere"
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, "cohere", module)
    return calls


def _tuned(space, method, client="Client"):
    import cohere

    options = {
        "eval_dataset": _ROWS,
        "objectives": ["accuracy"],
        "configuration_space": space,
        "algorithm": "grid",
        "max_trials": 4,
        "offline": True,
        "auto_override_frameworks": True,
        "framework_targets": [f"cohere.{client}"],
    }
    if client == "AsyncClient":

        @traigent.optimize(**options)
        async def agent(q):
            return await getattr(cohere.AsyncClient(), method)()

    else:

        @traigent.optimize(**options)
        def agent(q):
            return getattr(cohere.Client(), method)()

    return agent


@pytest.mark.unit
@pytest.mark.parametrize("client", ["Client", "AsyncClient"])
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize(
    "name,argument,values",
    [
        ("p", "p", [0.2, 0.9]),
        ("top_p", "p", [0.2, 0.9]),
        ("k", "k", [1, 5]),
        ("top_k", "k", [1, 5]),
    ],
)
def test_every_cohere_name_is_applied_in_a_run(
    cohere_calls, client, method, name, argument, values
):
    _tuned({name: values}, method, client).optimize_sync()
    assert sorted(call[argument] for call in cohere_calls) == values
    assert all(set(call) == {argument} for call in cohere_calls)


@pytest.mark.unit
@pytest.mark.parametrize("pair", [("p", "top_p"), ("k", "top_k")])
def test_tuning_both_cohere_names_is_refused_before_the_first_call(cohere_calls, pair):
    agent = _tuned({pair[0]: [1, 2], pair[1]: [3, 4]}, "chat")
    with pytest.raises(ConfigurationError, match="same") as error:
        agent.optimize_sync()
    assert all(f"'{name}'" in str(error.value) for name in pair)
    assert cohere_calls == []


@pytest.mark.unit
def test_both_cohere_names_given_at_call_time_are_refused_too(cohere_calls):
    agent = _tuned({"p": [1, 2]}, "chat")
    with pytest.raises(ConfigurationError, match="same"):
        agent.optimize_sync(configuration_space={"p": [1, 2], "top_p": [3, 4]})
    with pytest.raises(ConfigurationError, match="same"):
        _tuned({"p": [1], "top_p": [3]}, "chat").compare([{"p": 1, "top_p": 3}])
    assert cohere_calls == []


@pytest.mark.unit
def test_a_config_with_both_cohere_names_never_reaches_the_client():
    with pytest.raises(ConfigurationError, match="same"):
        _sent("cohere.Client", "chat", {"p": 0.1, "top_p": 0.2})
