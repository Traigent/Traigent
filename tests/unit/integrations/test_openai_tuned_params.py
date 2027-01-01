"""The exact request sent when tuned settings reach an OpenAI model.

The real ``openai`` and ``langchain_openai`` clients run against an
``httpx.MockTransport``: no network, no spend.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

openai = pytest.importorskip("openai")

from traigent.config.context import (  # noqa: E402
    ConfigurationContext,
    ConfigurationSpaceContext,
)
from traigent.config.types import TraigentConfig  # noqa: E402
from traigent.integrations.framework_override import (  # noqa: E402
    FrameworkOverrideManager,
)
from traigent.integrations.llms.litellm_plugin import LiteLLMPlugin  # noqa: E402
from traigent.integrations.llms.openai_plugin import OpenAIPlugin  # noqa: E402
from traigent.utils.exceptions import ConfigurationError  # noqa: E402

NEW = "gpt-5.6-luna"
OLD = "gpt-4o-mini"
# Not a provider host, so a test that left mock mode on cannot block the request.
BASE_URL = "http://llm.test/v1"
MESSAGES = [{"role": "user", "content": "hi"}]
TUNED = {"temperature": 0.2, "top_p": 0.5, "max_tokens": 64}

# (model, caller's arguments, tuned values, settings expected on the wire)
REQUESTS = [
    pytest.param(
        NEW,
        {"max_tokens": 9},
        TUNED,
        {
            "temperature": 0.2,
            "top_p": 0.5,
            "max_completion_tokens": 64,
            "reasoning_effort": "none",
        },
        id="new-model",
    ),
    pytest.param(
        f"openai/{NEW}",
        {"max_completion_tokens": 9},
        {"max_tokens": 64},
        {"max_completion_tokens": 64},
        id="token-limit-only-leaves-reasoning-alone",
    ),
    pytest.param(
        NEW,
        {"reasoning_effort": "none"},
        {"temperature": 0.2},
        {"temperature": 0.2, "reasoning_effort": "none"},
        id="caller-turned-reasoning-off",
    ),
    pytest.param(
        NEW,
        {"reasoning_effort": "high"},
        {"temperature": 1.0, "top_p": 1.0, "max_tokens": 64},
        {"temperature": 1.0, "max_completion_tokens": 64, "reasoning_effort": "high"},
        id="api-defaults-while-reasoning",
    ),
    pytest.param(
        NEW,
        {},
        {"frequency_penalty": 0.0, "presence_penalty": 0.0},
        {},
        id="zero-penalties",
    ),
    pytest.param(
        OLD,
        {},
        {**TUNED, "frequency_penalty": 0.3},
        {**TUNED, "frequency_penalty": 0.3},
        id="older-model-unchanged",
    ),
]

# (caller's arguments, tuned values) that cannot be sent as tuned
REFUSED = [
    pytest.param({"reasoning_effort": "high"}, {"temperature": 0.2}, id="temperature"),
    pytest.param({"reasoning_effort": "low"}, {"top_p": 0.5}, id="top-p"),
    pytest.param(
        {"extra_body": {"reasoning_effort": "high"}},
        {"temperature": 0.2},
        id="extra-body",
    ),
    pytest.param({}, {"frequency_penalty": 0.5}, id="frequency-penalty"),
    pytest.param({}, {"presence_penalty": 0.5}, id="presence-penalty"),
    pytest.param(
        {}, {"temperature": 0.2, "reasoning_effort": "high"}, id="trial-effort"
    ),
]


def _transport(sent: list[dict[str, Any]]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": sent[-1]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handle))


def _settings(body: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in body.items() if k not in ("model", "messages", "stream")}


def _trial(values: dict[str, Any]):
    return (
        ConfigurationContext(TraigentConfig.from_dict(values)),
        ConfigurationSpaceContext({key: [value] for key, value in values.items()}),
    )


@pytest.fixture(autouse=True)
def _real_clients(monkeypatch):
    """Other tests can leave mock mode on, which answers before the request."""
    monkeypatch.delenv("TRAIGENT_MOCK_LLM", raising=False)
    monkeypatch.delenv("MOCK_MODE", raising=False)


@pytest.fixture
def override():
    manager = FrameworkOverrideManager()
    yield manager
    manager.deactivate_overrides()


def _sdk_call(
    override: FrameworkOverrideManager,
    model: str,
    caller: dict[str, Any],
    tuned: dict[str, Any],
) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    client = openai.OpenAI(api_key="k", base_url=BASE_URL, http_client=_transport(sent))
    config, space = _trial(tuned)
    with override.override_context(["openai.OpenAI"]), config, space:
        client.chat.completions.create(model=model, messages=MESSAGES, **caller)
    return sent


@pytest.mark.parametrize("model, caller, tuned, expected", REQUESTS)
def test_openai_sdk_request(override, model, caller, tuned, expected) -> None:
    sent = _sdk_call(override, model, caller, tuned)

    assert [_settings(body) for body in sent] == [expected]


@pytest.mark.parametrize("caller, tuned", REFUSED)
def test_openai_sdk_refuses_what_it_cannot_send(override, caller, tuned) -> None:
    with pytest.raises(ConfigurationError):
        _sdk_call(override, NEW, caller, tuned)


@pytest.mark.parametrize(
    "model, expected",
    [
        pytest.param(
            NEW,
            {
                "temperature": 0.2,
                "max_completion_tokens": 64,
                "reasoning_effort": "none",
            },
            id="new-model",
        ),
        pytest.param(
            OLD, {"temperature": 0.2, "max_completion_tokens": 64}, id="older-model"
        ),
    ],
)
@pytest.mark.parametrize("built_in_trial", [True, False], ids=["built", "invoked"])
def test_langchain_request(override, model, expected, built_in_trial) -> None:
    chat_openai = pytest.importorskip("langchain_openai").ChatOpenAI
    sent: list[dict[str, Any]] = []
    http_client = _transport(sent)
    config, space = _trial({"temperature": 0.2, "max_tokens": 64})

    def build():
        return chat_openai(
            model=model, api_key="k", base_url=BASE_URL, http_client=http_client
        )

    llm = None if built_in_trial else build()
    with override.override_context(["langchain_openai.ChatOpenAI"]), config, space:
        (llm or build()).invoke("hi")

    assert [_settings(body) for body in sent] == [expected]


def test_langchain_caller_reasoning_is_not_overridden(override) -> None:
    chat_openai = pytest.importorskip("langchain_openai").ChatOpenAI
    sent: list[dict[str, Any]] = []
    llm = chat_openai(
        model=NEW,
        api_key="k",
        base_url=BASE_URL,
        reasoning_effort="high",
        http_client=_transport(sent),
    )
    config, space = _trial({"temperature": 0.2})

    with override.override_context(["langchain_openai.ChatOpenAI"]), config, space:
        with pytest.raises(ConfigurationError):
            llm.invoke("hi")

    assert sent == []


@pytest.mark.parametrize("plugin", [OpenAIPlugin, LiteLLMPlugin])
@pytest.mark.parametrize(
    "model, expected",
    [
        pytest.param(
            NEW,
            {
                "temperature": 0.2,
                "max_completion_tokens": 64,
                "reasoning_effort": "none",
            },
            id="new-model",
        ),
        pytest.param(OLD, {"temperature": 0.2, "max_tokens": 64}, id="older-model"),
    ],
)
def test_plugin_overrides(plugin, model, expected) -> None:
    result = plugin().apply_overrides(
        {"messages": MESSAGES},
        {"model": model, "temperature": 0.2, "max_tokens": 64},
    )

    assert result == {"messages": MESSAGES, "model": model, **expected}


@pytest.mark.parametrize(
    "model, adapted",
    [
        ("gpt-4o", False),
        ("gpt-5.2", False),
        ("o3", False),
        ("claude-sonnet-4-6", False),
        ("gpt-5.60", False),
        ("gpt-5.6custom", False),
        ("gpt-5.6", True),
        ("gpt-5.6-luna-2026-09-01", True),
        ("gpt-5.6:tag", True),
        ("openai/gpt-5.6-luna", True),
        ("gateway/openai/gpt-5.6-luna", True),
        ("bedrock/openai.gpt-5.6-terra", True),
        ("openai.gpt-5.6-terra", True),
    ],
)
def test_only_the_gpt_5_6_family_is_adapted(override, model, adapted) -> None:
    tuned = {"temperature": 0.2, "max_tokens": 64}

    sent = _sdk_call(override, model, {}, tuned)

    assert _settings(sent[0]) == (
        {"temperature": 0.2, "max_completion_tokens": 64, "reasoning_effort": "none"}
        if adapted
        else tuned
    )


@pytest.mark.parametrize(
    "caller, tuned, expected",
    [
        pytest.param(
            {"max_tokens": 9},
            {"temperature": 0.2},
            {
                "temperature": 0.2,
                "max_completion_tokens": 9,
                "reasoning_effort": "none",
            },
            id="caller-limit-converted-when-reasoning-is-turned-off",
        ),
        pytest.param(
            {"max_tokens": 9, "max_completion_tokens": 8},
            {"temperature": 0.2},
            {
                "temperature": 0.2,
                "max_tokens": 9,
                "max_completion_tokens": 8,
                "reasoning_effort": "none",
            },
            id="both-caller-limits-left-alone",
        ),
        pytest.param(
            {},
            {"temperature": 1.0, "reasoning_effort": "high"},
            {"temperature": 1.0, "reasoning_effort": "high"},
            id="trial-effort-is-sent",
        ),
        pytest.param(
            {},
            {"reasoning_effort": "low"},
            {"reasoning_effort": "low"},
            id="trial-effort-alone-is-sent",
        ),
    ],
)
def test_gpt_5_6_request_details(override, caller, tuned, expected) -> None:
    sent = _sdk_call(override, NEW, caller, tuned)

    assert _settings(sent[0]) == expected


@pytest.mark.parametrize(
    "caller, expected",
    [
        pytest.param({"max_tokens": 9}, {"max_completion_tokens": 9}, id="token-limit"),
        pytest.param(
            {"max_completion_tokens": 9}, {"max_completion_tokens": 9}, id="new-limit"
        ),
        pytest.param(
            {"temperature": 0, "max_tokens": 9},
            {"temperature": 0, "max_completion_tokens": 9, "reasoning_effort": "none"},
            id="temperature",
        ),
        pytest.param(
            {"temperature": 0, "reasoning_effort": "none"},
            {"temperature": 0, "reasoning_effort": "none"},
            id="caller-turned-reasoning-off",
        ),
        pytest.param({"presence_penalty": 0}, {}, id="zero-penalty"),
    ],
)
def test_callers_settings_fit_a_model_traigent_chose(
    override, caller, expected
) -> None:
    sent = _sdk_call(override, OLD, caller, {"model": NEW})

    assert sent[0]["model"] == NEW
    assert _settings(sent[0]) == expected


@pytest.mark.parametrize("marker", ["NOT_GIVEN", "omit"])
def test_omitted_argument_markers_are_not_written_settings(override, marker) -> None:
    omitted = getattr(openai, marker, None)
    if omitted is None:
        pytest.skip(f"this openai version has no {marker}")
    caller = {
        "temperature": omitted,
        "max_completion_tokens": omitted,
        "max_tokens": 9,
    }

    sent = _sdk_call(override, OLD, caller, {"model": NEW})

    assert sent[0]["model"] == NEW
    assert _settings(sent[0]) == {"max_completion_tokens": 9}


def test_a_method_without_trial_settings_is_sent_unchanged(override) -> None:
    sent: list[dict[str, Any]] = []
    client = openai.OpenAI(api_key="k", base_url=BASE_URL, http_client=_transport(sent))
    if not hasattr(client, "responses"):
        pytest.skip("this openai version has no responses API")
    config, space = _trial({"reasoning_effort": "low", "temperature": 0.2})

    with override.override_context(["openai.OpenAI"]), config, space:
        client.responses.create(model=NEW, input="hi")

    assert sent == [{"model": NEW, "input": "hi"}]


def test_callers_settings_are_kept_when_traigent_chose_an_older_model(override) -> None:
    caller = {"temperature": 0, "max_tokens": 9, "presence_penalty": 0.5}

    sent = _sdk_call(override, NEW, caller, {"model": OLD})

    assert _settings(sent[0]) == caller


def test_callers_penalty_is_refused_for_a_model_traigent_chose(override) -> None:
    with pytest.raises(ConfigurationError):
        _sdk_call(override, OLD, {"presence_penalty": 0.5}, {"model": NEW})


@pytest.mark.parametrize("built_in_trial", [True, False], ids=["built", "invoked"])
def test_langchain_settings_fit_a_model_traigent_chose(
    override, built_in_trial
) -> None:
    chat_openai = pytest.importorskip("langchain_openai").ChatOpenAI
    sent: list[dict[str, Any]] = []
    http_client = _transport(sent)
    config, space = _trial({"model": NEW})

    def build():
        return chat_openai(
            model=OLD,
            temperature=0.5,
            max_tokens=9,
            api_key="k",
            base_url=BASE_URL,
            http_client=http_client,
        )

    llm = None if built_in_trial else build()
    with override.override_context(["langchain_openai.ChatOpenAI"]), config, space:
        (llm or build()).invoke("hi")

    assert sent[0]["model"] == NEW
    assert _settings(sent[0]) == {
        "temperature": 0.5,
        "max_completion_tokens": 9,
        "reasoning_effort": "none",
    }


@pytest.mark.parametrize("plugin", [OpenAIPlugin, LiteLLMPlugin])
def test_plugin_converts_the_callers_limit_for_a_model_it_set(plugin) -> None:
    result = plugin().apply_overrides({"max_tokens": 9}, {"model": NEW})

    assert result == {"model": NEW, "max_completion_tokens": 9}


@pytest.mark.parametrize("caller_value", [0.2, 0.9], ids=["equal", "different"])
def test_resilient_override_marks_every_value_it_sets(override, caller_value) -> None:
    override._override_active.enabled = True
    mapping = {"temperature": "temperature", "max_tokens": "max_tokens"}
    config, space = _trial({"temperature": 0.2, "max_tokens": 64})

    with config, space:
        result = override._resilient_kwargs(
            override._override_active,
            {"model": NEW, "temperature": caller_value, "max_tokens": 64},
            mapping,
        )

    assert result == {
        "model": NEW,
        "temperature": 0.2,
        "max_completion_tokens": 64,
        "reasoning_effort": "none",
    }


@pytest.mark.parametrize("plugin", [OpenAIPlugin, LiteLLMPlugin])
@pytest.mark.parametrize("caller_value", [0.2, 0.9], ids=["equal", "different"])
def test_plugin_keeps_the_callers_value(plugin, caller_value) -> None:
    # A plugin never replaces an argument the caller supplied, so Traigent set
    # neither of these and the call is left as written.
    kwargs = {"model": NEW, "temperature": caller_value, "max_tokens": 9}

    result = plugin().apply_overrides(
        kwargs, {"model": NEW, "temperature": 0.2, "max_tokens": 64}
    )

    assert result == kwargs


def test_plugin_converts_the_callers_limit_when_reasoning_is_turned_off() -> None:
    result = OpenAIPlugin().apply_overrides(
        {"max_tokens": 9}, {"model": NEW, "temperature": 0.2}
    )

    assert result == {
        "model": NEW,
        "temperature": 0.2,
        "max_completion_tokens": 9,
        "reasoning_effort": "none",
    }
