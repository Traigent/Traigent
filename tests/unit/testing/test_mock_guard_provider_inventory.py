"""Mock-mode egress guard: provider inventory and LiteLLM call-type coverage.

Offline: sockets are stubbed to fail the test if reached and HTTPX calls go to
an in-memory transport whose handler must never run.
"""

from __future__ import annotations

import asyncio
import re
import socket
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from traigent import testing as traigent_testing
from traigent.config.provider_support import PROVIDER_SPECS
from traigent.utils import mock_transport_guard as guard
from traigent.utils.mock_transport_guard import (
    PROVIDER_HOSTS,
    MockModeTransportBlockedError,
    is_known_llm_provider_host,
)

# Hosts of providers the SDK declares support for (provider registry, plugin
# manifests, LiteLLM routes) that must be covered while mock mode is on.
DECLARED_PROVIDER_HOSTS = (
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "us-central1-aiplatform.googleapis.com",
    "europe-west4-aiplatform.googleapis.com",
    "api.mistral.ai",
    "api.cohere.com",
    "api.cohere.ai",
    "api-inference.huggingface.co",
    "router.huggingface.co",
    "inference-api.nousresearch.com",
    "api.replicate.com",
    "api.voyageai.com",
    "myres.openai.azure.com",
    "myres.eastus2.openai.azure.com",
    "myres.openai.azure.us",
    "myres.openai.azure.cn",
    "myres.cognitiveservices.azure.cn",
    "ep.us-east-1.aws.endpoints.huggingface.cloud",  # multi-label HF endpoint
    "ep.endpoints.huggingface.cloud",
    "eu.api.openai.com",
    "us.api.openai.com",
    "aiplatform.us-central1.rep.googleapis.com",
    "models.inference.ai.azure.com",
    "models.github.ai",
    "api.githubcopilot.com",
    "gigachat.devices.sberbank.ru",
    "ngw.devices.sberbank.ru",
    "chatgpt.com",
    "us-south.ml.cloud.ibm.com",
    "eu-de.ml.cloud.ibm.com",
    "runtime.sagemaker.us-east-1.amazonaws.com",
    "bedrock-runtime.us-east-1.amazonaws.com",
)


@pytest.fixture(autouse=True)
def _mock_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TRAIGENT_MOCK_LLM", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "development")
    traigent_testing._reset_for_tests()
    guard._reset_blocked_calls_for_tests()

    def _no_socket(*args: object, **kwargs: object) -> None:
        raise AssertionError("a socket connect was attempted under mock mode")

    monkeypatch.setattr(socket.socket, "connect", _no_socket)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_socket)
    monkeypatch.setattr(socket, "getaddrinfo", _no_socket)
    traigent_testing.enable_mock_mode_for_quickstart()
    yield
    traigent_testing._reset_for_tests()
    guard._reset_blocked_calls_for_tests()


@pytest.mark.parametrize("host", DECLARED_PROVIDER_HOSTS)
def test_declared_provider_host_is_known(host: str) -> None:
    assert is_known_llm_provider_host(host)


@pytest.mark.parametrize("host", DECLARED_PROVIDER_HOSTS)
def test_declared_provider_host_blocked_before_transport(host: str) -> None:
    httpx = pytest.importorskip("httpx")
    reached: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reached.append(str(request.url))
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(MockModeTransportBlockedError):
            client.post(f"https://{host}/v1/x", json={"q": "secret"})
    assert reached == []


def test_declared_provider_host_blocked_async() -> None:
    httpx = pytest.importorskip("httpx")
    reached: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reached.append(str(request.url))
        return httpx.Response(200, json={})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            await c.post("https://api.voyageai.com/v1/embeddings", json={})

    with pytest.raises(MockModeTransportBlockedError):
        asyncio.run(run())
    assert reached == []


def test_unlisted_custom_endpoint_stays_outside_the_guard() -> None:
    for host in (
        "example.com",
        "api.replicate.com.evil.example",
        "localhost",
        "openai.azure.com.evil.example",
        "api.openai.com.evil.example",
        "aiplatform.rep.googleapis.com.evil.example",
        "models.github.ai.evil.example",
        "eu.api.openai.com.evil.example",
        "myres.openai.azure.com.evil.example",
        "myres.cognitiveservices.azure.com.evil.example",
        "myres.services.ai.azure.com.evil.example",
        "us-central1-aiplatform.googleapis.com.evil.example",
        "aiplatform.us-central1.rep.googleapis.com.evil.example",
        "ep.us-east-1.aws.endpoints.huggingface.cloud.evil.example",
        "us-south.ml.cloud.ibm.com.evil.example",
        "runtime.sagemaker.us-east-1.amazonaws.com.evil.example",
        "bedrock-runtime.us-east-1.vpce.amazonaws.com.evil.example",
    ):
        assert not is_known_llm_provider_host(host)


def test_registry_providers_all_have_hosts() -> None:
    names = {spec.name for spec in PROVIDER_SPECS}
    assert names <= set(PROVIDER_HOSTS)


# Provider token in ``llama_index.<kind>.<token>.<Class>`` -> inventory key.
# A new token in the plugin fails this test until it is mapped (or declared
# local-only), so the host inventory cannot silently lag the plugin manifest.
_LLAMAINDEX_PROVIDER_TO_INVENTORY = {
    "openai": "openai",
    "anthropic": "anthropic",
    "cohere": "cohere",
    "huggingface": "huggingface",
    "replicate": "replicate",
    "palm": "google",
    "langchain": None,  # wrapper around a user-supplied embedding, no own host
}


def test_llamaindex_plugin_providers_are_in_host_inventory() -> None:
    from traigent.integrations.llms.llamaindex_plugin import LlamaIndexPlugin

    tokens = set()
    for target in LlamaIndexPlugin().get_target_classes():
        match = re.match(r"llama_index\.(?:llms|embeddings)\.([a-z_]+)\.", target)
        if match:
            tokens.add(match.group(1))
    unmapped = tokens - set(_LLAMAINDEX_PROVIDER_TO_INVENTORY)
    assert not unmapped, f"map new llamaindex provider(s) to a guard host: {unmapped}"
    for token in tokens:
        key = _LLAMAINDEX_PROVIDER_TO_INVENTORY[token]
        if key is not None:
            missing = f"{token} -> {key} missing from PROVIDER_HOSTS"
            assert key in PROVIDER_HOSTS, missing


def _litellm_client_functions() -> dict[str, object]:
    """Every ``@client`` function LiteLLM binds, found without the source's predicate.

    ``@client`` builds a closure over ``original_function`` and keeps the
    decorated function in ``__wrapped__``; neither is what the guard matches on.
    """
    import sys

    found: dict[str, object] = {}
    for mod_name, module in list(sys.modules.items()):
        if module is None or not (
            mod_name == "litellm" or mod_name.startswith("litellm.")
        ):
            continue
        for attr, value in list(vars(module).items()):
            target = getattr(value, "_traigent_original", value)
            code = getattr(target, "__code__", None)
            if (
                isinstance(code, types.CodeType)
                and "original_function" in code.co_freevars
                and hasattr(target, "__wrapped__")
            ):
                found[f"{mod_name}.{attr}"] = value
    return found


def test_every_litellm_client_entry_point_is_guarded_under_mock() -> None:
    """No ``@client`` function bound in a litellm module escapes the guard."""
    pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    # Newly imported submodules may bind unguarded wrappers; a re-install covers them.
    li.patch_litellm_for_metadata_capture()
    functions = _litellm_client_functions()
    assert len(functions) >= 100, "enumeration found too few @client functions"
    unguarded = [
        name
        for name, fn in functions.items()
        if not getattr(fn, "_traigent_mock_guard", False)
    ]
    assert not unguarded, f"unguarded LiteLLM entry points: {unguarded}"


def test_plugin_declared_litellm_functions_raise_under_mock() -> None:
    """Drive each plugin-declared call; each must raise the bypass error."""
    litellm = pytest.importorskip("litellm")
    from traigent.integrations.llms.litellm_plugin import LiteLLMPlugin
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    lo = _logging_obj("embedding")
    for name in LiteLLMPlugin().get_target_methods()["litellm"]:
        fn = getattr(litellm, name)
        if name in {"completion", "acompletion"}:
            continue  # mocked, not blocked; text_completion is blocked, so driven
        kwargs = {
            "model": "openai/m",
            "input": ["x"],
            "api_key": "k",  # pragma: allowlist secret
            "api_base": "https://unlisted-llm.example/v1",
            "litellm_logging_obj": lo,
        }
        with pytest.raises(li.MockModeBypassError):
            if name.startswith("a"):
                asyncio.run(fn(**kwargs))
            else:
                fn(**kwargs)


def _logging_obj(call_type: str) -> object:
    import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging

    return Logging(
        model="m",
        messages=["x"],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime.now(),
        litellm_call_id="1",
        function_id="1",
    )


def test_caller_supplied_logging_obj_cannot_skip_the_guard_unlisted_host() -> None:
    """``litellm_logging_obj`` skips ``function_setup``; the guard must still hold."""
    litellm = pytest.importorskip("litellm")
    httpx = pytest.importorskip("httpx")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    reached: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reached.append(str(request.url))
        return httpx.Response(200, json={})

    base = "https://unlisted-llm.example/v1"
    saved = litellm.client_session
    litellm.client_session = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        emb = _logging_obj("embedding")
        with pytest.raises(li.MockModeBypassError):
            litellm.embedding(
                model="openai/m",
                input=["x"],
                api_key="k",  # pragma: allowlist secret
                api_base=base,
                litellm_logging_obj=emb,
            )
        with pytest.raises(li.MockModeBypassError):
            asyncio.run(
                litellm.aembedding(
                    model="openai/m",
                    input=["x"],
                    api_key="k",  # pragma: allowlist secret
                    api_base=base,
                    litellm_logging_obj=emb,
                )
            )
        with pytest.raises(li.MockModeBypassError):
            litellm.rerank(
                model="cohere/rerank-english-v3.0",
                query="q",
                documents=["d"],
                api_key="k",  # pragma: allowlist secret
                api_base=base,
                litellm_logging_obj=_logging_obj("rerank"),
            )
    finally:
        litellm.client_session = saved
    assert reached == []


def test_litellm_embedding_fails_closed_under_mock() -> None:
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    with pytest.raises((li.MockModeBypassError, MockModeTransportBlockedError)):
        litellm.embedding(
            model="openai/text-embedding-3-small",
            input=["secret"],
            api_key="sk-dummy",  # pragma: allowlist secret
            api_base="http://127.0.0.1:9",
        )
    with pytest.raises((li.MockModeBypassError, MockModeTransportBlockedError)):
        asyncio.run(
            litellm.aembedding(
                model="openai/text-embedding-3-small",
                input=["secret"],
                api_key="sk-dummy",  # pragma: allowlist secret
                api_base="http://127.0.0.1:9",
            )
        )


def test_inventory_source_is_single_registry() -> None:
    """The flat host set is derived from PROVIDER_HOSTS, not hand-listed."""
    derived = frozenset().union(*(h for h, _p in PROVIDER_HOSTS.values()))
    assert guard.KNOWN_LLM_PROVIDER_HOSTS == derived
    assert Path(guard.__file__).exists()


def test_client_guard_reports_a_positive_count() -> None:
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    assert li._install_client_entry_guards(litellm) >= 100


def test_zero_wrapper_match_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A LiteLLM release the matcher no longer recognises must refuse mock mode."""
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    monkeypatch.setattr(li, "_is_client_wrapper_raw", lambda obj: False)
    with pytest.raises(RuntimeError, match="No LiteLLM @client entry point"):
        li._install_client_entry_guards(litellm)

    outcomes: dict[str, str] = {}
    li.patch_litellm_for_metadata_capture(outcomes)
    assert outcomes["litellm"] == "failed"

    traigent_testing._reset_for_tests()
    with pytest.raises(RuntimeError):
        traigent_testing.enable_mock_mode_for_quickstart()
    assert traigent_testing.is_mock_mode_enabled() is False


_STALE_PROBE = """
import os, sys, json
os.environ["ENVIRONMENT"] = "development"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import litellm
import httpx
stale = litellm.embedding            # captured BEFORE any guard is installed
from traigent import testing
from traigent.utils import litellm_interceptor as li
li._install_client_entry_guards = lambda module: 1   # entry layer neutralised
if os.environ.get("DISABLE_PRE_CALL") == "1":
    li._install_pre_call_guard = lambda module: None
testing.enable_mock_mode_for_quickstart()
reached = []
def handler(request):
    reached.append(str(request.url))
    return httpx.Response(200, json={"data": [{"embedding": [0.1], "index": 0}],
        "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1}, "object": "list"})
litellm.client_session = httpx.Client(transport=httpx.MockTransport(handler))
import datetime
from litellm.litellm_core_utils.litellm_logging import Logging
lo = Logging(model="m", messages=["x"], stream=False, call_type="embedding",
    start_time=datetime.datetime.now(), litellm_call_id="1", function_id="1")
try:
    stale(model="openai/m", input=["x"], api_key="k",
          api_base="https://unlisted-llm.example/v1", litellm_logging_obj=lo)
    err = None
except BaseException as exc:
    err = str(exc)
print(json.dumps({"reached": reached, "err": err}))
"""


def _run_stale_probe(disable_pre_call: bool) -> dict[str, object]:
    import json
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        DISABLE_PRE_CALL="1" if disable_pre_call else "0",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    env.pop("TRAIGENT_MOCK_LLM", None)
    proc = subprocess.run(  # noqa: S603 - fixed local probe, no network
        [sys.executable, "-c", _STALE_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_pre_call_layer_alone_blocks_a_stale_reference_with_logging_obj() -> None:
    """Reference captured before install, entry layer off: only ``pre_call`` stops it."""
    pytest.importorskip("litellm")
    guarded = _run_stale_probe(disable_pre_call=False)
    assert guarded["reached"] == []
    assert "calls are blocked in Traigent mock mode" in str(guarded["err"])
    # Control: without the pre_call layer the same call reaches the transport,
    # so this test fails when that layer is removed.
    unguarded = _run_stale_probe(disable_pre_call=True)
    assert unguarded["reached"], "control: the call should egress without pre_call"


_SETUP_PROBE = """
import os, json, socket
os.environ["ENVIRONMENT"] = "development"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import litellm
import httpx
from traigent import testing
from traigent.utils import litellm_interceptor as li
li._install_client_entry_guards = lambda module: 1   # entry layer neutralised
li._install_pre_call_guard = lambda module: None     # pre_call layer neutralised
li._install_rust_bridge_guard = lambda module: None  # native-dispatch layer too
if os.environ.get("DISABLE_FUNCTION_SETUP") == "1":
    li._install_function_setup_guard = lambda module: None
testing.enable_mock_mode_for_quickstart()
reached = []
def handler(request):
    reached.append(str(request.url))
    return httpx.Response(200, json={"embedding": [0.1]})
litellm.client_session = httpx.Client(transport=httpx.MockTransport(handler))
def no_socket(self, address, *a, **k):
    reached.append("socket:" + str(address))
    raise OSError("probe: no real connection")
socket.socket.connect = no_socket
socket.socket.connect_ex = no_socket
try:
    litellm.embedding(model="ollama/nomic-embed-text", input=["x"],
                      api_base="http://127.0.0.1:9")
    err = None
except BaseException as exc:
    err = str(exc)
print(json.dumps({"reached": reached, "err": err}))
"""


def _run_setup_probe(disable_function_setup: bool) -> dict[str, object]:
    import json
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        DISABLE_FUNCTION_SETUP="1" if disable_function_setup else "0",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    env.pop("TRAIGENT_MOCK_LLM", None)
    proc = subprocess.run(  # noqa: S603 - fixed local probe, no network
        [sys.executable, "-c", _SETUP_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_function_setup_layer_alone_blocks_without_logging_obj() -> None:
    """No logging obj, a pre_call-skipping provider: only function_setup stops it."""
    pytest.importorskip("litellm")
    guarded = _run_setup_probe(disable_function_setup=False)
    assert guarded["reached"] == []
    assert "calls are blocked in Traigent mock mode" in str(guarded["err"])
    # Control: with function_setup also stubbed, the call reaches a transport.
    unguarded = _run_setup_probe(disable_function_setup=True)
    assert unguarded["reached"], (
        "control: the call should egress without function_setup"
    )


@pytest.mark.parametrize(
    "call_type",
    [
        "embedding",
        "aembedding",
        "rerank",
        "arerank",
        "image_generation",
        "aimage_generation",
        "transcription",
        "speech",
        "responses",
        "aresponses",
    ],
)
def test_non_completion_call_types_are_guarded(call_type: str) -> None:
    from traigent.utils import litellm_interceptor as li

    assert li.is_guarded_litellm_call(call_type)


def test_function_setup_blocks_non_completion_call_types_under_mock() -> None:
    """Drive the real hook: every non-completion name raises under mock mode."""
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    for name in ("embedding", "aembedding", "rerank", "image_generation", "responses"):
        with pytest.raises(li.MockModeBypassError):
            litellm.utils.function_setup(name, None, None)


def test_bypass_message_is_call_type_aware() -> None:
    from traigent.utils import litellm_interceptor as li

    with pytest.raises(li.MockModeBypassError) as excinfo:
        li._raise_if_mock_bypass("embedding")
    text = str(excinfo.value)
    assert "LiteLLM embedding calls are blocked in Traigent mock mode" in text
    assert "completion/acompletion only" in text
    assert "re-fetch" not in text
    with pytest.raises(li.MockModeBypassError, match="re-fetch the function"):
        li._raise_if_mock_bypass("completion")
    with pytest.raises(li.MockModeBypassError, match="it is not mocked"):
        li._raise_if_mock_bypass("acompletion")
    with pytest.raises(li.MockModeBypassError, match="re-fetch the function"):
        li._raise_if_mock_bypass()


def test_function_setup_message_names_the_blocked_call() -> None:
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    with pytest.raises(li.MockModeBypassError, match="LiteLLM rerank calls"):
        litellm.utils.function_setup("rerank", None, None)


@pytest.mark.parametrize(
    "name",
    [
        "text_completion",
        "atext_completion",
        "adapter_completion",
        "aadapter_completion",
    ],
)
def test_unmocked_text_completion_gets_the_blocked_message(name: str) -> None:
    from traigent.utils import litellm_interceptor as li

    with pytest.raises(li.MockModeBypassError) as excinfo:
        li._raise_if_mock_bypass(name)
    assert f"LiteLLM {name} calls are blocked" in str(excinfo.value)
    assert "re-fetch" not in str(excinfo.value)


def test_call_type_enum_is_normalised_in_the_message() -> None:
    pytest.importorskip("litellm")
    from litellm.types.utils import CallTypes

    from traigent.utils import litellm_interceptor as li

    with pytest.raises(li.MockModeBypassError) as excinfo:
        li._raise_if_mock_bypass(CallTypes.embedding)
    assert "LiteLLM embedding calls are blocked" in str(excinfo.value)
    assert "CallTypes" not in str(excinfo.value)
    with pytest.raises(li.MockModeBypassError, match="re-fetch the function"):
        li._raise_if_mock_bypass(CallTypes.completion)


@pytest.fixture
def _rust_bridge_stub(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the Rust bridge dispatch so a leak is recorded, never executed."""
    runtime = pytest.importorskip("litellm.rust_bridge.runtime")
    reached: list[str] = []

    def _run(*args: object, **kwargs: object) -> None:
        reached.append("run")
        raise AssertionError("rust bridge dispatch reached under mock mode")

    async def _arun(*args: object, **kwargs: object) -> None:
        reached.append("arun")
        raise AssertionError("rust bridge dispatch reached under mock mode")

    monkeypatch.setattr(runtime, "run", _run)
    monkeypatch.setattr(runtime, "arun", _arun)
    return reached


def test_moderation_and_assistants_with_custom_api_base_are_blocked(
    _rust_bridge_stub: list[str],
) -> None:
    """Non-``@client`` provider calls with a custom host raise, sockets untouched."""
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    base = "http://127.0.0.1:9"
    key = "k"  # pragma: allowlist secret
    with pytest.raises(li.MockModeBypassError):
        litellm.moderation(
            input="x", model="openai/omni-moderation-latest", api_key=key, api_base=base
        )
    if hasattr(litellm, "get_assistants"):  # removed in litellm 1.116
        with pytest.raises(li.MockModeBypassError):
            litellm.get_assistants(
                custom_llm_provider="openai", api_key=key, api_base=base
            )
        with pytest.raises(li.MockModeBypassError):
            asyncio.run(
                litellm.aget_assistants(
                    custom_llm_provider="openai", api_key=key, api_base=base
                )
            )
    with pytest.raises(li.MockModeBypassError):
        litellm.cancel_batch(
            "b", custom_llm_provider="openai", api_key=key, api_base=base
        )
    with pytest.raises(li.MockModeBypassError):
        litellm.list_fine_tuning_jobs(
            custom_llm_provider="openai", api_key=key, api_base=base
        )
    with pytest.raises(li.MockModeBypassError):
        asyncio.run(
            litellm.acount_tokens(
                model="anthropic/claude-3-5-sonnet-20241022",
                messages=[{"role": "user", "content": "x"}],
                api_key=key,
                api_base=base,
            )
        )
    assert _rust_bridge_stub == []


def test_every_listed_unwrapped_provider_call_is_guarded() -> None:
    """Flag check only: calling ``ocr`` and friends unguarded could egress."""
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    present = [n for n in li._UNWRAPPED_PROVIDER_CALLS if hasattr(litellm, n)]
    missing = set(li._UNWRAPPED_PROVIDER_CALLS) - set(present)
    # litellm 1.116 removed the whole Assistants API; nothing else may be gone.
    assert missing in (set(), _ASSISTANTS_API_CALLS), missing
    unguarded = [
        n
        for n in present
        if not getattr(getattr(litellm, n), "_traigent_mock_guard", False)
    ]
    assert not unguarded, unguarded


def test_rust_bridge_dispatch_is_blocked_before_any_native_call(
    _rust_bridge_stub: list[str],
) -> None:
    runtime = pytest.importorskip("litellm.rust_bridge.runtime")
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    # Wrap the stubs now installed on the module (a prior install guarded the
    # real functions, which the fixture replaced).
    li._install_rust_bridge_guard(litellm)
    sentinel = object()
    with pytest.raises(li.MockModeBypassError, match="rust_bridge"):
        runtime.run(sentinel, binding=sentinel, native=sentinel, python=sentinel)
    with pytest.raises(li.MockModeBypassError, match="rust_bridge"):
        asyncio.run(
            runtime.arun(sentinel, binding=sentinel, native=sentinel, python=sentinel)
        )
    assert _rust_bridge_stub == []


def test_install_path_blocks_rust_bridge_dispatch(
    _rust_bridge_stub: list[str],
) -> None:
    """The real install entry point (not the helper) guards ``run``/``arun``."""
    runtime = pytest.importorskip("litellm.rust_bridge.runtime")
    pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    sentinel = object()
    with pytest.raises(li.MockModeBypassError, match="rust_bridge"):
        runtime.run(sentinel, binding=sentinel, native=sentinel, python=sentinel)
    with pytest.raises(li.MockModeBypassError, match="rust_bridge"):
        asyncio.run(
            runtime.arun(sentinel, binding=sentinel, native=sentinel, python=sentinel)
        )
    assert _rust_bridge_stub == []


def test_renamed_rust_bridge_dispatch_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bridge whose ``run``/``arun`` disappeared must refuse, not pass silently."""
    runtime = pytest.importorskip("litellm.rust_bridge.runtime")
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    monkeypatch.delattr(runtime, "run")
    with pytest.raises(RuntimeError, match="Rust bridge"):
        li._install_rust_bridge_guard(litellm)
    outcomes: dict[str, str] = {}
    li.patch_litellm_for_metadata_capture(outcomes)
    assert outcomes["litellm"] == "failed"


def test_native_binding_load_is_blocked_except_local_token_counting() -> None:
    """Second choke point: loading a native binding fails under mock mode."""
    pytest.importorskip("litellm")
    from litellm.rust_bridge.bindings import NativeBinding

    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    with pytest.raises(li.MockModeBypassError, match="rust_bridge"):
        NativeBinding("completion", validate=lambda value: None).load()
    counter = NativeBinding("TokenCounter", validate=lambda value: None)
    counter.override("local-counter")
    assert counter.load() == "local-counter"


def test_adapter_completion_is_blocked_not_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``adapter_completion`` reaches ``completion`` by an internal reference."""
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    class _Adapter:
        def translate_completion_input_params(self, kwargs: dict) -> dict:
            return {
                "model": "openai/m",
                "messages": [{"role": "user", "content": "x"}],
                "api_base": "http://127.0.0.1:9",
                "api_key": "k",  # pragma: allowlist secret
            }

    monkeypatch.setattr(litellm, "adapters", [{"id": "t", "adapter": _Adapter()}])
    li.patch_litellm_for_metadata_capture()
    with pytest.raises(li.MockModeBypassError, match="it is not mocked"):
        litellm.adapter_completion(adapter_id="t")


_ASSISTANTS_API_CALLS = frozenset(
    {
        "get_assistants", "aget_assistants", "create_assistants",
        "acreate_assistants", "delete_assistant", "adelete_assistant",
        "create_thread", "acreate_thread", "get_thread", "aget_thread",
        "add_message", "a_add_message", "get_messages", "aget_messages",
        "run_thread", "arun_thread", "run_thread_stream", "arun_thread_stream",
    }
)  # fmt: skip

# Written out independently of ``UNWRAPPED_PROVIDER_CALLS`` (which the summary is
# built from), so dropping or renaming an entry there fails this test.
_EXPECTED_GUARDED_UNWRAPPED_CALLS = frozenset(
    {
        "moderation", "ocr", "aocr", "ahealth_check", "anthropic_messages",
        "anthropic_messages_handler", "completion_with_retries",
        "acompletion_with_retries", "responses_with_retries",
        "aresponses_with_retries", "aresponses_api_with_mcp",
        "get_assistants", "aget_assistants", "create_assistants",
        "acreate_assistants", "delete_assistant", "adelete_assistant",
        "create_thread", "acreate_thread", "get_thread", "aget_thread",
        "add_message", "a_add_message", "get_messages", "aget_messages",
        "run_thread", "arun_thread", "run_thread_stream", "arun_thread_stream",
        "cancel_batch", "acancel_batch", "list_fine_tuning_jobs",
        "alist_fine_tuning_jobs", "file_content_streaming", "acount_tokens",
    }
)  # fmt: skip


def test_scope_summary_names_every_guarded_unwrapped_call() -> None:
    from traigent.utils import litellm_interceptor as li
    from traigent.utils.mock_transport_guard import (
        MOCK_SCOPE_SUMMARY,
        UNWRAPPED_PROVIDER_CALLS,
    )

    assert set(UNWRAPPED_PROVIDER_CALLS) == _EXPECTED_GUARDED_UNWRAPPED_CALLS
    assert set(li._UNWRAPPED_PROVIDER_CALLS) == _EXPECTED_GUARDED_UNWRAPPED_CALLS
    for name in _EXPECTED_GUARDED_UNWRAPPED_CALLS:
        assert re.search(rf"\b{re.escape(name)}\b", MOCK_SCOPE_SUMMARY), name
    assert "adapter_completion" in MOCK_SCOPE_SUMMARY
    assert "batch_completion" in MOCK_SCOPE_SUMMARY
    assert "mocked" in MOCK_SCOPE_SUMMARY.split("batch_completion", 1)[1][:200]


def test_router_completion_is_mocked_not_blocked_and_makes_no_network_call() -> None:
    """``Router`` completion returns the mock response under mock mode (#2813)."""
    litellm = pytest.importorskip("litellm")
    from traigent.utils import litellm_interceptor as li

    li.patch_litellm_for_metadata_capture()
    router = litellm.Router(
        model_list=[
            {
                "model_name": "m",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "k",  # pragma: allowlist secret
                },
            }
        ]
    )
    response = router.completion(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )
    assert response.choices[0].message.content == "This is a mock response for testing."
