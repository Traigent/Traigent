"""Mock-mode egress guard: references captured before enabling mock mode, the
Rust bridge install path, and a structural drift check over LiteLLM's callables.

Probes that need references taken *before* mock mode run in a subprocess with
sockets, DNS and LiteLLM's native dispatch stubbed to record (never perform) any
egress.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_NET_STUB = """
import os, socket, asyncio, sys, json
os.environ["ENVIRONMENT"] = "development"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ.pop("TRAIGENT_MOCK_LLM", None)
REACHED = []
class NetEgress(BaseException):
    pass
def _rec(kind):
    def f(*a, **k):
        REACHED.append(kind)
        raise NetEgress(kind)
    return f
for _n in ("connect", "connect_ex", "sendto"):
    setattr(socket.socket, _n, _rec("sock." + _n))
socket.getaddrinfo = _rec("getaddrinfo")
socket.gethostbyname = _rec("gethostbyname")
socket.create_connection = _rec("create_connection")
async def _acrec(self, *a, **k):
    REACHED.append("asyncio"); raise NetEgress("asyncio")
asyncio.base_events.BaseEventLoop.create_connection = _acrec
asyncio.base_events.BaseEventLoop.getaddrinfo = _acrec
asyncio.base_events.BaseEventLoop.sock_connect = _acrec
def stub_native():
    import litellm.rust_bridge as rb
    from litellm.rust_bridge import runtime
    def run(*a, **k):
        REACHED.append("native:run"); raise NetEgress("native run")
    async def arun(*a, **k):
        REACHED.append("native:arun"); raise NetEgress("native arun")
    runtime.run = run; runtime.arun = arun
    def gnb(*a, **k):
        REACHED.append("native:get_native_bridge"); raise NetEgress("bridge")
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.startswith("litellm"):
            d = getattr(mod, "__dict__", {})
            if callable(d.get("get_native_bridge")):
                d["get_native_bridge"] = gnb
"""

_PRE_IMPORTED_PROBE = (
    _NET_STUB
    + """
import litellm
stub_native()
# References captured BEFORE mock mode is enabled.
from litellm import moderation, cancel_batch, list_fine_tuning_jobs
try:
    from litellm import get_assistants, create_thread
except ImportError:  # litellm 1.116 removed the Assistants API
    pass
from traigent import testing
from traigent.utils import litellm_interceptor as li
testing.enable_mock_mode_for_quickstart()
base = "http://custom-llm.probe.invalid:9/v1"
calls = {
    "moderation": lambda f: f(input="x", model="openai/omni-moderation-latest",
                              api_key="k", api_base=base),
    "get_assistants": lambda f: f(custom_llm_provider="openai", api_key="k", api_base=base),
    "create_thread": lambda f: f(custom_llm_provider="openai", api_key="k", api_base=base),
    "cancel_batch": lambda f: f("b", custom_llm_provider="openai", api_key="k", api_base=base),
    "list_fine_tuning_jobs": lambda f: f(custom_llm_provider="openai", api_key="k", api_base=base),
}
out = {}
for name, call in calls.items():
    if name not in globals() and not hasattr(litellm, name):
        continue
    try:
        # Looked up by module-global name at call time, as ordinary code does.
        call(globals()[name]); out[name] = "RETURNED"
    except li.MockModeBypassError:
        out[name] = "BLOCKED"
    except BaseException as exc:
        out[name] = "OTHER:" + type(exc).__name__
print(json.dumps({"out": out, "reached": REACHED}))
"""
)

_CLIENT_COMPLETION_PROBE = (
    _NET_STUB
    + """
import litellm
stub_native()
from litellm.utils import client
BODY = []
@client
def completion(*a, **k):
    BODY.append("real"); raise RuntimeError("real completion body reached")
litellm.completion = completion     # a release where completion is an @client wrapper
from litellm import completion as imported_before
from traigent import testing
testing.enable_mock_mode_for_quickstart()
try:
    imported_before(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    err = None
except BaseException as exc:
    err = type(exc).__name__
print(json.dumps({"body": BODY, "err": err, "reached": REACHED}))
"""
)


def _run(script: str) -> dict[str, object]:
    pytest.importorskip("litellm")
    env = dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True")
    env.pop("TRAIGENT_MOCK_LLM", None)
    proc = subprocess.run(  # noqa: S603 - fixed local probe, egress stubbed
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_references_imported_before_mock_mode_to_unwrapped_calls_are_blocked() -> None:
    """``from litellm import moderation`` before mock mode must not reach a host."""
    result = _run(_PRE_IMPORTED_PROBE)
    assert result["reached"] == []
    out = result["out"]
    assert {"moderation", "cancel_batch", "list_fine_tuning_jobs"} <= set(out)  # type: ignore[call-overload]
    assert set(out.values()) == {"BLOCKED"}, out  # type: ignore[union-attr,attr-defined]


def test_completion_imported_before_mock_mode_is_mocked_when_client_wrapped() -> None:
    """With ``completion`` an ``@client`` wrapper, earlier imports reach the mock."""
    result = _run(_CLIENT_COMPLETION_PROBE)
    assert result["body"] == []
    assert result["err"] is None
    assert result["reached"] == []


_DICT_HELD_PROBE = (
    _NET_STUB
    + """
import litellm
stub_native()
HELD = {"moderation": litellm.moderation}   # captured before mock mode, in a dict
from traigent import testing
testing.enable_mock_mode_for_quickstart()
out = {}
chains = {}
for label, base in (("unlisted", "http://custom-llm.probe.invalid:9/v1"),
                    ("listed", "https://api.openai.com/v1")):
    try:
        HELD["moderation"](input="x", model="openai/omni-moderation-latest",
                           api_key="k", api_base=base)
        out[label] = "RETURNED"
    except BaseException as exc:
        out[label] = type(exc).__name__
        names, seen, cur = [], set(), exc
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur)); names.append(type(cur).__name__)
            cur = cur.__cause__ or cur.__context__
        chains[label] = names
print(json.dumps({"out": out, "chains": chains, "reached": REACHED}))
"""
)


def test_dict_held_unwrapped_reference_known_gap_unlisted_host_not_blocked() -> None:
    """KNOWN GAP (documented in MOCK_SCOPE_SUMMARY): a reference held in a dict.

    An unwrapped-call reference captured before mock mode and held anywhere but a
    module global still reaches an UNLISTED custom ``api_base`` (here it gets as
    far as the stubbed socket layer), while a listed provider host is blocked by
    the transport guard. When a fix lands, flip the first assertion on purpose.
    """
    result = _run(_DICT_HELD_PROBE)
    out = result["out"]
    reached = result["reached"]
    # Unlisted host: NOT blocked by the guard, reaches the (stubbed) socket layer.
    assert out["unlisted"] == "NetEgress", out  # type: ignore[index]
    # Listed provider host: blocked by the transport guard before any socket
    # attempt, so only the unlisted call left a trace.
    assert out["listed"] not in {"RETURNED", "NetEgress"}, out  # type: ignore[index]
    # ... and it is the transport guard that stopped it, not some other failure.
    chain = result["chains"]["listed"]  # type: ignore[index]
    assert "MockModeTransportBlockedError" in chain, chain
    assert reached == ["create_connection"], reached


# Known downloads that are not inference calls: tokenizer/model-cost-map fetches
# and a prompt-template helper that fetches a chat template from a hub.
_NON_INFERENCE_ALLOWLIST = frozenset(
    {
        "create_pretrained_tokenizer",
        "prompt_factory",
        "async_safe_get",
        "register_model",
    }
)

_DRIFT_PROBE = (
    _NET_STUB
    + """
import asyncio, importlib, inspect, signal
import litellm
stub_native()
from traigent import testing
testing.enable_mock_mode_for_quickstart()
import traigent.utils.litellm_interceptor as li

MODULES = ["litellm", "litellm.main", "litellm.assistants.main", "litellm.batches.main",
           "litellm.fine_tuning.main", "litellm.files.main", "litellm.responses.main",
           "litellm.rerank_api.main", "litellm.ocr.main", "litellm.search.main",
           "litellm.vector_stores.main", "litellm.videos.main", "litellm.containers.main",
           "litellm.realtime_api.main", "litellm.images.main", "litellm.llms.anthropic.experimental_pass_through.messages.handler"]
names = set(dir(litellm))
try:
    from litellm._lazy_imports import _get_lazy_import_registry
    names |= set(_get_lazy_import_registry())
except Exception:
    pass
cands = {}
for n in sorted(names):
    if n.startswith("_"):
        continue
    try:
        v = getattr(litellm, n)
    except Exception:
        continue
    if inspect.isfunction(v):
        cands.setdefault(id(v), (n, v))
for mn in MODULES:
    try:
        mod = importlib.import_module(mn)
    except Exception:
        continue
    for n, v in list(vars(mod).items()):
        if n.startswith("_") or not inspect.isfunction(v):
            continue
        if getattr(v, "__module__", "").startswith("litellm") or getattr(v, "_traigent_mock_guard", False):
            cands.setdefault(id(v), (n, v))

BASE = "http://custom-llm.probe.invalid:9/v1"
FILL = dict(model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}],
            input="hi", prompt="hi", query="hi", documents=["a"], file=("a.txt", b"x"),
            file_id="file-1", batch_id="b1", fine_tuning_job_id="ft1", assistant_id="a1",
            thread_id="t1", vector_store_id="vs1", container_id="c1", response_id="r1",
            video_id="v1", text="hi", voice="alloy", training_file="file-1",
            purpose="batch", endpoint="/v1/chat/completions", input_file_id="file-1",
            completion_window="24h", role="user", content="hi", custom_llm_provider="openai",
            max_tokens=5, image=("a.png", b"x"), name="n", tools=[], contents="hi",
            document={"type": "document_url", "document_url": BASE}, url=BASE)
class TO(Exception):
    pass
def _alarm(*a):
    raise TO()
signal.signal(signal.SIGALRM, _alarm)
leaks = {}
probed = 0
for _id, (n, fn) in sorted(cands.items(), key=lambda kv: kv[1][0]):
    try:
        sig = inspect.signature(fn)
    except Exception:
        continue
    kw = {}
    var_kw = False
    for p in sig.parameters.values():
        if p.kind is p.VAR_KEYWORD:
            var_kw = True
        elif p.kind is p.VAR_POSITIONAL:
            continue
        elif p.name in FILL:
            kw[p.name] = FILL[p.name]
        elif p.default is p.empty:
            kw[p.name] = "x"
    for extra in ("api_base", "base_url"):
        if var_kw or extra in sig.parameters:
            kw[extra] = BASE
    if var_kw or "api_key" in sig.parameters:
        kw["api_key"] = "sk-dummy-probe"  # pragma: allowlist secret
    for extra in ("num_retries", "max_retries"):
        if var_kw or extra in sig.parameters:
            kw[extra] = 0
    before = len(REACHED)
    probed += 1
    signal.alarm(8)
    try:
        r = fn(**kw)
        if inspect.isawaitable(r):
            asyncio.run(asyncio.wait_for(r, 7))
        elif inspect.isgenerator(r):
            next(r, None)
    except BaseException:
        pass
    finally:
        signal.alarm(0)
    if len(REACHED) > before:
        leaks[n] = REACHED[before:][:2]
print(json.dumps({"probed": probed, "leaks": leaks}))
"""
)


def test_no_public_litellm_callable_reaches_a_socket_under_mock_mode() -> None:
    """Drift check: a new or renamed provider-shaped function must be guarded.

    Every public function is called with a custom ``api_base`` while mock mode
    is on; none may attempt a connection or native dispatch, except the listed
    non-inference downloads.
    """
    result = _run(_DRIFT_PROBE)
    assert result["probed"] >= 150, "candidate enumeration found too few functions"  # type: ignore[operator]
    unexpected = {
        name: why
        for name, why in result["leaks"].items()  # type: ignore[union-attr]
        if name not in _NON_INFERENCE_ALLOWLIST
    }
    assert not unexpected, unexpected
