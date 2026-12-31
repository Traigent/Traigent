"""Transport-level guard: block known LLM provider hosts while mock mode is on.

Mock mode (``TRAIGENT_MOCK_LLM=true`` or
:func:`traigent.testing.enable_mock_mode_for_quickstart`) promises that no real
LLM call is made. Interceptors cover LiteLLM and LangChain entry points, but a
raw ``openai`` / ``anthropic`` client, or a LiteLLM call that supplies its own
``litellm_logging_obj``, never passes through them (#2418). This guard sits at
the HTTP send boundary instead:

* ``httpx.Client.send`` / ``httpx.AsyncClient.send`` (and the same on
  ``httpx2``, which the installed ``anthropic`` uses) -- the call made by
  ``openai`` (``_base_client.py`` ``_send_request``), ``anthropic``
  (``_base_client.py`` ``self._client.send``) and LiteLLM's ``HTTPHandler`` /
  ``AsyncHTTPHandler`` (``self.client.send``), including its aiohttp transport,
  which is an httpx transport reached through ``AsyncClient.send``.
* ``aiohttp.connector.BaseConnector.connect`` -- LiteLLM's
  ``BaseLLMAIOHTTPHandler`` calls ``ClientSession.post`` directly, bypassing
  httpx. ``connect`` receives the ``ClientRequest`` whose ``url`` is already
  resolved (``base_url`` + relative path, yarl-canonicalized) and is entered
  once per redirect hop and per pooled reuse. ``ClientSession._request`` is
  also checked (early, unresolved) for a clearer failure point.
* ``requests.Session.send`` -- ``resolve_redirects`` calls it for every hop.
* ``botocore.httpsession.URLLib3Session.send`` -- the send boundary of every
  ``boto3`` / ``botocore`` client, including ``bedrock-runtime`` (#2811).
  ``aiobotocore`` / ``aioboto3`` send through aiohttp and are covered by the
  aiohttp patches above.
* ``grpc.secure_channel`` / ``grpc.insecure_channel`` (and the ``grpc.aio``
  twins) -- gRPC clients such as ``google-generativeai`` and Vertex AI open a
  channel to the provider host (#2811). The target is checked at channel
  creation, before any connection.

NOT covered: direct ``urllib3``, ``http.client``, ``urllib.request`` and
``websockets`` use; ``httpx`` transports called without ``Client.send``; and a
gRPC ``secure_channel`` / ``insecure_channel`` reference imported with
``from grpc import ...`` before the guard was installed.

httpx/httpx2 are guarded at ``_send_single_request`` (called once per redirect
hop by ``_send_handling_redirects``) as well as at ``send``, so a redirect from
an allowed host to a provider host is blocked before the second hop is sent.

Residual (documented, not covered): an unwrapped-call reference (moderation,
the Assistants API, batches, ...) captured before mock mode was enabled and held
anywhere other than a module global (a dict, a class attribute, a closure, a
default argument) still reaches an unlisted custom ``api_base``; listed
provider hosts stay blocked by the transport guard. A reference captured after
mock mode was activated is guarded: ``TRAIGENT_MOCK_LLM`` activation installs
the LiteLLM call guards when ``import traigent`` runs (or, when LiteLLM is not
imported yet, when LiteLLM is first imported); a flag set in ``os.environ``
after ``import traigent`` takes effect at the first evaluation (or call
``enable_mock_mode_for_quickstart()``). Also: a LiteLLM function
reference captured before mock mode was enabled, called with a caller-supplied
``litellm_logging_obj``, to a provider request path that skips
``Logging.pre_call`` at a custom ``api_base`` outside the host list. What was
traced (grep of the installed LiteLLM, not exhaustive): the provider handler
directories of chatgpt, gigachat, github_copilot, ollama and watsonx contain no
``pre_call`` call (a shared handler could still reach one); huggingface calls
it only in its embedding handler; sagemaker and vertex_ai call it on some paths
only. Default hosts of those providers are listed here; on the ``pre_call`` layer a
block surfaces wrapped as a ``litellm.InternalServerError``.

The mock flag is read at call time, so the guard is inert when mock mode is
off. Errors are closed: only the matched host name is named (for pattern families
it includes the user's own resource label), never the path, query, headers,
body or credentials.

The covered hosts are per SDK provider (``PROVIDER_HOSTS``); a test pins that
every provider in ``traigent.config.provider_support.PROVIDER_SPECS`` has at
least one covered host (#2811).
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import re
import sys
import threading
import types
from typing import Any
from urllib.parse import urlsplit

from traigent.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "UNWRAPPED_PROVIDER_CALLS",
    "GUARDED_TRANSPORTS",
    "KNOWN_LLM_PROVIDER_HOSTS",
    "MOCK_SCOPE_SUMMARY",
    "MockModeTransportBlockedError",
    "PROVIDER_HOSTS",
    "install_litellm_mock_guards",
    "install_mock_transport_guard",
    "is_known_llm_provider_host",
    "mock_blocked_calls",
]

# An AWS region label (us-east-1, eu-central-2, us-gov-west-1, eusc-de-east-1,
# cn-north-1): letters-and-dashes ending in a digit, never a bare service name.
_AWS_REGION = r"[a-z]{2,5}(?:-[a-z]+)+-\d+"
# Every DNS suffix botocore's endpoint data resolves for the AWS partitions that
# offer Bedrock, including the dual-stack names.
_AWS_DNS_SUFFIX = (
    r"(?:amazonaws\.com(?:\.cn)?|amazonaws\.eu|api\.aws"
    r"|api\.amazonwebservices\.(?:com\.cn|eu))"
)

# Hosts per provider the SDK registers (keys are the canonical names in
# ``traigent.config.provider_support.PROVIDER_SPECS``; a test fails when a
# registered provider is missing here). Each value is (literal hosts, anchored
# patterns; the Azure patterns span several DNS labels, the others one label
# per wildcard).
PROVIDER_HOSTS: dict[str, tuple[frozenset[str], tuple[re.Pattern[str], ...]]] = {
    "openai": (
        frozenset({"api.openai.com"}),
        # Regional / data-residency endpoints: eu.api.openai.com, us.api.openai.com.
        (re.compile(r"^[a-z0-9-]+\.api\.openai\.com$"),),
    ),
    "anthropic": (frozenset({"api.anthropic.com"}), ()),
    "google": (
        frozenset({"generativelanguage.googleapis.com", "aiplatform.googleapis.com"}),
        (
            # Vertex AI regional endpoints, e.g. us-central1-aiplatform.googleapis.com.
            re.compile(r"^[a-z0-9-]+-aiplatform\.googleapis\.com$"),
            # Regional endpoints: aiplatform.us-central1.rep.googleapis.com.
            re.compile(r"^aiplatform\.[a-z0-9-]+\.rep\.googleapis\.com$"),
            # mTLS endpoints: [region-]aiplatform.mtls.googleapis.com and
            # generativelanguage.mtls.googleapis.com.
            re.compile(r"^(?:[a-z0-9-]+-)?aiplatform\.mtls\.googleapis\.com$"),
            re.compile(r"^generativelanguage\.mtls\.googleapis\.com$"),
        ),
    ),
    "mistral": (frozenset({"api.mistral.ai"}), ()),
    "cohere": (frozenset({"api.cohere.ai", "api.cohere.com"}), ()),
    "huggingface": (
        frozenset({"api-inference.huggingface.co", "router.huggingface.co"}),
        (re.compile(r"^(?:[a-z0-9-]+\.)+endpoints\.huggingface\.cloud$"),),
    ),
    "azure_openai": (
        frozenset(),
        (
            # Azure public, US Government (.us) and China (.cn) clouds; the
            # resource label may be multi-label (custom subdomain / region).
            re.compile(r"^(?:[a-z0-9-]+\.)+openai\.azure\.(?:com|us|cn)$"),
            # Deliberately broad: Azure OpenAI is served from here too, and the
            # host cannot tell it from Speech/Vision resources, which are then
            # blocked in a mock run as well.
            re.compile(r"^(?:[a-z0-9-]+\.)+cognitiveservices\.azure\.(?:com|us|cn)$"),
            re.compile(r"^(?:[a-z0-9-]+\.)+services\.ai\.azure\.(?:com|us|cn)$"),
            # Azure AI Model Inference / GitHub Models (Azure-hosted).
            re.compile(r"^models\.inference\.ai\.azure\.com$"),
            re.compile(r"^models\.github\.ai$"),
        ),
    ),
    "bedrock": (
        frozenset(),
        (
            # bedrock, bedrock-runtime, bedrock-agent(-runtime), -fips variants,
            # in every endpoint suffix botocore resolves: amazonaws.com(.cn|.eu),
            # and the dual-stack api.aws / api.amazonwebservices.* names. The
            # label after the service must look like a region ("us-east-1"),
            # so an S3 bucket named "bedrock-logs" (bedrock-logs.s3.amazonaws.com)
            # is not mistaken for the service.
            re.compile(rf"^bedrock[a-z-]*\.{_AWS_REGION}\.{_AWS_DNS_SUFFIX}$"),
            # Interface VPC endpoints.
            re.compile(
                rf"^([a-z0-9-]+\.)?bedrock[a-z-]*\.{_AWS_REGION}\.vpce\.amazonaws\.com$"
            ),
        ),
    ),
    "nous": (frozenset({"inference-api.nousresearch.com"}), ()),
    # Providers the SDK integrates through plugin manifests rather than the
    # provider registry. ``replicate``: LlamaIndex ``Replicate`` plugin target;
    # ``voyage``: LiteLLM embedding provider.
    "replicate": (frozenset({"api.replicate.com"}), ()),
    "voyage": (frozenset({"api.voyageai.com"}), ()),
    # Providers LiteLLM reaches that are in neither registry. LiteLLM entry
    # points are also blocked at the call boundary under mock mode
    # (``litellm_interceptor``), but this list is defense in depth for every
    # other client of these vendors (raw SDKs, ``requests``, ...) and must stay
    # as complete as the supported routes.
    "litellm_routed": (
        frozenset(
            {
                "api.groq.com",
                "api.together.xyz",
                "api.together.ai",
                "api.deepseek.com",
                "openrouter.ai",
                "api.x.ai",
                "api.fireworks.ai",
                "api.perplexity.ai",
                "api.cerebras.ai",
                "api.sambanova.ai",
                "api.jina.ai",
                "api.ai21.com",
                "codestral.mistral.ai",
                "integrate.api.nvidia.com",
                # Default hosts of LiteLLM providers with request paths that skip
                # ``Logging.pre_call`` (grep of the installed litellm llms/
                # source; see the module docstring for what was traced):
                "api.githubcopilot.com",  # github_copilot
                "gigachat.devices.sberbank.ru",  # gigachat API
                "ngw.devices.sberbank.ru",  # gigachat OAuth
                "chatgpt.com",  # chatgpt (backend-api/codex)
                "iam.cloud.ibm.com",  # watsonx IAM token endpoint
            }
        ),
        (
            # watsonx regional endpoints, e.g. us-south.ml.cloud.ibm.com.
            re.compile(r"^[a-z0-9-]+\.ml\.cloud\.ibm\.com$"),
            # SageMaker runtime: runtime.sagemaker.<region>.<dns suffix>.
            re.compile(rf"^runtime\.sagemaker\.{_AWS_REGION}\.{_AWS_DNS_SUFFIX}$"),
        ),
    ),
}

#: Flat view of every literal host in :data:`PROVIDER_HOSTS` (single source).
KNOWN_LLM_PROVIDER_HOSTS: frozenset[str] = frozenset().union(
    *(hosts for hosts, _patterns in PROVIDER_HOSTS.values())
)

_PROVIDER_HOST_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    pattern for _hosts, patterns in PROVIDER_HOSTS.values() for pattern in patterns
)

#: LiteLLM functions that reach a provider but are not ``@client``-wrapped, so
#: no ``function_setup`` hook runs for them (enumerated in the installed
#: version). ``litellm_interceptor`` guards each by name under mock mode and the
#: activation banner lists them, so both read this one tuple.
UNWRAPPED_PROVIDER_CALLS: tuple[str, ...] = (
    "moderation",
    "ocr",
    "aocr",
    "ahealth_check",
    "anthropic_messages",
    "anthropic_messages_handler",
    "completion_with_retries",
    "acompletion_with_retries",
    "responses_with_retries",
    "aresponses_with_retries",
    "aresponses_api_with_mcp",
    # Assistants API (litellm.assistants.main)
    "get_assistants",
    "aget_assistants",
    "create_assistants",
    "acreate_assistants",
    "delete_assistant",
    "adelete_assistant",
    "create_thread",
    "acreate_thread",
    "get_thread",
    "aget_thread",
    "add_message",
    "a_add_message",
    "get_messages",
    "aget_messages",
    "run_thread",
    "arun_thread",
    "run_thread_stream",
    "arun_thread_stream",
    # Batches, fine-tuning, files and token counting
    "cancel_batch",
    "acancel_batch",
    "list_fine_tuning_jobs",
    "alist_fine_tuning_jobs",
    "file_content_streaming",
    "acount_tokens",
)

#: What mock mode simulates, shared by the activation banner and the guard
#: error so the two cannot disagree (#2811, #2813).
MOCK_SCOPE_SUMMARY = (
    "Mock mode simulates LiteLLM completion/acompletion, the SDK's Bedrock chat "
    "client and the LangChain ChatOpenAI, ChatAnthropic and langchain_aws "
    "Bedrock chat classes. "
    "Embeddings (litellm.embedding, LangChain Embeddings) and other chat "
    "classes (for example ChatGoogleGenerativeAI) are not mocked: every "
    "LiteLLM @client function other than completion/acompletion, plus "
    f"{', '.join(UNWRAPPED_PROVIDER_CALLS)} and the Rust bridge dispatch "
    "(litellm.rust_bridge.runtime run/arun), is blocked with an error, "
    "not mocked (including adapter_completion/aadapter_completion and any "
    "completion LiteLLM makes through its own internal references), while the "
    "other classes are blocked only at known provider hosts. Router completion "
    "and batch_completion/batch_completion_models are mocked (each item gets the "
    "mock response), not blocked. "
    "Residual: an unwrapped-call reference (moderation, Assistants API, "
    "batches, ...) captured before mock mode was activated and held anywhere other than a "
    "module global (dict, class attribute, closure, default argument) still "
    "reaches an unlisted custom api_base; listed provider hosts stay blocked. "
    "Also not blocked: a LiteLLM call that holds a function reference captured "
    "before mock mode was enabled, passes litellm_logging_obj, targets a "
    "provider request path that skips LiteLLM's pre-call hook (traced: no "
    "pre_call call in the ollama and watsonx handlers; some paths of "
    "vertex_ai, sagemaker and huggingface skip it) and uses a custom api_base. "
    "Activation: the LiteLLM guards are installed when the flag is in the "
    "environment, or in a .env read by import traigent; a flag set in os.environ "
    "after import traigent takes effect at the first evaluation (or call "
    "enable_mock_mode_for_quickstart())."
)

#: Transports the guard covers, for the banner and docs (#2811).
GUARDED_TRANSPORTS = (
    "httpx, aiohttp, requests, botocore (boto3) and gRPC channels (LiteLLM's "
    "native Rust bridge is not host-checked; its dispatch is blocked at entry)"
)


def _http_request_error_bases() -> tuple[type[Exception], ...]:
    """``RequestError`` classes of the installed httpx / httpx2 packages.

    Vendor SDKs (openai >= 3, anthropic) only translate transport failures
    that derive from their HTTP library's ``RequestError`` into their own
    connection error; anything else escapes unwrapped. The guard error must
    look like a transport failure to them, as it did when those SDKs caught
    every exception, so a blocked call surfaces the same way for every vendor
    (the block is still logged with the mock-mode explanation).
    """
    bases: list[type[Exception]] = []
    for name in ("httpx", "httpx2"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        bases.append(module.RequestError)
    return tuple(bases)


class MockModeTransportBlockedError(RuntimeError, *_http_request_error_bases()):  # type: ignore[misc]
    """A request to a known LLM provider host was blocked under mock mode."""


def _canonical_host(host: str) -> str:
    """Lowercase, strip a trailing dot, and IDNA-normalize ``host``.

    Unicode label separators (e.g. U+3002) and non-ASCII look-alikes are folded
    the way the URL libraries fold them before connecting, so the match sees the
    same name the socket layer will resolve. A name IDNA rejects is matched
    as-is (lowercased).
    """
    cleaned = host.strip().rstrip(".\u3002\uff0e\uff61").lower()
    try:
        return cleaned.encode("idna").decode("ascii").rstrip(".")
    except UnicodeError:
        return cleaned


def is_known_llm_provider_host(host: str | None) -> bool:
    """True iff ``host`` (parsed, case-insensitive) is a known provider host."""
    if not host:
        return False
    normalized = _canonical_host(host)
    if normalized in KNOWN_LLM_PROVIDER_HOSTS:
        return True
    return any(p.match(normalized) for p in _PROVIDER_HOST_PATTERNS)


def _hosts_of(url: Any) -> list[str]:
    """Every host a URL parser could read from ``url``.

    ``urlsplit`` and urllib3 disagree on some authorities (for example a
    backslash before ``@``); the guard checks each reading so a provider host
    cannot hide behind the parser that connects while another one is asked.
    """
    hosts: list[str] = []
    host = getattr(url, "host", None)
    if isinstance(host, str):
        hosts.append(host)
        return hosts
    text = str(url)
    try:
        split_host = urlsplit(text).hostname
    except ValueError:
        split_host = None
    if split_host:
        hosts.append(split_host)
    try:
        from urllib3.util import parse_url

        urllib3_host = parse_url(text).host
    except Exception:  # unparsable under urllib3: only the other reading counts
        urllib3_host = None
    if urllib3_host and urllib3_host not in hosts:
        hosts.append(urllib3_host)
    return hosts


def _host_of(url: Any) -> str | None:
    hosts = _hosts_of(url)
    return hosts[0] if hosts else None


_blocked_lock = threading.Lock()
_blocked_hosts: dict[str, int] = {}


def mock_blocked_calls() -> dict[str, int]:
    """Snapshot of blocked-call counts per host since process start (#2812).

    Host names only, never paths or credentials; a pattern host can carry a
    customer's resource label.
    """
    with _blocked_lock:
        return dict(_blocked_hosts)


def _reset_blocked_calls_for_tests() -> None:
    with _blocked_lock:
        _blocked_hosts.clear()


def _record_block(host: str) -> bool:
    """Count a block; return True the first time ``host`` is blocked."""
    with _blocked_lock:
        first = host not in _blocked_hosts
        _blocked_hosts[host] = _blocked_hosts.get(host, 0) + 1
    return first


def _raise_if_blocked(url: Any) -> None:
    host = next((h for h in _hosts_of(url) if is_known_llm_provider_host(h)), None)
    if host is None:
        return
    from traigent.utils.env_config import is_mock_llm

    if is_mock_llm():
        name = _canonical_host(str(host))
        message = (
            f"Traigent mock mode blocked a request to a known LLM provider "
            f"host ({name}). Mock mode promises no real LLM calls. "
            f"{MOCK_SCOPE_SUMMARY} To allow real requests, call "
            "traigent.testing.disable_mock_mode() (and unset the legacy mock "
            "environment flag)."
        )
        # Vendor SDKs wrap this error into a bare "Connection error." that
        # reads like an outage (#2812), so say it once where it cannot be
        # swallowed. One warning per host keeps a many-trial run readable.
        if _record_block(name):
            logger.warning("%s", message)
        from traigent.utils.mock_provenance import note_mock_blocked

        note_mock_blocked(name)
        raise MockModeTransportBlockedError(message)


def _guard_call(url_of: Any, *args: Any, **kwargs: Any) -> None:
    """Raise when this call targets a provider host under mock mode.

    The mock flag is read first, so with mock off the guard never evaluates
    ``url_of``: a request type it cannot read can never break real traffic.
    Under mock a host that cannot be read fails closed (an unreadable request
    could be a provider call).
    """
    from traigent.utils.env_config import is_mock_llm

    if not is_mock_llm():
        return
    try:
        url = url_of(*args, **kwargs)
    # Fail closed, whatever the shape of the call.
    except Exception as exc:  # noqa: BLE001
        raise MockModeTransportBlockedError(
            "Traigent mock mode blocked a request because the guard could not "
            "determine its destination host. Mock mode promises no real LLM "
            "calls. To allow real requests, call "
            "traigent.testing.disable_mock_mode()."
        ) from exc
    _raise_if_blocked(url)


_install_lock = threading.RLock()


def _wrap_sync(original: Any, url_of: Any) -> Any:
    @functools.wraps(original)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        _guard_call(url_of, self, *args, **kwargs)
        return original(self, *args, **kwargs)

    guarded._traigent_mock_transport_guard = True  # type: ignore[attr-defined]
    guarded._traigent_original = original  # type: ignore[attr-defined]
    return guarded


def _wrap_async(original: Any, url_of: Any) -> Any:
    @functools.wraps(original)
    async def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        _guard_call(url_of, self, *args, **kwargs)
        return await original(self, *args, **kwargs)

    guarded._traigent_mock_transport_guard = True  # type: ignore[attr-defined]
    guarded._traigent_original = original  # type: ignore[attr-defined]
    return guarded


def _patch(owner: Any, name: str, wrapper_factory: Any, url_of: Any) -> None:
    current = getattr(owner, name)
    if getattr(current, "_traigent_mock_transport_guard", False):
        return
    setattr(owner, name, wrapper_factory(current, url_of))


def install_mock_transport_guard() -> None:
    """Install the guard on httpx (and aiohttp / requests when importable).

    Idempotent and thread-safe. ``httpx`` is a hard SDK dependency, so a
    failure to patch it raises (callers fail closed). ``aiohttp`` and
    ``requests`` are patched only when the package is importable; an import
    failure means the library is absent, but a patch failure raises.
    """
    with _install_lock:
        import httpx

        # ``httpx2`` is the separate package newer ``anthropic`` releases use
        # for their HTTP client (httpx objects are rejected there); guard it
        # exactly like httpx when it is installed.
        http_modules = [httpx]
        try:
            import httpx2
        except ImportError:
            httpx2 = None  # type: ignore[assignment]
        if httpx2 is not None:
            http_modules.append(httpx2)
        for module in http_modules:
            for name in ("send", "_send_single_request"):
                _patch(
                    module.Client,
                    name,
                    _wrap_sync,
                    lambda self, request, *a, **k: request.url,
                )
                _patch(
                    module.AsyncClient,
                    name,
                    _wrap_async,
                    lambda self, request, *a, **k: request.url,
                )
        try:
            import aiohttp
            import aiohttp.client
            import aiohttp.connector
        except ImportError:
            aiohttp = None  # type: ignore[assignment]
        if aiohttp is not None:
            # Patch the real class from ``aiohttp.client``: the public
            # ``aiohttp.ClientSession`` name may be replaced by a stand-in
            # (tests) that has no transport of its own.
            _patch(
                aiohttp.client.ClientSession,
                "_request",
                _wrap_async,
                lambda self, method, str_or_url, *a, **k: str_or_url,
            )
            _patch(
                aiohttp.connector.BaseConnector,
                "connect",
                _wrap_async,
                lambda self, req, *a, **k: req.url,
            )
        try:
            import requests
        except ImportError:
            requests = None  # type: ignore[assignment]
        if requests is not None:
            _patch(
                requests.Session,
                "send",
                _wrap_sync,
                lambda self, request, *a, **k: request.url,
            )
        _install_botocore_guard()
        _install_grpc_guard()


_litellm_hook_lock = threading.RLock()
_litellm_finder: Any = None
_litellm_guarded_module: Any = None
# Sticky: set when the guards could not be installed on LiteLLM's import. Every
# later ``import litellm`` then raises instead of returning an unguarded module.
_litellm_guard_failed = False
_FAILED_MESSAGE = (
    "TRAIGENT_MOCK_LLM is on but the LiteLLM mock guards could not be "
    "installed; refusing to continue without them (a LiteLLM call could "
    "otherwise go out)."
)
# Type name of the first failure that made the install fail (None until then).
_litellm_guard_failure_type: str | None = None


def _failed_message(failure_type: str | None = None) -> str:
    """``_FAILED_MESSAGE`` plus the first failure's type and the remedy."""
    failure_type = _litellm_guard_failure_type or failure_type
    cause = f" (first failure: {failure_type})" if failure_type else ""
    return (
        f"{_FAILED_MESSAGE}{cause} To use LiteLLM without mock mode, call "
        "traigent.testing.disable_mock_mode() or unset TRAIGENT_MOCK_LLM, "
        "then restart the process."
    )


_resolving = threading.local()


def _guard_litellm_now() -> None:
    """Install the LiteLLM call-type guards the in-code activation installs."""
    global _litellm_guarded_module
    # Set before the imports below: they can import ``env_config``, whose
    # import-time flag check calls ``install_*`` again. That re-entry returns
    # (defers to this call) instead of installing against half-imported modules.
    _resolving.guarding = True
    try:
        from traigent.integrations.utils.mock_adapter import MockAdapter
        from traigent.utils.litellm_interceptor import (
            patch_litellm_for_metadata_capture,
        )

        outcomes: dict[str, str] = {}
        patch_litellm_for_metadata_capture(outcomes)
        if outcomes.get("litellm") == "failed" and MockAdapter.is_mock_enabled(
            "litellm"
        ):
            raise RuntimeError(
                _failed_message("RuntimeError")
            )  # no-echo-ok: fixed text and exception class name only
        _litellm_guarded_module = sys.modules.get("litellm")
    finally:
        _resolving.guarding = False


def _guard_litellm_or_fail_closed() -> None:
    """``_guard_litellm_now``; a failure is sticky and closes LiteLLM off."""
    global _litellm_guard_failed, _litellm_guard_failure_type
    try:
        _guard_litellm_now()
    except BaseException as exc:
        with _litellm_hook_lock:
            if _litellm_guard_failure_type is None:
                _litellm_guard_failure_type = type(exc).__name__
            _litellm_guard_failed = True
            _fail_litellm_closed()
        raise


def _is_litellm_name(name: str) -> bool:
    return name == "litellm" or name.startswith("litellm.")


def _poison_litellm_modules() -> None:
    """Register ``None`` for LiteLLM and every loaded submodule.

    A ``None`` entry makes any later ``import litellm`` raise ``ImportError``
    whichever finder is first on ``sys.meta_path``. Once registered (after a
    refused ``import litellm`` statement, or immediately when the failure
    happened with LiteLLM already loaded), ``importlib.util.find_spec("litellm")``
    returns ``None`` (not installed). Until then ``find_spec`` raises
    ``ImportError`` from the guard's finder, and a foreign finder ahead of it
    can still return a spec (any import of it is still refused).
    """
    for name in [n for n in list(sys.modules) if _is_litellm_name(n)]:
        sys.modules[name] = None  # type: ignore[assignment]
    sys.modules["litellm"] = None  # type: ignore[assignment]


def _audit_block_litellm_import(event: str, args: tuple[Any, ...]) -> None:
    # The import system deletes ``sys.modules["litellm"]`` after the failing
    # first import, so the poison above does not outlive it. This hook (added
    # only after a failed install, never removed) re-registers it and raises
    # on the next import attempt, whichever finder resolves it.
    if not _litellm_guard_failed:
        return
    if event == "import" and _is_litellm_name(str(args[0])):
        _poison_litellm_modules()
        raise ImportError(
            _failed_message()
        )  # no-echo-ok: fixed text and exception class name only
    if event == "exec" and _is_litellm_package_init(args[0]):
        # A finder ahead of ours can resolve LiteLLM without any ``import``
        # event reaching this hook (``importlib.import_module`` through a
        # foreign finder); refuse to run the package's code at all.
        _poison_litellm_modules()
        raise ImportError(
            _failed_message()
        )  # no-echo-ok: fixed text and exception class name only


def _same_file(left: Any, right: Any) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    try:
        return os.path.realpath(left) == os.path.realpath(right)
    except (OSError, ValueError):
        return False


def _loaded_attr(obj: Any, name: str) -> Any:
    """Read ``name`` from a module's own ``__dict__`` without running its hooks.

    ``getattr`` on a lazily-loaded module (``importlib.util.LazyLoader``) would
    execute that module inside the audit hook; its ``__dict__`` is read as is.
    """
    if isinstance(obj, types.ModuleType):
        try:
            return object.__getattribute__(obj, "__dict__").get(name)
        except Exception:  # noqa: BLE001 - hostile module: no proof
            return None
    return getattr(obj, name, None)


def _path_entries(module: Any) -> list[str]:
    """``module.__path__`` entries as strings, read without loading ``module``."""
    try:
        return [str(e) for e in list(_loaded_attr(module, "__path__") or ())]
    except Exception:  # noqa: BLE001 - a hostile ``__path__`` is not proof
        return []


# Real directories of every top-level ``litellm`` *package* findable without
# importing it, and real paths of every single-file ``litellm`` module, recorded
# when the install fails: code under those directories (or in those files)
# never runs, whatever name the module is given or path it is reached through.
# A single-file ``litellm.py`` records only itself: its directory is a project
# directory whose other modules are not LiteLLM.
_litellm_package_dirs: list[str] = []
_litellm_module_files: list[str] = []


def _record_litellm_dir(origin: Any, package: bool) -> None:
    if not isinstance(origin, str) or not origin:
        return
    try:
        real = os.path.realpath(origin)
        # The directory the package is *reached* through: a link to the whole
        # directory resolves here, one to ``__init__`` alone resolves elsewhere.
        package_dir = os.path.realpath(os.path.dirname(origin)) if package else ""
    except (OSError, ValueError):
        return
    _allowed_files.clear()
    if package and package_dir not in _litellm_package_dirs:
        _litellm_package_dirs.append(package_dir)
    # The file itself: for a package its ``__init__`` (a link to it may live in
    # another directory, whose other files are not LiteLLM's).
    if real not in _litellm_module_files:
        _litellm_module_files.append(real)


def _origin_is_package(origin: Any, search_locations: Any) -> bool:
    """A package (not a single-file module): search locations or an ``__init__``."""
    if search_locations:
        return True
    return isinstance(origin, str) and os.path.basename(origin).startswith("__init__.")


def _record_litellm_package_dirs() -> None:
    """Remember where LiteLLM's code lives, before the import closes."""
    loaded = sys.modules.get("litellm")
    if loaded is not None:
        origin = _loaded_attr(loaded, "__file__")
        _record_litellm_dir(
            origin, _origin_is_package(origin, _loaded_attr(loaded, "__path__"))
        )
    for entry in list(sys.path):
        try:
            spec = importlib.machinery.PathFinder.find_spec("litellm", [entry])
        except Exception:  # noqa: BLE001 - an unreadable path entry holds nothing
            continue
        if spec is not None:
            _record_litellm_dir(
                spec.origin,
                _origin_is_package(spec.origin, spec.submodule_search_locations),
            )


# Canonical absolute paths already resolved and found not to be LiteLLM's, so a
# hot ``exec`` loop over one file costs a dict lookup instead of a ``realpath``.
# Only a path that equals its own ``realpath`` (no link anywhere on it) is kept,
# and the table is dropped whenever a directory or file is recorded.
_FILE_MEMO_MAX = 4096
_allowed_files: dict[str, bool] = {}


def _inside_litellm_dir(filename: str) -> bool:
    if not _litellm_package_dirs and not _litellm_module_files:
        return False
    if any(filename.startswith(real + os.sep) for real in _litellm_package_dirs):
        return True
    if filename in _allowed_files:
        return False
    # A ``<string>``-style label (``<frozen ...>``, ``<spec path>:<id>``) with
    # no file or link of that name has nothing to resolve. A name that exists,
    # whatever it starts with, and any other name, existing or not (a path that
    # does not exist yet is still resolved: its directory may be a link into
    # LiteLLM), is resolved below.
    if filename.startswith("<") and not os.path.lexists(filename):
        return False
    # Resolve symlinks and relative paths: the same file reached through a link
    # or a non-normalised path.
    try:
        resolved = os.path.realpath(filename)
    except (OSError, ValueError):
        return False
    if resolved in _litellm_module_files:
        return True
    if any(resolved.startswith(real + os.sep) for real in _litellm_package_dirs):
        return True
    if resolved == filename and len(_allowed_files) < _FILE_MEMO_MAX:
        _allowed_files[filename] = True
    return False


def _executing_module_name(filename: str) -> str | None:
    """Name of the module whose code the import system is executing, if proven.

    The ``exec`` audit event carries only the code object, so read the
    ``module`` local of the loader's ``exec_module`` frame just above the hook.
    The name is trusted only when that module's ``__spec__.origin`` or
    ``__file__`` is the file the code was compiled from; anything else (a
    spoofed local, another module's import running the code) is unknown.
    """
    frame: types.FrameType | None = sys._getframe(2)
    for _ in range(8):
        if frame is None:
            return None
        module = frame.f_locals.get("module")
        name = _loaded_attr(module, "__name__")
        if isinstance(name, str) and frame.f_code.co_name in (
            "exec_module",
            "_load_unlocked",
            "_exec",
        ):
            spec = _loaded_attr(module, "__spec__")
            origin = getattr(spec, "origin", None)
            if _same_file(origin, filename) or _same_file(
                _loaded_attr(module, "__file__"), filename
            ):
                if name.endswith(".litellm") and not _verified_nested(
                    module, spec, name, filename
                ):
                    return None
                return name
            return None
        frame = frame.f_back
    return None


def _verified_nested(module: Any, spec: Any, name: str, filename: str) -> bool:
    """True when ``module`` really is ``<loaded parent>.litellm`` at ``filename``."""
    if getattr(spec, "name", None) != name:
        return False
    parent = sys.modules.get(name.rpartition(".")[0])
    if parent is None or not isinstance(parent, types.ModuleType):
        return False
    try:
        grandparent = os.path.realpath(os.path.dirname(os.path.dirname(filename)))
        return any(
            os.path.realpath(entry) == grandparent for entry in _path_entries(parent)
        )
    except (OSError, ValueError):
        return False


def _proven_nested_package_dir(parent: pathlib.Path) -> bool:
    """True when ``parent`` is a package directory of a loaded package."""
    if not (parent / "__init__.py").is_file():
        return False
    for module in list(sys.modules.values()):
        if any(_same_file(entry, str(parent)) for entry in _path_entries(module)):
            return True
    return False


def _is_litellm_package_init(code: Any) -> bool:
    filename = getattr(code, "co_filename", None)
    if not isinstance(filename, str):
        return False
    if _inside_litellm_dir(filename):
        return True
    if not filename.endswith("__init__.py") or "litellm" not in filename:
        return False
    path = pathlib.PurePath(filename)
    if path.name != "__init__.py" or path.parent.name != "litellm":
        return False
    name = _executing_module_name(filename)
    if name == "litellm":
        return True
    if name is not None and name.endswith(".litellm"):
        # ``mlflow.litellm`` is not LiteLLM (verified against its loaded parent).
        return False
    # Name unknown (or unrelated to the file): fail closed unless the parent
    # chain proves this directory is a subpackage of a loaded package.
    return not _proven_nested_package_dir(pathlib.Path(filename).parent.parent)


_audit_hook_installed = False


def _fail_litellm_closed() -> None:
    global _audit_hook_installed
    _record_litellm_package_dirs()
    _poison_litellm_modules()
    if not _audit_hook_installed:
        _audit_hook_installed = True
        sys.addaudithook(_audit_block_litellm_import)


class _LiteLLMImportHook(importlib.abc.MetaPathFinder):
    """Guard LiteLLM right after its first successful import, then leave.

    The finder stays on ``sys.meta_path`` until the guards are installed: a
    lookup whose spec is discarded (``importlib.util.find_spec``) consumes
    nothing. A failed install is sticky and fails every later import closed.
    """

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != "litellm":
            return None
        if _litellm_guard_failed:
            raise ImportError(
                _failed_message()
            )  # no-echo-ok: fixed text and exception class name only
        if getattr(_resolving, "active", False):
            return None  # our own lookup of the real spec: do not recurse
        _resolving.active = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            _resolving.active = False
        if spec is None:
            return None
        _record_litellm_dir(
            spec.origin,
            _origin_is_package(spec.origin, spec.submodule_search_locations),
        )
        loader = spec.loader
        original = getattr(loader, "exec_module", None)
        if original is None:
            raise ImportError(
                "Traigent mock mode cannot guard LiteLLM: its loader has no "
                "exec_module; refusing to import it unguarded."
            )
        if getattr(original, "_traigent_litellm_guard", False):
            return spec
        finder = self

        def exec_module(module: Any) -> None:
            global _litellm_finder
            original(module)
            _guard_litellm_or_fail_closed()
            with _litellm_hook_lock:
                if finder in sys.meta_path:
                    sys.meta_path.remove(finder)
                if _litellm_finder is finder:
                    _litellm_finder = None

        exec_module._traigent_litellm_guard = True  # type: ignore[attr-defined]
        loader.exec_module = exec_module  # type: ignore[union-attr,method-assign]
        return spec


def _is_initializing(module: Any) -> bool:
    """True while ``module`` is still executing its first import.

    LiteLLM's own import makes HTTP calls (the cost-map fetch) that reach the
    transport guard and ``is_mock_llm()``; guarding it half-imported would
    fail. The import hook (or the next check) guards it once it is complete.
    """
    return bool(getattr(getattr(module, "__spec__", None), "_initializing", False))


def install_litellm_mock_guards() -> None:
    """Install LiteLLM's call-type guards for env-var mock activation.

    ``TRAIGENT_MOCK_LLM`` never goes through
    ``enable_mock_mode_for_quickstart``, so without this the LiteLLM guards
    would be installed only when an evaluator is first built. When LiteLLM is
    already imported they are installed now (this also covers a LiteLLM
    imported while another import hook was ahead of ours, or before a flag set
    in ``os.environ`` after ``import traigent``); otherwise an import hook
    installs them when it is first imported (LiteLLM is never imported here).
    Idempotent and cheap once done; a failed install raises so mock mode never
    runs unguarded.
    """
    global _litellm_finder
    if getattr(_resolving, "guarding", False):
        return
    loaded = sys.modules.get("litellm")
    if loaded is not None and not isinstance(loaded, types.ModuleType):
        # A stand-in object registered under the name (not an imported
        # module): there is no LiteLLM here to guard and nothing real can be
        # imported under that name while it is registered.
        return
    if _litellm_guard_failed and loaded is not None:
        # A failed install is sticky: an unguarded LiteLLM must never run.
        raise RuntimeError(
            _failed_message()
        )  # no-echo-ok: fixed text and exception class name only
    if loaded is None and _litellm_finder is not None:
        return
    if loaded is not None and (
        _litellm_guarded_module is loaded or _is_initializing(loaded)
    ):
        return
    with _litellm_hook_lock:
        loaded = sys.modules.get("litellm")
        if loaded is not None:
            if (
                isinstance(loaded, types.ModuleType)
                and _litellm_guarded_module is not loaded
                and not _is_initializing(loaded)
            ):
                _guard_litellm_or_fail_closed()
            return
        if _litellm_finder is None:
            _litellm_finder = _LiteLLMImportHook()
            sys.meta_path.insert(0, _litellm_finder)


def _reset_litellm_hook_for_tests() -> None:
    global _litellm_finder, _litellm_guarded_module, _litellm_guard_failed
    with _litellm_hook_lock:
        if _litellm_finder is not None and _litellm_finder in sys.meta_path:
            sys.meta_path.remove(_litellm_finder)
        _litellm_finder = None
        _litellm_guarded_module = None
        _litellm_package_dirs.clear()
        _litellm_module_files.clear()
        _allowed_files.clear()
        if _litellm_guard_failed:
            for name in [n for n in list(sys.modules) if _is_litellm_name(n)]:
                if sys.modules[name] is None:
                    del sys.modules[name]
        _litellm_guard_failed = False


def _install_botocore_guard() -> None:
    """Guard ``botocore``'s send boundary (every boto3 client, #2811)."""
    try:
        import botocore.httpsession
    except ImportError:
        return
    _patch(
        botocore.httpsession.URLLib3Session,
        "send",
        _wrap_sync,
        lambda self, request, *a, **k: request.url,
    )


class _GrpcTarget:
    """Adapter exposing the host of a gRPC target string as ``.host``."""

    def __init__(self, target: Any) -> None:
        parsed = _grpc_target_host(target)
        self.host = parsed
        if isinstance(target, str) and not is_known_llm_provider_host(parsed):
            # Fail closed on shapes the parser may misread (a named port such
            # as ``api.openai.com:https`` looks like a ``scheme:rest`` target):
            # any token of the target that is a known provider host counts.
            for token in re.split(r"[\s/:@,\[\]]+", target):
                if is_known_llm_provider_host(token):
                    self.host = token
                    break


def _grpc_target_host(target: Any) -> str | None:
    """Host of a gRPC target (``host:port``, ``dns:///host:443``, ``[::1]:443``)."""
    if not isinstance(target, str):
        return None
    text = target.strip()
    # A resolver scheme: ``dns:///h:443``, ``passthrough:///h:443``,
    # ``xds:///h``, ``dns://authority/h:443`` or ``ipv4:h``. A bare ``host:443``
    # has a numeric "scheme" and is left alone.
    scheme, sep, rest = text.partition(":")
    is_scheme = bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", scheme))
    ip_literal = scheme.lower() in {"ipv4", "ipv6"}
    if sep and is_scheme and (ip_literal or not rest[:1].isdigit()):
        text = rest
        if text.startswith("//"):
            text = text[2:]
            # gRPC resolver targets are ``scheme://authority/endpoint``: the
            # endpoint is the host. For any other scheme (a URL-style target)
            # the authority is the host.
            if scheme.lower() in {"dns", "xds", "passthrough"} and "/" in text:
                text = text.split("/", 1)[1]
    text = text.rsplit("@", 1)[-1]
    text = text.split("/", 1)[0]
    if text.startswith("["):
        return text[1:].split("]", 1)[0] or None
    host, _sep, port = text.rpartition(":")
    return (host if port.isdigit() and host else text) or None


def _install_grpc_guard() -> None:
    """Guard gRPC channel creation to known provider hosts (#2811)."""
    try:
        import grpc
    except ImportError:
        return

    def target_of(target: Any, *a: Any, **k: Any) -> _GrpcTarget:
        return _GrpcTarget(target)

    def wrap_factory(original: Any, url_of: Any) -> Any:
        @functools.wraps(original)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            target = args[0] if args else kwargs.get("target")
            _guard_call(url_of, target)
            return original(*args, **kwargs)

        guarded._traigent_mock_transport_guard = True  # type: ignore[attr-defined]
        guarded._traigent_original = original  # type: ignore[attr-defined]
        return guarded

    owners: list[Any] = [grpc]
    try:
        import grpc.aio

        owners.append(grpc.aio)
    except ImportError:
        pass
    for owner in owners:
        for name in ("secure_channel", "insecure_channel"):
            if hasattr(owner, name):
                _patch(owner, name, wrap_factory, target_of)
