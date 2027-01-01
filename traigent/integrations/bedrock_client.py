"""AWS Bedrock chat client wrapper used by paper experiments.

This minimal adapter focuses on Anthropic Claude chat models exposed via
`bedrock-runtime`. It provides a small, dependency-light surface area that
mirrors the shape used by our pipelines and evaluators.
# Traceability: CONC-Layer-Integration CONC-Quality-Compatibility CONC-Quality-Reliability FUNC-INTEGRATIONS REQ-INT-008 SYNC-IntegrationHook

Notes
-----
* Imports are optional; a helpful ImportError is raised when boto3 is missing.
* Both non-streaming and streaming interfaces are supported.
* Payload uses Anthropic Messages API format for Bedrock.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Generator, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from traigent.utils.bounded_read import (
    ResponseTooLargeError,
    check_text_size,
    loads_json_depth_safe,
    max_response_bytes,
    read_response_bytes,
)
from traigent.utils.numeric_validation import validate_token_count

_JSON_CONTENT_TYPE = "application/json"


def _require_boto3():  # pragma: no cover - import guard
    try:
        import boto3
    except Exception as exc:  # noqa: BLE001 - want to capture all import failures
        raise ImportError(
            "boto3 is required for AWS Bedrock usage. Install with: \n"
            "  pip install boto3 botocore\n"
            "and ensure AWS credentials/region are configured."
        ) from exc
    return boto3


def _default_anthropic_version() -> str:
    # As of 2024-2025 this is the documented Bedrock Anthropic version identifier.
    return "bedrock-2023-05-31"


def _coerce_user_messages(
    prompt_or_messages: str | Iterable[str] | list[Mapping[str, Any]],
):
    if isinstance(prompt_or_messages, str):
        return [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt_or_messages}],
            }
        ]
    if (
        isinstance(prompt_or_messages, list)
        and prompt_or_messages
        and isinstance(prompt_or_messages[0], Mapping)
    ):
        return prompt_or_messages
    # Iterable of strings -> one message per string
    return [
        {"role": "user", "content": [{"type": "text", "text": p}]}
        for p in prompt_or_messages
    ]


def _extract_text_from_messages_response(body: Mapping[str, Any]) -> str:
    # Anthropic messages API usually returns { content: [{type: "text", text: "..."}, ...] }
    pieces: list[str] = []
    for block in body.get("content", []) or []:
        if isinstance(block, Mapping) and block.get("type") == "text":
            text = str(block.get("text", ""))
            if text:
                pieces.append(text)
    return "".join(pieces).strip()


def _resolve_model_id(model_id: str | None, model: str | None) -> str:
    """Resolve ``model_id``/``model`` (alias); ``model_id`` wins when both given."""
    resolved = model_id if model_id is not None else model
    if resolved is None:
        raise TypeError("BedrockChatClient call is missing required model_id/model")
    return resolved


# Cached prompt tokens, as named in Anthropic usage and in Bedrock's metrics block.
_CACHED_TOKEN_KEYS = (
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "cacheReadInputTokenCount",
    "cacheWriteInputTokenCount",
)


def _reports_cached_tokens(usage: Mapping[str, Any]) -> bool:
    """True when ``usage`` has a cached-token count that is not zero.

    An invalid count is not known to be zero, so it counts as reported.
    """
    counts = [usage.get(key) for key in _CACHED_TOKEN_KEYS]
    by_lifetime = usage.get("cache_creation")
    if isinstance(by_lifetime, Mapping):
        counts.extend(by_lifetime.values())
    return any(raw is not None and validate_token_count(raw) != 0 for raw in counts)


class _StreamState:
    """Accumulate text and token usage from one model's stream events.

    Bedrock delivers one JSON event per chunk. Anthropic: ``message_start``,
    ``content_block_delta`` with ``delta.text``, ``message_delta`` with
    cumulative ``usage.output_tokens``. AI21 Jamba: chat-completions chunks, the
    last one with ``usage``. The last chunk of both can carry
    ``amazon-bedrock-invocationMetrics``. Text pieces are passed through
    verbatim: stripping a piece would drop the whitespace that separates words.

    ``usage`` is reported only when both final counts are known. The output
    count in ``message_start`` is a placeholder, so a stream that ends before
    its final usage event has unknown usage, not a nearly free call. The same
    holds for a stream with cached prompt tokens: they are billed but are not
    part of the input count, and this state does not price them.
    """

    def __init__(self, model_id: str | None) -> None:
        self._model_id = model_id
        self.text_parts: list[str] = []
        self._usage: dict[str, int] = {}
        self._has_cached_tokens = False

    def feed(self, data: Any) -> str:
        """Consume one decoded event; return the text piece it carries ('' if none)."""
        if not isinstance(data, Mapping):
            return ""
        event_type = data.get("type")
        if _is_ai21(self._model_id):
            self._merge_usage(data.get("usage"), "prompt_tokens", "completion_tokens")
        elif event_type == "message_start":
            message = data.get("message")
            usage = message.get("usage") if isinstance(message, Mapping) else None
            if isinstance(usage, Mapping):
                self._merge_usage({**usage, "output_tokens": None})
        elif event_type == "message_delta":
            self._merge_usage(data.get("usage"))
        metrics = data.get("amazon-bedrock-invocationMetrics")
        if isinstance(metrics, Mapping):
            self._merge_usage(metrics, "inputTokenCount", "outputTokenCount")
        text = _extract_stream_text(self._model_id, data)
        if text:
            self.text_parts.append(text)
        return text

    def _merge_usage(
        self,
        usage: Any,
        input_key: str = "input_tokens",
        output_key: str = "output_tokens",
    ) -> None:
        if not isinstance(usage, Mapping):
            return
        if _reports_cached_tokens(usage):
            self._has_cached_tokens = True
        for key, source in (("input_tokens", input_key), ("output_tokens", output_key)):
            raw = usage.get(source)
            if raw is None:
                continue
            value = validate_token_count(raw)
            if value is None:
                # An invalid count (json.loads accepts NaN/Infinity) is unknown;
                # an earlier, partial count must not stand in for it (#3252).
                self._usage.pop(key, None)
            else:
                self._usage[key] = value

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    @property
    def usage(self) -> dict[str, int] | None:
        complete = {"input_tokens", "output_tokens"} <= self._usage.keys()
        if not complete or self._has_cached_tokens:
            return None
        return dict(self._usage)


def _decode_stream_event(event: Any) -> Any | None:
    """Decode a Bedrock stream event's JSON chunk; None when absent/undecodable."""
    chunk = event.get("chunk") if isinstance(event, Mapping) else None
    if not chunk:
        return None
    try:
        return json.loads(chunk.get("bytes").decode("utf-8"))
    except Exception:  # noqa: BLE001 - defensive
        return None


def _ai21_request_messages(
    messages: list[Mapping[str, Any]] | str | Iterable[str],
) -> list[dict[str, str]]:
    """Build AI21 Jamba request messages (plain-text content) from caller input."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    request_messages: list[dict[str, str]] = []
    for item in _coerce_user_messages(messages):
        role = str(item.get("role", "user"))
        content = item.get("content", "")
        if isinstance(content, list):
            text = "\n".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, Mapping)
            )
        else:
            text = str(content)
        request_messages.append({"role": role, "content": text})
    return request_messages


def _ai21_text_and_usage(data: Any) -> tuple[str, Any]:
    """Extract the reply text and usage block from an AI21 Jamba response."""
    if not isinstance(data, Mapping):
        return str(data), None
    text = ""
    choices = data.get("choices") or []
    if choices:
        message = choices[0].get("message") if isinstance(choices[0], Mapping) else {}
        if isinstance(message, Mapping):
            text = str(message.get("content", "")).strip()
    if not text:
        text = str(data.get("outputText", "")).strip()
    return text, data.get("usage") or data.get("tokenUsage")


@dataclass
class BedrockChatResponse:
    text: str
    raw: Mapping[str, Any]
    usage: Mapping[str, Any] | None = None
    response_time_ms: float = 0.0
    model: str | None = None


_PROFILE_REGION_PREFIXES = ("us.", "eu.", "apac.", "us-gov.", "global.")
# Families whose Bedrock request schema differs from both the Anthropic Messages
# and the AI21 Jamba chat schema. Sending them the Anthropic body is wrong, so
# fail up front instead of silently ignoring max_tokens/temperature/top_p (#2931).
_UNSUPPORTED_FAMILIES = frozenset(
    {"meta", "amazon", "mistral", "cohere", "writer", "deepseek", "stability"}
)


def _base_model_id(model_id: str | None) -> str:
    """Return the bare ``<provider>.<model>`` id.

    Accepts plain ids, cross-region inference-profile ids (``us.amazon...``) and
    ARNs (``arn:...:foundation-model/ai21...``), which Bedrock all take as modelId.
    """
    base = str(model_id).rsplit("/", 1)[-1]
    for prefix in _PROFILE_REGION_PREFIXES:
        if base.startswith(prefix):
            return base[len(prefix) :]
    return base


def _is_ai21(model_id: str | None) -> bool:
    """True for AI21 Jamba (chat-completions schema) model ids."""
    return _base_model_id(model_id).startswith("ai21.jamba")


def _load_body(raw_body: Any) -> Any:
    """Parse an ``invoke_model`` body through the response cap, depth-safely.

    A streaming body is read at most ``cap + 1`` bytes; a plain string/bytes body
    is size-checked before parsing.
    """
    if hasattr(raw_body, "read"):
        try:
            return loads_json_depth_safe(read_response_bytes(raw_body))
        finally:
            close = getattr(raw_body, "close", None)
            if callable(close):
                close()
    check_text_size(raw_body)
    return loads_json_depth_safe(raw_body)


_ASYNC_READ_CHUNK = 65536


async def _read_async_capped(raw_body: Any) -> bytes:
    """Capped read of an aioboto3 streaming body.

    ``read(n)`` on an aiohttp-backed body may return fewer than ``n`` bytes, so the
    body is read in chunks until EOF and the running total is checked against the
    cap; one ``read(limit + 1)`` is never assumed to return everything.
    """
    limit = max_response_bytes()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = bytes(await raw_body.read(_ASYNC_READ_CHUNK))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ResponseTooLargeError(  # no-echo-ok: byte limit only
                f"Bedrock response exceeded the {limit}-byte limit",
                details={"max_bytes": limit},
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _build_request_payload(
    model_id: str,
    messages: list[Mapping[str, Any]] | str | Iterable[str],
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    extra_params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the per-family request body shared by every invoke path.

    * ``anthropic.*`` and unknown ids: Anthropic Messages body
      (``anthropic_version``, ``max_tokens``, ``messages``, ``temperature``,
      optional ``top_p``).
    * ``ai21.*`` (Jamba): chat-completions body (``messages`` with plain-text
      content, ``max_tokens``, ``temperature``, optional ``top_p``).
    * Other known families (``meta``, ``amazon``, ``mistral``, non-Jamba
      ``ai21`` such as Jurassic-2, ...): not supported; ``ValueError``.
    * ``model_id`` may be a plain id, a cross-region profile id or an ARN.
    """
    model = str(model_id)
    family = _base_model_id(model).split(".", 1)[0]
    if family in _UNSUPPORTED_FAMILIES or (family == "ai21" and not _is_ai21(model)):
        raise ValueError(
            f"BedrockChatClient does not support model family of {model!r}: "
            "only Anthropic Claude and AI21 Jamba request shapes are implemented."
        )
    payload: dict[str, Any]
    if _is_ai21(model):
        payload = {
            "messages": _ai21_request_messages(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
    else:
        payload = {
            "anthropic_version": _default_anthropic_version(),
            "max_tokens": int(max_tokens),
            "messages": _coerce_user_messages(messages),
            "temperature": float(temperature),
        }
    if top_p is not None:
        payload["top_p"] = float(top_p)
    if extra_params:
        payload.update(dict(extra_params))
    return payload


def _extract_stream_text(model_id: str | None, data: Any) -> str:
    """Extract incremental text from one streamed chunk for the model family."""
    if _is_ai21(model_id):
        pieces: list[str] = []
        choices = data.get("choices") if isinstance(data, Mapping) else None
        for choice in choices or []:
            delta = choice.get("delta") if isinstance(choice, Mapping) else None
            content = delta.get("content") if isinstance(delta, Mapping) else None
            if content:
                pieces.append(str(content))
        return "".join(pieces)
    if not isinstance(data, Mapping) or data.get("type") != "content_block_delta":
        return ""
    delta = data.get("delta")
    if not isinstance(delta, Mapping) or delta.get("type") != "text_delta":
        return ""
    text = delta.get("text")
    return text if isinstance(text, str) else ""


class BedrockChatClient:
    """Thin wrapper around `boto3` Bedrock Runtime for Claude chat models."""

    def __init__(
        self,
        *,
        region_name: str | None = None,
        profile_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._client = client
        self._region_name = region_name
        self._profile_name = profile_name

    @staticmethod
    def _is_mock_enabled() -> bool:
        try:
            from traigent.integrations.utils.mock_adapter import MockAdapter
        except ImportError:
            return False

        return MockAdapter.is_mock_enabled("bedrock")

    @staticmethod
    def _capture_response(
        response: BedrockChatResponse,
        *,
        model_id: str,
        start_time: float,
        capture: bool = True,
    ) -> BedrockChatResponse:
        response.response_time_ms = (time.perf_counter() - start_time) * 1000
        response.model = response.model or model_id
        if not capture:
            return response

        try:
            from traigent.utils.langchain_interceptor import capture_langchain_response
        except ImportError:
            return response

        capture_langchain_response(response)
        return response

    @staticmethod
    def _mock_response(
        model_id: str, apply_delay: bool = True, capture: bool = True
    ) -> BedrockChatResponse:
        from traigent.integrations.utils.mock_adapter import MockAdapter
        from traigent.utils.langchain_interceptor import capture_langchain_response

        mock_data = MockAdapter.get_mock_response(
            "bedrock", model=model_id, apply_delay=apply_delay
        )
        usage = dict(mock_data["usage"])
        response = BedrockChatResponse(
            text=mock_data["content"][0]["text"],
            raw={**mock_data, "mock": True},
            usage=usage,
            response_time_ms=0.0,
            model=model_id,
        )
        if capture:
            capture_langchain_response(response)
        return response

    def _ensure_client(self):  # pragma: no cover - network client guard
        if self._client is not None:
            return self._client
        boto3 = _require_boto3()
        if self._profile_name:
            session = boto3.session.Session(profile_name=self._profile_name)
        else:
            session = boto3.session.Session()
        self._client = session.client(
            "bedrock-runtime",
            region_name=self._region_name,
        )
        return self._client

    def invoke(
        self,
        *,
        model_id: str | None = None,
        model: str | None = None,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int = 512,
        temperature: float = 0.5,
        top_p: float | None = None,
        extra_params: Mapping[str, Any] | None = None,
        _capture: bool = True,
    ) -> BedrockChatResponse:
        """Perform a non-streaming chat invocation.

        `model` is accepted as an alias for `model_id`; when both are supplied,
        `model_id` is used.
        Returns normalized `BedrockChatResponse` with text and raw payload.
        """
        model_id = _resolve_model_id(model_id, model)

        if self._is_mock_enabled():
            return self._mock_response(model_id)

        start_time = time.perf_counter()
        client = self._ensure_client()

        if _is_ai21(model_id):
            return self._capture_response(
                self._invoke_ai21(
                    model_id=model_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    extra_params=extra_params,
                ),
                model_id=model_id,
                start_time=start_time,
                capture=_capture,
            )

        payload = _build_request_payload(
            model_id, messages, max_tokens, temperature, top_p, extra_params
        )

        resp = client.invoke_model(
            modelId=model_id,
            accept=_JSON_CONTENT_TYPE,
            contentType=_JSON_CONTENT_TYPE,
            body=json.dumps(payload),
        )

        # `body` can be streaming-like; ensure we read and parse JSON
        raw_body = resp.get("body")
        data = _load_body(raw_body)

        text = _extract_text_from_messages_response(data)
        usage = data.get("usage") if isinstance(data, Mapping) else None
        return self._capture_response(
            BedrockChatResponse(text=text, raw=data, usage=usage, model=model_id),
            model_id=model_id,
            start_time=start_time,
            capture=_capture,
        )

    def _invoke_ai21(
        self,
        *,
        model_id: str,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> BedrockChatResponse:
        """Invoke an AI21 Jamba family model via Bedrock."""

        payload = _build_request_payload(
            model_id, messages, max_tokens, temperature, top_p, extra_params
        )
        client = self._ensure_client()

        resp = client.invoke_model(
            modelId=model_id,
            accept=_JSON_CONTENT_TYPE,
            contentType=_JSON_CONTENT_TYPE,
            body=json.dumps(payload),
        )
        raw_body = resp.get("body")
        data = _load_body(raw_body)

        text, usage = _ai21_text_and_usage(data)
        return BedrockChatResponse(text=text, raw=data, usage=usage, model=model_id)

    def invoke_stream(
        self,
        *,
        model_id: str | None = None,
        model: str | None = None,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int = 512,
        temperature: float = 0.5,
        top_p: float | None = None,
        extra_params: Mapping[str, Any] | None = None,
        _capture: bool = True,
    ) -> Generator[str, None, BedrockChatResponse]:  # pragma: no cover - streaming path
        """Stream chat invocation; yields text chunks and returns final response.

        `model` is accepted as an alias for `model_id` (see `invoke`).
        """
        model_id = _resolve_model_id(model_id, model)
        if self._is_mock_enabled():
            response = self._mock_response(model_id, capture=_capture)
            if response.text:
                yield response.text
            return response

        start_time = time.perf_counter()
        client = self._ensure_client()

        payload = _build_request_payload(
            model_id, messages, max_tokens, temperature, top_p, extra_params
        )

        state = _StreamState(model_id)
        resp = client.invoke_model_with_response_stream(
            modelId=model_id,
            accept=_JSON_CONTENT_TYPE,
            contentType=_JSON_CONTENT_TYPE,
            body=json.dumps(payload),
        )

        stream = resp.get("body")
        for event in stream if stream is not None else ():
            text_piece = state.feed(_decode_stream_event(event))
            if text_piece:
                yield text_piece

        return self._capture_response(
            BedrockChatResponse(
                text=state.text,
                raw={"streamed": True},
                usage=state.usage,
                model=model_id,
            ),
            model_id=model_id,
            start_time=start_time,
            capture=_capture,
        )

    async def ainvoke(
        self,
        *,
        model_id: str | None = None,
        model: str | None = None,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int = 512,
        temperature: float = 0.5,
        top_p: float | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> BedrockChatResponse:
        """Perform an async non-streaming chat invocation.

        Uses aioboto3 for true async or falls back to an isolated sync worker.
        `model` is accepted as an alias for `model_id` (see `invoke`).
        Returns normalized `BedrockChatResponse` with text and raw payload.
        """
        model_id = _resolve_model_id(model_id, model)
        if self._is_mock_enabled():
            from traigent.integrations.utils.mock_adapter import MockAdapter

            await MockAdapter.await_mock_delay("bedrock")
            return self._mock_response(model_id, apply_delay=False)

        # Try aioboto3 for true async
        try:
            import aioboto3  # noqa: F401 - used for availability check and async method

            start_time = time.perf_counter()
            return self._capture_response(
                await self._ainvoke_aioboto3(
                    model_id=model_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    extra_params=extra_params,
                ),
                model_id=model_id,
                start_time=start_time,
            )
        except ImportError:
            start_time = time.perf_counter()
            loop = asyncio.get_running_loop()
            # Default executor, not a ``with`` pool: pool exit would join the
            # worker and block the loop on cancellation (#3142).
            response = await loop.run_in_executor(
                None,
                lambda: self.invoke(
                    model_id=model_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    extra_params=extra_params,
                    _capture=False,
                ),
            )
            return self._capture_response(
                response,
                model_id=model_id,
                start_time=start_time,
            )

    async def _ainvoke_aioboto3(
        self,
        *,
        model_id: str,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        extra_params: Mapping[str, Any] | None,
    ) -> BedrockChatResponse:
        """Internal async implementation using aioboto3."""
        import aioboto3

        payload = _build_request_payload(
            model_id, messages, max_tokens, temperature, top_p, extra_params
        )

        session = (
            aioboto3.Session(profile_name=self._profile_name)
            if self._profile_name
            else aioboto3.Session()
        )
        async with session.client(
            "bedrock-runtime", region_name=self._region_name
        ) as client:
            resp = await client.invoke_model(
                modelId=model_id,
                accept=_JSON_CONTENT_TYPE,
                contentType=_JSON_CONTENT_TYPE,
                body=json.dumps(payload),
            )
            raw_body = resp.get("body")
            if hasattr(raw_body, "read"):
                body_bytes = await _read_async_capped(raw_body)
                data = loads_json_depth_safe(body_bytes)
            else:
                data = _load_body(raw_body)

        if _is_ai21(model_id):
            text, usage = _ai21_text_and_usage(data)
        else:
            text = _extract_text_from_messages_response(data)
            usage = data.get("usage") if isinstance(data, Mapping) else None
        return BedrockChatResponse(text=text, raw=data, usage=usage, model=model_id)

    async def ainvoke_stream(
        self,
        *,
        model_id: str | None = None,
        model: str | None = None,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int = 512,
        temperature: float = 0.5,
        top_p: float | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Async streaming chat invocation; yields text chunks.

        Uses aioboto3 for true async streaming or falls back to sync streaming
        wrapped in an executor. In mock mode the native path is never selected,
        so the stream is the same deterministic mock ``invoke_stream`` yields
        whether or not the optional ``aioboto3`` package is installed (#2810).
        `model` is accepted as an alias for `model_id` (see `invoke`).
        """
        model_id = _resolve_model_id(model_id, model)
        # Try aioboto3 for true async streaming, unless mock mode is on: the
        # native path would open a provider client instead of returning mock
        # output, and which one runs would depend on an optional install.
        use_native = not self._is_mock_enabled()
        try:
            if not use_native:
                raise ImportError("mock mode uses the synchronous mock stream")
            import aioboto3  # noqa: F401 - used for availability check and async stream

            start_time = time.perf_counter()
            state = _StreamState(model_id)
            async for chunk in self._ainvoke_stream_aioboto3(
                model_id=model_id,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                extra_params=extra_params,
                state=state,
            ):
                yield chunk
            self._capture_response(
                BedrockChatResponse(
                    text=state.text,
                    raw={"streamed": True},
                    usage=state.usage,
                    model=model_id,
                ),
                model_id=model_id,
                start_time=start_time,
            )
        except ImportError:
            start_time = time.perf_counter()
            loop = asyncio.get_running_loop()

            def _collect_stream() -> tuple[list[str], BedrockChatResponse]:
                chunks: list[str] = []
                stream = self.invoke_stream(
                    model_id=model_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    extra_params=extra_params,
                    _capture=False,
                )
                while True:
                    try:
                        chunks.append(next(stream))
                    except StopIteration as stop:
                        return chunks, stop.value

            # Record the response here, not in the worker thread: the thread
            # does not see this trial's capture scope, so its tokens and cost
            # would be lost. Record before yielding: the call is already paid.
            chunks, response = await loop.run_in_executor(None, _collect_stream)
            self._capture_response(response, model_id=model_id, start_time=start_time)
            for chunk in chunks:
                yield chunk

    async def _ainvoke_stream_aioboto3(
        self,
        *,
        model_id: str,
        messages: list[Mapping[str, Any]] | str | Iterable[str],
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        extra_params: Mapping[str, Any] | None,
        state: _StreamState | None = None,
    ) -> AsyncGenerator[str, None]:
        """Internal async streaming implementation using aioboto3."""
        state = state if state is not None else _StreamState(model_id)
        import aioboto3

        payload = _build_request_payload(
            model_id, messages, max_tokens, temperature, top_p, extra_params
        )

        session = (
            aioboto3.Session(profile_name=self._profile_name)
            if self._profile_name
            else aioboto3.Session()
        )
        async with session.client(
            "bedrock-runtime", region_name=self._region_name
        ) as client:
            resp = await client.invoke_model_with_response_stream(
                modelId=model_id,
                accept=_JSON_CONTENT_TYPE,
                contentType=_JSON_CONTENT_TYPE,
                body=json.dumps(payload),
            )
            stream = resp.get("body")
            if stream is None:
                return
            async for event in stream:
                text_piece = state.feed(_decode_stream_event(event))
                if text_piece:
                    yield text_piece
