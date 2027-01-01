"""Unit tests for AWS Bedrock client integration.

Tests for BedrockChatClient and related helper functions, covering both
normalized response parsing and mocked boto3 interactions.
"""

# Traceability: CONC-Layer-Integration CONC-Quality-Compatibility
# Traceability: CONC-Quality-Reliability FUNC-INTEGRATIONS
# Traceability: REQ-INT-008 SYNC-IntegrationHook

from __future__ import annotations

import json
from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from traigent.evaluators.metrics_tracker import extract_llm_metrics
from traigent.integrations.bedrock_client import (
    BedrockChatClient,
    BedrockChatResponse,
    _coerce_user_messages,
    _default_anthropic_version,
    _extract_text_from_messages_response,
    _require_boto3,
)
from traigent.utils.langchain_interceptor import (
    capture_scope,
    clear_captured_responses,
    get_all_captured_responses,
    get_captured_response,
)


@pytest.fixture(autouse=True)
def _disable_llm_mock_for_bedrock_client_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    """Most Bedrock client tests exercise fake boto clients, not mock mode."""
    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
    clear_captured_responses()
    yield
    clear_captured_responses()


def _text_delta(text: str) -> dict:
    """One Anthropic messages ``content_block_delta`` streaming event."""
    return {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": text},
    }


class _ShortReadAsyncBody:
    """aiohttp-like body: each ``read(n)`` returns at most 4 KiB, ``b""`` at EOF."""

    def __init__(self, data: bytes, per_call: int = 4096) -> None:
        self._data = data
        self._pos = 0
        self._per_call = per_call

    async def read(self, amt: int | None = None) -> bytes:
        step = self._per_call if amt is None else min(amt, self._per_call)
        chunk = self._data[self._pos : self._pos + step]
        self._pos += len(chunk)
        return chunk


def _mock_invoke_client(payload: dict) -> MagicMock:
    mock_client = MagicMock()
    mock_client.invoke_model.return_value = {
        "body": MagicMock(read=lambda amt=None: json.dumps(payload).encode())
    }
    return mock_client


def _mock_stream_client(*payloads: dict) -> MagicMock:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = {
        "body": iter(
            {"chunk": {"bytes": json.dumps(payload).encode()}} for payload in payloads
        )
    }
    return mock_client


class TestHelperFunctions:
    """Tests for module-level helper functions."""

    def test_require_boto3_raises_on_missing_import(self) -> None:
        """Test _require_boto3 raises ImportError when boto3 is not available."""
        with patch(
            "builtins.__import__", side_effect=ImportError("No module named boto3")
        ):
            with pytest.raises(ImportError, match="boto3 is required"):
                _require_boto3()

    def test_require_boto3_returns_boto3_when_available(self) -> None:
        """Test _require_boto3 returns boto3 module when available."""
        mock_boto3 = MagicMock()
        with patch.dict("sys.modules", {"boto3": mock_boto3}):
            result = _require_boto3()
            assert result is mock_boto3

    def test_default_anthropic_version(self) -> None:
        """Test _default_anthropic_version returns expected version string."""
        version = _default_anthropic_version()
        assert version == "bedrock-2023-05-31"
        assert isinstance(version, str)

    def test_coerce_user_messages_with_string(self) -> None:
        """Test _coerce_user_messages converts string to message format."""
        result = _coerce_user_messages("Hello world")
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][0]["text"] == "Hello world"

    def test_coerce_user_messages_with_list_of_strings(self) -> None:
        """Test _coerce_user_messages converts list of strings to messages."""
        result = _coerce_user_messages(["First", "Second", "Third"])
        assert len(result) == 3
        assert all(msg["role"] == "user" for msg in result)
        assert result[0]["content"][0]["text"] == "First"
        assert result[1]["content"][0]["text"] == "Second"
        assert result[2]["content"][0]["text"] == "Third"

    def test_coerce_user_messages_with_list_of_dicts(self) -> None:
        """Test _coerce_user_messages passes through list of message dicts."""
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
        ]
        result = _coerce_user_messages(messages)
        assert result == messages

    def test_coerce_user_messages_with_empty_list(self) -> None:
        """Test _coerce_user_messages handles empty list gracefully."""
        result = _coerce_user_messages([])
        assert result == []

    def test_extract_text_from_messages_response_with_text_blocks(self) -> None:
        """Test _extract_text_from_messages_response extracts text from content blocks."""
        response = {
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world!"},
            ]
        }
        result = _extract_text_from_messages_response(response)
        assert result == "Hello world!"

    def test_extract_text_from_messages_response_with_non_text_blocks(self) -> None:
        """Test _extract_text_from_messages_response ignores non-text blocks."""
        response = {
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "image", "data": "base64..."},
                {"type": "text", "text": "world"},
            ]
        }
        result = _extract_text_from_messages_response(response)
        assert result == "Helloworld"

    def test_extract_text_from_messages_response_with_empty_content(self) -> None:
        """Test _extract_text_from_messages_response handles empty content."""
        assert _extract_text_from_messages_response({"content": []}) == ""
        assert _extract_text_from_messages_response({"content": None}) == ""
        assert _extract_text_from_messages_response({}) == ""

    def test_extract_text_from_messages_response_strips_whitespace(self) -> None:
        """Test _extract_text_from_messages_response strips trailing whitespace."""
        response = {"content": [{"type": "text", "text": "  Hello  "}]}
        result = _extract_text_from_messages_response(response)
        assert result == "Hello"


class TestBedrockChatResponseDataclass:
    """Tests for BedrockChatResponse dataclass."""

    def test_bedrock_chat_response_creation(self) -> None:
        """Test BedrockChatResponse can be created with required fields."""
        response = BedrockChatResponse(text="test", raw={"data": "value"})
        assert response.text == "test"
        assert response.raw == {"data": "value"}
        assert response.usage is None

    def test_bedrock_chat_response_with_usage(self) -> None:
        """Test BedrockChatResponse stores usage information."""
        usage = {"input_tokens": 10, "output_tokens": 20}
        response = BedrockChatResponse(text="test", raw={}, usage=usage)
        assert response.usage == usage

    def test_bedrock_chat_response_default_response_time(self) -> None:
        """Test BedrockChatResponse exposes latency for capture paths."""
        response = BedrockChatResponse(text="test", raw={})
        assert response.response_time_ms == 0.0


class TestBedrockChatClientInit:
    """Tests for BedrockChatClient initialization."""

    def test_init_with_defaults(self) -> None:
        """Test BedrockChatClient initializes with default values."""
        client = BedrockChatClient()
        assert client._client is None
        assert client._region_name is None
        assert client._profile_name is None

    def test_init_with_region_and_profile(self) -> None:
        """Test BedrockChatClient stores region and profile name."""
        client = BedrockChatClient(region_name="us-east-1", profile_name="test-profile")
        assert client._region_name == "us-east-1"
        assert client._profile_name == "test-profile"

    def test_init_with_custom_client(self) -> None:
        """Test BedrockChatClient accepts pre-configured client."""
        mock_client = MagicMock()
        client = BedrockChatClient(client=mock_client)
        assert client._client is mock_client


class TestBedrockChatClientEnsureClient:
    """Tests for BedrockChatClient._ensure_client method."""

    def test_ensure_client_returns_existing_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _ensure_client returns existing client if already set."""
        mock_client = MagicMock()
        client = BedrockChatClient(client=mock_client)
        result = client._ensure_client()
        assert result is mock_client

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_ensure_client_uses_boto3_when_bedrock_mock_is_set(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test BEDROCK_MOCK does not bypass boto3 client creation."""
        monkeypatch.setenv("BEDROCK_MOCK", "true")
        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient(region_name="us-west-2")
        result = client._ensure_client()

        assert result is mock_client
        mock_session.client.assert_called_once_with(
            "bedrock-runtime", region_name="us-west-2"
        )


class TestBedrockChatClientInvoke:
    """Tests for BedrockChatClient.invoke method."""

    def test_invoke_uses_configured_client_when_bedrock_mock_is_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test BEDROCK_MOCK does not fabricate invoke responses."""
        monkeypatch.setenv("BEDROCK_MOCK", "true")
        mock_client = _mock_invoke_client(
            {
                "content": [{"type": "text", "text": "Response text"}],
                "usage": {"input_tokens": 5, "output_tokens": 10},
            }
        )
        client = BedrockChatClient(client=mock_client)

        response = client.invoke(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            messages="Hello world",
            max_tokens=16,
        )

        assert response.text == "Response text"
        assert "[MOCK:" not in response.text
        assert response.usage is not None
        assert response.usage["output_tokens"] == 10
        mock_client.invoke_model.assert_called_once()

    def test_invoke_with_list_messages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test invoke sends list messages to Bedrock payload."""
        mock_client = _mock_invoke_client(
            {"content": [{"type": "text", "text": "List response"}]}
        )
        client = BedrockChatClient(client=mock_client)

        messages = [
            {"role": "user", "content": [{"type": "text", "text": "First"}]},
            {"role": "user", "content": [{"type": "text", "text": "Last message"}]},
        ]
        response = client.invoke(model_id="test-model", messages=messages)

        assert response.text == "List response"
        body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert body["messages"] == messages

    @pytest.mark.parametrize(
        ("model_kwargs", "expected_model_id"),
        [
            ({"model": "model-alias"}, "model-alias"),
            ({"model_id": "model-id"}, "model-id"),
            (
                {"model": "model-alias", "model_id": "explicit-model-id"},
                "explicit-model-id",
            ),
        ],
    )
    def test_invoke_accepts_model_alias_and_model_id(
        self, model_kwargs: dict[str, str], expected_model_id: str
    ) -> None:
        """Test invoke accepts model= as an alias while preserving model_id=."""
        mock_client = _mock_invoke_client(
            {"content": [{"type": "text", "text": "Alias response"}]}
        )
        client = BedrockChatClient(client=mock_client)

        response = client.invoke(messages="test", **model_kwargs)

        assert response.text == "Alias response"
        assert response.model == expected_model_id
        assert mock_client.invoke_model.call_args.kwargs["modelId"] == expected_model_id

    def test_invoke_with_temperature_and_top_p(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke accepts temperature and top_p parameters."""
        mock_client = _mock_invoke_client(
            {"content": [{"type": "text", "text": "Temperature response"}]}
        )
        client = BedrockChatClient(client=mock_client)

        response = client.invoke(
            model_id="test-model",
            messages="test",
            max_tokens=100,
            temperature=0.7,
            top_p=0.9,
        )

        assert response.text == "Temperature response"
        body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert body["max_tokens"] == 100
        assert body["temperature"] == 0.7
        assert body["top_p"] == 0.9

    def test_invoke_with_extra_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test invoke accepts extra_params."""
        mock_client = _mock_invoke_client(
            {"content": [{"type": "text", "text": "Extra params response"}]}
        )
        client = BedrockChatClient(client=mock_client)

        extra = {"stop_sequences": ["\n"], "custom_param": "value"}
        response = client.invoke(
            model_id="test-model",
            messages="test",
            extra_params=extra,
        )

        assert response.text == "Extra params response"
        body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert body["stop_sequences"] == ["\n"]
        assert body["custom_param"] == "value"

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_with_real_boto3_client(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke with mocked boto3 client (non-mock mode)."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        # Setup mock boto3
        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()
        mock_response = {
            "body": MagicMock(
                read=lambda amt=None: json.dumps(
                    {
                        "content": [{"type": "text", "text": "Response text"}],
                        "usage": {"input_tokens": 5, "output_tokens": 10},
                    }
                ).encode()
            )
        }
        mock_client.invoke_model.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient(region_name="us-west-2")
        response = client.invoke(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0", messages="test"
        )

        assert response.text == "Response text"
        assert response.usage["input_tokens"] == 5
        mock_client.invoke_model.assert_called_once()

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_with_profile_name(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke uses profile_name when provided."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()
        mock_response = {
            "body": MagicMock(
                read=lambda amt=None: json.dumps(
                    {
                        "content": [{"type": "text", "text": "Test"}],
                    }
                ).encode()
            )
        }
        mock_client.invoke_model.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient(profile_name="my-profile")
        response = client.invoke(model_id="test-model", messages="test")

        assert response.text == "Test"
        mock_boto3.session.Session.assert_called_once_with(profile_name="my-profile")

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_with_json_string_body(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke handles response body as JSON string."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()
        mock_response = {
            "body": json.dumps({"content": [{"type": "text", "text": "String body"}]})
        }
        mock_client.invoke_model.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient()
        response = client.invoke(model_id="test-model", messages="test")

        assert response.text == "String body"

    def test_invoke_delegates_to_ai21_for_jamba_models(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke delegates to _invoke_ai21 for AI21 models."""
        mock_client = _mock_invoke_client(
            {
                "choices": [{"message": {"content": "AI21 response"}}],
                "usage": {"input_tokens": 3, "output_tokens": 4},
            }
        )
        client = BedrockChatClient(client=mock_client)

        response = client.invoke(
            model_id="ai21.jamba-1-5-mini-v1:0",
            messages="test prompt",
            max_tokens=50,
        )

        assert response.text == "AI21 response"
        mock_client.invoke_model.assert_called_once()


class TestBedrockChatClientCaptureAndMock:
    """Native Bedrock client capture and mock-mode short-circuit behavior."""

    def teardown_method(self) -> None:
        clear_captured_responses()

    def test_invoke_captures_tokens_cost_and_latency(self) -> None:
        mock_client = _mock_invoke_client(
            {
                "content": [{"type": "text", "text": "Captured response"}],
                "usage": {"input_tokens": 13, "output_tokens": 8},
            }
        )
        client = BedrockChatClient(client=mock_client)

        response = client.invoke(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            messages="hello",
        )

        captured = get_captured_response()
        assert captured is response
        assert response.response_time_ms > 0
        metrics = extract_llm_metrics(captured, model_name="claude-3-5-sonnet-20241022")
        assert metrics.tokens.input_tokens == 13
        assert metrics.tokens.output_tokens == 8
        assert metrics.tokens.total_tokens == 21
        assert metrics.cost.total_cost > 0
        assert metrics.response.response_time_ms > 0

    @pytest.mark.asyncio
    async def test_ainvoke_captures_tokens_cost_and_latency(self) -> None:
        mock_client = _mock_invoke_client(
            {
                "content": [{"type": "text", "text": "Async captured response"}],
                "usage": {"input_tokens": 17, "output_tokens": 9},
            }
        )
        client = BedrockChatClient(client=mock_client)

        with patch.dict("sys.modules", {"aioboto3": None}):
            response = await client.ainvoke(
                model_id="anthropic.claude-3-sonnet-20240229-v1:0",
                messages="hello",
            )

        captured = get_captured_response()
        assert captured is response
        metrics = extract_llm_metrics(captured, model_name="claude-3-5-sonnet-20241022")
        assert metrics.tokens.input_tokens == 17
        assert metrics.tokens.output_tokens == 9
        assert metrics.tokens.total_tokens == 26
        assert metrics.cost.total_cost > 0
        assert metrics.response.response_time_ms > 0

    def test_invoke_stream_captures_final_response_latency(self) -> None:
        mock_client = _mock_stream_client(_text_delta("streamed"))
        client = BedrockChatClient(client=mock_client)

        chunks = list(
            client.invoke_stream(
                model_id="anthropic.claude-3-sonnet-20240229-v1:0",
                messages="hello",
            )
        )

        assert chunks == ["streamed"]
        captured = get_captured_response()
        assert isinstance(captured, BedrockChatResponse)
        assert captured.text == "streamed"
        assert captured.response_time_ms > 0

    def test_mock_invoke_short_circuits_underlying_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
        mock_client = MagicMock()
        client = BedrockChatClient(client=mock_client)

        response = client.invoke(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            messages="hello",
        )

        assert response.text == "This is a mock response for testing."
        assert response.usage == {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
        }
        mock_client.invoke_model.assert_not_called()
        assert get_captured_response() is response

    @pytest.mark.asyncio
    async def test_mock_ainvoke_short_circuits_underlying_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
        mock_client = MagicMock()
        client = BedrockChatClient(client=mock_client)

        response = await client.ainvoke(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            messages="hello",
        )

        assert response.text == "This is a mock response for testing."
        assert response.usage == {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
        }
        mock_client.invoke_model.assert_not_called()
        assert get_captured_response() is response

    def test_mock_invoke_stream_short_circuits_underlying_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
        mock_client = MagicMock()
        client = BedrockChatClient(client=mock_client)

        chunks = list(
            client.invoke_stream(
                model_id="anthropic.claude-3-sonnet-20240229-v1:0",
                messages="hello",
            )
        )

        assert chunks == ["This is a mock response for testing."]
        mock_client.invoke_model_with_response_stream.assert_not_called()
        captured = get_captured_response()
        assert isinstance(captured, BedrockChatResponse)
        assert captured.usage == {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
        }


class TestBedrockChatClientInvokeAI21:
    """Tests for BedrockChatClient._invoke_ai21 method."""

    def test_invoke_ai21_with_string_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _invoke_ai21 sends string messages to Bedrock."""
        mock_client = _mock_invoke_client(
            {
                "choices": [{"message": {"content": "AI21 string response"}}],
                "usage": {"input_tokens": 4, "output_tokens": 8},
            }
        )
        client = BedrockChatClient(client=mock_client)

        response = client._invoke_ai21(
            model_id="ai21.jamba-1-5-large-v1:0",
            messages="AI21 test",
            max_tokens=32,
            temperature=0.5,
            top_p=None,
        )

        assert response.text == "AI21 string response"
        assert response.usage is not None
        assert response.usage["output_tokens"] == 8
        body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert body["messages"] == [{"role": "user", "content": "AI21 test"}]

    def test_invoke_ai21_with_list_messages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _invoke_ai21 sends list messages to Bedrock."""
        mock_client = _mock_invoke_client(
            {"choices": [{"message": {"content": "AI21 list response"}}]}
        )
        client = BedrockChatClient(client=mock_client)

        messages = [
            {"role": "user", "content": [{"type": "text", "text": "First"}]},
            {"role": "user", "content": [{"type": "text", "text": "Second"}]},
        ]
        response = client._invoke_ai21(
            model_id="ai21.jamba-1-5-mini-v1:0",
            messages=messages,
            max_tokens=64,
            temperature=0.7,
            top_p=0.9,
        )

        assert response.text == "AI21 list response"
        body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert body["messages"] == [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
        ]

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_ai21_real_mode_with_choices(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _invoke_ai21 extracts text from choices in response."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()
        mock_response = {
            "body": MagicMock(
                read=lambda amt=None: json.dumps(
                    {
                        "choices": [{"message": {"content": "AI21 response"}}],
                        "usage": {"input_tokens": 8, "output_tokens": 12},
                    }
                ).encode()
            )
        }
        mock_client.invoke_model.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient()
        response = client._invoke_ai21(
            model_id="ai21.jamba-1-5-large-v1:0",
            messages="test",
            max_tokens=50,
            temperature=0.5,
            top_p=None,
        )

        assert response.text == "AI21 response"
        assert response.usage["input_tokens"] == 8

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_ai21_real_mode_with_output_text(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _invoke_ai21 falls back to outputText field."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()
        mock_response = {
            "body": MagicMock(
                read=lambda amt=None: json.dumps(
                    {
                        "outputText": "Fallback text",
                        "tokenUsage": {"input": 5, "output": 7},
                    }
                ).encode()
            )
        }
        mock_client.invoke_model.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient()
        response = client._invoke_ai21(
            model_id="ai21.jamba-1-5-mini-v1:0",
            messages="test",
            max_tokens=50,
            temperature=0.5,
            top_p=None,
        )

        assert response.text == "Fallback text"

    def test_invoke_ai21_coerces_list_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _invoke_ai21 handles list content in messages."""
        mock_client = _mock_invoke_client(
            {"choices": [{"message": {"content": "Coerced response"}}]}
        )
        client = BedrockChatClient(client=mock_client)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part 1"},
                    {"type": "text", "text": "Part 2"},
                ],
            }
        ]
        response = client._invoke_ai21(
            model_id="ai21.jamba-1-5-mini-v1:0",
            messages=messages,
            max_tokens=32,
            temperature=0.5,
            top_p=None,
        )

        assert response.text == "Coerced response"
        body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert body["messages"] == [{"role": "user", "content": "Part 1\nPart 2"}]


class TestBedrockChatClientInvokeStream:
    """Tests for BedrockChatClient.invoke_stream method."""

    def test_invoke_stream_uses_configured_client_when_bedrock_mock_is_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test BEDROCK_MOCK does not fabricate streaming chunks."""
        monkeypatch.setenv("BEDROCK_MOCK", "true")
        mock_client = _mock_stream_client(
            _text_delta("Stream"), _text_delta(" response")
        )
        client = BedrockChatClient(client=mock_client)

        gen = client.invoke_stream(
            model_id="anthropic.claude-3-opus-20240229-v1:0",
            messages="Stream test",
            max_tokens=512,
        )

        chunks = list(gen)

        assert chunks == ["Stream", " response"]
        assert not any("[MOCK:" in c for c in chunks)
        mock_client.invoke_model_with_response_stream.assert_called_once()

    def test_invoke_stream_sends_coerced_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke_stream sends the message in the Bedrock payload."""
        mock_client = _mock_stream_client()
        client = BedrockChatClient(client=mock_client)

        long_message = "This is a longer message for testing"
        gen = client.invoke_stream(model_id="test-model", messages=long_message)

        chunks = list(gen)

        assert chunks == []
        body = json.loads(
            mock_client.invoke_model_with_response_stream.call_args.kwargs["body"]
        )
        assert body["messages"][0]["content"][0]["text"] == long_message

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_stream_with_real_client(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke_stream with mocked boto3 streaming client."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        # Mock streaming response
        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()

        # Create mock stream events
        chunk_data = [_text_delta("First"), _text_delta("second"), _text_delta("third")]
        mock_events = [
            {"chunk": {"bytes": json.dumps(data).encode()}} for data in chunk_data
        ]
        mock_stream = iter(mock_events)

        mock_response = {"body": mock_stream}
        mock_client.invoke_model_with_response_stream.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient()
        gen = client.invoke_stream(model_id="test-model", messages="test")

        chunks = []
        for chunk in gen:
            if isinstance(chunk, str):
                chunks.append(chunk)

        # Verify all expected chunks are present
        assert "First" in chunks
        assert "second" in chunks
        assert "third" in chunks

    @patch("traigent.integrations.bedrock_client._require_boto3")
    def test_invoke_stream_handles_malformed_chunks(
        self, mock_require: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test invoke_stream gracefully handles malformed stream chunks."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        mock_boto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = MagicMock()

        # Mix of valid and invalid chunks
        mock_events = [
            {"chunk": {"bytes": json.dumps(_text_delta("Valid")).encode()}},
            {"chunk": {"bytes": b"invalid json"}},  # Will be skipped
            {"no_chunk": "data"},  # Will be skipped
        ]
        mock_stream = iter(mock_events)

        mock_response = {"body": mock_stream}
        mock_client.invoke_model_with_response_stream.return_value = mock_response
        mock_session.client.return_value = mock_client
        mock_boto3.session.Session.return_value = mock_session
        mock_require.return_value = mock_boto3

        client = BedrockChatClient()
        gen = client.invoke_stream(model_id="test-model", messages="test")

        chunks = []
        for chunk in gen:
            if isinstance(chunk, str):
                chunks.append(chunk)

        # Should only get valid chunk
        assert chunks == ["Valid"]


class TestBedrockChatClientAsyncInvoke:
    """Tests for BedrockChatClient.ainvoke method."""

    @pytest.mark.asyncio
    async def test_ainvoke_uses_sync_fallback_when_bedrock_mock_is_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test BEDROCK_MOCK does not fabricate async invoke responses."""
        monkeypatch.setenv("BEDROCK_MOCK", "true")
        mock_response = BedrockChatResponse(
            text="Fallback response",
            raw={"fallback": True},
            usage={"input_tokens": 5, "output_tokens": 10},
        )
        client = BedrockChatClient()

        with patch.object(client, "invoke", return_value=mock_response) as mock_invoke:
            with patch("builtins.__import__", side_effect=ImportError("No aioboto3")):
                response = await client.ainvoke(
                    model_id="anthropic.claude-3-haiku-20240307-v1:0",
                    messages="Async test",
                    max_tokens=32,
                )

        assert response.text == "Fallback response"
        assert "[MOCK:" not in response.text
        mock_invoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_ainvoke_falls_back_to_sync_without_aioboto3(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test ainvoke falls back to sync invoke when aioboto3 not available."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        # Mock sync invoke to return a response
        mock_response = BedrockChatResponse(
            text="Fallback response",
            raw={"fallback": True},
            usage={"input_tokens": 5, "output_tokens": 10},
        )

        client = BedrockChatClient()

        with patch.object(client, "invoke", return_value=mock_response):
            with patch("builtins.__import__", side_effect=ImportError("No aioboto3")):
                response = await client.ainvoke(model_id="test-model", messages="test")

        assert response.text == "Fallback response"
        assert response.raw["fallback"] is True

    @pytest.mark.asyncio
    async def test_ainvoke_with_aioboto3(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test ainvoke uses aioboto3 when available."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        # Mock aioboto3
        mock_aioboto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = AsyncMock()

        # Mock async context manager
        mock_client_context = AsyncMock()
        mock_client_context.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_context.__aexit__ = AsyncMock(return_value=None)
        mock_session.client.return_value = mock_client_context

        # Mock invoke response
        mock_body = _ShortReadAsyncBody(
            json.dumps(
                {
                    "content": [{"type": "text", "text": "Async response"}],
                    "usage": {"input_tokens": 7, "output_tokens": 14},
                }
            ).encode(),
            per_call=16,
        )

        mock_client.invoke_model = AsyncMock(return_value={"body": mock_body})
        mock_aioboto3.Session.return_value = mock_session

        client = BedrockChatClient()

        with patch.dict("sys.modules", {"aioboto3": mock_aioboto3}):
            response = await client.ainvoke(model_id="test-model", messages="test")

        assert response.text == "Async response"
        assert response.usage["input_tokens"] == 7


class TestBedrockChatClientAsyncInvokeStream:
    """Tests for BedrockChatClient.ainvoke_stream method."""

    @pytest.mark.asyncio
    async def test_ainvoke_stream_uses_sync_fallback_when_bedrock_mock_is_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test BEDROCK_MOCK does not fabricate async streaming chunks."""
        monkeypatch.setenv("BEDROCK_MOCK", "true")
        client = BedrockChatClient()

        def mock_sync_stream(*args, **kwargs):
            yield "chunk1"
            yield "chunk2"
            return BedrockChatResponse(text="chunk1chunk2", raw={"streamed": True})

        with patch.object(client, "invoke_stream", side_effect=mock_sync_stream):
            with patch("builtins.__import__", side_effect=ImportError("No aioboto3")):
                chunks = []
                async for chunk in client.ainvoke_stream(
                    model_id="anthropic.claude-3-opus-20240229-v1:0",
                    messages="Async stream test",
                ):
                    chunks.append(chunk)

        assert chunks == ["chunk1", "chunk2"]
        assert not any("[MOCK:" in c for c in chunks)

    @pytest.mark.asyncio
    async def test_ainvoke_stream_falls_back_to_sync(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test ainvoke_stream falls back to sync streaming without aioboto3."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        client = BedrockChatClient()

        # Mock sync streaming generator
        def mock_sync_stream(*args, **kwargs):
            yield "chunk1"
            yield "chunk2"
            return BedrockChatResponse(text="chunk1chunk2", raw={"streamed": True})

        with patch.object(client, "invoke_stream", side_effect=mock_sync_stream):
            with patch("builtins.__import__", side_effect=ImportError("No aioboto3")):
                chunks = []
                async for chunk in client.ainvoke_stream(
                    model_id="test-model", messages="test"
                ):
                    chunks.append(chunk)

        assert chunks == ["chunk1", "chunk2"]

    @pytest.mark.asyncio
    async def test_ainvoke_stream_with_aioboto3(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test ainvoke_stream uses aioboto3 when available."""
        monkeypatch.delenv("BEDROCK_MOCK", raising=False)

        # Create async generator for stream events
        async def mock_stream():
            chunks_data = [_text_delta("First"), _text_delta("second")]
            for data in chunks_data:
                yield {"chunk": {"bytes": json.dumps(data).encode()}}

        # Mock aioboto3
        mock_aioboto3 = MagicMock()
        mock_session = MagicMock()
        mock_client = AsyncMock()

        mock_client_context = AsyncMock()
        mock_client_context.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_context.__aexit__ = AsyncMock(return_value=None)
        mock_session.client.return_value = mock_client_context

        mock_client.invoke_model_with_response_stream = AsyncMock(
            return_value={"body": mock_stream()}
        )
        mock_aioboto3.Session.return_value = mock_session

        client = BedrockChatClient()

        with patch.dict("sys.modules", {"aioboto3": mock_aioboto3}):
            chunks = []
            async for chunk in client.ainvoke_stream(
                model_id="test-model", messages="test"
            ):
                chunks.append(chunk)

        # Verify all expected chunks are present
        assert "First" in chunks
        assert "second" in chunks


class TestAinvokeStreamMockWithAioboto3Installed:
    """#2810: mock mode must not depend on the optional aioboto3 package."""

    MODEL = "anthropic.claude-3-haiku-20240307-v1:0"

    @staticmethod
    def _fake_aioboto3(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        fake = MagicMock(name="aioboto3")
        fake.Session.side_effect = AssertionError(
            "aioboto3 provider client was selected under mock mode"
        )
        monkeypatch.setitem(__import__("sys").modules, "aioboto3", fake)
        return fake

    async def _collect(self, client: BedrockChatClient) -> list[str]:
        return [
            chunk
            async for chunk in client.ainvoke_stream(model_id=self.MODEL, messages="hi")
        ]

    @pytest.mark.asyncio
    async def test_mock_with_aioboto3_yields_the_sync_mock_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
        monkeypatch.setenv("ENVIRONMENT", "development")
        fake = self._fake_aioboto3(monkeypatch)
        client = BedrockChatClient()

        chunks = await self._collect(client)

        sync_chunks = list(client.invoke_stream(model_id=self.MODEL, messages="hi"))
        assert chunks == sync_chunks != []
        fake.Session.assert_not_called()

    @pytest.mark.asyncio
    async def test_mock_without_aioboto3_matches_the_sync_mock_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
        monkeypatch.setenv("ENVIRONMENT", "development")
        monkeypatch.setitem(__import__("sys").modules, "aioboto3", None)
        client = BedrockChatClient()

        chunks = await self._collect(client)

        assert chunks == list(client.invoke_stream(model_id=self.MODEL, messages="hi"))

    @pytest.mark.asyncio
    async def test_mock_off_with_aioboto3_keeps_the_native_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
        client = BedrockChatClient()

        async def native(**_kwargs: object):
            yield "native-chunk"

        self._fake_aioboto3(monkeypatch)
        with patch.object(client, "_ainvoke_stream_aioboto3", side_effect=native):
            assert await self._collect(client) == ["native-chunk"]


class TestModelAliasAcrossEntryPoints:
    """#2941: model= is an alias of model_id= on every entry point."""

    TEXT = {"content": [{"type": "text", "text": "ok"}]}

    @staticmethod
    def _no_aioboto3(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(__import__("sys").modules, "aioboto3", None)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"model": "alias-model"}, "alias-model"),
            ({"model_id": "id-model"}, "id-model"),
            ({"model": "alias-model", "model_id": "id-model"}, "id-model"),
        ],
    )
    @pytest.mark.asyncio
    async def test_ainvoke_accepts_alias(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kwargs: dict[str, str],
        expected: str,
    ) -> None:
        self._no_aioboto3(monkeypatch)
        mock_client = _mock_invoke_client(self.TEXT)
        client = BedrockChatClient(client=mock_client)

        response = await client.ainvoke(messages="hi", **kwargs)

        assert response.model == expected
        assert mock_client.invoke_model.call_args.kwargs["modelId"] == expected

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"model": "alias-model"}, "alias-model"),
            ({"model_id": "id-model"}, "id-model"),
            ({"model": "alias-model", "model_id": "id-model"}, "id-model"),
        ],
    )
    def test_invoke_stream_accepts_alias(
        self, kwargs: dict[str, str], expected: str
    ) -> None:
        mock_client = _mock_stream_client()
        client = BedrockChatClient(client=mock_client)

        assert list(client.invoke_stream(messages="hi", **kwargs)) == []

        call = mock_client.invoke_model_with_response_stream.call_args
        assert call.kwargs["modelId"] == expected

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"model": "alias-model"}, "alias-model"),
            ({"model_id": "id-model"}, "id-model"),
            ({"model": "alias-model", "model_id": "id-model"}, "id-model"),
        ],
    )
    @pytest.mark.asyncio
    async def test_ainvoke_stream_accepts_alias(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kwargs: dict[str, str],
        expected: str,
    ) -> None:
        self._no_aioboto3(monkeypatch)
        mock_client = _mock_stream_client()
        client = BedrockChatClient(client=mock_client)

        chunks = [c async for c in client.ainvoke_stream(messages="hi", **kwargs)]

        assert chunks == []
        call = mock_client.invoke_model_with_response_stream.call_args
        assert call.kwargs["modelId"] == expected

    @pytest.mark.asyncio
    async def test_ainvoke_aioboto3_path_accepts_alias(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_aioboto3 = MagicMock()
        mock_client = AsyncMock()
        mock_client.invoke_model = AsyncMock(
            return_value={"body": json.dumps(self.TEXT).encode()}
        )
        context = AsyncMock()
        context.__aenter__ = AsyncMock(return_value=mock_client)
        context.__aexit__ = AsyncMock(return_value=None)
        mock_aioboto3.Session.return_value.client.return_value = context
        monkeypatch.setitem(__import__("sys").modules, "aioboto3", mock_aioboto3)

        response = await BedrockChatClient().ainvoke(model="alias-model", messages="hi")

        assert response.model == "alias-model"
        assert mock_client.invoke_model.call_args.kwargs["modelId"] == "alias-model"

    @pytest.mark.parametrize("method", ["invoke", "invoke_stream"])
    def test_missing_model_raises_type_error(self, method: str) -> None:
        client = BedrockChatClient(client=MagicMock())

        with pytest.raises(TypeError, match="model_id/model"):
            result = getattr(client, method)(messages="hi")
            list(result) if method == "invoke_stream" else None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["ainvoke", "ainvoke_stream"])
    async def test_async_missing_model_raises_type_error(self, method: str) -> None:
        client = BedrockChatClient(client=MagicMock())

        with pytest.raises(TypeError, match="model_id/model"):
            if method == "ainvoke":
                await client.ainvoke(messages="hi")
            else:
                _ = [c async for c in client.ainvoke_stream(messages="hi")]


def _anthropic_stream_events() -> list[dict]:
    """Anthropic messages streaming events as Bedrock delivers them."""
    return [
        {
            "type": "message_start",
            "message": {
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": " world"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 7},
        },
        {
            "type": "message_stop",
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 12,
                "outputTokenCount": 7,
            },
        },
    ]


class TestStreamingParsesAnthropicEvents:
    """#3043: stream parsing follows the real event schema, keeps spaces, has usage."""

    MODEL = "anthropic.claude-3-haiku-20240307-v1:0"

    def test_invoke_stream_yields_delta_text_unstripped(self) -> None:
        client = BedrockChatClient(
            client=_mock_stream_client(*_anthropic_stream_events())
        )

        chunks = list(client.invoke_stream(model_id=self.MODEL, messages="hi"))

        assert chunks == ["Hello", " world"]
        assert "".join(chunks) == "Hello world"

    def test_invoke_stream_final_response_has_text_and_usage(self) -> None:
        client = BedrockChatClient(
            client=_mock_stream_client(*_anthropic_stream_events())
        )
        gen = client.invoke_stream(model_id=self.MODEL, messages="hi")
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            final = stop.value

        assert final.text == "Hello world"
        assert final.usage == {"input_tokens": 12, "output_tokens": 7}
        captured = get_captured_response()
        assert captured.text == "Hello world"
        assert captured.usage == {"input_tokens": 12, "output_tokens": 7}

    def test_invoke_stream_usage_none_when_stream_reports_none(self) -> None:
        events = [e for e in _anthropic_stream_events() if "delta" in e]
        events = [e for e in events if e["type"] == "content_block_delta"]
        client = BedrockChatClient(client=_mock_stream_client(*events))
        gen = client.invoke_stream(model_id=self.MODEL, messages="hi")
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            final = stop.value

        assert final.text == "Hello world"
        assert final.usage is None

    def test_invoke_stream_ignores_non_text_deltas(self) -> None:
        events = [
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": "{"},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "x"},
            },
        ]
        client = BedrockChatClient(client=_mock_stream_client(*events))

        assert list(client.invoke_stream(model_id=self.MODEL, messages="hi")) == ["x"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_early", [False, True])
    async def test_ainvoke_stream_fallback_records_usage_for_the_trial(
        self, monkeypatch: pytest.MonkeyPatch, stop_early: bool
    ) -> None:
        """Without aioboto3 the worker thread must not lose the trial's usage."""
        monkeypatch.setitem(__import__("sys").modules, "aioboto3", None)
        client = BedrockChatClient(
            client=_mock_stream_client(*_anthropic_stream_events())
        )

        with capture_scope():
            stream = client.ainvoke_stream(model_id=self.MODEL, messages="hi")
            if stop_early:
                assert await anext(stream) == "Hello"
                await stream.aclose()
            else:
                assert [c async for c in stream] == ["Hello", " world"]
            captured = get_all_captured_responses()

        assert [r.usage for r in captured] == [{"input_tokens": 12, "output_tokens": 7}]

    @pytest.mark.asyncio
    async def test_ainvoke_stream_native_path_matches_sync(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def mock_stream():
            for event in _anthropic_stream_events():
                yield {"chunk": {"bytes": json.dumps(event).encode()}}

        mock_aioboto3 = MagicMock()
        mock_client = AsyncMock()
        mock_client.invoke_model_with_response_stream = AsyncMock(
            return_value={"body": mock_stream()}
        )
        context = AsyncMock()
        context.__aenter__ = AsyncMock(return_value=mock_client)
        context.__aexit__ = AsyncMock(return_value=None)
        mock_aioboto3.Session.return_value.client.return_value = context
        monkeypatch.setitem(__import__("sys").modules, "aioboto3", mock_aioboto3)

        chunks = [
            c
            async for c in BedrockChatClient().ainvoke_stream(
                model_id=self.MODEL, messages="hi"
            )
        ]

        assert chunks == ["Hello", " world"]
        captured = get_captured_response()
        assert captured.text == "Hello world"
        assert captured.usage == {"input_tokens": 12, "output_tokens": 7}


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_stream_usage_is_unmeasured_not_a_crash(literal: str) -> None:
    """json.loads accepts NaN/Infinity; such a count must not abort the stream."""
    from traigent.integrations.bedrock_client import _StreamState

    state = _StreamState("anthropic.claude-3-5-sonnet-20240620-v1:0")
    event = json.loads(
        '{"type": "message_delta", "usage": {"output_tokens": ' + literal + "}}"
    )

    assert state.feed(event) == ""
    assert state.usage is None


def test_invalid_final_stream_usage_drops_the_earlier_partial_count() -> None:
    """The one output token of ``message_start`` must not stand in for the total."""
    from traigent.integrations.bedrock_client import _StreamState

    state = _StreamState("anthropic.claude-3-5-sonnet-20240620-v1:0")
    state.feed(
        {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 12, "output_tokens": 1}},
        }
    )
    state.feed({"type": "message_delta", "usage": {"output_tokens": -3}})

    assert state.usage is None


_CUT_STREAMS = {
    "before-the-final-usage-event": lambda events: events[:-2],
    "right-after-the-start-event": lambda events: events[:1],
    "final-event-without-usage": lambda events: [
        *events[:-2],
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
    ],
}


def _run_stream(events: list[dict]):
    """Stream ``events`` through ``invoke_stream``; return the final response."""
    gen = BedrockChatClient(client=_mock_stream_client(*events)).invoke_stream(
        model_id="anthropic.claude-3-haiku-20240307-v1:0", messages="hi"
    )
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


@pytest.mark.parametrize("cut", _CUT_STREAMS.values(), ids=_CUT_STREAMS)
def test_stream_without_its_final_usage_event_has_unknown_usage(cut) -> None:
    final = _run_stream(cut(_anthropic_stream_events()))

    assert final.usage is None
    assert get_captured_response().usage is None


def _optimize_over_stream(events: list[dict], tmp_path, monkeypatch):
    """Three trials under a $0.01 limit, one streamed call each."""
    import traigent

    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path))
    calls: list[int] = []

    @traigent.optimize(
        eval_dataset=[{"input": {"q": "1"}, "expected_output": "x"}],
        objectives=["accuracy"],
        configuration_space={"v": [1, 2, 3]},
        algorithm="grid",
        max_trials=3,
        offline=True,
        cost_limit=0.01,
    )
    def agent(q: str) -> str:
        calls.append(1)
        return _run_stream(events).text

    return agent, calls


def test_cut_stream_does_not_pass_a_cost_limit(tmp_path, monkeypatch) -> None:
    """Every trial would look almost free if the placeholder count were priced."""
    from traigent.utils.exceptions import OptimizationError

    events = _CUT_STREAMS["before-the-final-usage-event"](_anthropic_stream_events())
    agent, calls = _optimize_over_stream(events, tmp_path, monkeypatch)

    with pytest.raises(OptimizationError, match="Cost limit"):
        agent.optimize_sync(progress_bar=False)
    assert len(calls) == 1


def _stream_with_cached_tokens(place: str, counts: dict) -> list[dict]:
    """A complete stream that reports ``counts`` in one of its usage blocks."""
    events = _anthropic_stream_events()
    block = {
        "start": events[0]["message"]["usage"],
        "final-usage": events[-2]["usage"],
        "metrics": events[-1]["amazon-bedrock-invocationMetrics"],
    }[place]
    block.update(counts)
    return events


@pytest.mark.parametrize(
    ("place", "counts"),
    [
        ("start", {"cache_read_input_tokens": 200_000}),
        ("start", {"cache_creation_input_tokens": 200_000}),
        ("start", {"cache_creation": {"ephemeral_1h_input_tokens": 200_000}}),
        ("start", {"cache_read_input_tokens": float("nan")}),
        ("final-usage", {"cache_read_input_tokens": 200_000}),
        ("final-usage", {"cache_creation_input_tokens": 200_000}),
        ("metrics", {"cacheReadInputTokenCount": 200_000}),
        ("metrics", {"cacheWriteInputTokenCount": 200_000}),
    ],
)
def test_stream_with_cached_tokens_has_unknown_usage(place: str, counts: dict) -> None:
    """Cached tokens are billed but are not part of the reported input count."""
    final = _run_stream(_stream_with_cached_tokens(place, counts))

    assert final.text == "Hello world"
    assert final.usage is None
    assert get_captured_response().usage is None


def test_stream_with_zero_cached_tokens_keeps_its_usage() -> None:
    events = _stream_with_cached_tokens(
        "start",
        {
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0},
        },
    )

    assert _run_stream(events).usage == {"input_tokens": 12, "output_tokens": 7}


def test_stream_with_cached_tokens_does_not_pass_a_cost_limit(
    tmp_path, monkeypatch
) -> None:
    from traigent.utils.exceptions import OptimizationError

    events = _stream_with_cached_tokens("start", {"cache_read_input_tokens": 200_000})
    agent, calls = _optimize_over_stream(events, tmp_path, monkeypatch)

    with pytest.raises(OptimizationError, match="Cost limit"):
        agent.optimize_sync(progress_bar=False)
    assert len(calls) == 1
