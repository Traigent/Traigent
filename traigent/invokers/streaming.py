"""Streaming function invocation strategy for LLM responses."""

# Traceability: CONC-Layer-Core CONC-Quality-Performance CONC-Quality-Reliability FUNC-INVOKERS REQ-INV-006 REQ-INJ-002 SYNC-OptimizationFlow

from __future__ import annotations

import asyncio
import inspect
import math
import numbers
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from traigent.invokers.base import (
    InvocationResult,
    StreamingChunk,
    _exceeds_timeout_cap,
    _timeout_as_float,
)
from traigent.invokers.local import LocalInvoker
from traigent.utils.exceptions import InvocationError
from traigent.utils.logging import get_logger

logger = get_logger(__name__)


def _is_sync_iterable_response(response: Any) -> bool:
    return hasattr(response, "__iter__") and not isinstance(response, (str, bytes))


class StreamingInvoker(LocalInvoker):
    """Streaming function invocation strategy.

    Extends LocalInvoker to support streaming responses from LLM functions.
    Functions must return an async iterator or generator to use streaming.

    Example:
        >>> invoker = StreamingInvoker(timeout=60.0)  # doctest: +SKIP
        >>> async for chunk in invoker.invoke_streaming(llm_func, config, input_data):  # doctest: +SKIP
        ...     print(chunk.content, end="")  # doctest: +SKIP

        >>> # Or collect all chunks into a result
        >>> result = await invoker.invoke_streaming_to_result(llm_func, config, input_data)  # doctest: +SKIP
        >>> print(result.accumulated_content)  # doctest: +SKIP
    """

    def __init__(
        self,
        timeout: float = 120.0,
        max_retries: int = 0,
        chunk_timeout: float = 30.0,
        buffer_size: int = 100,
        **kwargs: Any,
    ) -> None:
        """Initialize streaming invoker.

        Args:
            timeout: Timeout for entire streaming operation (seconds)
            max_retries: Maximum number of retries for failed invocations
            chunk_timeout: Timeout for receiving individual chunks (seconds)
            buffer_size: Maximum number of chunks to buffer
            **kwargs: Additional configuration passed to LocalInvoker
        """
        super().__init__(timeout, max_retries, **kwargs)
        self.chunk_timeout = self._validate_chunk_timeout(chunk_timeout)
        self.buffer_size = self._validate_buffer_size(buffer_size)

        logger.debug(
            f"StreamingInvoker configured: chunk_timeout={chunk_timeout}s, "
            f"buffer_size={buffer_size}"
        )

    def supports_streaming(self) -> bool:
        """Streaming invoker supports streaming responses."""
        return True

    def supports_batch(self) -> bool:
        """Streaming invoker supports batch processing via parent class."""
        return True

    @staticmethod
    def _usage_value(usage: Any, *names: str) -> int | None:
        for name in names:
            value = (
                usage.get(name)
                if isinstance(usage, dict)
                else getattr(usage, name, None)
            )
            if isinstance(value, (int, float)):
                return int(value)
        return None

    @classmethod
    def _extract_usage_metadata(cls, chunk: Any) -> dict[str, int] | None:
        usage = None
        if isinstance(chunk, dict):
            usage = chunk.get("usage")
        else:
            usage = getattr(chunk, "usage", None)
        if usage is None:
            return None

        input_tokens = cls._usage_value(usage, "input_tokens", "prompt_tokens")
        output_tokens = cls._usage_value(usage, "output_tokens", "completion_tokens")
        total_tokens = cls._usage_value(usage, "total_tokens")
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return None

        normalized = {
            "input_tokens": max(0, input_tokens or 0),
            "output_tokens": max(0, output_tokens or 0),
        }
        normalized["total_tokens"] = max(
            0,
            total_tokens
            if total_tokens is not None
            else normalized["input_tokens"] + normalized["output_tokens"],
        )
        return normalized

    @staticmethod
    def _extract_chunk_content(chunk: Any) -> Any:
        if isinstance(chunk, str):
            return chunk
        if isinstance(chunk, dict):
            if "content" in chunk:
                return chunk["content"]
            choices = chunk.get("choices")
        else:
            choices = getattr(chunk, "choices", None)

        if isinstance(choices, list) and choices:
            first = choices[0]
            delta = (
                first.get("delta")
                if isinstance(first, dict)
                else getattr(first, "delta", None)
            )
            if isinstance(delta, dict):
                return delta.get("content") or ""
            content = getattr(delta, "content", None)
            if content is not None:
                return content
        return chunk

    @staticmethod
    def _merge_usage_metadata(
        current: dict[str, int] | None, chunk_usage: dict[str, int]
    ) -> dict[str, int]:
        if current is None:
            return dict(chunk_usage)

        # A final usage chunk normally carries cumulative totals. Prefer it
        # when it is at least as large as the running total; otherwise treat the
        # chunk as incremental usage and add it.
        if (
            chunk_usage["total_tokens"] > current["total_tokens"]
            and chunk_usage["input_tokens"] >= current["input_tokens"]
            and chunk_usage["output_tokens"] >= current["output_tokens"]
        ):
            return dict(chunk_usage)

        merged = {
            "input_tokens": current["input_tokens"] + chunk_usage["input_tokens"],
            "output_tokens": current["output_tokens"] + chunk_usage["output_tokens"],
        }
        merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
        return merged

    def invoke_streaming(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        input_data: dict[str, Any],
    ) -> AsyncIterator[StreamingChunk]:
        """Invoke function and stream response chunks.

        Args:
            func: Function to invoke (should return an async iterator)
            config: Configuration parameters
            input_data: Input data for the function

        Returns:
            AsyncIterator yielding StreamingChunk objects

        Raises:
            InvocationError: If function cannot be streamed
        """
        self.validate_function(func)
        self.validate_config(config)
        self.validate_input(input_data)

        return self._stream_response(func, config, input_data)

    async def _stream_response(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        input_data: dict[str, Any],
    ) -> AsyncIterator[StreamingChunk]:
        """Internal streaming implementation.

        Args:
            func: Function to invoke
            config: Configuration parameters
            input_data: Input data

        Yields:
            StreamingChunk objects
        """
        start_time = time.time()
        chunk_index = 0
        stream_usage: dict[str, int] | None = None

        try:
            # Inject configuration into function
            configured_func = self._provider.inject_config(
                func, config, self.config_param
            )

            # Get the response iterator
            response = configured_func(**input_data)

            # Await plain awaitables, but do not await generators/iterators.
            if inspect.isawaitable(response) and not inspect.isgenerator(response):
                response = await response

            # Stream chunks from the response
            async for raw_chunk in self._iterate_response(response):
                is_final = False  # Will be set after loop completes
                chunk_content = self._extract_chunk_content(raw_chunk)
                chunk_usage = self._extract_usage_metadata(raw_chunk)
                metadata: dict[str, Any] = {
                    "elapsed_time": time.time() - start_time,
                }
                stream_usage = StreamingInvoker._update_stream_usage(
                    self, chunk_usage, chunk_content, stream_usage, metadata
                )

                chunk = StreamingChunk(
                    content=chunk_content,
                    index=chunk_index,
                    is_final=is_final,
                    metadata=metadata,
                )
                yield chunk
                chunk_index += 1

                # Check buffer size limit
                if chunk_index >= self.buffer_size:
                    logger.warning(
                        f"Buffer size limit ({self.buffer_size}) reached, "
                        "some chunks may be dropped"
                    )

            # Yield final chunk marker if we got any content
            if chunk_index > 0:
                final_metadata: dict[str, Any] = {
                    "total_chunks": chunk_index,
                    "total_time": time.time() - start_time,
                }
                if stream_usage is not None:
                    final_metadata["usage"] = stream_usage
                yield StreamingChunk(
                    content="",
                    index=chunk_index,
                    is_final=True,
                    metadata=final_metadata,
                )

        except TimeoutError:
            error_msg = f"Streaming timed out after {self.timeout}s"
            logger.warning(error_msg)
            yield StreamingChunk(
                content="",
                index=chunk_index,
                is_final=True,
                metadata={"error": error_msg, "timeout": True},
            )

        except Exception as e:
            error_msg = f"Streaming failed: {e}"
            logger.error(error_msg)
            yield StreamingChunk(
                content="",
                index=chunk_index,
                is_final=True,
                metadata={"error": error_msg, "exception_type": type(e).__name__},
            )

    def _update_stream_usage(
        self,
        chunk_usage: dict[str, int] | None,
        chunk_content: str,
        stream_usage: dict[str, int] | None,
        metadata: dict[str, Any],
    ) -> dict[str, int] | None:
        if chunk_usage is not None:
            if chunk_content == "":
                stream_usage = chunk_usage
            else:
                stream_usage = self._merge_usage_metadata(stream_usage, chunk_usage)
            metadata["usage"] = stream_usage
        return stream_usage

    async def _next_response_chunk(self, async_iter: Any) -> Any:
        try:
            if self.chunk_timeout:
                async with asyncio.timeout(self.chunk_timeout):
                    return await async_iter.__anext__()
            return await async_iter.__anext__()
        except TimeoutError as e:
            raise InvocationError(f"Chunk timeout after {self.chunk_timeout}s") from e

    async def _iterate_response(self, response: Any) -> AsyncIterator[Any]:
        """Iterate over response, handling both sync and async iterators.

        Args:
            response: The response to iterate over

        Yields:
            Individual chunks from the response
        """
        # Handle async iterators
        if hasattr(response, "__aiter__"):
            async_iter = response.__aiter__()
            while True:
                try:
                    chunk = await StreamingInvoker._next_response_chunk(
                        self, async_iter
                    )
                except StopAsyncIteration:
                    break
                yield chunk
            return

        # Handle sync iterators (wrap in async)
        if _is_sync_iterable_response(response):
            for chunk in response:
                yield chunk
                # Allow other tasks to run
                await asyncio.sleep(0)
            return

        # Handle generators
        if inspect.isgenerator(response):
            for chunk in response:
                yield chunk
                await asyncio.sleep(0)
            return

        # Handle async generators
        if inspect.isasyncgen(response):
            async for chunk in response:
                yield chunk
            return

        # Single value - yield as one chunk
        yield response

    async def invoke(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        input_data: dict[str, Any],
    ) -> InvocationResult:
        """Invoke function and collect streaming response into a single result.

        For streaming functions, this collects all chunks and returns the
        accumulated content. For non-streaming functions, delegates to parent.

        Args:
            func: Function to invoke
            config: Configuration parameters
            input_data: Input data for the function

        Returns:
            InvocationResult with accumulated content
        """
        # Check if the function appears to be a streaming function
        if self._is_streaming_function(func):
            result = await self.invoke_streaming_to_result(func, config, input_data)
            return result.to_invocation_result()

        # Fall back to parent implementation for non-streaming functions
        return await super().invoke(func, config, input_data)

    def _is_streaming_function(self, func: Callable[..., Any]) -> bool:
        """Check if function appears to return a streaming response.

        Args:
            func: Function to check

        Returns:
            True if function appears to be streaming
        """
        # Check function annotations
        if hasattr(func, "__annotations__"):
            return_type = func.__annotations__.get("return", None)
            if return_type:
                type_str = str(return_type)
                streaming_indicators = [
                    "AsyncIterator",
                    "AsyncGenerator",
                    "Iterator",
                    "Generator",
                    "Stream",
                ]
                return any(ind in type_str for ind in streaming_indicators)

        # Check function name patterns
        func_name = getattr(func, "__name__", "")
        streaming_patterns = ["stream", "generate", "iter"]
        return any(pattern in func_name.lower() for pattern in streaming_patterns)

    @property
    def chunk_timeout(self) -> float | None:
        """Chunk timeout in seconds (always validated)."""
        return self._chunk_timeout

    @chunk_timeout.setter
    def chunk_timeout(self, value: float | None) -> None:
        self._chunk_timeout = self._validate_chunk_timeout(value)

    def _validate_chunk_timeout(self, timeout: float | None) -> float | None:
        """Validate chunk timeout setting."""
        if timeout is None:
            return None
        if isinstance(timeout, bool) or not isinstance(timeout, numbers.Real):
            raise InvocationError("chunk_timeout must be numeric or None")
        timeout_value = _timeout_as_float(timeout)
        if math.isnan(timeout_value):
            raise InvocationError("chunk_timeout must be a number, not NaN")
        if timeout_value <= 0:
            raise InvocationError("chunk_timeout must be greater than zero seconds")
        if timeout_value > self.MAX_TIMEOUT_SECONDS or _exceeds_timeout_cap(
            timeout, self.MAX_TIMEOUT_SECONDS
        ):
            raise InvocationError(
                f"chunk_timeout exceeds maximum allowed {self.MAX_TIMEOUT_SECONDS}s"
            )
        return timeout_value

    def _validate_buffer_size(self, buffer_size: int) -> int:
        """Validate buffer size setting."""
        if not isinstance(buffer_size, int):
            raise InvocationError("buffer_size must be an integer")
        if buffer_size < 1:
            raise InvocationError("buffer_size must be at least 1")
        if buffer_size > 10000:
            raise InvocationError(
                f"buffer_size {buffer_size} exceeds maximum allowed 10000"
            )
        return buffer_size
