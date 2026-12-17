"""Sync-friendly benchmark generation client.

Provides a one-step flow for generating evaluation benchmarks:
describe a task, optionally provide seed examples, get a Dataset back.
"""

from __future__ import annotations

import http.client
import json
from dataclasses import dataclass, field
from typing import Any, NoReturn
from urllib import error, request

from traigent.cloud._detached_raise import raise_detached
from traigent.cloud._safe_text import safe_foreign_text
from traigent.cloud.url_security import (
    open_no_redirect,
    validate_cloud_base_url,
)
from traigent.cloud.user_agent import get_sdk_user_agent
from traigent.config.backend_config import BackendConfig
from traigent.config.project import (
    PROJECT_HEADER,
    project_header_for,
    read_optional_project_env,
)
from traigent.config.tenant import TENANT_ENV_VAR, TENANT_HEADER_NAME, read_optional_env
from traigent.core.session_types import safe_http_error_summary
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.utils.exceptions import (
    AuthenticationError,
    ClientError,
    TraigentConnectionError,
)
from traigent.utils.optimization_only_egress import OptimizationOnlyRefusal

_INVALID_HEADER_TEXT = (
    f"A configured request header value (X-API-Key, {TENANT_HEADER_NAME} "
    f"or {PROJECT_HEADER}) "
    "contains characters not allowed in an HTTP header"
)

_INCOMPLETE_READ_TEXT = "Benchmark response ended before the full body was received"


def _is_header_value_rejection(exc: BaseException) -> bool:
    """True when ``exc`` was raised by ``http.client`` while encoding or validating a header *value*.

    ``HTTPConnection.putheader`` raises ``UnicodeEncodeError`` (value is not
    Latin-1) and ``ValueError`` (illegal characters) for a bad value, and quotes the
    value in the latter. The same function also rejects bad header *names*; those are
    not value rejections. The frame's ``one_value`` loop variable only exists once the
    name check has passed and the value loop has started, which tells the two apart. Any other exception, including a
    ``ValueError`` from elsewhere (for example a malformed proxy URL), is not matched.
    """
    if not isinstance(exc, (UnicodeEncodeError, ValueError)):
        return False
    putheader_code = http.client.HTTPConnection.putheader.__code__
    tb = exc.__traceback__
    origin = None
    while tb is not None:
        if tb.tb_frame.f_code is putheader_code:
            origin = tb.tb_frame
        tb = tb.tb_next
    return origin is not None and "one_value" in origin.f_locals


@dataclass
class BenchmarkClientConfig:
    """Configuration for the benchmark generation client."""

    backend_origin: str = field(default_factory=BackendConfig.get_backend_url)
    api_key: str | None = field(default_factory=BackendConfig.get_api_key)
    tenant_id: str | None = field(
        default_factory=lambda: read_optional_env(TENANT_ENV_VAR)
    )
    project_id: str | None = field(default_factory=read_optional_project_env)
    request_timeout: float = 120.0  # generation can be slow

    def __post_init__(self) -> None:
        backend_origin = self.backend_origin.rstrip("/")
        self.backend_origin = validate_cloud_base_url(
            backend_origin, purpose="benchmark request"
        )
        self.tenant_id = (
            self.tenant_id.strip() or None if self.tenant_id is not None else None
        )
        # Only an empty or all-space value means "no project". Anything else, a
        # trailing CR/LF/TAB included, reaches project_header_for untrimmed, which
        # checks the raw value and trims it (the one X-Project-Id rule).
        if isinstance(self.project_id, str) and not self.project_id.strip(" "):
            self.project_id = None

    def generate_path(self) -> str:
        """Origin-relative path for benchmark generation.

        The backend's generate routes are not project-scoped; this client uses
        ``POST /api/v1/datasets/generate`` and the active project travels in the
        ``X-Project-Id`` header (see :meth:`build_headers`).
        """
        return "/api/v1/datasets/generate"

    def build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": get_sdk_user_agent(),
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if self.tenant_id:
            headers[TENANT_HEADER_NAME] = self.tenant_id
        if self.project_id is not None:
            # The one X-Project-Id rule: control characters are refused before any
            # request (http.client lets a folded CR/LF, NUL or DEL through).
            headers.update(
                project_header_for(
                    self.project_id, lambda: ClientError(_INVALID_HEADER_TEXT)
                )
            )
        return headers


class BenchmarkClient:
    """Generate evaluation benchmarks in one step.

    Usage::

        from traigent import BenchmarkClient

        client = BenchmarkClient()

        # Description only
        dataset = client.generate_sync(
            description="Customer support Q&A for e-commerce",
            count=20,
            use_case="question-answering",
        )

        # With seed examples
        dataset = client.generate_sync(
            description="Customer support Q&A for e-commerce",
            count=20,
            use_case="question-answering",
            seed_examples=[
                {"input": "How do I return an item?", "output": "Go to Orders..."},
            ],
        )
    """

    def __init__(
        self,
        config: BenchmarkClientConfig | None = None,
        *,
        no_egress: bool = False,
    ) -> None:
        self.config = config or BenchmarkClientConfig()
        self.no_egress = bool(no_egress)

    def generate_sync(
        self,
        description: str,
        count: int,
        use_case: str,
        *,
        name: str | None = None,
        seed_examples: list[dict[str, str]] | None = None,
    ) -> Dataset:
        """Generate a benchmark with examples and return as a Dataset.

        Args:
            description: Task description for example generation.
            count: Number of examples to generate (1-100).
            use_case: One of: question-answering, summarization, classification,
                code-generation, chat, extraction, generation, translation, other.
            name: Optional benchmark name (auto-derived from description if omitted).
            seed_examples: Optional list of 1-10 seed examples, each a dict with
                ``input`` and ``output`` keys, used as few-shot context.

        Returns:
            A :class:`Dataset` containing the generated examples, ready for use
            with ``@traigent.optimize(eval_dataset=dataset)``.
        """
        if not 1 <= count <= 100:
            raise ValueError("count must be between 1 and 100")

        payload: dict[str, Any] = {
            "description": description,
            "count": count,
            "use_case": use_case,
        }
        if name:
            payload["name"] = name
        if seed_examples:
            payload["seed_examples"] = seed_examples

        response = self._post(self.config.generate_path(), payload)
        return self._response_to_dataset(response, description)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        from traigent.cloud.client import raise_if_cloud_egress_disabled

        raise_if_cloud_egress_disabled(
            "BenchmarkClient request", no_egress=self.no_egress
        )
        full_url = f"{self.config.backend_origin}{path}"
        encoded = json.dumps(payload).encode("utf-8")
        http_req = request.Request(
            full_url,
            data=encoded,
            headers=self.config.build_headers(),
            method="POST",
        )
        try:
            with open_no_redirect(  # nosec B310
                http_req, timeout=self.config.request_timeout
            ) as resp:
                body = resp.read().decode("utf-8")
                parsed = json.loads(body) if body else {}
                return parsed
        except error.HTTPError as e:
            self._raise_for_http_error(e)
        except error.URLError as e:
            reason = safe_foreign_text(
                str(e.reason), (self.config.api_key,), label=type(e).__name__
            )
            raise_detached(
                TraigentConnectionError(
                    f"Cannot reach backend at {self.config.backend_origin}: {reason}"
                )
            )
        except http.client.IncompleteRead:
            # The partial body is response content; keep it out of the error.
            raise_detached(ClientError(_INCOMPLETE_READ_TEXT))
        except json.JSONDecodeError as e:
            self._raise_masked_json_error(e)
        except ValueError as e:  # includes UnicodeEncodeError
            self._raise_for_value_error(e)
        except OptimizationOnlyRefusal as refusal:
            # The privacy gate's typed refusal carries only an operation name; keep
            # the type and error code, but never chain the transport frame.
            raise_detached(refusal)
        except Exception as e:
            # Any other failure (BadStatusLine and other HTTPException, OSError from
            # a read): class name only, never the exception text or a chain.
            raise_detached(
                ClientError(f"Benchmark request failed ({type(e).__name__})")
            )

    @staticmethod
    def _raise_masked_json_error(e: json.JSONDecodeError) -> NoReturn:
        # Keep the parser's own coordinates; blank every non-newline character
        # of the document so the response body is not echoed.
        masked = "".join(ch if ch == "\n" else " " for ch in e.doc)
        raise_detached(json.JSONDecodeError(e.msg, masked, e.pos))

    @staticmethod
    def _http_error_summary(e: error.HTTPError) -> str:
        # Reading the error body can itself fail (a truncated body, a reset); that
        # failure is never allowed to chain the transport error.
        try:
            err_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        except Exception:  # noqa: BLE001 - body is optional diagnostics
            err_body = ""
        try:
            return safe_http_error_summary(e.code, err_body)
        except Exception:  # noqa: BLE001 - a summary failure never chains e
            return f"HTTP {e.code} | unknown"

    def _raise_for_http_error(self, e: error.HTTPError) -> NoReturn:
        summary = self._http_error_summary(e)
        if e.code == 401:
            raise_detached(AuthenticationError(f"Authentication failed ({summary})"))
        raise_detached(ClientError(f"Benchmark generation failed ({summary})"))

    def _raise_for_value_error(self, e: ValueError) -> NoReturn:
        if _is_header_value_rejection(e):
            # http.client rejects a header value (non-Latin-1 or control
            # characters) and quotes it in its message; name only the headers.
            raise_detached(ClientError(_INVALID_HEADER_TEXT))
        raise_detached(
            ValueError(
                safe_foreign_text(
                    str(e), (self.config.api_key,), label=type(e).__name__
                )
            )
        )

    @staticmethod
    def _response_to_dataset(response: dict[str, Any], description: str) -> Dataset:
        data = response.get("data", response)
        examples_raw = data.get("examples", [])
        benchmark = data.get("benchmark", {})

        examples = []
        for ex in examples_raw:
            input_text = ex.get("input_text", "")
            expected_output = ex.get("expected_output")
            examples.append(
                EvaluationExample(
                    input_data={"input": input_text},
                    expected_output=expected_output,
                )
            )

        return Dataset(
            examples=examples,
            name=benchmark.get("name", "generated_benchmark"),
            description=description,
            metadata={
                "benchmark_id": benchmark.get("id"),
                "generation_status": data.get("status"),
            },
        )
