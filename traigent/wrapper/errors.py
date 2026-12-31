"""HTTP error types for Traigent hybrid wrapper servers.

Service implementations can raise these exceptions from execute/evaluate handlers
to return explicit HTTP status codes and structured error payloads.
"""

from __future__ import annotations

from typing import Any

from traigent.utils.exception_pickling import PicklableExceptionMixin


class HybridAPIError(PicklableExceptionMixin, Exception):
    """Base exception for explicit Hybrid API HTTP responses."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_code: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.details = details
        self.headers = headers or {}


class BadRequestError(HybridAPIError):
    """Invalid request payload or unsupported argument values."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INVALID_REQUEST",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=400,
            error_code=error_code,
            details=details,
        )


class UnauthorizedError(HybridAPIError):
    """Authentication required or token invalid."""

    def __init__(
        self,
        message: str = "Authentication required",
        *,
        error_code: str = "UNAUTHORIZED",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=401,
            error_code=error_code,
            details=details,
        )


class RequestTimeoutError(HybridAPIError):
    """Request exceeded server-side timeout budget."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "REQUEST_TIMEOUT",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=408,
            error_code=error_code,
            details=details,
        )


class RateLimitError(HybridAPIError):
    """Caller exceeded allowed request rate."""

    def __init__(
        self,
        message: str = "Too many requests",
        *,
        retry_after: int | float | None = None,
        error_code: str = "RATE_LIMITED",
        details: dict[str, Any] | None = None,
    ) -> None:
        headers: dict[str, str] = {}
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        super().__init__(
            message,
            status_code=429,
            error_code=error_code,
            details=details,
            headers=headers,
        )


class ServiceUnavailableError(HybridAPIError):
    """Dependency outage or temporary service unavailability."""

    def __init__(
        self,
        message: str = "Service unavailable",
        *,
        retry_after: int | float | None = None,
        error_code: str = "SERVICE_UNAVAILABLE",
        details: dict[str, Any] | None = None,
    ) -> None:
        headers: dict[str, str] = {}
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        super().__init__(
            message,
            status_code=503,
            error_code=error_code,
            details=details,
            headers=headers,
        )


class InvalidRequestError(BadRequestError, ValueError):
    """A request the service rejects with a client-actionable message.

    Still a ``ValueError`` for existing callers; being a ``HybridAPIError`` it
    reaches the client as ``400 INVALID_REQUEST`` with its message intact, unlike
    a bare ``ValueError`` whose text is withheld.
    """

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="INVALID_REQUEST", details=details)


class InvalidInputsError(BadRequestError, ValueError):
    """The ``inputs`` array is missing or has the wrong shape (``INVALID_INPUTS``)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="INVALID_INPUTS", details=details)


class IdempotencyConflictError(HybridAPIError, ValueError):
    """A ``request_id`` was reused with a different payload (HTTP 409)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=409,
            error_code="IDEMPOTENCY_CONFLICT",
            details=details,
        )


class UnknownTunableIdError(HybridAPIError, ValueError):
    """The requested ``tunable_id`` is not served here (HTTP 404)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=404,
            error_code="UNKNOWN_TUNABLE_ID",
            details=details,
        )


class ServerMisconfigurationError(HybridAPIError, ValueError):
    """The service is set up wrongly (HTTP 500); the fault is the server's, not the client's.

    Raised for a missing handler or an invalid tunables declaration. The client
    only ever sees the constant message; pass the specifics to the server log
    where it is raised. Still a ``ValueError`` for existing callers.
    """

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(
            "Internal server error",
            status_code=500,
            error_code="INTERNAL_ERROR",
        )
        # Server-side only: never in str() or the response details.
        self.detail = detail
