"""Configuration for the Traigent evaluation operations client."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from traigent.cloud.url_security import validate_cloud_base_url
from traigent.config.backend_config import BackendConfig
from traigent.config.project import PROJECT_ENV_VAR, scope_api_path
from traigent.config.tenant import TENANT_ENV_VAR, TENANT_HEADER_NAME, read_optional_env

MAX_TIMEOUT_SECONDS = 600.0


def _raw_project_env() -> str | None:
    """Return the project env value untrimmed, so padding is refused, not hidden."""
    return os.getenv(PROJECT_ENV_VAR)


@dataclass
class EvaluationConfig:
    """Configuration for SDK-side evaluation operations requests."""

    backend_origin: str = field(default_factory=BackendConfig.get_backend_url)
    api_key: str | None = field(default_factory=BackendConfig.get_api_key)
    tenant_id: str | None = field(
        default_factory=lambda: read_optional_env(TENANT_ENV_VAR)
    )
    project_id: str | None = field(default_factory=_raw_project_env)
    api_path: str = "/api/v1beta"
    measures_api_path: str = "/api/v1beta/measures"
    request_timeout: float = 10.0
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        backend_origin = self.backend_origin.rstrip("/")
        self.backend_origin = validate_cloud_base_url(
            backend_origin, purpose="evaluation request"
        )
        self.tenant_id = (
            self.tenant_id.strip() or None if self.tenant_id is not None else None
        )
        self.project_id = (
            self.project_id
            if isinstance(self.project_id, str) and self.project_id.strip()
            else None
        )
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be greater than 0")
        if self.request_timeout > MAX_TIMEOUT_SECONDS:
            raise ValueError(
                f"request_timeout must be less than or equal to {MAX_TIMEOUT_SECONDS}"
            )

    @property
    def scoped_api_path(self) -> str:
        """The API root for the CURRENT ``project_id``, computed on every call."""
        return scope_api_path(self.api_path, self.project_id)

    @property
    def scoped_measures_api_path(self) -> str:
        """The measures root for the CURRENT ``project_id``, computed on every call."""
        return scope_api_path(self.measures_api_path, self.project_id)

    def build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "traigent-evaluation/0.1",
            **self.extra_headers,
        }
        if self.api_key and self.api_key.strip():
            headers["X-API-Key"] = self.api_key.strip()
        if self.tenant_id:
            headers[TENANT_HEADER_NAME] = self.tenant_id
        return headers
