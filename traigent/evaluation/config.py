"""Configuration for the Traigent evaluation operations client."""

from __future__ import annotations

from dataclasses import dataclass, field

from traigent.cloud.url_security import validate_cloud_base_url
from traigent.config.backend_config import BackendConfig
from traigent.config.project import (
    read_optional_project_env,
    require_project_path,
    scope_api_path,
)
from traigent.config.tenant import TENANT_ENV_VAR, TENANT_HEADER_NAME, read_optional_env

MAX_TIMEOUT_SECONDS = 600.0
PROJECT_REQUIRED_MESSAGE = (
    "A project id is required for evaluator, score and trace "
    "requests; set EvaluationConfig.project_id or TRAIGENT_PROJECT_ID"
)


@dataclass
class EvaluationConfig:
    """Configuration for SDK-side evaluation operations requests."""

    backend_origin: str = field(default_factory=BackendConfig.get_backend_url)
    api_key: str | None = field(default_factory=BackendConfig.get_api_key)
    tenant_id: str | None = field(
        default_factory=lambda: read_optional_env(TENANT_ENV_VAR)
    )
    project_id: str | None = field(default_factory=read_optional_project_env)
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
            self.project_id.strip() or None if self.project_id is not None else None
        )
        self._base_api_path = self.api_path
        self._base_measures_api_path = self.measures_api_path
        self.api_path = scope_api_path(self.api_path, self.project_id)
        self.measures_api_path = scope_api_path(self.measures_api_path, self.project_id)
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be greater than 0")
        if self.request_timeout > MAX_TIMEOUT_SECONDS:
            raise ValueError(
                f"request_timeout must be less than or equal to {MAX_TIMEOUT_SECONDS}"
            )

    def current_api_path(self) -> str:
        """The API path scoped to the CURRENT ``project_id`` (retained routes)."""
        return str(scope_api_path(self._base_api_path, self.project_id))

    def project_api_path(self) -> str:
        """The scoped API path for project-required routes; a project is required."""
        return require_project_path(
            self._base_api_path, self.project_id, PROJECT_REQUIRED_MESSAGE
        )

    def project_measures_api_path(self) -> str:
        """The scoped measures path; a project is required."""
        return require_project_path(
            self._base_measures_api_path, self.project_id, PROJECT_REQUIRED_MESSAGE
        )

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
