"""Sync-friendly client for core metrics and fine-tuning export."""

from __future__ import annotations

import json
from typing import Any, cast
from urllib import error, request
from urllib.parse import quote, unquote, urlencode

from traigent.cloud.url_security import open_no_redirect
from traigent.core_metrics.config import CoreMetricsConfig
from traigent.core_metrics.dtos import (
    CoreExperimentTrendDTO,
    CoreMetricsOverviewDTO,
    FineTuningExportDTO,
    FineTuningManifestDTO,
    ProjectAnalyticsSummaryDTO,
    ProjectAnalyticsTrendDTO,
    ProjectEvaluatorQualityDashboardDTO,
    ProjectExportJobListDTO,
    ProjectExportJobResponseDTO,
    ProjectMeasureDistributionDTO,
    ProjectObservabilitySummaryDashboardDTO,
    ProjectOptimizationOverviewDashboardDTO,
    ProjectPricingCatalogDTO,
    ProjectUsageDashboardDTO,
)
from traigent.utils.bounded_read import loads_json_depth_safe, read_response_text
from traigent.utils.env_config import raise_if_backend_offline
from traigent.utils.exceptions import (
    AuthenticationError,
    ClientError,
    ProjectRequiredError,
    TraigentConnectionError,
)

DEFAULT_EXPORT_FILENAME = "fine-tuning.jsonl"
DEFAULT_EXPORT_CONTENT_TYPE = "application/x-ndjson"


class CoreMetricsClient:
    """Client for tenant-scoped core metrics and fine-tuning export."""

    def __init__(
        self,
        config: CoreMetricsConfig | None = None,
        *,
        request_sender=None,
    ) -> None:
        self.config = config or CoreMetricsConfig()
        self._request_sender_override = request_sender

    def get_core_metrics_overview(self) -> CoreMetricsOverviewDTO:
        payload = self._request_json(
            "GET", self._project_scoped_path("/core-metrics/overview")
        )
        return CoreMetricsOverviewDTO.from_dict(
            self._unwrap_data(payload, "core metrics overview")
        )

    def get_analytics_summary(self, *, days: int = 30) -> ProjectAnalyticsSummaryDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(self._project_analytics_path("summary"), days=days),
        )
        return ProjectAnalyticsSummaryDTO.from_dict(
            self._unwrap_data(payload, "analytics summary")
        )

    def get_pricing_catalog(self) -> ProjectPricingCatalogDTO:
        payload = self._request_json(
            "GET",
            self._project_analytics_path("pricing-catalog"),
        )
        return ProjectPricingCatalogDTO.from_dict(
            self._unwrap_data(payload, "pricing catalog")
        )

    def get_optimization_overview_dashboard(
        self,
        *,
        days: int = 30,
        limit: int = 5,
    ) -> ProjectOptimizationOverviewDashboardDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path("optimization-overview"),
                days=days,
                limit=limit,
            ),
        )
        return ProjectOptimizationOverviewDashboardDTO.from_dict(
            self._unwrap_data(payload, "optimization overview dashboard")
        )

    def get_evaluator_quality_dashboard(
        self,
        *,
        days: int = 30,
        limit: int = 5,
    ) -> ProjectEvaluatorQualityDashboardDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path("evaluator-quality"),
                days=days,
                limit=limit,
            ),
        )
        return ProjectEvaluatorQualityDashboardDTO.from_dict(
            self._unwrap_data(payload, "evaluator quality dashboard")
        )

    def get_project_usage_dashboard(
        self,
        *,
        days: int = 30,
        limit: int = 5,
    ) -> ProjectUsageDashboardDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path("project-usage"),
                days=days,
                limit=limit,
            ),
        )
        return ProjectUsageDashboardDTO.from_dict(
            self._unwrap_data(payload, "project usage dashboard")
        )

    def get_observability_summary_dashboard(
        self,
        *,
        days: int = 30,
        limit: int = 5,
    ) -> ProjectObservabilitySummaryDashboardDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path("observability-summary"),
                days=days,
                limit=limit,
            ),
        )
        return ProjectObservabilitySummaryDashboardDTO.from_dict(
            self._unwrap_data(payload, "observability summary dashboard")
        )

    def get_run_volume_trend(
        self,
        *,
        experiment_id: str | None = None,
        days: int = 30,
        bucket: str | None = None,
    ) -> ProjectAnalyticsTrendDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path("run-volume"),
                experiment_id=experiment_id,
                days=days,
                bucket=bucket,
            ),
        )
        return ProjectAnalyticsTrendDTO.from_dict(
            self._unwrap_data(payload, "run-volume trend")
        )

    def get_measure_distribution(
        self,
        measure_key: str,
        *,
        experiment_id: str | None = None,
        bins: int = 10,
    ) -> ProjectMeasureDistributionDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path(f"measures/{quote(measure_key, safe='')}"),
                experiment_id=experiment_id,
                bins=bins,
            ),
        )
        return ProjectMeasureDistributionDTO.from_dict(
            self._unwrap_data(payload, "measure distribution")
        )

    def get_experiment_trend(self, experiment_id: str) -> CoreExperimentTrendDTO:
        payload = self._request_json(
            "GET",
            self._project_scoped_path(
                f"/core-metrics/experiments/{quote(experiment_id, safe='')}/trend"
            ),
        )
        return CoreExperimentTrendDTO.from_dict(
            self._unwrap_data(payload, "core experiment trend")
        )

    def export_fine_tuning_jsonl(
        self,
        *,
        experiment_id: str | None = None,
        experiment_run_id: str | None = None,
        limit: int = 1000,
    ) -> FineTuningExportDTO:
        body, headers = self._run_export_job(
            {
                "kind": "fine_tuning_jsonl",
                "experiment_id": experiment_id,
                "experiment_run_id": experiment_run_id,
                "limit": limit,
            }
        )
        return FineTuningExportDTO(
            content=body,
            filename=self._parse_filename(
                headers.get("content-disposition") or headers.get("Content-Disposition")
            ),
            content_type=headers.get("content-type")
            or headers.get("Content-Type")
            or DEFAULT_EXPORT_CONTENT_TYPE,
        )

    def export_fine_tuning_manifest(
        self,
        *,
        experiment_id: str | None = None,
        experiment_run_id: str | None = None,
        limit: int = 1000,
        include_content: bool = False,
    ) -> FineTuningManifestDTO:
        body, _headers = self._run_export_job(
            {
                "kind": "fine_tuning_manifest",
                "experiment_id": experiment_id,
                "experiment_run_id": experiment_run_id,
                "limit": limit,
                "include_content": include_content,
            }
        )
        try:
            manifest = loads_json_depth_safe(body)
        except ValueError as exc:
            raise ClientError(
                "Unexpected response structure for fine-tuning manifest"
            ) from exc
        if not isinstance(manifest, dict):
            raise ClientError("Unexpected response structure for fine-tuning manifest")
        return FineTuningManifestDTO.from_dict(manifest)

    def _run_export_job(self, body: dict[str, Any]) -> tuple[str, dict[str, str]]:
        """Create one export job, then read its stored artifact."""
        create_path = self._project_analytics_path("export-jobs")
        created = self._request_json(
            "POST",
            create_path,
            {key: value for key, value in body.items() if value is not None},
        )
        job = self._unwrap_data(created, "export job").get("job")
        job_id = job.get("job_id") if isinstance(job, dict) else None
        if not isinstance(job_id, str) or not job_id:
            raise ClientError("Unexpected response structure for export job")
        return self._request_text(
            "GET",
            self._project_analytics_path(
                f"export-jobs/{quote(job_id, safe='')}/artifact"
            ),
        )

    def list_export_jobs(
        self,
        *,
        page: int = 1,
        per_page: int = 20,
    ) -> ProjectExportJobListDTO:
        payload = self._request_json(
            "GET",
            self._build_query_path(
                self._project_analytics_path("export-jobs"),
                page=page,
                per_page=per_page,
            ),
        )
        return ProjectExportJobListDTO.from_dict(
            self._unwrap_data(payload, "export jobs")
        )

    def get_export_job(self, job_id: str) -> ProjectExportJobResponseDTO:
        payload = self._request_json(
            "GET",
            self._project_analytics_path(f"export-jobs/{quote(job_id, safe='')}"),
        )
        return ProjectExportJobResponseDTO.from_dict(
            self._unwrap_data(payload, "export job")
        )

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._request_sender_override is not None:
            response = self._request_sender_override(method, path, payload, "json")
            if not isinstance(response, dict):
                raise ClientError(
                    "Custom request sender must return a dict for JSON requests"
                )
            return cast(dict[str, Any], response)
        return self._request_json_sync(method, path, payload)

    def _request_text(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, str]]:
        if self._request_sender_override is not None:
            response = self._request_sender_override(method, path, payload, "text")
            if (
                not isinstance(response, tuple)
                or len(response) != 2
                or not isinstance(response[0], str)
                or not isinstance(response[1], dict)
            ):
                raise ClientError(
                    "Custom request sender must return a (str, dict[str, str]) tuple for text requests"
                )
            return cast(tuple[str, dict[str, str]], response)
        return self._request_text_sync(method, path, payload)

    def _request_json_sync(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise_if_backend_offline("CoreMetricsClient request")
        encoded_payload = None
        if payload is not None:
            encoded_payload = json.dumps(payload).encode("utf-8")

        http_request = request.Request(
            self._build_url(path),
            data=encoded_payload,
            headers=self.config.build_headers(),
            method=method,
        )
        try:
            with open_no_redirect(  # nosec B310 - no-redirect opener, caller-configured endpoint
                http_request, timeout=self.config.request_timeout
            ) as response:
                status_code = getattr(response, "status", 200)
                body = read_response_text(response) if response else ""
                parsed = loads_json_depth_safe(body) if body else {}
                if status_code >= 400:
                    raise ClientError(
                        f"Core metrics request failed with status {status_code}",
                        status_code=status_code,
                        details={"body": body},
                    )
                return parsed
        except error.HTTPError as exc:
            try:
                body = (
                    read_response_text(exc, truncate=True, errors="replace")
                    if exc.fp
                    else ""
                )
            finally:
                exc.close()
            if exc.code in {401, 403}:
                raise AuthenticationError(
                    f"Core metrics request rejected with status {exc.code}"
                ) from exc
            raise ClientError(
                f"Core metrics request failed with status {exc.code}",
                status_code=exc.code,
                details={"body": body},
            ) from exc
        except error.URLError as exc:
            raise TraigentConnectionError(
                f"Failed to connect to core metrics backend at {self.config.backend_origin}"
            ) from exc

    def _request_text_sync(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[str, dict[str, str]]:
        raise_if_backend_offline("CoreMetricsClient request")
        encoded_payload = None
        if payload is not None:
            encoded_payload = json.dumps(payload).encode("utf-8")

        http_request = request.Request(
            self._build_url(path),
            data=encoded_payload,
            headers=self.config.build_headers(),
            method=method,
        )
        try:
            with open_no_redirect(  # nosec B310 - no-redirect opener, caller-configured endpoint
                http_request, timeout=self.config.request_timeout
            ) as response:
                status_code = getattr(response, "status", 200)
                body = read_response_text(response) if response else ""
                headers = dict(getattr(response, "headers", {}) or {})
                if status_code >= 400:
                    raise ClientError(
                        f"Core metrics request failed with status {status_code}",
                        status_code=status_code,
                        details={"body": body},
                    )
                return body, headers
        except error.HTTPError as exc:
            try:
                body = (
                    read_response_text(exc, truncate=True, errors="replace")
                    if exc.fp
                    else ""
                )
            finally:
                exc.close()
            if exc.code in {401, 403}:
                raise AuthenticationError(
                    f"Core metrics request rejected with status {exc.code}"
                ) from exc
            raise ClientError(
                f"Core metrics request failed with status {exc.code}",
                status_code=exc.code,
                details={"body": body},
            ) from exc
        except error.URLError as exc:
            raise TraigentConnectionError(
                f"Failed to connect to core metrics backend at {self.config.backend_origin}"
            ) from exc

    def _project_analytics_path(self, suffix: str) -> str:
        project_id = self.config.project_id
        if not project_id:
            raise ProjectRequiredError(
                "A project id is required for project analytics; set "
                "CoreMetricsConfig.project_id or the project environment variable"
            )
        return f"/api/v1/projects/{quote(project_id, safe='')}/analytics/{suffix}"

    def _project_scoped_path(self, suffix: str) -> str:
        project_id = self.config.project_id
        if not project_id:
            raise ProjectRequiredError(
                "A project id is required for this request; set "
                "CoreMetricsConfig.project_id or the project environment variable"
            )
        return f"/api/v1beta/projects/{quote(project_id, safe='')}{suffix}"

    def _build_url(self, path: str) -> str:
        return f"{self.config.backend_origin}{path}"

    @staticmethod
    def _unwrap_data(payload: dict[str, Any], label: str) -> dict[str, Any]:
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ClientError(f"Unexpected response structure for {label}")
        return data

    @staticmethod
    def _build_query_path(path: str, **params: Any) -> str:
        serialized = urlencode(
            {
                key: value
                for key, value in params.items()
                if value is not None and value != ""
            }
        )
        return f"{path}?{serialized}" if serialized else path

    @staticmethod
    def _parse_filename(content_disposition: str | None) -> str:
        if not content_disposition:
            return DEFAULT_EXPORT_FILENAME
        if "filename*=UTF-8''" in content_disposition:
            return unquote(
                content_disposition.split("filename*=UTF-8''", 1)[1].split(";", 1)[0]
            )
        if "filename=" in content_disposition:
            return content_disposition.split("filename=", 1)[1].strip().strip('"')
        return DEFAULT_EXPORT_FILENAME
