"""Sync-friendly evaluation operations client."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from typing import Any, Literal, cast, overload
from urllib import error, request
from urllib.parse import quote, urlencode

from traigent.cloud.key_project import (
    PROJECT_REQUIRED_MESSAGE,
    require_key_project,
)
from traigent.cloud.url_security import open_no_redirect
from traigent.config.project import require_project_id
from traigent.evaluation.config import EvaluationConfig
from traigent.evaluation.dtos import (
    AnnotationQueueDTO,
    AnnotationQueueItemCompleteResultDTO,
    AnnotationQueueItemCreateResultDTO,
    AnnotationQueueItemDTO,
    AnnotationQueueItemListResponse,
    AnnotationQueueItemStatus,
    AnnotationQueueListResponse,
    AnnotationQueueStatus,
    BackfillResultDTO,
    EvaluationDatasetExampleCandidateDTO,
    EvaluationDatasetExampleFromTraceDTO,
    EvaluationTargetRefDTO,
    EvaluationTargetType,
    EvaluatorDefinitionDTO,
    EvaluatorListResponse,
    EvaluatorRunDTO,
    EvaluatorRunListResponse,
    EvaluatorRunStatus,
    JudgeConfigDTO,
    ScoreRecordDTO,
    ScoreRecordListResponse,
    TypedMeasureDTO,
)
from traigent.evaluation.target_filters import (
    TargetFilters,
    validate_target_filters,
)
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.bounded_read import loads_json_depth_safe, read_response_text
from traigent.utils.env_config import (
    is_backend_offline,
    is_mock_llm,
    raise_if_backend_offline,
)
from traigent.utils.exceptions import (
    AuthenticationError,
    ClientError,
    ProjectRequiredError,
    TraigentConnectionError,
)
from traigent.utils.pagination import iter_pages
from traigent.utils.url_segments import quote_path_segment
from traigent.utils.wire_text import filter_wire_metadata

_PROJECT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
# Measure, evaluator-definition and score writes, and single-evaluator reads, are
# served under v1; list, run, queue and trace calls are served under v1beta.
_V1 = "/api/v1"
_V1BETA = "/api/v1beta"


class EvaluationClient:
    """Client for typed measures, evaluator definitions, runs, and scores.

    The client is intentionally lightweight and does not coordinate mutable state
    across threads. Treat instances as thread-local or create separate clients
    per worker when using the SDK from multi-threaded code.
    """

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        *,
        request_sender=None,
    ) -> None:
        self.config = config or EvaluationConfig()
        self._request_sender_override = request_sender

    def list_evaluators(
        self,
        *,
        page: int = 1,
        per_page: int = 20,
        search: str | None = None,
        measure_id: str | None = None,
        target_type: EvaluationTargetType | str | None = None,
        is_active: bool | None = None,
    ) -> EvaluatorListResponse:
        if isinstance(target_type, str):
            target_type = EvaluationTargetType(target_type)
        path = self._build_query_path(
            "/evaluators",
            page=page,
            per_page=per_page,
            search=search,
            measure_id=measure_id,
            target_type=target_type.value if target_type else None,
            is_active=str(is_active).lower() if is_active is not None else None,
        )
        payload = self._request_json("GET", path)
        return EvaluatorListResponse.from_dict(
            self._unwrap_data(payload, "evaluator list")
        )

    def iter_evaluators(
        self,
        *,
        per_page: int = 100,
        search: str | None = None,
        measure_id: str | None = None,
        target_type: EvaluationTargetType | str | None = None,
        is_active: bool | None = None,
    ) -> Iterator[EvaluatorDefinitionDTO]:
        """Iterate over *all* evaluators across pages, fetching lazily.

        Equivalent to calling :meth:`list_evaluators` in a ``while has_next``
        loop, but without the boilerplate.  Filter arguments are forwarded
        unchanged on every page request.

        Parameters
        ----------
        per_page:
            Items per page.  Defaults to 100 to minimise round-trips.
        search, measure_id, target_type, is_active:
            Same filter semantics as :meth:`list_evaluators`.
        """
        yield from iter_pages(
            self.list_evaluators,
            per_page=per_page,
            search=search,
            measure_id=measure_id,
            target_type=target_type,
            is_active=is_active,
        )

    def get_evaluator(self, evaluator_id: str) -> EvaluatorDefinitionDTO:
        payload = self._request_json(
            "GET",
            f"/evaluators/{quote_path_segment(evaluator_id, field='evaluator_id')}",
            base=_V1,
        )
        return EvaluatorDefinitionDTO.from_dict(
            self._unwrap_data(payload, "evaluator detail")
        )

    def create_evaluator(
        self,
        *,
        name: str,
        measure_id: str,
        target_type: EvaluationTargetType | str,
        judge_config: JudgeConfigDTO | dict[str, Any],
        description: str | None = None,
        sampling_rate: float = 1.0,
        target_filters: TargetFilters | dict[str, Any] | None = None,
        is_active: bool = True,
    ) -> EvaluatorDefinitionDTO:
        if isinstance(target_type, str):
            target_type = EvaluationTargetType(target_type)
        if isinstance(judge_config, dict):
            judge_config = JudgeConfigDTO.from_dict(judge_config)
        validated_filters = validate_target_filters(target_filters)
        payload = self._request_json(
            "POST",
            "/evaluators",
            {
                "name": name,
                "description": description,
                "measure_id": measure_id,
                "target_type": target_type.value,
                "judge_config": judge_config.to_dict(),
                "sampling_rate": sampling_rate,
                "target_filters": validated_filters,
                "is_active": is_active,
            },
            base=_V1,
        )
        return EvaluatorDefinitionDTO.from_dict(
            self._unwrap_data(payload, "evaluator create")
        )

    def update_evaluator(
        self,
        evaluator_id: str,
        **fields: Any,
    ) -> EvaluatorDefinitionDTO:
        payload = dict(fields)
        if payload.get("target_filters") is not None:
            payload["target_filters"] = validate_target_filters(
                payload["target_filters"]
            )
        if "target_type" in payload and isinstance(
            payload["target_type"], EvaluationTargetType
        ):
            payload["target_type"] = payload["target_type"].value
        if "judge_config" in payload:
            judge_config = payload["judge_config"]
            if isinstance(judge_config, JudgeConfigDTO):
                payload["judge_config"] = judge_config.to_dict()
        response = self._request_json(
            "PATCH",
            f"/evaluators/{quote_path_segment(evaluator_id, field='evaluator_id')}",
            payload,
            base=_V1,
        )
        return EvaluatorDefinitionDTO.from_dict(
            self._unwrap_data(response, "evaluator update")
        )

    def execute_evaluator(
        self,
        evaluator_id: str,
        *,
        target: EvaluationTargetRefDTO | dict[str, Any],
        override_judge_config: JudgeConfigDTO | dict[str, Any] | None = None,
    ) -> EvaluatorRunDTO:
        if isinstance(target, dict):
            target = EvaluationTargetRefDTO.from_dict(target)
        payload = target.to_dict()
        if override_judge_config is not None:
            if isinstance(override_judge_config, dict):
                override_judge_config = JudgeConfigDTO.from_dict(override_judge_config)
            payload["override_judge_config"] = override_judge_config.to_dict()
        response = self._request_json(
            "POST",
            f"/evaluators/{quote_path_segment(evaluator_id, field='evaluator_id')}/execute",
            payload,
            base=_V1,
        )
        return EvaluatorRunDTO.from_dict(
            self._unwrap_data(response, "evaluator execute")
        )

    def backfill_evaluator(
        self,
        evaluator_id: str,
        *,
        target_type: EvaluationTargetType | str | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 25,
        skip_existing_scores: bool = True,
    ) -> BackfillResultDTO:
        if isinstance(target_type, str):
            target_type = EvaluationTargetType(target_type)
        payload: dict[str, Any] = {
            "filters": dict(filters or {}),
            "limit": limit,
            "skip_existing_scores": skip_existing_scores,
        }
        if target_type is not None:
            payload["target_type"] = target_type.value
        response = self._request_json(
            "POST",
            f"/evaluators/{quote_path_segment(evaluator_id, field='evaluator_id')}/backfill",
            payload,
            base=_V1,
        )
        return BackfillResultDTO.from_dict(
            self._unwrap_data(response, "evaluator backfill")
        )

    def list_evaluator_runs(
        self,
        *,
        page: int = 1,
        per_page: int = 20,
        evaluator_id: str | None = None,
        target_type: EvaluationTargetType | str | None = None,
        target_id: str | None = None,
        status: EvaluatorRunStatus | str | None = None,
    ) -> EvaluatorRunListResponse:
        if isinstance(target_type, str):
            target_type = EvaluationTargetType(target_type)
        if isinstance(status, str):
            status = EvaluatorRunStatus(status)
        path = self._build_query_path(
            "/evaluator-runs",
            page=page,
            per_page=per_page,
            evaluator_id=evaluator_id,
            target_type=target_type.value if target_type else None,
            target_id=target_id,
            status=status.value if status else None,
        )
        payload = self._request_json("GET", path)
        return EvaluatorRunListResponse.from_dict(
            self._unwrap_data(payload, "evaluator run list")
        )

    def iter_evaluator_runs(
        self,
        *,
        per_page: int = 100,
        evaluator_id: str | None = None,
        target_type: EvaluationTargetType | str | None = None,
        target_id: str | None = None,
        status: EvaluatorRunStatus | str | None = None,
    ) -> Iterator[EvaluatorRunDTO]:
        """Iterate over *all* evaluator runs across pages, fetching lazily.

        Filter arguments are forwarded unchanged on every page request.

        Parameters
        ----------
        per_page:
            Items per page.  Defaults to 100 to minimise round-trips.
        evaluator_id, target_type, target_id, status:
            Same filter semantics as :meth:`list_evaluator_runs`.
        """
        yield from iter_pages(
            self.list_evaluator_runs,
            per_page=per_page,
            evaluator_id=evaluator_id,
            target_type=target_type,
            target_id=target_id,
            status=status,
        )

    def get_evaluator_run(self, run_id: str) -> EvaluatorRunDTO:
        payload = self._request_json(
            "GET", f"/evaluator-runs/{quote_path_segment(run_id, field='run_id')}"
        )
        return EvaluatorRunDTO.from_dict(
            self._unwrap_data(payload, "evaluator run detail")
        )

    def preview_evaluation_dataset_example_from_trace(
        self,
        trace_id: str,
        *,
        evaluation_dataset_id: str,
        input_text: str | None = None,
        expected_output: Any = None,
        corrected_expected_output: Any = None,
    ) -> EvaluationDatasetExampleCandidateDTO:
        if expected_output is not None and corrected_expected_output is not None:
            raise ValueError(
                "expected_output and corrected_expected_output are mutually exclusive"
            )
        payload: dict[str, Any] = {"evaluation_dataset_id": evaluation_dataset_id}
        if input_text is not None:
            payload["input_text"] = input_text
        if expected_output is not None:
            payload["expected_output"] = expected_output
        if corrected_expected_output is not None:
            payload["corrected_expected_output"] = corrected_expected_output
        require_project_id(
            self.config.project_id, purpose="Previewing an example from a trace"
        )
        response = self._request_json(
            "POST",
            "/observability/traces/"
            f"{quote_path_segment(trace_id, field='trace_id')}/evaluation-dataset-example-candidate",
            payload,
        )
        return EvaluationDatasetExampleCandidateDTO.from_dict(
            self._unwrap_data(response, "evaluation dataset example candidate")
        )

    def create_evaluation_dataset_example_from_trace(
        self,
        evaluation_dataset_id: str,
        *,
        source_trace_id: str,
        input_text: str | None = None,
        expected_output: Any = None,
        corrected_expected_output: Any = None,
    ) -> EvaluationDatasetExampleFromTraceDTO:
        if expected_output is not None and corrected_expected_output is not None:
            raise ValueError(
                "expected_output and corrected_expected_output are mutually exclusive"
            )
        payload: dict[str, Any] = {"source_trace_id": source_trace_id}
        if input_text is not None:
            payload["input_text"] = input_text
        if expected_output is not None:
            payload["expected_output"] = expected_output
        if corrected_expected_output is not None:
            payload["corrected_expected_output"] = corrected_expected_output
        project_id = self.config.project_id
        if not project_id:
            raise ClientError(
                "A project id is required to create an example from a trace; set "
                "EvaluationConfig.project_id or the project environment variable"
            )
        response = self._request_json(
            "POST",
            "/evaluation-datasets/"
            f"{quote_path_segment(evaluation_dataset_id, field='evaluation_dataset_id')}/examples",
            payload,
        )
        return EvaluationDatasetExampleFromTraceDTO.from_dict(
            self._unwrap_data(response, "evaluation dataset example from trace")
        )

    def retry_evaluator_run(
        self,
        run_id: str,
        *,
        override_judge_config: JudgeConfigDTO | dict[str, Any] | None = None,
    ) -> EvaluatorRunDTO:
        payload: dict[str, Any] = {}
        if override_judge_config is not None:
            if isinstance(override_judge_config, dict):
                override_judge_config = JudgeConfigDTO.from_dict(override_judge_config)
            payload["override_judge_config"] = override_judge_config.to_dict()
        response = self._request_json(
            "POST",
            f"/evaluator-runs/{quote_path_segment(run_id, field='run_id')}/retry",
            payload,
        )
        return EvaluatorRunDTO.from_dict(
            self._unwrap_data(response, "evaluator run retry")
        )

    def wait_for_evaluator_run(
        self,
        run_id: str,
        *,
        max_attempts: int = 60,
        interval_seconds: float = 2.0,
    ) -> EvaluatorRunDTO:
        for attempt in range(max_attempts):
            run = self.get_evaluator_run(run_id)
            if run.status in {EvaluatorRunStatus.COMPLETED, EvaluatorRunStatus.FAILED}:
                return run
            if attempt < max_attempts - 1:
                time.sleep(interval_seconds)
        raise ClientError(f"Timed out waiting for evaluator run '{run_id}' to complete")

    def create_score(
        self,
        *,
        measure_id: str,
        target: EvaluationTargetRefDTO | dict[str, Any],
        numeric_value: float | None = None,
        categorical_value: str | None = None,
        boolean_value: bool | None = None,
        comment: str | None = None,
        correction_output: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> ScoreRecordDTO:
        if isinstance(target, dict):
            target = EvaluationTargetRefDTO.from_dict(target)
        payload = {
            "measure_id": measure_id,
            **target.to_dict(),
            "numeric_value": numeric_value,
            "categorical_value": categorical_value,
            "boolean_value": boolean_value,
            "comment": comment,
            "correction_output": correction_output,
            "metadata": filter_wire_metadata(metadata),
        }
        response = self._request_json("POST", "/scores", payload, base=_V1)
        return ScoreRecordDTO.from_dict(self._unwrap_data(response, "score create"))

    def list_scores(
        self,
        *,
        target: EvaluationTargetRefDTO | dict[str, Any],
        measure_id: str | None = None,
        page: int = 1,
        per_page: int = 20,
    ) -> ScoreRecordListResponse:
        if isinstance(target, dict):
            target = EvaluationTargetRefDTO.from_dict(target)
        path = self._build_query_path(
            "/scores",
            page=page,
            per_page=per_page,
            measure_id=measure_id,
            target_type=target.target_type.value,
            target_id=target.target_id,
        )
        payload = self._request_json("GET", path)
        return ScoreRecordListResponse.from_dict(
            self._unwrap_data(payload, "score list")
        )

    def iter_scores(
        self,
        *,
        target: EvaluationTargetRefDTO | dict[str, Any],
        measure_id: str | None = None,
        per_page: int = 100,
    ) -> Iterator[ScoreRecordDTO]:
        """Iterate over *all* score records for *target* across pages.

        Filter arguments are forwarded unchanged on every page request.

        Parameters
        ----------
        target:
            The evaluation target to fetch scores for (required).
        measure_id:
            Optional measure filter.
        per_page:
            Items per page.  Defaults to 100 to minimise round-trips.
        """
        yield from iter_pages(
            self.list_scores,
            per_page=per_page,
            target=target,
            measure_id=measure_id,
        )

    def list_annotation_queues(
        self,
        *,
        page: int = 1,
        per_page: int = 20,
        search: str | None = None,
        target_type: EvaluationTargetType | str | None = None,
        status: AnnotationQueueStatus | str | None = None,
    ) -> AnnotationQueueListResponse:
        if isinstance(target_type, str):
            target_type = EvaluationTargetType(target_type)
        if isinstance(status, str):
            status = AnnotationQueueStatus(status)
        path = self._build_query_path(
            self._project_path("/annotation-queues"),
            page=page,
            per_page=per_page,
            search=search,
            target_type=target_type.value if target_type else None,
            status=status.value if status else None,
        )
        payload = self._request_queue_json("GET", path)
        return AnnotationQueueListResponse.from_dict(
            self._unwrap_data(payload, "annotation queue list")
        )

    def iter_annotation_queues(
        self,
        *,
        per_page: int = 100,
        search: str | None = None,
        target_type: EvaluationTargetType | str | None = None,
        status: AnnotationQueueStatus | str | None = None,
    ) -> Iterator[AnnotationQueueDTO]:
        """Iterate over *all* annotation queues across pages, fetching lazily.

        Filter arguments are forwarded unchanged on every page request.

        Parameters
        ----------
        per_page:
            Items per page.  Defaults to 100 to minimise round-trips.
        search, target_type, status:
            Same filter semantics as :meth:`list_annotation_queues`.
        """
        yield from iter_pages(
            self.list_annotation_queues,
            per_page=per_page,
            search=search,
            target_type=target_type,
            status=status,
        )

    def get_annotation_queue(self, queue_id: str) -> AnnotationQueueDTO:
        payload = self._request_queue_json(
            "GET",
            self._project_path(
                f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}"
            ),
        )
        return AnnotationQueueDTO.from_dict(
            self._unwrap_data(payload, "annotation queue detail")
        )

    def create_annotation_queue(
        self,
        *,
        name: str,
        target_type: EvaluationTargetType | str,
        measure_ids: list[str],
        description: str | None = None,
        status: AnnotationQueueStatus | str = AnnotationQueueStatus.ACTIVE,
    ) -> AnnotationQueueDTO:
        if isinstance(target_type, str):
            target_type = EvaluationTargetType(target_type)
        if isinstance(status, str):
            status = AnnotationQueueStatus(status)
        payload = self._request_queue_json(
            "POST",
            self._project_path("/annotation-queues"),
            {
                "name": name,
                "description": description,
                "target_type": target_type.value,
                "measure_ids": list(measure_ids),
                "status": status.value,
            },
        )
        return AnnotationQueueDTO.from_dict(
            self._unwrap_data(payload, "annotation queue create")
        )

    def update_annotation_queue(
        self, queue_id: str, **fields: Any
    ) -> AnnotationQueueDTO:
        payload = dict(fields)
        if "status" in payload and isinstance(payload["status"], AnnotationQueueStatus):
            payload["status"] = payload["status"].value
        response = self._request_queue_json(
            "PATCH",
            self._project_path(
                f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}"
            ),
            payload,
        )
        return AnnotationQueueDTO.from_dict(
            self._unwrap_data(response, "annotation queue update")
        )

    def add_annotation_queue_items(
        self,
        queue_id: str,
        *,
        targets: list[EvaluationTargetRefDTO | dict[str, Any]],
        assigned_user_id: str | None = None,
    ) -> AnnotationQueueItemCreateResultDTO:
        normalized_targets = [
            (
                item.to_dict()
                if isinstance(item, EvaluationTargetRefDTO)
                else EvaluationTargetRefDTO.from_dict(item).to_dict()
            )
            for item in targets
        ]
        return AnnotationQueueItemCreateResultDTO.from_dict(
            self._unwrap_data(
                self._request_queue_json(
                    "POST",
                    self._project_path(
                        f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}/items"
                    ),
                    {
                        "targets": normalized_targets,
                        "assigned_user_id": assigned_user_id,
                    },
                ),
                "annotation queue item create",
            )
        )

    def list_annotation_queue_items(
        self,
        queue_id: str,
        *,
        page: int = 1,
        per_page: int = 20,
        status: AnnotationQueueItemStatus | str | None = None,
        assigned_user_id: str | None = None,
        target_id: str | None = None,
    ) -> AnnotationQueueItemListResponse:
        if isinstance(status, str):
            status = AnnotationQueueItemStatus(status)
        path = self._build_query_path(
            self._project_path(
                f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}/items"
            ),
            page=page,
            per_page=per_page,
            status=status.value if status else None,
            assigned_user_id=assigned_user_id,
            target_id=target_id,
        )
        payload = self._request_queue_json("GET", path)
        return AnnotationQueueItemListResponse.from_dict(
            self._unwrap_data(payload, "annotation queue item list")
        )

    def iter_annotation_queue_items(
        self,
        queue_id: str,
        *,
        per_page: int = 100,
        status: AnnotationQueueItemStatus | str | None = None,
        assigned_user_id: str | None = None,
        target_id: str | None = None,
    ) -> Iterator[AnnotationQueueItemDTO]:
        """Iterate over *all* items in an annotation queue across pages.

        Filter arguments are forwarded unchanged on every page request.

        Parameters
        ----------
        queue_id:
            The annotation queue to iterate over.
        per_page:
            Items per page.  Defaults to 100 to minimise round-trips.
        status, assigned_user_id, target_id:
            Same filter semantics as :meth:`list_annotation_queue_items`.
        """
        yield from iter_pages(
            self.list_annotation_queue_items,
            queue_id,
            per_page=per_page,
            status=status,
            assigned_user_id=assigned_user_id,
            target_id=target_id,
        )

    def get_next_annotation_queue_item(
        self,
        queue_id: str,
        *,
        assigned_user_id: str | None = None,
    ) -> AnnotationQueueItemDTO | None:
        path = self._build_query_path(
            self._project_path(
                f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}/next"
            ),
            assigned_user_id=assigned_user_id,
        )
        payload = self._request_queue_json("GET", path)
        data = self._unwrap_data(payload, "annotation queue next item", allow_none=True)
        if data is None:
            return None
        return AnnotationQueueItemDTO.from_dict(data)

    def update_annotation_queue_item(
        self, queue_id: str, item_id: str, **fields: Any
    ) -> AnnotationQueueItemDTO:
        payload = dict(fields)
        if "status" in payload and isinstance(
            payload["status"], AnnotationQueueItemStatus
        ):
            payload["status"] = payload["status"].value
        response = self._request_queue_json(
            "PATCH",
            self._project_path(
                f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}"
                f"/items/{quote_path_segment(item_id, field='item_id')}"
            ),
            payload,
        )
        return AnnotationQueueItemDTO.from_dict(
            self._unwrap_data(response, "annotation queue item update")
        )

    def complete_annotation_queue_item(
        self,
        queue_id: str,
        item_id: str,
        *,
        scores: list[dict[str, Any]],
        note: str | None = None,
    ) -> AnnotationQueueItemCompleteResultDTO:
        response = self._request_queue_json(
            "POST",
            self._project_path(
                f"/annotation-queues/{quote_path_segment(queue_id, field='queue_id')}"
                f"/items/{quote_path_segment(item_id, field='item_id')}/complete"
            ),
            {
                "scores": scores,
                "note": note,
            },
        )
        return AnnotationQueueItemCompleteResultDTO.from_dict(
            self._unwrap_data(response, "annotation queue completion")
        )

    def create_typed_measure(
        self,
        measure_data: dict[str, Any],
    ) -> TypedMeasureDTO:
        return TypedMeasureDTO.from_dict(
            self._request_measure_json("POST", "", measure_data)
        )

    def update_typed_measure(
        self,
        measure_id: str,
        measure_data: dict[str, Any],
    ) -> TypedMeasureDTO:
        return TypedMeasureDTO.from_dict(
            self._request_measure_json(
                "PUT",
                f"/{quote_path_segment(measure_id, field='measure_id')}",
                measure_data,
            )
        )

    def judge_config_from_benchmark_payload(
        self,
        payload: dict[str, Any] | None,
    ) -> JudgeConfigDTO | None:
        return JudgeConfigDTO.from_benchmark_payload(payload)

    def judge_config_to_benchmark_payload(
        self,
        judge_config: JudgeConfigDTO | dict[str, Any],
    ) -> dict[str, Any]:
        if isinstance(judge_config, dict):
            judge_config = JudgeConfigDTO.from_dict(judge_config)
        return judge_config.to_benchmark_payload()

    def _key_project_id(self) -> str:
        """The project of the API key, for a typed measure with none configured.

        Raises before any measure request when there is none. Nothing is asked in
        offline, mock or optimization-only mode, or with a custom request sender.
        """
        headers = self.config.build_headers()
        origin = self.config.backend_origin
        if (
            self._request_sender_override is not None
            or is_backend_offline()
            or is_mock_llm()
            or oo_egress.is_active(
                oo_egress.Policy(None, oo_egress.credential_scope(origin, headers))
            )
        ):
            raise ProjectRequiredError(  # no-echo-ok: fixed constant
                PROJECT_REQUIRED_MESSAGE
            )
        return require_key_project(origin, headers, self._open_request)

    def _open_request(self, http_request: request.Request) -> Any:
        return open_no_redirect(  # nosec B310 - no-redirect opener, configured origin
            http_request, timeout=self.config.request_timeout
        )

    def _project_path(
        self, path: str, project_id: str | None = None, *, base: str = _V1BETA
    ) -> str:
        """Return the project address of an evaluation-API path.

        Every evaluator, score, measure and annotation-queue request goes through
        this builder. The project is ``config.project_id`` (a typed measure may
        pass the project of the API key). A missing project raises
        ``ProjectRequiredError`` and a non-identifier one ``ValueError``, both
        before any request is built, so nothing is sent.
        """
        project_id = require_project_id(
            self.config.project_id if project_id is None else project_id,
            purpose="Evaluation and score requests",
        )
        if not _PROJECT_ID_RE.fullmatch(project_id):
            raise ValueError(
                "This request needs a project id of 1 to 128 letters, digits, "
                "'_' or '-', starting with a letter or digit: set "
                "EvaluationConfig.project_id or the project environment variable."
            )
        return f"{base}/projects/{quote(project_id, safe='')}{path}"

    def _request_queue_json(
        self,
        method: str,
        full_path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a request to an already complete project address."""
        if self._request_sender_override is not None:
            return cast(
                dict[str, Any],
                self._request_sender_override(method, full_path, payload),
            )
        return self._request_json_sync(method, full_path, payload)

    def _request_measure_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        project_id = self.config.project_id
        if project_id is None:
            project_id = self._key_project_id()
        full_path = self._project_path(f"/measures{path}", project_id, base=_V1)
        if self._request_sender_override is not None:
            return cast(
                dict[str, Any],
                self._request_sender_override(method, full_path, payload),
            )
        return self._request_json_sync(method, full_path, payload)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        base: str = _V1BETA,
    ) -> dict[str, Any]:
        full_path = self._project_path(path, base=base)
        if self._request_sender_override is not None:
            return cast(
                dict[str, Any],
                self._request_sender_override(method, full_path, payload),
            )
        return self._request_json_sync(method, full_path, payload)

    def _request_json_sync(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise_if_backend_offline("EvaluationClient request")
        encoded_payload = None
        if payload is not None:
            encoded_payload = json.dumps(payload).encode("utf-8")

        # build_headers() returns a fresh dict per call -- a safe per-request
        # site to inject the active W3C trace context so the evaluation API
        # continues the same Tempo trace as the backend. No-op (byte-identical
        # headers) when no span is active or the tracing extra is absent.
        from traigent.cloud.auth import _inject_trace_context

        headers = self.config.build_headers()
        _inject_trace_context(headers)
        http_request = request.Request(
            f"{self.config.backend_origin}{path}",
            data=encoded_payload,
            headers=headers,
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
                        f"Evaluation request failed with status {status_code}",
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
                    f"Evaluation request rejected with status {exc.code}"
                ) from exc
            raise ClientError(
                f"Evaluation request failed with status {exc.code}",
                status_code=exc.code,
                details={"body": body},
            ) from exc
        except error.URLError as exc:
            raise TraigentConnectionError(
                f"Failed to connect to evaluation backend at {self.config.backend_origin}"
            ) from exc

    @overload
    def _unwrap_data(
        self,
        payload: dict[str, Any],
        label: str,
        *,
        allow_none: Literal[False] = False,
    ) -> dict[str, Any]: ...

    @overload
    def _unwrap_data(
        self,
        payload: dict[str, Any],
        label: str,
        *,
        allow_none: Literal[True],
    ) -> dict[str, Any] | None: ...

    def _unwrap_data(
        self,
        payload: dict[str, Any],
        label: str,
        *,
        allow_none: bool = False,
    ) -> dict[str, Any] | None:
        data = payload.get("data")
        if data is None and allow_none:
            return None
        if not isinstance(data, dict):
            raise ClientError(f"Unexpected response structure for {label}")
        return data

    def _build_query_path(self, base_path: str, **params: Any) -> str:
        query = urlencode(
            {
                key: str(value)
                for key, value in params.items()
                if value is not None and value != ""
            }
        )
        return f"{base_path}?{query}" if query else base_path
