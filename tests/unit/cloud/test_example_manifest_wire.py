"""The row report on the wire: never at the expense of the results."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from traigent.cloud.sync_manager import SyncManager
from traigent.cloud.trial_operations import _MAX_RESULTS_BODY_BYTES, TrialOperations
from traigent.utils.example_manifest import closed_example_manifest
from traigent.utils.optimization_only_egress import (
    MetadataContractViolation,
    project_results_payload,
)

pytestmark = pytest.mark.backend_online


def _manifest(rows: int = 2, example_id: str = "example_{}") -> dict[str, Any]:
    return {
        "dataset_row_count": rows,
        "split": "undeclared",
        "complete": True,
        "entries": [
            {"row": i, "status": "measured", "example_id": example_id.format(i)}
            for i in range(rows)
        ],
    }


async def _submit(
    statuses: list[int], *, manifest: Any, metrics=None, config=None
) -> tuple[Any, list[dict[str, Any]]]:
    client = Mock()
    client.backend_config = Mock()
    client.backend_config.api_base_url = "https://api.example.com/api/v1"
    client.auth_manager = AsyncMock()
    client.auth_manager.augment_headers = AsyncMock(return_value={})
    client._map_to_backend_status = Mock(return_value="COMPLETED")
    client._sanitize_error_message = Mock(return_value="")

    ops = TrialOperations(client)
    ops._handle_trial_success_response = AsyncMock(return_value=True)
    bodies: list[dict[str, Any]] = []

    def post(url, *, json, **kwargs):
        bodies.append(dict(json))
        response = Mock(status=statuses[len(bodies) - 1], headers={})
        response.text = AsyncMock(return_value="refused")
        context = AsyncMock()
        context.__aenter__ = AsyncMock(return_value=response)
        context.__aexit__ = AsyncMock(return_value=False)
        return context

    session = AsyncMock()
    session.post = post
    with (
        patch("traigent.cloud.trial_operations.is_backend_offline", return_value=False),
        patch("traigent.cloud.trial_operations.AIOHTTP_AVAILABLE", True),
        patch("traigent.cloud.trial_operations.aiohttp") as aio,
    ):
        client._ensure_session = AsyncMock(return_value=session)
        aio.ClientTimeout = Mock()
        result = await ops.submit_trial_result_via_session(
            session_id="s1",
            trial_id="t1",
            config=config or {"x": "a"},
            metrics=metrics or {"accuracy": 0.9},
            status="completed",
            example_manifest=manifest,
        )
    return result, bodies


@pytest.mark.asyncio
async def test_report_is_a_top_level_field_of_the_results_body():
    result, [body] = await _submit([201], manifest=_manifest())
    assert result is True
    assert body["example_manifest"] == _manifest()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 413, 422])
async def test_a_refusal_is_a_failure_and_nothing_is_resent(status):
    result, bodies = await _submit([status, 201], manifest=_manifest())
    assert result is not True
    assert not result
    assert len(bodies) == 1
    assert "example_manifest" in bodies[0]


@pytest.mark.asyncio
async def test_report_outside_the_closed_shape_is_not_sent():
    bad = _manifest()
    bad["entries"][0]["error"] = "free text"
    result, [body] = await _submit([201], manifest=bad)
    assert result is True
    assert "example_manifest" not in body


@pytest.mark.asyncio
async def test_report_never_costs_a_measure_when_the_body_is_full():
    measures = [
        {"example_id": f"example_{i}", "metrics": {"accuracy": 0.9}, "pad": "x" * 990}
        for i in range(1000)
    ]
    metrics = {"accuracy": 0.9, "measures": measures}
    with patch("traigent.cloud.trial_operations.validate_configuration_run_submission"):
        _, [without] = await _submit([201], manifest=None, metrics=metrics)
        _, [with_report] = await _submit(
            [201], manifest=_manifest(1000), metrics=metrics
        )
    assert with_report["measures"] == without["measures"]
    assert len(json.dumps(with_report).encode()) <= _MAX_RESULTS_BODY_BYTES


def test_restricted_workspace_projection_accepts_only_the_closed_report():
    payload = {"trial_id": "t1", "example_manifest": _manifest()}
    assert project_results_payload(payload)["example_manifest"] == _manifest()
    payload["example_manifest"] = {**_manifest(), "note": "text"}
    with pytest.raises(MetadataContractViolation):
        project_results_payload(payload)


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"split": "holdout"},
        {
            "entries": [
                {"row": 0, "status": "measured", "example_id": "example_0"},
                {"row": 1, "status": "measured", "example_id": "example_0"},
            ]
        },
    ],
)
def test_the_closed_shape_refuses_test_splits_and_repeated_ids(change):
    assert closed_example_manifest(_manifest()) == _manifest()
    assert closed_example_manifest({**_manifest(), **change}) is None


def test_sync_reports_the_same_ids_as_its_measures():
    manager = SyncManager.__new__(SyncManager)
    metadata = {
        "measures": [
            {"example_id": "ex_0123abcd_0", "metrics": {"score": 1.0}},
            {"example_id": "ex_4567abcd_1", "metrics": {"score": 0.0}},
        ],
        "example_manifest": _manifest(example_id="ex_0123abcd_{}"),
    }
    trial = {
        "trial_id": "t1",
        "experiment_parameters": {"x": "a"},
        "metadata": metadata,
    }
    manager._convert_trials_to_results = lambda trials: trials
    [run] = manager._convert_trials_to_configuration_runs([trial])
    body = SyncManager._build_sync_result_payload("bt", {"x": "a"}, run)
    assert [e["example_id"] for e in body["example_manifest"]["entries"]] == [
        m["example_id"] for m in body["measures"]
    ]


@pytest.mark.parametrize("status", [400, 413, 422])
def test_sync_sends_a_refused_result_once_and_reports_it(status):
    manager = SyncManager.__new__(SyncManager)
    manager.base_url = "https://api.example.com/api/v1"
    manager._request_timeout = 1
    manager._project_request_kwargs = lambda: {}
    manager._optimization_only_policy = lambda: False
    manager._raise_if_backend_egress_disabled = lambda action: None
    manager.api_key = "k"
    sent: list[dict[str, Any]] = []

    def post(url, *, json, **kwargs):
        sent.append(json)
        return Mock(status_code=status, text="refused", headers={})

    manager._post_no_redirect = post
    prepare = staticmethod(lambda *args: ({"x": "a"}, "t"))
    run = {"measures": {}, "status": "COMPLETED", "example_manifest": _manifest()}
    with patch.object(SyncManager, "_prepare_sync_trial", prepare):
        outcome = manager._sync_session_results("s", [run])
    assert len(sent) == 1
    assert "example_manifest" in sent[0]
    assert outcome["success"] is False and outcome["synced"] == 0
    assert len(outcome["errors"]) == 1
