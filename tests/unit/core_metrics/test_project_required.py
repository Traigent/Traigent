"""Core metrics analytics calls need a project and send nothing without one."""

from __future__ import annotations

from unittest import mock

import pytest

from traigent.core_metrics.client import CoreMetricsClient
from traigent.core_metrics.config import CoreMetricsConfig
from traigent.utils.exceptions import ProjectRequiredError

ORIGIN = "https://metrics.example.com"

CALLS = {
    "run_volume": lambda c: c.get_run_volume_trend(),
    "measure_distribution": lambda c: c.get_measure_distribution("accuracy"),
    "manifest": lambda c: c.export_fine_tuning_manifest(),
    "list_export_jobs": lambda c: c.list_export_jobs(),
    "get_export_job": lambda c: c.get_export_job("job_1"),
}


@pytest.fixture(autouse=True)
def _no_env_project(monkeypatch):
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


@pytest.mark.parametrize("blank", [None, "", "   "])
@pytest.mark.parametrize("name", sorted(CALLS))
def test_missing_or_blank_project_raises_and_sends_nothing(name, blank):
    sender = mock.MagicMock()
    client = CoreMetricsClient(
        config=CoreMetricsConfig(backend_origin=ORIGIN, project_id=blank),
        request_sender=sender,
    )
    with pytest.raises(ProjectRequiredError):
        CALLS[name](client)
    sender.assert_not_called()


@pytest.mark.parametrize("name", sorted(CALLS))
def test_missing_project_does_not_reach_the_http_layer(name):
    client = CoreMetricsClient(
        config=CoreMetricsConfig(backend_origin=ORIGIN, project_id=None)
    )
    with mock.patch("traigent.core_metrics.client.open_no_redirect") as opener:
        with pytest.raises(ProjectRequiredError):
            CALLS[name](client)
    opener.assert_not_called()


def test_explicit_blank_project_does_not_fall_back_to_environment(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    sender = mock.MagicMock()
    client = CoreMetricsClient(
        config=CoreMetricsConfig(backend_origin=ORIGIN, project_id=""),
        request_sender=sender,
    )
    with pytest.raises(ProjectRequiredError):
        client.get_run_volume_trend()
    sender.assert_not_called()


def test_explicit_project_wins_over_environment(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj_env")
    assert CoreMetricsConfig(
        backend_origin=ORIGIN, project_id="proj_cfg"
    ).project_id == ("proj_cfg")
    assert CoreMetricsConfig(backend_origin=ORIGIN).project_id == "proj_env"
