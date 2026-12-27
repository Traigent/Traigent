"""Previewing an example from a trace needs a project."""

from __future__ import annotations

from unittest import mock

import pytest

from traigent.evaluation.client import EvaluationClient
from traigent.evaluation.config import EvaluationConfig
from traigent.utils.exceptions import ProjectRequiredError


@pytest.fixture(autouse=True)
def _no_env_project(monkeypatch):
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_missing_or_blank_project_raises_and_sends_nothing(blank):
    sender = mock.MagicMock()
    client = EvaluationClient(
        EvaluationConfig(backend_origin="https://eval.example.com", project_id=blank),
        request_sender=sender,
    )
    with pytest.raises(ProjectRequiredError):
        client.preview_evaluation_dataset_example_from_trace(
            "trace_1", evaluation_dataset_id="ds_1"
        )
    sender.assert_not_called()
