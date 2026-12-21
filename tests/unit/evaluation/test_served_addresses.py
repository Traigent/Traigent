"""Evaluator, run and score calls send the served project addresses.

Each call asserts the exact method and path it sends with a project set, and
that it raises ``ProjectRequiredError`` without one, sending nothing.
"""

from __future__ import annotations

import pytest

from traigent.evaluation.client import EvaluationClient
from traigent.evaluation.config import EvaluationConfig
from traigent.evaluation.dtos import EvaluationTargetType
from traigent.utils.exceptions import ProjectRequiredError

_JUDGE = {"instructions": "Judge quality", "model_id": "gpt-4.1-mini"}
_TARGET = {"target_type": "observability_trace", "target_id": "t1"}
_P = "/api/v1beta/projects/P1"


class _Stop(Exception):
    """Raised by the recording sender so no response needs to be parsed."""


CALLS = {
    "list_evaluators": (
        lambda c: c.list_evaluators(),
        "GET",
        f"{_P}/evaluators?page=1&per_page=20",
    ),
    "get_evaluator": (lambda c: c.get_evaluator("E1"), "GET", f"{_P}/evaluators/E1"),
    "create_evaluator": (
        lambda c: c.create_evaluator(
            name="n",
            measure_id="m",
            target_type=EvaluationTargetType.OBSERVABILITY_TRACE,
            judge_config=_JUDGE,
        ),
        "POST",
        f"{_P}/evaluators",
    ),
    "update_evaluator": (
        lambda c: c.update_evaluator("E1", description="d"),
        "PATCH",
        f"{_P}/evaluators/E1",
    ),
    "execute_evaluator": (
        lambda c: c.execute_evaluator("E1", target=_TARGET),
        "POST",
        f"{_P}/evaluators/E1/execute",
    ),
    "backfill_evaluator": (
        lambda c: c.backfill_evaluator("E1"),
        "POST",
        f"{_P}/evaluators/E1/backfill",
    ),
    "list_evaluator_runs": (
        lambda c: c.list_evaluator_runs(),
        "GET",
        f"{_P}/evaluator-runs?page=1&per_page=20",
    ),
    "get_evaluator_run": (
        lambda c: c.get_evaluator_run("R1"),
        "GET",
        f"{_P}/evaluator-runs/R1",
    ),
    "retry_evaluator_run": (
        lambda c: c.retry_evaluator_run("R1"),
        "POST",
        f"{_P}/evaluator-runs/R1/retry",
    ),
    "create_score": (
        lambda c: c.create_score(measure_id="m", target=_TARGET, numeric_value=1.0),
        "POST",
        f"{_P}/scores",
    ),
    "list_scores": (
        lambda c: c.list_scores(target=_TARGET),
        "GET",
        f"{_P}/scores?page=1&per_page=20&target_type=observability_trace&target_id=t1",
    ),
    "create_typed_measure": (
        lambda c: c.create_typed_measure({"label": "Q"}),
        "POST",
        f"{_P}/measures",
    ),
    "update_typed_measure": (
        lambda c: c.update_typed_measure("M1", {"label": "Q"}),
        "PUT",
        f"{_P}/measures/M1",
    ),
}


def _client(project_id, calls):
    def sender(method, path, payload):
        calls.append((method, path))
        raise _Stop

    return EvaluationClient(
        EvaluationConfig(
            backend_origin="https://eval.example.com", project_id=project_id
        ),
        request_sender=sender,
    )


@pytest.fixture(autouse=True)
def _no_env_project(monkeypatch):
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_call_sends_the_served_project_address(name):
    call, method, path = CALLS[name]
    calls: list[tuple[str, str]] = []
    with pytest.raises(_Stop):
        call(_client("P1", calls))
    assert calls == [(method, path)]


@pytest.mark.parametrize("blank", [None, "", "   "])
@pytest.mark.parametrize("name", sorted(CALLS))
def test_call_without_a_project_raises_and_sends_nothing(name, blank):
    call = CALLS[name][0]
    calls: list[tuple[str, str]] = []
    with pytest.raises(ProjectRequiredError):
        call(_client(blank, calls))
    assert calls == []
