"""What ``with_usage()`` hands to scorers, and which latency it records.

Scorers must receive exactly the value the agent passed to ``with_usage``
(Traigent#2870), and an agent-reported ``response_time_ms`` must be the
recorded latency instead of the SDK's own wall time.
"""

from __future__ import annotations

import asyncio
import math
import time
from types import SimpleNamespace

import pytest

import traigent
from traigent.api.decorators import EvaluationOptions
from traigent.api.types import ExampleResult
from traigent.config.context import trial_context
from traigent.core.trial_lifecycle import apply_surrogate_scoring
from traigent.evaluators.base import (
    Dataset,
    EvaluationExample,
    SimpleScoringEvaluator,
)
from traigent.evaluators.local import LocalEvaluator

VALUES = {
    "str": "a",
    "list": ["a", "b"],
    "dict": {"category": "billing"},
    "none": None,
    "dict_with_text": {"text": "x", "id": 1},
    "tuple": ("a", 1),
}


@pytest.fixture(params=list(VALUES), ids=list(VALUES))
def value(request):
    return VALUES[request.param]


def _wrapped(value, **usage):
    token = trial_context.set({"trial_id": "t"})
    try:
        return traigent.with_usage(value, total_cost=0.25, **usage)
    finally:
        trial_context.reset(token)


def _dataset(rows: int = 2) -> Dataset:
    return Dataset(
        [EvaluationExample({"q": str(i)}, "a") for i in range(rows)], name="d"
    )


def _same(seen, value, rows):
    assert seen, "the scorer was never called"
    assert len(seen) >= rows
    for got in seen:
        assert type(got) is type(value)
        assert got == value


@pytest.mark.parametrize("detailed", [True, False])
@pytest.mark.parametrize("is_async", [False, True])
def test_local_metric_function_receives_agent_value(value, detailed, is_async):
    seen: list = []
    llm: list = []

    def sync_scorer(output, expected_output=None, llm_metrics=None):
        seen.append(output)
        llm.append(llm_metrics)
        return 1.0

    async def async_scorer(output, expected_output=None, llm_metrics=None):
        return sync_scorer(output, expected_output, llm_metrics)

    evaluator = LocalEvaluator(
        ["accuracy"],
        detailed=detailed,
        metric_functions={"accuracy": async_scorer if is_async else sync_scorer},
    )

    def agent(q):
        return _wrapped(value, input_tokens=5, output_tokens=7)

    result = asyncio.run(evaluator.evaluate(agent, {}, _dataset()))

    _same(seen, value, 2)
    assert result.aggregated_metrics["accuracy"] == 1.0
    assert llm[-1]["total_cost"] == 0.25
    assert llm[-1]["total_tokens"] == 12


def test_live_progress_scorer_receives_agent_value(value):
    seen: list = []

    def scorer(output, expected_output=None):
        seen.append(output)
        return 1.0

    evaluator = LocalEvaluator(
        ["accuracy"], detailed=True, metric_functions={"accuracy": scorer}
    )
    asyncio.run(
        evaluator.evaluate(
            lambda q: _wrapped(value),
            {},
            _dataset(),
            progress_callback=lambda i, payload: None,
        )
    )
    # Two preview calls plus two final calls.
    _same(seen, value, 4)


@pytest.mark.parametrize("kind", ["scoring_function", "metric_functions"])
def test_simple_scoring_evaluator_scorers_receive_agent_value(value, kind):
    seen: list = []

    def scorer(output, expected=None):
        seen.append(output)
        return 1.0

    kwargs = (
        {"scoring_function": scorer}
        if kind == "scoring_function"
        else {"metric_functions": {"accuracy": scorer}}
    )
    evaluator = SimpleScoringEvaluator(metrics=["accuracy"], **kwargs)
    asyncio.run(
        evaluator.evaluate(
            lambda q: _wrapped(value),
            {},
            _dataset(),
            progress_callback=lambda i, payload: None,
        )
    )
    _same(seen, value, 2)


def test_registered_aggregate_metric_receives_agent_values(value):
    seen: list = []

    def aggregate(outputs, expected, errors, **context):
        seen.extend(outputs)
        return 1.0

    evaluator = LocalEvaluator(["mine"], detailed=True)
    evaluator.register_metric("mine", aggregate)
    asyncio.run(evaluator.evaluate(lambda q: _wrapped(value), {}, _dataset()))

    _same(seen, value, 2)


@pytest.mark.parametrize("is_async", [False, True])
def test_surrogate_scorer_receives_agent_value(value, is_async):
    seen: list = []

    def sync_surrogate(output, expected_output=None):
        seen.append(output)
        return 1.0

    async def async_surrogate(output, expected_output=None):
        return sync_surrogate(output)

    row = ExampleResult(
        example_id="e",
        input_data={},
        expected_output="a",
        actual_output=_wrapped(value),
        metrics={},
        execution_time=0.1,
        success=True,
    )
    evaluated = SimpleNamespace(
        example_results=[row], aggregated_metrics={}, metrics={}
    )
    asyncio.run(
        apply_surrogate_scoring(
            evaluated, async_surrogate if is_async else sync_surrogate, "t"
        )
    )

    _same(seen, value, 1)


@pytest.mark.parametrize(
    "plain",
    [{"text": "a"}, {"text": "a", "id": 1}, {"__traigent_meta__": {}, "id": 1}],
    ids=["text", "text_and_data", "meta_without_text"],
)
def test_plain_dict_answer_reaches_scorer_unchanged(plain):
    seen: list = []

    def scorer(output, expected_output=None):
        seen.append(output)
        return 1.0

    evaluator = LocalEvaluator(
        ["accuracy"], detailed=True, metric_functions={"accuracy": scorer}
    )
    asyncio.run(evaluator.evaluate(lambda q: plain, {}, _dataset()))

    _same(seen, plain, 2)


def test_wrapper_is_unwrapped_only_once():
    seen: list = []
    inner = _wrapped("a")

    def scorer(output, expected_output=None):
        seen.append(output)
        return 1.0

    evaluator = LocalEvaluator(
        ["accuracy"], detailed=True, metric_functions={"accuracy": scorer}
    )
    asyncio.run(evaluator.evaluate(lambda q: _wrapped(inner), {}, _dataset()))

    _same(seen, inner, 2)


def _optimize(agent_body, **evaluation):
    @traigent.optimize(
        agent_name="with_usage_e2e",
        objectives=["accuracy", "latency"],
        algorithm="grid",
        offline=True,
        configuration_space={"m": ["a"]},
        evaluation=EvaluationOptions(
            eval_dataset=[{"input": {"q": str(i)}, "output": "a"} for i in range(3)],
            dataset_id="d",
            **evaluation,
        ),
    )
    def agent(q):
        return agent_body()

    return agent.optimize_sync(max_trials=1)


def test_optimize_offline_scorer_and_reported_latency():
    seen: list = []

    def accuracy(output, expected_output=None, **kwargs):
        seen.append(output)
        return float(output == expected_output)

    result = _optimize(
        lambda: traigent.with_usage(
            "a",
            total_cost=0.0,
            input_tokens=5,
            output_tokens=5,
            response_time_ms=1109,
        ),
        metric_functions={"accuracy": accuracy},
    )
    trial = result.trials[0]

    assert set(seen) == {"a"}
    assert trial.metrics["accuracy"] == 1.0
    assert trial.metrics["response_time_ms"] == pytest.approx(1109)
    assert trial.metrics["latency"] == pytest.approx(1109)
    assert trial.metrics["execution_time_ms"] < 1000
    for row in trial.metadata["example_results"]:
        assert row["metrics"]["response_time_ms"] == pytest.approx(1109)
        assert row["execution_time"] < 1.0
    for measure in trial.metadata.get("measures", []):
        assert measure["metrics"]["response_time_ms"] == pytest.approx(1109)
        assert measure["metrics"]["response_time"] == pytest.approx(1.109)
        assert measure["metrics"]["execution_time_ms"] < 1000
    frame = result.to_dataframe()
    assert frame["avg_response_time_ms"][0] == pytest.approx(1109)


def test_optimize_offline_explicit_zero_latency_is_kept():
    result = _optimize(
        lambda: traigent.with_usage("a", total_cost=0.0, response_time_ms=0)
    )
    trial = result.trials[0]

    assert trial.metrics["response_time_ms"] == 0.0
    assert trial.metrics["latency"] == 0.0
    assert result.to_dataframe()["avg_response_time_ms"][0] == 0.0
    for row in trial.metadata["example_results"]:
        assert row["metrics"]["response_time_ms"] == 0.0


@pytest.mark.parametrize(
    "reported",
    [None, math.nan, math.inf, True, "5", "abc", -3],
    ids=["none", "nan", "inf", "bool", "str", "text", "negative"],
)
def test_optimize_offline_without_valid_report_uses_wall_time(reported):
    def body():
        return traigent.with_usage("a", total_cost=0.0, response_time_ms=reported)

    result = _optimize(body)
    trial = result.trials[0]

    assert trial.metrics["successful_examples"] == 3
    wall = trial.metrics["latency"]
    assert 0 < wall < 1000
    assert trial.metrics["response_time_ms"] == pytest.approx(wall, rel=1e-3)


@pytest.mark.parametrize("reported", [math.nan, math.inf, True, -3])
def test_hand_built_invalid_report_does_not_become_latency(reported):
    envelope = {
        "text": "a",
        "__traigent_meta__": {
            "total_cost": 0.0,
            "usage": {"response_time_ms": reported},
        },
    }
    evaluator = LocalEvaluator(["latency"], detailed=True)
    result = asyncio.run(evaluator.evaluate(lambda q: envelope, {}, _dataset()))

    assert 0 < result.aggregated_metrics["latency"] < 1000
    assert 0 < result.aggregated_metrics["response_time_ms"] < 1000


@pytest.mark.parametrize("detailed", [True, False])
def test_local_lanes_record_reported_latency(detailed):
    seen: list = []

    def scorer(output, expected_output=None, llm_metrics=None):
        seen.append(llm_metrics["response_time_ms"])
        return 1.0

    evaluator = LocalEvaluator(
        ["accuracy", "latency"],
        detailed=detailed,
        metric_functions={"accuracy": scorer},
    )
    result = asyncio.run(
        evaluator.evaluate(
            lambda q: _wrapped("a", response_time_ms=1109), {}, _dataset()
        )
    )

    assert result.aggregated_metrics["response_time_ms"] == pytest.approx(1109)
    assert result.aggregated_metrics["latency"] == pytest.approx(1109)
    assert set(seen) == {1109.0}


def test_resumed_row_keeps_reported_latency():
    evaluator = LocalEvaluator(["latency"], detailed=True)
    first = asyncio.run(
        evaluator.evaluate(
            lambda q: _wrapped("a", response_time_ms=1109), {}, _dataset()
        )
    )
    row = ExampleResult.from_dict(first.example_results[0].to_dict())

    metric = evaluator._example_metric_from_resumed(row, _dataset(), 0, None)

    assert metric.response.response_time_ms == pytest.approx(1109)


@pytest.mark.parametrize("max_workers", [1, 2])
@pytest.mark.parametrize("detailed", [True, False])
def test_latency_averages_reported_and_unreported_rows(detailed, max_workers):
    """One row reports 100 ms, the other takes 400 ms of wall time."""

    def agent(q):
        if q == "1":
            return _wrapped("a", response_time_ms=100)
        time.sleep(0.4)
        return "a"

    evaluator = LocalEvaluator(
        ["accuracy", "latency"], detailed=detailed, max_workers=max_workers
    )
    result = asyncio.run(evaluator.evaluate(agent, {}, _dataset()))

    assert 250 <= result.aggregated_metrics["latency"] < 600


@pytest.mark.parametrize("max_workers", [1, 2])
def test_non_detailed_latency_without_any_report_is_wall_time(max_workers):
    def agent(q):
        time.sleep(0.2)
        return "a"

    evaluator = LocalEvaluator(
        ["accuracy", "latency"], detailed=False, max_workers=max_workers
    )
    result = asyncio.run(evaluator.evaluate(agent, {}, _dataset()))

    assert result.aggregated_metrics["latency"] >= 200
