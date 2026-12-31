"""A metric or objective name that cannot be recorded stops a run before it starts.

The rule is the measure-key contract (ASCII letters, digits and underscores). A
connected run cannot submit any other name and ``traigent sync`` leaves it out,
so an offline run follows the same rule. Checked at the start of the run: the
agent is never called, so no provider spend is lost.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

import traigent
from traigent.api.decorators import ExecutionOptions
from traigent.core.metadata_helpers import _validate_metric_entry
from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema
from traigent.utils.exceptions import ConfigurationError

_ROWS = [{"input": {"q": str(i)}, "output": "x"} for i in range(4)]
_BAD_NAMES = ["précision", "größe", "דיוק", "exact-match", "exact match", "a.b", "9x"]


def _schema(*names: str) -> ObjectiveSchema:
    return ObjectiveSchema.from_objectives(
        [ObjectiveDefinition(name, "maximize", 1.0) for name in names]
    )


def _one(output, expected, **_):
    return 1.0


def _agent(calls: list, *, is_async: bool = False, **options):
    settings = {
        "eval_dataset": _ROWS,
        "objectives": _schema("accuracy"),
        "configuration_space": {"x": [1, 2]},
        "algorithm": "grid",
        "max_trials": 2,
        "offline": True,
        **options,
    }
    if is_async:

        @traigent.optimize(**settings)
        async def agent(q, x=1):
            calls.append(q)
            return "x"

    else:

        @traigent.optimize(**settings)
        def agent(q, x=1):
            calls.append(q)
            return "x"

    return agent


def _assert_refused(error: pytest.ExceptionInfo, name: str, calls: list) -> None:
    assert calls == []
    text = " ".join([str(error.value), *getattr(error.value, "__notes__", [])])
    assert "ASCII" in text and "exact_match" in text
    assert name not in text


@pytest.mark.parametrize("name", _BAD_NAMES)
@pytest.mark.parametrize(
    "options",
    [
        lambda n: {"metric_functions": {"accuracy": _one, n: _one}},
        lambda n: {"objectives": _schema(n), "metric_functions": {n: _one}},
        lambda n: {"objectives": _schema(n), "scoring_function": _one},
        lambda n: {"objectives": _schema(n), "custom_evaluator": lambda f, c, e: None},
        lambda n: {"objectives": _schema("accuracy", n)},
    ],
    ids=["metric", "objective+metric", "scoring", "custom-evaluator", "unscored"],
)
def test_decorator_name_is_refused_before_the_first_call(name, options) -> None:
    calls: list = []
    agent = _agent(calls, **options(name))
    with pytest.raises(ConfigurationError) as error:
        agent.optimize_sync()
    _assert_refused(error, name, calls)


@pytest.mark.parametrize("is_async", [False, True])
async def test_async_optimize_and_call_time_objectives(is_async) -> None:
    calls: list = []
    agent = _agent(calls, is_async=is_async, metric_functions={"accuracy": _one})
    with pytest.raises(ConfigurationError) as error:
        await agent.optimize(objectives=_schema("précision"))
    _assert_refused(error, "précision", calls)
    # The refused call leaves the decorator's objectives in place.
    result = await agent.optimize()
    assert len(result.trials) == 2 and agent.objectives == ["accuracy"]


def test_connected_run_follows_the_same_rule(monkeypatch) -> None:
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv("TRAIGENT_API_KEY", "tg_" + "0" * 61)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "http://127.0.0.1:9")
    calls: list = []
    agent = _agent(calls, offline=False, metric_functions={"précision": _one})
    with pytest.raises(ConfigurationError) as error:
        agent.optimize_sync()
    _assert_refused(error, "précision", calls)


def test_hybrid_run_never_contacts_the_service() -> None:
    calls: list = []
    transport = Mock(name="transport")
    agent = _agent(
        calls,
        objectives=_schema("précision"),
        execution=ExecutionOptions(
            execution_mode="hybrid_api", hybrid_api_transport=transport
        ),
    )
    with pytest.raises(ConfigurationError) as error:
        agent.optimize_sync()
    _assert_refused(error, "précision", calls)
    assert transport.mock_calls == []


def test_resumed_run_and_compare() -> None:
    first_calls: list = []
    prior = _agent(first_calls).optimize_sync()
    calls: list = []
    agent = _agent(calls, metric_functions={"accuracy": _one, "größe": _one})
    with pytest.raises(ConfigurationError) as error:
        agent.optimize_sync(resume_from=prior)
    _assert_refused(error, "größe", calls)
    with pytest.raises(ConfigurationError) as error:
        agent.compare([{"x": 1}, {"x": 2}])
    _assert_refused(error, "größe", calls)


def test_the_message_says_which_entry_and_decoration_is_still_allowed() -> None:
    calls: list = []
    agent = _agent(calls, metric_functions={"accuracy": _one, "größe": _one})
    assert agent("q") == "x"  # a function that is only called is unaffected
    with pytest.raises(ConfigurationError) as error:
        agent.optimize_sync()
    assert error.value.__notes__ == ["It is metric_functions key #2 of 2."]
    agent = _agent(calls, objectives=_schema("größe"))
    with pytest.raises(ConfigurationError) as error:
        agent.optimize_sync()
    assert error.value.__notes__ == ["It is objective name #1 of 1."]


def test_a_name_only_known_at_run_time_gets_the_same_rule_without_echo() -> None:
    """A scorer may return a mapping; its keys exist only after the first trial."""

    def scorer(output, expected, **_):
        return {"accuracy": 1.0, "précision": 1.0}

    agent = _agent([], metric_functions={"scores": scorer})
    with pytest.raises(traigent.utils.exceptions.OptimizationError) as error:
        agent.optimize_sync()
    assert "ASCII" in str(error.value)
    assert "précision" not in str(error.value)
    with pytest.raises(ValueError, match="Invalid metric key") as entry:
        _validate_metric_entry("précision", 1.0, 3)
    assert "précision" not in str(entry.value)


@pytest.mark.parametrize("name", ["f1_score2", "_x", "A"])
def test_valid_names_still_run(name) -> None:
    calls: list = []
    agent = _agent(calls, objectives=_schema(name), metric_functions={name: _one})
    result = agent.optimize_sync()
    assert len(calls) == 8 and result.best_score == 1.0
