"""A trial evaluates the suggested dataset rows, however trials are scheduled."""

from __future__ import annotations

import asyncio

import pytest

import traigent
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.optimizers.grid import GridSearchOptimizer
from traigent.storage.local_storage import LocalStorageManager
from traigent.utils.exceptions import OptimizationError

SIZE = 40
PARTIAL = [31, 4, 17, 0]


@pytest.fixture(autouse=True)
def _offline_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "true")
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")
    monkeypatch.setenv("TRAIGENT_OFFLINE", "true")


def _suggest(monkeypatch, rows) -> None:
    original = GridSearchOptimizer.suggest_next_trial

    def with_rows(self, history):
        return {**original(self, history), "__subset_indices__": rows}

    monkeypatch.setattr(GridSearchOptimizer, "suggest_next_trial", with_rows)


def _run(tmp_path, concurrency: int):
    """Return the rows each configuration evaluated and each persisted report."""
    evaluated: dict[str, list[int]] = {}

    async def agent(text: str, config=None) -> str:
        x = traigent.get_config()["x"]
        evaluated.setdefault(x, []).append(int(text))
        return "ok"

    wrapped = traigent.optimize(
        eval_dataset=Dataset(
            [EvaluationExample({"text": str(i)}, "ok") for i in range(SIZE)],
            name="rows",
        ),
        configuration_space={"x": ["a", "b"]},
        objectives=["accuracy"],
        parallel_config={"trial_concurrency": concurrency},
    )(agent)
    asyncio.run(wrapped.optimize(algorithm="grid"))
    session = LocalStorageManager(str(tmp_path / "results")).list_sessions()[-1]
    return (
        {x: sorted(rows) for x, rows in evaluated.items()},
        [trial.metadata or {} for trial in session.trials],
    )


@pytest.mark.parametrize("concurrency", [1, 2], ids=["one-at-a-time", "together"])
@pytest.mark.parametrize(
    "rows", [PARTIAL, list(range(SIZE))[::-1]], ids=["partial", "full"]
)
def test_a_trial_evaluates_exactly_the_suggested_rows(
    tmp_path, monkeypatch, concurrency, rows
):
    _suggest(monkeypatch, rows)
    evaluated, metadata = _run(tmp_path, concurrency)
    assert evaluated == {"a": sorted(rows), "b": sorted(rows)}
    assert len(metadata) == 2
    for trial in metadata:
        manifest = trial["example_manifest"]
        assert sorted(e["row"] for e in manifest["entries"]) == sorted(rows)
        assert manifest["complete"] is True


@pytest.mark.parametrize("concurrency", [1, 2], ids=["one-at-a-time", "together"])
def test_a_list_naming_a_missing_row_is_refused(tmp_path, monkeypatch, concurrency):
    _suggest(monkeypatch, [3, SIZE, -1, "secret-row"])
    with pytest.raises(OptimizationError) as refused:
        _run(tmp_path, concurrency)
    message = str(refused.value)
    assert "3 of 4 entries (positions 1, 2, 3)" in message
    assert f"dataset of {SIZE} rows" in message
    assert "secret-row" not in message


@pytest.mark.parametrize("requested", [None, [], list(range(SIZE))])
def test_no_list_or_every_row_is_the_whole_dataset(requested):
    from traigent.core.orchestrator_helpers import trial_dataset

    dataset = Dataset([EvaluationExample({"t": str(i)}, "ok") for i in range(SIZE)])
    assert trial_dataset({"__subset_indices__": requested}, dataset) is dataset
    assert trial_dataset({}, dataset) is dataset
