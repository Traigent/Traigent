"""A trial evaluates the suggested dataset rows, however trials are scheduled."""

from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor

import pytest

import traigent
from traigent.cloud.client import CloudServiceError, TraigentCloudClient
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.optimizers.grid import GridSearchOptimizer
from traigent.optimizers.interactive_optimizer import InteractiveOptimizer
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


def _reply(subset) -> dict:
    return {
        "suggestion": {
            "trial_id": "t",
            "session_id": "s",
            "trial_number": 1,
            "config": {},
            "dataset_subset": {
                "confidence_level": 1.0,
                "estimated_representativeness": 1.0,
                **subset,
            },
            "exploration_type": "exploration",
        },
        "should_continue": True,
        "session_status": "active",
    }


def _interactive(subset) -> InteractiveOptimizer:
    """A guided optimizer whose service answers every next-trial with ``subset``."""

    class Service:
        async def get_next_trial(self, request):
            client = TraigentCloudClient()
            return client._deserialize_next_trial_response(_reply(subset))

    optimizer = InteractiveOptimizer(
        {"x": ["a", "b"]},
        ["accuracy"],
        Service(),
        dataset_metadata={"size": SIZE},
    )
    optimizer.session_id = "s"
    return optimizer


def _reply_with(monkeypatch, subset) -> None:
    """Every configuration runs on the rows the next-trial reply ``subset`` names."""
    original = GridSearchOptimizer.suggest_next_trial

    def with_reply(self, history):
        config = original(self, history)
        with ThreadPoolExecutor(1) as pool:
            guided = pool.submit(
                asyncio.run, _interactive(subset).suggest_next_trial_async([])
            ).result()
        rows = guided.get("__subset_indices__")
        return config if rows is None else {**config, "__subset_indices__": rows}

    monkeypatch.setattr(GridSearchOptimizer, "suggest_next_trial", with_reply)


WHOLE = {"indices": [], "selection_strategy": "full_dataset"}


@pytest.mark.parametrize("concurrency", [1, 2], ids=["one-at-a-time", "together"])
@pytest.mark.parametrize(
    ("subset", "rows"),
    [
        (WHOLE, list(range(SIZE))),
        (
            {"indices": list(range(SIZE)), "selection_strategy": "full_dataset"},
            list(range(SIZE)),
        ),
        # A service that was not told the dataset's size lists one row.
        ({"indices": [0], "selection_strategy": "full_dataset"}, list(range(SIZE))),
        ({"indices": PARTIAL, "selection_strategy": "diverse_sampling"}, PARTIAL),
        ({"indices": PARTIAL}, PARTIAL),
    ],
    ids=[
        "whole-by-the-word",
        "whole-with-every-row-listed",
        "whole-with-one-row-listed",
        "partial",
        "partial-without-strategy",
    ],
)
def test_a_next_trial_reply_names_the_rows(
    tmp_path, monkeypatch, concurrency, subset, rows
):
    _reply_with(monkeypatch, subset)
    evaluated, metadata = _run(tmp_path, concurrency)
    assert evaluated == {"a": sorted(rows), "b": sorted(rows)}
    for trial in metadata:
        assert len(trial["example_manifest"]["entries"]) == len(rows)


INVALID = [
    {"indices": []},
    {"indices": [], "selection_strategy": "diverse_sampling"},
    {"selection_strategy": "full_dataset"},
]
INVALID_IDS = ["empty-no-strategy", "empty-other-strategy", "no-list"]


@pytest.mark.parametrize("subset", INVALID, ids=INVALID_IDS)
def test_an_ambiguous_next_trial_reply_is_refused(subset):
    with pytest.raises(CloudServiceError) as refused:
        TraigentCloudClient()._deserialize_next_trial_response(_reply(subset))
    assert str(refused.value) == (
        "Invalid next-trial reply: dataset_subset does not say which rows to evaluate."
    )


@pytest.mark.parametrize("concurrency", [1, 2], ids=["one-at-a-time", "together"])
@pytest.mark.parametrize("subset", INVALID, ids=INVALID_IDS)
def test_no_row_runs_on_an_ambiguous_reply(tmp_path, monkeypatch, concurrency, subset):
    _reply_with(monkeypatch, subset)
    evaluated: list[str] = []

    def agent(text: str) -> str:
        evaluated.append(text)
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
    with contextlib.suppress(OptimizationError):
        asyncio.run(wrapped.optimize(algorithm="grid"))
    assert evaluated == []


def test_a_whole_dataset_trial_reports_the_dataset_size_it_was_requested_with():
    optimizer = _interactive(WHOLE)
    # Only the requests name the size, and two trials are open together.
    optimizer.dataset_metadata = {}
    sent = {}

    async def submit(result):
        observation = result.metadata["tvar_observation_v1"]
        sent[result.trial_id] = observation["comparability"]["n"]

    async def next_trial(request):
        reply = _reply(WHOLE)
        reply["suggestion"]["trial_id"] = str(request.request_metadata["dataset_size"])
        return TraigentCloudClient()._deserialize_next_trial_response(reply)

    optimizer.remote_service.submit_result = submit
    optimizer.remote_service.get_next_trial = next_trial

    async def go():
        for size in (SIZE, SIZE + 60):
            await optimizer.get_next_suggestion(dataset_size=size)
        for size in (SIZE, SIZE + 60):
            await optimizer.report_results(str(size), {"accuracy": 1.0}, 1.0)

    asyncio.run(go())
    assert sent == {str(SIZE): SIZE, str(SIZE + 60): SIZE + 60}
    assert optimizer._pending_dataset_sizes == {}
