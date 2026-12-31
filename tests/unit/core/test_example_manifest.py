"""Each trial reports which dataset rows it owed and what happened to each."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime

import pytest

import traigent
from traigent.api.types import ExampleResult, TrialResult
from traigent.cloud.subset_selection import SmartSubsetSelector
from traigent.config.types import ExecutionMode, TraigentConfig
from traigent.core import metadata_helpers
from traigent.core.backend_session_manager import BackendSessionManager
from traigent.core.metadata_helpers import build_example_manifest
from traigent.core.trial_lifecycle import TrialLifecycle
from traigent.core.types import OptimizationStatus, TrialStatus
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.generation.skill_train.splits import split_dataset
from traigent.optimizers.grid import GridSearchOptimizer
from traigent.storage.local_storage import LocalStorageManager
from traigent.utils import regression_dataset
from traigent.utils.example_id import TRIAL_ROW_INDICES_ATTR
from traigent.utils.example_manifest import (
    TRIAL_OWED_ROWS_ATTR,
    dataset_rows,
    dataset_split,
    mark_derived,
    mark_selected,
)
from traigent.utils.exceptions import TrialPrunedError

CANARY_ID = "CANARY-ID-7f3a"
CANARY_TEXT = "CANARY-TEXT-91bd"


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


def _dataset(size: int = 4) -> Dataset:
    return Dataset(
        [
            EvaluationExample(
                {"text": f"{CANARY_TEXT}-{i}"},
                "ok",
                metadata={"example_id": f"{CANARY_ID}-{i}"},
            )
            for i in range(size)
        ],
        name="manifest_run",
    )


def _row_of(text: str) -> int:
    return int(text.rsplit("-", 1)[1])


async def _ok(text: str, config=None) -> str:
    return "ok"


def _run(tmp_path, *, agent=_ok, dataset=None, optimize_kwargs=None, **decorator):
    """Run a real optimization and return the persisted metadata of each trial."""
    decorator.setdefault("objectives", ["accuracy"])
    wrapped = traigent.optimize(
        eval_dataset=dataset if dataset is not None else _dataset(),
        configuration_space={"x": ["a"]},
        injection_mode="parameter",
        **decorator,
    )(agent)
    if dataset is not None:
        # As the skill trainer does for its own test split, which optimize()
        # otherwise refuses.
        wrapped._skill_rollout_dataset = dataset
    asyncio.run(wrapped.optimize(algorithm="grid", **(optimize_kwargs or {})))
    session = LocalStorageManager(str(tmp_path / "results")).list_sessions()[-1]
    assert session.trials
    return [trial.metadata or {} for trial in session.trials]


def _statuses(manifest) -> list[tuple[int, str]]:
    return [(entry["row"], entry["status"]) for entry in manifest["entries"]]


def test_full_run_names_every_row_with_its_measure_id(tmp_path):
    [metadata] = _run(tmp_path)
    manifest = metadata["example_manifest"]
    assert manifest["dataset_row_count"] == 4
    assert manifest["split"] == "undeclared"
    assert manifest["complete"] is True
    assert _statuses(manifest) == [(row, "measured") for row in range(4)]
    assert [e["example_id"] for e in manifest["entries"]] == [
        m["example_id"] for m in metadata["measures"]
    ]


def test_max_examples_owes_only_the_capped_rows_of_the_full_dataset(tmp_path):
    [metadata] = _run(tmp_path, optimize_kwargs={"max_examples": 2})
    manifest = metadata["example_manifest"]
    assert manifest["dataset_row_count"] == 4
    assert manifest["complete"] is True
    assert _statuses(manifest) == [(0, "measured"), (1, "measured")]


def test_subset_trial_reports_true_dataset_rows(tmp_path, monkeypatch):
    original = GridSearchOptimizer.suggest_next_trial

    def with_subset(self, history):
        return {**original(self, history), "__subset_indices__": [3, 1]}

    monkeypatch.setattr(GridSearchOptimizer, "suggest_next_trial", with_subset)
    [metadata] = _run(tmp_path, parallel_config={"trial_concurrency": 2})
    manifest = metadata["example_manifest"]
    assert manifest["dataset_row_count"] == 4
    assert manifest["complete"] is True
    assert _statuses(manifest) == [(3, "measured"), (1, "measured")]


def test_guided_subset_rows_are_rows_of_the_full_dataset(tmp_path, monkeypatch):
    original = GridSearchOptimizer.suggest_next_trial

    def with_subset(self, history):
        return {**original(self, history), "__subset_indices__": [7, 2, 40]}

    monkeypatch.setattr(GridSearchOptimizer, "suggest_next_trial", with_subset)

    async def agent(text: str, config=None) -> str:
        if _row_of(text) == 2:
            raise RuntimeError("row two fails")
        return "ok"

    [metadata] = _run(
        tmp_path,
        agent=agent,
        dataset=_dataset(41),
        parallel_config={"trial_concurrency": 2},
    )
    manifest = metadata["example_manifest"]
    assert manifest["dataset_row_count"] == 41
    assert manifest["complete"] is True
    assert _statuses(manifest) == [(7, "measured"), (2, "failed"), (40, "measured")]
    ids = [entry["example_id"] for entry in manifest["entries"]]
    assert ids == [m["example_id"] for m in metadata["measures"]]
    assert len(set(ids)) == 3


@pytest.mark.parametrize("position", [0, 1, 2], ids=["train", "selection", "test"])
def test_skill_splits_report_original_rows_and_never_test_rows(tmp_path, position):
    part = split_dataset(_dataset(20), 0.25, 0.25, seed=3)[position]
    [metadata] = _run(tmp_path, dataset=part)
    if position == 2:
        assert "example_manifest" not in metadata
        return
    manifest = metadata["example_manifest"]
    assert manifest["split"] == ("train", "selection")[position]
    assert manifest["dataset_row_count"] == 20
    assert [e["row"] for e in manifest["entries"]] == [
        _row_of(example.input_data["text"]) for example in part.examples
    ]


def test_a_derived_dataset_that_changed_names_no_row():
    parent = _dataset(4)
    child = _dataset(2)
    mark_derived(child, parent, [3, 1])
    assert dataset_rows(child) == ([3, 1], 4)
    child.examples.append(parent.examples[0])
    assert dataset_rows(child) is None


def test_one_raising_row_is_failed_and_keeps_no_error_text(tmp_path):
    async def agent(text: str, config=None) -> str:
        if _row_of(text) == 2:
            raise RuntimeError(CANARY_TEXT)
        return "ok"

    [metadata] = _run(tmp_path, agent=agent)
    manifest = metadata["example_manifest"]
    assert _statuses(manifest) == [
        (0, "measured"),
        (1, "measured"),
        (2, "failed"),
        (3, "measured"),
    ]
    assert manifest["complete"] is True
    assert CANARY_TEXT not in json.dumps(manifest)
    assert CANARY_ID not in json.dumps(manifest)


def _evaluator(raises: dict[int, BaseException]):
    def custom_evaluator(func, config, example):
        row = _row_of(example.input_data["text"])
        if row in raises:
            raise raises[row]
        return ExampleResult(
            example_id=CANARY_ID,
            input_data=example.input_data,
            expected_output="ok",
            actual_output="ok",
            metrics={"accuracy": 1.0},
            execution_time=0.1,
            success=True,
        )

    return custom_evaluator


def test_evaluator_raising_for_a_row_marks_that_row_failed(tmp_path):
    [metadata] = _run(tmp_path, custom_evaluator=_evaluator({1: ValueError("x")}))
    manifest = metadata["example_manifest"]
    assert _statuses(manifest)[1] == (1, "failed")
    assert [s for _, s in _statuses(manifest)].count("measured") == 3


def test_early_stop_reports_the_remaining_rows_as_not_run(tmp_path, monkeypatch):
    def prune_at_row_one(self, *args):
        def callback(index, payload):
            if index == 1:
                raise TrialPrunedError(step=1)

        return callback, None

    monkeypatch.setattr(TrialLifecycle, "_create_progress_tracking", prune_at_row_one)
    [metadata] = _run(tmp_path)
    manifest = metadata["example_manifest"]
    assert manifest["complete"] is True
    assert _statuses(manifest) == [
        (0, "measured"),
        (1, "measured"),
        (2, "not_run"),
        (3, "not_run"),
    ]
    assert [e["example_id"] for e in manifest["entries"][2:]] == [None, None]


def test_exhausted_sample_budget_reports_not_run(tmp_path):
    [metadata] = _run(tmp_path, optimize_kwargs={"max_total_examples": 3})
    manifest = metadata["example_manifest"]
    assert _statuses(manifest)[-1] == (3, "not_run")
    assert manifest["complete"] is True


def test_evaluator_failing_the_whole_trial_sends_no_report(tmp_path):
    def accuracy(output, expected):
        raise RuntimeError("boom")

    for metadata in _run(tmp_path, metric_functions={"accuracy": accuracy}):
        assert "example_manifest" not in metadata


def test_parallel_examples_finishing_out_of_order_keep_their_rows(tmp_path):
    def agent(text: str, config=None) -> str:
        row = _row_of(text)
        time.sleep(0.02 * (4 - row))
        if row == 0:
            raise RuntimeError("slow and failing")
        return "ok"

    [metadata] = _run(
        tmp_path,
        agent=agent,
        parallel_config={"trial_concurrency": 2, "example_concurrency": 4},
    )
    assert _statuses(metadata["example_manifest"]) == [
        (0, "failed"),
        (1, "measured"),
        (2, "measured"),
        (3, "measured"),
    ]


def test_over_a_thousand_rows_is_marked_incomplete(tmp_path):
    [metadata] = _run(tmp_path, dataset=_dataset(1003))
    manifest = metadata["example_manifest"]
    assert manifest["dataset_row_count"] == 1003
    assert manifest["complete"] is False
    assert [e["row"] for e in manifest["entries"]] == list(range(1000))


def test_privacy_mode_builds_the_same_numbers_only_report(tmp_path):
    [metadata] = _run(tmp_path, privacy_enabled=True)
    manifest = metadata["example_manifest"]
    assert _statuses(manifest) == [(row, "measured") for row in range(4)]
    assert "CANARY" not in json.dumps(manifest)


def _trial(*, stamped: bool) -> TrialResult:
    trial = TrialResult(
        trial_id="t1",
        config={"x": "a"},
        metrics={"accuracy": 1.0},
        status=TrialStatus.COMPLETED,
        duration=0.1,
        timestamp=__import__("datetime").datetime.now(),
        metadata={"example_results": [{"success": True, "metrics": {"a": 1.0}}]},
    )
    setattr(trial, TRIAL_OWED_ROWS_ATTR, ([0, 1], 2, "undeclared"))
    if stamped:
        setattr(trial, TRIAL_ROW_INDICES_ATTR, [1])
    return trial


def test_results_without_row_stamps_send_no_report():
    config = traigent.TraigentConfig()
    assert build_example_manifest(_trial(stamped=False), "accuracy", config) is None


def test_row_without_a_result_and_no_known_stop_is_left_out():
    manifest = build_example_manifest(
        _trial(stamped=True), "accuracy", traigent.TraigentConfig()
    )
    assert manifest["complete"] is False
    assert _statuses(manifest) == [(1, "measured")]


class _Client:
    def __init__(self) -> None:
        self.submitted: list[dict] = []
        self.auth_manager = None

    def request_trial_slot(self, session_id):
        return "bt-1"

    def _submit_trial_result_via_session(self, **kwargs):
        self.submitted.append(kwargs)
        return True


def _submit(monkeypatch) -> dict:
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")
    monkeypatch.setenv("TRAIGENT_OFFLINE", "false")
    client = _Client()
    manager = BackendSessionManager(
        backend_client=client,
        traigent_config=traigent.TraigentConfig(
            execution_mode=ExecutionMode.HYBRID.value
        ),
        objectives=["accuracy"],
        objective_schema=None,
        optimizer=GridSearchOptimizer({"x": ["a"]}, ["accuracy"]),
        optimization_id="opt-1",
        optimization_status=OptimizationStatus.RUNNING,
    )
    monkeypatch.setattr(manager, "_backend_client_has_api_key", lambda: True)
    monkeypatch.setattr(manager, "_egress_disabled", lambda: False)
    monkeypatch.setattr(
        manager, "_lookup_session_mapping_for_submission", lambda session_id: object()
    )
    asyncio.run(manager.submit_trial(_trial(stamped=True), "s1"))
    [sent] = client.submitted
    return sent


def test_the_report_is_sent_beside_the_results(monkeypatch):
    sent = _submit(monkeypatch)
    assert sent["example_manifest"]["entries"][0]["row"] == 1
    assert "example_manifest" not in sent["metadata"]
    assert "example_manifest" not in sent["metrics"]


def test_results_are_still_sent_when_building_the_report_raises(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(CANARY_TEXT)

    monkeypatch.setattr(metadata_helpers, "_example_manifest", boom)
    sent = _submit(monkeypatch)
    assert "example_manifest" not in sent
    assert sent["metrics"]["accuracy"] == 1.0


@pytest.mark.parametrize("strategy", ["diverse", "representative", "confident"])
def test_selected_subsets_keep_original_rows_and_split(strategy):
    _, selection, _ = split_dataset(_dataset(40), 0.5, 0.0, seed=1)
    subset = asyncio.run(
        SmartSubsetSelector().select_optimal_subset(selection, 0.5, strategy)
    )
    assert dataset_split(subset) == "selection"
    rows, count = dataset_rows(subset)
    assert count == 40
    assert rows == [_row_of(e.input_data["text"]) for e in subset.examples]


def test_a_selection_that_cannot_be_traced_by_identity_names_no_row():
    parent = _dataset(3)
    # Equal text is not identity.
    copied = _dataset(1)
    child = Dataset(examples=copied.examples)
    mark_selected(child, parent)
    assert dataset_rows(child) is None
    one = EvaluationExample(input_data={"text": "a"}, expected_output="a")
    twice = Dataset(examples=[one, one])
    mark_selected(twice, Dataset(examples=[one]))
    assert dataset_rows(twice) is None


def test_regression_subsets_keep_original_rows():
    parent = _dataset(5)
    child = regression_dataset._subset(
        parent, [3, 1], [parent.examples[i] for i in (3, 1)]
    )
    assert dataset_rows(child) == ([3, 1], 5)


@pytest.mark.parametrize("reason", ["pruned", "budget"])
def test_stopped_before_any_result_declares_every_owed_row_not_run(reason):
    trial = TrialResult(
        trial_id="t",
        config={},
        metrics={},
        status=TrialStatus.PRUNED if reason == "pruned" else TrialStatus.COMPLETED,
        duration=0.0,
        timestamp=datetime.now(UTC),
        metadata={} if reason == "pruned" else {"sample_budget_exhausted": True},
    )
    setattr(trial, TRIAL_OWED_ROWS_ATTR, ([4, 2], 9, "undeclared"))
    manifest = build_example_manifest(trial, "accuracy", TraigentConfig())
    assert manifest["complete"] is True
    assert _statuses(manifest) == [(4, "not_run"), (2, "not_run")]


@pytest.mark.parametrize("status", [TrialStatus.FAILED, TrialStatus.CANCELLED])
def test_a_failed_trial_without_results_declares_nothing(status):
    trial = TrialResult(
        trial_id="t",
        config={},
        metrics={},
        status=status,
        duration=0.0,
        timestamp=datetime.now(UTC),
        metadata={},
    )
    setattr(trial, TRIAL_OWED_ROWS_ATTR, ([0], 1, "undeclared"))
    assert build_example_manifest(trial, "accuracy", TraigentConfig()) is None
