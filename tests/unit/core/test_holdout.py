"""The locked final test: reserve it, keep it out of optimization, score it once."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

import traigent
from traigent.core import holdout as holdout_module
from traigent.core.holdout_record import record_path
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.tvl.models import ChanceConstraint, PromotionPolicy
from traigent.utils.example_manifest import SPLIT_TEST, declare_split

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _offline_and_isolated(tmp_path, monkeypatch):
    for name, value in {
        "HOME": str(tmp_path),
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "results"),
        "TRAIGENT_OFFLINE_MODE": "true",
        "TRAIGENT_COST_APPROVED": "true",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
    monkeypatch.setattr(holdout_module, "_reserved_inputs", set())


def _rows(n: int = 20) -> list[dict[str, Any]]:
    return [
        {"input": {"q": f"item {i}"}, "expected_output": f"ITEM {i}"} for i in range(n)
    ]


def _agent(calls: list[str], dataset: Any, **options: Any) -> Any:
    def agent(q: str, config: Any = None) -> str:
        calls.append(config["style"])
        lucky = int(q.split()[1]) % 5 == 0
        return q.upper() if config["style"] == "upper" or lucky else "no idea"

    options.setdefault("objectives", ["accuracy"])
    return traigent.optimize(
        eval_dataset=dataset,
        configuration_space={"style": ["plain", "upper"]},
        injection_mode="parameter",
        **options,
    )(agent)


def _optimized(n: int = 20, count: int = 6):
    split = traigent.reserve_holdout(_rows(n), count=count, seed=3)
    calls: list[str] = []
    func = _agent(calls, split.search)
    result = func.optimize_sync(algorithm="grid", max_trials=2)
    calls.clear()
    return func, result, split, calls


def _inputs(dataset: Dataset) -> list[str]:
    return [example.input_data["q"] for example in dataset.examples]


# ---- reserve


def test_reserve_is_deterministic_and_declares_both_sides():
    first = traigent.reserve_holdout(_rows(), count=6, seed=3)
    second = traigent.reserve_holdout(_rows(), fraction=0.3, seed=3)
    other = traigent.reserve_holdout(_rows(), count=6, seed=4)

    assert _inputs(first.holdout) == _inputs(second.holdout)
    assert _inputs(first.holdout) != _inputs(other.holdout)
    assert len(first.holdout) == 6 and len(first.search) == 14
    assert sorted(_inputs(first.search) + _inputs(first.holdout)) == sorted(
        row["input"]["q"] for row in _rows()
    )
    assert first.search._traigent_dataset_split == "selection"
    assert first.holdout._traigent_dataset_split == "test"


def test_reserve_takes_positions_a_dataset_or_a_jsonl_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in _rows(8)))
    monkeypatch.setenv("TRAIGENT_DATASET_ROOT", str(tmp_path))
    dataset = Dataset([EvaluationExample(row["input"]) for row in _rows(8)])

    for source in (str(path), path, dataset):
        split = traigent.reserve_holdout(source, holdout_rows=[5, 1])
        assert _inputs(split.holdout) == ["item 1", "item 5"]
        assert len(split.search) == 6
    # The caller's own rows are not marked as test data.
    assert not any(
        getattr(example, "_traigent_held_out_example", False)
        for example in dataset.examples
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"count": 2, "fraction": 0.5, "seed": 1},
        {"count": 2, "holdout_rows": [1], "seed": 1},
        {"count": 0, "seed": 1},
        {"count": 8, "seed": 1},
        {"count": 9, "seed": 1},
        {"fraction": 0.05, "seed": 1},
        {"fraction": 1.0, "seed": 1},
        {"count": 2},
        {"holdout_rows": []},
        {"holdout_rows": [8]},
        {"holdout_rows": [1, 1]},
        {"holdout_rows": [1], "seed": 1},
    ],
)
def test_reserve_refuses(arguments):
    with pytest.raises(ValueError):
        traigent.reserve_holdout(_rows(8), **arguments)


def test_reserve_refuses_an_input_on_both_sides_without_echoing_it():
    rows = _rows(6)
    rows[4] = {"input": {"q": "item 1"}, "expected_output": "another label"}

    with pytest.raises(traigent.HoldoutLeakageError) as caught:
        traigent.reserve_holdout(rows, holdout_rows=[1])

    assert "positions [4]" in str(caught.value)
    assert "positions [1]" in str(caught.value)
    assert "item" not in str(caught.value) and "label" not in str(caught.value)
    # Held out together they are no leak.
    traigent.reserve_holdout(rows, holdout_rows=[1, 4])


# ---- keep it out of optimization


@pytest.mark.parametrize(
    "choose",
    [
        lambda split: split.holdout,
        lambda split: _rows(),
        lambda split: Dataset(split.search.examples + split.holdout.examples[:1]),
        # Equal content, fresh objects, another label: still the reserved input.
        lambda split: [
            {"input": example.input_data, "expected_output": "x"}
            for example in split.holdout.examples
        ],
    ],
    ids=["the holdout", "the full data", "one row mixed in", "equal content"],
)
@pytest.mark.parametrize("per_call", [False, True], ids=["decorator", "per call"])
def test_optimize_refuses_holdout_rows_before_any_agent_call(choose, per_call):
    split = traigent.reserve_holdout(_rows(), count=6, seed=3)
    calls: list[str] = []
    data = choose(split)
    func = _agent(calls, split.search if per_call else data)

    with pytest.raises(traigent.HoldoutLeakageError) as caught:
        func.optimize_sync(
            algorithm="grid",
            max_trials=2,
            **({"eval_dataset": data} if per_call else {}),
        )

    assert calls == []
    assert "item" not in str(caught.value)


def test_optimize_refuses_a_dataset_declared_test_without_any_reservation():
    dataset = Dataset([EvaluationExample({"q": "a"}, "A")])
    declare_split(dataset, SPLIT_TEST)
    calls: list[str] = []

    with pytest.raises(traigent.HoldoutLeakageError):
        _agent(calls, dataset).optimize_sync(algorithm="grid", max_trials=1)

    assert calls == []


def _train(func: Any, **splits: Any) -> Any:
    seed = splits.pop("seed", 0)
    return func.train_skill(
        document="x",
        optimizer_llm=lambda prompt: json.dumps({"edits": []}),
        doc_param="system_prompt",
        skill_train={"selection_split": 0.25, "test_split": 0.25, "split_seed": seed},
        **splits,
    )


def _skill_func(calls: list[str], dataset: Any) -> Any:
    def agent(q: str) -> str:
        calls.append(q)
        return q.upper()

    return traigent.optimize(
        eval_dataset=dataset,
        objectives=["accuracy"],
        configuration_space={"system_prompt": traigent.TextDocument("x")},
    )(agent)


def test_skill_training_still_scores_its_own_test_split_again_and_again():
    calls: list[str] = []
    dataset = Dataset(
        [EvaluationExample(row["input"], row["expected_output"]) for row in _rows(40)]
    )
    func = _skill_func(calls, dataset)

    assert _train(func).evaluation_basis == "held_out_test"
    assert _train(func, seed=5).evaluation_basis == "held_out_test"


@pytest.mark.parametrize("argument", ["test_dataset", "selection_dataset", "data"])
def test_skill_training_refuses_a_reserved_holdout(argument):
    split = traigent.reserve_holdout(_rows(40), count=10, seed=3)
    calls: list[str] = []
    if argument == "data":
        func, extra = _skill_func(calls, _rows(40)), {}
    else:
        func, extra = _skill_func(calls, split.search), {argument: split.holdout}

    with pytest.raises(traigent.HoldoutLeakageError):
        _train(func, **extra)

    assert calls == []


# ---- score once


def test_score_evaluates_only_the_winner_and_the_baseline():
    func, result, split, calls = _optimized(30, 12)

    score = traigent.score_holdout(
        func,
        result,
        split.holdout,
        baseline={"style": "plain"},
        baseline_name="production",
        gate_policy=PromotionPolicy(min_effect={"accuracy": 0.05}),
    )

    assert sorted(calls) == ["plain"] * 12 + ["upper"] * 12
    assert (score.rows, score.opening_number, score.reopened) == (12, 1, False)
    assert score.winner.metrics["accuracy"] == 1.0
    lucky = sum(int(q.split()[1]) % 5 == 0 for q in _inputs(split.holdout))
    assert score.baseline.metrics["accuracy"] == pytest.approx(lucky / 12)
    assert score.paired == traigent.PairedCounts(12 - lucky, 0, lucky, 0)
    assert score.gate.decision == "promote"
    assert score.baseline_name == "production"
    assert score.holdout_digest.startswith("holdout-v1:")
    wire = json.dumps(score.to_dict())
    assert "item" not in wire.lower() and "production" not in wire
    assert "upper" not in wire
    # Nothing about the optimized function changed.
    assert func.best_config == result.best_config


def test_score_of_the_winner_alone_has_no_pairs_or_gate():
    func, result, split, calls = _optimized()

    score = traigent.score_holdout(func, result, split.holdout)

    assert calls == ["upper"] * 6
    assert score.baseline is None and score.paired is None and score.gate is None


def test_score_works_inside_a_running_event_loop():
    func, result, split, _ = _optimized()

    async def main():
        return traigent.score_holdout(func, result, split.holdout)

    assert asyncio.run(main()).opening_number == 1


def test_second_score_is_refused_unless_a_reason_is_given(caplog):
    func, result, split, calls = _optimized()
    traigent.score_holdout(func, result, split.holdout)
    calls.clear()

    with pytest.raises(traigent.HoldoutAlreadyOpenedError):
        traigent.score_holdout(func, result, split.holdout)
    with pytest.raises(ValueError):
        traigent.score_holdout(func, result, split.holdout, reopen_reason="  ")
    # Relabelled or reordered, it is the same holdout.
    relabelled = [
        {"input": example.input_data, "expected_output": "x"}
        for example in reversed(split.holdout.examples)
    ]
    with pytest.raises(traigent.HoldoutAlreadyOpenedError):
        traigent.score_holdout(func, result, relabelled)
    assert calls == []

    caplog.set_level(logging.DEBUG)
    reason = "REASONCANARY " + "x" * 500
    score = traigent.score_holdout(func, result, split.holdout, reopen_reason=reason)

    assert (score.opening_number, score.reopened) == (2, True)
    assert "REASONCANARY" not in json.dumps(score.to_dict()) + caplog.text
    record = json.loads(record_path(score.holdout_digest).read_text())
    assert [entry["number"] for entry in record["openings"]] == [1, 2]
    assert len(record["openings"][1]["reason"]) == 200
    assert "item" not in json.dumps(record)


@pytest.mark.parametrize(
    "damage",
    ["not json", "{}", '{"digest": "other", "openings": [{}]}', "directory", "root"],
)
def test_an_unreadable_record_refuses(damage, tmp_path):
    func, result, split, calls = _optimized()
    digest = holdout_module._holdout_digest(
        holdout_module._required_digests(split.holdout)
    )
    path = record_path(digest)
    if damage == "root":
        path.parent.parent.mkdir(parents=True, exist_ok=True)
        path.parent.write_text("a file where the directory belongs")
    else:
        path.parent.mkdir(parents=True)
        if damage == "directory":
            path.mkdir()
        else:
            path.write_text(damage)

    with pytest.raises(traigent.HoldoutRecordError):
        traigent.score_holdout(func, result, split.holdout)

    assert calls == []


def test_a_failed_write_refuses_and_runs_nothing(monkeypatch):
    func, result, split, calls = _optimized()

    def fail(*args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)

    with pytest.raises(traigent.HoldoutRecordError):
        traigent.score_holdout(func, result, split.holdout)

    assert calls == []


def test_a_failed_evaluation_still_counts_as_opened():
    split = traigent.reserve_holdout(_rows(), count=6, seed=3)
    broken = False
    calls: list[str] = []

    def agent(q: str) -> str:
        calls.append(q)
        if broken:
            raise RuntimeError(f"provider down while answering {q}")
        return q.upper()

    func = traigent.optimize(
        eval_dataset=split.search,
        objectives=["accuracy"],
        configuration_space={"t": [0]},
    )(agent)
    result = func.optimize_sync(algorithm="grid", max_trials=1)
    broken = True

    with pytest.raises(traigent.HoldoutEvaluationError) as caught:
        traigent.score_holdout(func, result, split.holdout)

    assert "counts as opening number 1" in str(caught.value)
    assert "item" not in str(caught.value)
    broken = False
    calls.clear()
    with pytest.raises(traigent.HoldoutAlreadyOpenedError):
        traigent.score_holdout(func, result, split.holdout)
    assert calls == []


def test_rows_that_fail_are_counted_and_never_promoted():
    split = traigent.reserve_holdout(_rows(30), count=12, seed=3)
    broken: set[str] = set()

    def agent(q: str, config: Any = None) -> str:
        if config["style"] == "upper" and q in broken:
            raise RuntimeError("no answer")
        return q.upper() if config["style"] == "upper" else "no idea"

    func = traigent.optimize(
        eval_dataset=split.search,
        objectives=["accuracy"],
        configuration_space={"style": ["plain", "upper"]},
        injection_mode="parameter",
    )(agent)
    result = func.optimize_sync(algorithm="grid", max_trials=2)
    broken.update(_inputs(split.holdout)[:2])

    score = traigent.score_holdout(
        func,
        result,
        split.holdout,
        baseline={"style": "plain"},
        gate_policy=PromotionPolicy(min_effect={"accuracy": 0.05}),
    )

    assert score.winner.failed_rows == 2
    assert score.paired == traigent.PairedCounts(10, 0, 0, 2)
    assert score.gate.decision != "promote"


@pytest.mark.parametrize(
    "arguments, error",
    [
        ({"baseline": {"other": 1}}, ValueError),
        ({"gate_policy": PromotionPolicy(min_effect={"accuracy": 0.1})}, ValueError),
        (
            {"baseline": {"style": "plain"}, "gate_policy": PromotionPolicy()},
            ValueError,
        ),
        (
            {
                "baseline": {"style": "plain"},
                "gate_policy": PromotionPolicy(
                    min_effect={"accuracy": 0.1},
                    chance_constraints=[ChanceConstraint("errors", 0.1, 0.95)],
                ),
            },
            ValueError,
        ),
        ({"baseline": {"style": "plain"}, "gate_policy": {"alpha": 0.1}}, TypeError),
    ],
)
def test_bad_arguments_do_not_open_the_holdout(arguments, error):
    func, result, split, calls = _optimized()

    with pytest.raises(error):
        traigent.score_holdout(func, result, split.holdout, **arguments)

    assert calls == []
    assert traigent.score_holdout(func, result, split.holdout).opening_number == 1


def test_a_result_without_a_winner_does_not_open_the_holdout():
    func, result, split, calls = _optimized()
    result.best_config = {}

    with pytest.raises(ValueError):
        traigent.score_holdout(func, result, split.holdout)

    assert calls == []


# ---- across processes

_SCRIPT = """
import sys, time
from pathlib import Path
import traigent

rows = [{"input": {"q": f"item {i}"}, "expected_output": f"ITEM {i}"} for i in range(20)]
split = traigent.reserve_holdout(rows, count=6, seed=3)
gate = Path(sys.argv[1])
log = gate / f"calls-{sys.argv[2]}"
scoring = False

def agent(q: str) -> str:
    if scoring:
        with log.open("a") as handle:
            handle.write("call\\n")
    return q.upper()

func = traigent.optimize(
    eval_dataset=split.search, objectives=["accuracy"], configuration_space={"t": [0]}
)(agent)
result = func.optimize_sync(algorithm="grid", max_trials=1)
(gate / f"ready-{sys.argv[2]}").touch()
while len(list(gate.glob("ready-*"))) < int(sys.argv[3]):
    time.sleep(0.01)
scoring = True
try:
    score = traigent.score_holdout(func, result, split.holdout)
except traigent.HoldoutAlreadyOpenedError:
    print("OUTCOME refused")
else:
    print("OUTCOME scored", score.opening_number)
"""


# ---- rows the search already used, and compare()


def _as_dataset(rows: list[dict[str, Any]]) -> Dataset:
    return Dataset(
        examples=[
            EvaluationExample(
                input_data=row["input"], expected_output=row["expected_output"]
            )
            for row in rows
        ]
    )


def _assert_refused_before_opening(
    tmp_path: Path, calls: list[str], func: Any, result: Any, rows: Any
) -> None:
    calls.clear()
    with pytest.raises(traigent.HoldoutLeakageError) as refused:
        traigent.score_holdout(func, result, rows)
    message = str(refused.value)
    assert "3 of 3" in message and "positions [0, 1, 2]" in message
    assert "item" not in message
    assert calls == []
    assert not (tmp_path / "results" / "holdout_openings").exists()
    # A refused call reserves nothing, so the search can be run again.
    assert holdout_module._reserved_inputs == set()


@pytest.mark.parametrize("source", ["decorator", "per_call", "override"])
def test_score_refuses_rows_the_search_used(source, tmp_path):
    rows, other = _rows(12), _rows(24)[12:]
    calls: list[str] = []
    func = _agent(calls, rows if source == "decorator" else other)
    options: dict[str, Any] = {}
    if source == "per_call":
        options["eval_dataset"] = rows
    elif source == "override":
        func.set_eval_dataset_override(_as_dataset(rows))
    result = func.optimize_sync(algorithm="grid", max_trials=2, **options)

    _assert_refused_before_opening(tmp_path, calls, func, result, rows[:3])


def test_score_refuses_rows_an_earlier_run_of_the_function_searched(tmp_path):
    rows = _rows(12)
    calls: list[str] = []
    func = _agent(calls, _rows(24)[12:])
    func.optimize_sync(algorithm="grid", max_trials=2, eval_dataset=rows)
    result = func.optimize_sync(algorithm="grid", max_trials=2)

    _assert_refused_before_opening(tmp_path, calls, func, result, rows[:3])


def test_a_result_from_elsewhere_is_checked_against_the_declared_dataset(tmp_path):
    rows = _rows(12)
    result = _agent([], rows).optimize_sync(algorithm="grid", max_trials=2)
    # As in a new process: a function that has not run this result's search.
    calls: list[str] = []
    fresh = _agent(calls, rows)

    _assert_refused_before_opening(tmp_path, calls, fresh, result, rows[:3])


def test_declared_rows_that_were_not_searched_can_be_scored():
    rows = _rows(12)
    calls: list[str] = []
    func = _agent(calls, rows)
    result = func.optimize_sync(algorithm="grid", max_trials=2, eval_dataset=rows[6:])

    assert traigent.score_holdout(func, result, rows[:6]).opening_number == 1


@pytest.mark.parametrize("dataset", ["holdout", "declared"])
def test_compare_refuses_reserved_rows_before_any_agent_call(dataset, tmp_path):
    split = traigent.reserve_holdout(_rows(), count=6, seed=3)
    calls: list[str] = []
    func = _agent(calls, _rows())
    options = {"eval_dataset": split.holdout} if dataset == "holdout" else {}

    with pytest.raises(traigent.HoldoutLeakageError, match="score_holdout"):
        func.compare([{"style": "plain"}, {"style": "upper"}], **options)

    assert calls == []
    assert not (tmp_path / "results" / "holdout_openings").exists()


def test_compare_still_runs_on_rows_that_are_not_reserved():
    split = traigent.reserve_holdout(_rows(), count=6, seed=3)
    calls: list[str] = []
    func = _agent(calls, split.search)

    func.compare([{"style": "plain"}, {"style": "upper"}])

    assert len(calls) == 2 * len(split.search.examples)


def _spawn(gate: Path, name: str, expected: int) -> subprocess.Popen[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    return subprocess.Popen(
        [sys.executable, "-c", _SCRIPT, str(gate), name, str(expected)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=gate,
    )


def _outcome(process: subprocess.Popen[str]) -> str:
    out, err = process.communicate(timeout=120)
    assert process.returncode == 0, err[-2000:]
    return re.search(r"OUTCOME (.*)", out)[1]


def test_the_opening_survives_a_restart(tmp_path):
    assert _outcome(_spawn(tmp_path, "a", 1)) == "scored 1"
    assert _outcome(_spawn(tmp_path, "b", 1)) == "refused"
    assert not (tmp_path / "calls-b").exists()


def test_of_two_processes_exactly_one_scores(tmp_path):
    processes = [_spawn(tmp_path, name, 2) for name in ("a", "b")]

    assert sorted(_outcome(p) for p in processes) == ["refused", "scored 1"]
    calls = [path.read_text().count("call") for path in tmp_path.glob("calls-*")]
    assert calls == [6]


# ---- documentation


def test_the_guide_example_runs_offline(tmp_path):
    guide = (REPO / "docs" / "guides" / "holdout.md").read_text(encoding="utf-8")
    example = re.search(r"```python\n(.*?)```", guide, re.DOTALL)[1]
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "example"),
    }
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(example)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "second look refused" in completed.stdout
