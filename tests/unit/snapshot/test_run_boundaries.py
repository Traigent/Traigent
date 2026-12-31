"""Names, state and checks at the edges of what a snapshot may read and store."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import traigent
from tests.unit.snapshot.helpers import WRITE, load_module
from tests.unit.snapshot.test_run_capture import _dataset, _optimized, _run
from traigent.api.types import TrialResult, TrialStatus
from traigent.snapshot import publish_snapshot, verify_snapshot
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.capture import EvaluatorInputs, build_execution_snapshot
from traigent.snapshot.run_capture import PlainSnapshotRun, snapshot_status

pytestmark = pytest.mark.usefixtures("run_env")


def _everything(root: Path) -> bytes:
    return b"".join(
        path.as_posix().encode() + path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    )


# ------------------------------------------- 1. names read from left-out code


def test_no_name_from_uncommitted_code_is_stored(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    suffix = project.agent_file.stem
    agent_name, scorer_name, custom_name = (
        "markagentfn51",
        "markscorer52",
        "markjudge53",
    )
    module_name = f"uncommitted_{suffix}"
    (project.repo / f"{module_name}.py").write_text(
        "from traigent.api.functions import with_usage\n\n"
        f"def {agent_name}(text):\n    return with_usage('YES', total_cost=0.0)\n\n"
        f"def {scorer_name}(output, expected, **_):\n    return 1.0\n\n"
        f"def {custom_name}(func, config, example):\n    return None\n",
        encoding="utf-8",
    )
    module = load_module(project.repo, module_name)
    namespace: dict[str, Any] = {}
    exec("def marksourceless54(*args, **kwargs):\n    return 1.0", namespace)
    try:
        run = traigent.optimize(
            eval_dataset=_dataset(),
            objectives=["accuracy"],
            configuration_space={"temperature": [0.1]},
            scoring_function=getattr(module, scorer_name),
            execution={
                "offline": True,
                "snapshot_store": store,
                "snapshot_uncommitted_files": False,
            },
        )(getattr(module, agent_name))
        _run(run)
        snapshot = build_execution_snapshot(
            agent=getattr(module, agent_name),
            evaluator=EvaluatorInputs(
                custom_evaluator=getattr(module, custom_name),
                scoring_function=namespace["marksourceless54"],
                metric_functions={"chosenmetric": getattr(module, scorer_name)},
            ),
            capture_uncommitted_files=False,
        )
    finally:
        sys.modules.pop(module_name, None)
    publish_snapshot(store, snapshot, **WRITE)
    stored = _everything(tmp_path / "store")
    names = (agent_name, scorer_name, custom_name, "marksourceless54")
    assert [name for name in names if name.encode() in stored] == []
    paths = snapshot.manifest["parts"]
    assert "evaluator/custom_evaluator/evaluator_1.py" in paths
    assert "evaluator/scoring_function/evaluator_2.py" in paths
    # A metric's name is the run option the user passed.
    assert "evaluator/metric/chosenmetric.py" in paths


# ------------------------------------------------- 2. every attribute counts


def _scorer(output: Any = None, expected: Any = None) -> float:
    return 1.0


@pytest.mark.parametrize("name", ["__threshold__", "_traigent_mine", "__private"])
def test_an_attribute_is_stored_whatever_its_name(name: str) -> None:
    states = []
    for threshold in (0.7, 0.9):
        setattr(_scorer, name, threshold)
        try:
            snapshot = build_execution_snapshot(
                evaluator=EvaluatorInputs(scoring_function=_scorer)
            )
        finally:
            delattr(_scorer, name)
        states.append(snapshot.parts["evaluator/scoring_function/scorer.state.json"])
    assert states[0] != states[1]


class _Slotted:
    __slots__ = ("__limit",)

    def __init__(self, limit: float) -> None:
        self.__limit = limit

    def __call__(self, output: Any = None, expected: Any = None) -> float:
        return self.__limit


def test_a_private_slot_is_stored() -> None:
    first, second = (
        build_execution_snapshot(
            evaluator=EvaluatorInputs(metric_functions={"m": _Slotted(limit)})
        )
        for limit in (0.7, 0.9)
    )
    path = "evaluator/metric/m.state.json"
    assert first.parts[path] != second.parts[path]


# ------------------------------------------------ 3. no user code is run

_CALLS: list[str] = []


class _Watched:
    """Records any of its own code that runs."""

    def __init__(self) -> None:
        self.weight = 1.0

    def __getattribute__(self, name: str) -> Any:
        _CALLS.append(f"getattribute {name}")
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> Any:
        _CALLS.append(f"getattr {name}")
        raise AttributeError(name)

    def __repr__(self) -> str:
        _CALLS.append("repr")
        return "watched"

    def __eq__(self, other: object) -> bool:
        _CALLS.append("eq")
        return False

    def __hash__(self) -> int:
        _CALLS.append("hash")
        return 1

    def __call__(self, output: Any = None, expected: Any = None) -> float:
        return 1.0

    def run(self, text: str) -> str:
        return "YES"


class _WithProperty:
    def __init__(self) -> None:
        self.weight = 1.0

    @property
    def func(self) -> Any:
        _CALLS.append("property func")
        return None

    @property
    def __wrapped__(self) -> Any:
        _CALLS.append("property wrapped")
        raise AttributeError

    def __call__(self, output: Any = None, expected: Any = None) -> float:
        return 1.0


def _holding(value: Any) -> Any:
    def scorer(output: Any = None, expected: Any = None) -> float:
        return 1.0 if value is None else 0.0

    return scorer


def _capture_twice(store: LocalDirStore, agent: Any, evaluator: Any, best: Any) -> Any:
    run = PlainSnapshotRun(store)
    trial = TrialResult(
        trial_id="t1",
        config=best,
        metrics={"examples_attempted": 1},
        status=TrialStatus.COMPLETED,
        duration=0.0,
        timestamp=datetime.now(UTC),
    )
    result = SimpleNamespace(
        best_config=best,
        trials=[trial],
        algorithm="RandomSearchOptimizer",
        metadata={"best_trial_id": "t1"},
        optimization_id="run-1",
    )
    run.capture_s0(
        dataset=_dataset(),
        configuration_space={"k": [1]},
        agent=agent,
        evaluator=evaluator,
        offline=True,
        settings={"algorithm": "random", "options": {"default_config": best}},
    )
    return run.end_link(result)


def test_capture_runs_no_code_of_the_objects_it_reads(store: LocalDirStore) -> None:
    watched = _Watched()
    evaluator = EvaluatorInputs(
        custom_evaluator=watched,
        scoring_function=_holding(watched),
        metric_functions={"m": _WithProperty()},
    )
    best = {"k": watched}
    agent = watched.run
    _CALLS.clear()
    link = _capture_twice(store, agent, evaluator, best)
    calls = list(_CALLS)
    assert calls == []
    assert link is not None
    reasons = link[2]
    assert {
        "AGENT_STATE_UNAVAILABLE",
        "EVALUATOR_NOT_CAPTURED",
        "CONFIG_SPACE_NOT_CAPTURED",
        "TRIALS_NOT_CAPTURED",
        "SETTINGS_NOT_CAPTURED",
    } <= set(reasons)


def test_an_object_used_as_the_agent_runs_no_code() -> None:
    watched = _Watched()
    _CALLS.clear()
    build_execution_snapshot(agent=watched, agent_id="support")
    calls = list(_CALLS)
    assert calls == []


def test_a_property_is_not_called_and_the_rest_is_stored() -> None:
    _CALLS.clear()
    snapshot = build_execution_snapshot(
        evaluator=EvaluatorInputs(metric_functions={"m": _WithProperty()})
    )
    assert _CALLS == []
    assert b"weight" in snapshot.parts["evaluator/metric/m.state.json"]


# ------------------------------------------- 4. limits are read at both ends


def test_a_limit_changed_during_the_run_is_reported(
    project: Any, store: LocalDirStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    project.module.HOOK = lambda: monkeypatch.setenv("TRAIGENT_VENDOR_MAX_RETRIES", "5")
    result = _run(_optimized(project, store))
    assert "INPUT_CHANGED_DURING_RUN" in result.snapshot_reasons


# ---------------------------------------------- 5. a winner without trials


@pytest.mark.parametrize(
    ("config", "trials", "reported"),
    [
        ({"k": 1}, [], True),
        ({"k": object()}, [], True),
        (None, [], False),
    ],
)
def test_a_winner_without_trials_is_reported(
    store: LocalDirStore, config: Any, trials: list[Any], reported: bool
) -> None:
    snapshot = build_execution_snapshot(config=config, trials=trials)
    assert ("TRIALS_NOT_CAPTURED" in snapshot_status(snapshot)[1]) is reported
    publish_snapshot(store, snapshot, **WRITE)
    checked = verify_snapshot(store, snapshot.manifest_digest)
    assert ("TRIALS_NOT_CAPTURED" in checked.reasons) is reported
