"""A "complete" snapshot describes the run it was taken from, or says what it lacks."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tests.unit.snapshot import helpers
from tests.unit.snapshot.test_run_capture import _build, _dataset, _optimized, _run
from traigent.api.types import TrialResult, TrialStatus
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.snapshot import capture, load_snapshot, verify_snapshot
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.capture import EvaluatorInputs, build_execution_snapshot
from traigent.snapshot.run_capture import snapshot_status
from traigent.utils.example_id import TRIAL_ROW_INDICES_ATTR

pytestmark = pytest.mark.usefixtures("run_env")


def _end(store: Any, result: Any) -> Any:
    return load_snapshot(store, result.snapshot_ref.manifest_digest)


def _part(snapshot: Any, path: str) -> Any:
    return json.loads(snapshot.parts[path])


def _rows(snapshot: Any) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in snapshot.parts["trials/trials.jsonl"].decode().splitlines()
    ]


# ------------------------------------------------------------ 1. typed values


def test_a_range_and_two_choices_are_stored_differently() -> None:
    ranged = build_execution_snapshot(config_space={"k": (1, 9)})
    chosen = build_execution_snapshot(config_space={"k": [1, 9]})
    assert (
        ranged.parts[capture.CONFIG_SPACE_PATH]
        != chosen.parts[capture.CONFIG_SPACE_PATH]
    )


def test_the_configuration_space_is_rebuilt_with_types_and_order() -> None:
    from traigent.snapshot import rebuild_config_space

    space = {
        "zeta": (1, 9),
        "alpha": [1, 9],
        "floats": (1.0, 9.0),
        "stepped": {"type": "int", "low": 1, "high": 9, "step": 2},
        "logged": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
        "flags": [True, False, 1, 0.0, None, "1"],
        "nested": [(1, 2), [1, 2], {"__tuple__": [1]}, {"__dict__": 2}],
    }
    rebuilt = rebuild_config_space(build_execution_snapshot(config_space=space))
    assert repr(rebuilt) == repr(space)


@pytest.mark.parametrize(
    "value", [{1: "a"}, {"k": float("nan")}, {"k": {1, 2}}, {"k": b"x"}]
)
def test_a_value_that_cannot_be_stored_faithfully_is_unavailable(value: Any) -> None:
    snapshot = build_execution_snapshot(config_space={"p": [value]}, config=value)
    unavailable = dict(snapshot.unavailable())
    assert unavailable[capture.CONFIG_SPACE_PATH] == "NOT_SERIALIZABLE"
    assert unavailable[capture.CONFIG_PATH] == "NOT_SERIALIZABLE"


def test_dataset_inputs_keep_tuples_and_key_order() -> None:
    from traigent.snapshot import decode_value

    dataset = Dataset([EvaluationExample({"z": (1, 2), "a": 1}, (3,))], name="d")
    snapshot = build_execution_snapshot(dataset=dataset)
    row = decode_value(json.loads(snapshot.parts[capture.DATASET_PATH]))
    assert repr(row["input"]) == repr({"z": (1, 2), "a": 1})
    assert row["expected"] == (3,)


def test_a_rebuilt_run_suggests_the_same_first_ten_configurations(
    project: Any, store: LocalDirStore
) -> None:
    from traigent.optimizers.random import RandomSearchOptimizer
    from traigent.snapshot import rebuild_config_space, rebuild_settings

    space = {
        "zeta": (1, 9),
        "temperature": (0.0, 1.0),
        "model": ["a", "b"],
        "k": {"type": "int", "low": 1, "high": 30, "step": 3},
    }
    result = _run(
        _optimized(
            project,
            store,
            default_config={"zeta": 3, "model": "a", "temperature": 0.5, "k": 4},
        ),
        configuration_space=space,
        algorithm="random",
        max_trials=4,
    )
    end = _end(store, result)
    settings = rebuild_settings(end)
    assert repr(rebuild_config_space(end)) == repr(space)
    assert settings["options"]["default_config"]["zeta"] == 3

    def first_ten(candidate: Any, seed: int) -> list[str]:
        optimizer = RandomSearchOptimizer(
            candidate, ["accuracy"], max_trials=20, random_seed=seed
        )
        return [repr(optimizer.suggest_next_trial([])) for _ in range(10)]

    assert first_ten(rebuild_config_space(end), settings["random_seed"]) == first_ten(
        space, 7
    )


# -------------------------------------------------------------- 2. evaluators


def _threshold_scorer(threshold: Any) -> Any:
    def scorer(output: Any, expected: Any) -> float:
        return float(threshold > 0.8)

    return scorer


class _Judge:
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def score(self, output: Any, expected: Any) -> float:
        return float(self.threshold > 0.8)


def _default_scorer(threshold: float) -> Any:
    def scorer(output: Any, expected: Any, limit: float = threshold) -> float:
        return float(limit > 0.8)

    return scorer


def _partial_scorer(threshold: float) -> Any:
    import functools

    return functools.partial(_compare, threshold=threshold)


def _compare(output: Any, expected: Any, *, threshold: float) -> float:
    return float(threshold > 0.8)


def _attribute_scorer(threshold: float) -> Any:
    def scorer(output: Any, expected: Any) -> float:
        return float(scorer.threshold > 0.8)  # type: ignore[attr-defined]

    scorer.threshold = threshold  # type: ignore[attr-defined]
    return scorer


_FACTORIES = {
    "closure": _threshold_scorer,
    "default": _default_scorer,
    "partial": _partial_scorer,
    "attribute": _attribute_scorer,
    "instance": lambda t: _Judge(t).score,
}
_ROLES = {
    "scoring_function": lambda f: EvaluatorInputs(scoring_function=f),
    "metric": lambda f: EvaluatorInputs(metric_functions={"m": f}),
    "custom_evaluator": lambda f: EvaluatorInputs(custom_evaluator=f),
}


def _evaluator_parts(snapshot: Any) -> dict[str, bytes]:
    return {
        path: data
        for path, data in snapshot.parts.items()
        if path.startswith("evaluator/")
    }


@pytest.mark.parametrize("factory", sorted(_FACTORIES))
@pytest.mark.parametrize("role", sorted(_ROLES))
def test_evaluator_state_is_stored(factory: str, role: str) -> None:
    first, second = (
        build_execution_snapshot(evaluator=_ROLES[role](_FACTORIES[factory](t)))
        for t in (0.7, 0.9)
    )
    assert _evaluator_parts(first) != _evaluator_parts(second)
    # Helper files are every project module this process loaded; only the
    # evaluator's own parts are under test.
    assert not [
        path
        for path, _ in first.unavailable()
        if path.startswith("evaluator/") and not path.startswith("evaluator/source/")
    ]


def test_evaluator_state_that_cannot_be_stored_is_reported() -> None:
    snapshot = build_execution_snapshot(
        evaluator=EvaluatorInputs(scoring_function=_threshold_scorer(object()))
    )
    assert "EVALUATOR_NOT_CAPTURED" in snapshot_status(snapshot)[1]


def test_a_secret_in_evaluator_state_is_not_stored() -> None:
    key = "AK" + "IA" + "Q7" * 8
    snapshot = build_execution_snapshot(
        evaluator=EvaluatorInputs(scoring_function=_threshold_scorer(key))
    )
    stored = key.encode() in b"".join(snapshot.parts.values())
    assert not stored
    assert "SECRET_DETECTED" in snapshot_status(snapshot)[1]


# ------------------------------------------------------- 3. helper collisions


def test_two_helpers_with_one_stored_path_are_both_kept(tmp_path: Path) -> None:
    functions = []
    for index in (1, 2):
        repo = tmp_path / f"repo{index}"
        repo.mkdir()
        (repo / "scoring.py").write_text(
            f"def scorer(output, expected):\n    return {index}.0\n", encoding="utf-8"
        )
        helpers.git(repo, "init", "-q")
        functions.append(_load_as(repo / "scoring.py", f"collide_scoring_{index}"))
    try:
        snapshot = build_execution_snapshot(
            evaluator=EvaluatorInputs(
                metric_functions={
                    "a": functions[0].scorer,
                    "b": functions[1].scorer,
                }
            )
        )
    finally:
        for index in (1, 2):
            sys.modules.pop(f"collide_scoring_{index}", None)
    sources = sorted(
        data
        for path, data in snapshot.parts.items()
        if path.startswith("evaluator/source/")
    )
    assert len(sources) == 2 and b"1.0" in sources[0] and b"2.0" in sources[1]


def _load_as(path: Path, name: str) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------- 4. algorithm


def test_the_requested_and_the_run_algorithm_are_both_stored(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store), algorithm="auto")
    settings = _part(_end(store, result), capture.SETTINGS_PATH)
    assert (settings["algorithm"], settings["algorithm_ran"]) == ("auto", "random")
    assert result.snapshot_reasons == ()


# -------------------------------------------------------------- 5. late change


def _change(project: Any, target: str, monkeypatch: Any, state: dict[str, Any]) -> None:
    if target == "lockfile":
        (project.repo / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    elif target == "commit":
        helpers.git(project.repo, "commit", "-q", "--allow-empty", "-m", "during")
    elif target == "packages":
        monkeypatch.setattr(capture, "_installed_packages", lambda: {"new": "1"})
    elif target == "settings":
        state["default_config"]["temperature"] = 0.2
    else:
        (project.repo / "requirements.txt").write_text("x==2\n", encoding="utf-8")


@pytest.mark.parametrize(
    "target", ["lockfile", "commit", "packages", "settings", "requirements"]
)
def test_a_change_during_the_run_is_reported(
    project: Any, store: LocalDirStore, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    state: dict[str, Any] = {"default_config": {"temperature": 0.1}}
    optimized = _optimized(project, store, default_config=state["default_config"])
    project.module.HOOK = lambda: _change(
        project,
        target,
        monkeypatch,
        {"default_config": optimized.default_config},
    )
    result = _run(optimized)
    assert "INPUT_CHANGED_DURING_RUN" in result.snapshot_reasons
    end = _end(store, result)
    assert "INPUT_CHANGED_DURING_RUN" in snapshot_status(end)[1]


def test_a_store_in_the_project_and_files_the_run_writes_are_not_a_change(
    project: Any,
) -> None:
    inside = LocalDirStore(project.repo / "snapshots")
    project.module.HOOK = lambda: (project.repo / "out.log").write_text(
        "x", encoding="utf-8"
    )
    result = _run(_optimized(project, inside))
    assert "INPUT_CHANGED_DURING_RUN" not in result.snapshot_reasons


# ------------------------------------------------------- 6. one completeness


@pytest.mark.parametrize("builtin", [True, False])
@pytest.mark.parametrize("seed", [7, None])
def test_verify_and_the_result_agree_on_completeness(
    project: Any, store: LocalDirStore, builtin: bool, seed: int | None
) -> None:
    result = _run(_optimized(project, store, builtin=builtin), random_seed=seed)
    for ref, status, reasons in (
        (
            result.snapshot_start_ref,
            result.snapshot_start_status,
            result.snapshot_start_reasons,
        ),
        (result.snapshot_ref, result.snapshot_status, result.snapshot_reasons),
    ):
        report = verify_snapshot(store, ref.manifest_digest)
        assert report.integrity == "ok"
        assert (report.completeness, report.reasons) == (status, reasons)


# ------------------------------------------------------------------ 7. trials


def _many(count: int) -> Dataset:
    return Dataset(
        [EvaluationExample({"text": f"q{i}"}, "YES") for i in range(count)], name="d"
    )


def test_trials_name_their_examples_status_and_winner(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store, dataset=_many(3)))
    rows = _rows(_end(store, result))
    assert [row["examples"] for row in rows] == [[0, 1, 2], [0, 1, 2]]
    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert [row["selected"] for row in rows].count(True) == 1
    winner = next(row for row in rows if row["selected"])
    assert winner["trial_id"] == result.metadata["best_trial_id"]
    assert result.snapshot_reasons == ()


def test_a_trial_cut_short_by_the_sample_budget_names_only_its_rows(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store, dataset=_many(3)), max_total_examples=4)
    rows = _rows(_end(store, result))
    assert [row["examples"] for row in rows] == [[0, 1, 2], [0]]


# ------------------------------------------------- 8. callbacks and env limits


def test_a_user_callback_is_reported(project: Any, store: LocalDirStore) -> None:
    from traigent.utils.callbacks import OptimizationCallback

    class Stop(OptimizationCallback):
        def on_optimization_start(self, *_: Any, **__: Any) -> None: ...
        def on_trial_start(self, *_: Any, **__: Any) -> None: ...
        def on_trial_complete(self, *_: Any, **__: Any) -> None: ...
        def on_optimization_complete(self, *_: Any, **__: Any) -> None: ...

    result = _run(_optimized(project, store), callbacks=[Stop()])
    assert result.snapshot_reasons == ("SETTINGS_NOT_CAPTURED",)


def test_the_sdk_progress_display_is_not_reported(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store), progress_bar=True)
    assert result.snapshot_reasons == ()


def test_limits_from_the_environment_are_stored_as_values(
    project: Any, store: LocalDirStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "$12.5")
    monkeypatch.setenv("TRAIGENT_FALLBACK_TRIAL_LIMIT", "33")
    monkeypatch.setenv("SOME_OTHER_VARIABLE", "ENV-CANARY")
    result = _run(_optimized(project, store))
    end = _end(store, result)
    limits = _part(end, capture.SETTINGS_PATH)["limits"]
    assert limits["run_cost_limit_usd"] == 12.5
    assert limits["fallback_trial_limit"] == 33
    assert b"ENV-CANARY" not in b"".join(end.parts.values())


# -------------------------------------------------------- 9. install metadata


def test_install_metadata_is_stored(project: Any) -> None:
    files = {
        "pyproject.toml": "[project]\n",
        "setup.cfg": "[metadata]\n",
        "setup.py": "pass\n",
        "requirements.txt": "x==1\n",
        "requirements-dev.txt": "y==1\n",
        "requirements/base.txt": "z==1\n",
    }
    for name, text in files.items():
        path = project.repo / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    snapshot = _build(project)
    for name, text in files.items():
        assert snapshot.parts[f"environment/project/{name}"] == text.encode()


def test_install_metadata_holding_a_credential_is_not_stored(project: Any) -> None:
    password = "pw-" + "Zq81" * 3  # pragma: allowlist secret
    url = "https://user:" + password + "@index.example.invalid/simple"
    (project.repo / "requirements.txt").write_text(
        f"--extra-index-url {url}\n", encoding="utf-8"
    )
    snapshot = _build(project)
    stored = password.encode() in b"".join(snapshot.parts.values())
    assert not stored
    assert "SECRET_DETECTED" in snapshot_status(snapshot)[1]


def test_an_optimized_function_keeps_its_own_state_out_of_the_agents(
    project: Any, store: LocalDirStore
) -> None:
    snapshot = build_execution_snapshot(agent=_optimized(project, store))
    assert json.loads(snapshot.parts[capture.BOUND_STATE_PATH]) == {}


def test_a_winner_that_is_no_stored_trial_is_reported() -> None:
    trial = TrialResult(
        trial_id="t1",
        config={"k": 1},
        metrics={},
        status=TrialStatus.COMPLETED,
        duration=0.0,
        timestamp=datetime.now(UTC),
    )
    snapshot = build_execution_snapshot(
        dataset=_dataset(),
        trials=[trial],
        selected_trial_id="elsewhere",
        winner_expected=True,
    )
    assert _rows(snapshot)[0]["selected"] is None
    assert "TRIALS_NOT_CAPTURED" in snapshot_status(snapshot)[1]


# ------------------------------------------------------------ trial scores


def _trial(trial_id: str, metrics: dict[str, Any]) -> TrialResult:
    """A trial whose evaluated rows are known, so only its scores can be a gap."""
    trial = TrialResult(
        trial_id=trial_id,
        config={"k": 1},
        metrics=metrics,
        status=TrialStatus.COMPLETED,
        duration=0.0,
        timestamp=datetime.now(UTC),
        metadata={"example_results": [None]},
    )
    setattr(trial, TRIAL_ROW_INDICES_ATTR, [0])
    return trial


def test_the_end_snapshot_holds_the_scores_of_the_result(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store))

    stored = {row["trial_id"]: row["metrics"] for row in _rows(_end(store, result))}

    assert stored == {trial.trial_id: trial.metrics for trial in result.trials}
    assert all("accuracy" in metrics for metrics in stored.values())
    assert all(list(metrics) == sorted(metrics) for metrics in stored.values())
    assert "TRIALS_NOT_CAPTURED" not in result.snapshot_reasons


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, "high"])
def test_a_score_that_is_not_a_finite_number_is_null_and_reported(value: Any) -> None:
    trials = [
        _trial("a", {"z": 1, "accuracy": value, "passed": True}),
        _trial("b", {"accuracy": 0.5}),
        _trial("c", {}),
    ]
    snapshot = build_execution_snapshot(trials=trials, selected_trial_id="b")

    assert [row["metrics"] for row in _rows(snapshot)] == [
        {"accuracy": None, "passed": True, "z": 1},
        {"accuracy": 0.5},
        {},
    ]
    assert "TRIALS_NOT_CAPTURED" in snapshot_status(snapshot)[1]


def test_a_trial_without_scores_is_not_a_gap() -> None:
    trials = [_trial("a", {"accuracy": 1.0}), _trial("b", {})]
    snapshot = build_execution_snapshot(trials=trials, selected_trial_id="a")
    assert "TRIALS_NOT_CAPTURED" not in snapshot_status(snapshot)[1]


def test_a_score_name_holding_a_credential_is_not_stored() -> None:
    name = "AKIA" + "ABCDEFGHIJKLMNOP"
    trials = [_trial("a", {name: 0.25, "accuracy": 1.0})]
    snapshot = build_execution_snapshot(trials=trials, selected_trial_id="a")

    assert [row["metrics"] for row in _rows(snapshot)] == [
        {"redacted-1": 0.25, "accuracy": 1.0}
    ]
    assert name.encode() not in b"".join(snapshot.parts.values())
    assert "SECRET_DETECTED" in snapshot_status(snapshot)[1]
