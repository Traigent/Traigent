"""CallbackManager rejects non-callback entries at registration (#3116)."""

from __future__ import annotations

import pytest

import traigent
from traigent.utils.callbacks import CallbackManager, OptimizationCallback


# --- #3116 -----------------------------------------------------------------
class _Good(OptimizationCallback):
    def on_optimization_start(self, config_space, objectives, algorithm):
        pass

    def on_trial_start(self, trial_number, config):
        pass

    def on_trial_complete(self, trial, progress):
        pass

    def on_optimization_complete(self, result):
        pass


def test_manager_rejects_non_callback_at_registration() -> None:
    with pytest.raises(TypeError, match="no lifecycle hook") as none_error:
        CallbackManager([None])  # type: ignore[list-item]
    assert none_error.value.__notes__ == ["Received type: NoneType"]
    mgr = CallbackManager([_Good()])
    with pytest.raises(TypeError, match="no lifecycle hook") as object_error:
        mgr.add_callback(object())  # type: ignore[arg-type]
    assert object_error.value.__notes__ == ["Received type: object"]
    with pytest.raises(TypeError, match="no lifecycle hook") as function_error:
        mgr.add_callback(lambda *a: None)  # type: ignore[arg-type]
    assert function_error.value.__notes__ == ["Received type: function"]
    assert len(mgr.callbacks) == 1


def test_manager_still_accepts_a_partial_callback() -> None:
    """A callback with some hooks is skipped per missing hook, not rejected."""

    class _Partial:
        def on_trial_complete(self, trial, progress):
            pass

    mgr = CallbackManager([_Partial()])  # type: ignore[list-item]
    mgr.on_optimization_start({}, ["a"], "g")
    assert mgr.get_failure_summary()["total_failures"] == 0


def test_manager_accepts_valid_callback() -> None:
    mgr = CallbackManager([_Good()])
    mgr.add_callback(_Good())
    mgr.on_optimization_start({}, ["a"], "g")
    assert mgr.get_failure_summary()["total_failures"] == 0


def test_a_run_refuses_a_callback_with_only_some_hooks() -> None:
    """Only ``CallbackManager`` accepts a partial callback; the changelog says so."""

    class Partial:
        def on_trial_complete(self, *args, **kwargs):
            """The only hook."""

    CallbackManager([Partial()])
    agent = traigent.optimize(
        eval_dataset=[{"input": {"q": "a"}, "output": "x"}],
        objectives=["accuracy"],
        configuration_space={"x": [1]},
        offline=True,
    )(lambda q: "x")
    with pytest.raises(TypeError, match="lacks"):
        agent.optimize_sync(callbacks=[Partial()])
