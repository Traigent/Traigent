"""Rerun from a restored folder: ``load_inputs`` and ``traigent snapshot-diff``."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import traigent
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import WRITE
from tests.unit.snapshot.test_run_links import _Backend
from traigent.cli.main import cli
from traigent.core import run_snapshot_links
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot import (
    build_execution_snapshot,
    load_snapshot,
    lookup_run,
    publish_snapshot,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.capture import serialize_example
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.diff import _compare_part, _folder_shift, compare_snapshots
from traigent.snapshot.inputs import InputsError, _rows, _settings_gaps, load_inputs
from traigent.snapshot.lineage import read_checkout_parent
from traigent.snapshot.manifest import canonical_manifest_bytes, digest_of
from traigent.snapshot.run_capture import run_settings
from traigent.snapshot.runs import record_run_snapshot
from traigent.snapshot.store import blob_key, manifest_key
from traigent.snapshot.values import encode_value

_AGENT = """\
import traigent
from traigent.api.functions import with_usage


def make(prefix):
    def run(text):
        config = traigent.get_config()
        value = config["temperature"] * config["k"] * len(text)
        text = "1" if value > 2.0 else prefix
        return with_usage(text, total_cost=0.0)

    return run


run = make("0")
"""
_SCORER = """\
def scorer(output, expected):
    text = output["text"] if isinstance(output, dict) else output
    return 1.0 if text == expected else 0.0
"""
_ROWS = [({"text": "secret-row-one"}, "1"), ({"text": "b"}, "0")]
_SPACE: dict[str, Any] = {"temperature": (0.0, 2.0), "k": [1, 2, 3]}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "100.0")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")
    monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)


def _project(
    root: Path,
    name: str,
    *,
    agent: str = _AGENT,
    scorer: str = _SCORER,
    lock: str = "version = 1\n",
    metadata: str = "[project]\nname = 'p'\n",
) -> tuple[Any, Any]:
    """A project folder outside git; its freshly loaded agent and scorer."""
    repo = root / name
    repo.mkdir()
    (repo / "rerun_agent.py").write_text(agent, encoding="utf-8")
    (repo / "rerun_scorer.py").write_text(scorer, encoding="utf-8")
    (repo / "uv.lock").write_text(lock, encoding="utf-8")
    (repo / "pyproject.toml").write_text(metadata, encoding="utf-8")
    return _load_project(repo)


def _load_project(repo: Path) -> tuple[Any, Any]:
    for module in ("rerun_agent", "rerun_scorer"):
        sys.modules.pop(module, None)
    return (
        helpers.load_module(repo, "rerun_agent"),
        helpers.load_module(repo, "rerun_scorer"),
    )


@pytest.fixture(autouse=True)
def _unload() -> Iterator[None]:
    yield
    for module in ("rerun_agent", "rerun_scorer"):
        sys.modules.pop(module, None)


def _optimize(
    store: LocalDirStore,
    modules: tuple[Any, Any],
    *,
    prompt: str = "be brief",
    tool: str = "{}",
    state: str | None = None,
    rows: list[tuple[dict[str, str], str]] = _ROWS,
    space: dict[str, Any] = _SPACE,
    seed: int = 7,
    snapshot_uncommitted_files: bool = True,
    **decorator: Any,
) -> Any:
    agent_module, scorer_module = modules
    agent = agent_module.run if state is None else agent_module.make(state)
    declare_agent_assets(
        agent, prompts={"system": prompt}, tool_definitions={"search": tool}
    )
    return traigent.optimize(
        eval_dataset=Dataset([EvaluationExample(i, o) for i, o in rows]),
        objectives=["accuracy"],
        configuration_space=space,
        scoring_function=scorer_module.scorer,
        execution={
            "offline": True,
            "snapshot_store": store,
            "snapshot_uncommitted_files": snapshot_uncommitted_files,
        },
        **decorator,
    )(agent).optimize_sync(algorithm="random", random_seed=seed, max_trials=3)


def _diff(store: LocalDirStore, left: str, right: str) -> dict[str, str]:
    groups = compare_snapshots(load_snapshot(store, left), load_snapshot(store, right))
    return {group.group: group.status for group in groups}


def _trials(result: Any) -> list[Any]:
    return [[t.config, t.metrics["accuracy"]] for t in result.trials]


# -- end to end ----------------------------------------------------------------

_FIRST = """\
import json, sys
sys.path.insert(0, sys.argv[1])
import traigent
from rerun_agent import run
from rerun_scorer import scorer
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot.backends import LocalDirStore
from traigent.evaluators.base import Dataset, EvaluationExample

declare_agent_assets(run, prompts={"system": "be brief"}, tool_definitions={})
rows = [EvaluationExample({"text": t}, "1") for t in ("a", "bbbb")]
result = traigent.optimize(
    eval_dataset=Dataset(rows),
    objectives=["accuracy"],
    configuration_space={"temperature": (0.0, 2.0), "k": [1, 2, 3]},
    scoring_function=scorer,
    execution={"offline": True, "snapshot_store": LocalDirStore(sys.argv[2])},
)(run).optimize_sync(algorithm="random", random_seed=7, max_trials=4)
print("OUT", json.dumps([result.optimization_id,
    [[t.config, t.metrics["accuracy"]] for t in result.trials]]))
"""
_GUIDE = Path(__file__).parents[3] / "docs/user-guide/execution-snapshot.md"


def _guide_block(heading: str) -> str:
    """The Python block under ``heading`` of the guide."""
    section = _GUIDE.read_text(encoding="utf-8").split(f"\n{heading}\n")[1]
    return section.split("```python\n")[1].split("```")[0]


def _guide_rerun() -> str:
    """The guide's "Rerun a restored run" script, run as written."""
    return (
        "import sys, json\nsys.path.insert(0, sys.argv[1])\n"
        + _guide_block("### Rerun a restored run")
        + """
assert inputs.edited == () and inputs.gaps == ()
print("OUT", json.dumps([result.optimization_id,
    [[t.config, t.metrics["accuracy"]] for t in result.trials]]))
"""
    )


def _python(script: str, *args: str, cwd: Path) -> list[Any]:
    """Run ``script`` in a new process; the values it printed."""
    done = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        cwd=cwd,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (line,) = [x for x in done.stdout.splitlines() if x.startswith("OUT ")]
    return json.loads(line.removeprefix("OUT "))


@pytest.mark.timeout(1500)
def test_restore_by_run_id_offline_and_rerun_gives_the_same_trials(
    tmp_path: Path,
) -> None:
    _project(tmp_path, "project")
    store = LocalDirStore(tmp_path / "store")
    run_id, first = _python(
        _FIRST,
        str(tmp_path / "project"),
        str(tmp_path / "store"),
        cwd=tmp_path,
    )
    restored = tmp_path / "restored"
    done = CliRunner().invoke(
        cli,
        ["checkout", run_id, "--store", store.locator(), "--to", str(restored)],
    )
    assert done.exit_code == 0 or done.exit_code == 3, done.output
    assert "run index of your storage was used" in done.output

    project = tmp_path / "project"
    shutil.copy(project / "rerun_agent.py", project / "my_agent.py")
    shutil.copy(project / "rerun_scorer.py", project / "my_scorer.py")
    with (project / "my_agent.py").open("a", encoding="utf-8") as code:
        code.write("agent = run\n")

    other_id, second = _python(_guide_rerun(), str(project), cwd=restored)

    assert other_id != run_id
    assert second == first
    assert len({json.dumps(config) for config, _ in first}) == 4
    assert len({score for _, score in first}) > 1


# -- load_inputs ---------------------------------------------------------------


@pytest.fixture
def restored(tmp_path: Path) -> Path:
    store = LocalDirStore(tmp_path / "store")
    result = _optimize(
        store, _project(tmp_path, "project"), state="0", cost_approved=True
    )
    checkout_snapshot(
        result.optimization_id, store=store.locator(), to=tmp_path / "restored"
    )
    return tmp_path / "restored"


def test_inputs_are_python_values_with_their_types(restored: Path) -> None:
    inputs = load_inputs(restored)

    assert inputs.configuration_space == _SPACE
    assert type(inputs.configuration_space["temperature"]) is tuple
    assert list(inputs.configuration_space) == ["temperature", "k"]
    assert [(e.input_data, e.expected_output) for e in inputs.dataset.examples] == (
        _ROWS
    )
    assert (inputs.algorithm, inputs.random_seed, inputs.max_trials) == (
        "random",
        7,
        3,
    )
    assert inputs.declared_assets == {
        "prompts": {"system": "be brief"},
        "tool_definitions": {"search": "{}"},
    }
    assert inputs.agent_state == {"closure": {"prefix": "0"}}
    assert inputs.best_config is not None
    assert inputs.edited == () and inputs.gaps == ()
    assert any("your code" in line for line in inputs.missing)
    assert inputs.decorator_kwargs()["offline"] is True
    assert inputs.optimize_kwargs()["random_seed"] == 7
    assert inputs.settings["options"]["cost_approved"] is True
    assert "cost_approved" not in inputs.optimize_kwargs()
    assert any("cost approval" in line for line in inputs.missing)


_PLAIN_AGENT = """\
import traigent
from traigent.api.functions import with_usage


def run(text):
    config = traigent.get_config()
    value = config["temperature"] * config["k"] * len(text)
    return with_usage("1" if value > 2.0 else "0", total_cost=0.0)
"""


def _missing_after_a_run(tmp_path: Path, **project: str) -> tuple[str, ...]:
    store = LocalDirStore(tmp_path / "store")
    state = None if "agent" in project else "STATECANARY"
    result = _optimize(store, _project(tmp_path, "project", **project), state=state)
    checkout_snapshot(
        result.optimization_id, store=store.locator(), to=tmp_path / "restored"
    )
    return load_inputs(tmp_path / "restored").missing


def test_inputs_say_that_carried_values_are_not_applied(tmp_path: Path) -> None:
    scorer = _SCORER.replace("expected):", 'expected, mark="SCORERCANARY"):')

    missing = _missing_after_a_run(tmp_path, scorer=scorer)

    agent = [line for line in missing if "inputs.agent_state" in line]
    scorers = [line for line in missing if "inputs.evaluator_state" in line]
    assert len(agent) == 1 and len(scorers) == 1
    assert scorers[0].startswith("evaluator/")
    assert "the snapshot holds values" in agent[0]
    assert "the snapshot holds values" in scorers[0]
    assert "are not applied" in agent[0]
    assert "are not applied" in scorers[0]
    assert "CANARY" not in "".join(missing)


def test_inputs_say_when_carried_values_come_from_an_edited_file(
    restored: Path,
) -> None:
    path = restored / "agent" / "bound_state.json"
    path.write_text('{"closure": {"prefix": "EDITEDCANARY"}}', encoding="utf-8")

    inputs = load_inputs(restored)

    lines = [line for line in inputs.missing if "inputs.agent_state" in line]
    assert len(lines) == 1
    assert lines[0].startswith("the restored agent/bound_state.json (edited) holds")
    assert "CANARY" not in lines[0]
    with pytest.warns(UserWarning) as caught:
        inputs.decorator_kwargs()
    (warning,) = caught
    assert str(warning.message) == (
        "these restored files were edited: agent/bound_state.json"
    )


def test_inputs_say_nothing_about_empty_carried_values(tmp_path: Path) -> None:
    missing = _missing_after_a_run(tmp_path, agent=_PLAIN_AGENT)

    assert not [line for line in missing if "_state" in line]


def test_restored_rows_are_the_rows_that_were_captured() -> None:
    plain = EvaluationExample({"text": "a", "pair": (1, 2)}, "1", {"example_id": "x"})
    named = EvaluationExample({"text": "b"}, None, {"id": "kept in metadata"})
    vars(named)["id"] = "row-7"  # not a field: set by the caller's own code
    rows = [serialize_example(example) for example in (plain, named)]
    stored = b"".join(json.dumps(encode_value(row)).encode() + b"\n" for row in rows)

    restored = _rows(stored)

    assert [serialize_example(example) for example in restored.examples] == rows


def test_loading_runs_and_imports_nothing_from_the_folder(restored: Path) -> None:
    (restored / "agent" / "callable.py").write_text("raise SystemExit(9)\n")
    before = set(sys.modules)

    load_inputs(restored)

    assert not [
        name
        for name in set(sys.modules) - before
        if str(restored) in str(getattr(sys.modules[name], "__file__", ""))
    ]


def test_an_edited_file_is_loaded_and_named(restored: Path) -> None:
    path = restored / "config" / "config_space.json"
    path.write_text('{"k":[5]}', encoding="utf-8")

    inputs = load_inputs(restored)

    assert inputs.edited == ("config/config_space.json",)
    assert inputs.configuration_space == {"k": [5]}


def test_using_an_edited_folder_warns_once_and_names_the_files(
    restored: Path,
) -> None:
    (restored / "config" / "config_space.json").write_text('{"k":[5]}')
    inputs = load_inputs(restored)

    for call in (inputs.decorator_kwargs, inputs.optimize_kwargs):
        with pytest.warns(UserWarning) as caught:
            call()
        (warning,) = caught
        assert "config/config_space.json" in str(warning.message)


def test_a_limit_set_differently_now_is_a_gap_by_name_only(
    restored: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "7.5")

    inputs = load_inputs(restored)

    assert inputs.gaps == ("limit run_cost_limit_usd",)
    with pytest.raises(InputsError, match="run_cost_limit_usd"):
        inputs.optimize_kwargs()


def test_unreadable_and_deleted_files_are_listed(restored: Path) -> None:
    (restored / "config" / "config_space.json").write_text("{not json")
    (restored / "dataset" / "examples.jsonl").unlink()

    inputs = load_inputs(restored)

    assert {"config/config_space.json", "dataset/examples.jsonl"} <= set(inputs.gaps)
    assert inputs.configuration_space is None and inputs.dataset is None
    assert any("could not be read" in line for line in inputs.missing)
    assert any("no longer there" in line for line in inputs.missing)
    with pytest.raises(InputsError, match="dataset/examples.jsonl"):
        inputs.decorator_kwargs()
    with pytest.raises(InputsError, match="accept_gaps"):
        inputs.optimize_kwargs()
    assert "eval_dataset" not in inputs.decorator_kwargs(accept_gaps=True)


def test_a_link_out_of_the_folder_is_not_read(restored: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text('{"k":[9]}', encoding="utf-8")
    path = restored / "config" / "config_space.json"
    path.unlink()
    path.symlink_to(outside)

    assert load_inputs(restored).configuration_space is None


def test_a_changed_manifest_is_refused(restored: Path) -> None:
    path = restored / "traigent-manifest.json"
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(InputsError, match="not a readable checkout"):
        load_inputs(restored)


def test_the_readme_shows_how_to_load(restored: Path) -> None:
    text = (restored / "README.md").read_text(encoding="utf-8")

    assert "load_inputs(" in text and "optimize_kwargs()" in text
    assert "Algorithm that ran: `random`" in text


def test_a_connected_random_run_is_rerun_without_accepting_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRAIGENT_OFFLINE_MODE")
    monkeypatch.delenv("TRAIGENT_OFFLINE", raising=False)
    monkeypatch.delenv("TRAIGENT_REQUIRE_CLOUD", raising=False)
    monkeypatch.chdir(tmp_path)

    def no_network(*_args: Any) -> None:
        raise AssertionError("real network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    backend = _Backend(monkeypatch)
    store = LocalDirStore(tmp_path / "store")
    agent_module, scorer_module = _project(tmp_path, "project")
    agent = agent_module.run

    def run(**kwargs: Any) -> Any:
        decorate = traigent.optimize(
            scoring_function=scorer_module.scorer,
            execution={"snapshot_store": store},
            **kwargs.pop("decorator"),
        )
        return decorate(agent).optimize_sync(**kwargs)

    first = run(
        decorator={
            "eval_dataset": Dataset([EvaluationExample(i, o) for i, o in _ROWS]),
            "objectives": ["accuracy"],
            "configuration_space": _SPACE,
        },
        algorithm="random",
        random_seed=11,
        max_trials=4,
        parallel_config={"example_concurrency": 2},
    )
    checkout_snapshot(
        first.optimization_id, store=store.locator(), to=tmp_path / "restored"
    )
    inputs = load_inputs(tmp_path / "restored")

    # What a connected run of a local search records.
    assert inputs.settings["options"]["execution_mode"] == "hybrid"
    assert inputs.settings["options"]["offline"] is False
    assert inputs.settings["algorithm_ran"] == "random"
    assert inputs.gaps == ()
    kwargs = inputs.optimize_kwargs()
    assert (kwargs["algorithm"], kwargs["random_seed"], kwargs["max_trials"]) == (
        "random",
        11,
        4,
    )
    assert kwargs["parallel_config"] == inputs.settings["parallel"]
    assert kwargs["parallel_config"]["example_concurrency"] == 2

    again = run(decorator=inputs.decorator_kwargs(), **kwargs)

    assert [t.config for t in again.trials] == [t.config for t in first.trials]
    assert len({json.dumps(t.config) for t in first.trials}) == 4
    assert backend.events.count("create") == 2  # both runs were connected
    refs = (first.snapshot_ref, again.snapshot_ref)
    assert _diff(store, *(ref.manifest_digest for ref in refs))["settings"] == "same"


@pytest.mark.parametrize(
    ("settings", "gap"),
    [
        ({"mode": "hybrid", "algorithm_ran": "random"}, False),
        ({"mode": "hybrid", "algorithm_ran": "grid"}, False),
        # An external service evaluates, whatever searched.
        ({"mode": "hybrid_api", "algorithm_ran": "random"}, True),
        # The service chose, also when a local search was asked for.
        ({"mode": "hybrid", "algorithm": "random", "algorithm_ran": None}, True),
        # A start snapshot: the algorithm asked for decides.
        ({"mode": "hybrid", "algorithm": "grid"}, False),
        ({"mode": "hybrid", "algorithm": "auto"}, True),
        ({"mode": "hybrid_api", "algorithm": "grid"}, True),
    ],
)
def test_only_a_run_searched_elsewhere_is_an_execution_mode_gap(
    settings: dict[str, Any], gap: bool
) -> None:
    stored = {k: v for k, v in settings.items() if k != "mode"}
    stored["options"] = {"execution_mode": settings["mode"]}
    stored["max_trials_explicit"] = True

    expected = ["execution mode: the run's was not local"] if gap else []
    assert _settings_gaps(stored) == expected


def test_an_unavailable_scorer_is_refused_and_named(tmp_path: Path) -> None:
    """A changed scorer left out of the snapshot: stored under a position only."""
    store = LocalDirStore(tmp_path / "store")
    repo = tmp_path / "project"
    _project(tmp_path, "project")
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", "rerun_agent.py", "rerun_scorer.py", "uv.lock")
    helpers.git(repo, "add", "pyproject.toml")
    helpers.git(repo, "commit", "-q", "-m", "init")
    committed = _optimize(store, _load_project(repo))
    (repo / "rerun_scorer.py").write_text(
        _SCORER.replace("1.0 if", "0.5 if"), encoding="utf-8"
    )
    changed = _optimize(store, _load_project(repo), snapshot_uncommitted_files=False)
    checkout_snapshot(
        changed.optimization_id, store=store.locator(), to=tmp_path / "restored"
    )

    inputs = load_inputs(tmp_path / "restored")

    assert "EVALUATOR_NOT_CAPTURED" in inputs.gaps
    assert "evaluator/scoring_function/evaluator_1.py" in inputs.gaps
    with pytest.raises(InputsError, match="evaluator_1"):
        inputs.decorator_kwargs()
    ids = [r.snapshot_ref.manifest_digest for r in (committed, changed)]
    groups = compare_snapshots(*(load_snapshot(store, i) for i in ids))
    (evaluator,) = [g for g in groups if g.group == "evaluator"]
    # Both facts: a file that differs and one that cannot be compared.
    assert evaluator.status == "differs"
    assert any(d.endswith("only in the first") for d in evaluator.details)
    assert any(d.startswith("cannot tell: ") for d in evaluator.details)
    assert _diff(store, ids[1], ids[1])["evaluator"] == "cannot tell"


# -- what differs --------------------------------------------------------------

#: kind -> (changes to the project's files, changes to the run)
_CHANGES: dict[str, tuple[dict[str, str], dict[str, Any]]] = {
    "agent code": ({"agent": _AGENT + "\n# changed\n"}, {}),
    "agent state": ({}, {"state": "9"}),
    "prompts": ({}, {"prompt": "be long"}),
    "tools": ({}, {"tool": '{"type": "object"}'}),
    "dataset": ({}, {"rows": [_ROWS[0], ({"text": "c"}, "0"), _ROWS[1]]}),
    "configuration space": ({}, {"space": {**_SPACE, "k": [1, 2, 4]}}),
    "settings": ({}, {"seed": 8}),
    "evaluator": ({"scorer": _SCORER + "\n# changed\n"}, {}),
    "environment": ({"lock": "version = 2\n"}, {}),
    "install metadata": ({"metadata": "[project]\nname = 'q'\n"}, {}),
}


@pytest.mark.parametrize("kind", _CHANGES)
def test_each_changed_input_is_named_and_nothing_else(
    tmp_path: Path, kind: str
) -> None:
    files, change = _CHANGES[kind]
    store = LocalDirStore(tmp_path / "store")
    before = _optimize(store, _project(tmp_path, "before"), state="0")
    after = _optimize(
        store, _project(tmp_path, "after", **files), **{"state": "0", **change}
    )

    found = _diff(
        store,
        before.snapshot_start_ref.manifest_digest,
        after.snapshot_start_ref.manifest_digest,
    )

    assert [group for group, status in found.items() if status == "differs"] == [kind]


def test_nonce_time_and_trial_ids_are_no_difference(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "store")
    modules = _project(tmp_path, "project")
    first, second = _optimize(store, modules), _optimize(store, modules)
    ids = [r.snapshot_ref.manifest_digest for r in (first, second)]

    found = _diff(store, *ids)

    assert ids[0] != ids[1]
    assert "differs" not in found.values()
    assert found["trials"] == "same"
    # Git is context, not an input group.
    assert "git" not in found


def test_an_input_neither_snapshot_holds_is_never_the_same(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "store")
    modules = _project(tmp_path, "project")
    # A prompt declared as a digest only cannot be stored.
    first, second = (
        _optimize(store, modules, prompt="sha256:" + digit * 64) for digit in "01"
    )

    found = _diff(
        store,
        first.snapshot_ref.manifest_digest,
        second.snapshot_ref.manifest_digest,
    )

    assert found["prompts"] == "cannot tell"


def test_command_exit_codes_and_names_only(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "store")
    modules = _project(tmp_path, "project")
    first = _optimize(store, modules)
    second = _optimize(
        store, modules, rows=[({"text": "secret-row-changed"}, "1"), _ROWS[1]]
    )

    def run(left: str, right: str, *extra: str) -> Any:
        return CliRunner().invoke(
            cli,
            ["snapshot-diff", left, right, "--store", store.locator(), *extra],
        )

    differs = run(first.optimization_id, second.optimization_id)
    assert differs.exit_code == 1, differs.output
    assert "1 row(s) changed, at position(s) 0" in differs.output
    assert "secret-row" not in differs.output
    # Outside git and without a change: git is no reason to say "cannot tell".
    same = run(first.optimization_id, first.optimization_id)
    assert same.exit_code == 0, same.output
    assert "first: not recorded" in same.output
    digest_only = _optimize(store, modules, prompt="sha256:" + "0" * 64)
    unknown = run(first.optimization_id, digest_only.optimization_id)
    assert unknown.exit_code == 3, unknown.output
    assert "prompts: cannot tell" in unknown.output
    assert run(first.optimization_id, "no-such-run").exit_code == 3
    assert CliRunner().invoke(cli, ["snapshot-diff", "only-one"]).exit_code == 2


def test_clean_git_project_is_the_same_and_a_new_commit_is_context_only(
    tmp_path: Path,
) -> None:
    store = LocalDirStore(tmp_path / "store")
    repo = tmp_path / "project"
    _project(tmp_path, "project")
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", "rerun_agent.py", "rerun_scorer.py", "uv.lock")
    helpers.git(repo, "add", "pyproject.toml")
    helpers.git(repo, "commit", "-q", "-m", "init")
    first = _optimize(store, _load_project(repo))
    again = _optimize(store, _load_project(repo))
    helpers.git(repo, "commit", "-q", "--allow-empty", "-m", "again")
    later = _optimize(store, _load_project(repo))
    left = first.snapshot_ref.manifest_digest

    def run(right: Any) -> Any:
        args = ["snapshot-diff", left, right.snapshot_ref.manifest_digest]
        return CliRunner().invoke(cli, [*args, "--store", store.locator()])

    assert run(again).exit_code == 0, run(again).output
    newer = run(later)
    assert newer.exit_code == 0, newer.output
    context = newer.output.split("Git (context, not an input")[1]
    commits = {
        line.split("commit ")[1][:12]
        for line in context.splitlines()
        if "commit " in line and "uncommitted changes" in line
    }
    assert len(commits) == 2, context


# -- an unchanged rerun reports nothing ----------------------------------------

_QA_HELPER = """\
def shape(text):
    return text.strip()
"""
_QA_AGENT = """\
from helper import shape
from traigent.api.functions import with_usage


def run(text):
    return with_usage(shape(text), total_cost=0.0)
"""
_QA_MAIN = """\
import json, sys
import traigent
from agent import run
from scorer import scorer
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot.backends import LocalDirStore
from traigent.evaluators.base import Dataset, EvaluationExample

declare_agent_assets(run, prompts={"system": "be brief"}, tool_definitions={})
result = traigent.optimize(
    eval_dataset=Dataset([EvaluationExample({"text": "a"}, "a")]),
    objectives=["accuracy"],
    configuration_space={"k": [1, 2]},
    scoring_function=scorer,
    execution={"offline": True, "snapshot_store": LocalDirStore(sys.argv[1])},
)(run).optimize_sync(algorithm="grid", random_seed=7, max_trials=2)
print("OUT", json.dumps([result.optimization_id]))
"""


def _commit(repo: Path) -> None:
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", ".")
    helpers.git(repo, "commit", "-q", "-m", "init")


def _qa_project(tmp_path: Path, root_files: dict[str, str]) -> Path:
    project = tmp_path / "project"
    (project / "qa").mkdir(parents=True)
    for name, text in (
        ("helper", _QA_HELPER),
        ("agent", _QA_AGENT),
        ("scorer", _SCORER),
        ("main", _QA_MAIN),
    ):
        (project / "qa" / f"{name}.py").write_text(text, encoding="utf-8")
    for name, text in root_files.items():
        (project / name).write_text(text, encoding="utf-8")
    _commit(project)
    return project


def _record(code: Path, store: LocalDirStore) -> str:
    """Start ``code``'s script in a new process; the run ID."""
    done = subprocess.run(
        [sys.executable, str(code / "qa" / "main.py"), str(store._root)],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        cwd=code,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (line,) = [x for x in done.stdout.splitlines() if x.startswith("OUT ")]
    return str(json.loads(line.removeprefix("OUT "))[0])


def _command_diff(store: LocalDirStore, first: str, other: str) -> Any:
    return CliRunner().invoke(
        cli, ["snapshot-diff", first, other, "--store", store.locator()]
    )


def _change_one_line_and_check(code: Path, store: LocalDirStore, first: str) -> None:
    (code / "qa" / "helper.py").write_text(
        _QA_HELPER.replace("strip()", "lstrip()"), encoding="utf-8"
    )
    changed = _command_diff(store, first, _record(code, store))
    assert changed.exit_code == 1, changed.output
    inputs = changed.output.split("Git (context")[0]
    named = {word for word in inputs.split() if word.endswith(".py")}
    assert {name.split("source/")[1] for name in named} == {"qa/helper.py"}


@pytest.mark.timeout(1500)
def test_the_same_script_in_restored_code_differs_in_nothing(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "store")
    first = _record(_qa_project(tmp_path, {}), store)
    restored = tmp_path / "restored"
    checkout_snapshot(first, store=store.locator(), to=restored)

    for with_git in (False, True):
        code = tmp_path / f"code-{with_git}"
        shutil.copytree(restored / "agent" / "source", code)
        if with_git:
            _commit(code)
        same = _command_diff(store, first, _record(code, store))
        assert same.exit_code == 0, same.output
        assert ("found at a different level" in same.output) is not with_git
        assert "outside a git project" not in same.output
        _change_one_line_and_check(code, store, first)


@pytest.mark.timeout(1500)
def test_the_readme_commands_give_an_unchanged_rerun_without_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalDirStore(tmp_path / "store")
    root_files = {"uv.lock": "version = 1\n", "requirements.txt": "traigent\n"}
    first = _record(_qa_project(tmp_path, root_files), store)
    # Restored by a run reference, so the marker names it as the parent.
    end = lookup_run(store, first).end
    assert end is not None
    parent = "experiment_run_" + "b2" * 16
    record_run_snapshot(
        store,
        parent,
        "end",
        snapshot_id=end.snapshot_id,
        status=end.status,
        reasons=end.reasons,
        server_run_id=parent,
        **WRITE,
    )
    restored = tmp_path / "restored"
    checkout_snapshot(parent, store=store.locator(), to=restored)

    # Without the commands: the files above the agent's folder are not recorded.
    bare = tmp_path / "bare"
    shutil.copytree(restored / "agent" / "source" / "qa", bare / "qa")
    lacking = _command_diff(store, first, _record(bare, store))
    assert lacking.exit_code == 1, lacking.output
    assert "The second run was outside a git project" in lacking.output

    readme = (restored / "README.md").read_text(encoding="utf-8")
    block = readme.split("```sh\n")[1].split("```")[0]
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.invalid")
    subprocess.run(["sh", "-c", block], cwd=restored, check=True, timeout=60)

    code = tmp_path / "rerun"
    # The dataset comes along, outside what is committed.
    dataset = code / "restored-dataset" / "examples.jsonl"
    assert dataset.read_bytes() == (restored / "dataset/examples.jsonl").read_bytes()
    assert not helpers.git(code, "ls-files", "restored-dataset").strip()
    same = _command_diff(store, first, _record(code, store))
    assert same.exit_code == 0, same.output
    # A connected rerun started here sends the parent with its start link.
    monkeypatch.chdir(code)
    link = (end.snapshot_id, "complete", ())
    found = read_checkout_parent()
    assert found["parent_run_ref"] == parent
    assert found["parent_snapshot_id"] == end.snapshot_id
    body = run_snapshot_links._body("start", link, found["parent_run_ref"])
    assert body["parent_run_ref"] == parent
    assert helpers.git(code, "ls-files", "traigent-checkout.json").strip()
    _change_one_line_and_check(code, store, first)


@pytest.mark.parametrize(
    ("first", "second", "shift"),
    [
        ({"qa/a.py", "qa/b.py"}, {"a.py", "b.py"}, (1, "qa/")),
        ({"a.py"}, {"x/y/a.py"}, (0, "x/y/")),
        # A file outside the narrower folder, or a new one, breaks nothing.
        ({"qa/a.py", "lib/c.py"}, {"a.py"}, (1, "qa/")),
        ({"qa/a.py"}, {"a.py", "new.py"}, (1, "qa/")),
        # Same level.
        ({"a.py", "qa/a.py"}, {"a.py"}, None),
        # Two folders fit, or neither side is covered.
        ({"x/a.py", "y/a.py"}, {"a.py"}, None),
        ({"x/a.py", "y/b.py"}, {"a.py", "b.py"}, None),
        ({"qa/a.py", "lib/c.py"}, {"a.py", "new.py"}, None),
    ],
)
def test_only_one_consistent_leading_folder_is_matched(
    first: set[str], second: set[str], shift: tuple[int, str] | None
) -> None:
    assert _folder_shift(first, second) == shift


def test_a_lockfile_neither_run_had_is_the_same_and_one_is_a_difference(
    tmp_path: Path,
) -> None:
    store = LocalDirStore(tmp_path / "store")
    ids = []
    for name in ("one", "two", "locked"):
        modules = _project(tmp_path, name)
        if name != "locked":
            (tmp_path / name / "uv.lock").unlink()
        ids.append(_optimize(store, modules).snapshot_ref.manifest_digest)

    def environment(left: str, right: str) -> Any:
        groups = compare_snapshots(
            load_snapshot(store, left), load_snapshot(store, right)
        )
        (found,) = [g for g in groups if g.group == "environment"]
        return found

    assert environment(ids[0], ids[1]).status == "same"
    one_sided = environment(ids[0], ids[2])
    assert one_sided.status == "differs"
    assert not any("cannot tell" in detail for detail in one_sided.details)


def test_changed_packages_are_named_twenty_at_most() -> None:
    old = {f"p{n:02}": "1" for n in range(25)} | {"kept": "1", "moved": "1"}
    new = {"kept": "1", "moved": "2", "extra": "1"}

    status, details = _compare_part(
        "environment/packages.json",
        json.dumps(old).encode(),
        json.dumps(new).encode(),
    )

    assert status == "differs"
    assert details[0] == "package(s) added: extra"
    assert details[1].startswith("package(s) removed: p00, ")
    assert details[1].endswith("p19 and 5 more")
    assert details[2] == "package(s) with a changed version: moved"


# -- scores are results --------------------------------------------------------


def _with_trials(
    store: LocalDirStore, base: str, rows: list[dict[str, Any]], winner: int
) -> str:
    """Snapshot ``base`` with hand-made trials; row ``winner`` is the best."""
    manifest = load_snapshot(store, base).manifest
    trials = [
        {
            "trial_id": f"t{n}",
            "status": "completed",
            "examples": [0, 1],
            "metrics": {},
            "selected": n == winner,
            **row,
        }
        for n, row in enumerate(rows)
    ]
    for path, data in {
        "trials/trials.jsonl": "".join(json.dumps(r) + "\n" for r in trials),
        "config/config.json": json.dumps(rows[winner]["configuration"]),
    }.items():
        encoded = data.encode()
        manifest["parts"][path].update(sha256=digest_of(encoded), size=len(encoded))
        store.create_if_absent(blob_key(digest_of(encoded)), encoded, **WRITE)
    encoded = canonical_manifest_bytes(manifest)
    store.create_if_absent(manifest_key(digest_of(encoded)), encoded, **WRITE)
    return digest_of(encoded)


def test_scores_are_listed_apart_and_change_nothing(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "store")
    base = _optimize(store, _project(tmp_path, "project")).snapshot_ref.manifest_digest
    one, two, three = ({"k": n, "note": "secret-value"} for n in (1, 2, 3))

    def row(configuration: dict[str, Any], **metrics: Any) -> dict[str, Any]:
        return {"configuration": configuration, "metrics": metrics}

    original = _with_trials(
        store,
        base,
        [row(one, accuracy=0.5, cost=None), row(two, accuracy=0.2)]
        + [row(two, accuracy=0.4), {"configuration": three}],
        winner=0,
    )
    new = _with_trials(
        store,
        base,
        [row(one, accuracy=0.75), row(two, accuracy=0.9)]
        + [row(two, accuracy=0.1), row(three, accuracy=0.3)],
        winner=1,
    )

    def run(left: str, right: str, *extra: str) -> Any:
        args = ["snapshot-diff", left, right, "--store", store.locator(), *extra]
        return CliRunner().invoke(cli, args)

    by_default = run(original, new).output
    assert "accuracy:" in by_default and "cost:" not in by_default
    assert "1 other metric(s); --all-metrics lists them" in by_default
    done = run(original, new, "--all-metrics")
    assert "cost:" in done.output
    inputs, scores = done.output.split("Scores (results, not inputs")

    assert done.exit_code == run(original, original).exit_code, done.output
    assert "differs" not in inputs and "trials: same" in inputs
    for text in (
        "winning configuration: different",
        "trial(s) 1 -> trial(s) 1: original 0.5, new 0.75, difference +0.25",
        "trial(s) 2, 3 -> trial(s) 2, 3: original 2 trial(s), min 0.2, max 0.4; "
        "new 2 trial(s), min 0.1, max 0.9",
        "trial(s) 4 -> trial(s) 4: original not recorded, new 0.3",
        "trial(s) 1 -> trial(s) 1: original not recorded, new not recorded",
    ):
        assert text in scores
    assert "secret-value" not in done.output
    start = _optimize(
        store, _project(tmp_path, "again")
    ).snapshot_start_ref.manifest_digest
    assert "Scores" not in run(start, new).output


def test_a_real_run_names_the_changed_scorer_and_lists_the_scores_apart(
    tmp_path: Path,
) -> None:
    store = LocalDirStore(tmp_path / "store")
    modules = _project(tmp_path, "project")
    first = _optimize(store, modules).snapshot_ref.manifest_digest
    repo = tmp_path / "project"
    (repo / "rerun_scorer.py").write_text(
        _SCORER.replace("1.0 if", "0.25 if"), encoding="utf-8"
    )
    second = _optimize(store, _load_project(repo)).snapshot_ref.manifest_digest

    done = CliRunner().invoke(
        cli, ["snapshot-diff", first, second, "--store", store.locator()]
    )

    assert done.exit_code == 1, done.output
    inputs, scores = done.output.split("Scores (results, not inputs")
    groups = compare_snapshots(*(load_snapshot(store, i) for i in (first, second)))
    status = {group.group: group.status for group in groups}
    assert status["evaluator"] == "differs"
    assert [name for name, found in status.items() if found == "differs"] == [
        "evaluator"
    ]
    assert status["trials"] == "same"
    assert "rerun_scorer" in inputs or "scorer" in inputs
    assert "accuracy:" in scores and "difference -0." in scores


def test_an_unknown_winner_is_a_result_and_unknown_examples_are_not(
    tmp_path: Path,
) -> None:
    store = LocalDirStore(tmp_path / "store")
    base = _optimize(store, _project(tmp_path, "project")).snapshot_ref.manifest_digest
    row = {"configuration": {"k": 1}}
    known, no_winner, no_score, no_examples = (
        _with_trials(store, base, [{**row, **change}], winner=0)
        for change in (
            {},
            {"selected": None},
            {"metrics": {"accuracy": None}},
            {"examples": None},
        )
    )

    def run(left: str, right: str) -> Any:
        return CliRunner().invoke(
            cli, ["snapshot-diff", left, right, "--store", store.locator()]
        )

    same = run(known, known)
    for other in (no_winner, no_score):
        unknown = run(known, other)
        assert unknown.exit_code == same.exit_code, unknown.output
        assert "trials: same" in unknown.output
    assert "trials: cannot tell" in run(no_examples, no_examples).output


def test_the_guide_reads_a_store_with_its_own_client(tmp_path: Path) -> None:
    store = LocalDirStore(tmp_path / "store")
    modules = _project(tmp_path, "project")
    first, second = _optimize(store, modules), _optimize(store, modules)
    block = _guide_block("### Reading a store you built with your own client")
    compile(block, "guide", "exec")
    # Run from the first use of the store, with a local one in place of S3.
    names: dict[str, Any] = {
        "store": store,
        "run_id": first.optimization_id,
        "other_run_id": second.optimization_id,
    }
    imports, usage = block.split("client = boto3.client(")
    usage = usage[usage.index("checkout_snapshot(") :].replace(
        'to="restored"', f"to={str(tmp_path / 'restored')!r}"
    )
    exec(imports.replace("import boto3", "") + usage, names)  # noqa: S102 - our docs

    assert (tmp_path / "restored" / "traigent-checkout.json").is_file()
    assert names["group"].status in {"same", "differs", "cannot tell"}


def test_the_guide_commands_take_the_dataset_along() -> None:
    guide = _GUIDE
    block = guide.read_text(encoding="utf-8").split("mkdir ../rerun &&")[1]
    block = block.split("```")[0]
    assert "cp dataset/examples.jsonl ../rerun/restored-dataset/" in block


@pytest.mark.parametrize("algorithm, warned", [("random", True), ("grid", False)])
def test_an_unseeded_random_search_says_it_may_choose_others(
    tmp_path: Path, algorithm: str, warned: bool
) -> None:
    store = LocalDirStore(tmp_path / "store")
    snapshot = build_execution_snapshot(
        settings=run_settings({"algorithm": algorithm}),
        capture_git_metadata=False,
    )
    ref = publish_snapshot(store, snapshot, deadline=float("inf")).manifest_digest
    checkout_snapshot(ref, store=store, to=tmp_path / "restored")

    missing = load_inputs(tmp_path / "restored").missing

    assert any("a random seed" in line for line in missing)
    assert any("may choose other configurations" in line for line in missing) is warned
