"""A restore or rerun never overwrites files, waives a safeguard or hides a gap."""

from __future__ import annotations

import json
import logging
import py_compile
import subprocess
import sys
import sysconfig
import types
import zipfile
import zipimport
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import traigent
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import WRITE
from tests.unit.snapshot.test_checkout import backend  # noqa: F401 - a fixture
from tests.unit.snapshot.test_checkout import (
    RUN_REF,
    _link,
    _serve,
)
from tests.unit.snapshot.test_rerun import _with_trials
from tests.unit.snapshot.test_run_capture import _optimized
from traigent.cli.main import cli
from traigent.identity.agent_build import declare_agent_assets, loaded_outside_files
from traigent.snapshot import (
    build_execution_snapshot,
    capture,
    load_snapshot,
    lookup_run,
    publish_snapshot,
    run_capture,
)
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.completeness import snapshot_reasons
from traigent.snapshot.diff import compare_scores, compare_snapshots
from traigent.snapshot.inputs import InputsError, _settings_gaps, load_inputs
from traigent.snapshot.manifest import digest_of
from traigent.snapshot.runs import record_run_snapshot
from traigent.snapshot.store import manifest_key

pytestmark = pytest.mark.usefixtures("run_env")

_GUIDE = Path(__file__).parents[3] / "docs" / "user-guide" / "execution-snapshot.md"


def _grid(project: Any, store: LocalDirStore, **kwargs: Any) -> Any:
    kwargs.setdefault("random_seed", 7)
    return _optimized(project, store).optimize_sync(algorithm="grid", **kwargs)


def _restore(store: LocalDirStore, result: Any, to: Path, **kwargs: Any) -> Any:
    return checkout_snapshot(
        result.optimization_id, store=store.locator(), to=to, **kwargs
    )


def _groups(store: LocalDirStore, first: Any, second: Any) -> dict[str, Any]:
    snapshots = (
        load_snapshot(store, r.snapshot_ref.manifest_digest) for r in (first, second)
    )
    return {group.group: group for group in compare_snapshots(*snapshots)}


def _diff_command(store: LocalDirStore, first: str, second: str) -> Any:
    return CliRunner().invoke(
        cli, ["snapshot-diff", first, second, "--store", store.locator()]
    )


# -- the rerun commands ---------------------------------------------------------


def _block(text: str) -> str:
    return text.split("```sh\n")[-1].split("```")[0]


@pytest.mark.parametrize("source", ["readme", "guide"])
def test_the_rerun_commands_stop_at_an_existing_folder(
    project: Any,
    store: LocalDirStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    restored = tmp_path / "restored"
    _restore(store, _grid(project, store, max_trials=2), restored)
    if source == "readme":
        block = _block((restored / "README.md").read_text(encoding="utf-8"))
    else:
        guide = _GUIDE.read_text(encoding="utf-8")
        block = guide.split("From the restored folder:\n\n```sh\n")[1].split("```")[0]
    mine = tmp_path / "rerun"
    mine.mkdir()
    name = project.agent_file.name
    (mine / name).write_text("my own work\n", encoding="utf-8")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.invalid")

    # No ``-e``: an ordinary shell goes on after a failed line.
    done = subprocess.run(
        ["sh", "-c", f"{block}\npwd"],
        cwd=restored,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert sorted(p.name for p in mine.iterdir()) == [name]
    assert (mine / name).read_text(encoding="utf-8") == "my own work\n"
    # The shell is still there, and still in the folder it was in.
    assert done.stdout.strip().splitlines()[-1] == str(restored.resolve())


def test_a_failed_copy_stops_the_rerun_commands(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    restored = tmp_path / "restored"
    _restore(store, _grid(project, store, max_trials=2), restored)
    block = _block((restored / "README.md").read_text(encoding="utf-8"))
    (restored / "traigent-checkout.json").unlink()

    subprocess.run(["sh", "-c", block], cwd=restored, timeout=60, check=False)

    assert list((tmp_path / "rerun").iterdir()) == []


# -- the trial count -------------------------------------------------------------


def test_a_rerun_states_a_trial_count_only_when_the_run_did(
    project: Any, store: LocalDirStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _restore(store, _grid(project, store), tmp_path / "implicit")
    _restore(store, _grid(project, store, max_trials=2), tmp_path / "explicit")

    implicit = load_inputs(tmp_path / "implicit")
    explicit = load_inputs(tmp_path / "explicit")

    assert "max_trials" not in implicit.optimize_kwargs()
    assert "max_total_examples" not in implicit.optimize_kwargs()
    assert explicit.optimize_kwargs()["max_trials"] == 2
    monkeypatch.setattr("traigent.snapshot.inputs.DEFAULT_MAX_TRIALS", 99)
    changed = load_inputs(tmp_path / "implicit")
    assert any(gap.startswith("max_trials") for gap in changed.gaps)
    assert load_inputs(tmp_path / "explicit").gaps == ()


# -- code that is not stored ------------------------------------------------------


def test_a_declared_helper_that_is_not_stored_is_never_the_same(
    project: Any, store: LocalDirStore
) -> None:
    results = []
    for content in ("one", "two"):
        declare_agent_assets(
            project.agent,
            prompts={},
            tool_definitions={},
            helper_modules={"external/helper": content},
        )
        results.append(_grid(project, store, max_trials=2))

    for result in results:
        assert result.snapshot_status == "partial"
        assert result.snapshot_reasons == ("AGENT_SOURCE_UNAVAILABLE",)
    agent = _groups(store, *results)["agent code"]
    assert agent.status == "differs"
    assert any("external/helper" in detail for detail in agent.details)


def test_a_declared_helper_that_is_stored_stays_complete(
    project: Any, store: LocalDirStore
) -> None:
    declare_agent_assets(
        project.agent,
        prompts={},
        tool_definitions={},
        helper_modules={
            project.agent_file.name: project.agent_file.read_text(encoding="utf-8")
        },
    )

    assert _grid(project, store, max_trials=2).snapshot_reasons == ()


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A folder on ``sys.path`` outside the project, as an editable install is."""
    folder = tmp_path / "outside"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    before = set(sys.modules)
    yield folder
    for name in set(sys.modules) - before:
        if name.startswith("sidelib"):
            sys.modules.pop(name)


def test_a_module_outside_the_project_is_named_and_not_stored(
    project: Any, store: LocalDirStore, outside: Path
) -> None:
    results = []
    for value in ("SIDE_ONE", "SIDE_TWO"):
        (outside / "sidelib_a.py").write_text(f"V = '{value}'\n", encoding="utf-8")
        __import__("sidelib_a")
        results.append(_grid(project, store, max_trials=2))

    for result in results:
        assert result.snapshot_status == "partial"
        assert result.snapshot_reasons == ("AGENT_SOURCE_UNAVAILABLE",)
        snapshot = load_snapshot(store, result.snapshot_ref.manifest_digest)
        assert not any(b"SIDE_" in data for data in snapshot.parts.values())
    agent = _groups(store, *results)["agent code"]
    assert agent.status == "differs"
    assert any("sidelib_a" in detail for detail in agent.details)


def test_a_module_imported_during_the_run_is_not_a_change(
    project: Any, store: LocalDirStore, outside: Path
) -> None:
    (outside / "sidelib_late.py").write_text("V = 1\n", encoding="utf-8")
    project.module.HOOK = lambda: __import__("sidelib_late")

    result = _grid(project, store, max_trials=2)

    assert result.snapshot_reasons == ("AGENT_SOURCE_UNAVAILABLE",)


def test_modules_that_other_tests_left_loaded_do_not_count(
    project: Any,
    store: LocalDirStore,
    tmp_path: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = (
        Path(__file__).resolve().parents[3] / "scripts" / "verify_example_results.py"
    )
    leftover = tmp_path / "another_test" / "leftover.py"
    leftover.parent.mkdir()
    leftover.write_text("V = 1\n", encoding="utf-8")
    for name, path in (("sidelib_script", script), ("sidelib_leftover", leftover)):
        module = types.ModuleType(name)
        module.__file__ = str(path)
        monkeypatch.setitem(sys.modules, name, module)
        # The rule itself reports it; only the harness of these tests leaves it out.
        assert name in loaded_outside_files(project.repo)
    # What the package fixture does when these tests start, or start again.
    monkeypatch.setattr(capture, "loaded_outside_files", helpers.scan_from_now_on())

    result = _grid(project, store, max_trials=2)

    assert (result.snapshot_status, result.snapshot_reasons) == ("complete", ())

    (outside / "sidelib_new.py").write_text("V = 1\n", encoding="utf-8")
    __import__("sidelib_new")
    assert _grid(project, store, max_trials=2).snapshot_status == "partial"


def test_installed_and_namespace_modules_are_not_outside_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: Path
) -> None:
    installed = tmp_path / "env" / "lib" / "site-packages"
    installed.mkdir(parents=True)
    (installed / "sidelib_installed.py").write_text("V = 1\n", encoding="utf-8")
    (outside / "sidelib_namespace").mkdir()
    # The folder name alone does not make it installed: this is the prefix.
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    monkeypatch.syspath_prepend(str(installed))
    for name in ("sidelib_installed", "sidelib_namespace"):
        __import__(name)

    found = loaded_outside_files(tmp_path / "project")

    assert not [n for n in found if n.startswith("sidelib") or n in ("json", "os")]
    assert "traigent" not in found


def _zip(path: Path, **modules: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as bundle:
        for name, source in modules.items():
            bundle.writestr(f"{name}.py", source)
    return path


@pytest.mark.parametrize("where", ["elsewhere/bundle.zip", "project/bundle.zip"])
def test_a_module_from_a_zip_is_named_with_its_source_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: Path, where: str
) -> None:
    repo, agent = helpers.make_git_agent(tmp_path, "snapagent_zip")
    archive = _zip(
        repo / "bundle.zip" if where.startswith("project") else tmp_path / where,
        sidelib_zipped="V = 1\n",
    )
    monkeypatch.syspath_prepend(str(archive))
    try:
        __import__("sidelib_zipped")
        snapshot = build_execution_snapshot(agent=agent)
    finally:
        sys.modules.pop("snapagent_zip", None)

    modules = json.loads(snapshot.parts["agent/unstored_code.json"])["modules"]
    assert modules["sidelib_zipped"] == digest_of(b"V = 1\n")
    assert "AGENT_SOURCE_UNAVAILABLE" in snapshot_reasons(
        snapshot.manifest, snapshot.parts
    )


def test_no_loader_of_the_users_runs_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: Path
) -> None:
    calls: list[str] = []

    class Loader:
        def get_data(self, path: str) -> bytes:
            calls.append(path)
            return b"V = 1\n"

    class Subclass(zipimport.zipimporter):
        def get_data(self, path: str) -> bytes:
            calls.append(path)
            return b"V = 1\n"

    repo, agent = helpers.make_git_agent(tmp_path, "snapagent_loader")
    archive = _zip(tmp_path / "bundle.zip", sidelib_other="V = 1\n")
    own = _zip(tmp_path / "own.zip", sidelib_own="V = 1\n")
    replaced = zipimport.zipimporter(str(own))
    replaced.get_data = Loader().get_data  # type: ignore[method-assign]
    loaders = {
        "sidelib_custom": Loader(),
        "sidelib_subclass": Subclass(str(archive)),
        "sidelib_own": replaced,
    }
    for name, loader in loaders.items():
        module = types.ModuleType(name)
        held = own if name == "sidelib_own" else archive
        module.__file__ = str(held / f"{name}.py")
        module.__loader__ = loader
        monkeypatch.setitem(sys.modules, name, module)
    try:
        snapshot = build_execution_snapshot(agent=agent)
    finally:
        sys.modules.pop("snapagent_loader", None)

    assert calls == []
    modules = json.loads(snapshot.parts["agent/unstored_code.json"])["modules"]
    assert modules["sidelib_custom"] is None
    assert modules["sidelib_subclass"] is None
    # The importer itself reads the file, not what the instance was given.
    assert modules["sidelib_own"] == digest_of(b"V = 1\n")
    assert "AGENT_SOURCE_UNAVAILABLE" in snapshot_reasons(
        snapshot.manifest, snapshot.parts
    )


def test_a_zipped_module_without_readable_source_is_still_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: Path
) -> None:
    source = tmp_path / "sidelib_compiled.py"
    source.write_text("V = 1\n", encoding="utf-8")
    archive = tmp_path / "compiled.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        compiled = py_compile.compile(str(source), str(tmp_path / "c.pyc"))
        bundle.write(str(compiled), "sidelib_compiled.pyc")
    source.unlink()
    monkeypatch.syspath_prepend(str(archive))
    __import__("sidelib_compiled")

    found = loaded_outside_files(tmp_path / "project")

    from traigent.identity.agent_build import loaded_module_digest

    path = found["sidelib_compiled"]
    assert loaded_module_digest("sidelib_compiled", path) is None


def test_the_standard_and_installed_zips_are_not_outside_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: Path
) -> None:
    version = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "python"))
    standard = _zip(tmp_path / "python" / "lib" / version, sidelib_std="V = 1\n")
    monkeypatch.setattr(
        sys, "stdlib_module_names", sys.stdlib_module_names | {"sidelib_std"}
    )
    installed = _zip(
        tmp_path / "python" / "lib" / "site-packages" / "egg.zip",
        sidelib_egg="V = 1\n",
    )
    for archive in (standard, installed):
        monkeypatch.syspath_prepend(str(archive))
    __import__("sidelib_std")
    __import__("sidelib_egg")

    found = loaded_outside_files(tmp_path / "project")

    assert not [name for name in found if name.startswith("sidelib")]


def test_the_standard_library_folder_alone_does_not_make_a_module_standard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: Path
) -> None:
    paths = sysconfig.get_paths()
    monkeypatch.setattr(
        sysconfig, "get_paths", lambda: {**paths, "platstdlib": str(outside)}
    )
    for name in ("sidelib_dropped", "sidelib_known", "_sysconfigdata_sidelib"):
        (outside / f"{name}.py").write_text("V = 1\n", encoding="utf-8")
        __import__(name)
    monkeypatch.setattr(
        sys, "stdlib_module_names", sys.stdlib_module_names | {"sidelib_known"}
    )
    try:
        found = loaded_outside_files(tmp_path / "project")
    finally:
        sys.modules.pop("_sysconfigdata_sidelib", None)

    assert "sidelib_dropped" in found
    assert not {"sidelib_known", "_sysconfigdata_sidelib", "json", "os"} & set(found)


# -- limits ------------------------------------------------------------------------


def test_a_cost_objective_does_not_read_as_a_changed_limit(
    project: Any, store: LocalDirStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRAIGENT_STRICT_COST_ACCOUNTING", raising=False)
    result = traigent.optimize(
        eval_dataset=_dataset(),
        objectives=["accuracy", "cost"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=project.scorer,
        execution={"offline": True, "snapshot_store": store},
    )(project.agent).optimize_sync(algorithm="grid", max_trials=2, random_seed=7)
    _restore(store, result, tmp_path / "restored")

    assert load_inputs(tmp_path / "restored").gaps == ()
    monkeypatch.setenv("TRAIGENT_STRICT_COST_ACCOUNTING", "false")
    assert load_inputs(tmp_path / "restored").gaps == ("limit strict_cost_accounting",)


def _dataset() -> Any:
    from traigent.evaluators.base import Dataset, EvaluationExample

    return Dataset([EvaluationExample({"text": "a"}, "YES")], name="limits")


# -- the run index -------------------------------------------------------------------


def test_an_unindexed_snapshot_is_named_in_the_warning(
    project: Any,
    store: LocalDirStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk")

    monkeypatch.setattr(run_capture, "record_run_snapshot", fail)
    with caplog.at_level(logging.WARNING):
        result = _grid(project, store, max_trials=2)

    ref = result.snapshot_ref.manifest_digest
    assert f"`traigent checkout {ref}` still works" in caplog.text


@pytest.mark.parametrize(("lost", "wanted"), [("start", "end"), ("end", "start")])
@pytest.mark.parametrize("damage", ["manifest_missing", "record_garbled"])
def test_a_damaged_companion_does_not_stop_a_restore(
    project: Any,
    store: LocalDirStore,
    tmp_path: Path,
    lost: str,
    wanted: str,
    damage: str,
) -> None:
    result = _grid(project, store, max_trials=2)
    index = lookup_run(store, result.optimization_id)
    root = tmp_path / "store"
    if damage == "manifest_missing":
        (root / manifest_key(getattr(index, lost).snapshot_id)).unlink()
    else:
        (record,) = (root / "runs").rglob(f"{lost}.json")
        record.chmod(0o600)
        record.write_bytes(b"{")

    restored = _restore(store, result, tmp_path / "restored", phase=wanted)

    assert restored.snapshot_id == getattr(index, wanted).snapshot_id
    assert restored.status == "partial"
    assert any(f"the {lost} snapshot" in note for note in restored.notes)
    unknown = _diff_command(store, result.optimization_id, result.optimization_id)
    if wanted == "end":
        assert unknown.exit_code == 3, unknown.output
        assert "settings: cannot tell" in unknown.output


def test_snapshot_diff_honours_what_only_the_run_index_knows(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    first, second = (_grid(project, store, max_trials=2) for _ in range(2))
    ids = (first.optimization_id, second.optimization_id)
    assert _diff_command(store, *ids).exit_code == 0
    for record in (tmp_path / "store" / "runs").rglob("end.json"):
        data = json.loads(record.read_bytes())
        data["reasons"] = ["INPUT_CHANGED_DURING_RUN", "PROMPTS_NOT_CAPTURED"]
        data["status"] = "partial"
        record.chmod(0o600)
        record.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")))

    done = _diff_command(store, *ids)

    assert done.exit_code == 3, done.output
    assert "settings: cannot tell" in done.output
    assert "prompts: cannot tell" in done.output


# -- size limits --------------------------------------------------------------------


def test_a_part_over_the_limit_is_left_out_without_being_read(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capture, "MAX_PART_BYTES", 40)
    encoded: list[Any] = []
    original = capture.serialize_example

    def counting(example: Any) -> Any:
        encoded.append(example)
        return original(example)

    monkeypatch.setattr(capture, "serialize_example", counting)
    rows = [{"input": {"text": "a" * 20}, "expected": "b"} for _ in range(50)]

    snapshot = build_execution_snapshot(dataset=rows, agent=project.agent)

    left_out = dict(snapshot.unavailable())
    assert left_out["dataset/examples.jsonl"] == "TOO_LARGE"
    assert left_out[f"agent/source/{project.agent_file.name}"] == "TOO_LARGE"
    assert len(encoded) == 1
    assert run_capture.snapshot_status(snapshot)[0] == "partial"


# -- a trial's status ------------------------------------------------------------


def test_a_different_trial_status_is_a_result_not_an_input(
    project: Any, store: LocalDirStore
) -> None:
    base = _grid(project, store, max_trials=2).snapshot_ref.manifest_digest
    row = {"configuration": {"temperature": 0.1}}
    left = load_snapshot(store, _with_trials(store, base, [row], winner=0))
    failed = {**row, "status": "failed", "examples": [0]}
    right = load_snapshot(store, _with_trials(store, base, [failed], winner=0))

    groups = {g.group: g.status for g in compare_snapshots(left, right)}
    scores = compare_scores(left, right)

    assert groups["trials"] == "same"
    assert any("original completed, new failed" in line for line in scores or ())


# -- privacy --------------------------------------------------------------------------


def test_privacy_turns_the_default_snapshot_off(
    project: Any, store: LocalDirStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", "on")

    def run(**execution: Any) -> Any:
        return traigent.optimize(
            eval_dataset=_dataset(),
            objectives=["accuracy"],
            configuration_space={"temperature": [0.1, 0.2]},
            scoring_function=project.scorer,
            execution={"offline": True, "privacy_enabled": True, **execution},
        )(project.agent).optimize_sync(algorithm="grid", max_trials=2)

    assert run().snapshot_ref is None
    assert not (tmp_path / "results" / "execution-snapshots").exists()
    assert run(snapshot_store=store).snapshot_ref is not None


# -- prompts, tools and the execution mode --------------------------------------


@pytest.mark.parametrize("source", ["readme", "guide"])
def test_the_rerun_snippet_declares_the_stored_assets(
    project: Any, store: LocalDirStore, tmp_path: Path, source: str
) -> None:
    _restore(store, _grid(project, store, max_trials=2), tmp_path / "restored")
    path = tmp_path / "restored" / "README.md" if source == "readme" else _GUIDE

    text = path.read_text(encoding="utf-8")

    assert "declare_agent_assets(agent, **inputs.declared_assets)" in text


def test_declared_assets_that_were_not_stored_are_gaps(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    declare_agent_assets(
        project.agent,
        prompts={"system": digest_of(b"p")},
        tool_definitions={},
    )
    _restore(store, _grid(project, store, max_trials=2), tmp_path / "restored")

    inputs = load_inputs(tmp_path / "restored")

    assert inputs.gaps == ("agent/assets/prompts.json",)
    with pytest.raises(InputsError):
        inputs.optimize_kwargs()


def test_assets_that_were_never_declared_are_no_gap(
    store: LocalDirStore, tmp_path: Path
) -> None:
    repo, agent = helpers.make_git_agent(tmp_path, "undeclared_agent")
    snapshot = build_execution_snapshot(agent=agent, settings=None)
    ref = publish_snapshot(store, snapshot, **WRITE)
    checkout_snapshot(
        ref.manifest_digest, store=store.locator(), to=tmp_path / "restored"
    )

    gaps = load_inputs(tmp_path / "restored").gaps

    assert not [gap for gap in gaps if gap.startswith("agent/assets/")]
    sys.modules.pop("undeclared_agent", None)


def test_a_run_that_was_not_local_is_a_gap() -> None:
    settings = {"max_trials_explicit": True, "options": {}}
    for mode, expected in (("local", 0), ("hybrid", 1), ("hybrid_api", 1)):
        settings["options"] = {"execution_mode": mode}
        assert len(_settings_gaps(settings)) == expected


# -- a start that is not known ----------------------------------------------------


def _record_of(tmp_path: Path, phase: str) -> Path:
    (record,) = (tmp_path / "store" / "runs").rglob(f"{phase}.json")
    return record


def test_an_end_without_any_start_record_is_partial(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _grid(project, store, max_trials=2)
    _record_of(tmp_path, "start").unlink()

    restored = _restore(store, result, tmp_path / "restored")

    assert restored.status == "partial"
    assert any("no start snapshot" in note for note in restored.notes)
    unknown = _diff_command(store, result.optimization_id, result.optimization_id)
    assert unknown.exit_code == 3, unknown.output


def test_a_start_without_an_end_record_is_no_gap(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _grid(project, store, max_trials=2)
    complete = _restore(store, result, tmp_path / "both", phase="start")
    _record_of(tmp_path, "end").unlink()

    alone = _restore(store, result, tmp_path / "restored", phase="start")

    assert (alone.status, alone.reasons) == (complete.status, complete.reasons)
    assert not any("WARNING: the end" in note for note in alone.notes)


@pytest.mark.parametrize("linked", [True, False])
def test_a_start_the_server_link_supplies_is_known(
    project: Any,
    store: LocalDirStore,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    linked: bool,
) -> None:
    for name in ("TRAIGENT_OFFLINE", "TRAIGENT_OFFLINE_MODE"):
        monkeypatch.delenv(name, raising=False)
    result = _grid(project, store, max_trials=2)
    # After the run: the fake transport replaces the HTTP client class.
    fake = request.getfixturevalue("backend")
    start = result.snapshot_start_ref.manifest_digest
    end = result.snapshot_ref.manifest_digest
    record_run_snapshot(
        store,
        RUN_REF,
        "end",
        snapshot_id=end,
        status="complete",
        reasons=(),
        server_run_id=RUN_REF,
        **WRITE,
    )
    _serve(fake, _link("start", start) if linked else None, _link("end", end))

    restored = checkout_snapshot(
        RUN_REF, store=store.locator(), to=tmp_path / "restored"
    )

    assert restored.status == ("complete" if linked else "partial")


def test_an_unknown_start_is_a_gap_of_the_restored_folder(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _grid(project, store, max_trials=2)
    _restore(store, result, tmp_path / "known")
    _record_of(tmp_path, "start").unlink()
    _restore(store, result, tmp_path / "restored")

    inputs = load_inputs(tmp_path / "restored")

    assert load_inputs(tmp_path / "known").gaps == ()
    assert inputs.gaps == ("the run's other snapshot could not be read",)
    with pytest.raises(InputsError):
        inputs.optimize_kwargs()
    assert inputs.optimize_kwargs(accept_gaps=True)["max_trials"] == 2


@pytest.mark.parametrize("value", [None, "false", 0])
def test_a_reasons_file_without_the_companion_field_is_malformed(
    project: Any, store: LocalDirStore, tmp_path: Path, value: Any
) -> None:
    _restore(store, _grid(project, store, max_trials=2), tmp_path / "restored")
    path = tmp_path / "restored" / "traigent-reasons.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("companion_unread", None)
    if value is not None:
        record["companion_unread"] = value
    path.write_text(json.dumps(record), encoding="utf-8")

    (gap,) = load_inputs(tmp_path / "restored").gaps

    assert gap.startswith("traigent-reasons.json is missing")


# -- a declaration changed during the run ------------------------------------------


def test_a_helper_declaration_changed_during_the_run_is_a_change(
    project: Any, store: LocalDirStore
) -> None:
    def declare(content: str) -> None:
        declare_agent_assets(
            project.agent,
            prompts={},
            tool_definitions={},
            helper_modules={"external/helper": content},
        )

    declare("one")
    project.module.HOOK = lambda: declare("two")

    result = _grid(project, store, max_trials=2)

    assert "INPUT_CHANGED_DURING_RUN" in result.snapshot_reasons


def test_a_declared_helper_imported_during_the_run_is_no_change(
    project: Any, store: LocalDirStore
) -> None:
    text = "V = 1\n"
    (project.repo / "sidelib_declared.py").write_text(text, encoding="utf-8")
    helpers.git(project.repo, "add", ".")
    helpers.git(project.repo, "commit", "-q", "-m", "helper")
    declare_agent_assets(
        project.agent,
        prompts={},
        tool_definitions={},
        helper_modules={"sidelib_declared.py": text},
    )

    def late() -> None:
        if "sidelib_declared" not in sys.modules:
            helpers.load_module(project.repo, "sidelib_declared")

    project.module.HOOK = late
    try:
        result = _grid(project, store, max_trials=2)
    finally:
        sys.modules.pop("sidelib_declared", None)

    assert "INPUT_CHANGED_DURING_RUN" not in result.snapshot_reasons
