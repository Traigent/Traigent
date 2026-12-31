"""``traigent checkout``: restore a snapshot, verified, into an empty folder."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import secrets
import socket
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import jsonschema
import pytest
from click.testing import CliRunner

import traigent
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import WRITE
from traigent.cli.main import cli
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot import checkout as checkout_module
from traigent.snapshot import load_snapshot, restore
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.checkout import CheckoutError, checkout_snapshot
from traigent.snapshot.inputs import load_inputs
from traigent.snapshot.lineage import read_checkout_parent
from traigent.snapshot.manifest import (
    canonical_manifest_bytes,
    digest_of,
)
from traigent.snapshot.run_capture import REASON_CODES
from traigent.snapshot.runs import record_run_snapshot
from traigent.snapshot.store import blob_key, manifest_key

CONTRACT = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "contracts"
        / "run_snapshot_link_schema.json"
    ).read_text(encoding="utf-8")
)
RUN_REF = "experiment_run_" + "a" * 32
RUN_UUID = "01234567-89ab-cdef-0123-456789abcdef"
RUN_UUID_2 = "1a2b3c4d-1111-4222-8333-0123456789ab"
OTHER_UUID = "9f8e7d6c-5555-4666-8777-ba9876543210"

_AGENT = """\
from traigent.api.functions import with_usage


def run(text):
    return with_usage("YES", total_cost=0.0)
"""
_SCORER = """\
def scorer(output, expected):
    return 1.0
"""


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRAIGENT_RESULTS_FOLDER", str(tmp_path / "results"))
    monkeypatch.setenv("TRAIGENT_COST_APPROVED", "true")
    monkeypatch.setenv("TRAIGENT_RUN_COST_LIMIT", "100.0")
    for name in (
        "TRAIGENT_REQUIRE_CLOUD",
        "TRAIGENT_OFFLINE",
        "TRAIGENT_OFFLINE_MODE",
        "TRAIGENT_PROJECT_ID",
        "TRAIGENT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    real_connect = socket.socket.connect

    def _no_network(self: socket.socket, address: Any) -> Any:
        if self.family == getattr(socket, "AF_UNIX", None):
            return real_connect(self, address)
        raise AssertionError("real network access in a checkout test")

    monkeypatch.setattr(socket.socket, "connect", _no_network)


def _import(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """One real, plain snapshot run of a committed agent project."""
    base = tmp_path_factory.mktemp("run")
    repo = base / "project"
    repo.mkdir()
    (repo / "checkout_agent.py").write_text(_AGENT, encoding="utf-8")
    (repo / "checkout_scorer.py").write_text(_SCORER, encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    helpers.git(repo, "init", "-q")
    helpers.git(repo, "config", "user.email", "t@example.invalid")
    helpers.git(repo, "config", "user.name", "t")
    helpers.git(repo, "add", ".")
    helpers.git(repo, "commit", "-q", "-m", "init")
    store = LocalDirStore(base / "store")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", str(base / "home"))
        patch.setenv("TRAIGENT_RESULTS_FOLDER", str(base / "results"))
        patch.setenv("TRAIGENT_COST_APPROVED", "true")
        patch.setenv("TRAIGENT_RUN_COST_LIMIT", "100.0")
        # The root conftest does both for each test; this fixture runs outside it.
        patch.setenv("TRAIGENT_MOCK_LLM", "true")
        patch.setenv("TRAIGENT_RUN_APPROVED", "1")
        patch.setenv("TRAIGENT_APPROVED_BY", "pytest")
        agent = _import(repo / "checkout_agent.py").run
        scorer = _import(repo / "checkout_scorer.py").scorer
        declare_agent_assets(agent, prompts={"system": "be brief"}, tool_definitions={})
        result = traigent.optimize(
            eval_dataset=Dataset(
                [EvaluationExample({"text": "q"}, "YES")], name="checkout"
            ),
            objectives=["accuracy"],
            configuration_space={"temperature": [0.1, 0.2]},
            scoring_function=scorer,
            execution={"offline": True, "snapshot_store": store},
        )(agent).optimize_sync(algorithm="random", random_seed=7, max_trials=2)
    record_run_snapshot(
        store,
        RUN_UUID,
        "end",
        snapshot_id=result.snapshot_ref.manifest_digest,
        status=result.snapshot_status,
        reasons=result.snapshot_reasons,
        **WRITE,
    )
    yield Mock(
        store=store,
        locator=store.locator(),
        start=result.snapshot_start_ref.manifest_digest,
        end=result.snapshot_ref.manifest_digest,
        commit=helpers.git(repo, "rev-parse", "HEAD").strip(),
        status=result.snapshot_status,
        optimization_id=result.optimization_id,
        uuid_run=RUN_UUID,
    )
    sys.modules.pop("checkout_agent", None)
    sys.modules.pop("checkout_scorer", None)


@pytest.fixture
def store(run: Any, tmp_path: Path) -> LocalDirStore:
    """A private copy of the run's store that a test may damage."""
    import shutil

    shutil.copytree(run.store.locator().removeprefix("file://"), tmp_path / "store")
    return LocalDirStore(tmp_path / "store")


def _files(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


def _craft(
    store: LocalDirStore,
    base: str,
    *,
    add: dict[str, bytes] | None = None,
    drop: tuple[str, ...] = (),
    unavailable: dict[str, str] | None = None,
) -> str:
    """Publish a variant of snapshot ``base`` with other parts; returns its ID."""
    manifest = load_snapshot(store, base).manifest
    manifest["nonce"] = secrets.token_hex(32)
    for path in drop:
        manifest["parts"][path] = {"status": "unavailable", "reason": "NOT_PROVIDED"}
    for path, reason in (unavailable or {}).items():
        manifest["parts"][path] = {"status": "unavailable", "reason": reason}
    for path, data in (add or {}).items():
        manifest["parts"][path] = {
            "sha256": digest_of(data),
            "size": len(data),
            "media_type": "text/plain",
        }
        store.create_if_absent(blob_key(digest_of(data)), data, **WRITE)
    encoded = canonical_manifest_bytes(manifest)
    store.create_if_absent(manifest_key(digest_of(encoded)), encoded, **WRITE)
    return digest_of(encoded)


def _refused(tmp_path: Path, target: str, store: Any, match: str, **kwargs: Any) -> str:
    """The checkout fails, and neither the target nor a staging folder exists."""
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    with pytest.raises(CheckoutError, match=match) as caught:
        checkout_snapshot(
            target,
            store=getattr(store, "locator", lambda: store)(),
            to=out / "restored",
            **kwargs,
        )
    assert list(out.iterdir()) == []
    assert caught.value.__suppress_context__ or caught.value.__context__ is None
    return str(caught.value)


def _cli(*args: str) -> Any:
    return CliRunner().invoke(cli, ["checkout", *args])


# -- round trip and completeness --------------------------------------------


def test_round_trip_is_byte_identical(run: Any, tmp_path: Path) -> None:
    assert run.status == "complete"
    result = checkout_snapshot(run.end, store=run.locator, to=tmp_path / "restored")

    assert (result.status, result.reasons) == ("complete", ())
    expected = dict(load_snapshot(run.store, run.end).parts)
    found = _files(tmp_path / "restored")
    readme = found.pop("README.md").decode()
    record = found.pop("traigent-checkout.json")
    assert digest_of(found.pop("traigent-manifest.json")) == run.end
    assert json.loads(found.pop("traigent-reasons.json"))["reasons"] == []
    assert found == expected
    assert json.loads(record) == {
        "format": "tco1",
        "snapshot_id": run.end,
        "parent_run_ref": None,
    }
    for text in (
        run.end,
        run.commit,
        "Completeness: complete",
        "Uncommitted changes at capture time: no",
        "Python version: `",
        "Platform: `",
        "Random seed: `7`",
        f"git checkout {run.commit}",
        "environment/lock/uv.lock",
        "Same inputs, not identical outputs.",
        "Review the code before you run it.",
    ):
        assert text in readme
    assert "What is missing" not in readme


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_restored_files_are_owner_only_and_not_executable(
    run: Any, tmp_path: Path
) -> None:
    previous = os.umask(0)
    try:
        checkout_snapshot(run.end, store=run.locator, to=tmp_path / "restored")
    finally:
        os.umask(previous)
    for path in (tmp_path / "restored", *(tmp_path / "restored").rglob("*")):
        expected = 0o700 if path.is_dir() else 0o600
        assert stat.S_IMODE(path.stat().st_mode) == expected, path


def test_cli_exit_codes_separate_complete_partial_and_failed(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    complete = _cli(run.end, "--store", run.locator, "--to", str(tmp_path / "a"))
    assert complete.exit_code == 0, complete.output
    assert "Completeness: complete" in complete.output

    partial_id = _craft(store, run.end, drop=("environment/lock/uv.lock",))
    partial = _cli(partial_id, "--store", store.locator(), "--to", str(tmp_path / "b"))
    assert partial.exit_code == 3, partial.output
    assert "NO_LOCKFILE" in partial.output
    readme = (tmp_path / "b" / "README.md").read_text(encoding="utf-8")
    assert "Completeness: partial" in readme
    assert "`NO_LOCKFILE`: no dependency lockfile was found." in readme
    assert "no lockfile is in this snapshot" in readme

    failed = _cli(
        "sha256:" + "0" * 64, "--store", run.locator, "--to", str(tmp_path / "c")
    )
    assert failed.exit_code == 1, failed.output
    assert not (tmp_path / "c").exists()


def test_builtin_evaluator_and_no_winner_stay_complete(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    expected = _craft(
        store,
        run.end,
        drop=("config/config.json",),
        unavailable={"evaluator/source": "BUILTIN_EVALUATOR"},
    )
    result = checkout_snapshot(expected, store=store.locator(), to=tmp_path / "r")
    assert (result.status, result.reasons) == ("complete", ())
    readme = (tmp_path / "r" / "README.md").read_text(encoding="utf-8")
    assert "The evaluator is built into Traigent" in readme
    assert "evaluator code that was not captured" not in readme


def test_readme_steps_name_what_is_there(run: Any, tmp_path: Path) -> None:
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "r")
    readme = (tmp_path / "r" / "README.md").read_text(encoding="utf-8")
    for text in (
        "Compare the files under `agent/source/` and `evaluator/source/`",
        "use the captured versions",
        "committed or not",
        "`agent/source/pkg/mod.py` belongs at `pkg/mod.py`",
        "the dataset (`dataset/examples.jsonl`)",
        "the run settings (`run/settings.json`)",
        "the model's own version and behaviour",
        "external services and data",
        "environment variables and keys",
    ):
        assert text in readme
    assert "Supply" not in readme


def test_readme_steps_say_what_must_be_supplied(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    every = tuple(load_snapshot(store, run.end).parts)
    bare = _craft(store, run.end, drop=every)
    checkout_snapshot(bare, store=store.locator(), to=tmp_path / "r")
    readme = (tmp_path / "r" / "README.md").read_text(encoding="utf-8")
    steps = readme.split("## How to rerun")[1]
    for text in (
        "commit is not in this snapshot",
        "No project source files are in this snapshot; supply the code",
        "neither a lockfile nor the list of installed packages",
        "Supply yourself, because this snapshot does not hold them: the dataset, "
        "the configuration space, the run settings, the prompts, "
        "the tool definitions, the values bound to the agent, the evaluator code "
        "that was not captured.",
    ):
        assert text in steps
    for absent in ("Use from this folder", "Compare", "packages.json", "git_diff"):
        assert absent not in steps


@pytest.mark.parametrize("locator", ["{}", "file://{}"])
def test_missing_store_folder_is_not_created(
    run: Any, tmp_path: Path, locator: str
) -> None:
    missing = tmp_path / "no-such-store"
    value = locator.format(missing)
    _refused(tmp_path, run.end, value, "--store folder does not exist")
    assert not missing.exists()


def test_help_says_the_storage_may_use_the_network() -> None:
    text = " ".join(_cli("--help").output.split())
    assert "no call to Traigent; your storage may itself use the network" in text
    assert "no network is used" not in text


def test_every_reason_code_has_plain_text() -> None:
    assert set(restore.REASON_TEXT) == set(REASON_CODES)


# -- verification ------------------------------------------------------------


def _blob_file(store: LocalDirStore, snapshot_id: str, part: str) -> Path:
    digest = load_snapshot(store, snapshot_id).manifest["parts"][part]["sha256"]
    return Path(store.locator().removeprefix("file://")) / blob_key(digest)


def test_changed_blob_writes_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    blob = _blob_file(store, run.end, "dataset/examples.jsonl")
    blob.write_bytes(blob.read_bytes().replace(b"YES", b"NOO"))
    _refused(tmp_path, run.end, store, "corrupt")


def test_missing_blob_writes_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    _blob_file(store, run.end, "dataset/examples.jsonl").unlink()
    _refused(tmp_path, run.end, store, "not_found")


def test_changed_manifest_writes_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    path = Path(store.locator().removeprefix("file://")) / manifest_key(run.end)
    path.write_bytes(path.read_bytes().replace(b'"size":', b'"size":1'))
    _refused(tmp_path, run.end, store, "does not match the snapshot ID")


def test_manifest_stored_under_another_id_writes_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    wrong = "sha256:" + "1" * 64
    root = Path(store.locator().removeprefix("file://"))
    (root / manifest_key(wrong)).parent.mkdir(parents=True)
    (root / manifest_key(wrong)).write_bytes(
        (root / manifest_key(run.end)).read_bytes()
    )
    _refused(tmp_path, wrong, store, "does not match the snapshot ID")


def test_blob_larger_than_declared_is_refused_unread(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    blob = _blob_file(store, run.end, "dataset/examples.jsonl")
    blob.write_bytes(blob.read_bytes() + b"x")
    _refused(tmp_path, run.end, store, "larger than it may be")


def test_manifest_over_the_fixed_size_is_refused(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = len(load_snapshot(run.store, run.end).manifest_bytes)
    monkeypatch.setattr(checkout_module, "MAX_MANIFEST_BYTES", size - 1)
    _refused(tmp_path, run.end, run.store, "larger than it may be")
    monkeypatch.setattr(checkout_module, "MAX_MANIFEST_BYTES", size)
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "ok")


@pytest.mark.parametrize(
    "target",
    ["sha256:" + "A" * 64, "sha256:abc", "../etc", ""],
)
def test_malformed_target_is_refused(tmp_path: Path, run: Any, target: str) -> None:
    _refused(tmp_path, target, run.store, "snapshot ID")


def test_phase_is_refused_with_a_snapshot_id(run: Any, tmp_path: Path) -> None:
    _refused(tmp_path, run.end, run.store, "applies to a run", phase="start")


def test_unreadable_records_write_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    bad = _craft(store, run.end, add={"agent/git.json": b"[1"})
    _refused(tmp_path, bad, store, "not readable")


# -- hostile paths -----------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../x",
        "a/../../x",
        "a/./x",
        "a//x",
        "C:/x",
        "c:x",
        "a/b:stream",
        "a\\b",
        "a\0b",
        "a\x1bb",
        "CON",
        "a/nul.txt",
        "a/Com1.py",
        "lpt9 .x",
        "aux/b",
        "a/x.",
        "a/x ",
        "a/" + "n" * 256,
        "a/" * 300 + "x",
        ".git/config",
        "agent/source/.GIT/hooks/post-checkout",
        "git~1/x",
        "",
    ],
)
def test_hostile_path_class_is_unsafe(path: str) -> None:
    assert restore.unsafe_path_reason(path) is not None
    with pytest.raises(CheckoutError, match="unsafe file name"):
        restore.check_part_paths([path])


@pytest.mark.parametrize(
    "paths",
    [
        ["a/File.py", "a/file.py"],
        ["Src/x", "src/y"],
        ["a/caf\u00e9", "a/cafe\u0301"],
        ["a", "a/b"],
        ["a/b", "A"],
        ["readme.MD"],
        ["Traigent-Checkout.json"],
        ["README.md/x"],
    ],
)
def test_colliding_names_are_refused(paths: list[str]) -> None:
    with pytest.raises(CheckoutError, match="colliding"):
        restore.check_part_paths(paths)


def test_ordinary_paths_are_accepted() -> None:
    restore.check_part_paths(
        ["agent/source/pkg/__init__.py", "agent/source/pkg/a.py", "environment/lock/x"]
    )


@pytest.mark.parametrize(
    "path",
    [
        "agent/source/CON.py",
        "agent/source/a:b.py",
        "agent/source/trail.",
        "agent/source/.git/config",
        "agent/source/" + "n" * 256,
        "README.md",
    ],
)
def test_hostile_manifest_with_matching_hashes_writes_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path, path: str
) -> None:
    hostile = _craft(store, run.end, add={path: b"x"})
    _refused(tmp_path, hostile, store, "file name")


@pytest.mark.parametrize(
    "path", ["../escape", "/abs", "a\\b", "a/../../b", "agent/source/n\0"]
)
def test_traversal_in_a_stored_manifest_writes_nothing(
    run: Any, store: LocalDirStore, tmp_path: Path, path: str
) -> None:
    hostile = _craft(store, run.end, add={path: b"x"})
    _refused(tmp_path, hostile, store, "corrupt")
    assert not (tmp_path / "escape").exists()


# -- the target folder -------------------------------------------------------


def _try(run: Any, to: Any, match: str) -> None:
    with pytest.raises(CheckoutError, match=match):
        checkout_snapshot(run.end, store=run.locator, to=to)


def test_non_empty_target_is_untouched(run: Any, tmp_path: Path) -> None:
    target = tmp_path / "full"
    target.mkdir()
    (target / "mine").write_bytes(b"keep")
    _try(run, target, "not an empty folder")
    assert _files(target) == {"mine": b"keep"}


def test_target_that_is_a_file_is_refused(run: Any, tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"keep")
    _try(run, tmp_path / "f", "not an empty folder")
    assert (tmp_path / "f").read_bytes() == b"keep"


def test_existing_empty_target_is_used(run: Any, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "empty")
    assert (tmp_path / "empty" / "README.md").is_file()


@pytest.mark.parametrize("to", ["link", "link/", "dangling"])
def test_symlinked_target_is_refused(run: Any, tmp_path: Path, to: str) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    _try(run, tmp_path / to, "symbolic link")
    assert list((tmp_path / "real").iterdir()) == []
    assert not (tmp_path / "nowhere").exists()


def test_symlinked_parent_is_resolved_once(run: Any, tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    result = checkout_snapshot(run.end, store=run.locator, to=tmp_path / "link" / "new")
    assert result.path == (tmp_path / "real").resolve() / "new"
    assert (tmp_path / "real" / "new" / "README.md").is_file()


@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_rename_never_replaces_what_appeared_meanwhile(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    target = out / "restored"
    real = os.replace

    def _appear_then_rename(source: Any, destination: Any) -> None:
        if kind == "file":
            target.write_bytes(b"theirs")
        elif kind == "folder":
            target.mkdir()
            (target / "theirs").write_bytes(b"theirs")
        else:
            target.symlink_to(tmp_path / "elsewhere")
        real(source, destination)

    monkeypatch.setattr(restore.os, "replace", _appear_then_rename)
    _try(run, target, "could not be written")

    assert [p.name for p in out.iterdir()] == ["restored"]
    if kind == "file":
        assert target.read_bytes() == b"theirs"
    elif kind == "folder":
        assert _files(target) == {"theirs": b"theirs"}
    else:
        assert target.is_symlink() and not (tmp_path / "elsewhere").exists()


def test_dotdot_current_folder_and_missing_parent_are_refused(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    _try(run, "../x", "no '..'")
    _try(run, ".", "current folder")
    _try(run, tmp_path / "no" / "such", "parent")
    assert not (tmp_path / "no").exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
@pytest.mark.parametrize("existing", [False, True])
def test_interruption_midway_leaves_nothing(
    run: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException],
    existing: bool,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    if existing:
        (out / "restored").mkdir()
    real, written = restore._write_file, []

    def _fail_third(root: Path, relative: str, data: bytes) -> None:
        if len(written) == 2:
            raise error()
        written.append(relative)
        real(root, relative, data)

    monkeypatch.setattr(restore, "_write_file", _fail_third)
    expected = CheckoutError if error is OSError else error
    with pytest.raises(expected):
        checkout_snapshot(run.end, store=run.locator, to=out / "restored")

    assert len(written) == 2
    assert [p.name for p in out.iterdir()] == (["restored"] if existing else [])
    assert not existing or list((out / "restored").iterdir()) == []


def test_limits_refuse_and_can_be_raised(run: Any, tmp_path: Path) -> None:
    parts = load_snapshot(run.store, run.end).parts
    size = sum(len(data) for data in parts.values())
    _refused(tmp_path, run.end, run.store, "max-parts", max_parts=len(parts) - 1)
    _refused(tmp_path, run.end, run.store, "max-total-bytes", max_total_bytes=size - 1)
    checkout_snapshot(
        run.end,
        store=run.locator,
        to=tmp_path / "ok",
        max_parts=len(parts),
        max_total_bytes=size,
    )
    refused = _cli(
        run.end, "--store", run.locator, "--to", str(tmp_path / "n"), "--max-parts", "1"
    )
    assert refused.exit_code == 1 and not (tmp_path / "n").exists()


# -- nothing is run, nothing is injected -------------------------------------


def test_nothing_restored_is_imported_or_executed(
    run: Any, store: LocalDirStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').close()\n".encode()
    hostile = _craft(
        store,
        run.end,
        add={
            "agent/source/conftest.py": code,
            "sitecustomize.py": code,
            "setup.py": code,
            "agent/source/state.pickle": pickle.dumps(marker),
        },
    )

    def _forbidden(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("checkout ran or unpickled something")

    for owner, name in (
        (subprocess, "Popen"),
        (os, "system"),
        (pickle, "loads"),
        (pickle, "load"),
    ):
        monkeypatch.setattr(owner, name, _forbidden)
    checkout_snapshot(hostile, store=store.locator(), to=tmp_path / "restored")

    assert not marker.exists()
    restored = str(tmp_path / "restored")
    assert not [
        m
        for m in list(sys.modules.values())
        if str(getattr(m, "__file__", "") or "").startswith(restored)
    ]
    assert restored not in sys.path


def test_snapshot_values_cannot_inject_control_sequences_or_markup(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    nasty = "\x1b[31m`\n# Heading\u202e<script>"
    hostile = _craft(
        store,
        run.end,
        add={
            "agent/git.json": json.dumps(
                {
                    "commit": nasty,
                    "dirty": nasty,
                    "uncommitted_files_excluded": 0,
                    "untracked_files_excluded": 0,
                }
            ).encode(),
            "environment/runtime.json": json.dumps(
                {"python_version": nasty, "platform": nasty}
            ).encode(),
            "run/settings.json": json.dumps({"random_seed": nasty}).encode(),
        },
    )
    checkout_snapshot(hostile, store=store.locator(), to=tmp_path / "restored")
    readme = (tmp_path / "restored" / "README.md").read_text(encoding="utf-8")

    assert "\x1b" not in readme and "\u202e" not in readme
    assert "\n# Heading" not in readme
    assert "git checkout" not in readme
    for line in readme.splitlines():
        if "<script>" in line:
            # Inside one code span: the value's own backtick was replaced.
            assert line.count("`") == 2
            assert line.index("`") < line.index("<script>") < line.rindex("`")


def test_terminal_output_is_escaped(run: Any, tmp_path: Path) -> None:
    result = _cli(run.end, "--store", run.locator, "--to", str(tmp_path / "a\x1b[31mb"))
    assert result.exit_code == 0, result.output
    assert "\x1b" not in result.output and "a\\x1b[31mb" in result.output


@pytest.mark.parametrize(
    "locator",
    [
        "s3://KEYID:{s}@bucket/prefix",
        "gs://bucket/prefix?token={s}",
        "azblob://host/container#sig={s}",
        "github+v2://x-access-token:{s}@owner/repo@main",
        "ftp://user:{s}@host/x",
        "file://user:{s}@/tmp/x",
    ],
)
def test_locator_credentials_are_never_printed(
    run: Any, tmp_path: Path, locator: str, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "s3cr" + secrets.token_hex(8)  # pragma: allowlist secret
    value = locator.format(s=secret)
    result = _cli(run.end, "--store", value, "--to", str(tmp_path / "x"))
    assert result.exit_code == 1, result.output
    assert secret not in result.output + caplog.text
    message = _refused(tmp_path, run.end, value, "SNAPSHOT_LOCATOR")
    assert secret not in message


# -- looking up a run --------------------------------------------------------


def _link(phase: str, snapshot_id: str, *reasons: str) -> dict[str, Any]:
    link: dict[str, Any] = {
        "phase": phase,
        "snapshot_id": snapshot_id,
        "status": "partial" if reasons else "complete",
        "reasons": list(reasons),
        "recorded_at": "2026-01-02T03:04:05Z",
    }
    if phase == "start":
        link["parent_run_ref"] = None
    return link


def _answer(start: Any, end: Any, ref: str = RUN_REF) -> dict[str, Any]:
    return {
        "success": True,
        "message": "Run snapshot links",
        "data": {"experiment_run_ref": ref, "start": start, "end": end},
    }


def _conforms(answer: Any) -> None:
    jsonschema.Draft7Validator(
        {
            "$ref": "#/definitions/RunSnapshotLinksResponseV1",
            "definitions": CONTRACT["definitions"],
        }
    ).validate(answer)


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A fake transport under the SDK's own client; set ``.reply``."""
    fake = Mock(requests=[], reply=None, key="tg_" + secrets.token_hex(20))
    monkeypatch.setenv("TRAIGENT_API_KEY", fake.key)
    monkeypatch.setenv("TRAIGENT_BACKEND_URL", "https://backend.example.invalid")
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "proj-1")
    real_client = httpx.AsyncClient

    def _handle(request: httpx.Request) -> httpx.Response:
        fake.requests.append(request)
        reply = fake.reply(request) if callable(fake.reply) else fake.reply
        status, body = reply
        if isinstance(body, bytes):
            return httpx.Response(status, content=body)
        return httpx.Response(status, json=body)

    def _client(*args: Any, **kwargs: Any) -> Any:
        kwargs["transport"] = httpx.MockTransport(_handle)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _client)
    return fake


def _serve(backend: Any, start: Any, end: Any, ref: str = RUN_REF) -> None:
    answer = _answer(start, end, ref)
    _conforms(answer)
    backend.reply = (200, answer)


def test_contract_reasons_are_the_sdk_reasons() -> None:
    assert set(CONTRACT["definitions"]["SnapshotReason"]["enum"]) == set(REASON_CODES)


@pytest.mark.parametrize("target", [RUN_REF, RUN_UUID])
def test_run_is_looked_up_with_the_authenticated_client(
    run: Any, backend: Any, tmp_path: Path, target: str
) -> None:
    _serve(backend, _link("start", run.start), _link("end", run.end))
    result = checkout_snapshot(target, store=run.locator, to=tmp_path / "r")

    (request,) = backend.requests
    assert request.method == "GET"
    assert request.url.path == (
        f"/api/v1/projects/proj-1/experiment-runs/{target}/snapshot-links"
    )
    assert request.headers["X-API-Key"] == backend.key
    assert (result.snapshot_id, result.status) == (run.end, "complete")
    assert not result.link_disagrees
    assert json.loads((tmp_path / "r" / "traigent-checkout.json").read_text()) == {
        "format": "tco1",
        "snapshot_id": run.end,
        "parent_run_ref": RUN_REF,
    }


def test_start_phase_of_a_run(run: Any, backend: Any, tmp_path: Path) -> None:
    _serve(backend, _link("start", run.start), _link("end", run.end))
    result = _cli(
        RUN_REF,
        "--store",
        run.locator,
        "--to",
        str(tmp_path / "r"),
        "--phase",
        "start",
    )
    assert result.exit_code == 0, result.output
    assert run.start in result.output


def test_missing_end_link_stops_and_does_not_use_start(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(backend, _link("start", run.start), None)
    _refused(tmp_path, RUN_REF, run.store, "no end snapshot.*--phase start")


def test_missing_start_link(run: Any, backend: Any, tmp_path: Path) -> None:
    _serve(backend, None, None)
    _refused(tmp_path, RUN_REF, run.store, "no start snapshot", phase="start")


@pytest.mark.parametrize("phase", ["end", "start"])
def test_input_change_from_the_link_makes_it_partial(
    run: Any, backend: Any, tmp_path: Path, phase: str
) -> None:
    _serve(
        backend,
        _link("start", run.start),
        _link("end", run.end, "INPUT_CHANGED_DURING_RUN"),
    )
    result = checkout_snapshot(
        RUN_REF, store=run.locator, to=tmp_path / "r", phase=phase
    )
    assert result.status == "partial"
    assert result.reasons == ("INPUT_CHANGED_DURING_RUN",)
    assert not result.link_disagrees
    readme = (tmp_path / "r" / "README.md").read_text(encoding="utf-8")
    assert "an input changed while the run was going" in readme


def test_partial_link_makes_the_result_partial(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(backend, None, _link("end", run.end, "NO_SEED"))
    result = _cli(RUN_REF, "--store", run.locator, "--to", str(tmp_path / "r"))
    assert result.exit_code == 3, result.output
    assert "Completeness: partial" in result.output
    assert "NO_SEED" in result.output and "disagrees" in result.output
    readme = (tmp_path / "r" / "README.md").read_text(encoding="utf-8")
    assert "Completeness: partial" in readme
    assert "the run had no random seed (reported by the server's link)." in readme
    assert "disagrees with the snapshot" in readme


def test_complete_link_cannot_hide_a_partial_snapshot(
    run: Any, store: LocalDirStore, backend: Any, tmp_path: Path
) -> None:
    partial = _craft(store, run.end, drop=("environment/lock/uv.lock",))
    _serve(backend, None, _link("end", partial))
    result = checkout_snapshot(RUN_REF, store=store.locator(), to=tmp_path / "r")
    assert (result.status, result.reasons) == ("partial", ("NO_LOCKFILE",))
    assert result.link_disagrees


@pytest.mark.parametrize("variable", ["TRAIGENT_OFFLINE", "TRAIGENT_OFFLINE_MODE"])
def test_offline_refuses_the_lookup_but_not_a_snapshot_id(
    run: Any,
    backend: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
) -> None:
    monkeypatch.setenv(variable, "true")
    message = _refused(tmp_path, RUN_REF, run.store, "offline mode")
    assert "pass the snapshot ID" in message and backend.requests == []
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "r")


def test_snapshot_id_never_touches_the_lookup(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbidden(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("an HTTP client was built")

    monkeypatch.setattr(httpx, "AsyncClient", _forbidden)
    monkeypatch.setattr(httpx, "Client", _forbidden)
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "r")


def test_lookup_needs_a_project(
    run: Any, backend: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID")
    _refused(tmp_path, RUN_REF, run.store, "--project-id")
    assert backend.requests == []


@pytest.mark.parametrize(
    ("status", "match"),
    [
        (401, "not signed in"),
        (403, "not allowed"),
        (404, "not found"),
        (500, "HTTP 500"),
        (302, "HTTP 302"),
    ],
)
def test_lookup_refusals(
    run: Any, backend: Any, tmp_path: Path, status: int, match: str
) -> None:
    marker = "body" + secrets.token_hex(8)
    backend.reply = (status, {"detail": marker})
    message = _refused(tmp_path, RUN_REF, run.store, match)
    assert marker not in message and backend.key not in message
    assert "backend.example" not in message


def _mutations() -> dict[str, Callable[[dict[str, Any]], Any]]:
    def _set(*path: str, value: Any) -> Callable[[dict[str, Any]], Any]:
        def change(answer: dict[str, Any]) -> None:
            node = answer
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value

        return change

    return {
        "success": _set("success", value=False),
        "message": _set("message", value="other"),
        "extra": _set("extra", value=1),
        "ref": _set("data", "experiment_run_ref", value="experiment_run_1"),
        "data-extra": _set("data", "extra", value=1),
        "phase": _set("data", "end", "phase", value="start"),
        "id": _set("data", "end", "snapshot_id", value="sha256:../x"),
        "status": _set("data", "end", "status", value="done"),
        "reason": _set("data", "end", "reasons", value=["MADE_UP"]),
        "reasons-vs-status": _set("data", "end", "reasons", value=["NO_SEED"]),
        "recorded": _set("data", "end", "recorded_at", value="yesterday"),
        **{
            f"recorded-{name}": _set("data", "end", "recorded_at", value=value)
            for name, value in {
                "month": "2026-13-02T03:04:05Z",
                "day": "2026-01-32T03:04:05Z",
                "hour": "2026-01-02T24:04:05Z",
                "minute": "2026-01-02T03:60:05Z",
                "second": "2026-01-02T03:04:60Z",
                "offset": "2026-01-02T03:04:05+24:00",
                "newline": "2026-01-02T03:04:05Z\n",
            }.items()
        },
        "link-extra": _set("data", "end", "extra", value=1),
        "parent": _set("data", "start", "parent_run_ref", value="x"),
    }


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_malformed_answers_are_refused(
    run: Any, backend: Any, tmp_path: Path, name: str
) -> None:
    answer = _answer(_link("start", run.start), _link("end", run.end))
    _conforms(answer)
    _mutations()[name](answer)
    with pytest.raises(jsonschema.ValidationError):
        _conforms(answer)
    backend.reply = (200, answer)
    _refused(tmp_path, RUN_REF, run.store, "not a valid list")


@pytest.mark.parametrize("body", [b"<html>", b"[]", b"null"])
def test_non_json_or_non_object_answers_are_refused(
    run: Any, backend: Any, tmp_path: Path, body: bytes
) -> None:
    backend.reply = (200, body)
    _refused(tmp_path, RUN_REF, run.store, "not a valid list")


def test_answer_about_another_run_is_refused(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(backend, None, _link("end", run.end), ref="experiment_run_" + "b" * 32)
    _refused(tmp_path, RUN_REF, run.store, "not a valid list")


async def test_lookup_works_inside_a_running_event_loop(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(backend, None, _link("end", run.end))
    result = checkout_snapshot(RUN_REF, store=run.locator, to=tmp_path / "r")
    assert result.snapshot_id == run.end


# -- a run ID, from the local index and from Traigent --------------------------


def _optimization_id(run: Any) -> str:
    return run.optimization_id


def test_run_id_is_found_offline_in_the_index_without_a_project(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")

    result = checkout_snapshot(
        _optimization_id(run), store=run.locator, to=tmp_path / "r"
    )

    assert result.snapshot_id == run.end
    assert "run index of your storage was used" in result.notes[0]
    assert result.notes[0] in (tmp_path / "r" / "README.md").read_text()
    start = checkout_snapshot(
        run.optimization_id, store=run.locator, to=tmp_path / "s", phase="start"
    )
    assert start.snapshot_id == run.start


def test_index_and_server_that_agree_are_said_to(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(backend, _link("start", run.start), _link("end", run.end))

    result = checkout_snapshot(run.uuid_run, store=run.locator, to=tmp_path / "r")

    assert result.snapshot_id == run.end
    assert "name the same snapshot" in result.notes[0]


def test_index_and_server_that_disagree_are_refused_with_both_named(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(backend, None, _link("end", run.start))

    message = _refused(tmp_path, run.uuid_run, run.store, "disagree")

    assert f"Traigent names {run.start}" in message
    assert f"--store storage names {run.end}" in message


@pytest.mark.parametrize(
    ("status", "text", "warned"),
    [
        (404, "does not know this run", False),
        (500, "HTTP 500", True),
        (401, "not signed in", True),
    ],
)
def test_server_failure_falls_back_to_the_index(
    run: Any, backend: Any, tmp_path: Path, status: int, text: str, warned: bool
) -> None:
    backend.reply = (status, {"error": "secret-body"})

    result = checkout_snapshot(run.uuid_run, store=run.locator, to=tmp_path / "r")

    assert result.snapshot_id == run.end
    assert text in result.notes[0] and "secret-body" not in result.notes[0]
    assert result.notes[0].startswith("WARNING") is warned


def test_no_credentials_means_traigent_is_not_asked(
    run: Any, backend: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRAIGENT_API_KEY")

    result = checkout_snapshot(run.uuid_run, store=run.locator, to=tmp_path / "r")

    assert backend.requests == []
    assert "Traigent was not asked" in result.notes[0]


def _index(store: LocalDirStore, run_id: str, snapshot_id: str, **claim: Any) -> None:
    record_run_snapshot(
        store,
        run_id,
        "end",
        snapshot_id=snapshot_id,
        status="complete",
        reasons=(),
        **claim,
        **WRITE,
    )


def _another_end(run: Any, store: LocalDirStore) -> str:
    """The end snapshot of "another run": as the run's, under another ID."""
    return _craft(store, run.end)


def test_a_run_id_the_server_does_not_know_is_asked_by_the_recorded_server_id(
    backend: Any, run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    # The server answers the server ID only, as for result.optimization_id.
    answer = _answer(None, _link("end", run.end), RUN_REF)
    backend.reply = lambda request: (
        (200, answer) if RUN_UUID_2 in str(request.url) else (404, {})
    )
    _index(store, "my-id", run.end, server_run_id=RUN_UUID_2)
    _index(store, OTHER_UUID, _another_end(run, store), server_run_id=RUN_UUID_2)

    result = checkout_snapshot("my-id", store=store.locator(), to=tmp_path / "r")

    assert "name the same snapshot" in result.notes[0]
    assert "asked about the server ID the run index records" in result.notes[0]
    assert result.parent_run_ref == RUN_REF
    # The same record naming another snapshot is refused, whichever ID is given.
    message = _refused(tmp_path, OTHER_UUID, store, "disagree")
    assert f"Traigent names {run.end}" in message


def test_the_id_the_caller_gives_is_not_redirected_by_a_record(
    backend: Any, run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    # The record claims another connected run, and names that run's snapshot.
    another = _another_end(run, store)
    own = _answer(None, _link("end", run.end), RUN_REF)
    other = _answer(None, _link("end", another), "experiment_run_" + "d" * 32)
    backend.reply = lambda request: (
        200,
        other if OTHER_UUID in str(request.url) else own,
    )
    _index(store, RUN_UUID_2, another, server_run_id=OTHER_UUID)

    _refused(tmp_path, RUN_UUID_2, store, "disagree")


@pytest.mark.parametrize("claim", [OTHER_UUID, None])
def test_a_server_id_the_caller_gives_is_never_swapped_for_a_recorded_one(
    backend: Any, run: Any, store: LocalDirStore, tmp_path: Path, claim: str | None
) -> None:
    another = _another_end(run, store)
    other = _answer(None, _link("end", another), "experiment_run_" + "d" * 32)
    # Traigent does not know the caller's ID; it knows the other run.
    backend.reply = lambda request: (
        (200, other) if OTHER_UUID in str(request.url) else (404, {})
    )
    _index(store, RUN_UUID_2, run.end, server_run_id=RUN_UUID_2)
    root = Path(store.locator().removeprefix("file://"))
    path = root / f"runs/{hashlib.sha256(RUN_UUID_2.encode()).hexdigest()}/end.json"
    record = json.loads(path.read_bytes())
    assert record["under_server_id"] is True
    record.update(snapshot_id=another, server_run_id=claim)
    path.chmod(0o600)
    path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")))

    _refused(tmp_path, RUN_UUID_2, store, "records another server ID")

    assert backend.requests == []


@pytest.mark.parametrize("claim", [OTHER_UUID, None])
def test_a_run_reference_record_must_claim_that_reference(
    run: Any, store: LocalDirStore, tmp_path: Path, claim: str | None
) -> None:
    _index(store, RUN_REF, run.end, server_run_id=claim)

    _refused(tmp_path, RUN_REF, store, "records another server ID")


def test_a_recorded_server_id_that_traigent_does_not_know_is_a_warning(
    backend: Any, run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    backend.reply = (404, {})
    _index(store, "my-id", run.end, server_run_id=RUN_UUID_2)

    result = checkout_snapshot("my-id", store=store.locator(), to=tmp_path / "r")

    assert result.notes[0].startswith("WARNING: the run index names a connected run")
    assert [str(r.url).count(RUN_UUID_2) for r in backend.requests] == [1]


def test_records_naming_two_connected_runs_are_refused(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    _index(store, "my-id", run.end, server_run_id=RUN_UUID_2)
    record_run_snapshot(
        store,
        "my-id",
        "start",
        snapshot_id=run.start,
        status="complete",
        reasons=(),
        server_run_id=OTHER_UUID,
        **WRITE,
    )

    _refused(tmp_path, "my-id", store, "two different connected runs")


def test_a_server_id_of_another_form_is_neither_written_nor_read(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="server_run_id"):
        _index(store, "my-id", run.end, server_run_id="x/../y")
    _index(store, "my-id", run.end, server_run_id=RUN_UUID_2)
    (path,) = Path(store.locator().removeprefix("file://")).glob(
        f"runs/{hashlib.sha256(b'my-id').hexdigest()}/end.json"
    )
    path.write_bytes(path.read_bytes().replace(RUN_UUID_2.encode(), b"x/../y"))

    _refused(tmp_path, "my-id", store, "corrupt")


def test_the_index_cannot_make_a_run_look_more_complete(
    run: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    record_run_snapshot(
        store,
        "my-run",
        "end",
        snapshot_id=run.end,
        status="partial",
        reasons=("NO_LOCKFILE",),
        **WRITE,
    )

    result = checkout_snapshot("my-run", store=store.locator(), to=tmp_path / "r")

    assert (result.status, result.reasons) == ("partial", ("NO_LOCKFILE",))
    assert "reported by the run's records" in (tmp_path / "r" / "README.md").read_text()


@pytest.mark.parametrize("target", ["x" * 201, "a b", "\x1b[2J", "-x"])
def test_an_unbounded_or_unprintable_run_id_is_refused_and_not_repeated(
    run: Any, tmp_path: Path, target: str
) -> None:
    message = _refused(tmp_path, target, run.store, "snapshot ID, a run reference")

    assert target not in message


def test_the_manifest_is_restored_as_stored(run: Any, tmp_path: Path) -> None:
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "r")

    data = (tmp_path / "r" / "traigent-manifest.json").read_bytes()
    assert digest_of(data) == run.end


@pytest.mark.parametrize(("target", "parent"), [(RUN_REF, RUN_REF), (None, None)])
def test_the_link_senders_reader_takes_the_marker_checkout_writes(
    run: Any, backend: Any, tmp_path: Path, target: str | None, parent: str | None
) -> None:
    _serve(backend, _link("start", run.start), _link("end", run.end))

    checkout_snapshot(target or run.end, store=run.locator, to=tmp_path / "r")

    assert read_checkout_parent(tmp_path / "r")["parent_run_ref"] == parent


def test_a_start_gap_carried_into_the_end_link_is_no_disagreement(
    run: Any, backend: Any, tmp_path: Path
) -> None:
    _serve(
        backend,
        _link("start", run.start, "NO_LOCKFILE"),
        _link("end", run.end, "NO_LOCKFILE"),
    )

    result = checkout_snapshot(RUN_REF, store=run.locator, to=tmp_path / "r")

    assert (result.status, result.link_disagrees) == ("partial", False)


@pytest.mark.parametrize("source", ["index end", "index start", "link"])
def test_a_reason_only_a_record_knows_is_a_gap_of_the_rerun(
    run: Any, backend: Any, store: LocalDirStore, tmp_path: Path, source: str
) -> None:
    code = "SECRET_DETECTED"
    if source == "link":
        _serve(backend, _link("start", run.start), _link("end", run.end, code))
        target = RUN_REF
    else:
        target = "my-run"
        for phase, snapshot_id in (("start", run.start), ("end", run.end)):
            noted = (code,) if source == f"index {phase}" else ()
            record_run_snapshot(
                store,
                target,
                phase,
                snapshot_id=snapshot_id,
                status="partial" if noted else "complete",
                reasons=noted,
                **WRITE,
            )

    checkout_snapshot(target, store=store.locator(), to=tmp_path / "r")

    assert load_inputs(tmp_path / "r").gaps == (code,)


@pytest.mark.parametrize(
    "damage",
    [
        None,
        {"reasons": ["NOT_A_CODE"]},
        {"snapshot_id": "sha256:" + "0" * 64},
        {"extra": 1},
    ],
)
def test_a_missing_or_malformed_reasons_file_is_a_gap(
    run: Any, tmp_path: Path, damage: dict[str, Any] | None
) -> None:
    checkout_snapshot(run.end, store=run.locator, to=tmp_path / "r")
    path = tmp_path / "r" / "traigent-reasons.json"
    assert load_inputs(tmp_path / "r").gaps == ()

    if damage is None:
        path.unlink()
    else:
        path.write_text(json.dumps({**json.loads(path.read_text()), **damage}))

    (gap,) = load_inputs(tmp_path / "r").gaps
    assert gap.startswith("traigent-reasons.json is missing")


def test_diff_shows_the_parent_the_server_link_has(run: Any, backend: Any) -> None:
    parent = "experiment_run_" + "c" * 32
    start = {**_link("start", run.start), "parent_run_ref": parent}
    _serve(backend, start, _link("end", run.end))

    done = CliRunner().invoke(
        cli, ["snapshot-diff", RUN_REF, run.end, "--store", run.locator]
    )

    assert done.exit_code == 0, done.output
    assert f"Restored from run: {parent}" in done.output
