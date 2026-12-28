"""Plain run snapshots: completeness, reason codes, drift, secrets, never failing."""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import traigent
from tests.unit.snapshot import helpers
from tests.unit.snapshot.helpers import AGENT as _AGENT
from tests.unit.snapshot.helpers import SCORER as _SCORER
from tests.unit.snapshot.helpers import load_module as _load
from traigent.api.types import TrialResult
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.identity.agent_build import declare_agent_assets
from traigent.security.redaction import contains_well_known_secret
from traigent.snapshot import ExecutionSnapshot, load_snapshot, lookup_run
from traigent.snapshot.backends import LocalDirStore
from traigent.snapshot.capture import (
    EvaluatorInputs,
    build_execution_snapshot,
    with_settings,
)
from traigent.snapshot.completeness import snapshot_reasons
from traigent.snapshot.run_capture import (
    REASON_CODES,
    PlainSnapshotRun,
    RunInputs,
    run_settings,
    snapshot_status,
)
from traigent.utils.api_key_formats import API_KEY_LENGTHS
from traigent.utils.exceptions import SnapshotBindingError

# Built by concatenation so that secret scanners do not flag this repository.
_FAKE_KEY = "AK" + "IA" + "Q7" * 8


pytestmark = pytest.mark.usefixtures("run_env")


def _trial(config: Any = None) -> TrialResult:
    return TrialResult(
        trial_id="t1",
        config={"temperature": 0.1} if config is None else config,
        metrics={"examples_attempted": 1},
        status="completed",
        duration=0.0,
        timestamp=__import__("datetime").datetime.now(),
    )


def _dataset(payload: Any = "q") -> Dataset:
    return Dataset([EvaluationExample({"text": payload}, "YES")], name="d")


def _inputs(project: Any, **changes: Any) -> RunInputs:
    values: dict[str, Any] = {
        "dataset": _dataset(),
        "configuration_space": {"temperature": [0.1, 0.2]},
        "agent": project.agent,
        "evaluator": EvaluatorInputs(scoring_function=project.scorer),
        "agent_key": "support",
        "settings": {"algorithm": "random", "algorithm_kwargs": {"random_seed": 7}},
    }
    values.update(changes)
    return RunInputs(**values)


def _build(project: Any, *, trials: Any = None, **changes: Any) -> Any:
    """The end capture of a run whose one trial won."""
    result = SimpleNamespace(
        best_config={"temperature": 0.1},
        trials=[_trial()] if trials is None else trials,
        algorithm="RandomSearchOptimizer",
        metadata={"best_trial_id": "t1"},
    )
    return _inputs(project, **changes).build(result=result)


def test_fully_captured_inputs_are_complete(project: Any) -> None:
    snapshot = _build(project)
    assert snapshot_status(snapshot) == ("complete", ())
    parts = snapshot.parts
    assert json.loads(parts["agent/assets/prompts.json"]) == {"system": "be brief"}
    assert json.loads(parts["agent/assets/tool_definitions.json"]) == {}
    assert parts["environment/lock/uv.lock"] == b"version = 1\n"
    assert set(json.loads(parts["environment/runtime.json"])) == {
        "python_version",
        "python_implementation",
        "platform",
        "sdk_version",
    }
    assert json.loads(parts["environment/packages.json"])
    assert json.loads(parts["run/settings.json"])["random_seed"] == 7
    assert json.loads(parts["trials/trials.jsonl"]) == {
        "trial_id": "t1",
        "configuration": {"temperature": 0.1},
        "status": "completed",
        "metrics": {"examples_attempted": 1},
        "examples": [0],
        "selected": True,
    }
    assert f"evaluator/source/{project.scorer_file.name}" in parts
    assert snapshot.manifest["fingerprints"]["agent_build_digest"] is not None


def _no_source(project: Any) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec("def dyn(a, b=None):\n    return 1\n", namespace)
    return namespace


@pytest.mark.parametrize(
    ("code", "changes"),
    [
        ("AGENT_SOURCE_UNAVAILABLE", lambda p: {"agent": _no_source(p)["dyn"]}),
        (
            "AGENT_STATE_UNAVAILABLE",
            lambda p: {"agent": functools.partial(p.agent, object())},
        ),
        ("PROMPTS_NOT_CAPTURED", lambda p: {"agent": helpers.sample_agent}),
        ("TOOLS_NOT_CAPTURED", lambda p: {"agent": helpers.sample_agent}),
        ("DATASET_NOT_CAPTURED", lambda p: {"dataset": _dataset(payload=object())}),
        (
            "EVALUATOR_NOT_CAPTURED",
            lambda p: {
                "evaluator": EvaluatorInputs(scoring_function=_no_source(p)["dyn"])
            },
        ),
        (
            "CONFIG_SPACE_NOT_CAPTURED",
            lambda p: {"configuration_space": {"a": [object()]}},
        ),
        ("TRIALS_NOT_CAPTURED", lambda p: {"trials": [_trial({"a": object()})]}),
        ("SETTINGS_NOT_CAPTURED", lambda p: {"settings": None}),
        ("NO_SEED", lambda p: {"settings": {"algorithm": "random"}}),
    ],
)
def test_reason_codes_from_inputs(project: Any, code: str, changes: Any) -> None:
    status, reasons = snapshot_status(_build(project, **changes(project)))
    assert status == "partial"
    assert code in reasons and set(reasons) <= REASON_CODES


@pytest.mark.parametrize(
    ("code", "change"),
    [
        ("NO_LOCKFILE", "no_lockfile"),
        ("GIT_UNAVAILABLE", "no_git"),
        ("UNCOMMITTED_CODE_NOT_CAPTURED", "edit"),
        ("UNTRACKED_FILES_NOT_CAPTURED", "untracked"),
    ],
)
def test_reason_codes_from_the_project(project: Any, code: str, change: str) -> None:
    if change == "no_lockfile":
        helpers.git(project.repo, "rm", "-q", "uv.lock")
        helpers.git(project.repo, "commit", "-q", "-m", "drop lock")
    elif change == "no_git":
        (project.repo / ".git").rename(project.repo / "not-git")
    elif change == "edit":
        # A committed file that is not stored; a changed stored one is captured.
        notes = project.repo / "notes.txt"
        notes.write_text("1", encoding="utf-8")
        helpers.git(project.repo, "add", notes.name)
        helpers.git(project.repo, "commit", "-q", "-m", "notes")
        notes.write_text("2", encoding="utf-8")
    else:
        (project.repo / "new.txt").write_text("x", encoding="utf-8")
    status, reasons = snapshot_status(_build(project))
    assert status == "partial" and code in reasons
    if change in ("no_lockfile", "edit"):
        assert reasons == (code,)


def test_digest_only_asset_is_unavailable(project: Any) -> None:
    declare_agent_assets(project.agent, prompts={"system": "sha256:" + "a" * 64})
    snapshot = _build(project)
    assert dict(snapshot.unavailable())["agent/assets/prompts.json"] == "DIGEST_ONLY"
    assert snapshot_status(snapshot) == ("partial", ("PROMPTS_NOT_CAPTURED",))


def test_identical_inputs_differ_only_in_digest(project: Any) -> None:
    first, second = _build(project), _build(project)
    assert first.manifest_digest != second.manifest_digest
    assert first.manifest["parts"] == second.manifest["parts"]


# ------------------------------------------------------------------ whole runs


def _optimized(
    project: Any,
    store: Any,
    *,
    dataset: Dataset | None = None,
    offline: bool = True,
    builtin: bool = False,
    **decorator: Any,
) -> Any:
    return traigent.optimize(
        eval_dataset=dataset or _dataset(),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=None if builtin else project.scorer,
        execution={"offline": offline, "snapshot_store": store},
        **decorator,
    )(project.agent)


def _run(optimized: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("random_seed", 7)
    kwargs.setdefault("max_trials", 2)
    return optimized.optimize_sync(**kwargs)


def test_plain_run_is_complete_and_has_both_refs(
    project: Any, store: LocalDirStore, tmp_path: Path
) -> None:
    result = _run(_optimized(project, store))
    assert (result.snapshot_status, result.snapshot_reasons) == ("complete", ())
    start = load_snapshot(store, result.snapshot_start_ref.manifest_digest)
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    assert dict(start.unavailable())["trials/trials.jsonl"] == "NOT_REQUESTED"
    rows = end.parts["trials/trials.jsonl"].decode().splitlines()
    assert len(rows) == len(result.trials) == 2
    settings = json.loads(end.parts["run/settings.json"])
    assert settings["max_trials"] == 2 and settings["random_seed"] == 7
    assert settings["parallel"]
    assert result.client_evidence_path is None
    assert not (tmp_path / "home" / ".traigent" / "certification").exists()


@pytest.mark.backend_online
def test_plain_online_run_never_touches_the_certificate_service(
    project: Any, store: LocalDirStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.certification import snapshot_binding, transport
    from traigent.cloud.session_types import SessionCreationResult
    from traigent.core.backend_session_manager import BackendSessionManager

    def _touched(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("certificate service touched")

    monkeypatch.setattr(snapshot_binding, "default_transport", _touched)
    monkeypatch.setattr(snapshot_binding, "check_g1_readiness", _touched)
    monkeypatch.setattr(transport.BackendG1Transport, "__init__", _touched)
    backend = Mock()
    backend.create_session = Mock(
        return_value=SessionCreationResult.connected(session_id="s1")
    )
    backend.get_session_mapping = Mock(
        return_value=Mock(experiment_run_id="run-1", experiment_id="exp-1")
    )
    backend.auth_manager = Mock(has_api_key=Mock(return_value=True))
    monkeypatch.setattr(
        BackendSessionManager, "create_backend_client", staticmethod(lambda _c: backend)
    )
    monkeypatch.setattr(BackendSessionManager, "_egress_disabled", lambda self: False)
    canary = "PROMPT-CANARY-" + "91c4"
    declare_agent_assets(project.agent, prompts={"system": canary})

    result = _run(_optimized(project, store, offline=False), algorithm="random")

    assert result.snapshot_start_ref is not None and result.snapshot_ref is not None
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    assert canary in end.parts["agent/assets/prompts.json"].decode()
    assert backend.create_session.called
    kwargs = backend.create_session.call_args.kwargs
    assert not {"snapshot_g1_required", "snapshot_g1_deadline_days"} & set(kwargs)
    assert canary not in repr(backend.mock_calls)


def test_declared_content_stays_out_of_session_and_trial_payloads(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.identity.agent_build import collect_agent_build_base

    canary = "PROMPT-CANARY-" + "77aa"
    declare_agent_assets(project.agent, prompts={"system": canary})
    base = collect_agent_build_base(project.agent, agent_id="support")
    assert base is not None
    assert canary not in json.dumps(base.manifest("sha256:" + "0" * 64))
    assert canary not in repr(project.agent.__dict__)


@pytest.mark.parametrize("target", ["agent", "prompt", "dataset", "evaluator"])
def test_input_changed_during_the_run(
    project: Any, store: LocalDirStore, target: str
) -> None:
    payload = {"n": 0}

    def change() -> None:
        if target == "agent":
            project.agent_file.write_text(
                _AGENT.replace('"YES"', '"CHANGED"'), encoding="utf-8"
            )
        elif target == "evaluator":
            project.scorer_file.write_text(
                _SCORER.replace("1.0", "0.25"), encoding="utf-8"
            )
        elif target == "prompt":
            declare_agent_assets(project.agent, prompts={"system": "be long"})
        else:
            payload["n"] += 1

    project.module.HOOK = change
    result = _run(_optimized(project, store, dataset=_dataset(payload=payload)))
    assert result.snapshot_status == "partial"
    assert "INPUT_CHANGED_DURING_RUN" in result.snapshot_reasons
    assert result.snapshot_ref is not None


def test_a_module_imported_during_the_run_is_not_a_change(
    project: Any, store: LocalDirStore
) -> None:
    late = project.repo / "late_helper_module.py"
    late.write_text("VALUE = 1\n", encoding="utf-8")
    helpers.git(project.repo, "add", late.name)
    helpers.git(project.repo, "commit", "-q", "-m", "late")
    project.module.HOOK = lambda: _load(project.repo, "late_helper_module")
    try:
        result = _run(_optimized(project, store))
    finally:
        sys.modules.pop("late_helper_module", None)
    assert result.snapshot_reasons == ()
    member = "agent/source/late_helper_module.py"
    start = load_snapshot(store, result.snapshot_start_ref.manifest_digest)
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    assert member not in start.parts
    assert end.parts[member] == b"VALUE = 1\n"


def test_planted_credential_is_stored_and_reported_nowhere(
    project: Any,
    store: LocalDirStore,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project.scorer_file.write_text(f'KEY = "{_FAKE_KEY}"\n' + _SCORER, encoding="utf-8")
    declare_agent_assets(project.agent, prompts={"system": "key\n" + _FAKE_KEY})
    with caplog.at_level(logging.DEBUG):
        result = _run(_optimized(project, store, dataset=_dataset(payload=_FAKE_KEY)))
    assert result.snapshot_status == "partial"
    assert {
        "SECRET_DETECTED",
        "DATASET_NOT_CAPTURED",
        "PROMPTS_NOT_CAPTURED",
        "EVALUATOR_NOT_CAPTURED",
    } <= set(result.snapshot_reasons)
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    # Booleans first: a failing assertion must not print the haystack.
    stored = any(
        _FAKE_KEY.encode() in path.read_bytes()
        for path in (tmp_path / "store").rglob("*")
        if path.is_file()
    )
    logged = _FAKE_KEY in caplog.text
    shown = _FAKE_KEY in (
        repr(end) + repr(result.snapshot_ref) + repr(result.snapshot_reasons)
    )
    assert (stored, logged, shown) == (False, False, False)


@pytest.mark.parametrize(
    "secret",
    [
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        _FAKE_KEY,
        "ghp_" + "a1" * 18,
        "github_pat_" + "a1" * 20,
        "xox" + "b-" + "1234567890-abc",
        "sk-" + "a1" * 24,
        "sk-proj-" + "a1" * 24,
        "sk-ant-" + "a1" * 24,
        "AIza" + "b" * 35,
    ],
)
def test_well_known_credential_formats_are_detected(secret: str) -> None:
    for data in (secret, f"x = '{secret}'", f'{{"a":"line\\n{secret}"}}'):
        found = contains_well_known_secret(data.encode())
        assert found, "a credential format was missed"


def test_ordinary_identifiers_are_not_credentials() -> None:
    for text in (
        "api_endpoint_url_setting",
        "sk-learn-is-a-python-library-name",
        "task-AKIA",
        "Bearer authentication is required",
    ):
        assert not contains_well_known_secret(text.encode()), text


class _FailingStore(LocalDirStore):
    def create_if_absent(self, key: str, data: bytes, **kwargs: Any) -> Any:
        raise RuntimeError("STORE-DETAIL-CANARY")


def test_a_failing_store_does_not_fail_a_plain_run(
    project: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        result = _run(_optimized(project, _FailingStore(tmp_path / "store")))
    assert len(result.trials) == 2
    assert result.snapshot_status == "unavailable"
    assert result.snapshot_reasons == ()
    assert result.snapshot_ref is None and result.snapshot_start_ref is None
    warnings = [r for r in caplog.records if "Execution snapshot" in r.getMessage()]
    assert len(warnings) == 1 and warnings[0].exc_info is None
    assert "STORE-DETAIL-CANARY" not in caplog.text


def test_incomplete_capture_does_not_block_a_plain_run(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store, dataset=_dataset(payload=object())))
    assert result.snapshot_status == "partial"
    assert "DATASET_NOT_CAPTURED" in result.snapshot_reasons


def test_manual_snapshot_without_settings_is_partial() -> None:
    snapshot = build_execution_snapshot(agent=helpers.sample_agent)
    assert snapshot_status(snapshot)[0] == "partial"


# ------------------------------------------------------- names holding a secret


def _nowhere(snapshot: Any, secret: str) -> bool:
    """The secret is in no manifest byte, part name, part or ``repr``."""
    blob = snapshot.manifest_bytes + b"".join(snapshot.parts.values())
    return secret.encode() not in blob and secret not in repr(snapshot)


def test_a_credential_in_a_helper_file_name_is_not_stored(project: Any) -> None:
    name = f"helper_{_FAKE_KEY}"
    (project.repo / f"{name}.py").write_text("VALUE = 1\n", encoding="utf-8")
    _load(project.repo, name)
    try:
        snapshot = _build(project)
    finally:
        sys.modules.pop(name, None)
    hidden = _nowhere(snapshot, _FAKE_KEY)
    assert hidden
    redacted = {
        path.rsplit("/", 1)[0]
        for path, reason in snapshot.unavailable()
        if reason == "SECRET_DETECTED" and "/redacted-" in path
    }
    assert redacted == {"agent/source", "evaluator/source"}
    assert {
        "AGENT_SOURCE_UNAVAILABLE",
        "EVALUATOR_NOT_CAPTURED",
        "SECRET_DETECTED",
    } <= set(snapshot_status(snapshot)[1])


def test_a_credential_in_a_metric_name_is_not_stored(project: Any) -> None:
    snapshot = _build(
        project,
        evaluator=EvaluatorInputs(metric_functions={_FAKE_KEY: project.scorer}),
    )
    hidden = _nowhere(snapshot, _FAKE_KEY)
    assert hidden
    assert any(
        path.startswith("evaluator/metric/redacted-")
        for path, _ in snapshot.unavailable()
    )


def test_a_credential_in_the_entry_path_or_a_package_name_is_not_stored(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traigent.snapshot import capture

    name = f"entry_{_FAKE_KEY}"
    (project.repo / f"{name}.py").write_text(
        "def run(text):\n    return text\n", encoding="utf-8"
    )
    module = _load(project.repo, name)
    monkeypatch.setattr(
        capture.metadata,
        "distributions",
        lambda: [Mock(read_text=lambda _name: f"Name: {_FAKE_KEY}\nVersion: 1\n")],
    )
    try:
        snapshot = _build(project, agent=module.run)
    finally:
        sys.modules.pop(name, None)
    hidden = _nowhere(snapshot, _FAKE_KEY)
    assert hidden
    unavailable = dict(snapshot.unavailable())
    assert unavailable["agent/git.json"] == "SECRET_DETECTED"
    assert unavailable["environment/packages.json"] == "SECRET_DETECTED"


# ------------------------------------------------- status by phase, evaluators


def test_trials_count_only_after_the_run(project: Any, store: LocalDirStore) -> None:
    result = _run(_optimized(project, store))
    assert (result.snapshot_start_status, result.snapshot_start_reasons) == (
        "complete",
        (),
    )
    unseeded = _optimized(project, store).optimize_sync(max_trials=1)
    assert unseeded.snapshot_start_reasons == ("NO_SEED",)
    assert unseeded.snapshot_start_status == "partial"


def test_a_failed_start_capture_has_an_unavailable_start_status(
    project: Any, tmp_path: Path
) -> None:
    result = _run(_optimized(project, _FailingStore(tmp_path / "store")))
    assert (result.snapshot_start_status, result.snapshot_start_reasons) == (
        "unavailable",
        (),
    )


class _FirstWriteFails(LocalDirStore):
    failed = False

    def create_if_absent(self, key: str, data: bytes, **kwargs: Any) -> Any:
        if not self.failed and not key.startswith("."):
            self.failed = True
            raise RuntimeError("STORE-DETAIL-CANARY")
        return super().create_if_absent(key, data, **kwargs)


def test_a_failed_start_capture_does_not_block_the_end(
    project: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _FirstWriteFails(tmp_path / "store")
    with caplog.at_level(logging.WARNING):
        result = _run(_optimized(project, store))
    assert result.snapshot_start_status == "unavailable"
    assert result.snapshot_start_ref is None
    assert result.snapshot_ref is not None
    assert (result.snapshot_status, result.snapshot_reasons) == (
        "partial",
        ("START_NOT_CAPTURED",),
    )
    # The record holds the end snapshot's own status; the code is local only.
    found = lookup_run(store, result.optimization_id)
    assert found.start is None
    assert found.end is not None
    assert found.end.snapshot_id == result.snapshot_ref.manifest_digest
    assert (found.end.status, found.end.reasons) == ("complete", ())
    for record in (tmp_path / "store" / "runs").rglob("*.json"):
        assert b"START_NOT_CAPTURED" not in record.read_bytes()
    warnings = [r for r in caplog.records if "Execution snapshot" in r.getMessage()]
    assert len(warnings) == 1 and "STORE-DETAIL-CANARY" not in caplog.text


def test_certificate_mode_still_refuses_a_failed_start(
    project: Any, tmp_path: Path
) -> None:
    optimized = traigent.optimize(
        eval_dataset=_dataset(),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=project.scorer,
        execution={
            "offline": True,
            "snapshot_store": _FirstWriteFails(tmp_path / "store"),
            "snapshot_certificate": True,
        },
    )(project.agent)
    with pytest.raises(SnapshotBindingError):
        _run(optimized)
    assert not (tmp_path / "store" / "runs").exists()


def test_a_builtin_evaluator_is_not_a_missing_evaluator(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store, builtin=True))
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    assert dict(end.unavailable())["evaluator/source"] == "BUILTIN_EVALUATOR"
    assert (result.snapshot_status, result.snapshot_reasons) == ("complete", ())


def test_an_external_evaluator_is_a_missing_evaluator(project: Any) -> None:
    snapshot = _build(
        project,
        evaluator=EvaluatorInputs(external={"kind": "hybrid_api", "endpoint": None}),
    )
    assert "EVALUATOR_NOT_CAPTURED" in snapshot_status(snapshot)[1]


# ------------------------------------------------------------------ settings


def _settings(store: Any, result: Any) -> dict[str, Any]:
    end = load_snapshot(store, result.snapshot_ref.manifest_digest)
    return dict(json.loads(end.parts["run/settings.json"]))


def test_options_that_change_a_run_are_stored(
    project: Any, store: LocalDirStore
) -> None:
    optimized = _optimized(
        project,
        store,
        default_config={"temperature": 0.1},
        plateau_window=5,
        plateau_epsilon=0.0,
    )
    result = _run(optimized, max_examples=1, cost_limit=3.5)
    settings = _settings(store, result)
    expected = {
        "max_examples": 1,
        "cost_limit": 3.5,
        "plateau_window": 5,
        "plateau_epsilon": 0.0,
        "default_config": {"temperature": 0.1},
        "samples_include_pruned": True,
        "offline": True,
    }
    assert expected.items() <= settings["options"].items()
    assert settings["omitted_options"] is False
    assert result.snapshot_status == "complete"


def _constraint(config: Any) -> bool:
    return True


def test_an_option_that_is_not_stored_is_reported(
    project: Any, store: LocalDirStore
) -> None:
    result = _run(_optimized(project, store, constraints=[_constraint]))
    assert _settings(store, result)["omitted_options"] is True
    assert result.snapshot_reasons == ("SETTINGS_NOT_CAPTURED",)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("unlisted_option", "OPTION-CANARY"),
        ("default_config", {"base_url": "OPTION-CANARY"}),
        ("default_config", {"api_key": "OPTION-CANARY"}),  # pragma: allowlist secret
        ("default_config", {"headers": {"x": "OPTION-CANARY"}}),
        ("metric_name", "https://host.invalid/OPTION-CANARY"),
        ("cost_limit", object()),
    ],
)
def test_unstorable_settings_are_dropped_and_flagged(
    name: str, value: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        settings = run_settings(
            {"algorithm_kwargs": {name: value}, "options": {"max_examples": 3}}
        )
    assert settings is not None
    assert settings["omitted_options"] is True
    assert settings["options"] == {"max_examples": 3}
    assert "OPTION-CANARY" not in json.dumps(settings) + caplog.text


def test_the_start_snapshot_bytes_are_not_kept_during_the_run(
    project: Any, store: LocalDirStore
) -> None:
    run = PlainSnapshotRun(store)
    run.capture_s0(
        dataset=_dataset(),
        configuration_space={"temperature": [0.1]},
        agent=project.agent,
        evaluator=EvaluatorInputs(scoring_function=project.scorer),
        offline=True,
        agent_key="support",
    )
    held = list(vars(run).values())
    assert run._start_states and not any(
        isinstance(value, (ExecutionSnapshot, bytes)) for value in held
    )


# ---------------------------------------- Traigent keys and URL credentials
# Every value is assembled at run time: no credential-shaped literal is committed.


def _traigent_key(prefix: str, length: int) -> str:
    return prefix + ("aB3" * length)[: length - len(prefix)]


def _url(userinfo: str, scheme: str = "https") -> str:
    return scheme + "://" + userinfo + "@" + "index.example.invalid/simple"


_PASSWORD = "pw-" + "Zq81" * 3  # pragma: allowlist secret
_TOKEN = "tok" + "9f8e7d6c5b4a" * 2  # pragma: allowlist secret


@pytest.mark.parametrize(("prefix", "length"), sorted(API_KEY_LENGTHS.items()))
def test_traigent_api_keys_are_detected_at_their_exact_length(
    prefix: str, length: int
) -> None:
    key = _traigent_key(prefix, length)
    for text in (key, f'KEY = "{key}"', f"TRAIGENT_API_KEY={key}\n", f"x\\n{key}"):
        found = contains_well_known_secret(text.encode())
        assert found, prefix
    for text in (
        key[:-1],
        key + "a",
        "my" + key,
        "my_" + key,
        prefix + "endpoint_url_setting",
    ):
        found = contains_well_known_secret(text.encode())
        assert not found, prefix


@pytest.mark.parametrize(
    "text",
    [
        _url("user:" + _PASSWORD),
        _url(":" + _PASSWORD),
        _url("__token__:" + _TOKEN),
        _url(_TOKEN),
        _url(_TOKEN + ":"),
        _url("git:" + _PASSWORD, "git+https"),
        _url("app:" + _PASSWORD, "postgresql"),
        "--extra-index-url " + _url("user:" + _PASSWORD),
        'source = { registry = "' + _url("user:" + _PASSWORD) + '" }',
    ],
)
def test_credentials_inside_a_url_are_detected(text: str) -> None:
    found = contains_well_known_secret(text.encode())
    assert found, "a URL credential was missed"


@pytest.mark.parametrize(
    "text",
    [
        _url("git", "ssh"),
        _url("git", "git+ssh"),
        _url(_TOKEN, "ssh"),
        _url("john.doe"),
        _url("user:${TOKEN}"),
        _url("user:{password}"),
        _url("user:$PASS"),
        _url("user:<password>"),
        _url("user:%s"),
        _url("user:****"),
        _url("${TOKEN}"),
        _url("{token}"),
        "https://host.invalid:8080/a@b",
        "https://host.invalid/?email=a:b@c.invalid",
        "git+https://github.com/org/repo@v1.2.3",
        '{"url": "https://host.invalid", "owner": "a:b@c.invalid"}',
    ],
)
def test_ordinary_urls_are_not_credentials(text: str) -> None:
    assert not contains_well_known_secret(text.encode()), text


def test_a_lockfile_with_an_index_password_is_not_stored(
    project: Any,
    store: LocalDirStore,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    lock = 'source = { registry = "' + _url("user:" + _PASSWORD) + '" }\n'
    (project.repo / "uv.lock").write_text(lock, encoding="utf-8")
    helpers.git(project.repo, "commit", "-q", "-am", "private index")
    with caplog.at_level(logging.DEBUG):
        result = _run(_optimized(project, store))
    assert result.snapshot_reasons == ("NO_LOCKFILE", "SECRET_DETECTED")
    stored = any(
        _PASSWORD.encode() in path.read_bytes()
        for path in (tmp_path / "store").rglob("*")
        if path.is_file()
    )
    logged = _PASSWORD in caplog.text
    shown = _PASSWORD in repr(result) + repr(result.snapshot_ref)
    assert (stored, logged, shown) == (False, False, False)


# ------------------------------------------------------- the store's size limit

_LIMIT = 40_000


class _LimitedStore(LocalDirStore):
    max_object_bytes = _LIMIT


def test_a_part_over_the_store_limit_is_recorded_not_lost(
    project: Any, tmp_path: Path
) -> None:
    store = _LimitedStore(tmp_path / "store")
    result = _run(_optimized(project, store, dataset=_dataset("x" * (2 * _LIMIT))))
    for ref in (result.snapshot_start_ref, result.snapshot_ref):
        assert ref is not None
        snapshot = load_snapshot(store, ref.manifest_digest)
        assert dict(snapshot.unavailable())["dataset/examples.jsonl"] == "TOO_LARGE"
    assert result.snapshot_start_status == result.snapshot_status == "partial"
    assert "DATASET_NOT_CAPTURED" in result.snapshot_reasons
    assert "INPUT_CHANGED_DURING_RUN" not in result.snapshot_reasons
    files = [p for p in (tmp_path / "store").rglob("*") if p.is_file()]
    assert files and all(p.stat().st_size <= _LIMIT for p in files)


def test_certificate_mode_refuses_a_part_over_the_store_limit(
    project: Any, tmp_path: Path
) -> None:
    optimized = traigent.optimize(
        eval_dataset=_dataset("x" * (2 * _LIMIT)),
        objectives=["accuracy"],
        configuration_space={"temperature": [0.1, 0.2]},
        scoring_function=project.scorer,
        execution={
            "offline": True,
            "snapshot_store": _LimitedStore(tmp_path / "store"),
            "snapshot_certificate": True,
        },
    )(project.agent)
    with pytest.raises(SnapshotBindingError):
        _run(optimized)


def test_settings_grown_over_the_limit_are_marked_too_large() -> None:
    snapshot = build_execution_snapshot(settings={"random_seed": 1})
    size = len(snapshot.parts["run/settings.json"])
    grown = with_settings(
        snapshot, {"input_changed_during_run": True}, max_part_bytes=size
    )
    assert "run/settings.json" not in grown.parts
    assert dict(grown.unavailable())["run/settings.json"] == "TOO_LARGE"


def test_unstored_code_over_the_limit_is_a_reason() -> None:
    manifest = {
        "parts": {
            "agent/unstored_code.json": {
                "status": "unavailable",
                "reason": "TOO_LARGE",
            }
        },
        "snapshot_coverage": {"agent_gaps": []},
    }
    assert snapshot_reasons(manifest, {}) == ("AGENT_SOURCE_UNAVAILABLE",)
