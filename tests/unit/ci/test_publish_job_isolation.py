"""The job that holds the PyPI trusted-publishing token runs no other code.

``id-token: write`` lets any process in the job request an OIDC token that the
PyPI trusted publisher accepts for this workflow. So that job must contain only
the SHA-pinned upload action and an artifact download: no checkout, no package
installs, no test suite, no example scripts. Everything that executes
third-party code (build tools, ``.[dev,all]``, tests, examples) runs in jobs
without ``id-token``, and the build tools are installed from a hash-locked file.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from strict_workflow_yaml import load_workflow

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "publish.yml"
_LOCK = _REPO_ROOT / "scripts" / "ci" / "release-build-tools.txt"
_UPLOAD_ACTION = "pypa/gh-action-pypi-publish"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"
_DIGEST_STEP = "Verify distribution digests from the build job"
_ALLOWED_PUBLISH_SHELL_STEPS = {"Create deployment summary", _DIGEST_STEP}


def _normalized(run: str) -> str:
    return "\n".join(line.rstrip() for line in run.strip().splitlines())


_ALLOWED_PUBLISH_ACTIONS = {
    "actions/download-artifact",
    _UPLOAD_ACTION,
}


def _jobs() -> dict[str, Any]:
    return load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))["jobs"]


def _lower_permissions(permissions: Any) -> Any:
    """Permission keys/values are case-insensitive to GitHub; compare them that way."""
    if isinstance(permissions, dict):
        return {
            str(k).lower(): (str(v).lower() if isinstance(v, str) else v)
            for k, v in permissions.items()
        }
    if isinstance(permissions, str):
        return permissions.lower()
    return permissions


def _permissions_of(mapping: dict[str, Any]) -> Any:
    """The ``permissions`` value under any casing of the key (loader allows only one)."""
    for key, value in mapping.items():
        if str(key).lower() == "permissions":
            return value or {}
    return {}


def _holds_id_token(job: dict[str, Any]) -> bool:
    permissions = _lower_permissions(_permissions_of(job))
    if isinstance(permissions, str):
        return permissions == "write-all"
    return permissions.get("id-token") == "write"


def test_only_the_publish_job_holds_id_token() -> None:
    holders = [name for name, job in _jobs().items() if _holds_id_token(job)]
    assert holders == ["publish"]


def test_workflow_level_permissions_grant_no_id_token() -> None:
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    permissions = _lower_permissions(_permissions_of(workflow))
    assert permissions != "write-all"
    assert "id-token" not in permissions


def test_publish_job_only_downloads_and_uploads() -> None:
    steps = _jobs()["publish"]["steps"]
    for step in steps:
        uses = str(step.get("uses", ""))
        run = str(step.get("run", ""))
        name = step.get("name")
        if uses:
            assert uses.split("@")[0] in _ALLOWED_PUBLISH_ACTIONS, uses
        else:
            # Only the inert summary writer and the digest check may run shell.
            assert name in _ALLOWED_PUBLISH_SHELL_STEPS, name
            assert not re.search(r"\bpip3?\b|pytest", run)
    assert sum(_UPLOAD_ACTION in str(s.get("uses", "")) for s in steps) >= 2
    assert not any("actions/checkout" in str(s.get("uses", "")) for s in steps)


def test_publish_job_needs_build_and_test() -> None:
    needs = _jobs()["publish"]["needs"]
    assert set(needs) >= {"build", "test"}


def test_jobs_running_third_party_code_have_no_oidc_or_environment() -> None:
    for name in ("build", "test"):
        job = _jobs()[name]
        assert not _holds_id_token(job), name
        assert "environment" not in job, name
        assert _lower_permissions(_permissions_of(job)) == {"contents": "read"}, name


def test_test_job_uploads_nothing_to_the_artifact_store() -> None:
    steps = _jobs()["test"]["steps"]
    assert not any("upload-artifact" in str(s.get("uses", "")) for s in steps)


def test_build_installs_are_hash_locked_and_build_is_not_isolated() -> None:
    runs = "\n".join(str(s.get("run", "")) for s in _jobs()["build"]["steps"])
    assert "--require-hashes" in runs
    assert "scripts/ci/release-build-tools.txt" in runs
    # An unpinned `pip install build twine` is the regression this guards.
    assert not re.search(
        r"pip install (?!.*--require-hashes)[^\n]*\b(build|twine)\b", runs
    )
    assert "python -m build --no-isolation" in runs


def test_lock_file_pins_every_requirement_with_hashes() -> None:
    text = _LOCK.read_text(encoding="utf-8")
    reqs = re.findall(r"^([A-Za-z0-9_.\-]+)==\S+.*?\\$", text, re.MULTILINE)
    assert {"build", "twine", "setuptools", "wheel"} <= set(reqs)
    entries = [
        e
        for e in re.split(r"\n(?=[A-Za-z0-9_.\-]+==)", text)
        if "==" in e.split("\n")[0]
    ]
    assert entries
    for entry in entries:
        assert "--hash=sha256:" in entry, entry.split("\n")[0]


def test_build_exposes_a_digest_manifest_output() -> None:
    build = _jobs()["build"]
    assert build["outputs"]["dist_digests"] == (
        "${{ steps.dist_digests.outputs.dist_digests }}"
    )
    step = next(s for s in build["steps"] if s.get("id") == "dist_digests")
    assert "sha256sum" in step["run"]
    names = [s.get("name") for s in build["steps"]]
    assert names.index("Build package") < names.index(step["name"])
    assert names.index(step["name"]) < names.index("Upload distribution artifact")


def test_publish_verifies_artifact_digests_before_any_upload() -> None:
    steps = _jobs()["publish"]["steps"]
    idx = [i for i, s in enumerate(steps) if s.get("name") == _DIGEST_STEP]
    assert len(idx) == 1, "exactly one digest verification step expected"
    check = steps[idx[0]]
    # Digests must come from the build job's output, not from the artifact.
    assert check["env"]["DIST_DIGESTS"] == "${{ needs.build.outputs.dist_digests }}"
    assert "sha256sum --check" in check["run"]
    assert "set -euo pipefail" in check["run"]
    assert "if" not in check and not check.get("continue-on-error")
    download = next(
        i for i, s in enumerate(steps) if "download-artifact" in str(s.get("uses", ""))
    )
    uploads = [
        i for i, s in enumerate(steps) if _UPLOAD_ACTION in str(s.get("uses", ""))
    ]
    assert download < idx[0] < min(uploads)


def test_wheel_smoke_imports_the_wheel_not_the_source_tree() -> None:
    step = next(
        s
        for s in _jobs()["test"]["steps"]
        if s.get("name") == "Test installation from built package"
    )
    assert step["working-directory"] == "${{ runner.temp }}"
    assert "--force-reinstall" in step["run"]
    assert "traigent.__file__" in step["run"]
    assert "source tree" in step["run"]


def _unsatisfied_build_requires(lock_text: str) -> list[str]:
    """Pyproject [build-system].requires entries the lock does not satisfy."""
    pyproject = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    locked = {
        canonicalize_name(m.group(1)): m.group(2)
        for m in re.finditer(
            r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)", lock_text, re.MULTILINE
        )
    }
    problems: list[str] = []
    for raw in pyproject["build-system"]["requires"]:
        req = Requirement(raw)
        version = locked.get(canonicalize_name(req.name))
        if version is None:
            problems.append(f"{req.name}: not locked")
        elif not req.specifier.contains(version, prereleases=True):
            problems.append(f"{req.name}=={version} violates {req.specifier}")
    return problems


def test_lock_satisfies_pyproject_build_system_requires() -> None:
    assert _unsatisfied_build_requires(_LOCK.read_text(encoding="utf-8")) == []


def test_lock_requires_check_detects_a_stale_or_missing_pin() -> None:
    text = _LOCK.read_text(encoding="utf-8")
    stale = re.sub(r"^setuptools==\S+", "setuptools==80.0.0", text, flags=re.MULTILINE)
    assert _unsatisfied_build_requires(stale), "stale setuptools must be flagged"
    missing = re.sub(r"^wheel==\S+", "", text, flags=re.MULTILINE)
    assert _unsatisfied_build_requires(missing) == ["wheel: not locked"]


def test_digest_step_compares_the_file_name_set_and_fails() -> None:
    step = next(s for s in _jobs()["publish"]["steps"] if s.get("name") == _DIGEST_STEP)
    run = step["run"]
    assert "ls -1A" in run
    assert 'if [ "$EXPECTED" != "$ACTUAL" ]; then' in run
    guarded = run.split('if [ "$EXPECTED" != "$ACTUAL" ]; then', 1)[1]
    assert "exit 1" in guarded.split("fi", 1)[0]


def _step_digest(step: dict[str, Any]) -> str:
    """sha256 of the WHOLE step mapping (name, if, env, run, shell, ...)."""
    whole = {**step}
    if "run" in whole:
        whole["run"] = _normalized(whole["run"])
    return hashlib.sha256(json.dumps(whole, sort_keys=True).encode()).hexdigest()


def test_publish_shell_steps_have_no_shell_override_or_unexpected_keys() -> None:
    for step in _jobs()["publish"]["steps"]:
        if "run" in step:
            assert "shell" not in step
            assert set(step) <= {"name", "if", "env", "run"}, set(step)
            assert not any(
                k in (step.get("env") or {})
                for k in (
                    "BASH_ENV",
                    "ENV",
                    "PYTHONPATH",
                    "PYTHONSTARTUP",
                    "LD_PRELOAD",
                )
            )


def test_no_inherited_env_defaults_or_container_reach_the_publish_job() -> None:
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert "env" not in workflow and "defaults" not in workflow
    publish = workflow["jobs"]["publish"]
    for key in ("env", "defaults", "container", "services"):
        assert key not in publish, key


_PUBLISH_ENVIRONMENT = (
    "${{ (github.event_name == 'push' && 'pypi') || inputs.environment || 'pypi' }}"
)
_ARTIFACT = "python-package-distributions"


def test_no_job_can_be_forced_or_softened_by_status_functions() -> None:
    jobs = _jobs()
    for name in ("build", "test", "publish"):
        condition = str(jobs[name].get("if", ""))
        assert not re.search(
            r"always\(|failure\(|cancelled\(", condition, re.IGNORECASE
        ), name
        assert not jobs[name].get("continue-on-error"), name
        for step in jobs[name]["steps"]:
            assert not step.get("continue-on-error"), (name, step.get("name"))


def test_job_dependency_chain_is_intact() -> None:
    jobs = _jobs()
    needs = jobs["test"]["needs"]
    assert "build" in ([needs] if isinstance(needs, str) else needs)


def test_publish_keeps_its_protected_environment_expression() -> None:
    assert _jobs()["publish"]["environment"] == _PUBLISH_ENVIRONMENT


def test_pypa_publish_steps_only_use_allowed_inputs() -> None:
    steps = [
        s for s in _jobs()["publish"]["steps"] if _UPLOAD_ACTION in str(s.get("uses"))
    ]
    assert len(steps) == 2
    for step in steps:
        assert set(step.get("with") or {}) <= {"verbose", "repository-url"}, step


def _step_named(name: str) -> dict[str, Any]:
    return next(s for s in _jobs()["publish"]["steps"] if s.get("name") == name)


def _runs(condition: str, *, event: str, ref: str, environment: str) -> bool:
    """Evaluate the (tiny) upload-step `if:` grammar for one concrete run."""
    py = condition
    py = re.sub(r"startsWith\(github\.ref, '([^']*)'\)", r"ref.startswith('\1')", py)
    py = py.replace("github.event_name", "event").replace("inputs.environment", "env")
    py = py.replace("&&", " and ").replace("||", " or ")
    assert re.fullmatch(r"[\w ./'()=]*", py), py  # nothing outside the known grammar
    return bool(
        eval(py, {"__builtins__": {}}, {"event": event, "ref": ref, "env": environment})
    )  # noqa: S307


def test_pypi_and_testpypi_uploads_are_mutually_exclusive_by_environment() -> None:
    """A testpypi run must never reach the real PyPI upload, whatever the ref."""
    test_if = _step_named("Publish to Test PyPI")["if"]
    pypi_if = _step_named("Publish to PyPI")["if"]
    runs = [
        (event, ref, environment)
        for event, ref in (
            ("push", "refs/tags/v1.2.3"),
            ("workflow_dispatch", "refs/tags/v1.2.3"),
            ("workflow_dispatch", "refs/heads/main"),
            ("workflow_dispatch", "refs/heads/feature"),
        )
        for environment in ("pypi", "testpypi", "")
        if event != "push" or environment == ""  # a push carries no inputs
    ]
    for event, ref, environment in runs:
        kw = {"event": event, "ref": ref, "environment": environment}
        both = _runs(test_if, **kw) and _runs(pypi_if, **kw)
        assert not both, kw
        if environment == "testpypi":
            assert not _runs(pypi_if, **kw), kw
    # the tag-push release path and the explicit pypi dispatch still publish
    assert _runs(pypi_if, event="push", ref="refs/tags/v1.2.3", environment="")
    assert _runs(
        pypi_if, event="workflow_dispatch", ref="refs/heads/main", environment="pypi"
    )
    assert _runs(
        test_if,
        event="workflow_dispatch",
        ref="refs/tags/v1.2.3",
        environment="testpypi",
    )


def test_artifact_name_and_dist_path_agree_end_to_end() -> None:
    jobs = _jobs()
    upload = next(
        s for s in jobs["build"]["steps"] if "upload-artifact" in str(s.get("uses"))
    )
    assert upload["with"]["name"] == _ARTIFACT
    assert upload["with"]["path"] == "dist/"
    downloads = {
        job: next(
            s for s in jobs[job]["steps"] if "download-artifact" in str(s.get("uses"))
        )
        for job in ("test", "publish")
    }
    for job, step in downloads.items():
        assert step["with"]["name"] == _ARTIFACT, job
    assert downloads["publish"]["with"]["path"] == "dist/"


def _step_key(step: dict[str, Any]) -> str:
    """Stable pin key: the step name, or `uses` for an unnamed action step."""
    return str(step.get("name") or step["uses"])


def _pin_listing(job: str) -> str:
    """Ready-to-paste pin entries for a job (used by the failure messages)."""
    return "\n".join(
        f'    "{_step_key(s)}": "{_step_digest(s)}",' for s in _jobs()[job]["steps"]
    )


def _recompute_hint(job: str) -> str:
    return (
        f"{job}-job step mapping, order or set changed; re-review, then re-pin. "
        'Recompute with: python -c "import sys; sys.path.insert(0, '
        "'tests/unit/ci'); import test_publish_job_isolation as t; "
        f"print(t._pin_listing('{job}'))\""
    )


_STEP_PINS = {
    "publish": {
        "Download distribution artifact": "6855e7dce1953c156dbf822922d7be0bf8322111dcbc8e5bc4475b86ec5c6455",  # pragma: allowlist secret
        _DIGEST_STEP: "1fcf7dbc0394ce989632a5b49ab78ce0201ac3e2c62b6866f3e9238ea929abf2",  # pragma: allowlist secret
        "Publish to Test PyPI": "7375364d76102a145ee9704633facc264cb8ad1b402e07a8acf26e7ccf29fb6d",  # pragma: allowlist secret
        "Publish to PyPI": "0918ed0009434500516565b4d3986c02a540481046cbbaa12e73c3d484545da5",  # pragma: allowlist secret
        "Create deployment summary": "fdae2c235579f499ad4f9ef2bcbf0b4f7807be1abd1c0840247b262ab07a778d",  # pragma: allowlist secret
    },
    "build": {
        "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1": "7177db841e62bf45eaafb0f230af82ffbb8247da3dee26fbc308e579c6e61b44",  # pragma: allowlist secret
        "Verify commit is on main (and tag points at it)": "2d51d193aff2757d014aae1256abc2b90cbe50ed73e82484ef215d46efc3c7b9",  # pragma: allowlist secret
        "Set up Python": "fd5c71ac400199ab7f9fd05ed641c259093c44f82c67fd6c2df57d7f8b7421fa",  # pragma: allowlist secret
        "Install build dependencies (hash-locked)": "59077f1ed0028476060bba79565c732b87293a4b03aa5bbdd9094b7efcf7e0d5",  # pragma: allowlist secret
        "Read package version": "4273c6808d70c91a51baf7cfb60c5e15d3bef56aa9e9d21e15584ef16032f641",  # pragma: allowlist secret
        "Verify existing version tag points at the build SHA": "e2fcdd682af31aaf52eb5313fd225af0669066f8f6b0c8d46eee2bd740bb4c48",  # pragma: allowlist secret
        "Verify version consistency": "b4088aff38009a834d4186798f63e14f5de0e9324dcaf06f4d00f09a5b641891",  # pragma: allowlist secret
        "Build package": "50a329f3714cafbcac6f189f456433acea47c4694a0f5153e7f3bb907f4f8db6",  # pragma: allowlist secret
        "Check package with twine": "d667b0dd3e7becf93e4f8126b107b783e00c0d03ed40f369fb029902deaa947f",  # pragma: allowlist secret
        "Record distribution digests": "e68679416b4a22421502aa93250b2498d95f5c10b427783474b5a145283996c3",  # pragma: allowlist secret
        "Upload distribution artifact": "c31d861289cf4c904bc5b401c6a20beeefab7573576c41aba3e5b2d96f8d0623",  # pragma: allowlist secret
    },
}


def test_every_publish_step_is_pinned_whole_in_order() -> None:
    """uses/with/if/env/continue-on-error of EVERY publish step, and their order.

    The upload steps' `if:` guards matter most: `always()` there would upload
    even when the digest verification step failed.
    """
    steps = _jobs()["publish"]["steps"]
    assert [(_step_key(s), _step_digest(s)) for s in steps] == list(
        _STEP_PINS["publish"].items()
    ), _recompute_hint("publish")


def test_every_build_step_is_pinned_whole_in_order() -> None:
    """Publish trusts the build artifact AND the build job's digest output.

    So no step may be added, removed, reordered or altered in the build job
    (an extra `pip install`, an editable install before the build, a step that
    touches dist/, a dropped `--no-deps`, ...) without a deliberate re-pin.
    """
    steps = _jobs()["build"]["steps"]
    assert [(_step_key(s), _step_digest(s)) for s in steps] == list(
        _STEP_PINS["build"].items()
    ), _recompute_hint("build")


_ALLOWED_JOB_KEYS = {
    "build": {"if", "outputs", "permissions", "runs-on", "steps"},
    "test": {"needs", "permissions", "runs-on", "steps"},
    "publish": {"environment", "needs", "outputs", "permissions", "runs-on", "steps"},
}
_BUILD_IF = (
    "(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')) || "
    "(github.event_name == 'workflow_dispatch' && inputs.confirm_publish)"
)


def test_build_test_publish_jobs_have_exactly_the_allowed_keys() -> None:
    """No job-level container/env/defaults/services/strategy/if/timeout may appear.

    Job `env` (BASH_ENV, PIP_INDEX_URL), `defaults.run.shell`, `container`,
    `services` and `strategy` change how every step of the job executes without
    touching a step mapping, so the exact key set is pinned for all three jobs.
    """
    jobs = _jobs()
    for name, allowed in _ALLOWED_JOB_KEYS.items():
        assert set(jobs[name]) == allowed, (name, set(jobs[name]) ^ allowed)
    assert jobs["build"]["if"] == _BUILD_IF


def test_publish_concurrency_never_cancels_an_in_flight_release() -> None:
    """A running release is never cancelled; a newer queued run can still replace a pending one."""
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert workflow["concurrency"] == {
        "group": "publish-${{ github.ref }}",
        "cancel-in-progress": False,
    }


def test_all_jobs_run_on_github_hosted_runners() -> None:
    """Self-hosted runners keep state between jobs; only ubuntu-latest is allowed."""
    for name in ("build", "test", "publish"):
        assert _jobs()[name]["runs-on"] == "ubuntu-latest", name


def test_publish_workflow_triggers_are_exactly_push_and_dispatch() -> None:
    """A new trigger (release, workflow_call, pull_request_target, ...) is a re-review."""
    workflow = load_workflow(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    # YAML 1.1 reads the bare key `on` as boolean True.
    triggers = [v for k, v in workflow.items() if k is True or str(k).lower() == "on"]
    assert len(triggers) == 1
    assert set(triggers[0]) == {"push", "workflow_dispatch"}


_FULL_SHA_REF = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def test_every_action_in_every_job_is_pinned_to_a_full_commit_sha() -> None:
    """The post-publish jobs are not covered by the build/publish step pins."""
    for name, job in _jobs().items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is not None:
                assert _FULL_SHA_REF.match(str(uses)), (name, uses)


def test_post_publish_jobs_hold_no_deployment_environment() -> None:
    for name in ("verify-publication", "github-release"):
        assert "environment" not in _jobs()[name], name


def test_github_release_job_installs_no_packages() -> None:
    for step in _jobs()["github-release"]["steps"]:
        assert not re.search(r"\bpip3?\b", str(step.get("run", ""))), step.get("name")
