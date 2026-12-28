"""Least-privilege and supply-chain pins for example/docs/release-review workflows.

Covers: the local SonarQube compose file (loopback bind, healthcheck gating,
digest-pinned images), the example-auto-tune workflows (no repository write
scope next to run-time dependency resolution or repository code), docs-site
(hash-locked installs next to ``contents: write``) and release-review (no step
or job output interpolated into a ``run:`` body).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
import yaml
from strict_workflow_yaml import load_workflow

_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_CI = _ROOT / "scripts" / "ci"
_COMPOSE = _ROOT / "scripts" / "sonarqube-local" / "docker-compose.yml"

_AUTO_TUNE = ["example-auto-tune.yml", "example-auto-tune-secure.yml"]
_SHA_REF = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
_WRITE_SCOPES = ("contents", "pull-requests", "issues", "security-events")


def _load(name: str) -> dict:
    return load_workflow((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _steps(job: dict) -> list[dict]:
    return job.get("steps", [])


def _runs(job: dict) -> list[str]:
    return [s["run"] for s in _steps(job) if "run" in s]


def _has_repo_write(job: dict) -> bool:
    perms = job.get("permissions") or {}
    return any(perms.get(scope) == "write" for scope in _WRITE_SCOPES)


# --- (a) local SonarQube ---------------------------------------------------


def test_sonarqube_ports_bind_loopback_only() -> None:
    doc = load_workflow(_COMPOSE.read_text(encoding="utf-8"))
    published = [
        (name, port)
        for name, svc in doc["services"].items()
        for port in svc.get("ports", [])
    ]
    assert published, "expected the UI port to be published"
    for name, port in published:
        assert isinstance(port, str) and port.startswith("127.0.0.1:"), (
            f"{name} publishes {port!r} on every interface"
        )


def test_sonarqube_waits_for_database_health() -> None:
    doc = load_workflow(_COMPOSE.read_text(encoding="utf-8"))
    assert "healthcheck" in doc["services"]["db"]
    # TCP probe: the initdb temporary server listens on the unix socket only.
    assert "-h 127.0.0.1" in " ".join(doc["services"]["db"]["healthcheck"]["test"])
    depends = doc["services"]["sonarqube"]["depends_on"]
    assert isinstance(depends, dict)
    assert depends["db"]["condition"] == "service_healthy"


def test_sonarqube_images_pinned_by_digest_and_volumes_do_not_overlap() -> None:
    doc = load_workflow(_COMPOSE.read_text(encoding="utf-8"))
    for name, svc in doc["services"].items():
        assert re.search(r"@sha256:[0-9a-f]{64}$", svc["image"]), name
    db_targets = [v.split(":")[1] for v in doc["services"]["db"]["volumes"]]
    for a in db_targets:
        for b in db_targets:
            assert a == b or not b.startswith(a.rstrip("/") + "/"), (a, b)
    assert "SONAR_DB_PASSWORD" in _COMPOSE.read_text(encoding="utf-8")


# --- hash locks --------------------------------------------------------------

_LOCKS = [
    "example-auto-tune.txt",
    "example-auto-tune-dvc.txt",
    "example-auto-tune-build-tools.txt",
    "example-auto-tune-security-tools.txt",
    "docs-site-requirements.txt",
    "architecture-analysis.txt",
    "release-review-tools.txt",
]


@pytest.mark.parametrize("lock", _LOCKS)
def test_lock_files_pin_every_requirement_with_hashes(lock: str) -> None:
    text = (_CI / lock).read_text(encoding="utf-8")
    # Join pip continuation lines, then check each requirement entry.
    entries = [
        line
        for line in text.replace("\\\n", " ").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert entries
    for entry in entries:
        assert "==" in entry and "--hash=sha256:" in entry, entry[:80]
        assert not entry.startswith(("-e", ".", "git+")), entry[:80]


# --- (b) example-auto-tune workflows -----------------------------------------


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_auto_tune_installs_are_hash_locked(name: str) -> None:
    doc = _load(name)
    for job_name, job in doc["jobs"].items():
        for run in _runs(job):
            for line in run.splitlines():
                if "pip install" not in line:
                    continue
                if "--upgrade pip" in line:
                    pytest.fail(f"{name}:{job_name} upgrades pip unpinned: {line}")
                locked = "--require-hashes" in line and "--no-deps" in line
                project = line.strip().endswith("-e .") and "--no-deps" in line
                assert locked or project, f"{name}:{job_name} unpinned install: {line}"


_PIP_BUILD = "python -I -m pip install --require-hashes --no-deps -r scripts/ci/example-auto-tune-build-tools.txt"
_PIP_DVC = [
    _PIP_BUILD,
    "python -I -m pip install --require-hashes --no-deps --no-build-isolation -r scripts/ci/example-auto-tune-dvc.txt",
]
# Credentialed jobs refuse a checked-out .dvc/ with our own guard (not a dvc internal), then
# re-initialise unconditionally so a force-added .dvc/config.local cannot override the remote
# configured afterwards.
_DVC_GUARD = 'if [ -e .dvc ] || [ -L .dvc ]; then echo "::error::a checked-out .dvc/ is not trusted"; exit 1; fi'
_INIT_DVC = [_DVC_GUARD, "dvc init --quiet --force"]
_VALIDATE = [
    'test -f "$payload"',
    'test ! -L "$payload"',
    'test "$(stat -c %s "$payload")" -le 10485760',
    'jq -e . "$payload" > /dev/null',
    "mkdir -p optimization_results",
    'cp "$payload" optimization_results/latest.json',
]
_GIT_IDENT = [
    'git config --local user.email "action@github.com"',
    'git config --local user.name "GitHub Action"',
]
_COMMIT = (
    'git diff --staged --quiet || git commit -m "Update optimization results [skip ci]"'
)
_REMOTE = [
    'test -n "$DVC_REMOTE_URL" || { echo "::error::DVC_REMOTE_URL is unset"; exit 1; }',
    'dvc remote add -d -f origin "$DVC_REMOTE_URL"',
]
_PAYLOAD_VAR = 'payload="$RUNNER_TEMP/dvc-payload/latest.json"'

# Exact, normalized run bodies (comments and blank lines dropped) of the
# write-scoped publish job. Anything else (an extra command, `&`, a git alias,
# `cp` over .git/config, --no-verify, a redirection) is a mismatch.
_PUBLISH_RUNS = {
    "example-auto-tune.yml": [
        ("Install DVC", _PIP_DVC),
        ("Initialize DVC repository", _INIT_DVC),
        ("Configure DVC remote", _REMOTE),
        ("Validate and restore payload", [_PAYLOAD_VAR, *_VALIDATE]),
        (
            "Push to DVC",
            [
                "dvc add optimization_results/latest.json",
                'if [ "$DVC_PUSH" = "true" ]; then',
                "dvc push",
                'elif [ "$DVC_REQUIRED" = "true" ]; then',
                'echo "::error::No DVC remote configured (AWS_ROLE_TO_ASSUME unset); refusing to publish a pointer to unpushed data"',
                "exit 1",
                "else",
                'echo "::notice::Development mode, no DVC remote; dvc push skipped"',
                "fi",
                *_GIT_IDENT,
                "git add optimization_results/latest.json.dvc",
                _COMMIT,
            ],
        ),
    ],
    "example-auto-tune-secure.yml": [
        ("Install DVC", _PIP_DVC),
        ("Initialize DVC repository", _INIT_DVC),
        ("Configure DVC remote", _REMOTE),
        (
            "Validate and restore payload",
            [
                _PAYLOAD_VAR,
                'if [ -e "$payload" ] || [ -L "$payload" ]; then',
                *_VALIDATE,
                "fi",
            ],
        ),
        (
            "Push to DVC",
            [
                *_GIT_IDENT,
                'if [ -f "optimization_results/latest.json" ]; then',
                "dvc add optimization_results/latest.json",
                'if [ "$DVC_PUSH" = "true" ]; then',
                "dvc push",
                'elif [ "$DVC_REQUIRED" = "true" ]; then',
                'echo "::error::No DVC remote configured (AWS_ROLE_TO_ASSUME unset); refusing to publish a pointer to unpushed data"',
                "exit 1",
                "else",
                'echo "::notice::Development mode, no DVC remote; dvc push skipped"',
                "fi",
                "git add optimization_results/latest.json.dvc",
                "fi",
                _COMMIT,
            ],
        ),
    ],
}
_EARLY_ROLE_IF = (
    "inputs.apply_changes && inputs.environment != 'development' && "
    "(vars.AWS_ROLE_TO_ASSUME == '' || vars.DVC_REMOTE_URL == '')"
)
_EARLY_ROLE_ENV = {
    "AWS_ROLE_TO_ASSUME": "${{ vars.AWS_ROLE_TO_ASSUME }}",
    "DVC_REMOTE_URL": "${{ vars.DVC_REMOTE_URL }}",
}
_FETCH_RUNS = [
    (
        "Require the publish role before any paid work",
        [
            'missing=""',
            'test -n "$AWS_ROLE_TO_ASSUME" || missing="$missing AWS_ROLE_TO_ASSUME"',
            'test -n "$DVC_REMOTE_URL" || missing="$missing DVC_REMOTE_URL"',
            'echo "::error::${missing# } unset (repository variable); publish-results would fail after the tune job. Set it or run with apply_changes off"',
            "exit 1",
        ],
    ),
    ("Install DVC", _PIP_DVC),
    (
        "Prepare pipeline workspace",
        [
            "cp examples/ci-pipeline/dvc.yaml dvc.yaml",
            "cp examples/ci-pipeline/params.yaml params.yaml",
        ],
    ),
    ("Initialize DVC repository", _INIT_DVC),
    ("Configure DVC remote", _REMOTE),
    ("Pull DVC data", ["dvc pull"]),
    (
        "Note skipped DVC pull",
        ['echo "::notice::AWS_ROLE_TO_ASSUME_READ is unset; DVC pull skipped"'],
    ),
    ("Record manifest", ['echo "dvc-data" > dvc-data-manifest.txt']),
]
_AWS_IF = "inputs.environment != 'development' && vars.AWS_ROLE_TO_ASSUME != ''"
_DVC_PUSH_EXPR = _AWS_IF + " && 'true' || 'false'"
_PUBLISH_CONDITIONS = {
    "example-auto-tune.yml": [
        ("Checkout code", None, None),
        ("Set up Python", None, None),
        ("Download DVC payload", None, None),
        (
            "Configure AWS credentials via OIDC (write-capable, for DVC push)",
            _AWS_IF,
            None,
        ),
        (
            "Create PR with improvements",
            "inputs.environment == 'staging'",
            None,
        ),
    ],
    "example-auto-tune-secure.yml": [
        ("Checkout code", None, None),
        ("Set up Python", None, None),
        ("Download DVC payload", None, True),
        (
            "Configure AWS credentials via OIDC (write-capable, for DVC push)",
            _AWS_IF,
            None,
        ),
        (
            "Create PR with improvements",
            "inputs.environment == 'staging' && !contains(github.ref, 'auto-tune/')",
            None,
        ),
    ],
}
_INERT_STEP_KEYS = {"name", "uses", "with", "run", "if", "env", "continue-on-error"}
_INERT_JOB_KEYS = {
    "name",
    "runs-on",
    "needs",
    "if",
    "permissions",
    "environment",
    "steps",
    "outputs",
}


def _normalized(run: str) -> list[str]:
    return [
        ln.strip()
        for ln in run.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def _assert_inert_job(
    name: str,
    job_name: str,
    job: dict,
    expected: list,
    run_if: dict | None = None,
) -> None:
    assert set(job) <= _INERT_JOB_KEYS, f"{name}:{job_name} extra job keys {set(job)}"
    actual = [(s.get("name"), _normalized(s["run"])) for s in _steps(job) if "run" in s]
    assert actual == expected, (
        f"{name}:{job_name} run steps differ from the reviewed commands: {actual}. "
        "Intentional change? Update _PUBLISH_RUNS/_FETCH_RUNS and get a security review."
    )
    for step in _steps(job):
        label = f"{name}:{job_name}:{step.get('name')}"
        assert set(step) <= _INERT_STEP_KEYS, f"{label} extra keys {set(step)}"
        if "run" in step:
            assert "continue-on-error" not in step, label
            assert step.get("if") == (run_if or {}).get(step.get("name")), label
        if "download-artifact" in step.get("uses", ""):
            assert set(step["with"]) == {"name", "path"}, f"{label} {set(step['with'])}"
            assert step["with"]["path"] in {
                "${{ runner.temp }}/dvc-payload",
                ".",
            }, f"{label} {step['with']['path']}"
        uses = step.get("uses", "")
        assert not uses.startswith("./"), f"{label} local action"
        blob = yaml.safe_dump(step)
        assert "ANTHROPIC_API_KEY" not in blob and "OPENAI_API_KEY" not in blob
        assert "secrets." not in blob.replace("secrets.GITHUB_TOKEN", "")


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_auto_tune_write_scoped_job_runs_exactly_the_expected_commands(
    name: str,
) -> None:
    doc = _load(name)
    writers = [j for j, job in doc["jobs"].items() if _has_repo_write(job)]
    assert writers == ["publish-results"]
    publish = doc["jobs"]["publish-results"]
    _assert_inert_job(
        name,
        "publish-results",
        publish,
        _PUBLISH_RUNS[name],
        run_if={"Configure DVC remote": _AWS_IF},
    )
    remote = next(s for s in _steps(publish) if s.get("name") == "Configure DVC remote")
    assert remote["if"] == _AWS_IF
    assert remote["env"] == {"DVC_REMOTE_URL": "${{ vars.DVC_REMOTE_URL }}"}
    assert [s["uses"].split("@")[0] for s in _steps(publish) if "uses" in s] == [
        "actions/checkout",
        "actions/setup-python",
        "actions/download-artifact",
        "aws-actions/configure-aws-credentials",
        "peter-evans/create-pull-request",
    ]
    assert not doc.get("env") and not doc.get("defaults")
    pr = next(s for s in _steps(publish) if "create-pull-request" in s.get("uses", ""))
    assert _normalized(pr["with"]["add-paths"]) == [
        "optimization_results/latest.json.dvc",
    ]
    download = next(
        s for s in _steps(publish) if "download-artifact" in s.get("uses", "")
    )
    assert download["with"] == {
        "name": "dvc-payload",
        "path": "${{ runner.temp }}/dvc-payload",
    }
    conditions = [
        (s.get("name"), s.get("if"), s.get("continue-on-error"))
        for s in _steps(publish)
        if "uses" in s
    ]
    assert conditions == _PUBLISH_CONDITIONS[name], conditions


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_fetch_job_is_inert_and_holds_only_the_read_role(name: str) -> None:
    doc = _load(name)
    fetch = doc["jobs"]["fetch-data"]
    assert not _has_repo_write(fetch)
    assert fetch["permissions"]["id-token"] == "write"
    _assert_inert_job(
        name,
        "fetch-data",
        fetch,
        _FETCH_RUNS,
        run_if={
            "Require the publish role before any paid work": _EARLY_ROLE_IF,
            "Configure DVC remote": "inputs.environment != 'development' && vars.AWS_ROLE_TO_ASSUME_READ != ''",
            "Pull DVC data": "inputs.environment != 'development' && vars.AWS_ROLE_TO_ASSUME_READ != ''",
            "Note skipped DVC pull": "inputs.environment != 'development' && vars.AWS_ROLE_TO_ASSUME_READ == ''",
        },
    )
    remote = next(s for s in _steps(fetch) if s.get("name") == "Configure DVC remote")
    assert remote["env"] == {"DVC_REMOTE_URL": "${{ vars.DVC_REMOTE_URL }}"}
    # The early-fail step only *names* the write role in its condition; it never assumes it.
    blob = yaml.safe_dump(
        [
            s
            for s in _steps(fetch)
            if not s.get("name", "").startswith("Require the publish")
        ]
    )
    assert "AWS_ROLE_TO_ASSUME_READ" in blob
    assert not re.search(r"AWS_ROLE_TO_ASSUME(?!_READ)", blob)
    checkout = next(s for s in _steps(fetch) if "checkout" in s.get("uses", ""))
    assert checkout["with"]["persist-credentials"] is False


_EXPECTED_JOBS = {
    "example-auto-tune.yml": {"fetch-data", "auto-tune", "publish-results"},
    "example-auto-tune-secure.yml": {
        "security-scan",
        "validation",
        "fetch-data",
        "auto-tune",
        "publish-results",
    },
}


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_job_set_is_fixed_and_oidc_or_aws_only_in_fetch_and_publish(name: str) -> None:
    doc = _load(name)
    assert set(doc["jobs"]) == _EXPECTED_JOBS[name], set(doc["jobs"])
    for job_name, job in doc["jobs"].items():
        blob = yaml.safe_dump(job)
        has_oidc = (job.get("permissions") or {}).get("id-token") == "write"
        has_aws = "configure-aws-credentials" in blob or "AWS_ROLE" in blob
        if job_name in {"fetch-data", "publish-results"}:
            assert has_oidc, job_name
        else:
            assert not has_oidc and not has_aws, f"{name}:{job_name}"


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_publish_job_does_not_consume_code_running_job_outputs(name: str) -> None:
    blob = yaml.safe_dump(_load(name)["jobs"]["publish-results"])
    assert "needs.auto-tune.outputs" not in blob
    assert "steps.env.outputs" not in blob and "steps.params.outputs" not in blob
    assert "outputs" not in _load(name)["jobs"]["auto-tune"]


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_publish_job_uses_a_deployment_environment(name: str) -> None:
    assert _load(name)["jobs"]["publish-results"]["environment"] == "dvc-publish"
    text = (_WORKFLOWS / name).read_text(encoding="utf-8")
    assert "BEFORE the first apply_changes run" in text


@pytest.mark.parametrize(
    "name",
    [*_AUTO_TUNE, "docs-site.yml", "release-review.yml", "architecture-analysis.yml"],
)
def test_workflow_level_permissions_have_no_write_scope(name: str) -> None:
    perms = _load(name).get("permissions") or {}
    assert isinstance(perms, dict)
    assert not [k for k, v in perms.items() if v == "write"], perms


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_payload_is_validated_before_dvc_add(name: str) -> None:
    job = _load(name)["jobs"]["publish-results"]
    body = "\n".join(_runs(job))
    for needle in ("test -f", "test ! -L", "stat -c %s", "jq -e ."):
        assert needle in body, needle
    assert body.index("jq -e .") < body.index("dvc add")


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_code_running_tune_job_has_no_oidc_and_no_aws_role(name: str) -> None:
    doc = _load(name)
    tune = doc["jobs"]["auto-tune"]
    assert "id-token" not in (tune.get("permissions") or {})
    assert "AWS_ROLE" not in yaml.safe_dump(tune)
    assert "configure-aws-credentials" not in yaml.safe_dump(tune)
    publish = yaml.safe_dump(doc["jobs"]["publish-results"])
    assert re.search(r"AWS_ROLE_TO_ASSUME(?!_READ)", publish)
    assert "AWS_ROLE_TO_ASSUME_READ" not in publish


def test_secure_non_pushing_jobs_keep_no_checkout_credentials() -> None:
    doc = _load("example-auto-tune-secure.yml")
    for job_name in ("security-scan", "validation", "fetch-data", "auto-tune"):
        checkout = next(
            s
            for s in _steps(doc["jobs"][job_name])
            if s.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout["with"]["persist-credentials"] is False, job_name


# Locks that contain an sdist-only dependency (antlr4-python3-runtime 4.9.3 via DVC).
_SDIST_LOCKS = (
    "example-auto-tune-dvc.txt",
    "example-auto-tune.txt",
    "architecture-analysis.txt",
)


@pytest.mark.parametrize("name", [*_AUTO_TUNE, "architecture-analysis.yml"])
def test_installs_of_locks_with_sdists_use_locked_build_tools_without_isolation(
    name: str,
) -> None:
    for job_name, job in _load(name)["jobs"].items():
        for step in _steps(job):
            run = step.get("run", "")
            lines = [ln.strip() for ln in run.splitlines() if "pip install" in ln]
            for i, line in enumerate(lines):
                if any(lock in line for lock in _SDIST_LOCKS):
                    assert "--no-build-isolation" in line, f"{name}:{job_name} {line}"
                    assert any(
                        "example-auto-tune-build-tools.txt" in prev
                        and "--require-hashes" in prev
                        for prev in lines[:i]
                    ), f"{name}:{job_name} build tools not installed first"


# --- architecture-analysis -----------------------------------------------------


def test_architecture_analysis_notes_dead_pr_jobs_and_refreshes_apt() -> None:
    text = (_WORKFLOWS / "architecture-analysis.yml").read_text(encoding="utf-8")
    # One note, above comment-on-pr; a duplicated, mis-indented copy at step level was removed.
    assert text.count("workflow_dispatch-only") == 1
    assert "      # Dead while" not in text
    assert "fixed-format summary" in text
    assert text.index("apt-get update") < text.index("apt-get install")


def test_architecture_analysis_write_scope_isolated_from_repo_code() -> None:
    doc = _load("architecture-analysis.yml")
    writers = [j for j, job in doc["jobs"].items() if _has_repo_write(job)]
    assert writers == ["comment-on-pr"]
    job = doc["jobs"]["comment-on-pr"]
    assert not _runs(job)
    for step in _steps(job):
        uses = step.get("uses", "")
        assert not uses.startswith(("./", "actions/checkout@")), uses
    analysis = doc["jobs"]["architecture-analysis"]
    assert not _has_repo_write(analysis)
    for run in _runs(analysis):
        for line in run.splitlines():
            if "pip install" in line:
                assert "--upgrade pip" not in line and "||" not in line, line
                assert (
                    "--require-hashes" in line and "--no-deps" in line
                ) or line.strip().endswith("-e ."), line


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_auto_tune_jobs_with_provider_secrets_hold_no_write_scope(name: str) -> None:
    doc = _load(name)
    for job_name, job in doc["jobs"].items():
        uses_provider = "ANTHROPIC_API_KEY" in yaml.safe_dump(job.get("steps", []))
        if uses_provider:
            assert not _has_repo_write(job), f"{name}:{job_name}"
            assert (job.get("permissions") or {}).get("issues") != "write"


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_auto_tune_code_running_job_keeps_no_checkout_credentials(name: str) -> None:
    job = _load(name)["jobs"]["auto-tune"]
    checkout = next(
        s for s in _steps(job) if s.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["persist-credentials"] is False


@pytest.mark.parametrize(
    "name",
    [*_AUTO_TUNE, "docs-site.yml", "release-review.yml", "architecture-analysis.yml"],
)
def test_actions_are_sha_pinned(name: str) -> None:
    for job_name, job in _load(name)["jobs"].items():
        for step in _steps(job):
            if "uses" in step and not step["uses"].startswith("./"):
                assert _SHA_REF.match(step["uses"]), f"{name}:{job_name} {step['uses']}"


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_setup_cml_version_is_pinned(name: str) -> None:
    for job in _load(name)["jobs"].values():
        for step in _steps(job):
            if step.get("uses", "").startswith("iterative/setup-cml@"):
                version = (step.get("with") or {}).get("version", "latest")
                assert re.fullmatch(r"\d+\.\d+\.\d+", str(version)), version


def test_secure_security_scan_has_no_write_scope() -> None:
    job = _load("example-auto-tune-secure.yml")["jobs"]["security-scan"]
    assert not _has_repo_write(job)


# --- (c) docs-site -------------------------------------------------------------


def test_docs_site_install_is_hash_locked() -> None:
    job = _load("docs-site.yml")["jobs"]["build-deploy"]
    assert job["permissions"]["contents"] == "write"
    installs = [r for r in _runs(job) if "pip install" in r]
    assert installs
    for run in installs:
        assert (
            "--require-hashes" in run
            and "-r scripts/ci/docs-site-requirements.txt" in run
        )


# --- (d) release-review -----------------------------------------------------------


def test_release_review_run_bodies_do_not_interpolate_anything() -> None:
    doc = _load("release-review.yml")
    for job_name, job in doc["jobs"].items():
        for run in _runs(job):
            assert "${{" not in run, f"{job_name}: {run[:80]!r}"


def _step_run(job: dict, step_name: str) -> str:
    matches = [s for s in _steps(job) if s.get("name") == step_name]
    assert len(matches) == 1, step_name
    return matches[0]["run"]


def _validation_prefix(body: str) -> str:
    """The run body up to and including the release_id validation ``if ... fi``."""
    lines = body.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("if !"))
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == "fi")
    return "\n".join(lines[: end + 1]) + "\n"


def _run_bash(script: str, env: dict[str, str], cwd: Path) -> int:
    import subprocess

    return subprocess.run(
        ["bash", "-c", script],
        env={"PATH": "/usr/bin:/bin", **env},
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    ).returncode


_BAD_RELEASE_IDS = ["../x", "a/b", "a..b", ".x"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")
@pytest.mark.parametrize("release_id", [*_BAD_RELEASE_IDS, "v1.2.3"])
def test_release_review_validates_release_id_before_use_as_path(
    release_id: str, tmp_path: Path
) -> None:
    jobs = _load("release-review.yml")["jobs"]
    ok = release_id == "v1.2.3"

    # Step 1 runs in full: its only side effect is one line appended to $GITHUB_OUTPUT.
    out = tmp_path / "github_output"
    out.touch()
    build = _step_run(jobs["release_review_consistency"], "Build release id")
    rc = _run_bash(
        build,
        {
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "INPUT_RELEASE_ID": release_id,
            "GITHUB_RUN_ID": "1",
            "GITHUB_REF_TYPE": "branch",
            "GITHUB_REF_NAME": "main",
            "GITHUB_OUTPUT": str(out),
        },
        tmp_path,
    )
    assert (rc == 0) is ok, f"Build release id: rc={rc} for {release_id!r}"
    assert out.read_text() == (f"release_id={release_id}\n" if ok else "")

    # Step 2 is cut after the validation block so nothing else (mkdir, python) executes.
    waiver = _step_run(jobs["emergency-override"], "Create emergency waiver artifact")
    rc = _run_bash(
        _validation_prefix(waiver),
        {"INPUT_RELEASE_ID": release_id, "GITHUB_RUN_ID": "1"},
        tmp_path,
    )
    assert (rc == 0) is ok, (
        f"Create emergency waiver artifact: rc={rc} for {release_id!r}"
    )
    assert not (tmp_path / ".release_review").exists()


# --- hash locks stay in sync with pyproject.toml --------------------------------

_LOCK_EXTRAS = {
    "architecture-analysis.txt": ["dev"],
    "example-auto-tune.txt": ["dev", "integrations", "bayesian"],
}
_MARKER_ENV = {
    "python_version": "3.12",
    "python_full_version": "3.12.0",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "extra": "",
}


def _lock_versions(text: str) -> dict[str, str]:
    from packaging.utils import canonicalize_name

    return {
        canonicalize_name(m.group(1).split("[")[0]): m.group(2)
        for m in re.finditer(
            r"^([A-Za-z0-9_.\-\[\]]+)==([^\s;\\]+)", text, re.MULTILINE
        )
    }


def _lock_problems(pyproject_text: str, lock_text: str, extras: list[str]) -> list[str]:
    import tomllib

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project = tomllib.loads(pyproject_text)["project"]
    reqs = list(project["dependencies"])
    for extra in extras:
        reqs += project["optional-dependencies"][extra]
    locked = _lock_versions(lock_text)
    problems = []
    for raw in reqs:
        req = Requirement(raw)
        if req.marker and not req.marker.evaluate(_MARKER_ENV):
            continue
        name = canonicalize_name(req.name)
        if name == "traigent":
            continue
        if name not in locked:
            problems.append(f"missing {raw}")
        elif not req.specifier.contains(locked[name], prereleases=True):
            problems.append(f"out of spec {raw} (locked {locked[name]})")
    return problems


@pytest.mark.parametrize("lock", sorted(_LOCK_EXTRAS))
def test_locks_satisfy_pyproject_requirements(lock: str) -> None:
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    text = (_CI / lock).read_text(encoding="utf-8")
    assert _lock_problems(pyproject, text, _LOCK_EXTRAS[lock]) == [], (
        f"{lock} is stale: regenerate it (see the header of its .in file)"
    )


def test_lock_sync_check_detects_missing_and_out_of_spec_pins() -> None:
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    text = (_CI / "architecture-analysis.txt").read_text(encoding="utf-8")
    # drop one pin entirely
    dropped = re.sub(r"^pytest-cov==.*?(?=^\S)", "", text, count=1, flags=re.M | re.S)
    assert any("missing" in p for p in _lock_problems(pyproject, dropped, ["dev"]))
    # push one pin far below its floor
    downgraded = re.sub(r"^pytest==\S+", "pytest==0.0.1", text, count=1, flags=re.M)
    assert any(
        "out of spec" in p for p in _lock_problems(pyproject, downgraded, ["dev"])
    )


# --- publish staging, triggers, cache ---------------------------------------


def _publish_staged_paths(name: str) -> set[str]:
    publish = _load(name)["jobs"]["publish-results"]
    paths: set[str] = set()
    for run in _runs(publish):
        for line in _normalized(run):
            if "git add " in line:
                tail = line.split("git add ", 1)[1].split("||", 1)[0]
                paths.update(tail.split())
    pr = next(s for s in _steps(publish) if "create-pull-request" in s.get("uses", ""))
    paths.update(_normalized(pr["with"]["add-paths"]))
    return paths


def _check_ignore(repo: Path, path: str) -> bool:
    import subprocess

    rc = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=repo, check=False
    ).returncode
    assert rc in (0, 1), f"git check-ignore failed for {path}: rc={rc}"
    return rc == 0


@pytest.fixture
def ignore_repo(tmp_path: Path) -> Path:
    import shutil
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    shutil.copy(_ROOT / ".gitignore", tmp_path / ".gitignore")
    return tmp_path


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_publish_staged_paths_are_not_gitignored(name: str, ignore_repo: Path) -> None:
    staged = _publish_staged_paths(name)
    assert staged == {"optimization_results/latest.json.dvc"}
    for path in sorted(staged):
        assert not _check_ignore(ignore_repo, path), f"{name}: {path} is gitignored"


def test_gitignore_still_ignores_the_optimization_payload(ignore_repo: Path) -> None:
    assert _check_ignore(ignore_repo, "optimization_results/latest.json")
    assert _check_ignore(ignore_repo, "optimization_results/other.json")
    assert _check_ignore(ignore_repo, "examples/x/optimization_results/latest.json.dvc")


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_example_workflows_are_dispatch_only(name: str) -> None:
    doc = _load(name)
    # PyYAML parses the bare key `on` as boolean True.
    assert set(doc[True]) == {"workflow_dispatch"}, set(doc[True])


@pytest.mark.parametrize("name", _AUTO_TUNE)
@pytest.mark.parametrize("job_name", ["fetch-data", "publish-results"])
def test_credentialed_jobs_do_not_restore_a_dependency_cache(
    name: str, job_name: str
) -> None:
    job = _load(name)["jobs"][job_name]
    setups = [s for s in _steps(job) if "setup-python" in s.get("uses", "")]
    assert setups
    for step in setups:
        assert "cache" not in step.get("with", {}), f"{name}:{job_name} sets a cache"


# --- publish step, executed with a stubbed dvc ------------------------------

_STUB_DVC = """#!/bin/sh
# Simulates dvc 3.67.1 with the repo .gitignore (verified against the real dvc): `dvc add` writes
# only the .dvc pointer, because the payload is already ignored, so no per-directory .gitignore.
case "$1" in
  add)
    printf 'outs:\\n- md5: x\\n  path: latest.json\\n' > "$2.dvc"
    if [ -n "$STUB_DVC_WRITES_GITIGNORE" ]; then echo /latest.json > optimization_results/.gitignore; fi
    ;;
  push) exit "${STUB_DVC_PUSH_RC:-0}" ;;
  *) echo "unexpected dvc call: $*" >&2; exit 99 ;;
esac
"""


def _push_step_run(name: str) -> str:
    publish = _load(name)["jobs"]["publish-results"]
    return next(s["run"] for s in _steps(publish) if s.get("name") == "Push to DVC")


def _run_push_step(
    name: str, tmp_path: Path, *, env_extra: dict[str, str], dir_gitignore: bool
):
    import os
    import shutil
    import subprocess

    repo = tmp_path / "repo"
    bindir = tmp_path / "bin"
    repo.mkdir()
    bindir.mkdir()
    stub = bindir / "dvc"
    stub.write_text(_STUB_DVC, encoding="utf-8")
    stub.chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    shutil.copy(_ROOT / ".gitignore", repo / ".gitignore")
    subprocess.run(["git", "add", ".gitignore"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=a@b", "-c", "user.name=n", "commit", "-qm", "base"],
        cwd=repo,
        check=True,
    )
    (repo / "optimization_results").mkdir()
    (repo / "optimization_results" / "latest.json").write_text("{}", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        **env_extra,
    }
    if dir_gitignore:
        env["STUB_DVC_WRITES_GITIGNORE"] = "1"
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    result = subprocess.run(
        ["bash", "-e", "-c", _push_step_run(name)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return repo, result


def _committed_files(repo: Path) -> set[str]:
    import subprocess

    out = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return set(out.split())


@pytest.mark.parametrize("name", _AUTO_TUNE)
@pytest.mark.parametrize("dir_gitignore", [False, True])
def test_publish_step_stages_only_the_pointer_under_bash_e(
    name: str, dir_gitignore: bool, tmp_path: Path
) -> None:
    repo, result = _run_push_step(
        name, tmp_path, env_extra={"DVC_PUSH": "true"}, dir_gitignore=dir_gitignore
    )
    assert result.returncode == 0, result.stderr
    assert _committed_files(repo) == {"optimization_results/latest.json.dvc"}


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_publish_step_fails_on_a_failed_push_when_a_remote_is_configured(
    name: str,
    tmp_path: Path,
) -> None:
    repo, result = _run_push_step(
        name,
        tmp_path,
        env_extra={"DVC_PUSH": "true", "STUB_DVC_PUSH_RC": "1"},
        dir_gitignore=False,
    )
    assert result.returncode != 0
    import subprocess

    count = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert count == "1", "no publish commit may be made after a failed push"


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_publish_step_skips_the_push_explicitly_without_a_remote(
    name: str,
    tmp_path: Path,
) -> None:
    repo, result = _run_push_step(
        name,
        tmp_path,
        env_extra={
            "DVC_PUSH": "false",
            "DVC_REQUIRED": "false",
            "STUB_DVC_PUSH_RC": "1",
        },
        dir_gitignore=False,
    )
    assert result.returncode == 0, result.stderr
    assert "dvc push skipped" in result.stdout
    assert _committed_files(repo) == {"optimization_results/latest.json.dvc"}


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_push_step_gates_the_push_on_the_remote_being_configured(name: str) -> None:
    publish = _load(name)["jobs"]["publish-results"]
    step = next(s for s in _steps(publish) if s.get("name") == "Push to DVC")
    assert step["env"] == {
        "DVC_PUSH": "${{ " + _DVC_PUSH_EXPR + " }}",
        "DVC_REQUIRED": "${{ inputs.environment != 'development' && 'true' || 'false' }}",
    }
    remote = next(s for s in _steps(publish) if s.get("name") == "Configure DVC remote")
    assert remote["if"] == _AWS_IF
    assert not [
        ln
        for ln in _normalized(step["run"])
        if ln.startswith("dvc push") and "||" in ln
    ]


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_publish_step_fails_without_a_remote_outside_development(
    name: str,
    tmp_path: Path,
) -> None:
    import subprocess

    repo, result = _run_push_step(
        name,
        tmp_path,
        env_extra={"DVC_PUSH": "false", "DVC_REQUIRED": "true"},
        dir_gitignore=False,
    )
    assert result.returncode != 0
    assert "::error::No DVC remote configured" in result.stdout
    count = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert count == "1", "nothing may be committed without a pushed payload"
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert staged.strip() == ""


# --- fetch-data artifact, DVC init behaviour ---------------------------------


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_fetch_artifact_uploads_only_materialized_data_not_dvc_state(name: str) -> None:
    fetch = _load(name)["jobs"]["fetch-data"]
    upload = next(s for s in _steps(fetch) if "upload-artifact" in s.get("uses", ""))
    assert upload["with"]["name"] == "dvc-data"
    assert _normalized(upload["with"]["path"]) == ["data", "dvc-data-manifest.txt"]
    assert not any(
        ".dvc" in ln.replace("dvc-data", "")
        for ln in _normalized(upload["with"]["path"])
    )
    assert not upload["with"].get("include-hidden-files")
    assert upload["with"]["retention-days"] == 1
    text = (_WORKFLOWS / name).read_text(encoding="utf-8")
    assert "Artifacts on a public repository are downloadable" in text


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_tune_job_initialises_dvc_locally_and_unconditionally(name: str) -> None:
    tune = _load(name)["jobs"]["auto-tune"]
    init = next(s for s in _steps(tune) if s.get("name") == "Initialize DVC repository")
    assert _normalized(init["run"]) == _INIT_DVC
    assert "if" not in init


def _dvc_init(tmp_path: Path, *, checked_out_dvc: bool) -> int:
    import os
    import shutil
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    shutil.copy(_ROOT / ".gitignore", tmp_path / ".gitignore")
    if checked_out_dvc:
        (tmp_path / ".dvc").mkdir()
        (tmp_path / ".dvc" / "config.local").write_text("[core]\n", encoding="utf-8")
    env = {**os.environ, "DVC_NO_ANALYTICS": "1"}
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    return subprocess.run(
        ["dvc", "init", "--quiet", "--force"],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
    ).returncode


@pytest.mark.skipif(shutil.which("dvc") is None, reason="dvc is not installed")
def test_real_dvc_init_force_fails_closed_on_a_checked_out_ignored_dvc_dir(
    tmp_path: Path,
) -> None:
    clean, dirty = tmp_path / "clean", tmp_path / "dirty"
    clean.mkdir()
    dirty.mkdir()
    assert _dvc_init(clean, checked_out_dvc=False) == 0
    assert _dvc_init(dirty, checked_out_dvc=True) != 0


# --- F1: explicit .dvc guard, executed with a stubbed dvc (no dvc needed) ---------

_INIT_STEP_LOCATIONS = [
    (name, job)
    for name in _AUTO_TUNE
    for job in ("fetch-data", "auto-tune", "publish-results")
]


def _run_init_step(name: str, job: str, tmp_path: Path, *, dvc_path: str | None):
    import os
    import subprocess

    step = next(
        s
        for s in _steps(_load(name)["jobs"][job])
        if s.get("name") == "Initialize DVC repository"
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    stub = bindir / "dvc"
    stub.write_text('#!/bin/sh\ntouch "$PWD/dvc-init-ran"\n', encoding="utf-8")
    stub.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    if dvc_path == "dir":
        (work / ".dvc").mkdir()
    elif dvc_path == "file":
        (work / ".dvc").write_text("x", encoding="utf-8")
    elif dvc_path == "dangling-symlink":
        (work / ".dvc").symlink_to(tmp_path / "missing")
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return work, result


@pytest.mark.parametrize(("name", "job"), _INIT_STEP_LOCATIONS)
@pytest.mark.parametrize("dvc_path", ["dir", "dangling-symlink"])
def test_init_step_refuses_a_checked_out_dvc_path_without_running_dvc(
    name: str, job: str, dvc_path: str, tmp_path: Path
) -> None:
    work, result = _run_init_step(name, job, tmp_path, dvc_path=dvc_path)
    assert result.returncode != 0
    assert "::error::a checked-out .dvc/ is not trusted" in result.stdout
    assert not (work / "dvc-init-ran").exists()


@pytest.mark.parametrize(("name", "job"), _INIT_STEP_LOCATIONS)
def test_init_step_runs_dvc_init_when_no_dvc_path_exists(
    name: str, job: str, tmp_path: Path
) -> None:
    work, result = _run_init_step(name, job, tmp_path, dvc_path=None)
    assert result.returncode == 0, result.stderr
    assert (work / "dvc-init-ran").exists()


# --- F2: exact permission maps -----------------------------------------------------

_EXPECTED_PERMISSIONS = {
    "fetch-data": {"id-token": "write", "contents": "read"},
    "auto-tune": {"contents": "read"},
    "publish-results": {
        "id-token": "write",
        "contents": "write",
        "pull-requests": "write",
    },
}


@pytest.mark.parametrize(("name", "job"), _INIT_STEP_LOCATIONS)
def test_credentialed_and_tune_job_permissions_are_exact(name: str, job: str) -> None:
    perms = _load(name)["jobs"][job].get("permissions")
    assert isinstance(perms, dict), f"{name}:{job} must declare permissions"
    actual = {str(k).lower(): str(v).lower() for k, v in perms.items()}
    assert actual == _EXPECTED_PERMISSIONS[job], f"{name}:{job} {actual}"


# --- early failure when the publish role is missing -----------------------------------


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_fetch_fails_early_when_publish_role_or_remote_missing_before_any_other_step(
    name: str,
) -> None:
    import os
    import subprocess

    steps = _steps(_load(name)["jobs"]["fetch-data"])
    first = steps[0]
    assert first["name"] == "Require the publish role before any paid work"
    assert first["if"] == _EARLY_ROLE_IF
    assert first["env"] == _EARLY_ROLE_ENV
    base = {k: v for k, v in os.environ.items() if k not in _EARLY_ROLE_ENV}
    for env, named, absent in [
        ({"DVC_REMOTE_URL": "s3://b/p"}, "AWS_ROLE_TO_ASSUME", "DVC_REMOTE_URL"),
        ({"AWS_ROLE_TO_ASSUME": "arn:x"}, "DVC_REMOTE_URL", "AWS_ROLE_TO_ASSUME"),
    ]:
        result = subprocess.run(
            ["bash", "-e", "-c", first["run"]],
            env={**base, **env},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0
        assert f"::error::{named} unset" in result.stdout, result.stdout
        assert absent not in result.stdout.split("unset")[0], result.stdout


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_early_check_condition_requires_remote_url_clause_grouped(name: str) -> None:
    cond = _steps(_load(name)["jobs"]["fetch-data"])[0]["if"]
    assert "vars.DVC_REMOTE_URL == ''" in cond
    assert "(vars.AWS_ROLE_TO_ASSUME == '' || vars.DVC_REMOTE_URL == '')" in cond, (
        "the || clause must be parenthesised under the && conditions"
    )


@pytest.mark.parametrize("name", _AUTO_TUNE)
@pytest.mark.parametrize("job_name", ["fetch-data", "publish-results"])
def test_credentialed_jobs_run_pip_in_isolated_mode(name: str, job_name: str) -> None:
    job = _load(name)["jobs"][job_name]
    seen = 0
    for run in _runs(job):
        for line in run.splitlines():
            if not re.search(r"\bpip\b", line.split("#")[0]):
                continue
            seen += 1
            assert line.strip().startswith("python -I -m pip "), (
                f"{name}:{job_name} pip not in isolated mode: {line}"
            )
    assert seen == 2, f"{name}:{job_name} expected two pip invocations, saw {seen}"
    for step in _steps(job):
        assert "PYTHONPATH" not in yaml.safe_dump(step)


@pytest.mark.parametrize("name", _AUTO_TUNE)
def test_tune_job_guard_follows_the_artifact_download(name: str) -> None:
    # The artifact is untrusted data: the guard must run after it lands so a .dvc
    # smuggled in through the download is refused too.
    names = [s.get("name") for s in _steps(_load(name)["jobs"]["auto-tune"])]
    assert names.index("Download pulled DVC data") < names.index(
        "Initialize DVC repository"
    )


@pytest.mark.parametrize(("name", "job"), _INIT_STEP_LOCATIONS)
def test_init_step_refuses_a_regular_file_dvc_path(
    name: str, job: str, tmp_path: Path
) -> None:
    work, result = _run_init_step(name, job, tmp_path, dvc_path="file")
    assert result.returncode != 0
    assert "::error::a checked-out .dvc/ is not trusted" in result.stdout
    assert not (work / "dvc-init-ran").exists()


# --- narrow pins for break-glass, docs-site, architecture-analysis, payload ----


def test_break_glass_job_installs_nothing_and_holds_exactly_two_scopes() -> None:
    job = _load("release-review.yml")["jobs"]["emergency-override"]
    assert job["permissions"] == {"contents": "write", "issues": "write"}
    for run in _runs(job):
        assert not re.search(r"\bpip3?\b", run), run[:80]


def test_release_review_installs_are_hash_locked() -> None:
    jobs = _load("release-review.yml")["jobs"]
    installs = 0
    for job_name, job in jobs.items():
        for run in _runs(job):
            for line in run.replace("\\\n", " ").splitlines():
                if not re.search(r"\bpip3?\b.*\binstall\b", line):
                    continue
                if "scripts/ci/install_sdk_requirements.sh" in line:
                    continue
                installs += 1
                assert "--upgrade" not in line, f"{job_name}: {line}"
                assert (
                    "--require-hashes" in line
                    and "--no-deps" in line
                    and "-r scripts/ci/release-review-tools.txt" in line
                ), f"{job_name}: unhashed install: {line}"
    assert installs >= 4


def test_release_review_github_script_bodies_do_not_interpolate() -> None:
    scripts = [
        (job_name, step["with"]["script"])
        for job_name, job in _load("release-review.yml")["jobs"].items()
        for step in _steps(job)
        if step.get("uses", "").startswith("actions/github-script@")
    ]
    assert scripts, "expected at least the break-glass remediation issue step"
    for job_name, script in scripts:
        assert "${{" not in script, f"{job_name}: github-script interpolates"


def test_docs_site_credentialed_job_restores_no_dependency_cache() -> None:
    job = _load("docs-site.yml")["jobs"]["build-deploy"]
    assert job["permissions"]["contents"] == "write"
    setups = [s for s in _steps(job) if "setup-python" in s.get("uses", "")]
    assert setups
    for step in setups:
        assert "cache" not in step.get("with", {})


def test_architecture_analysis_is_dispatch_only() -> None:
    doc = _load("architecture-analysis.yml")
    assert list(doc.get(True, doc.get("on"))) == ["workflow_dispatch"]


def test_auto_tune_primary_payload_upload_fails_when_the_file_is_missing() -> None:
    job = _load("example-auto-tune.yml")["jobs"]
    uploads = [
        step
        for body in job.values()
        for step in _steps(body)
        if step.get("uses", "").startswith("actions/upload-artifact@")
        and step.get("with", {}).get("path") == "optimization_results/latest.json"
    ]
    assert len(uploads) == 1
    assert uploads[0]["with"]["if-no-files-found"] == "error"
