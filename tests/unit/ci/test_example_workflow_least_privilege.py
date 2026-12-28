"""Least-privilege and supply-chain pins for docs/analysis/release-review workflows.

Covers: the local SonarQube compose file (loopback bind, healthcheck gating,
digest-pinned images), hash-locked installs, architecture-analysis (write scope
kept away from repository code), docs-site (hash-locked installs next to
``contents: write``) and release-review (no step or job output interpolated
into a ``run:`` body).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from strict_workflow_yaml import load_workflow

_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_CI = _ROOT / "scripts" / "ci"
_COMPOSE = _ROOT / "scripts" / "sonarqube-local" / "docker-compose.yml"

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
    "example-auto-tune-build-tools.txt",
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


# --- (b) shared workflow rules --------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["docs-site.yml", "release-review.yml", "architecture-analysis.yml"],
)
def test_workflow_level_permissions_have_no_write_scope(name: str) -> None:
    perms = _load(name).get("permissions") or {}
    assert isinstance(perms, dict)
    assert not [k for k, v in perms.items() if v == "write"], perms


# Locks that contain an sdist-only dependency (antlr4-python3-runtime 4.9.3 via DVC).
_SDIST_LOCKS = ("architecture-analysis.txt",)


@pytest.mark.parametrize("name", ["architecture-analysis.yml"])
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


@pytest.mark.parametrize(
    "name",
    ["docs-site.yml", "release-review.yml", "architecture-analysis.yml"],
)
def test_actions_are_sha_pinned(name: str) -> None:
    for job_name, job in _load(name)["jobs"].items():
        for step in _steps(job):
            if "uses" in step and not step["uses"].startswith("./"):
                assert _SHA_REF.match(step["uses"]), f"{name}:{job_name} {step['uses']}"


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


# --- .gitignore --------------------------------------------------------------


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


def test_gitignore_still_ignores_the_optimization_payload(ignore_repo: Path) -> None:
    assert _check_ignore(ignore_repo, "optimization_results/latest.json")
    assert _check_ignore(ignore_repo, "optimization_results/other.json")
    assert _check_ignore(ignore_repo, "examples/x/optimization_results/latest.json.dvc")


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
