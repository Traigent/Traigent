"""Behavioral tests for the local pre-push gate."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from tests._git_isolation import scrubbed_git_env

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_GATE = REPO_ROOT / "scripts" / "local_gate.sh"
NO_ECHO_SCRIPTS = ("check_no_echo.py", "no_echo_step.sh")


def _copy_no_echo_scripts(repo: Path) -> None:
    """The gate's no-echo section runs these; sandbox repos need the real ones."""
    for name in NO_ECHO_SCRIPTS:
        shutil.copy2(
            REPO_ROOT / "scripts" / "ci" / name, repo / "scripts" / "ci" / name
        )


def _run_git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        env=scrubbed_git_env(),
    )


def _git_out(repo: Path, *args: str) -> str:
    """stdout of a git command run with the repo-redirecting environment scrubbed."""
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        env=scrubbed_git_env(),
    ).stdout.strip()


def _make_gate_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)
    (repo / "tests" / "unit").mkdir(parents=True)
    gate = repo / "scripts" / "local_gate.sh"
    shutil.copy2(LOCAL_GATE, gate)
    _copy_no_echo_scripts(repo)
    (repo / "scripts" / "ci" / "spine_preflight.py").write_text(
        "raise SystemExit(0)\n", encoding="utf-8"
    )
    changed_test = repo / "tests" / "unit" / "test_changed.py"
    changed_test.write_text("def test_before():\n    pass\n", encoding="utf-8")

    _run_git(repo, "init", "-q")
    _run_git(repo, "config", "user.email", "local-gate@example.invalid")
    _run_git(repo, "config", "user.name", "Local Gate Test")
    _run_git(repo, "add", ".")
    _run_git(repo, "commit", "-qm", "fixture")
    _run_git(repo, "update-ref", "refs/remotes/origin/develop", "HEAD")
    _run_git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    changed_test.write_text("def test_after():\n    pass\n", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "ruff").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (fake_bin / "pytest").write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s|%s|%s|%s\\n' \"${TRAIGENT_MOCK_LLM:-}\" "
        '"${TRAIGENT_OFFLINE_MODE:-}" "${PYTHONPATH:-}" "$*" '
        '>> "$FAKE_PYTEST_LOG"\n'
        'if [[ " $* " == *" --help "* ]]; then echo "  --dist=DISTMODE --timeout=T --cov=SOURCE"; exit 0; fi\n'
        'for a in "$@"; do\n'
        '  [[ "$a" == --cov-report=xml:* ]] && echo "<coverage/>" > "${a#--cov-report=xml:}"\n'
        '  [[ "$a" == --cov=* && -n "${COVERAGE_FILE:-}" ]] && echo data > "$COVERAGE_FILE"\n'
        "done\n"
        'if [[ " $* " == *" --collect-only "* ]]; then\n'
        '  exit "${FAKE_COLLECTION_RC:-0}"\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "ruff").chmod(0o755)
    (fake_bin / "pytest").chmod(0o755)
    return repo, fake_bin


def _run_gate(
    repo: Path, fake_bin: Path, log_path: Path, collection_rc: int
) -> subprocess.CompletedProcess[str]:
    env = scrubbed_git_env()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "LOCAL_GATE_SKIP": "schema-types,sonar",
            "FAKE_COLLECTION_RC": str(collection_rc),
            "FAKE_PYTEST_LOG": str(log_path),
        }
    )
    return subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_local_gate_stops_before_smoke_when_full_collection_fails(
    tmp_path: Path,
) -> None:
    repo, fake_bin = _make_gate_repo(tmp_path)
    pytest_log = tmp_path / "pytest.log"

    result = _run_gate(repo, fake_bin, pytest_log, collection_rc=23)

    assert result.returncode == 1
    assert (
        "whole-suite collection failed; smoke/full-unit tier not run" in result.stdout
    )
    assert pytest_log.read_text(encoding="utf-8").splitlines() == [
        "true|true|.|--collect-only -q tests/ -o addopts= -p no:cacheprovider -rs"
    ]


def test_local_gate_runs_smoke_only_after_full_collection_passes(
    tmp_path: Path,
) -> None:
    repo, fake_bin = _make_gate_repo(tmp_path)
    pytest_log = tmp_path / "pytest.log"

    result = _run_gate(repo, fake_bin, pytest_log, collection_rc=0)

    assert result.returncode == 0, result.stdout + result.stderr
    calls = pytest_log.read_text(encoding="utf-8").splitlines()
    assert calls[0] == (
        "true|true|.|--collect-only -q tests/ -o addopts= -p no:cacheprovider -rs"
    )
    assert calls[1].endswith(
        "tests/unit/test_init_imports.py tests/unit/api/test_types.py "
        "tests/unit/wrapper/test_wrapper_service.py -n 0"
    )


def _install_fake_venv(repo: Path, log_path: Path, xdist_ok: bool) -> None:
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "pytest").write_text(
        f'#!/usr/bin/env bash\necho venv-pytest "$*" >> {log_path}\nexit 0\n',
        encoding="utf-8",
    )
    (venv_bin / "ruff").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (venv_bin / "python").write_text(
        f"#!/usr/bin/env bash\nexit {0 if xdist_ok else 1}\n", encoding="utf-8"
    )
    for name in ("pytest", "ruff", "python"):
        (venv_bin / name).chmod(0o755)


def test_local_gate_prefers_repo_venv_pytest_over_path(tmp_path: Path) -> None:
    repo, fake_bin = _make_gate_repo(tmp_path)
    path_log = tmp_path / "pytest.log"
    venv_log = tmp_path / "venv.log"
    _install_fake_venv(repo, venv_log, xdist_ok=True)

    result = _run_gate(repo, fake_bin, path_log, collection_rc=0)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pytest=.venv/bin/pytest" in result.stdout
    assert "ruff=.venv/bin/ruff" in result.stdout
    assert venv_log.read_text(encoding="utf-8").count("venv-pytest") == 2
    assert not path_log.exists()


def test_local_gate_fails_clearly_when_venv_lacks_xdist(tmp_path: Path) -> None:
    repo, fake_bin = _make_gate_repo(tmp_path)
    _install_fake_venv(repo, tmp_path / "venv.log", xdist_ok=False)

    result = _run_gate(repo, fake_bin, tmp_path / "pytest.log", collection_rc=0)

    assert result.returncode == 1
    assert "cannot import pytest-xdist" in result.stdout
    assert ".venv/bin/python" in result.stdout


def _schema_gate_script(tmp_path: Path, pin: str | None) -> Path:
    """Copy the gate into a sandbox repo with a stubbed generator + pin file."""
    repo = tmp_path / "gate"
    (repo / "scripts" / "ci").mkdir(parents=True)
    shutil.copy2(LOCAL_GATE, repo / "scripts" / "local_gate.sh")
    _copy_no_echo_scripts(repo)
    (repo / "scripts" / "ci" / "spine_preflight.py").write_text(
        "raise SystemExit(0)\n", encoding="utf-8"
    )
    (repo / "scripts" / "generate_schema_types.py").write_text(
        "import os\nprint('SCHEMA_REPO=' + os.environ['TRAIGENT_SCHEMA_REPO'])\n",
        encoding="utf-8",
    )
    if pin is not None:
        (repo / "scripts" / "ci" / "schema-pin.txt").write_text(
            f"traigent-schema @ git+https://example.invalid/s.git@{pin}\n",
            encoding="utf-8",
        )
    _run_git(repo, "init", "-q")
    _run_git(repo, "config", "user.email", "t@example.invalid")
    _run_git(repo, "config", "user.name", "t")
    _run_git(repo, "add", ".")
    _run_git(repo, "commit", "-qm", "fixture")
    _run_git(repo, "update-ref", "refs/remotes/origin/develop", "HEAD")
    _run_git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    return repo


def _schema_checkout(tmp_path: Path) -> tuple[Path, str, str]:
    schema = tmp_path / "schema"
    schema.mkdir()
    _run_git(schema, "init", "-q")
    _run_git(schema, "config", "user.email", "t@example.invalid")
    _run_git(schema, "config", "user.name", "t")
    (schema / "f").write_text("one", encoding="utf-8")
    _run_git(schema, "add", ".")
    _run_git(schema, "commit", "-qm", "one")
    first = _git_out(schema, "rev-parse", "HEAD")
    (schema / "f").write_text("two", encoding="utf-8")
    _run_git(schema, "commit", "-qam", "two")
    head = _git_out(schema, "rev-parse", "HEAD")
    return schema, first, head


def _run_schema_gate(
    repo: Path, schema: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = scrubbed_git_env()
    env.update(extra_env or {})
    env.update(
        {
            "TRAIGENT_SCHEMA_REPO": str(schema),
            "LOCAL_GATE_SKIP": "pytest,sonar",
        }
    )
    return subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_local_gate_uses_schema_pin_when_checkout_is_elsewhere(
    tmp_path: Path,
) -> None:
    schema, pinned, _head = _schema_checkout(tmp_path)
    repo = _schema_gate_script(tmp_path, pinned)
    result = _run_schema_gate(repo, schema)
    out = result.stdout + result.stderr
    assert "exported to a temp dir" in out
    assert f"\nSCHEMA_REPO={schema}\n" not in out
    assert "\nSCHEMA_REPO=" in out


def test_local_gate_exports_pin_even_when_checkout_is_at_pin_and_dirty(
    tmp_path: Path,
) -> None:
    schema, _first, head = _schema_checkout(tmp_path)
    (schema / "f").write_text("dirty", encoding="utf-8")
    (schema / "untracked").write_text("x", encoding="utf-8")
    repo = _schema_gate_script(tmp_path, head)
    result = _run_schema_gate(repo, schema)
    out = result.stdout + result.stderr
    assert "exported to a temp dir" in out
    assert f"\nSCHEMA_REPO={schema}\n" not in out


def test_local_gate_schema_check_ignores_hook_exported_git_env(
    tmp_path: Path,
) -> None:
    """A pre-push hook exports GIT_DIR for the SDK repo; the schema checkout's
    git calls must not be redirected to it."""
    schema, pinned, _head = _schema_checkout(tmp_path)
    repo = _schema_gate_script(tmp_path, pinned)
    result = _run_schema_gate(repo, schema, {"GIT_DIR": str(repo / ".git")})
    out = result.stdout + result.stderr
    assert "lacks pinned commit" not in out
    assert "exported to a temp dir" in out


def test_local_gate_schema_check_still_fails_closed_when_pin_absent(
    tmp_path: Path,
) -> None:
    schema, _first, _head = _schema_checkout(tmp_path)
    repo = _schema_gate_script(tmp_path, "0" * 39 + "1")
    result = _run_schema_gate(repo, schema, {"GIT_DIR": str(repo / ".git")})
    assert result.returncode != 0
    assert "lacks pinned commit" in result.stdout + result.stderr


def test_local_gate_fails_closed_without_a_readable_pin(tmp_path: Path) -> None:
    schema, _first, _head = _schema_checkout(tmp_path)
    repo = _schema_gate_script(tmp_path, None)
    result = _run_schema_gate(repo, schema)
    assert result.returncode != 0
    assert "cannot read the TraigentSchema pin" in result.stdout + result.stderr


def _advance_remote(repo: Path, remote_branch: str) -> None:
    """Move refs/remotes/origin/<branch> one commit ahead of HEAD."""
    tree = _git_out(repo, "rev-parse", "HEAD^{tree}")
    head = _git_out(repo, "rev-parse", "HEAD")
    new = _git_out(
        repo, "commit-tree", tree, "-p", head, "-m", f"advance {remote_branch}"
    )
    _run_git(repo, "update-ref", f"refs/remotes/origin/{remote_branch}", new)


def _gate_on_branch(
    tmp_path: Path, branch: str, advanced: str
) -> subprocess.CompletedProcess[str]:
    repo, fake_bin = _make_gate_repo(tmp_path)
    _run_git(repo, "checkout", "-q", "-b", branch)
    _advance_remote(repo, advanced)
    return _run_gate(repo, fake_bin, tmp_path / "pytest.log", collection_rc=0)


def test_local_gate_hotfix_behind_develop_but_containing_main_passes(
    tmp_path: Path,
) -> None:
    result = _gate_on_branch(tmp_path, "hotfix/x", advanced="develop")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "expected for a hotfix cut from main" in result.stdout
    assert "❌ HEAD is behind" not in result.stdout


def test_local_gate_hotfix_behind_main_fails(tmp_path: Path) -> None:
    result = _gate_on_branch(tmp_path, "hotfix/x", advanced="main")

    assert result.returncode == 1
    assert "HEAD is behind origin/main" in result.stdout


def test_local_gate_release_behind_develop_still_fails(tmp_path: Path) -> None:
    result = _gate_on_branch(tmp_path, "release/x", advanced="develop")

    assert result.returncode == 1
    assert "❌ HEAD is behind origin/develop" in result.stdout


def test_local_gate_hotfix_strict_freshness_still_fails_behind_develop(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("LOCAL_GATE_STRICT_FRESHNESS", "1")
    result = _gate_on_branch(tmp_path, "hotfix/x", advanced="develop")

    assert result.returncode == 1
    assert "❌ HEAD is behind origin/develop" in result.stdout


def _link_system_tools(
    dest: Path,
    sysdirs: tuple[str, ...] = ("/usr/bin", "/bin"),
    exclude_prefixes: tuple[str, ...] = ("docker",),
) -> None:
    """Symlink every system tool into ``dest`` except docker* (or the given prefixes).

    ``is_symlink`` is checked too: ``exists`` follows links, so a dangling
    link left by an earlier sysdir would look absent and collide.
    """
    for sysdir in sysdirs:
        for tool in Path(sysdir).iterdir():
            link = dest / tool.name
            if (
                tool.name.startswith(exclude_prefixes)
                or link.exists()
                or link.is_symlink()
            ):
                continue
            link.symlink_to(tool)


def test_link_system_tools_tolerates_dangling_symlink_from_earlier_sysdir(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    dest = tmp_path / "dest"
    for directory in (first, second, dest):
        directory.mkdir()
    for directory in (first, second):
        (directory / "grub-ntldr-img").symlink_to(directory / "missing-target")

    _link_system_tools(dest, (str(first), str(second)))

    assert (dest / "grub-ntldr-img").is_symlink()


def _install_tvl_toolchain(repo: Path, fake_bin: Path, *, with_uv: bool = True) -> None:
    """Stub the TVL lane toolchain the Sonar coverage path needs.

    The gate builds ``.venv-tvl`` with ``uv`` from a repo ``.venv`` python, runs
    ``tests/unit/tuning`` there, then ``coverage combine`` + ``coverage xml``.
    Every stub delegates pytest to ``fake_bin/pytest`` (resolved at run time),
    so a test that swaps that stub observes the TVL invocation too.
    """
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    delegate = f'#!/usr/bin/env bash\nexec "{fake_bin}/pytest" "$@"\n'
    (venv_bin / "pytest").write_text(delegate, encoding="utf-8")
    (venv_bin / "python").write_text(_FAKE_PYTHON, encoding="utf-8")
    (venv_bin / "pytest").chmod(0o755)
    (venv_bin / "python").chmod(0o755)
    if not with_uv:
        return
    (fake_bin / "uv").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == venv ]]; then\n'
        '  dest="${!#}"; mkdir -p "$dest/bin"\n'
        f"  printf '%s' '{delegate}' > \"$dest/bin/pytest\"\n"
        "  printf '#!/usr/bin/env bash\\nexit 0\\n' > \"$dest/bin/python\"\n"
        '  chmod +x "$dest/bin/pytest" "$dest/bin/python"\n'
        "fi\n"
        'if [[ "$1" == export ]]; then\n'
        '  while [[ $# -gt 0 ]]; do [[ "$1" == -o ]] && : > "$2"; shift; done\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "uv").chmod(0o755)


# Stub repo python: reports a version and fakes `coverage combine` / `coverage xml`.
_FAKE_PYTHON = (
    "#!/usr/bin/env bash\n"
    'if [[ "$1" == -c ]]; then echo 3.12; exit 0; fi\n'
    'if [[ "$1" == -m && "$2" == coverage ]]; then\n'
    '  if [[ "$3" == combine ]]; then echo data > .coverage; exit 0; fi\n'
    '  if [[ "$3" == xml ]]; then\n'
    "    while [[ $# -gt 0 ]]; do\n"
    '      [[ "$1" == -o ]] && echo "<coverage/>" > "$2"; shift\n'
    "    done\n"
    "    exit 0\n"
    "  fi\n"
    "fi\n"
    "exit 0\n"
)


def _run_sonar_gate(
    tmp_path: Path,
    *,
    with_docker: bool,
    version_line: str = 'version = "9.8.7"',
    extra_env: dict[str, str] | None = None,
    as_worktree: bool = False,
) -> tuple[subprocess.CompletedProcess[str], list[str], Path]:
    repo, fake_bin = _make_gate_repo(tmp_path)
    if as_worktree:
        wt = tmp_path / "linked-worktree"
        _run_git(repo, "worktree", "add", "-q", "--detach", str(wt))
        repo = wt
    _install_tvl_toolchain(repo, fake_bin)
    (repo / "pyproject.toml").write_text(
        f'[build-system]\nrequires = []\n\n[project]\nname = "x"\n{version_line}\n'
        '\n[tool.other]\nversion = "0.0.1"\n',
        encoding="utf-8",
    )
    scanner_log = tmp_path / "scanner.log"
    stub = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "$FAKE_SCANNER_LOG"\nexit 0\n'
    for name in ("docker", "sonar-scanner"):
        if name == "docker" and not with_docker:
            continue
        (fake_bin / name).write_text(stub, encoding="utf-8")
        (fake_bin / name).chmod(0o755)
    env = scrubbed_git_env()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "LOCAL_GATE_SKIP": "schema-types",
            "LOCAL_GATE_SONAR": "1",
            "SONAR_TOKEN": "dummy",
            "SONAR_HOST_URL": "https://sonar.example.invalid",
            "FAKE_PYTEST_LOG": str(tmp_path / "pytest.log"),
            "FAKE_SCANNER_LOG": str(scanner_log),
        }
    )
    env.update(extra_env or {})
    if not with_docker:
        # Shadow the system tools without docker so the gate falls back to
        # the stubbed sonar-scanner even on machines that have docker.
        nodocker = tmp_path / "nodocker-bin"
        nodocker.mkdir()
        _link_system_tools(nodocker)
        env["PATH"] = f"{fake_bin}:{nodocker}"
    result = subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = (
        scanner_log.read_text(encoding="utf-8").splitlines()
        if scanner_log.exists()
        else []
    )
    return result, calls, repo


def test_local_gate_sonar_docker_passes_version_and_same_path_mount(
    tmp_path: Path,
) -> None:
    result, calls, repo = _run_sonar_gate(tmp_path, with_docker=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 1
    args = calls[0].split()
    # [project].version, not the [tool.other] one.
    assert "-Dsonar.projectVersion=9.8.7" in args
    mount = args[args.index("-v") + 1]
    host_path, container_path = mount.rsplit(":", 1)
    resolved = str(repo.resolve())
    assert host_path in (str(repo), resolved)
    assert container_path == host_path
    assert args[args.index("-w") + 1] == host_path
    assert f"-Dsonar.projectBaseDir={host_path}" in args
    assert "-Dsonar.projectKey=Traigent_Traigent" in args
    assert "-Dsonar.qualitygate.wait=true" in args


def test_local_gate_sonar_docker_mounts_git_common_dir_in_a_worktree(
    tmp_path: Path,
) -> None:
    """A linked worktree's .git file points outside the project mount."""
    result, calls, repo = _run_sonar_gate(tmp_path, with_docker=True, as_worktree=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 1
    args = calls[0].split()
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    common = str((tmp_path / "repo" / ".git").resolve())
    assert f"{common}:{common}:ro" in mounts
    assert (repo / ".git").is_file()


def test_local_gate_sonar_docker_adds_no_git_mount_in_a_plain_checkout(
    tmp_path: Path,
) -> None:
    result, calls, _ = _run_sonar_gate(tmp_path, with_docker=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls[0].split().count("-v") == 1


def test_local_gate_sonar_local_scanner_passes_version(tmp_path: Path) -> None:
    result, calls, _ = _run_sonar_gate(tmp_path, with_docker=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "-Dsonar.projectVersion=9.8.7" in calls[0].split()
    assert "-Dsonar.projectKey=Traigent_Traigent" in calls[0].split()


def test_local_gate_sonar_fails_without_a_readable_project_version(
    tmp_path: Path,
) -> None:
    result, calls, _ = _run_sonar_gate(
        tmp_path, with_docker=True, version_line='dynamic = ["version"]'
    )

    assert result.returncode == 1
    assert calls == []
    assert "could not read [project].version" in result.stdout


def test_local_gate_pytest_steps_clear_git_hook_environment(tmp_path: Path) -> None:
    """Git exports GIT_DIR & co. into hooks; pytest must not inherit them.

    Otherwise tests that build temp repos act on the real repository. Both the
    smoke tier and the sonar coverage step run pytest, so both are checked.
    """
    env_log = tmp_path / "git-env.log"
    hook_env = {"GIT_PREFIX": "", "FAKE_GIT_ENV_LOG": str(env_log)}
    # Replace the stub pytest with one that records any git-local variable left
    # in its environment (collect-only still succeeds).
    probe = (
        "#!/usr/bin/env bash\n"
        'if [[ " $* " == *" --help "* ]]; then echo "  --dist=DISTMODE --timeout=T --cov=SOURCE"; exit 0; fi\n'
        'echo "run:$*" >> "$FAKE_GIT_ENV_LOG"\n'
        'for a in "$@"; do\n'
        '  [[ "$a" == --cov-report=xml:* ]] && echo "<coverage/>" > "${a#--cov-report=xml:}"\n'
        '  [[ "$a" == --cov=* && -n "${COVERAGE_FILE:-}" ]] && echo data > "$COVERAGE_FILE"\n'
        "done\n"
        "for v in $(git rev-parse --local-env-vars); do\n"
        '  if [[ -n "${!v+x}" ]]; then echo "LEAK:$v" >> "$FAKE_GIT_ENV_LOG"; fi\n'
        "done\n"
        "exit 0\n"
    )
    repo, fake_bin = _make_gate_repo(tmp_path)
    (fake_bin / "pytest").write_text(probe, encoding="utf-8")
    _install_tvl_toolchain(repo, fake_bin)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    stub = "#!/usr/bin/env bash\nexit 0\n"
    (fake_bin / "sonar-scanner").write_text(stub, encoding="utf-8")
    (fake_bin / "sonar-scanner").chmod(0o755)
    env = scrubbed_git_env()
    env.update(hook_env)
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "LOCAL_GATE_SKIP": "schema-types",
            "LOCAL_GATE_SONAR": "1",
            "SONAR_TOKEN": "dummy",
            "SONAR_HOST_URL": "https://sonar.example.invalid",
            "GIT_DIR": str(repo / ".git"),
            "GIT_INDEX_FILE": str(repo / ".git" / "index"),
            "GIT_WORK_TREE": str(repo),
            "GIT_OBJECT_DIRECTORY": str(repo / ".git" / "objects"),
        }
    )
    # No docker on PATH: shadow system tools so the stub sonar-scanner is used.
    nodocker = tmp_path / "nodocker-bin"
    nodocker.mkdir()
    _link_system_tools(nodocker)
    env["PATH"] = f"{fake_bin}:{nodocker}"
    result = subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    log = env_log.read_text(encoding="utf-8").splitlines()
    assert any("--cov=traigent" in line for line in log), log
    assert any(line.startswith("run:") and "--cov" not in line for line in log), log
    # Both coverage lanes ran, and the TVL pytest is covered by the leak check.
    assert any("--cov=traigent" in ln and ln.endswith("tests/unit/") for ln in log), log
    assert any(
        "--cov=traigent" in ln and ln.endswith("tests/unit/tuning") for ln in log
    ), log
    assert [line for line in log if line.startswith("LEAK:")] == []


def test_local_gate_main_bound_coverage_runs_full_unit_suite(tmp_path: Path) -> None:
    """Main-bound coverage must measure the whole unit suite, not a subset."""
    _, _, _ = _run_sonar_gate(tmp_path, with_docker=True)
    log = (tmp_path / "pytest.log").read_text(encoding="utf-8").splitlines()
    cov = [
        line
        for line in log
        if "--cov=traigent" in line and not line.endswith("tests/unit/tuning")
    ]
    assert len(cov) == 1, log
    # The TVL lane adds its own run, limited to tests/unit/tuning.
    assert sum(line.endswith("tests/unit/tuning") for line in log) == 1, log
    assert "tests/unit/" in cov[0]
    assert "test_changed.py" not in cov[0]
    assert "--timeout=30" in cov[0]
    assert "-p no:cacheprovider" in cov[0]
    assert cov[0].startswith("true|true|")


def test_local_gate_main_bound_coverage_fails_closed_without_timeout_plugin(
    tmp_path: Path,
) -> None:
    """A pytest lacking pytest-timeout must fail the gate, not run un-timed."""
    repo, fake_bin = _make_gate_repo(tmp_path)
    (fake_bin / "pytest").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ " $* " == *" --help "* ]]; then echo "  --dist=DISTMODE --cov=SOURCE"; exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    for tool in ("sonar-scanner", "docker"):
        stub_tool = fake_bin / tool
        stub_tool.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        stub_tool.chmod(0o755)
    env = scrubbed_git_env()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "LOCAL_GATE_SKIP": "schema-types,pytest",
            "LOCAL_GATE_SONAR": "1",
            "SONAR_TOKEN": "dummy",
            "SONAR_HOST_URL": "https://sonar.example.invalid",
        }
    )
    result = subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout
    assert "pytest-timeout" in result.stdout


def test_local_gate_sonar_fails_closed_when_uv_is_absent(tmp_path: Path) -> None:
    """No uv means no TVL lane: the gate must fail, not scan partial coverage."""
    repo, fake_bin = _make_gate_repo(tmp_path)
    _install_tvl_toolchain(repo, fake_bin, with_uv=False)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    scanner_log = tmp_path / "scanner.log"
    (fake_bin / "sonar-scanner").write_text(
        "#!/usr/bin/env bash\nexit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "sonar-scanner").chmod(0o755)
    nouv = tmp_path / "nouv-bin"
    nouv.mkdir()
    _link_system_tools(nouv, exclude_prefixes=("docker", "uv"))
    env = scrubbed_git_env()
    env.update(
        {
            "PATH": f"{fake_bin}:{nouv}",
            "LOCAL_GATE_SKIP": "schema-types",
            "LOCAL_GATE_SONAR": "1",
            "SONAR_TOKEN": "dummy",
            "SONAR_HOST_URL": "https://sonar.example.invalid",
            "FAKE_PYTEST_LOG": str(tmp_path / "pytest.log"),
            "FAKE_SCANNER_LOG": str(scanner_log),
        }
    )
    result = subprocess.run(
        ["bash", "scripts/local_gate.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "the TVL lane needs uv" in result.stdout
    assert "TVL tuning lane FAILED" in result.stdout
