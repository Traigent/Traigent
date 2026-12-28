from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from walkthrough.demo import langfuse_core_e2e_seed as seed


class _PhaseReached(Exception):
    """Raised by the run_phase recorder so main() stops at the first phase."""


def test_phase_env_sets_resolved_project(monkeypatch):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "from-env")
    env = seed.phase_env(SimpleNamespace(project_id="  chosen  "))
    assert env["TRAIGENT_PROJECT_ID"] == "chosen"


def test_prompt_scenarios_fail_without_project(monkeypatch, tmp_path):
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
    monkeypatch.delenv("LANGFUSE_CORE_E2E_EMAIL", raising=False)
    monkeypatch.delenv("LANGFUSE_CORE_E2E_PASSWORD", raising=False)
    monkeypatch.setenv("TRAIGENT_API_KEY", "test-key")

    calls: list[str] = []

    def recorder(args, phase, artifacts_dir):
        calls.append(phase)
        raise _PhaseReached(phase)

    monkeypatch.setattr(seed, "run_phase", recorder)

    for scenario in sorted(seed.PROMPT_SCENARIOS):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "langfuse_core_e2e_seed.py",
                "--run-id",
                "no-project",
                "--scenario",
                scenario,
                "--output",
                str(tmp_path / scenario / "manifest.json"),
            ],
        )
        with pytest.raises(RuntimeError, match="project id is required"):
            seed.main()
        assert calls == [], f"run_phase reached for {scenario} without a project"


def test_run_phase_passes_explicit_project_id_to_subprocess(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAIGENT_PROJECT_ID", "other")

    captured: dict[str, dict[str, str]] = {}

    def fake_run(cmd, **kwargs):
        captured["env"] = kwargs["env"]
        # run_phase reads the phase summary after the subprocess returns.
        summary = tmp_path / "run-explicit" / "baseline_summary.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps({}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(seed.subprocess, "run", fake_run)

    args = SimpleNamespace(
        run_id="run-explicit",
        mode="mock",
        scale="tiny",
        observability="backend",
        baseline_runs=1,
        post_runs=1,
        frontend_url="http://localhost:3000",
        project_id="explicit-id",
    )
    seed.run_phase(args, "baseline", tmp_path)

    assert captured["env"]["TRAIGENT_PROJECT_ID"] == "explicit-id"


def _jwt(exp: int) -> str:
    import base64

    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode()
    return f"h.{payload.rstrip('=')}.s"


def test_token_cache_is_private_and_roundtrips(monkeypatch, tmp_path):
    import os
    import stat
    import time

    cache = tmp_path / "priv" / "tok.json"
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", cache)
    monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
    old = os.umask(0o022)
    try:
        token = _jwt(int(time.time()) + 3600)
        seed._store_cached_bearer_token(token)
    finally:
        os.umask(old)

    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    assert stat.S_IMODE(cache.parent.stat().st_mode) == 0o700
    assert seed._load_cached_bearer_token() == token


def test_token_cache_default_is_per_user_not_tmp():
    default = seed._default_token_cache_path()
    assert not str(default).startswith("/tmp/")
    assert default.name == "langfuse_core_e2e_token.json"
    assert default.parent.name == "walkthrough"
    assert default.parent.parent.name == "traigent"


def test_token_cache_default_works_with_group_writable_traigent_dir(
    monkeypatch, tmp_path
):
    """umask 002 + pre-existing 0775 ~/.cache/traigent still gets a 0600 cache."""
    import os
    import stat
    import time

    cache_home = tmp_path / "cache"
    shared = cache_home / "traigent"
    shared.mkdir(parents=True)
    shared.chmod(0o775)
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", None)
    monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)
    old = os.umask(0o002)
    try:
        token = _jwt(int(time.time()) + 3600)
        seed._store_cached_bearer_token(token)
    finally:
        os.umask(old)
    cache = shared / "walkthrough" / "langfuse_core_e2e_token.json"
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    assert stat.S_IMODE(cache.parent.stat().st_mode) == 0o700
    assert seed._load_cached_bearer_token() == token


def test_token_cache_configured_as_legacy_path_is_refused_not_deleted(
    monkeypatch, tmp_path, capsys
):
    legacy = tmp_path / "legacy_tok.json"
    legacy.write_text("{}")
    monkeypatch.setattr(seed, "LEGACY_TOKEN_CACHE_PATH", legacy)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", legacy)

    assert seed._load_cached_bearer_token() is None
    assert legacy.exists()
    assert "legacy shared token cache" in capsys.readouterr().err
    seed._store_cached_bearer_token("x.y.z")
    assert legacy.read_text() == "{}"
    assert "legacy shared token cache" in capsys.readouterr().err


def test_token_cache_symlink_not_written_through(monkeypatch, tmp_path, capsys):
    import time

    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    cache_dir = tmp_path / "priv"
    cache_dir.mkdir(mode=0o700)
    cache = cache_dir / "tok.json"
    cache.symlink_to(victim)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", cache)

    seed._store_cached_bearer_token(_jwt(int(time.time()) + 3600))

    assert victim.read_text(encoding="utf-8") == "keep"
    assert seed._load_cached_bearer_token() is None


def test_token_cache_world_readable_file_not_trusted(monkeypatch, tmp_path):
    import time

    cache = tmp_path / "tok.json"
    token = _jwt(int(time.time()) + 3600)
    cache.write_text(
        json.dumps({"token": token, "expires_at": int(time.time()) + 3600}),
        encoding="utf-8",
    )
    cache.chmod(0o644)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", cache)
    monkeypatch.delenv("TRAIGENT_JWT_TOKEN", raising=False)

    assert seed._load_cached_bearer_token() is None


def test_token_cache_group_writable_dir_refused(monkeypatch, tmp_path, capsys):
    import time

    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", shared / "tok.json")

    seed._store_cached_bearer_token(_jwt(int(time.time()) + 3600))
    assert "group/world-writable" in capsys.readouterr().err
    assert not (shared / "tok.json").exists()


def test_token_cache_load_without_home_is_a_miss(monkeypatch, capsys):
    from pathlib import Path

    def _no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", None)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(_no_home))

    assert seed._load_cached_bearer_token() is None
    assert "Token cache unavailable" in capsys.readouterr().err


def test_legacy_tmp_token_cache_removed_on_first_load(monkeypatch, tmp_path, capsys):
    legacy = tmp_path / "legacy_token.json"
    legacy.write_text('{"token": "t"}', encoding="utf-8")
    monkeypatch.setattr(seed, "LEGACY_TOKEN_CACHE_PATH", legacy)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", tmp_path / "priv" / "tok.json")

    assert seed._load_cached_bearer_token() is None

    assert not legacy.exists()
    assert "Removed legacy token cache" in capsys.readouterr().err


def test_legacy_tmp_token_cache_symlink_is_left_alone(monkeypatch, tmp_path, capsys):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    legacy = tmp_path / "legacy_token.json"
    legacy.symlink_to(victim)
    monkeypatch.setattr(seed, "LEGACY_TOKEN_CACHE_PATH", legacy)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", tmp_path / "priv" / "tok.json")

    seed._load_cached_bearer_token()

    assert legacy.is_symlink()
    assert victim.read_text(encoding="utf-8") == "keep"
    assert "left in place" in capsys.readouterr().err


def test_legacy_tmp_token_cache_not_owned_is_left_alone(monkeypatch, tmp_path, capsys):
    import os

    legacy = tmp_path / "legacy_token.json"
    legacy.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(seed, "LEGACY_TOKEN_CACHE_PATH", legacy)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", tmp_path / "priv" / "tok.json")
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(legacy).st_uid + 1)

    seed._remove_legacy_token_cache()

    assert legacy.exists()
    assert "left in place" in capsys.readouterr().err


def test_legacy_tmp_token_cache_removed_under_symlinked_parent(
    monkeypatch, tmp_path, capsys
):
    """macOS-style /tmp -> /private/tmp: the parent is a symlink, the file is real."""
    real_dir = tmp_path / "private_tmp"
    real_dir.mkdir()
    (tmp_path / "tmp").symlink_to(real_dir)
    (real_dir / "legacy_token.json").write_text('{"token": "t"}', encoding="utf-8")
    monkeypatch.setattr(
        seed, "LEGACY_TOKEN_CACHE_PATH", tmp_path / "tmp" / "legacy_token.json"
    )

    seed._remove_legacy_token_cache()

    err = capsys.readouterr().err
    assert not (real_dir / "legacy_token.json").exists()
    assert "Removed legacy token cache" in err
    assert "Could not remove" not in err


def test_legacy_tmp_token_cache_symlink_final_component_under_symlinked_parent(
    monkeypatch, tmp_path, capsys
):
    real_dir = tmp_path / "private_tmp"
    real_dir.mkdir()
    (tmp_path / "tmp").symlink_to(real_dir)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (real_dir / "legacy_token.json").symlink_to(victim)
    monkeypatch.setattr(
        seed, "LEGACY_TOKEN_CACHE_PATH", tmp_path / "tmp" / "legacy_token.json"
    )

    seed._remove_legacy_token_cache()

    assert (real_dir / "legacy_token.json").is_symlink()
    assert victim.read_text(encoding="utf-8") == "keep"
    assert "left in place" in capsys.readouterr().err


def test_token_cache_dir_swapped_after_lstat_is_refused(monkeypatch, tmp_path, capsys):
    import os
    import time
    from pathlib import Path
    from unittest import mock

    shared = tmp_path / "shared"
    shared.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir(mode=0o700)
    cache_dir = shared / "cache"
    cache_dir.mkdir(mode=0o700)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", cache_dir / "tok.json")
    real_lstat = Path.lstat
    swapped: list[int] = []

    def lstat_then_swap(self, *args, **kwargs):
        result = real_lstat(self, *args, **kwargs)
        if self == cache_dir and not swapped:
            swapped.append(1)
            os.rename(cache_dir, shared / "moved")
            os.symlink(victim, cache_dir)
        return result

    with mock.patch.object(Path, "lstat", lstat_then_swap):
        seed._store_cached_bearer_token(_jwt(int(time.time()) + 3600))

    assert swapped
    assert list(victim.iterdir()) == []
    assert list((shared / "moved").iterdir()) == []


def test_token_cache_ancestor_swapped_at_writer_open_is_refused(monkeypatch, tmp_path):
    """Swap an ancestor for a link to a real look-alike directory exactly at the
    writer's open of the root: only the pinned (dev, ino) catches it."""
    import os
    import time
    from unittest import mock

    base = tmp_path.resolve()
    shared = base / "shared"
    shared.mkdir()
    cache_dir = shared / "cache"
    cache_dir.mkdir(mode=0o700)
    decoy = base / "evil" / "cache"
    decoy.mkdir(parents=True)
    decoy.chmod(0o700)
    monkeypatch.setattr(seed, "TOKEN_CACHE_PATH", cache_dir / "tok.json")
    real_open = os.open
    swapped: list[int] = []

    def hook(path, *args, **kwargs):
        if not swapped and "dir_fd" not in kwargs and str(path) == str(cache_dir):
            swapped.append(1)
            os.rename(shared, base / "shared.moved")
            os.symlink(base / "evil", shared)
        return real_open(path, *args, **kwargs)

    with (
        mock.patch("os.open", hook),
        mock.patch("os.supports_dir_fd", set(os.supports_dir_fd) | {hook}),
    ):
        seed._store_cached_bearer_token(_jwt(int(time.time()) + 3600))

    assert swapped
    assert list(decoy.iterdir()) == []


@pytest.mark.parametrize(
    "fixture",
    ["seed_observability_fixture", "seed_tool_calling_multistep_trace_fixture"],
)
def test_observability_fixtures_name_the_project_in_every_request(
    monkeypatch, tmp_path, fixture
):
    paths: list[str] = []

    def record(_backend_url, _api_key, path, *_payload, **_kwargs):
        paths.append(path)
        return {}

    monkeypatch.setattr(seed, "api_post_json", record)
    monkeypatch.setattr(seed, "api_get_json", record)

    getattr(seed, fixture)(
        args=SimpleNamespace(
            backend_url="https://example.test",
            project_id="proj a",
            scenario="tool-calling-multistep-trace",
        ),
        api_key="-".join(("not", "used")),
        run_id="run-1",
        output_dir=tmp_path,
    )

    prefix = "/api/v1beta/projects/proj%20a/observability/"
    assert paths and all(path.startswith(prefix) for path in paths), paths
    for resource in ("ingest", "traces/", "sessions/", "users/"):
        assert any(path.startswith(prefix + resource) for path in paths), resource


def _seed_args(**overrides):
    values = {
        "backend_url": "https://example.test",
        "project_id": "proj a",
        "scenario": "trace-to-prompt-lineage",
        "run_id": "run-1",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _record_requests(monkeypatch, response):
    requests_made: list[tuple[str, str]] = []

    def recorder(method):
        def record(_backend_url, _api_key, path, *_payload):
            requests_made.append((method, path))
            return response(method, path)

        return record

    for method in ("get", "post", "patch"):
        monkeypatch.setattr(seed, f"api_{method}_json", recorder(method.upper()))
    return requests_made


def test_prompt_fixture_addresses_the_prompt_by_id(monkeypatch, tmp_path):
    requests_made = _record_requests(
        monkeypatch,
        lambda _method, _path: {"data": {"id": "ref/1", "versions": [{"id": "v"}]}},
    )

    fixture = seed.seed_prompt_fixture(
        args=_seed_args(),
        api_key="-".join(("not", "used")),
        run_id="run-1",
        output_dir=tmp_path,
        run_compare=True,
    )

    base = "/api/v1/projects/proj%20a/prompts"
    prompt = f"{base}/ref%2F1"
    assert requests_made == [
        ("POST", base),
        ("POST", f"{prompt}/versions"),
        ("PATCH", f"{prompt}/labels"),
        ("GET", prompt),
        ("GET", f"{prompt}/analytics"),
        ("POST", f"{prompt}/playground/run"),
        ("POST", f"{prompt}/playground/run"),
        ("GET", f"{prompt}/analytics"),
    ]
    assert fixture["prompt_id"] == "ref/1"
    assert fixture["prompt_name"] == "langfuse.e2e.run-1"


def test_prompt_fixture_refuses_a_create_response_without_id(monkeypatch, tmp_path):
    requests_made = _record_requests(monkeypatch, lambda _method, _path: {"data": {}})

    with pytest.raises(RuntimeError, match="no prompt id"):
        seed.seed_prompt_fixture(
            args=_seed_args(),
            api_key="-".join(("not", "used")),
            run_id="run-1",
            output_dir=tmp_path,
        )

    assert len(requests_made) == 1


def test_manifest_prompt_links_carry_the_id(monkeypatch, tmp_path):
    output = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "langfuse_core_e2e_seed.py",
            "--run-id",
            "run-1",
            "--project-id",
            "proj",
            "--scenario",
            "prompt-version-lineage",
            "--backend-url",
            "http://127.0.0.1:5001",
            "--output",
            str(output),
        ],
    )
    monkeypatch.setattr(seed, "ensure_api_key", lambda: "-".join(("not", "used")))
    monkeypatch.setattr(seed, "ensure_bearer_token", lambda _url: None)
    monkeypatch.setattr(seed, "run_phase", lambda *_args: {})
    _record_requests(monkeypatch, lambda _method, _path: {"data": {"id": "ref-1"}})

    assert seed.main() == 0

    manifest = json.loads(output.read_text(encoding="utf-8"))
    prompts = "http://127.0.0.1:5001/api/v1/projects/proj/prompts"
    assert manifest["frontend_urls"]["prompt"] == "http://localhost:3000/prompts/ref-1"
    assert "/playground?prompt=ref-1&" in manifest["frontend_urls"]["playground"]
    assert manifest["backend_urls"]["prompt"] == f"{prompts}/ref-1"
    assert manifest["backend_urls"]["prompt_analytics"] == f"{prompts}/ref-1/analytics"
    assert manifest["assertions"]["prompt_name"] == "langfuse.e2e.run-1"


def test_dataset_curation_and_access_fixtures_use_current_addresses(
    monkeypatch, tmp_path
):
    requests_made = _record_requests(
        monkeypatch,
        lambda method, path: (
            {"data": [{"id": "type-1"}]}
            if path.endswith("agent-types")
            else {"data": {"id": "new-1"}}
        ),
    )
    args = _seed_args()
    api_key = "-".join(("not", "used"))

    seed.add_dataset_version_lineage(
        args=args,
        api_key=api_key,
        dataset_id="ds",
        run_id="run-1",
        output_dir=tmp_path,
    )
    seed.add_trace_curation(
        args=args,
        api_key=api_key,
        dataset_id="ds",
        trace_id="trace-1",
        run_id="run-1",
        output_dir=tmp_path,
    )
    seed.seed_access_control_fixture(args=args, api_key=api_key, output_dir=tmp_path)

    v1 = "/api/v1/projects/proj%20a"
    assert ("POST", f"{v1}/datasets/ds/versions") in requests_made
    assert ("GET", f"{v1}/datasets/ds/versions") in requests_made
    assert (
        "POST",
        "/api/v1beta/projects/proj%20a/evaluation-datasets/ds/examples",
    ) in requests_made
    assert ("GET", "/api/v1/agent-types") in requests_made
    assert ("POST", f"{v1}/agents") in requests_made

    urls = seed.build_backend_urls(args, args.backend_url, None, "run-9", "ds")
    assert urls["dataset"] == f"{args.backend_url}{v1}/datasets/ds"
    assert urls["experiment_run_results"] == (
        f"{args.backend_url}{v1}/experiment-runs/run-9/results"
    )

    urls = seed.build_backend_urls(args, args.backend_url, "exp-3", "run-9", None)
    assert urls["experiment_runs"] == (
        f"{args.backend_url}{v1}/experiment-runs?experiment_id=exp-3&per_page=25"
    )


def test_run_reads_use_one_address_per_result():
    source = Path(seed.__file__).read_text(encoding="utf-8")
    assert "view=results" not in source
    assert "/experiment-runs/{experiment_id}/runs" not in source


def test_example_features_go_to_the_project_address(monkeypatch, tmp_path):
    sent: list[tuple[str, str, str, object]] = []
    monkeypatch.setattr(
        seed,
        "api_post_json",
        lambda base, key, path, payload: sent.append((base, key, path, payload)) or {},
    )
    args = SimpleNamespace(backend_url="http://localhost:5001", project_id="p 1")

    seed.add_auto_evaluator_artifacts(
        args=args, api_key="k", experiment_run_id="run_1", output_dir=tmp_path
    )

    assert sent == [
        (
            "http://localhost:5001",
            "k",
            "/api/v1/projects/p%201/example-scoring/run_1/features",
            {
                "feature_kind": "scenario_tokens",
                "features": {"scenario-root": {"tokens_in": 8, "tokens_out": 5}},
            },
        )
    ]


@pytest.mark.parametrize(
    "project_id,run_id", [("p", "."), ("p", ".."), ("..", "r"), ("a/b", "r"), ("", "r")]
)
def test_example_features_refuse_a_bad_id_before_sending(
    monkeypatch, tmp_path, project_id, run_id
):
    requests_made = _record_requests(monkeypatch, lambda _method, _path: {})

    with pytest.raises((ValueError, RuntimeError)):
        seed.add_auto_evaluator_artifacts(
            args=SimpleNamespace(
                backend_url="http://localhost:5001", project_id=project_id
            ),
            api_key="k",
            experiment_run_id=run_id,
            output_dir=tmp_path,
        )

    assert requests_made == []


def test_feedback_roundtrip_uses_the_project_score_addresses(monkeypatch, tmp_path):
    posts: list[tuple[str, object]] = []
    gets: list[str] = []

    def fake_post(base_url, api_key, path, payload):
        posts.append((path, payload))
        return {"data": {"score_ids": ["s1"]}}

    def fake_get(base_url, api_key, path):
        gets.append(path)
        return {"data": {"total": 1}}

    monkeypatch.setattr(seed, "api_post_json", fake_post)
    monkeypatch.setattr(seed, "api_get_json", fake_get)
    monkeypatch.setattr(seed, "write_json", lambda path, payload: None)
    args = SimpleNamespace(
        backend_url="http://localhost:5000", scenario="s", project_id=" a b "
    )

    score_ids, _ = seed.add_feedback_roundtrip(
        args=args, api_key="k", run_id="r1", trace_id="t&1", output_dir=tmp_path
    )

    assert score_ids == ["s1"]
    assert posts[1] == (
        "/api/v1/projects/a%20b/scores",
        {
            "trace_id": "t&1",
            "name": "helpfulness",
            "value": 0.91,
            "source": "human",
            "comment": "Feedback submitted for r1",
            "metadata": {"scenario": "s"},
        },
    )
    assert gets == ["/api/v1beta/projects/a%20b/scores?trace_id=t%261"]


@pytest.mark.parametrize("project_id", [None, "", "   ", ".", ".."])
def test_feedback_roundtrip_without_a_project_sends_nothing(
    monkeypatch, tmp_path, project_id
):
    sent: list[object] = []
    monkeypatch.setattr(seed, "api_post_json", lambda *a: sent.append(a))
    monkeypatch.setattr(seed, "api_get_json", lambda *a: sent.append(a))
    args = SimpleNamespace(
        backend_url="http://localhost:5000", scenario="s", project_id=project_id
    )

    with pytest.raises(RuntimeError, match="project id is required"):
        seed.add_feedback_roundtrip(
            args=args, api_key="k", run_id="r1", trace_id="t1", output_dir=tmp_path
        )
    assert sent == []
