#!/usr/bin/env python3
"""Seed deterministic Langfuse-core E2E data and emit a manifest.

This wrapper runs the guided optimize+observe demo non-interactively across
baseline -> optimize -> post phases, then records a consolidated manifest that
frontend Playwright tests can use for full-stack assertions.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests

from traigent.utils.secure_path import unlink_nofollow, write_text_nofollow
from traigent.utils.url_segments import quote_path_segment

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
GUIDED_RUNNER = SCRIPT_DIR / "guided_optimize_and_observe.py"


def _default_token_cache_path() -> Path:
    """Per-user cache file in a dedicated ``traigent/walkthrough`` directory.

    The demo creates that directory ``0700`` itself and validates only it, so a
    shared ``~/.cache/traigent`` (e.g. ``0775`` under ``umask 002``) does not
    prevent caching. Never a shared, predictable /tmp name.
    """
    cache_home = os.getenv("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return (
        Path(cache_home) / "traigent" / "walkthrough" / "langfuse_core_e2e_token.json"
    )


# Shared, predictable name used by earlier versions (mode 0644 by default).
LEGACY_TOKEN_CACHE_PATH = Path("/tmp/langfuse_core_e2e_token.json")

# None means the per-user default, resolved lazily (no Path.home() at import).
_env_cache = os.getenv("LANGFUSE_CORE_E2E_TOKEN_CACHE")
TOKEN_CACHE_PATH: Path | None = Path(_env_cache) if _env_cache else None


def _is_legacy_cache_path(path: Path) -> bool:
    """True when ``path`` names the legacy shared file (parent resolved, as macOS /tmp)."""
    try:
        candidate = path.expanduser()
        return (
            candidate.parent.resolve() / candidate.name
            == LEGACY_TOKEN_CACHE_PATH.parent.resolve() / LEGACY_TOKEN_CACHE_PATH.name
        )
    except (OSError, RuntimeError):
        return False


def _token_cache_path() -> Path:
    path = TOKEN_CACHE_PATH or _default_token_cache_path()
    if _is_legacy_cache_path(path):
        raise RuntimeError(
            f"LANGFUSE_CORE_E2E_TOKEN_CACHE={path} is the legacy shared token "
            "cache, which is deleted on load; choose a path in a private "
            "directory instead."
        )
    return path


ALLOWED_OUTPUT_ROOTS = (REPO_ROOT, Path("/tmp"))
ALLOWED_BACKEND_HOSTS = {"localhost", "127.0.0.1", "::1"}
ALLOWED_BACKEND_SUFFIXES = (".traigent.ai", ".traigent.dev")


def _resolve_allowed_path(path_value: str | Path) -> Path:
    resolved_path = Path(path_value).resolve()
    if any(
        resolved_path == root or root in resolved_path.parents
        for root in ALLOWED_OUTPUT_ROOTS
    ):
        return resolved_path
    raise RuntimeError(f"Path {resolved_path} must stay inside {REPO_ROOT} or /tmp")


def _validate_backend_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise RuntimeError(f"Invalid backend URL: {base_url}")

    allow_remote = os.getenv("TRAIGENT_ALLOW_UNSAFE_E2E_BACKEND_URL", "").lower() in {
        "1",
        "true",
        "yes",
    }
    if allow_remote:
        return base_url.rstrip("/")

    if hostname in ALLOWED_BACKEND_HOSTS or hostname.endswith(ALLOWED_BACKEND_SUFFIXES):
        return base_url.rstrip("/")

    raise RuntimeError(
        "Unsafe backend URL refused for langfuse-core E2E seeding. "
        "Use localhost / Traigent hosts or set TRAIGENT_ALLOW_UNSAFE_E2E_BACKEND_URL=true."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the guided optimize+observe demo and emit a single E2E manifest.",
    )
    parser.add_argument("--run-id", required=True, help="Stable run identifier.")
    parser.add_argument(
        "--scenario",
        choices=(
            "guided-optimize-observe",
            "access-control-isolation",
            "dataset-version-lineage",
            "experiment-auto-evaluators",
            "feedback-observability-roundtrip",
            "tool-calling-multistep-trace",
            "variant-compare",
            "trace-to-dataset-curation",
            "trace-session-user-browse",
            "trace-feedback-collaboration",
            "prompt-version-lineage",
            "playground-run-and-compare",
            "trace-to-prompt-lineage",
        ),
        default="guided-optimize-observe",
        help="Scenario to seed for the frontend Playwright suite.",
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "real"),
        default="mock",
        help="Execution mode for the guided demo.",
    )
    parser.add_argument(
        "--scale",
        default="tiny",
        help="Optimization scale preset passed to the guided demo.",
    )
    parser.add_argument(
        "--observability",
        choices=("backend", "memory", "auto"),
        default="backend",
        help="Observability delivery mode for the guided demo.",
    )
    parser.add_argument(
        "--frontend-url",
        default="http://localhost:3000",
        help="Frontend base URL stored in the manifest.",
    )
    parser.add_argument(
        "--backend-url",
        default=os.getenv("TRAIGENT_BACKEND_URL", "http://127.0.0.1:5001"),
        help="Backend base URL used for canonical verification.",
    )
    parser.add_argument(
        "--project-id",
        default=os.getenv("TRAIGENT_PROJECT_ID"),
        help="Project that owns every fixture and request (required; default: TRAIGENT_PROJECT_ID).",
    )
    parser.add_argument(
        "--baseline-runs",
        type=int,
        default=1,
        help="Number of observed baseline runs.",
    )
    parser.add_argument(
        "--post-runs",
        type=int,
        default=1,
        help="Number of observed post-optimization runs.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Where to write the manifest JSON.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Optional artifact root for phase summaries and backend snapshots.",
    )
    return parser.parse_args()


PROMPT_SCENARIOS = frozenset(
    {
        "prompt-version-lineage",
        "playground-run-and-compare",
        "trace-to-prompt-lineage",
    }
)


def phase_env(args: argparse.Namespace) -> dict[str, str]:
    """Environment for guided phases: every phase targets the resolved project."""
    env = os.environ.copy()
    project_id = (getattr(args, "project_id", None) or "").strip()
    if project_id:
        env["TRAIGENT_PROJECT_ID"] = project_id
    return env


def project_segment(args: argparse.Namespace) -> str:
    """The validated, quoted project id; refuses before any request without one."""
    project_id = (getattr(args, "project_id", None) or "").strip()
    if project_id in {"", ".", ".."} or "/" in project_id:
        raise RuntimeError(
            "A project id is required: pass --project-id or set TRAIGENT_PROJECT_ID"
        )
    return quote(project_id, safe="")


def project_api_path(args: argparse.Namespace, family: str, tail: str) -> str:
    """Project-scoped address ``/api/<family>/projects/<project>/<tail>``."""
    return f"/api/{family}/projects/{project_segment(args)}{tail}"


def _seg(value: str) -> str:
    return quote(value, safe="")


def prompts_api_path(args: argparse.Namespace) -> str:
    """Project-scoped prompts route; the project id travels in the path only."""
    return project_api_path(args, "v1", "/prompts")


def ensure_api_key() -> str:
    api_key = os.getenv("TRAIGENT_API_KEY")
    if api_key:
        return api_key
    raise RuntimeError("TRAIGENT_API_KEY must be set for langfuse core E2E seeding")


def _decode_jwt_expiration(token: str) -> int | None:
    try:
        _header, payload, _sig = token.split(".", 2)
        padded = payload + "=" * (-len(payload) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        exp = json.loads(decoded).get("exp")
        return int(exp) if exp is not None else None
    except Exception:
        return None


def _is_private_owned(info: os.stat_result, *, max_mode: int) -> bool:
    """True when ``info`` is owned by this user and has no group/other access
    beyond ``max_mode``'s complement (POSIX; always True where unsupported)."""
    if not hasattr(os, "geteuid"):
        return True
    return info.st_uid == os.geteuid() and not (info.st_mode & max_mode)


def _read_private_token_cache() -> bytes | None:
    """Read the cache only if it is a regular, owner-only file we own."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        cache_path = _token_cache_path()
    except (OSError, RuntimeError) as exc:  # no resolvable home directory
        print(f"Token cache unavailable: {exc}", file=sys.stderr)
        return None
    try:
        fd = os.open(cache_path, flags)
    except OSError:
        return None  # missing, or a symlink: not trusted
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not _is_private_owned(
            info, max_mode=0o077
        ):
            print(
                f"Ignoring token cache {cache_path}: not a private "
                "regular file owned by this user.",
                file=sys.stderr,
            )
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(fd)


def _remove_legacy_token_cache() -> None:
    """Delete the old shared ``/tmp`` token cache, which may hold a live bearer token.

    Removed only when it is a regular file (``lstat``, never a symlink) owned
    by this user, and without following a link at any level; anything else is
    left alone with a warning. Never raises.
    """
    # Resolve the parent only (e.g. macOS /tmp -> /private/tmp); the final
    # component is never resolved, so a symlinked cache file is still left alone.
    configured = LEGACY_TOKEN_CACHE_PATH
    real_parent = configured.parent.resolve()
    legacy = real_parent / configured.name
    try:
        info = legacy.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        print(f"Could not inspect legacy token cache {legacy}: {exc}", file=sys.stderr)
        return
    owned = not hasattr(os, "geteuid") or info.st_uid == os.geteuid()
    if not stat.S_ISREG(info.st_mode) or not owned:
        print(
            f"Legacy token cache {legacy} is not a regular file owned by you; "
            "left in place. Remove it manually if it is yours.",
            file=sys.stderr,
        )
        return
    try:
        unlink_nofollow(legacy, root=real_parent)
    except OSError as exc:
        print(f"Could not remove legacy token cache {legacy}: {exc}", file=sys.stderr)
        return
    print(
        f"Removed legacy token cache {legacy} (tokens are now cached per user).",
        file=sys.stderr,
    )


def _load_cached_bearer_token() -> str | None:
    try:
        _token_cache_path()
    except (OSError, RuntimeError) as exc:
        # Refused configuration (legacy path) or no resolvable home: do not
        # run the legacy cleanup, which would delete a configured cache.
        print(f"Token cache unavailable: {exc}", file=sys.stderr)
        return None
    _remove_legacy_token_cache()
    raw = _read_private_token_cache()
    if raw is None:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    token = payload.get("token")
    if not isinstance(token, str) or not token:
        return None

    expires_at = payload.get("expires_at")
    now = int(time.time())
    if isinstance(expires_at, int) and expires_at - now > 60:
        os.environ["TRAIGENT_JWT_TOKEN"] = token
        return token
    if isinstance(expires_at, float) and expires_at - now > 60:
        os.environ["TRAIGENT_JWT_TOKEN"] = token
        return token
    return None


def _store_cached_bearer_token(token: str) -> None:
    """Best-effort: an unusable cache warns and the in-memory token is used."""
    try:
        _write_token_cache(token)
    except (OSError, RuntimeError) as exc:
        print(f"Token cache not written: {exc}", file=sys.stderr)


def _write_token_cache(token: str) -> None:
    expires_at = _decode_jwt_expiration(token)
    cache_dir = _token_cache_path().parent
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = cache_dir.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise RuntimeError(
            f"Token cache directory is not a plain directory: {cache_dir}"
        )
    if not _is_private_owned(info, max_mode=0o022):
        raise RuntimeError(
            f"Token cache directory {cache_dir} must be owned by you and not "
            "group/world-writable; set LANGFUSE_CORE_E2E_TOKEN_CACHE to a file "
            "in a private directory."
        )
    # Owner-only file, written without following a symlink at the final name.
    # Pin the checked directory: resolve, require it to be the lstat'd inode,
    # and have the writer verify the root it opens is that same directory.
    real_dir = cache_dir.resolve()
    real_info = os.stat(real_dir)
    if (real_info.st_dev, real_info.st_ino) != (info.st_dev, info.st_ino):
        raise RuntimeError(
            f"Token cache directory changed while it was being checked: {cache_dir}"
        )
    write_text_nofollow(
        real_dir / _token_cache_path().name,
        json.dumps(
            {
                "token": token,
                "expires_at": expires_at,
                "cached_at": int(time.time()),
            },
            indent=2,
            sort_keys=True,
        ),
        overwrite=True,
        root=real_dir,
        mode=0o600,
        expected_root_id=(info.st_dev, info.st_ino),
    )


def ensure_bearer_token(base_url: str) -> str | None:
    token = os.getenv("TRAIGENT_JWT_TOKEN")
    if token:
        return token

    cached_token = _load_cached_bearer_token()
    if cached_token:
        return cached_token

    email = os.getenv("LANGFUSE_CORE_E2E_EMAIL")
    password = os.getenv("LANGFUSE_CORE_E2E_PASSWORD")
    if not email or not password:
        return None

    safe_base_url = _validate_backend_url(base_url)
    for attempt in range(4):
        response = requests.post(
            f"{safe_base_url}/api/v1/auth/login",
            headers={"Content-Type": "application/json"},
            json={"email": email, "password": password},
            timeout=30,
        )
        if response.status_code == 429:
            cached_token = _load_cached_bearer_token()
            if cached_token:
                return cached_token
            if attempt < 3:
                time.sleep(1.0 * (attempt + 1))
                continue
        response.raise_for_status()
        payload = response.json()
        token = payload.get("data", {}).get("access_token")
        if isinstance(token, str) and token:
            os.environ["TRAIGENT_JWT_TOKEN"] = token
            _store_cached_bearer_token(token)
            return token
        return None
    return None


def run_phase(
    args: argparse.Namespace, phase: str, artifacts_dir: Path
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(GUIDED_RUNNER),
        "--phase",
        phase,
        "--run-id",
        args.run_id,
        "--mode",
        args.mode,
        "--scale",
        args.scale,
        "--observability",
        args.observability,
        "--artifacts-dir",
        str(artifacts_dir),
        "--baseline-runs",
        str(args.baseline_runs),
        "--post-runs",
        str(args.post_runs),
        "--frontend-url",
        args.frontend_url,
    ]

    completed = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=phase_env(args),
    )

    phase_log = _resolve_allowed_path(artifacts_dir / args.run_id / f"{phase}.log")
    phase_log.parent.mkdir(parents=True, exist_ok=True)
    phase_log.write_text(
        "\n".join(
            [
                f"command: {' '.join(cmd)}",
                f"returncode: {completed.returncode}",
                "",
                "[stdout]",
                completed.stdout,
                "",
                "[stderr]",
                completed.stderr,
            ]
        ),
        encoding="utf-8",
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"guided phase {phase!r} failed with exit code {completed.returncode}. "
            f"See {phase_log}"
        )

    summary_path = artifacts_dir / args.run_id / f"{phase}_summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def extract_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        if "data" in payload and isinstance(payload["data"], (dict, list)):
            return payload["data"]
    return payload


def extract_items(payload: Any) -> list[Any]:
    data = extract_payload(payload)
    if isinstance(data, dict):
        for key in ("items", "configuration_runs", "experiment_runs", "benchmarks"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    if isinstance(data, list):
        return data
    return []


def api_request_json(
    base_url: str, api_key: str, method: str, path: str, payload: Any | None = None
) -> Any:
    url = f"{_validate_backend_url(base_url)}{path}"
    jwt_token = ensure_bearer_token(base_url)
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key,
        "X-Request-ID": f"langfuse-core-e2e-{method.lower()}-{path.rsplit('/', 1)[-1]}",
    }
    if jwt_token:
        headers["Authorization"] = f"Bearer {jwt_token}"
    response = requests.request(
        method.upper(),
        url,
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def api_get_json(base_url: str, api_key: str, path: str) -> Any:
    return api_request_json(base_url, api_key, "GET", path)


def api_post_json(base_url: str, api_key: str, path: str, payload: Any) -> Any:
    return api_request_json(base_url, api_key, "POST", path, payload)


def api_put_json(base_url: str, api_key: str, path: str, payload: Any) -> Any:
    return api_request_json(base_url, api_key, "PUT", path, payload)


def api_patch_json(base_url: str, api_key: str, path: str, payload: Any) -> Any:
    return api_request_json(base_url, api_key, "PATCH", path, payload)


def collect_configuration_run_ids(results_payload: Any) -> list[str]:
    ids: set[str] = set()

    def walk(value: Any, parent_key: str | None = None) -> None:
        if isinstance(value, dict):
            if parent_key in {"configuration_runs", "configurations"}:
                for item in value.values():
                    walk(item, parent_key)
            for key, nested in value.items():
                if key in {"configuration_run_id", "config_run_id"} and nested:
                    ids.add(str(nested))
                elif (
                    key == "id"
                    and parent_key in {"configuration_runs", "configurations"}
                    and nested
                ):
                    ids.add(str(nested))
                walk(nested, key)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    if item.get("configuration_run_id"):
                        ids.add(str(item["configuration_run_id"]))
                    elif item.get("id") and parent_key in {
                        "configuration_runs",
                        "configurations",
                    }:
                        ids.add(str(item["id"]))
                walk(item, parent_key)

    walk(results_payload)
    return sorted(ids)


def write_json(path: Path, payload: Any) -> None:
    safe_path = _resolve_allowed_path(path)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    safe_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def build_frontend_urls(
    frontend_url: str,
    experiment_id: str | None,
    experiment_run_id: str | None,
    dataset_id: str | None,
) -> dict[str, str]:
    urls = {
        "base": frontend_url,
        "datasets": f"{frontend_url.rstrip('/')}/datasets",
        "agents": f"{frontend_url.rstrip('/')}/agents",
        "experiments": f"{frontend_url.rstrip('/')}/experiments",
    }
    if experiment_id and experiment_run_id:
        urls["experiment"] = (
            f"{frontend_url.rstrip('/')}/experiments/view/{experiment_id}"
            f"?results_tab=overview&run_id={experiment_run_id}"
        )
    if dataset_id:
        urls["dataset"] = f"{frontend_url.rstrip('/')}/datasets/view/{dataset_id}"
        urls["legacy_dataset"] = (
            f"{frontend_url.rstrip('/')}/benchmarks/view/{dataset_id}"
        )
    return urls


def build_backend_urls(
    args: argparse.Namespace,
    backend_url: str,
    experiment_id: str | None,
    experiment_run_id: str | None,
    dataset_id: str | None,
) -> dict[str, str]:
    root = backend_url.rstrip("/")
    urls = {
        "base": backend_url,
    }
    if experiment_id:
        urls["experiment"] = (
            f"{root}{project_api_path(args, 'v1beta', f'/experiments/{experiment_id}')}"
        )
        urls["experiment_runs"] = (
            f"{root}{project_api_path(args, 'v1', f'/experiment-runs?experiment_id={_seg(experiment_id)}&per_page=25')}"
        )
    if experiment_run_id:
        urls["experiment_run_results"] = (
            f"{root}{project_api_path(args, 'v1', f'/experiment-runs/{_seg(experiment_run_id)}/results')}"
        )
    if dataset_id:
        urls["dataset"] = (
            f"{root}{project_api_path(args, 'v1', f'/datasets/{dataset_id}')}"
        )
        urls["dataset_examples"] = (
            f"{root}{project_api_path(args, 'v1', f'/datasets/{dataset_id}/examples')}"
        )
    return urls


def add_dataset_version_lineage(
    *,
    args: argparse.Namespace,
    api_key: str,
    dataset_id: str | None,
    run_id: str,
    output_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    if not dataset_id:
        return [], {"skipped": "dataset_id unavailable"}

    v1_label = f"{run_id}-v1"
    v2_label = f"{run_id}-v2"
    v1_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", f"/datasets/{dataset_id}/versions"),
        {"version_label": v1_label, "description": "Pre-mutation snapshot"},
    )
    api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", f"/datasets/{dataset_id}/examples"),
        {
            "input_text": f"What changed in {run_id}?",
            "expected_output": f"{run_id} version two",
            "metadata": {"scenario": args.scenario, "run_id": run_id},
        },
    )
    v2_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", f"/datasets/{dataset_id}/versions"),
        {"version_label": v2_label, "description": "Post-mutation snapshot"},
    )
    versions_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", f"/datasets/{dataset_id}/versions"),
    )

    write_json(output_dir / "dataset-versions.json", versions_payload)
    version_ids = [
        extract_payload(v1_payload).get("id"),
        extract_payload(v2_payload).get("id"),
    ]
    return [value for value in version_ids if value], {
        "versions_listed": len(extract_payload(versions_payload) or []),
        "version_labels": [v1_label, v2_label],
    }


def add_feedback_roundtrip(
    *,
    args: argparse.Namespace,
    api_key: str,
    run_id: str,
    trace_id: str,
    output_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    if not trace_id:
        return [], {"skipped": "trace_id unavailable"}

    project_segment(args)  # fail before any request when no project is given

    ingest_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1beta", "/observability/ingest"),
        {
            "traces": [
                {
                    "id": trace_id,
                    "name": "feedback-roundtrip",
                    "status": "completed",
                    "custom_trace_id": trace_id,
                    "metadata": {
                        "scenario": args.scenario,
                        "run_id": run_id,
                        "phase": "post",
                    },
                }
            ]
        },
    )
    scores_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", "/scores"),
        {
            "trace_id": trace_id,
            "name": "helpfulness",
            "value": 0.91,
            "source": "human",
            "comment": f"Feedback submitted for {run_id}",
            "metadata": {"scenario": args.scenario},
        },
    )
    listed_scores = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/scores?trace_id={quote(trace_id, safe='')}"
        ),
    )

    write_json(output_dir / "observability-ingest.json", ingest_payload)
    write_json(output_dir / "observability-scores.json", listed_scores)
    score_ids = extract_payload(scores_payload).get("score_ids") or []
    return [str(score_id) for score_id in score_ids], {
        "ingested_trace_id": trace_id,
        "listed_scores": extract_payload(listed_scores).get("total", 0),
    }


def add_trace_curation(
    *,
    args: argparse.Namespace,
    api_key: str,
    dataset_id: str | None,
    trace_id: str,
    run_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    if not dataset_id or not trace_id:
        return {"skipped": "dataset_id or trace_id unavailable"}

    curated_input = f"What should be curated for {run_id}?"
    curated_output = f"Curated output for {run_id}"
    curated_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1beta", f"/evaluation-datasets/{dataset_id}/examples"),
        {
            "source_trace_id": trace_id,
            "input_text": curated_input,
            "expected_output": curated_output,
        },
    )
    examples_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", f"/datasets/{dataset_id}/examples"),
    )

    write_json(output_dir / "curated-example.json", curated_payload)
    write_json(output_dir / "dataset-examples-after-curation.json", examples_payload)
    return {
        "curated_example_id": extract_payload(curated_payload).get("example_id"),
        "curated_input_text": curated_input,
        "curated_expected_output": curated_output,
        "example_count_after_curation": len(extract_items(examples_payload)),
    }


def add_auto_evaluator_artifacts(
    *,
    args: argparse.Namespace,
    api_key: str,
    experiment_run_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    features_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(
            args,
            "v1",
            "/example-scoring/"
            f"{quote_path_segment(experiment_run_id, field='experiment_run_id')}"
            "/features",
        ),
        {
            "feature_kind": "scenario_tokens",
            "features": {
                "scenario-root": {
                    "tokens_in": 8,
                    "tokens_out": 5,
                }
            },
        },
    )
    write_json(output_dir / "example-features.json", features_payload)
    return {
        "feature_upload_acknowledged": True,
        "feature_kind": "scenario_tokens",
    }


def seed_observability_fixture(
    *,
    args: argparse.Namespace,
    api_key: str,
    run_id: str,
    output_dir: Path,
    prompt_name: str | None = None,
    prompt_version: int | None = None,
) -> dict[str, Any]:
    trace_id = f"obs-trace:{run_id}"
    session_id = f"obs-session:{run_id}"
    user_id = f"obs-user:{run_id}"
    trace_name = f"langfuse-observability-{run_id}"
    tags = ["langfuse-core", "observability", run_id]

    prompt_reference = None
    if prompt_name:
        prompt_reference = {
            "name": prompt_name,
            "version": prompt_version,
            "variables": {"topic": run_id},
        }

    ingest_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1beta", "/observability/ingest"),
        {
            "traces": [
                {
                    "id": trace_id,
                    "name": trace_name,
                    "status": "completed",
                    "session_id": session_id,
                    "user_id": user_id,
                    "environment": "playground",
                    "release": "langfuse-e2e",
                    "tags": tags,
                    "metadata": {
                        "scenario": args.scenario,
                        "run_id": run_id,
                        "source": "sdk-seed",
                    },
                    "prompt_reference": prompt_reference,
                    "session": {
                        "id": session_id,
                        "user_id": user_id,
                        "environment": "playground",
                        "release": "langfuse-e2e",
                        "tags": tags,
                        "metadata": {"scenario": args.scenario, "run_id": run_id},
                    },
                    "observations": [
                        {
                            "id": f"{trace_id}:root",
                            "type": "span",
                            "name": "pipeline",
                            "status": "completed",
                            "latency_ms": 42,
                            "input_tokens": 4,
                            "output_tokens": 3,
                            "metadata": {"stage": "pipeline"},
                            "children": [
                                {
                                    "id": f"{trace_id}:generation",
                                    "type": "generation",
                                    "name": "answer",
                                    "status": "completed",
                                    "latency_ms": 37,
                                    "input_tokens": 12,
                                    "output_tokens": 18,
                                    "cost_usd": 0.0012,
                                    "model_name": "mock-model",
                                    "input_data": {
                                        "question": f"How did {run_id} perform?"
                                    },
                                    "output_data": {
                                        "answer": f"{run_id} completed successfully."
                                    },
                                    "metadata": {"scenario": args.scenario},
                                    "prompt_reference": prompt_reference,
                                }
                            ],
                        }
                    ],
                }
            ]
        },
    )
    trace_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/observability/traces/{quote(trace_id, safe='')}"
        ),
    )
    session_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/observability/sessions/{quote(session_id, safe='')}"
        ),
    )
    user_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/observability/users/{quote(user_id, safe='')}"
        ),
    )

    write_json(output_dir / "observability-fixture-ingest.json", ingest_payload)
    write_json(output_dir / "observability-fixture-trace.json", trace_payload)
    write_json(output_dir / "observability-fixture-session.json", session_payload)
    write_json(output_dir / "observability-fixture-user.json", user_payload)

    return {
        "trace_id": trace_id,
        "trace_name": trace_name,
        "session_id": session_id,
        "user_id": user_id,
        "tags": tags,
    }


def seed_tool_calling_multistep_trace_fixture(
    *,
    args: argparse.Namespace,
    api_key: str,
    run_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    trace_id = f"tool-trace:{run_id}"
    session_id = f"tool-session:{run_id}"
    user_id = f"tool-user:{run_id}"
    trace_name = f"langfuse-tool-calling-{run_id}"
    custom_trace_id = f"tool-calling:{run_id}"
    tool_names = ["crm_lookup", "shipping_eta_api"]
    tags = ["langfuse-core", "observability", "tool-calling", run_id]

    ingest_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1beta", "/observability/ingest"),
        {
            "traces": [
                {
                    "id": trace_id,
                    "name": trace_name,
                    "status": "completed",
                    "session_id": session_id,
                    "user_id": user_id,
                    "environment": "support",
                    "release": "langfuse-e2e",
                    "custom_trace_id": custom_trace_id,
                    "tags": tags,
                    "input_data": {
                        "ticket_id": f"TCK-{run_id[-6:].upper()}",
                        "question": "Where is the enterprise shipment and can we expedite it?",
                    },
                    "output_data": {
                        "answer": "The shipment is still on schedule for tomorrow morning and has already been escalated for enterprise handling."
                    },
                    "metadata": {
                        "scenario": args.scenario,
                        "run_id": run_id,
                        "workflow": "support-escalation",
                        "tool_decision_count": 2,
                        "tool_strategy": "sequential",
                        "traigent_active_config": {
                            "model": "gpt-5.4-mini",
                            "tool_choice": "auto",
                            "tools": tool_names,
                        },
                    },
                    "session": {
                        "id": session_id,
                        "user_id": user_id,
                        "environment": "support",
                        "release": "langfuse-e2e",
                        "tags": tags,
                        "metadata": {
                            "scenario": args.scenario,
                            "run_id": run_id,
                            "channel": "enterprise-support",
                        },
                    },
                    "observations": [
                        {
                            "id": f"{trace_id}:root",
                            "type": "span",
                            "name": "agent-orchestrator",
                            "status": "completed",
                            "latency_ms": 290,
                            "input_tokens": 10,
                            "output_tokens": 4,
                            "metadata": {"stage": "orchestration"},
                            "children": [
                                {
                                    "id": f"{trace_id}:plan",
                                    "type": "generation",
                                    "name": "plan-next-actions",
                                    "status": "completed",
                                    "latency_ms": 91,
                                    "input_tokens": 22,
                                    "output_tokens": 18,
                                    "model_name": "gpt-5.4-mini",
                                    "input_data": {
                                        "question": "Where is the enterprise shipment and can we expedite it?"
                                    },
                                    "output_data": {
                                        "plan": [
                                            "Look up the customer tier and shipment id.",
                                            "Fetch the latest ETA from the shipping provider.",
                                            "Compose the final answer for the operator.",
                                        ]
                                    },
                                    "metadata": {"phase": "planning"},
                                },
                                {
                                    "id": f"{trace_id}:crm",
                                    "type": "tool_call",
                                    "name": "lookup-account-context",
                                    "status": "completed",
                                    "latency_ms": 63,
                                    "input_tokens": 6,
                                    "output_tokens": 12,
                                    "tool_name": "crm_lookup",
                                    "input_data": {"customer_id": "acct-enterprise-42"},
                                    "output_data": {
                                        "account_tier": "enterprise",
                                        "shipment_id": "ship-4458",
                                    },
                                    "metadata": {"provider": "salesforce"},
                                    "children": [
                                        {
                                            "id": f"{trace_id}:crm:event",
                                            "type": "event",
                                            "name": "crm-lookup.result",
                                            "status": "completed",
                                            "latency_ms": 0,
                                            "output_data": {
                                                "matched_records": 1,
                                                "escalation_policy": "priority-routing",
                                            },
                                            "metadata": {"matched_records": 1},
                                        }
                                    ],
                                },
                                {
                                    "id": f"{trace_id}:shipping",
                                    "type": "tool_call",
                                    "name": "fetch-shipment-timeline",
                                    "status": "completed",
                                    "latency_ms": 77,
                                    "input_tokens": 8,
                                    "output_tokens": 10,
                                    "tool_name": "shipping_eta_api",
                                    "input_data": {"shipment_id": "ship-4458"},
                                    "output_data": {
                                        "eta": "2026-04-05T09:30:00Z",
                                        "latest_checkpoint": "Arrived at regional hub",
                                    },
                                    "metadata": {"provider": "carrier-api"},
                                    "children": [
                                        {
                                            "id": f"{trace_id}:shipping:event",
                                            "type": "event",
                                            "name": "shipping-eta.result",
                                            "status": "completed",
                                            "latency_ms": 0,
                                            "output_data": {
                                                "checkpoint_count": 4,
                                                "expedite_available": False,
                                            },
                                            "metadata": {"checkpoint_count": 4},
                                        }
                                    ],
                                },
                                {
                                    "id": f"{trace_id}:respond",
                                    "type": "generation",
                                    "name": "compose-final-answer",
                                    "status": "completed",
                                    "latency_ms": 84,
                                    "input_tokens": 16,
                                    "output_tokens": 28,
                                    "model_name": "gpt-5.4-mini",
                                    "output_data": {
                                        "answer": "The shipment is still on schedule for tomorrow morning and has already been escalated for enterprise handling."
                                    },
                                    "metadata": {"phase": "response"},
                                },
                            ],
                        }
                    ],
                }
            ]
        },
    )
    trace_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/observability/traces/{quote(trace_id, safe='')}"
        ),
    )
    observations_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args,
            "v1beta",
            f"/observability/traces/{quote(trace_id, safe='')}/observations",
        ),
    )
    session_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/observability/sessions/{quote(session_id, safe='')}"
        ),
    )
    user_payload = api_get_json(
        args.backend_url,
        api_key,
        project_api_path(
            args, "v1beta", f"/observability/users/{quote(user_id, safe='')}"
        ),
    )

    write_json(output_dir / "tool-calling-multistep-ingest.json", ingest_payload)
    write_json(output_dir / "tool-calling-multistep-trace.json", trace_payload)
    write_json(
        output_dir / "tool-calling-multistep-observations.json", observations_payload
    )
    write_json(output_dir / "tool-calling-multistep-session.json", session_payload)
    write_json(output_dir / "tool-calling-multistep-user.json", user_payload)

    return {
        "trace_id": trace_id,
        "trace_name": trace_name,
        "session_id": session_id,
        "user_id": user_id,
        "tags": tags,
        "tool_names": tool_names,
        "observation_count": 7,
        "custom_trace_id": custom_trace_id,
    }


def seed_prompt_fixture(
    *,
    args: argparse.Namespace,
    api_key: str,
    run_id: str,
    output_dir: Path,
    run_compare: bool = False,
) -> dict[str, Any]:
    prompt_name = (
        f"langfuse.e2e.{run_id.replace(':', '-').replace('_', '-').replace('/', '-')}"
    )
    prompts_path = prompts_api_path(args)

    create_payload = api_post_json(
        args.backend_url,
        api_key,
        prompts_path,
        {
            "name": prompt_name,
            "prompt_type": "text",
            "prompt_text": "Hello {{name}} from version one",
            "description": f"Langfuse E2E prompt fixture for {run_id}",
            "labels": ["production"],
            "tags": ["langfuse-core", run_id],
            "config": {"model": "mock-model", "provider": "mock"},
            "commit_message": "Seed v1",
        },
    )
    prompt_id = _first_value(create_payload, "id")
    if not prompt_id:
        raise RuntimeError("Prompt create response has no prompt id")
    prompt_path = f"{prompts_path}/{_seg(prompt_id)}"
    version_payload = api_post_json(
        args.backend_url,
        api_key,
        f"{prompt_path}/versions",
        {
            "prompt_text": "Hi {{name}} from version two",
            "config": {"model": "mock-model", "provider": "mock"},
            "commit_message": "Seed v2",
            "labels": ["candidate"],
        },
    )
    labels_payload = api_patch_json(
        args.backend_url,
        api_key,
        f"{prompt_path}/labels",
        {"labels": {"latest": 2, "production": 2}},
    )
    prompt_detail = api_get_json(args.backend_url, api_key, prompt_path)

    analytics_payload = api_get_json(
        args.backend_url,
        api_key,
        f"{prompt_path}/analytics",
    )

    compare_trace_ids: list[str] = []
    compare_run_payloads: list[Any] = []
    if run_compare:
        for version in (1, 2):
            run_payload = api_post_json(
                args.backend_url,
                api_key,
                f"{prompt_path}/playground/run",
                {
                    "version": version,
                    "variables": {"name": "Langfuse"},
                    "provider": "mock",
                    "model": "mock-model",
                    "dry_run": False,
                },
            )
            compare_run_payloads.append(run_payload)
            trace_id = extract_payload(run_payload).get("trace_id")
            if trace_id:
                compare_trace_ids.append(str(trace_id))

        analytics_payload = api_get_json(
            args.backend_url,
            api_key,
            f"{prompt_path}/analytics",
        )

    write_json(output_dir / "prompt-create.json", create_payload)
    write_json(output_dir / "prompt-version.json", version_payload)
    write_json(output_dir / "prompt-labels.json", labels_payload)
    write_json(output_dir / "prompt-detail.json", prompt_detail)
    write_json(output_dir / "prompt-analytics.json", analytics_payload)
    if compare_run_payloads:
        write_json(output_dir / "prompt-playground-runs.json", compare_run_payloads)

    return {
        "prompt_name": prompt_name,
        "prompt_id": prompt_id,
        "prompt_version_ids": [
            extract_payload(create_payload).get("versions", [{}])[0].get("id"),
            extract_payload(version_payload).get("versions", [{}])[0].get("id"),
        ],
        "compare_trace_ids": compare_trace_ids,
        "prompt_labels": extract_payload(labels_payload).get("labels", {}),
    }


def _first_value(payload: Any, *keys: str) -> str | None:
    data = extract_payload(payload)
    if not isinstance(data, dict):
        return None
    for key in keys:
        value = data.get(key)
        if value:
            return str(value)
    return None


def seed_access_control_fixture(
    *,
    args: argparse.Namespace,
    api_key: str,
    output_dir: Path,
) -> dict[str, Any]:
    agent_types_payload = api_get_json(args.backend_url, api_key, "/api/v1/agent-types")
    write_json(output_dir / "access-control-agent-types.json", agent_types_payload)

    agent_types = extract_items(agent_types_payload)
    agent_type_id = None
    for item in agent_types:
        if isinstance(item, dict):
            candidate = item.get("id") or item.get("value") or item.get("label")
            if candidate:
                agent_type_id = str(candidate)
                break
    if not agent_type_id:
        raise RuntimeError(
            "Unable to resolve an agent type for access-control-isolation"
        )

    agent_name = f"Access Control Agent {args.run_id}"
    agent_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", "/agents"),
        {
            "name": agent_name,
            "agent_type_id": agent_type_id,
            "prompt_template": "You are a deterministic access-control test agent.",
        },
    )
    write_json(output_dir / "access-control-agent.json", agent_payload)
    agent_id = _first_value(agent_payload, "agent_id", "id")
    if not agent_id:
        raise RuntimeError(
            "Unable to resolve created agent_id for access-control-isolation"
        )

    dataset_name = f"Access Control Dataset {args.run_id}"
    dataset_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", "/datasets"),
        {
            "name": dataset_name,
            "label": dataset_name,
            "type": "input-output",
            "use_case": "question-answering",
            "agent_type_id": agent_type_id,
            "description": "Dataset owned by the primary user for access control isolation.",
        },
    )
    write_json(output_dir / "access-control-dataset.json", dataset_payload)
    dataset_id = _first_value(dataset_payload, "dataset_id", "benchmark_id", "id")
    if not dataset_id:
        raise RuntimeError(
            "Unable to resolve created dataset_id for access-control-isolation"
        )

    dataset_example_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1", f"/datasets/{dataset_id}/examples"),
        {
            "input_text": f"What is protected in run {args.run_id}?",
            "expected_output": "Owned datasets and experiments stay private.",
            "metadata": {"scenario": args.scenario, "run_id": args.run_id},
        },
    )
    write_json(
        output_dir / "access-control-dataset-example.json", dataset_example_payload
    )

    experiment_name = f"Access Control Experiment {args.run_id}"
    experiment_payload = api_post_json(
        args.backend_url,
        api_key,
        project_api_path(args, "v1beta", "/experiments"),
        {
            "name": experiment_name,
            "description": "Experiment owned by the primary user for access control isolation.",
            "status": "NOT_STARTED",
            "dataset_id": dataset_id,
            "agent_id": agent_id,
            "measures": [{"measure_id": "faithfulness"}],
            "configurations": {"model": "gpt-5.2"},
        },
    )
    write_json(output_dir / "access-control-experiment.json", experiment_payload)
    experiment_id = _first_value(experiment_payload, "experiment_id", "id")
    if not experiment_id:
        raise RuntimeError(
            "Unable to resolve created experiment_id for access-control-isolation"
        )

    return {
        "agent_id": agent_id,
        "agent_name": agent_name,
        "agent_type_id": agent_type_id,
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
    }


def main() -> int:
    args = parse_args()
    if args.scenario in PROMPT_SCENARIOS:
        prompts_api_path(args)  # fail before any phase runs
    project_segment(args)  # fail before any request when no project is given
    args.backend_url = _validate_backend_url(args.backend_url)
    output_path = _resolve_allowed_path(args.output)
    artifacts_dir = (
        _resolve_allowed_path(args.artifacts_dir)
        if args.artifacts_dir
        else _resolve_allowed_path(output_path.parent / "guided-artifacts")
    )
    api_key = ensure_api_key()
    ensure_bearer_token(args.backend_url)

    if args.scenario == "access-control-isolation":
        access_fixture = seed_access_control_fixture(
            args=args,
            api_key=api_key,
            output_dir=output_path.parent,
        )

        dataset_id = access_fixture["dataset_id"]
        dataset_name = access_fixture["dataset_name"]
        experiment_id = access_fixture["experiment_id"]
        agent_id = access_fixture["agent_id"]
        agent_name = access_fixture["agent_name"]
        scenario_id = f"T-E2E-{args.scenario}"

        frontend_urls = build_frontend_urls(
            args.frontend_url, experiment_id, None, dataset_id
        )
        backend_urls = build_backend_urls(
            args, args.backend_url, experiment_id, None, dataset_id
        )

        manifest = {
            "scenario_id": scenario_id,
            "scenario_type": args.scenario,
            "scenario": "langfuse-core",
            "run_id": args.run_id,
            "mode": args.mode,
            "scale": args.scale,
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "agent_id": agent_id,
            "agent_name": agent_name,
            "experiment_id": experiment_id,
            "experiment_run_id": None,
            "configuration_run_ids": [],
            "trace_ids": [],
            "baseline_trace_ids": [],
            "post_trace_ids": [],
            "score_ids": [],
            "feedback_ids": [],
            "session_ids": [],
            "user_ids": [],
            "tag_values": [],
            "prompt_version_ids": [],
            "best_config": None,
            "best_metrics": None,
            "frontend_urls": frontend_urls,
            "backend_urls": backend_urls,
            "assertions": {
                "protected_dataset_id": dataset_id,
                "protected_experiment_id": experiment_id,
                "protected_agent_id": agent_id,
            },
        }
        write_json(output_path, manifest)
        return 0

    baseline_summary = run_phase(args, "baseline", artifacts_dir)
    optimize_summary = run_phase(args, "optimize", artifacts_dir)
    post_summary = run_phase(args, "post", artifacts_dir)

    experiment_id = (
        post_summary.get("experiment_id")
        or optimize_summary.get("experiment_id")
        or baseline_summary.get("experiment_id")
    )
    experiment_run_id = (
        post_summary.get("experiment_run_id")
        or optimize_summary.get("experiment_run_id")
        or baseline_summary.get("experiment_run_id")
    )

    experiment_optional_scenarios = {
        "tool-calling-multistep-trace",
        "trace-session-user-browse",
        "trace-feedback-collaboration",
        "prompt-version-lineage",
        "playground-run-and-compare",
        "trace-to-prompt-lineage",
    }
    requires_experiment_linkage = args.scenario not in experiment_optional_scenarios

    if requires_experiment_linkage and (not experiment_id or not experiment_run_id):
        raise RuntimeError(
            "Unable to resolve experiment_id / experiment_run_id from guided summaries"
        )

    experiment_payload: dict[str, Any] | None = None
    run_results_payload: dict[str, Any] | None = None
    runs_payload: dict[str, Any] | None = None
    if experiment_id:
        experiment_payload = api_get_json(
            args.backend_url,
            api_key,
            project_api_path(args, "v1beta", f"/experiments/{experiment_id}"),
        )
        write_json(output_path.parent / "backend-experiment.json", experiment_payload)
    if experiment_id and experiment_run_id:
        run_results_payload = api_get_json(
            args.backend_url,
            api_key,
            project_api_path(
                args, "v1", f"/experiment-runs/{_seg(experiment_run_id)}/results"
            ),
        )
        runs_payload = api_get_json(
            args.backend_url,
            api_key,
            project_api_path(
                args,
                "v1",
                f"/experiment-runs?experiment_id={_seg(experiment_id)}&per_page=25",
            ),
        )
        write_json(output_path.parent / "backend-run-results.json", run_results_payload)
        write_json(output_path.parent / "backend-runs.json", runs_payload)

    experiment = (
        extract_payload(experiment_payload) if experiment_payload is not None else {}
    )
    configuration_run_ids = (
        collect_configuration_run_ids(run_results_payload)
        if run_results_payload is not None
        else []
    )

    dataset_id = None
    agent_id = None
    agent_name = None
    dataset_name = None
    if isinstance(experiment, dict):
        dataset_id = (
            experiment.get("dataset_id")
            or experiment.get("eval_dataset_id")
            or experiment.get("evaluation_set_id")
            or experiment.get("benchmark_id")
        )
        agent_id = experiment.get("agent_id")
        agent_name = experiment.get("agent_name") or experiment.get("agent", {}).get(
            "name"
        )
        dataset_name = (
            experiment.get("dataset_name")
            or experiment.get("dataset", {}).get("name")
            or experiment.get("eval_dataset", {}).get("name")
        )

    scenario_id = f"T-E2E-{args.scenario}"
    trace_ids = [
        f"guided-trace:{args.run_id}:baseline",
        f"guided-trace:{args.run_id}:optimize",
        f"guided-trace:{args.run_id}:post",
    ]
    session_ids = [
        f"guided-session:{args.run_id}:baseline",
        f"guided-session:{args.run_id}:optimize",
        f"guided-session:{args.run_id}:post",
    ]
    tag_values = sorted(
        {
            tag
            for summary in (baseline_summary, optimize_summary, post_summary)
            for tag in summary.get("tags", [])
        }
    )

    dataset_version_ids: list[str] = []
    score_ids: list[str] = []
    feedback_ids: list[str] = []
    prompt_version_ids: list[str] = []
    prompt_fixture: dict[str, Any] | None = None
    observability_fixture: dict[str, Any] | None = None
    assertions: dict[str, Any] = {}

    if args.scenario == "dataset-version-lineage":
        dataset_version_ids, assertions = add_dataset_version_lineage(
            args=args,
            api_key=api_key,
            dataset_id=dataset_id,
            run_id=args.run_id,
            output_dir=output_path.parent,
        )
    elif args.scenario == "feedback-observability-roundtrip":
        score_ids, assertions = add_feedback_roundtrip(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            trace_id=trace_ids[-1],
            output_dir=output_path.parent,
        )
        feedback_ids = list(score_ids)
    elif args.scenario == "trace-to-dataset-curation":
        assertions = add_trace_curation(
            args=args,
            api_key=api_key,
            dataset_id=dataset_id,
            trace_id=trace_ids[-1],
            run_id=args.run_id,
            output_dir=output_path.parent,
        )
    elif args.scenario == "experiment-auto-evaluators":
        assertions = add_auto_evaluator_artifacts(
            args=args,
            api_key=api_key,
            experiment_run_id=experiment_run_id,
            output_dir=output_path.parent,
        )
    elif args.scenario == "variant-compare":
        assertions = {
            "configuration_run_count": len(configuration_run_ids),
            "best_config_present": bool(
                post_summary.get("best_config") or optimize_summary.get("best_config")
            ),
        }
    elif args.scenario == "trace-session-user-browse":
        observability_fixture = seed_observability_fixture(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            output_dir=output_path.parent,
        )
        assertions = {
            "browse_trace_id": observability_fixture["trace_id"],
            "browse_session_id": observability_fixture["session_id"],
            "browse_user_id": observability_fixture["user_id"],
        }
    elif args.scenario == "trace-feedback-collaboration":
        observability_fixture = seed_observability_fixture(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            output_dir=output_path.parent,
        )
        assertions = {
            "collaboration_trace_id": observability_fixture["trace_id"],
            "collaboration_session_id": observability_fixture["session_id"],
            "collaboration_user_id": observability_fixture["user_id"],
        }
    elif args.scenario == "tool-calling-multistep-trace":
        observability_fixture = seed_tool_calling_multistep_trace_fixture(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            output_dir=output_path.parent,
        )
        assertions = {
            "multistep_trace_id": observability_fixture["trace_id"],
            "multistep_trace_name": observability_fixture["trace_name"],
            "multistep_session_id": observability_fixture["session_id"],
            "multistep_user_id": observability_fixture["user_id"],
            "multistep_tool_names": observability_fixture["tool_names"],
            "multistep_observation_count": observability_fixture["observation_count"],
            "multistep_custom_trace_id": observability_fixture["custom_trace_id"],
        }
    elif args.scenario == "prompt-version-lineage":
        prompt_fixture = seed_prompt_fixture(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            output_dir=output_path.parent,
            run_compare=False,
        )
        prompt_version_ids = [
            value for value in prompt_fixture.get("prompt_version_ids", []) if value
        ]
        assertions = {
            "prompt_name": prompt_fixture["prompt_name"],
            "prompt_labels": prompt_fixture["prompt_labels"],
        }
    elif args.scenario == "playground-run-and-compare":
        prompt_fixture = seed_prompt_fixture(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            output_dir=output_path.parent,
            run_compare=True,
        )
        prompt_version_ids = [
            value for value in prompt_fixture.get("prompt_version_ids", []) if value
        ]
        assertions = {
            "prompt_name": prompt_fixture["prompt_name"],
            "compare_trace_ids": prompt_fixture["compare_trace_ids"],
        }
    elif args.scenario == "trace-to-prompt-lineage":
        prompt_fixture = seed_prompt_fixture(
            args=args,
            api_key=api_key,
            run_id=args.run_id,
            output_dir=output_path.parent,
            run_compare=True,
        )
        prompt_version_ids = [
            value for value in prompt_fixture.get("prompt_version_ids", []) if value
        ]
        compare_trace_ids = [
            value for value in prompt_fixture.get("compare_trace_ids", []) if value
        ]
        trace_for_prompt = compare_trace_ids[-1] if compare_trace_ids else None
        if trace_for_prompt:
            observations_payload = api_get_json(
                args.backend_url,
                api_key,
                project_api_path(
                    args,
                    "v1beta",
                    f"/observability/traces/{quote(trace_for_prompt, safe='')}/observations",
                ),
            )
            write_json(
                output_path.parent / "trace-to-prompt-observations.json",
                observations_payload,
            )
        assertions = {
            "prompt_name": prompt_fixture["prompt_name"],
            "prompt_trace_id": trace_for_prompt,
        }
    elif args.scenario == "access-control-isolation":
        assertions = {
            "protected_dataset_id": dataset_id,
            "protected_experiment_id": experiment_id,
        }
    else:
        assertions = {"guided_flow": True}

    frontend_urls = build_frontend_urls(
        args.frontend_url, experiment_id, experiment_run_id, dataset_id
    )
    backend_urls = build_backend_urls(
        args, args.backend_url, experiment_id, experiment_run_id, dataset_id
    )

    if observability_fixture:
        trace_id = observability_fixture["trace_id"]
        session_id = observability_fixture["session_id"]
        user_id = observability_fixture["user_id"]
        trace_ids.append(trace_id)
        session_ids.append(session_id)
        frontend_urls.update(
            {
                "observability": f"{args.frontend_url.rstrip('/')}/observability",
                "trace": f"{args.frontend_url.rstrip('/')}/observability/traces/{quote(trace_id, safe='')}",
                "session": f"{args.frontend_url.rstrip('/')}/observability/sessions/{quote(session_id, safe='')}",
                "user": f"{args.frontend_url.rstrip('/')}/observability/users/{quote(user_id, safe='')}",
            }
        )
        backend_urls.update(
            {
                "trace": f"{args.backend_url.rstrip('/')}{project_api_path(args, 'v1beta', '/observability/traces/' + _seg(trace_id))}",
                "session": f"{args.backend_url.rstrip('/')}{project_api_path(args, 'v1beta', '/observability/sessions/' + _seg(session_id))}",
                "user": f"{args.backend_url.rstrip('/')}{project_api_path(args, 'v1beta', '/observability/users/' + _seg(user_id))}",
            }
        )
        tag_values = sorted(
            set(tag_values + list(observability_fixture.get("tags", [])))
        )

    if prompt_fixture:
        encoded_prompt_id = _seg(prompt_fixture["prompt_id"])
        prompts_path = prompts_api_path(args)
        compare_trace_ids = [
            value for value in prompt_fixture.get("compare_trace_ids", []) if value
        ]
        trace_ids.extend(compare_trace_ids)
        prompt_version_ids = [
            value for value in prompt_fixture.get("prompt_version_ids", []) if value
        ]
        frontend_urls.update(
            {
                "prompts": f"{args.frontend_url.rstrip('/')}/prompts",
                "prompt": f"{args.frontend_url.rstrip('/')}/prompts/{encoded_prompt_id}",
                "playground": f"{args.frontend_url.rstrip('/')}/playground?prompt={encoded_prompt_id}&playground=1&lhs=1&rhs=2",
            }
        )
        backend_urls.update(
            {
                "prompt": f"{args.backend_url.rstrip('/')}{prompts_path}/{encoded_prompt_id}",
                "prompt_analytics": f"{args.backend_url.rstrip('/')}{prompts_path}/{encoded_prompt_id}/analytics",
            }
        )
        if compare_trace_ids:
            assertions.setdefault("prompt_trace_id", compare_trace_ids[-1])
            frontend_urls["prompt_trace"] = (
                f"{args.frontend_url.rstrip('/')}/observability/traces/{quote(compare_trace_ids[-1], safe='')}"
            )
            backend_urls["prompt_trace"] = (
                f"{args.backend_url.rstrip('/')}{project_api_path(args, 'v1beta', '/observability/traces/' + _seg(compare_trace_ids[-1]))}"
            )

    user_ids = {"guided-demo-user"}
    if observability_fixture:
        user_ids.add(observability_fixture["user_id"])

    manifest = {
        "scenario_id": scenario_id,
        "scenario_type": args.scenario,
        "scenario": args.scenario,
        "run_id": args.run_id,
        "mode": args.mode,
        "scale": args.scale,
        "dataset_id": dataset_id,
        "dataset_version_ids": dataset_version_ids,
        "dataset_name": dataset_name,
        "agent_id": agent_id,
        "agent_name": agent_name,
        "experiment_id": experiment_id,
        "experiment_run_id": experiment_run_id,
        "configuration_run_ids": configuration_run_ids,
        "trace_ids": trace_ids,
        "baseline_trace_ids": [f"guided-trace:{args.run_id}:baseline"],
        "post_trace_ids": [f"guided-trace:{args.run_id}:post"],
        "score_ids": score_ids,
        "feedback_ids": feedback_ids,
        "session_ids": session_ids,
        "user_ids": sorted(user_ids),
        "tag_values": tag_values,
        "prompt_version_ids": prompt_version_ids,
        "best_config": post_summary.get("best_config")
        or optimize_summary.get("best_config"),
        "best_metrics": post_summary.get("best_metrics")
        or optimize_summary.get("best_metrics"),
        "frontend_urls": frontend_urls,
        "backend_urls": backend_urls,
        "assertions": assertions,
        "phase_summaries": {
            "baseline": baseline_summary,
            "optimize": optimize_summary,
            "post": post_summary,
        },
        "backend_snapshots": {
            "experiment": str(
                (output_path.parent / "backend-experiment.json").resolve()
            ),
            "run_results": str(
                (output_path.parent / "backend-run-results.json").resolve()
            ),
            "runs": str((output_path.parent / "backend-runs.json").resolve()),
        },
    }

    write_json(output_path, manifest)
    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
