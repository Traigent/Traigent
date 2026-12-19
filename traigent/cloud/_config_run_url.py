"""Project-scoped URL builder for configuration-run writes."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from traigent.config.project import read_optional_project_env


def build_config_run_url(
    client: Any, api_base: str, config_run_ref: str, tail: str
) -> str | None:
    """Return ``<api_base>/projects/{project}/configuration-runs/{ref}/{tail}``.

    The project is the client's configured project (``project_id`` or the project
    environment variable). Without one there is no URL (``None``), so the write
    fails closed instead of falling back to an unscoped path.
    """
    configured = getattr(client, "project_id", None)
    project = (
        configured if isinstance(configured, str) else read_optional_project_env()
    ) or ""
    project = project.strip()
    if not project or not str(config_run_ref).strip():
        return None
    return (
        f"{api_base.rstrip('/')}/projects/{quote(project, safe='')}"
        f"/configuration-runs/{quote(str(config_run_ref), safe='')}/{tail}"
    )
