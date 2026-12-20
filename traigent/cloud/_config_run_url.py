"""Project-scoped target of a configuration-run write (one PATCH address)."""

from __future__ import annotations

from typing import Any, NamedTuple
from urllib.parse import quote

from traigent.config.project import PROJECT_HEADER, read_optional_project_env


class ConfigRunTarget(NamedTuple):
    """``url`` of one configuration run and the ``project`` it names."""

    url: str
    project: str

    def bind(self, headers: dict[str, str]) -> None:
        """Make ``X-Project-Id`` in ``headers`` exactly the project of the URL."""
        for name in [n for n in headers if n.lower() == PROJECT_HEADER.lower()]:
            del headers[name]
        headers[PROJECT_HEADER] = self.project


def build_config_run_url(
    client: Any, api_base: str, config_run_ref: str
) -> ConfigRunTarget | None:
    """Return the target ``<api_base>/projects/{project}/configuration-runs/{ref}``.

    The project and the run reference are both trimmed. The project is the
    client's own ``project_id``, or the project environment variable when the
    client has none. An empty or blank explicit id
    never falls back to the environment: it is rejected. Without a project, or
    with a blank run reference, there is no target (``None``), so the write sends
    nothing instead of falling back to an unscoped path.
    """
    explicit = getattr(client, "project_id", None)
    if isinstance(explicit, str):
        project = explicit.strip()
    elif explicit is None:
        project = (read_optional_project_env() or "").strip()
    else:
        project = ""
    run_ref = str(config_run_ref).strip()
    if not project or not run_ref:
        return None
    url = (
        f"{api_base.rstrip('/')}/projects/{quote(project, safe='')}"
        f"/configuration-runs/{quote(run_ref, safe='')}"
    )
    return ConfigRunTarget(url, project)
