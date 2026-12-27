"""Read which execution snapshots belong to a run.

Only the run reference is sent; snapshots stay in your storage. The answer is
checked strictly, and every failure is fixed text: no response body, URL or
credential is repeated.
"""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from traigent.config.project import read_optional_project_env
from traigent.snapshot.completeness import REASON_CODES
from traigent.snapshot.manifest import is_valid_digest
from traigent.utils.env_config import is_backend_offline

__all__ = ["RunLookupError", "fetch_run_snapshot_links", "parse_run_snapshot_links"]

_RUN_REF_RE = re.compile(r"experiment_run_[0-9a-f]{32}")
# The contract's bounds for ``recorded_at``.
_RECORDED_AT_RE = re.compile(
    r"[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])"
    r"T([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]{1,9})?"
    r"(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
)
_LINK_KEYS = frozenset({"phase", "snapshot_id", "status", "reasons", "recorded_at"})
_NOT_VALID = "the backend's answer was not a valid list of snapshot links"
_PASS_ID = "pass the snapshot ID (sha256:...) instead of the run"


class RunLookupError(Exception):
    """The run's snapshot links could not be read.

    ``kind`` is ``"not_configured"`` (Traigent was not asked), ``"not_found"``
    or ``"failed"``.
    """

    def __init__(self, message: str, kind: str = "failed") -> None:
        super().__init__(message)
        self.kind = kind


def _is_run_ref(value: object) -> bool:
    return isinstance(value, str) and _RUN_REF_RE.fullmatch(value) is not None


def _check_link(link: Any, phase: str) -> None:
    if link is None:
        return
    keys = _LINK_KEYS | ({"parent_run_ref"} if phase == "start" else set())
    if not isinstance(link, dict) or set(link) != keys or link["phase"] != phase:
        raise ValueError("link")
    reasons = link["reasons"]
    if (
        not is_valid_digest(link["snapshot_id"])
        or link["status"] not in ("complete", "partial")
        or not isinstance(reasons, list)
        or not all(isinstance(code, str) and code in REASON_CODES for code in reasons)
        or len(set(reasons)) != len(reasons)
        or bool(reasons) != (link["status"] == "partial")
    ):
        raise ValueError("link")
    recorded = link["recorded_at"]
    if not isinstance(recorded, str) or _RECORDED_AT_RE.fullmatch(recorded) is None:
        raise ValueError("link")
    parent = link.get("parent_run_ref")
    if parent is not None and not _is_run_ref(parent):
        raise ValueError("link")


def parse_run_snapshot_links(payload: Any, run: str) -> dict[str, Any]:
    """The ``data`` of a well-formed answer about ``run``; ``ValueError`` otherwise."""
    if (
        not isinstance(payload, dict)
        or set(payload) != {"success", "message", "data"}
        or payload["success"] is not True
        or payload["message"] != "Run snapshot links"
    ):
        raise ValueError("envelope")
    data = payload["data"]
    if not isinstance(data, dict) or set(data) != {
        "experiment_run_ref",
        "start",
        "end",
    }:
        raise ValueError("data")
    ref = data["experiment_run_ref"]
    if not _is_run_ref(ref) or (_is_run_ref(run) and ref != run):
        raise ValueError("run")
    _check_link(data["start"], "start")
    _check_link(data["end"], "end")
    return data


async def _get(project_id: str, run: str) -> Any:
    from traigent.cloud.analytics_client import BackendAnalyticsClient

    async with BackendAnalyticsClient() as client:
        return await client.get_run_snapshot_links(project_id, run)


def _run(project_id: str, run: str) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_get(project_id, run))
    # Called from inside a running loop (a notebook): use a thread of our own.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _get(project_id, run)).result()


def _status_text(status: int) -> str:
    if status == 401:
        return "not signed in: run 'traigent auth login' or set TRAIGENT_API_KEY"
    if status == 403:
        return "you are not allowed to read this project's runs"
    if status == 404:
        return "the run was not found, or is not visible to you"
    return f"the lookup failed (HTTP {int(status)})"


def _has_credentials() -> bool:
    try:
        from traigent.cloud.credential_manager import CredentialManager

        return bool(CredentialManager.get_api_key())
    except Exception:  # noqa: BLE001  # silent-ok: unreadable is none
        return False


def fetch_run_snapshot_links(
    run: str, *, project_id: str | None = None
) -> dict[str, Any]:
    """The start and end snapshot links of ``run`` (each a dict or ``None``)."""
    if is_backend_offline():
        raise RunLookupError(  # no-echo-ok: constants only
            f"offline mode is on, so the run cannot be looked up; {_PASS_ID}",
            "not_configured",
        )
    project = (project_id or read_optional_project_env() or "").strip()
    if not project:
        raise RunLookupError(  # no-echo-ok: constants only
            "looking up a run needs its project: pass --project-id or set "
            f"TRAIGENT_PROJECT_ID, or {_PASS_ID}",
            "not_configured",
        )
    if not _has_credentials():
        raise RunLookupError(  # no-echo-ok: constants only
            _status_text(401), "not_configured"
        )
    message: str
    kind = "failed"
    try:
        import httpx

        from traigent.cloud.analytics_client import AnalyticsClientError

        try:
            return parse_run_snapshot_links(_run(project, run), run)
        except httpx.HTTPStatusError as exc:
            message = _status_text(exc.response.status_code)
            if exc.response.status_code == 404:
                kind = "not_found"
        except httpx.HTTPError:
            message = "the Traigent backend could not be reached"
        except AnalyticsClientError:
            message = _NOT_VALID
    except ImportError:
        message = "looking up a run needs: pip install 'traigent[hybrid]'"
        kind = "not_configured"
    except ValueError:
        message = _NOT_VALID
    except Exception:  # noqa: BLE001 - closed message, never the error text
        message = "the run could not be looked up"
    # Raised outside the handlers so no error holding a URL or body is chained.
    raise RunLookupError(message, kind)  # no-echo-ok: one of the fixed messages above
