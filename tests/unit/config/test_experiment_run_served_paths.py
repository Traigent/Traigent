"""Every experiment-run URL the client builds lands on a path the backend serves.

The table below is the served-path set for the experiment-run operations. The project-scoped
moved operations are served at ``/api/v1/projects/{p}/experiment-runs/...``; the run report
payload is served only at ``/api/v1beta/projects/{p}/experiment-runs/...``; without a project
the unscoped ``/api/v1/experiment-runs/...`` root is served for the same operations. Retired
shapes must never be produced.
"""

from __future__ import annotations

import re

import pytest

from traigent.config.project import scope_api_path

P = "p1"
V1 = f"/api/v1/projects/{P}/experiment-runs"
V1BETA = f"/api/v1beta/projects/{P}/experiment-runs"
ROOT = "/api/v1/experiment-runs"

# (method, tail below /experiment-runs) for each operation the SDK may issue.
OPERATIONS: tuple[tuple[str, str], ...] = (
    ("POST", "/exp_1/runs"),
    ("GET", "/exp_1/runs"),
    ("POST", "/check-completion"),
    ("POST", "/fix-naming"),
    ("GET", "/runs/run_1"),
    ("GET", "/runs/run_1/status"),
    ("PUT", "/runs/run_1/status"),
    ("GET", "/runs/run_1/results"),
    ("GET", "/runs/run_1/traces"),
    ("GET", "/runs/run_1/configurations/cr_1/status"),
)
REPORT_PAYLOAD = ("GET", "/runs/run_1/report-payload")

# Served at the project scope, by (method, tail).
SERVED_V1 = set(OPERATIONS)
SERVED_V1BETA = {REPORT_PAYLOAD}
# Retired (closed 404): the alias writes and the configuration aliases under a run.
RETIRED_TAILS = (re.compile(r"/runs/[^/]+/configurations(?:/[^/]+)?"),)


def _expected_prefix(op: tuple[str, str]) -> str:
    if op in SERVED_V1:
        return V1
    assert op in SERVED_V1BETA
    return V1BETA


@pytest.mark.parametrize("op", OPERATIONS + (REPORT_PAYLOAD,))
@pytest.mark.parametrize("root", ["/api/v1", "/api/v1beta"])
def test_scoped_experiment_run_url_is_served(op: tuple[str, str], root: str) -> None:
    method, tail = op
    url = scope_api_path(f"{root}/experiment-runs{tail}", P)
    assert url == _expected_prefix(op) + tail, f"{method} {url}"
    assert not any(r.fullmatch(tail) for r in RETIRED_TAILS)


def test_report_payload_is_never_sent_to_v1_projects() -> None:
    url = scope_api_path(f"{ROOT}/runs/run_1/report-payload", P)
    assert url == f"{V1BETA}/runs/run_1/report-payload"
    assert "/api/v1/projects/" not in url


@pytest.mark.parametrize("op", OPERATIONS + (REPORT_PAYLOAD,))
def test_unscoped_root_url_is_served(op: tuple[str, str]) -> None:
    # without a project the root path is kept; the root serves all of these operations
    _, tail = op
    assert scope_api_path(f"{ROOT}{tail}", None) == f"{ROOT}{tail}"
