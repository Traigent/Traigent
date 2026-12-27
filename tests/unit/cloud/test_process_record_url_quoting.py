"""The process-record calls: project address, build session reference, refusals."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from traigent.cloud.backend_client import BackendIntegratedClient
from traigent.cloud.process_record_linkage import (
    CommitmentBundle,
    CommitmentLinkageClientError,
    ProcessRecordRequestError,
    finalize_process_record,
)
from traigent.utils.exceptions import ProjectRequiredError

BASE = "https://api.example.com"
REF = "bsn:" + "a_-9" * 10 + "abc"
BODY = {"build_session_ref": REF, "project_ref": "p"}
PATH = f"{BASE}/api/v1/projects/proj_1/process-records/{REF}"


def _client(project_id: str | None = "proj_1") -> BackendIntegratedClient:
    client = BackendIntegratedClient(
        api_key="tg_test_" + "x" * 56,  # pragma: allowlist secret
        base_url=BASE,
        enable_fallback=False,
    )
    client.project_id = project_id
    return client


def _calls(run: Any, client: BackendIntegratedClient) -> list[Any]:
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"success": True}
    with (
        patch.object(client, "_raise_if_backend_egress_disabled"),
        patch.object(client, "_get_sync_auth_headers", return_value={}),
        patch("traigent.cloud.backend_client.preflight_requests"),
        patch("requests.request", return_value=resp) as send,
    ):
        run(client)
    return send.call_args_list


def test_finalize_posts_the_body_to_the_project_address() -> None:
    calls = _calls(lambda c: c.finalize_process_record_sync(REF, BODY), _client())

    assert [c.args for c in calls] == [("POST", PATH + "/finalize")]
    assert calls[0].kwargs["json"] == BODY


def test_get_reads_the_project_address_without_a_body() -> None:
    calls = _calls(lambda c: c.get_process_record_sync(REF), _client())

    assert [c.args for c in calls] == [("GET", PATH)]
    assert calls[0].kwargs["json"] is None


@pytest.mark.parametrize(
    "ref", ["build_session_" + "0" * 32, "a/b", "../x", REF + "\n", REF + "?a"]
)
@pytest.mark.parametrize("method", ["POST", "GET"])
def test_anything_but_a_build_session_reference_sends_nothing(
    method: str, ref: str
) -> None:
    def run(client: BackendIntegratedClient) -> None:
        with pytest.raises(ProcessRecordRequestError) as refused:
            if method == "POST":
                client.finalize_process_record_sync(ref, {"build_session_ref": ref})
            else:
                client.get_process_record_sync(ref)
        assert refused.value.error_code == "BUILD_SESSION_REFERENCE_REQUIRED"

    assert _calls(run, _client()) == []


@pytest.mark.parametrize("body", [{}, {"build_session_ref": "bsn:" + "b" * 43}])
def test_a_body_naming_another_build_session_sends_nothing(body: dict) -> None:
    def run(client: BackendIntegratedClient) -> None:
        with pytest.raises(ProcessRecordRequestError) as refused:
            client.finalize_process_record_sync(REF, body)
        assert refused.value.error_code == "BUILD_SESSION_REF_MISMATCH"
        with pytest.raises(CommitmentLinkageClientError) as closed:
            finalize_process_record(client, REF, body)
        assert closed.value.code == "BUILD_SESSION_REF_MISMATCH"

    assert _calls(run, _client()) == []


def test_without_a_project_nothing_is_sent(monkeypatch) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)

    def run(client: BackendIntegratedClient) -> None:
        with patch(
            "traigent.cloud.backend_client.require_key_project",
            side_effect=ProjectRequiredError("A project id is required."),
        ):
            with pytest.raises(ProjectRequiredError):
                client.get_process_record_sync(REF)
            with pytest.raises(CommitmentLinkageClientError) as closed:
                finalize_process_record(client, REF, BODY)
            assert closed.value.code == "PROJECT_REQUIRED"

    assert _calls(run, _client(None)) == []


def test_the_project_of_the_key_is_used_when_none_is_configured(monkeypatch) -> None:
    monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
    monkeypatch.setenv("TRAIGENT_MOCK_LLM", "false")

    with patch(
        "traigent.cloud.backend_client.require_key_project", return_value="proj_1"
    ) as ask:
        calls = _calls(lambda c: c.get_process_record_sync(REF), _client(None))

    assert ask.call_args.args[0] == BASE
    assert [c.args for c in calls] == [("GET", PATH)]


def test_a_bundle_naming_a_run_row_id_is_refused(tmp_path) -> None:
    path = tmp_path / "b.json"
    path.write_text(
        '{"schema": "traigent.commitment_bundle.v1", "build_session_row_id": "row"}'
    )
    path.chmod(0o600)

    with pytest.raises(CommitmentLinkageClientError) as refused:
        CommitmentBundle.load(path)

    assert refused.value.code == "BUNDLE_OLD_FORMAT"
