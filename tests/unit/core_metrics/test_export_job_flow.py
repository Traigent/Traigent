"""Fine-tuning exports create an export job, then read its artifact."""

from __future__ import annotations

import io
import json
from unittest import mock
from urllib import error

import pytest

from traigent.core_metrics.client import CoreMetricsClient
from traigent.core_metrics.config import CoreMetricsConfig
from traigent.utils.exceptions import AuthenticationError

ORIGIN = "http://localhost:5000"
BASE = ORIGIN + "/api/v1/projects/proj_a/analytics/export-jobs"
JOB = {"data": {"job": {"job_id": "job/1"}}}


class _Resp:
    status = 200

    def __init__(self, body: bytes, headers: dict[str, str] | None = None):
        self._body = body
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, amount: int = -1) -> bytes:
        if amount < 0:
            amount = len(self._body)
        chunk, self._body = self._body[:amount], self._body[amount:]
        return chunk


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TRAIGENT_ENV", "development")
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")


def _client():
    return CoreMetricsClient(
        config=CoreMetricsConfig(
            backend_origin=ORIGIN, api_key="k", project_id="proj_a"
        )
    )


def _run(call, artifact: bytes, headers=None):
    responses = [_Resp(json.dumps(JOB).encode()), _Resp(artifact, headers)]
    with mock.patch(
        "traigent.core_metrics.client.open_no_redirect", side_effect=responses
    ) as opener:
        result = call(_client())
    return result, [c.args[0] for c in opener.call_args_list]


def test_jsonl_export_posts_job_then_reads_artifact():
    result, sent = _run(
        lambda c: c.export_fine_tuning_jsonl(experiment_id="e1", limit=25),
        b'{"messages":[]}\n',
        {"Content-Disposition": 'attachment; filename="x.jsonl"'},
    )
    create, read = sent
    assert (create.get_method(), create.full_url) == ("POST", BASE)
    assert json.loads(create.data) == {
        "kind": "fine_tuning_jsonl",
        "experiment_id": "e1",
        "limit": 25,
    }
    assert (read.get_method(), read.full_url) == (
        "GET",
        BASE + "/job%2F1/artifact",
    )
    assert result.filename == "x.jsonl"
    assert result.content == '{"messages":[]}\n'


def test_manifest_export_posts_job_then_reads_artifact():
    manifest = {
        "context": {
            "tenant_id": "t",
            "project_id": "proj_a",
            "generated_at": "2026-03-11T10:15:00Z",
            "privacy_classification": "manifest_safe",
        },
        "export_mode": "manifest",
        "privacy_mode": True,
        "include_content": False,
        "job_id": "job/1",
        "record_count": 0,
        "records": [],
    }
    result, sent = _run(
        lambda c: c.export_fine_tuning_manifest(experiment_id="e1", limit=25),
        json.dumps(manifest).encode(),
    )
    create, read = sent
    assert (create.get_method(), create.full_url) == ("POST", BASE)
    assert json.loads(create.data) == {
        "kind": "fine_tuning_manifest",
        "experiment_id": "e1",
        "limit": 25,
        "include_content": False,
    }
    assert read.get_method() == "GET"
    assert read.full_url == BASE + "/job%2F1/artifact"
    assert result.job_id == "job/1"


@pytest.mark.parametrize(
    "name", ["export_fine_tuning_jsonl", "export_fine_tuning_manifest"]
)
def test_backend_403_on_create_surfaces_and_nothing_else_is_sent(name):
    refusal = error.HTTPError(
        url=BASE, code=403, msg="forbidden", hdrs=None, fp=io.BytesIO(b"{}")
    )
    with mock.patch(
        "traigent.core_metrics.client.open_no_redirect", side_effect=refusal
    ) as opener:
        with pytest.raises(AuthenticationError, match="403"):
            getattr(_client(), name)()
    assert opener.call_count == 1
    assert opener.call_args.args[0].get_method() == "POST"
