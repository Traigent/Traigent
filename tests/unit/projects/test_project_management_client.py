from __future__ import annotations

import asyncio
from urllib import error

import pytest

from traigent.observability.decorators import _ObserveFactory
from traigent.projects import ProjectManagementClient
from traigent.projects.config import ProjectManagementConfig
from traigent.utils.exceptions import AuthenticationError, ClientError


@pytest.fixture(autouse=True)
def _online_backend(jwt_development_mode, monkeypatch):
    """These tests exercise the online client request path, so they opt out of
    the suite-wide TRAIGENT_OFFLINE_MODE=true default (#1068). The transport is
    mocked, so no real egress occurs; depends on jwt_development_mode so this
    override runs after it."""
    monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "false")


def _patch_opener_open(monkeypatch, fake_open) -> None:
    """Route the client's request through a stub opener (it no longer uses urlopen)."""
    from traigent.projects import client as project_client

    class _StubOpener:
        open = staticmethod(fake_open)

    monkeypatch.setattr(project_client, "_build_opener", lambda: _StubOpener())


def test_project_management_client_crud_and_list() -> None:
    calls: list[tuple[str, str, dict | None]] = []

    def request_sender(method: str, path: str, payload: dict | None = None):
        calls.append((method, path, payload))
        if method == "GET" and path.startswith("?"):
            return {
                "data": {
                    "items": [
                        {
                            "id": "project_alpha",
                            "tenant_id": "tenant_acme",
                            "name": "Alpha",
                            "slug": "alpha",
                            "description": None,
                            "is_default": True,
                            "status": "active",
                            "created_by": "user_1",
                            "updated_by": "user_1",
                            "created_at": "2026-03-11T00:00:00Z",
                            "updated_at": "2026-03-11T00:00:00Z",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "per_page": 20,
                        "total": 1,
                        "total_pages": 1,
                        "has_next": False,
                        "has_prev": False,
                    },
                }
            }
        return {
            "data": {
                "id": "project_alpha",
                "tenant_id": "tenant_acme",
                "name": "Alpha",
                "slug": "alpha",
                "description": "Primary project",
                "is_default": True,
                "status": "active",
                "created_by": "user_1",
                "updated_by": "user_1",
                "created_at": "2026-03-11T00:00:00Z",
                "updated_at": "2026-03-11T00:00:00Z",
            }
        }

    client = ProjectManagementClient(request_sender=request_sender)

    projects = client.list_projects(search="alp")
    fetched = client.get_project("project_alpha")
    assert calls[0] == ("GET", "?page=1&per_page=20&search=alp", None)
    assert calls[1] == ("GET", "/project_alpha", None)
    assert projects.items[0].slug == "alpha"
    assert fetched.tenant_id == "tenant_acme"


def test_project_management_client_validates_override_response_shape() -> None:
    client = ProjectManagementClient(request_sender=lambda *_args, **_kwargs: None)

    with pytest.raises(ClientError, match="override must return a dictionary payload"):
        client.list_projects()


def test_project_management_client_rejects_missing_data_payload() -> None:
    client = ProjectManagementClient(
        request_sender=lambda *_args, **_kwargs: {"data": []}
    )

    with pytest.raises(
        ClientError, match="Unexpected response structure for project list"
    ):
        client.list_projects()


def test_project_management_client_maps_http_errors(monkeypatch) -> None:
    client = ProjectManagementClient()

    def raise_unauthorized(*_args, **_kwargs):
        raise error.HTTPError(
            url="https://backend.example/api/v1beta/projects",
            code=401,
            msg="unauthorized",
            hdrs=None,
            fp=None,
        )

    _patch_opener_open(monkeypatch, raise_unauthorized)

    with pytest.raises(AuthenticationError, match="status 401"):
        client.list_projects()


def test_project_management_client_maps_generic_http_failures(monkeypatch) -> None:
    client = ProjectManagementClient()

    def raise_conflict(*_args, **_kwargs):
        raise error.HTTPError(
            url="https://backend.example/api/v1beta/projects",
            code=409,
            msg="conflict",
            hdrs=None,
            fp=None,
        )

    _patch_opener_open(monkeypatch, raise_conflict)

    with pytest.raises(ClientError, match="status 409"):
        client.get_project("project_alpha")


def test_project_management_config_rejects_non_http_backend_origin() -> None:
    with pytest.raises(ValueError, match=r"must be http\(s\) with a host"):
        ProjectManagementConfig(backend_origin="file:///tmp/backend")


def test_project_management_client_rejects_invalid_internal_path() -> None:
    client = ProjectManagementClient(
        ProjectManagementConfig(backend_origin="https://backend.example")
    )

    with pytest.raises(ValueError, match="must start with '/' or '\\?'"):
        client._build_request_url("projects")


def test_observe_factory_exit_requires_active_context() -> None:
    factory = _ObserveFactory(
        name="example",
        client=None,
        observation_type="span",
        metadata=None,
        environment=None,
        release=None,
        tags=None,
        redact_input=False,
    )

    with pytest.raises(RuntimeError, match="__exit__ called before __enter__"):
        factory.__exit__(None, None, None)


def test_observe_factory_async_exit_requires_active_context() -> None:
    factory = _ObserveFactory(
        name="example",
        client=None,
        observation_type="span",
        metadata=None,
        environment=None,
        release=None,
        tags=None,
        redact_input=False,
    )

    with pytest.raises(RuntimeError, match="__exit__ called before __enter__"):
        asyncio.run(factory.__aexit__(None, None, None))
