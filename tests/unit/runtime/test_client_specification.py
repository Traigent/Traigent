"""RuntimeClient specification routes: method, URL, query, body and payload shape.

Contract: the specification operations of the pinned Schema snapshot under
``tests/fixtures/contracts/schema_bc411f2aa3``. Request bodies and canned responses are
validated against the vendored schemas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT7

from traigent.runtime.client import (
    KNOWN_CODES,
    SPECIFICATION_ERROR_CODES,
    RuntimeClient,
)
from traigent.runtime.model import (
    E_BACKEND,
    E_BAD_BODY,
    E_BAD_REFERENCE,
    RuntimeRequirementError,
)

ROOT = Path(__file__).resolve().parents[2] / "fixtures/contracts/schema_bc411f2aa3"
ORIGIN = "https://api.example.test"
PROJECT = "project_default_0123456789abcdef"
AGENT = "agentref_" + "a" * 32
RUN = "configuration_run_" + "b" * 32
REQ_ID = "req_" + "c" * 32
BASE = f"{ORIGIN}/api/v1/projects/{PROJECT}/agents/{AGENT}/specification"
CURSOR = "eyJ4IjoxfQ." + "d" * 32
REVISION_ID = "spr_" + "e" * 32
DIGEST = "sha256:" + "f" * 64


def _registry() -> Registry:
    registry: Registry = Registry()
    for path in ROOT.rglob("*_schema.json"):
        doc = json.loads(path.read_text())
        registry = registry.with_resource(
            f"https://schemas.traigent.ai/{path.relative_to(ROOT).as_posix()}",
            Resource.from_contents(doc, default_specification=DRAFT7),
        )
    return registry


def _validate(payload: Any, schema_file: str) -> None:
    doc = json.loads((ROOT / "specification" / schema_file).read_text())
    Draft7Validator(doc, registry=_registry()).validate(payload)


def _sync_body() -> dict[str, Any]:
    vectors = json.loads((ROOT / "digest_vectors.json").read_text())["vectors"]
    return dict(vectors[0]["input"])


def _verdict_body() -> dict[str, Any]:
    vectors = json.loads((ROOT / "verdict_vectors.json").read_text())["vectors"]
    return dict(vectors[0]["input"])


def _page(items: list[Any]) -> dict[str, Any]:
    return {"limit": 20, "next_cursor": None, "has_more": False}


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    record: dict[str, Any] = {"calls": [], "reply": (200, {}, {})}

    def fake_send(
        self: RuntimeClient,
        method: str,
        url: str,
        body: Any = None,
        *,
        params: Any = None,
        **_kw: Any,
    ) -> tuple[int, Any, dict[str, str]]:
        record["calls"].append((method, url, body, params))
        return record["reply"]

    monkeypatch.setattr(RuntimeClient, "send", fake_send)
    return record


@pytest.fixture
def client() -> RuntimeClient:
    return RuntimeClient(PROJECT, base_url=ORIGIN, api_key="k")


def test_specification_sync_puts_the_document(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    body = _sync_body()
    _validate(body, "specification_sync_request_schema.json")
    reply = {
        "success": True,
        "message": "Specification stored",
        "data": {
            "specification_revision_id": REVISION_ID,
            "revision": 1,
            "document_digest": DIGEST,
            "requirements": [],
            "realizations": [],
        },
    }
    _validate(reply, "specification_sync_response_schema.json")
    sent["reply"] = (201, reply, {})
    assert client.specification_sync(AGENT, body) == (201, reply)
    assert sent["calls"] == [("PUT", BASE, body, None)]


def test_specification_get_reads_the_head(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    reply = {
        "success": True,
        "message": "Specification retrieved",
        "data": {
            "specification_revision_id": REVISION_ID,
            "revision": 1,
            "document_digest": DIGEST,
            "versions": _sync_body()["versions"],
        },
    }
    _validate(reply, "specification_get_response_schema.json")
    sent["reply"] = (200, reply, {})
    assert client.specification_get(AGENT) == reply
    assert sent["calls"] == [("GET", BASE, None, None)]


def test_specification_put_verdicts_targets_the_run(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    body = _verdict_body()
    _validate(body, "specification_verdicts_request_schema.json")
    reply = {
        "success": True,
        "message": "Verdicts stored",
        "data": {
            "specification_revision_id": REVISION_ID,
            "set_digest": DIGEST,
            "verdict_count": 1,
            "verification_status": "unverified",
        },
    }
    _validate(reply, "specification_verdicts_response_schema.json")
    sent["reply"] = (200, reply, {})
    assert client.specification_put_verdicts(AGENT, RUN, body) == (200, reply)
    assert sent["calls"] == [("PUT", f"{BASE}/runs/{RUN}/verdicts", body, None)]


def test_specification_get_verdicts_pages(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    reply = {
        "success": True,
        "message": "Verdicts retrieved",
        "data": {
            "specification_revision_id": REVISION_ID,
            "set_digest": DIGEST,
            "items": [],
            "page": _page([]),
            "verification_status": "unverified",
        },
    }
    _validate(reply, "specification_verdict_page_schema.json")
    sent["reply"] = (200, reply, {})
    assert (
        client.specification_get_verdicts(AGENT, RUN, limit=5, cursor=CURSOR) == reply
    )
    assert sent["calls"] == [
        (
            "GET",
            f"{BASE}/runs/{RUN}/verdicts",
            None,
            {"limit": 5, "cursor": CURSOR},
        )
    ]


def test_list_specification_requirements_filters(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    reply = {
        "success": True,
        "message": "Specification retrieved",
        "data": {"items": [], "page": _page([])},
    }
    _validate(reply, "specification_requirement_list_response_schema.json")
    sent["reply"] = (200, reply, {})
    result = client.list_specification_requirements(
        AGENT, limit=10, status="confirmed", blocks_promotion=True
    )
    assert result == reply
    assert sent["calls"] == [
        (
            "GET",
            f"{BASE}/requirements",
            None,
            {"status": "confirmed", "blocks_promotion": "true", "limit": 10},
        )
    ]


def test_list_specification_realizations_pages(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    reply = {
        "success": True,
        "message": "Specification retrieved",
        "data": {"items": [], "page": _page([])},
    }
    _validate(reply, "specification_realization_list_response_schema.json")
    sent["reply"] = (200, reply, {})
    assert client.list_specification_realizations(AGENT, cursor=CURSOR) == reply
    assert sent["calls"] == [("GET", f"{BASE}/realizations", None, {"cursor": CURSOR})]


def test_get_specification_requirement_by_issued_id(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    sent["reply"] = (200, {"success": True, "data": {}}, {})
    client.get_specification_requirement(AGENT, REQ_ID)
    assert sent["calls"] == [("GET", f"{BASE}/requirements/{REQ_ID}", None, None)]


BAD_VALUE = "Alice_has_diabetes"


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda c: c.specification_get(BAD_VALUE), "agent_ref"),
        (lambda c: c.specification_get(f"{AGENT}/../x"), "agent_ref"),
        (
            lambda c: c.specification_get_verdicts(AGENT, BAD_VALUE),
            "configuration_run_ref",
        ),
        (
            lambda c: c.specification_put_verdicts(AGENT, f"a/{BAD_VALUE}", {}),
            "configuration_run_ref",
        ),
        (lambda c: c.get_specification_requirement(AGENT, BAD_VALUE), "requirement_id"),
        (
            lambda c: c.list_specification_realizations(AGENT, cursor=BAD_VALUE),
            "cursor",
        ),
        (
            lambda c: c.list_specification_requirements(AGENT, status=BAD_VALUE),
            "status",
        ),
        (lambda c: c.list_specification_requirements(AGENT, limit=0), "limit"),
    ],
)
def test_bad_value_is_refused_without_echo(
    client: RuntimeClient, sent: dict[str, Any], call: Any, name: str
) -> None:
    with pytest.raises(RuntimeRequirementError) as err:
        call(client)
    assert err.value.code == E_BAD_REFERENCE
    assert err.value.path == name
    assert BAD_VALUE not in str(err.value) and "/../" not in str(err.value)
    assert sent["calls"] == []


def test_a_non_2xx_answer_is_a_closed_error_without_the_body(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    sent["reply"] = (404, {"detail": BAD_VALUE}, {})
    with pytest.raises(RuntimeRequirementError) as err:
        client.specification_get(AGENT)
    assert BAD_VALUE not in str(err.value)


def _schema_error_codes() -> set[str]:
    doc = json.loads(
        (ROOT / "specification/specification_error_schema.json").read_text()
    )
    return {
        d["properties"]["error_code"]["enum"][0]
        for d in doc["definitions"].values()
        if "error_code" in d.get("properties", {})
    }


def test_error_codes_equal_the_contract_list() -> None:
    assert SPECIFICATION_ERROR_CODES == _schema_error_codes()
    assert len(SPECIFICATION_ERROR_CODES) == 17
    # the shared set is not widened by the specification codes
    assert "specification_not_found" not in KNOWN_CODES
    assert "verdict_without_binding" not in KNOWN_CODES


@pytest.mark.parametrize(
    "code",
    [
        "specification_not_found",
        "specification_conflict",
        "specification_conflict_no_head",
        "verdict_without_binding",
        "document_digest_mismatch",
        "verdict_body_invalid",
        "revision_conflict",
    ],
)
def test_specification_methods_surface_the_contract_code(
    client: RuntimeClient, sent: dict[str, Any], code: str
) -> None:
    sent["reply"] = (409, {"error_code": code, "detail": BAD_VALUE}, {})
    with pytest.raises(RuntimeRequirementError) as err:
        client.specification_get(AGENT)
    assert err.value.code == code
    assert BAD_VALUE not in str(err.value)


@pytest.mark.parametrize(
    "code",
    ["specification_not_found", "specification_conflict", "verdict_body_invalid"],
)
def test_existing_methods_keep_collapsing_specification_codes(
    client: RuntimeClient, sent: dict[str, Any], code: str
) -> None:
    sent["reply"] = (409, {"error_code": code}, {})
    with pytest.raises(RuntimeRequirementError) as err:
        client.list_requirements()
    assert err.value.code == E_BACKEND


def test_unknown_code_collapses_to_backend_error(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    sent["reply"] = (422, {"error_code": "made_up_code", "detail": BAD_VALUE}, {})
    for call in (
        lambda: client.specification_get(AGENT),
        lambda: client.specification_put_verdicts(AGENT, RUN, _verdict_body()),
    ):
        with pytest.raises(RuntimeRequirementError) as err:
            call()
        assert err.value.code == E_BACKEND
        assert BAD_VALUE not in str(err.value)


# -- added: status pairs, release-style codes, cursor shape, request-body field kinds --------


def _sync_reply() -> dict[str, Any]:
    return {
        "success": True,
        "message": "Specification stored",
        "data": {
            "specification_revision_id": REVISION_ID,
            "revision": 1,
            "document_digest": DIGEST,
            "requirements": [],
            "realizations": [],
        },
    }


@pytest.mark.parametrize("status", [200, 201])
def test_specification_sync_returns_the_status_with_the_body(
    client: RuntimeClient, sent: dict[str, Any], status: int
) -> None:
    sent["reply"] = (status, _sync_reply(), {})
    got_status, got_body = client.specification_sync(AGENT, _sync_body())
    assert (got_status, got_body) == (status, _sync_reply())


@pytest.mark.parametrize("status", [200, 201])
def test_specification_put_verdicts_returns_the_status(
    client: RuntimeClient, sent: dict[str, Any], status: int
) -> None:
    sent["reply"] = (status, {"success": True, "data": {}}, {})
    got, _body = client.specification_put_verdicts(AGENT, RUN, _verdict_body())
    assert got == status


@pytest.mark.parametrize("status", [202, 204, 301, 404])
def test_sync_refuses_an_unlisted_success_status(
    client: RuntimeClient, sent: dict[str, Any], status: int
) -> None:
    sent["reply"] = (status, {"success": True}, {})
    with pytest.raises(RuntimeRequirementError):
        client.specification_sync(AGENT, _sync_body())


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "invalid_request"),
        (404, "specification_not_found"),
        (409, "specification_conflict"),
        (409, "specification_conflict_no_head"),
        (409, "realization_binding_missing"),
        (409, "content_missing"),
        (422, "document_digest_mismatch"),
        (422, "duplicate_local_ref"),
        (422, "dangling_local_ref"),
        (422, "realization_binding_invalid"),
        (429, "rate_limited"),
        (500, "internal_error"),
        (503, "specification_unavailable"),
    ],
)
def test_sync_maps_each_documented_error_code(
    client: RuntimeClient, sent: dict[str, Any], status: int, code: str
) -> None:
    sent["reply"] = (status, {"success": False, "error_code": code}, {})
    with pytest.raises(RuntimeRequirementError) as err:
        client.specification_sync(AGENT, _sync_body())
    assert err.value.code == code


def test_every_schema_error_code_is_typed_on_the_run_verdict_route(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    for code in sorted(_schema_error_codes()):
        sent["reply"] = (422, {"success": False, "error_code": code}, {})
        with pytest.raises(RuntimeRequirementError) as err:
            client.specification_put_verdicts(AGENT, RUN, _verdict_body())
        assert err.value.code == code


def test_authentication_and_payload_size_refusals_are_closed(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    for status, code in (
        (401, "authentication_required"),
        (403, "authorization_denied"),
    ):
        sent["reply"] = (
            status,
            {"success": False, "error_code": "unauthenticated"},
            {},
        )
        with pytest.raises(RuntimeRequirementError) as err:
            client.specification_get(AGENT)
        assert err.value.code == code
    sent["reply"] = (
        413,
        {"success": False, "error": BAD_VALUE, "code": "REQUEST_ENTITY_TOO_LARGE"},
        {},
    )
    with pytest.raises(RuntimeRequirementError) as err:
        client.specification_sync(AGENT, _sync_body())
    assert err.value.code == "payload_too_large"
    assert BAD_VALUE not in str(err.value)


def test_a_server_issued_padded_cursor_is_accepted(
    client: RuntimeClient, sent: dict[str, Any]
) -> None:
    padded = "eyJ2IjpbMV19==." + "a" * 64
    sent["reply"] = (200, {"success": True, "data": {}}, {})
    client.list_specification_realizations(AGENT, cursor=padded)
    assert sent["calls"][0][3] == {"cursor": padded}


def _resolved_string_nodes(
    path: Path, node: Any, seen: set[str]
) -> list[dict[str, Any]]:
    """String-typed nodes of a request schema, following relative refs on disk."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            file_part, _, pointer = ref.partition("#")
            target = (path.parent / file_part).resolve() if file_part else path
            key = f"{target}#{pointer}"
            if key in seen:
                return found
            seen.add(key)
            doc: Any = json.loads(target.read_text())
            for part in [p for p in pointer.split("/") if p]:
                doc = doc[part]
            return _resolved_string_nodes(target, doc, seen)
        if node.get("type") == "string":
            found.append(node)
        for value in node.values():
            found.extend(_resolved_string_nodes(path, value, seen))
    elif isinstance(node, list):
        for item in node:
            found.extend(_resolved_string_nodes(path, item, seen))
    return found


@pytest.mark.parametrize(
    "schema_file",
    [
        "specification_sync_request_schema.json",
        "specification_verdicts_request_schema.json",
    ],
)
def test_request_bodies_carry_only_closed_field_kinds(schema_file: str) -> None:
    allowed = {
        "closed_enum",
        "code_identifier",
        "digest",
        "number",
        "opaque_ref",
    }
    path = ROOT / "specification" / schema_file
    nodes = _resolved_string_nodes(path, json.loads(path.read_text()), set())
    assert nodes
    kinds = {n.get("x-content-class") for n in nodes}
    assert kinds <= allowed, kinds - allowed


@pytest.mark.parametrize("schema_file", ["sync", "verdicts"])
def test_outgoing_vector_bodies_validate_and_hold_no_unclassified_text(
    client: RuntimeClient, sent: dict[str, Any], schema_file: str
) -> None:
    sent["reply"] = (201, {"success": True, "data": {}}, {})
    if schema_file == "sync":
        body = _sync_body()
        client.specification_sync(AGENT, body)
    else:
        body = _verdict_body()
        client.specification_put_verdicts(AGENT, RUN, body)
    _validate(sent["calls"][0][2], f"specification_{schema_file}_request_schema.json")

    def leaves(value: Any) -> list[Any]:
        if isinstance(value, dict):
            return [x for v in value.values() for x in leaves(v)]
        if isinstance(value, list):
            return [x for v in value for x in leaves(v)]
        return [value]

    assert all(
        v is None or isinstance(v, (bool, int, str))
        for v in leaves(sent["calls"][0][2])
    )


MARKER = "zz_marker_9f3"


def _with_extra_key(body: dict[str, Any]) -> dict[str, Any]:
    return {**body, MARKER: MARKER}


def _with_nested_extra_key(body: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(body))
    for value in out.values():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            value[0][MARKER] = MARKER
            return out
    raise AssertionError("no nested item to extend")


def _with_wrong_type(body: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(body))
    for key, value in out.items():
        if isinstance(value, list):
            out[key] = MARKER
            return out
    raise AssertionError("no list field")


def _with_non_dict_item(body: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(body))
    for key, value in out.items():
        if isinstance(value, list) and value:
            out[key] = [MARKER, *value[1:]]
            return out
    raise AssertionError("no list field")


@pytest.mark.parametrize("kind", ["sync", "verdicts"])
@pytest.mark.parametrize(
    "mutate",
    [
        _with_extra_key,
        _with_nested_extra_key,
        _with_wrong_type,
        _with_non_dict_item,
        lambda body: [body],
        lambda body: {},
    ],
)
def test_an_open_request_body_is_refused_before_transport(
    client: RuntimeClient, sent: dict[str, Any], kind: str, mutate: Any
) -> None:
    if kind == "sync":
        vectors = json.loads((ROOT / "digest_vectors.json").read_text())["vectors"]
        good = dict(vectors[1]["input"])
    else:
        good = _verdict_body()
    bad = mutate(good)
    with pytest.raises(RuntimeRequirementError) as err:
        if kind == "sync":
            client.specification_sync(AGENT, bad)
        else:
            client.specification_put_verdicts(AGENT, RUN, bad)
    assert err.value.code == E_BAD_BODY
    assert MARKER not in str(err.value) and MARKER not in repr(err.value)
    assert sent["calls"] == []


def test_the_packaged_request_shapes_equal_the_pinned_contract() -> None:
    from traigent.runtime import _specification_request_shapes as shapes

    def deref(node: Any, path: Path) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                file_part, _, pointer = node["$ref"].partition("#")
                target = (path.parent / file_part).resolve() if file_part else path
                doc: Any = json.loads(target.read_text())
                for part in [p for p in pointer.split("/") if p]:
                    doc = doc[part]
                return deref(doc, target)
            skip = ("description", "title", "examples", "$id", "$schema")
            return {k: deref(v, path) for k, v in node.items() if k not in skip}
        if isinstance(node, list):
            return [deref(x, path) for x in node]
        return node

    for name, packaged in (
        ("sync", shapes.SYNC_REQUEST_SHAPE),
        ("verdicts", shapes.VERDICTS_REQUEST_SHAPE),
    ):
        path = (
            ROOT / "specification" / f"specification_{name}_request_schema.json"
        ).resolve()
        assert deref(json.loads(path.read_text()), path) == packaged
