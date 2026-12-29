# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Traigent-Commercial
# Copyright (c) 2024-2026 Traigent Ltd. Dual-licensed: AGPL-3.0 or commercial.
"""``upload_examples``: what is sent, when the run is refused, and what never leaks.

Every HTTP request is captured at a fake transport: no network and no real key.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import traigent
from traigent.api import functions
from traigent.api.decorators import EvaluationOptions, ExecutionOptions
from traigent.cloud import example_upload as eu
from traigent.cloud._aiohttp_compat import aiohttp
from traigent.cloud.auth import AuthManager
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.generation.skill_train.splits import split_dataset
from traigent.optimizers.grid import GridSearchOptimizer
from traigent.utils import optimization_only_egress as oo_egress
from traigent.utils.example_manifest import declare_split, mark_derived
from traigent.utils.exceptions import ConfigurationError

pytestmark = pytest.mark.backend_online

CANARY = "canary-9c41"
URL = "https://api.test"
KEY = "tg_" + "a" * 61
_PUBLIC_ADDRINFO = [(2, 1, 6, "", ("93.184.216.34", 0))]


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [n for n in os.environ if n.startswith("TRAIGENT_")]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRAIGENT_SNAPSHOTS", "off")


def _dataset(size: int = 3, name: str = "upload_set") -> Dataset:
    return Dataset(
        [
            EvaluationExample(
                f"{CANARY}-in-{i}",
                f"{CANARY}-out-{i}",
                # Not canaries: the SDK's own warnings already name customer ids.
                metadata={"example_id": f"row-id-{i}", "tag": "tag-value"},
            )
            for i in range(size)
        ],
        name=name,
    )


def _one(input_data: Any, expected: Any = None) -> Dataset:
    return Dataset([EvaluationExample(input_data, expected)], name="one")


# ---------------------------------------------------------------- the switch


@pytest.mark.parametrize(
    "option, env, on",
    [
        (None, None, False),
        (True, None, True),
        (None, "true", True),
        (None, "1", True),
        (True, "false", False),
        (True, "0", False),
        (False, "true", False),
    ],
)
def test_off_anywhere_wins(option, env, on):
    values = {} if env is None else {eu.ENV_VAR: env}
    assert eu.upload_requested(option, env=values) is on


@pytest.mark.parametrize("value", ["maybe", "", "   "])
@pytest.mark.parametrize("option", [None, False, True])
def test_an_invalid_environment_value_is_an_error_never_on(option, value):
    with pytest.raises(ConfigurationError, match=eu.ENV_VAR):
        eu.upload_requested(option, env={eu.ENV_VAR: value})


def test_a_string_option_is_refused():
    with pytest.raises(ConfigurationError, match="True or False"):
        eu.upload_requested("false", env={})


@pytest.mark.parametrize(
    "settings, names",
    [
        ({"dataset_id": None}, "EvaluationOptions"),
        ({"content_less": True}, "content_less"),
        ({"privacy": True}, "privacy mode"),
    ],
)
def test_settings_that_forbid_an_upload(settings, names):
    base = {"dataset_id": "d", "content_less": False, "privacy": False}
    with pytest.raises(ConfigurationError, match=names):
        eu.check_settings(**(base | settings))


def test_optimization_only_forbids_an_upload(monkeypatch):
    monkeypatch.setenv(oo_egress.ENV_VAR, "true")
    with pytest.raises(ConfigurationError, match="optimization_only"):
        eu.check_settings(dataset_id="d", content_less=False, privacy=False)


# ---------------------------------------------------------------- the block


def test_block_holds_only_position_input_and_expected_output():
    wire = eu.build_upload(_dataset(2)).to_wire()
    assert wire == {
        "row_count": 2,
        "rows": [
            {
                "row": i,
                "input": f"{CANARY}-in-{i}",
                "expected_output": f"{CANARY}-out-{i}",
            }
            for i in range(2)
        ],
    }


def test_other_values_have_one_json_text_form_and_none_is_left_out():
    [row] = eu.build_upload(_one({"b": [1, 1.5, True, None], "a": "é ✓"})).to_wire()[
        "rows"
    ]
    assert row == {"row": 0, "input": '{"a":"é ✓","b":[1,1.5,true,null]}'}
    [row] = eu.build_upload(_one(" kept as is ", 0)).to_wire()["rows"]
    assert row == {"row": 0, "input": " kept as is ", "expected_output": "0"}


def test_the_block_is_never_printed():
    upload = eu.build_upload(_dataset())
    assert CANARY not in repr(upload) + str(upload)


@pytest.mark.parametrize(
    "input_data, expected, problem",
    [
        ("", None, "empty input"),
        (None, None, "empty input"),
        ("x" * 50_001, None, "longer than 50000"),
        ("ok", "x" * 50_001, "expected output longer"),
        (f"{CANARY}\x00", None, "NUL"),
        (f"{CANARY}\ud800", None, "surrogate"),
        ({"k": f"{CANARY}\ud800"}, None, "surrogate"),
        ({"k": float("nan")}, None, "no JSON form"),
        ({"k": object()}, None, "no JSON form"),
        ("ok", {1: CANARY, "a": 1}, "expected output has no JSON form"),
    ],
)
def test_a_text_that_cannot_be_stored_is_refused_without_quoting_it(
    input_data, expected, problem
):
    with pytest.raises(ConfigurationError, match=problem) as refused:
        eu.build_upload(_one(input_data, expected))
    assert "rows 0" in str(refused.value)
    assert CANARY not in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_the_limits_are_inclusive():
    eu.build_upload(_one("x" * 50_000, ""))
    assert eu.build_upload(_dataset(1000)).row_count == 1000
    with pytest.raises(ConfigurationError, match="1001"):
        eu.build_upload(_dataset(1001))


def _test_split() -> tuple[Dataset, Dataset, Dataset]:
    full = _dataset(30)
    train, _selection, test = split_dataset(full, 0.3, 0.2, seed=1)
    return full, train, test


def test_test_rows_are_refused_through_splits_combination_copies_and_cuts():
    full, train, test = _test_split()
    declared = _dataset()
    declare_split(declared, "test")
    cut = Dataset(declared.examples[:2], name="cut")
    mark_derived(cut, declared, range(2))
    for dataset in (
        test,
        full,  # contains the test rows
        Dataset(train.examples + test.examples[:1], name="combined"),
        Dataset(list(copy.copy(test).examples), name="copied"),
        Dataset(copy.deepcopy(test.examples), name="deep"),
        declared,
        cut,
    ):
        with pytest.raises(ConfigurationError, match="held-out"):
            eu.build_upload(dataset)


def test_a_selection_cannot_be_numbered_like_the_run_reports_it():
    _full, train, _test = _test_split()
    with pytest.raises(ConfigurationError, match="numbered from 0"):
        eu.build_upload(train)


# ---------------------------------------------------------------- a real run


class _Response:
    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        self.status = status
        self._payload = payload

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._payload

    async def text(self) -> str:
        return json.dumps(self._payload)


class _Wire:
    """Records every request; only the session create is answered specially."""

    requests: list[tuple[str, str, dict[str, Any]]] = []
    #: Set to answer something other than the number of rows received.
    stored: Any = ...
    create: tuple[int, dict[str, Any]] | Exception

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> _Wire:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def close(self) -> None:
        return None

    def _record(self, method: str, url: Any, kwargs: dict[str, Any]) -> _Response:
        _Wire.requests.append((method, str(url), kwargs))
        if method == "POST" and str(url).rstrip("/").endswith("/sessions"):
            if isinstance(_Wire.create, Exception):
                raise _Wire.create
            status, body = _Wire.create
            block = (kwargs.get("json") or {}).get(eu.FIELD)
            if status == 201 and block:
                if _Wire.stored is ...:
                    body = {**body, eu.STORED_FIELD: block["row_count"]}
                elif _Wire.stored is not None:
                    body = {**body, eu.STORED_FIELD: _Wire.stored}
            return _Response(status, body)
        if str(url).endswith("/next-trial"):
            return _Response(200, {"suggestion": {"trial_id": "trial-1"}})
        return _Response(200, {})

    def post(self, url: Any, *args: Any, **kwargs: Any) -> _Response:
        return self._record("POST", url, kwargs)

    def put(self, url: Any, *args: Any, **kwargs: Any) -> _Response:
        return self._record("PUT", url, kwargs)

    def patch(self, url: Any, *args: Any, **kwargs: Any) -> _Response:
        return self._record("PATCH", url, kwargs)

    def get(self, url: Any, *args: Any, **kwargs: Any) -> _Response:
        return self._record("GET", url, kwargs)

    def delete(self, url: Any, *args: Any, **kwargs: Any) -> _Response:
        return self._record("DELETE", url, kwargs)


async def _accept_key(self, api_key):  # noqa: ARG001 - backend validation boundary
    return None


_CREATED = {
    "session_id": "s1",
    "status": "active",
    "metadata": {"experiment_id": "e", "experiment_run_id": "r"},
}


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> type[_Wire]:
    _Wire.requests = []
    _Wire.stored = ...
    _Wire.create = (201, _CREATED)
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "HOME": str(tmp_path),
        "TRAIGENT_API_KEY": KEY,
        "TRAIGENT_BACKEND_URL": URL,
        "TRAIGENT_MOCK_LLM": "true",
        "TRAIGENT_COST_APPROVED": "true",
        "TRAIGENT_RUN_APPROVED": "1",  # a CI machine asks for it
        "TRAIGENT_OFFLINE_MODE": "false",
        "TRAIGENT_OFFLINE": "false",
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "results"),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(aiohttp, "ClientSession", _Wire)
    monkeypatch.setattr(AuthManager, "_validate_api_key_with_backend", _accept_key)
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: _PUBLIC_ADDRINFO)
    return _Wire


calls: list[str] = []


async def _answer(text: str, config=None) -> str:
    calls.append("called")
    return "ok"


async def _run(cap: int | None = None, **decorator: Any) -> Any:
    calls.clear()
    decorator.setdefault("evaluation", EvaluationOptions(dataset_id="my-set"))
    decorator.setdefault("eval_dataset", _dataset())
    wrapped = traigent.optimize(
        objectives=["accuracy"],
        configuration_space={"x": ["a"]},
        injection_mode="parameter",
        **decorator,
    )(_answer)
    capped = {} if cap is None else {"max_examples": cap}
    return await wrapped.optimize(algorithm="grid", max_trials=1, **capped)


def _creates() -> list[dict[str, Any]]:
    return [
        kwargs
        for method, url, kwargs in _Wire.requests
        if method == "POST" and url.rstrip("/").endswith("/sessions")
    ]


def _carriers() -> list[str]:
    return [
        url
        for _method, url, kwargs in _Wire.requests
        if CANARY in json.dumps(kwargs, default=repr)
    ]


def _files_with_upload_text(folder: Path) -> list[Path]:
    """Files holding an input or the upload block.

    Local result files already store expected outputs, with or without the
    upload; inputs they never store.
    """
    return [
        path
        for path in folder.rglob("*")
        if path.is_file()
        and any(
            mark in path.read_text(encoding="utf-8", errors="ignore")
            for mark in (f"{CANARY}-in", eu.FIELD)
        )
    ]


@pytest.mark.asyncio
async def test_off_by_default_no_example_text_leaves(wire):
    await _run()
    [create] = _creates()
    assert eu.FIELD not in create["json"]
    assert _carriers() == []


@pytest.mark.asyncio
async def test_on_sends_the_rows_on_that_one_post_and_says_so(wire, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    await _run(upload_examples=True)
    [create] = _creates()
    assert create["json"][eu.FIELD]["row_count"] == 3
    assert create["json"]["dataset_id"] == "my-set"
    assert create["json"]["dataset_id_source"] == "declared"
    assert create["allow_redirects"] is False
    assert len(_carriers()) == 1
    said = [r.getMessage() for r in caplog.records if "Stored" in r.getMessage()]
    assert said == ["Stored 3 examples on api.test for dataset my-set."]
    assert CANARY not in caplog.text
    assert _files_with_upload_text(tmp_path) == []


@pytest.mark.asyncio
async def test_the_environment_turns_it_on_and_the_decorator_can_turn_it_off(
    wire, monkeypatch
):
    monkeypatch.setenv(eu.ENV_VAR, "true")
    await _run()
    await _run(upload_examples=False)
    first, second = _creates()
    assert eu.FIELD in first["json"]
    assert eu.FIELD not in second["json"]


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"evaluation": None}, "EvaluationOptions"),
        ({"content_less": True}, "content_less"),
        ({"eval_dataset": _dataset(1001)}, "1001"),
        ({"eval_dataset": _one(f"{CANARY}\x00")}, "NUL"),
    ],
)
@pytest.mark.asyncio
async def test_a_refusal_comes_before_any_request_or_model_call(wire, extra, match):
    with pytest.raises(ConfigurationError, match=match):
        await _run(upload_examples=True, **extra)
    assert wire.requests == []
    assert calls == []


@pytest.mark.parametrize(
    "create",
    [
        (400, {"error_code": "EVALUATION_EXAMPLES_INVALID", "error": CANARY}),
        (400, {"error_code": "UNKNOWN_FIELDS", "error": CANARY}),
        (403, {"error": CANARY}),
        (413, {"error": CANARY}),
        (429, {"error_code": "quota_exceeded", "error": CANARY}),
        (307, {}),
        (503, {"error": CANARY}),
        aiohttp.ClientError("connection reset"),
        TimeoutError(),
    ],
)
@pytest.mark.asyncio
async def test_a_failed_upload_fails_the_start_once_with_a_closed_message(
    wire, create, tmp_path, caplog
):
    caplog.set_level(logging.DEBUG)
    wire.create = create
    with pytest.raises(eu.ExampleUploadError) as failed:
        await _run(upload_examples=True)
    assert len(_creates()) == 1
    assert calls == []
    assert CANARY not in str(failed.value)
    assert failed.value.__cause__ is None and failed.value.__context__ is None
    assert CANARY not in caplog.text
    assert _files_with_upload_text(tmp_path) == []


@pytest.mark.asyncio
async def test_a_legacy_contract_cannot_carry_the_upload(wire, monkeypatch):
    monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "legacy")
    with pytest.raises(eu.ExampleUploadError):
        await _run(upload_examples=True)
    assert _creates() == []


@pytest.mark.parametrize("setting", ["offline", "no_key"])
@pytest.mark.asyncio
async def test_a_run_that_is_not_connected_uploads_and_stores_nothing(
    wire, monkeypatch, tmp_path, caplog, setting
):
    caplog.set_level(logging.DEBUG)
    if setting == "offline":
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")
    else:
        monkeypatch.delenv("TRAIGENT_API_KEY")
    await _run(upload_examples=True)
    assert _carriers() == []
    assert caplog.text.count("nothing was uploaded") >= 1
    said = [r for r in caplog.records if "nothing was uploaded" in r.getMessage()]
    assert len(said) == 1
    assert CANARY not in caplog.text
    assert _files_with_upload_text(tmp_path) == []


@pytest.mark.asyncio
async def test_the_rows_reported_by_the_run_are_the_rows_uploaded(wire, monkeypatch):
    """A cut dataset, then a trial on a reordered part of it."""
    suggest = GridSearchOptimizer.suggest_next_trial

    def subset(self, history):
        return {**suggest(self, history), "__subset_indices__": [3, 1]}

    monkeypatch.setattr(GridSearchOptimizer, "suggest_next_trial", subset)
    dataset = _dataset(6)
    seen: list[str] = []

    async def agent(text: str, config=None) -> str:
        seen.append(text)
        return "ok"

    wrapped = traigent.optimize(
        eval_dataset=Dataset(
            [EvaluationExample({"text": e.input_data}, "ok") for e in dataset],
            name="cut",
        ),
        evaluation=EvaluationOptions(dataset_id="my-set"),
        objectives=["accuracy"],
        configuration_space={"x": ["a"]},
        injection_mode="parameter",
        upload_examples=True,
    )(agent)
    await wrapped.optimize(algorithm="grid", max_trials=1, max_examples=4)

    [create] = _creates()
    uploaded = {r["row"]: r["input"] for r in create["json"][eu.FIELD]["rows"]}
    assert sorted(uploaded) == [0, 1, 2, 3, 4, 5]
    assert [url for _method, url, _kwargs in wire.requests if "results" in url], [
        (method, url) for method, url, _kwargs in wire.requests
    ]
    [report] = [
        kwargs["json"]["example_manifest"]
        for _method, _url, kwargs in wire.requests
        if "example_manifest" in (kwargs.get("json") or {})
    ]
    assert [entry["row"] for entry in report["entries"]] == [3, 1]
    assert [
        json.loads(uploaded[entry["row"]])["text"] for entry in report["entries"]
    ] == [
        f"{CANARY}-in-3",
        f"{CANARY}-in-1",
    ]
    assert sorted(seen) == [f"{CANARY}-in-1", f"{CANARY}-in-3"]


@pytest.mark.asyncio
async def test_a_capped_run_uploads_the_whole_dataset_it_reports(wire):
    await _run(cap=4, upload_examples=True, eval_dataset=_dataset(6))

    [create] = _creates()
    block = create["json"][eu.FIELD]
    assert block["row_count"] == 6
    assert [(row["row"], row["input"]) for row in block["rows"]] == [
        (i, f"{CANARY}-in-{i}") for i in range(6)
    ]
    reports = [
        kwargs["json"]["example_manifest"]
        for _method, _url, kwargs in wire.requests
        if "example_manifest" in (kwargs.get("json") or {})
    ]
    assert reports
    assert {report["dataset_row_count"] for report in reports} == {block["row_count"]}
    # The run itself stays capped.
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_a_prefix_of_a_larger_dataset_is_refused_before_any_request(wire):
    full = _dataset(6)
    prefix = Dataset(full.examples[:4], name="prefix")
    mark_derived(prefix, full, range(4))
    with pytest.raises(ConfigurationError, match="selection"):
        await _run(upload_examples=True, eval_dataset=prefix)
    assert wire.requests == []
    assert calls == []


def _held_out_last(dataset: Dataset) -> None:
    held = Dataset(dataset.examples[-1:], name="held")
    declare_split(held, "test")


def _unsendable_last(dataset: Dataset) -> None:
    dataset.examples[-1].input_data = f"{CANARY}\x00"


@pytest.mark.parametrize(
    "spoil, match",
    [(_unsendable_last, "NUL character: rows 5"), (_held_out_last, "held-out")],
)
@pytest.mark.asyncio
async def test_a_row_beyond_the_cap_is_checked_too(wire, spoil, match):
    dataset = _dataset(6)
    spoil(dataset)
    with pytest.raises(ConfigurationError, match=match):
        await _run(cap=4, upload_examples=True, eval_dataset=dataset)
    assert wire.requests == []
    assert calls == []


@pytest.mark.asyncio
async def test_a_projection_that_drops_the_examples_stops_before_the_post(
    wire, monkeypatch
):
    monkeypatch.setattr(
        oo_egress,
        "project_for_send",
        lambda phase, payload, **kwargs: {
            k: v for k, v in payload.items() if k != eu.FIELD
        },
    )
    with pytest.raises(eu.ExampleUploadError):
        await _run(upload_examples=True)
    assert _creates() == []


@pytest.mark.parametrize("stored", [None, 2, 4, 0, "3", 3.0, True])
@pytest.mark.asyncio
async def test_a_server_that_does_not_confirm_the_rows_fails_the_start(
    wire, caplog, stored
):
    caplog.set_level(logging.DEBUG)
    wire.stored = stored
    with pytest.raises(
        eu.ExampleUploadError,
        match="SDK stopped the run.*did not confirm that it stored all",
    ):
        await _run(upload_examples=True)
    assert len(_creates()) == 1
    assert calls == []
    assert "Stored" not in caplog.text


@pytest.mark.asyncio
async def test_too_large_a_request_says_the_limit(wire):
    wire.create = (413, {})
    with pytest.raises(eu.ExampleUploadError, match="1 MiB"):
        await _run(upload_examples=True)


@pytest.mark.parametrize(
    "name, value", [(eu.ENV_VAR, "false"), ("TRAIGENT_PRIVACY_MODE", "true")]
)
@pytest.mark.asyncio
async def test_consent_withdrawn_before_the_request_sends_nothing(
    wire, monkeypatch, caplog, name, value
):
    build = eu.build_upload

    def build_then_withdraw(*args: Any) -> Any:
        upload = build(*args)
        monkeypatch.setenv(name, value)
        return upload

    monkeypatch.setattr(eu, "build_upload", build_then_withdraw)
    await _run(upload_examples=True)
    [create] = _creates()
    assert eu.FIELD not in create["json"]
    assert _carriers() == []
    assert "nothing was uploaded" in caplog.text


@pytest.fixture
def global_config():
    saved = functions._GLOBAL_CONFIG.copy()
    yield functions._GLOBAL_CONFIG
    functions._GLOBAL_CONFIG.clear()
    functions._GLOBAL_CONFIG.update(saved)


@pytest.mark.asyncio
async def test_a_global_offline_configuration_uploads_nothing(
    wire, global_config, monkeypatch
):
    traigent.initialize(config=traigent.TraigentConfig(offline=True))
    # initialize() detaches the SDK logger from caplog, so spy on the notice.
    notice = MagicMock()
    monkeypatch.setattr(eu, "log_nothing_uploaded", notice)
    await _run(upload_examples=True)
    assert _carriers() == []
    notice.assert_called_once_with()


@pytest.mark.asyncio
async def test_another_globally_configured_server_is_refused_by_host(
    wire, global_config
):
    global_config["traigent_api_url"] = (
        "https://user:pw@other.test/api/v1?k=v"  # pragma: allowlist secret
    )
    with pytest.raises(ConfigurationError) as refused:
        await _run(upload_examples=True)
    message = str(refused.value)
    assert "other.test" in message and "api.test" in message
    assert "pw" not in message and "k=v" not in message
    assert wire.requests == []


def test_no_configuration_place_ignores_the_option():
    for place in (
        lambda: traigent.configure(upload_examples=False),
        lambda: traigent.initialize(upload_examples=False),
        lambda: traigent.TraigentConfig(custom_params={"upload_examples": False}),
        lambda: traigent.TraigentConfig.from_dict({"upload_examples": False}),
        lambda: EvaluationOptions(upload_examples=False),
        lambda: ExecutionOptions(upload_examples=False),
        lambda: traigent.optimize(evaluation={"upload_examples": False})(_answer),
    ):
        with pytest.raises((TypeError, ValueError)):
            place()


@pytest.mark.asyncio
async def test_the_run_call_refuses_the_option(wire):
    wrapped = traigent.optimize(
        eval_dataset=_dataset(),
        objectives=["accuracy"],
        configuration_space={"x": ["a"]},
        upload_examples=True,
    )(_answer)
    with pytest.raises(TypeError, match="upload_examples"):
        await wrapped.optimize(upload_examples=False)
    assert wire.requests == []


@pytest.mark.asyncio
async def test_an_address_changed_after_the_start_does_not_move_the_examples(
    wire, monkeypatch
):
    build = eu.build_upload

    def build_then_move(*args: Any) -> Any:
        upload = build(*args)
        monkeypatch.setenv("TRAIGENT_BACKEND_URL", "https://moved.test")
        return upload

    monkeypatch.setattr(eu, "build_upload", build_then_move)
    with pytest.raises(eu.ExampleUploadError, match="address changed"):
        await _run(upload_examples=True)
    assert _carriers() == []
    assert calls == []


@pytest.mark.parametrize(
    "configured, differs",
    [
        ("https://api.test/other", "the paths differ"),
        ("http://api.test/api/v1", "the schemes differ"),
        ("https://api.test:8443/api/v1", "api.test:8443"),
    ],
)
def test_the_whole_base_address_is_compared(global_config, configured, differs):
    global_config["traigent_api_url"] = configured
    with pytest.raises(ConfigurationError, match=differs):
        eu.check_backend("https://api.test/api/v1")


@pytest.mark.parametrize(
    "configured", ["https://API.test:443/api/v1/", "https://api.test/api/v1"]
)
def test_the_same_address_written_differently_is_accepted(global_config, configured):
    global_config["traigent_api_url"] = configured
    eu.check_backend("https://api.test/api/v1")


@pytest.fixture
def latch_key():
    """The server's closed refusal, remembered for one credential."""
    oo_egress.reset_latch()

    def latch(key: str = KEY) -> None:
        scope = oo_egress.credential_scope(URL, {"X-API-Key": key})
        assert oo_egress.note_response(403, {"error_code": "optimization_only"}, scope)

    yield latch
    oo_egress.reset_latch()


@pytest.mark.asyncio
async def test_a_refused_credential_cannot_upload_in_a_later_run(
    wire, latch_key, monkeypatch, caplog
):
    latch_key()
    build = MagicMock(wraps=eu.build_upload)
    monkeypatch.setattr(eu, "build_upload", build)
    with pytest.raises(
        ConfigurationError, match="cannot be used with optimization_only"
    ):
        await _run(upload_examples=True)
    build.assert_not_called()
    assert _carriers() == []
    assert calls == []
    assert "Stored" not in caplog.text


@pytest.mark.asyncio
async def test_a_refusal_of_another_credential_does_not_stop_the_upload(
    wire, latch_key
):
    latch_key("tg_" + "b" * 61)
    await _run(upload_examples=True)
    [create] = _creates()
    assert create["json"][eu.FIELD]["row_count"] == 3


@pytest.mark.asyncio
async def test_a_credential_refused_before_the_request_sends_nothing(
    wire, latch_key, monkeypatch, caplog
):
    build = eu.build_upload

    def build_then_latch(*args: Any) -> Any:
        upload = build(*args)
        latch_key()
        return upload

    monkeypatch.setattr(eu, "build_upload", build_then_latch)
    await _run(upload_examples=True)
    assert _carriers() == []
    assert "nothing was uploaded" in caplog.text
