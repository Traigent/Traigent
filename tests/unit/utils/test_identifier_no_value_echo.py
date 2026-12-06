"""Identifier validation errors never echo the rejected value."""

from __future__ import annotations

import pytest

from traigent.knobs.telemetry import composite_measures

CANARY_STR = "CANARY_ALICE_HAS_DIABETES"


def _absent(canary: object, err: BaseException) -> bool:
    found = str(canary) in str(err)
    return not found


def test_composite_prefix_error_omits_value() -> None:
    with pytest.raises(ValueError) as ei:
        composite_measures(None, prefix=CANARY_STR + "!")  # type: ignore[arg-type]
    assert _absent(CANARY_STR, ei.value)


@pytest.mark.parametrize("cls_name", ["Knob", "Ref"])
def test_knob_identifier_error_does_not_echo_value(cls_name) -> None:
    from traigent.knobs.bindings import Fixed, Knob, Ref

    bad = "SECRET_CANARY_7f3\n"
    with pytest.raises(ValueError) as ei:
        if cls_name == "Knob":
            Knob(name=bad, binding=Fixed(1))
        else:
            Ref(knob=bad)
    found = "SECRET_CANARY_7f3" in str(ei.value)
    assert not found
    assert f"{cls_name}." in str(ei.value)


UNICODE_CANARY = "CANARYé_ALICE"


def test_example_measure_metric_key_error_omits_key() -> None:
    from traigent.cloud.dtos import ExampleMeasure

    with pytest.raises(ValueError) as ei:
        ExampleMeasure({"example_id": "e", "metrics": {UNICODE_CANARY: 1.0}})
    assert _absent("CANARY", ei.value)
    assert "metric key" in str(ei.value)


def test_service_tvar_name_error_omits_name() -> None:
    from traigent.wrapper.service import TraigentService

    with pytest.raises(ValueError) as ei:
        TraigentService()._normalize_tvars(
            {UNICODE_CANARY: {"type": "float", "domain": {"range": [0.0, 1.0]}}}
        )
    assert _absent("CANARY", ei.value)
    assert "TVAR name" in str(ei.value)


def test_service_evaluation_kwarg_name_error_omits_name() -> None:
    from traigent.wrapper.service import TraigentService

    with pytest.raises(ValueError) as ei:
        TraigentService()._normalize_evaluation_kwarg_definition(
            {"name": UNICODE_CANARY, "type": "str", "domain": {"values": ["a"]}}
        )
    assert _absent("CANARY", ei.value)
    assert "kwarg name" in str(ei.value)


def test_metadata_metric_key_error_omits_key() -> None:
    from traigent.core.metadata_helpers import _validate_metric_entry

    with pytest.raises(ValueError) as ei:
        _validate_metric_entry(UNICODE_CANARY, 1.0, 0)
    assert _absent("CANARY", ei.value)


def test_measures_dict_key_errors_omit_key() -> None:
    from traigent.cloud.dtos import MeasuresDict

    with pytest.raises(ValueError) as ei:
        MeasuresDict({UNICODE_CANARY: 1.0})
    assert _absent("CANARY", ei.value)
    with pytest.raises(ValueError) as ei2:
        MeasuresDict()[UNICODE_CANARY] = 1.0
    assert _absent("CANARY", ei2.value)


def test_validator_measure_key_and_value_errors_omit_key() -> None:
    from traigent.cloud.validators import _validate_metric_entries

    with pytest.raises(ValueError) as ei:
        _validate_metric_entries({UNICODE_CANARY: 1.0}, "measure", "Measure")
    assert _absent("CANARY", ei.value)
    with pytest.raises(ValueError) as ei2:
        _validate_metric_entries({"CANARY_ok": [1]}, "measure", "Measure")
    assert _absent("CANARY", ei2.value)


CANARY_KEY = "CANARY_ALICE_HAS_DIABETES"


def test_agent_id_errors_omit_the_rejected_id() -> None:
    from traigent.metrics.agent_metrics import (
        AgentMetricsSummary,
        _ensure_valid_agent_ids,
    )

    bad = CANARY_KEY + "-x"
    with pytest.raises(ValueError, match="Invalid agent IDs") as ei:
        _ensure_valid_agent_ids([bad], "ctx")
    assert _absent(CANARY_KEY, ei.value)
    with pytest.raises(ValueError, match="Invalid agent_id") as ei:
        AgentMetricsSummary(agent_id=bad)
    assert _absent(CANARY_KEY, ei.value)


def test_non_numeric_metric_value_errors_omit_a_valid_key() -> None:
    """A valid metric key can still be customer content; value errors omit it."""
    from traigent.cloud.dtos import ExampleMeasure, MeasuresDict
    from traigent.core.metadata_helpers import _validate_metric_entry

    errors: list[BaseException] = []
    for build in (
        lambda: ExampleMeasure({"example_id": "e", "metrics": {CANARY_KEY: "text"}}),
        lambda: MeasuresDict({CANARY_KEY: True}),
        lambda: _validate_metric_entry(CANARY_KEY, "text", 0),
    ):
        try:
            build()
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(exc)
    md = MeasuresDict()
    with pytest.raises(TypeError) as ei:
        md[CANARY_KEY] = True
    errors.append(ei.value)
    assert len(errors) >= 4
    for err in errors:
        assert _absent(CANARY_KEY, err)


# --- Review blockers: class names, list values, TVAR inner name, /evaluate
# --- kwarg names, composite collisions, falsy agent ids -------------------

PRIVATE_CLASS = "PrivateName"
PRIVATE_METRIC = "private_metric"


def _private_key() -> object:
    return type(PRIVATE_CLASS, (), {})()


def test_non_string_key_errors_omit_class_name() -> None:
    from traigent.cloud.dtos import MeasuresDict
    from traigent.cloud.validators import _validate_metric_entries
    from traigent.core.metadata_helpers import _validate_metric_entry
    from traigent.wrapper.service import TraigentService

    key = _private_key()
    errors: list[BaseException] = []
    for build in (
        lambda: MeasuresDict({key: 1.0}),
        lambda: MeasuresDict().__setitem__(key, 1.0),
        lambda: _validate_metric_entries({key: 1.0}, "measure", "Measure"),
        lambda: _validate_metric_entry(key, 1.0, 0),  # type: ignore[arg-type]
        lambda: TraigentService()._normalize_evaluation_kwarg_definition(
            {"name": key, "type": "str", "domain": {"values": ["a"]}}
        ),
        lambda: TraigentService()._normalize_tvars(
            {key: {"type": "float", "domain": {"range": [0.0, 1.0]}}}
        ),
    ):
        with pytest.raises((ValueError, TypeError)) as ei:
            build()
        errors.append(ei.value)
    assert len(errors) == 6
    for err in errors:
        assert _absent(PRIVATE_CLASS, err)
        assert err.__context__ is None or _absent(PRIVATE_CLASS, err.__context__)


def test_non_numeric_value_errors_omit_key_and_type() -> None:
    from traigent.cloud.dtos import MeasuresDict

    class PrivateValue:
        pass

    for value in ([1], PrivateValue(), "text"):
        with pytest.raises(TypeError) as ei:
            MeasuresDict({PRIVATE_METRIC: value})
        assert _absent(PRIVATE_METRIC, ei.value)
        assert _absent("PrivateValue", ei.value)
        with pytest.raises(TypeError) as ei2:
            MeasuresDict()[PRIVATE_METRIC] = value
        assert _absent(PRIVATE_METRIC, ei2.value)
        assert _absent("PrivateValue", ei2.value)


def test_tvar_inner_name_is_validated() -> None:
    from traigent.wrapper.service import TraigentService

    svc = TraigentService()
    with pytest.raises(ValueError) as ei:
        svc._normalize_tvars(
            {
                "safe": {
                    "name": "private-name",
                    "type": "float",
                    "domain": {"range": [0.0, 1.0]},
                }
            }
        )
    assert _absent("private-name", ei.value)
    assert "TVAR name" in str(ei.value)


def test_evaluation_kwarg_rejection_response_omits_names_and_values() -> None:
    from traigent.hybrid.protocol import EvaluationKwargDefinition as EKD
    from traigent.wrapper.service import BadRequestError, TraigentService

    svc = TraigentService()
    declared = [EKD(name="x", type="int")]
    with pytest.raises(BadRequestError) as ei:
        svc._validate_effective_evaluation_kwargs(
            {"private_kwarg": "p", "x": "private-value"}, declared
        )
    rendered = str(ei.value) + repr(ei.value.details)
    assert "private_kwarg" not in rendered
    assert "private-value" not in rendered
    assert ei.value.details["invalid_key_count"] == 1
    assert ei.value.details["invalid_value_count"] == 1
    with pytest.raises(BadRequestError) as ei2:
        svc._validate_effective_evaluation_kwargs({"private_kwarg": 1}, None)
    assert "private_kwarg" not in str(ei2.value) + repr(ei2.value.details)


def test_composite_collision_error_omits_prefix_and_key() -> None:
    from traigent.knobs.runtime import CompositeRunResult, ResultKind
    from traigent.knobs.telemetry import merge_composite_measures

    run = CompositeRunResult(
        output=None, result_kind=ResultKind.NO_ACCEPT, measures={"rate": 1.0}
    )
    with pytest.raises(ValueError) as ei:
        merge_composite_measures({"privpfx_secret_metric": 1.0}, run, prefix="privpfx")
    assert _absent("privpfx", ei.value)
    assert _absent("secret_metric", ei.value)


@pytest.mark.parametrize("case", ["example_id", "metrics", "ior"])
def test_dto_type_errors_omit_class_name(case: str) -> None:
    from traigent.cloud.dtos import ExampleMeasure, MeasuresDict

    private = type("PrivateName", (), {})()
    exc_type: type[BaseException]
    if case == "example_id":
        exc_type = ValueError
        with pytest.raises(exc_type) as ei:
            ExampleMeasure({"example_id": private, "metrics": {}})
    elif case == "metrics":
        exc_type = ValueError
        with pytest.raises(exc_type) as ei:
            ExampleMeasure({"example_id": "e", "metrics": private})
    else:
        exc_type = TypeError
        with pytest.raises(exc_type) as ei:
            target = MeasuresDict()
            target |= private  # type: ignore[operator]
    assert "PrivateName" not in str(ei.value)


@pytest.mark.parametrize("bad", [0, 0.0, None, False, b"", ()])
def test_falsy_non_string_agent_id_is_rejected(bad: object) -> None:
    from traigent.metrics.agent_metrics import AgentMetricsSummary

    with pytest.raises(ValueError, match="Invalid agent_id"):
        AgentMetricsSummary(agent_id=bad)  # type: ignore[arg-type]


def test_empty_agent_id_remains_the_global_sentinel() -> None:
    from traigent.metrics.agent_metrics import AgentMetricsSummary

    assert AgentMetricsSummary(agent_id="").agent_id == ""
