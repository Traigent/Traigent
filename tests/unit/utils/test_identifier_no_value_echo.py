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
        lambda: ExampleMeasure(
            {"example_id": "e", "metrics": {CANARY_KEY: "text"}}
        ),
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
