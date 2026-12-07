"""Every caller-supplied number is checked on every way in, with fixed text.

One table: entry point x bad value class. A rejected value must never show up
(digits, class name, numpy type) in the exception text, its args, its
``__cause__``/``__context__`` chain or the captured log output, and an accepted
value must be a built-in number that cannot overflow later arithmetic.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from traigent.api.functions import override_config
from traigent.cloud.validators import validate_comparability_metadata
from traigent.core.cost_estimator import CostEstimator
from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema
from traigent.core.optimized_function import OptimizedFunction
from traigent.core.orchestrator import OptimizationOrchestrator
from traigent.core.stop_conditions import MaxTrialsStopCondition
from traigent.hooks.config import CostConstraints, HooksConfig
from traigent.hooks.validator import AgentInfo, AgentValidator
from traigent.invokers.batch import BatchInvoker
from traigent.invokers.local import LocalInvoker
from traigent.invokers.streaming import StreamingInvoker
from traigent.optimizers.batch_optimizers import MultiObjectiveBatchOptimizer
from traigent.optimizers.random import RandomSearchOptimizer
from traigent.tvl.models import BandTarget
from traigent.utils.exceptions import InvocationError
from traigent.utils.numeric_validation import validate_positive_int
from traigent.utils.validation import (
    NUMERIC_CAPS,
    Validators,
    validate_max_trials_value,
    validate_timeout_value,
)

CANARY = "987654321"
NAN = float("nan")
INF = float("inf")


class _Weird:
    """Caller-defined class whose repr/str would leak if echoed."""

    def __repr__(self) -> str:
        return f"_Weird{CANARY}"

    __str__ = __repr__


# Substrings that must never appear in any rejection text.
FORBIDDEN = (CANARY, "_Weird", "float64", "int64", "numpy")

# bad-value classes: id -> value
COMMON = {
    "nan": NAN,
    "pos_inf": INF,
    "neg_inf": -INF,
    "bool": True,
    "huge_int_308": 10**308,
    "huge_int_400": 10**400,
    "numpy_nan": np.float64("nan"),
    "numpy_inf": np.float64("inf"),
    "numeric_str": CANARY,
    "caller_class": _Weird(),
}
NEG = {"negative": -int(CANARY)}


def _classes(over_cap: object, *, negative: bool) -> dict[str, object]:
    out = dict(COMMON)
    out["over_cap"] = over_cap
    if negative:
        out.update(NEG)
    return out


TRIALS = _classes(int(CANARY), negative=True)
TRIALS["float_integral"] = 5.0
TIMEOUT = _classes(int(CANARY), negative=True)
COST = _classes(int(CANARY) * 1000, negative=True)
BOUNDS = _classes(int(CANARY) * 10**12, negative=False)
BOUNDS["neg_huge_int_308"] = -(10**308)
COVERAGE = _classes(int(CANARY), negative=True)
# max_total_examples normalises integral floats (5.0 -> 5), so that class is legal.
EXAMPLES = {k: v for k, v in TRIALS.items() if k != "float_integral"}

_AGENT = AgentInfo(
    name="a",
    file_path="a.py",
    configuration_space={"model": "gpt-4o", "max_tokens": 100},
    objectives=[],
    constraints=[],
)


def _schema(bounds=(0.0, 1.0)) -> ObjectiveSchema:
    return ObjectiveSchema.from_objectives(
        [
            ObjectiveDefinition(
                name="accuracy", orientation="maximize", weight=1.0, bounds=bounds
            )
        ]
    )


def _band_schema() -> ObjectiveSchema:
    return ObjectiveSchema.from_objectives(
        [
            ObjectiveDefinition(
                name="latency",
                orientation="band",
                weight=1.0,
                band=BandTarget(low=1.0, high=2.0),
            )
        ]
    )


def _rand(**kw) -> RandomSearchOptimizer:
    return RandomSearchOptimizer({"x": [0, 1]}, ["accuracy"], **kw)


def _estimator(max_trials) -> CostEstimator:
    return CostEstimator(MagicMock(is_mock_mode=False), max_trials, None)


def _estimator_examples(v) -> CostEstimator:
    return CostEstimator(MagicMock(is_mock_mode=False), 1, v)


def _estimator_examples_at_use(v) -> None:
    est = _estimator_examples(None)
    est._max_total_examples = v
    est.estimate_optimization_cost([1, 2, 3])


def _result_to_raise(result) -> None:
    if not result.is_valid:
        texts = [str(e) for e in result.errors]
        for err in result.errors:
            texts.append(str(getattr(err, "message", "")))
            texts.extend(getattr(err, "suggestions", []) or [])
        raise ValueError(" | ".join(texts))


def _validate_number_default(v) -> None:
    _result_to_raise(Validators.validate_number(v, "x"))


def _validate_number_bounded(v) -> None:
    _result_to_raise(Validators.validate_number(v, "x", 0.0, 1.0))


def _validate_positive_int(v) -> None:
    _result_to_raise(Validators.validate_positive_int(v, "x"))


def _cost_assign(field):
    def run(v) -> None:
        c = CostConstraints()
        setattr(c, field, v)

    return run


def _cost_validator_bypass(v) -> None:
    """Even a value poked past the dataclass is re-checked at use."""
    cfg = HooksConfig()
    cfg.constraints.cost.__dict__["max_cost_per_query"] = v
    AgentValidator(cfg)._validate_cost(_AGENT)


def _attr(obj_factory, name):
    def run(v) -> None:
        setattr(obj_factory(), name, v)

    return run


def _band_explicit(kind):
    def run(v) -> None:
        schema = _band_schema()
        if kind == "min":
            schema.normalize_value("latency", 1.5, min_val=v, max_val=1.0)
        elif kind == "max":
            schema.normalize_value("latency", 1.5, min_val=0.0, max_val=v)
        else:
            schema.normalize_value("latency", v)

    return run


# validate_number(v, "x") has no maximum: 10**308 fits a float and is legal there;
# everything else in COMMON is rejected.
_VALIDATE_NUMBER_NO_MAX = {k: v for k, v in COMMON.items() if k != "huge_int_308"}

ENTRY_POINTS: list[tuple[str, object, dict]] = [
    # max_trials
    ("validate_max_trials_value", validate_max_trials_value, TRIALS),
    ("random_ctor", lambda v: _rand(max_trials=v), TRIALS),
    ("random_set_max_trials", lambda v: _rand().set_max_trials(v), TRIALS),
    ("random_attr_assign", _attr(_rand, "max_trials"), TRIALS),
    (
        "orchestrator_setter",
        lambda v: OptimizationOrchestrator.max_trials.fset(SimpleNamespace(), v),
        TRIALS,
    ),
    ("stop_condition_ctor", MaxTrialsStopCondition, TRIALS),
    ("cost_estimator_ctor", _estimator, TRIALS),
    ("override_config_max_trials", lambda v: override_config(max_trials=v), TRIALS),
    # max_total_examples
    (
        "validate_positive_int_examples",
        lambda v: validate_positive_int("max_total_examples", v),
        EXAMPLES,
    ),
    (
        "override_config_examples",
        lambda v: override_config(max_total_examples=v),
        EXAMPLES,
    ),
    ("cost_estimator_examples_ctor", _estimator_examples, EXAMPLES),
    ("cost_estimator_examples_at_use", _estimator_examples_at_use, EXAMPLES),
    (
        "orchestrator_examples_setter",
        lambda v: OptimizationOrchestrator.max_total_examples.fset(
            SimpleNamespace(), v
        ),
        EXAMPLES,
    ),
    (
        "optimized_function_examples_assign",
        lambda v: OptimizedFunction.max_total_examples.fset(SimpleNamespace(), v),
        EXAMPLES,
    ),
    (
        "multi_objective_batch_optimizer_max_trials",
        lambda v: MultiObjectiveBatchOptimizer(
            {"x": [1, 2]}, ["accuracy"], max_trials=v
        ),
        TRIALS,
    ),
    # OptimizedFunction / Orchestrator assignment
    (
        "optimized_function_max_trials_assign",
        lambda v: OptimizedFunction.max_trials.fset(SimpleNamespace(), v),
        TRIALS,
    ),
    (
        "optimized_function_timeout_assign",
        lambda v: OptimizedFunction.timeout.fset(SimpleNamespace(), v),
        TIMEOUT,
    ),
    (
        "orchestrator_timeout_setter",
        lambda v: OptimizationOrchestrator.timeout.fset(SimpleNamespace(), v),
        TIMEOUT,
    ),
    # timeouts
    ("validate_timeout_value", validate_timeout_value, TIMEOUT),
    ("override_config_timeout", lambda v: override_config(timeout=v), TIMEOUT),
    ("local_invoker_ctor", lambda v: LocalInvoker(timeout=v), TIMEOUT),
    ("local_invoker_attr", _attr(LocalInvoker, "timeout"), TIMEOUT),
    ("batch_invoker_ctor", lambda v: BatchInvoker(batch_timeout=v), TIMEOUT),
    ("batch_invoker_attr", _attr(BatchInvoker, "batch_timeout"), TIMEOUT),
    ("streaming_invoker_ctor", lambda v: StreamingInvoker(chunk_timeout=v), TIMEOUT),
    ("streaming_invoker_attr", _attr(StreamingInvoker, "chunk_timeout"), TIMEOUT),
    # hook cost limits
    ("cost_ctor_per_query", lambda v: CostConstraints(max_cost_per_query=v), COST),
    ("cost_ctor_monthly", lambda v: CostConstraints(max_monthly_budget=v), COST),
    ("cost_attr_per_query", _cost_assign("max_cost_per_query"), COST),
    ("cost_attr_monthly", _cost_assign("max_monthly_budget"), COST),
    (
        "cost_from_dict",
        lambda v: HooksConfig.from_dict(
            {"constraints": {"cost": {"max_cost_per_query": v}}}
        ),
        COST,
    ),
    ("cost_validator_use_bypass", _cost_validator_bypass, COST),
    # objective bounds
    (
        "objective_ctor_low",
        lambda v: ObjectiveDefinition("a", "maximize", 1.0, bounds=(v, 1.0)),
        BOUNDS,
    ),
    (
        "objective_ctor_high",
        lambda v: ObjectiveDefinition("a", "maximize", 1.0, bounds=(0.0, v)),
        BOUNDS,
    ),
    (
        "objective_attr_assign",
        lambda v: setattr(
            ObjectiveDefinition("a", "maximize", 1.0, bounds=(0.0, 1.0)),
            "bounds",
            (0.0, v),
        ),
        BOUNDS,
    ),
    (
        "normalize_min_val",
        lambda v: _schema().normalize_value("accuracy", 0.5, min_val=v, max_val=1.0),
        BOUNDS,
    ),
    (
        "normalize_max_val",
        lambda v: _schema().normalize_value("accuracy", 0.5, min_val=0.0, max_val=v),
        BOUNDS,
    ),
    ("normalize_value", lambda v: _schema().normalize_value("accuracy", v), BOUNDS),
    ("band_path_min_val", _band_explicit("min"), BOUNDS),
    ("band_path_max_val", _band_explicit("max"), BOUNDS),
    ("band_path_value", _band_explicit("value"), BOUNDS),
    # coverage ratio
    (
        "coverage_ratio",
        lambda v: validate_comparability_metadata({"coverage_ratio": v}),
        COVERAGE,
    ),
    # shared validator helpers
    ("validate_number_default", _validate_number_default, _VALIDATE_NUMBER_NO_MAX),
    (
        "validate_number_bounded",
        _validate_number_bounded,
        _classes(int(CANARY), negative=True),
    ),
    (
        "validate_positive_int",
        _validate_positive_int,
        {
            "negative": -int(CANARY),
            "bool": True,
            "numeric_str": CANARY,
            "caller_class": _Weird(),
        },
    ),
]

ROWS = [
    pytest.param(fn, value, id=f"{name}-{cls}")
    for name, fn, classes in ENTRY_POINTS
    for cls, value in classes.items()
]


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in seen:
        seen.append(cur)
        cur = cur.__cause__ or cur.__context__
    return seen


@pytest.mark.parametrize(("fn", "value"), ROWS)
def test_bad_number_rejected_with_fixed_text(fn, value, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises((TypeError, ValueError, InvocationError)) as info:
        fn(value)
    assert not isinstance(info.value, (AssertionError, OverflowError))
    texts = []
    for exc in _chain(info.value):
        texts.append(str(exc))
        texts.extend(str(a) for a in exc.args)
    haystack = " ".join(texts).lower() + " " + caplog.text.lower()
    for needle in FORBIDDEN:
        assert needle.lower() not in haystack, f"{needle!r} leaked: {haystack[:200]}"


# --- valid boundary rows -------------------------------------------------------


def test_cap_table_values() -> None:
    assert NUMERIC_CAPS == {
        "max_trials": 1_000_000,
        "timeout_seconds": 86_400,
        "cost_limit_usd": 1e9,
        "objective_bound": 1e15,
        "max_total_examples": 10_000_000,
    }


def test_max_trials_cap_accepted_and_above_rejected() -> None:
    cap = NUMERIC_CAPS["max_trials"]
    assert _rand(max_trials=cap).max_trials == cap
    assert validate_max_trials_value(np.int64(7)) == 7
    assert type(validate_max_trials_value(np.int64(7))) is int
    with pytest.raises(ValueError, match="maximum supported value"):
        validate_max_trials_value(cap + 1)
    est = _estimator(cap)
    assert est._max_trials == cap


def test_timeout_cap_accepted() -> None:
    validate_timeout_value(NUMERIC_CAPS["timeout_seconds"])
    validate_timeout_value(0)
    assert override_config(timeout=np.float32(2.5))["timeout"] == 2.5
    assert type(override_config(max_trials=np.int64(3))["max_trials"]) is int
    with pytest.raises(ValueError):
        validate_timeout_value(NUMERIC_CAPS["timeout_seconds"] + 1)


def test_invoker_timeouts_accept_their_cap() -> None:
    assert LocalInvoker(timeout=3600).timeout == 3600
    assert BatchInvoker(batch_timeout=3600).batch_timeout == 3600
    assert StreamingInvoker(chunk_timeout=3600).chunk_timeout == 3600


def test_cost_limit_cap_accepted_and_numpy_converted() -> None:
    c = CostConstraints(max_cost_per_query=1e9, max_monthly_budget=np.int64(50))
    assert c.max_cost_per_query == 1e9
    assert type(c.max_monthly_budget) is int
    assert (
        type(CostConstraints(max_cost_per_query=np.float32(0.5)).max_cost_per_query)
        is float
    )
    c.max_cost_per_query = None
    assert c.max_cost_per_query is None
    c.max_cost_per_query = 0
    assert c.max_cost_per_query == 0


def test_objective_bounds_cap_accepted_numpy_survives_json() -> None:
    cap = NUMERIC_CAPS["objective_bound"]
    obj = ObjectiveDefinition("a", "maximize", 1.0, bounds=(-cap, cap))
    assert obj.bounds == (-cap, cap)
    obj = ObjectiveDefinition(
        "a", "maximize", 1.0, bounds=(np.float32(0.0), np.int64(10))
    )
    assert all(type(b) in (int, float) for b in obj.bounds)
    json.dumps(obj.to_dict())
    obj.bounds = (np.int64(1), np.float64(2.5))
    assert all(type(b) in (int, float) for b in obj.bounds)
    json.dumps(obj.to_dict())


def test_integer_bounds_cannot_overflow_normalize() -> None:
    cap = int(NUMERIC_CAPS["objective_bound"])
    schema = _schema(bounds=(-cap, cap))
    assert schema.normalize_value("accuracy", cap) == 1.0
    assert schema.normalize_value(
        "accuracy", 0, min_val=-cap, max_val=cap
    ) == pytest.approx(0.5)


def test_band_path_validates_bounds_before_returning() -> None:
    schema = _band_schema()
    assert schema.normalize_value("latency", 1.5, min_val=0.0, max_val=2.0) == 1.0
    with pytest.raises(ValueError):
        schema.normalize_value("latency", 1.5, min_val=0.0, max_val=NAN)


def test_band_completeness_error_does_not_echo_name() -> None:
    obj = ObjectiveDefinition(
        "secret_name_987654321", "band", 1.0, band=BandTarget(low=1.0, high=2.0)
    )
    obj.band.low = None
    schema = ObjectiveSchema(
        objectives=[obj],
        weights_sum=1.0,
        weights_normalized={obj.name: 1.0},
        schema_version="1.0.0",
    )
    with pytest.raises(ValueError) as info:
        schema.normalize_value(obj.name, 1.0)
    assert CANARY not in str(info.value)


def test_coverage_ratio_boundaries() -> None:
    assert validate_comparability_metadata({"coverage_ratio": 0})
    assert validate_comparability_metadata({"coverage_ratio": 1})


def test_validate_number_exact_for_huge_ints() -> None:
    assert Validators.validate_number(10**400, "x", 0, 10**401).is_valid
    assert not Validators.validate_number(10**402, "x", 0, 10**401).is_valid
    # Without an explicit maximum a float-overflowing int is still rejected.
    assert not Validators.validate_number(10**400, "x").is_valid
    assert Validators.validate_number(10**308, "x").is_valid


def test_max_total_examples_cap_boundary() -> None:
    cap = NUMERIC_CAPS["max_total_examples"]
    assert cap == 10_000_000
    assert validate_positive_int("max_total_examples", cap) == cap
    assert validate_positive_int("max_total_examples", 5.0) == 5
    with pytest.raises(ValueError, match="maximum supported value"):
        validate_positive_int("max_total_examples", cap + 1)
    assert _estimator_examples(cap)._max_total_examples == cap
    ns = SimpleNamespace()
    OptimizedFunction.max_total_examples.fset(ns, cap)
    OptimizedFunction.max_total_examples.fset(ns, None)
    OptimizedFunction.max_trials.fset(ns, NUMERIC_CAPS["max_trials"])
    OptimizedFunction.timeout.fset(ns, NUMERIC_CAPS["timeout_seconds"])
    OptimizationOrchestrator.timeout.fset(ns, 0)
