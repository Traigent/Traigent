"""Constraint expressions must not allocate operand-controlled amounts of memory."""

from __future__ import annotations

import os
import re
import time

import pytest
import yaml

from traigent.tvl.spec_loader import TVLValidationError, compile_constraint_expression


def _run(expr: str, config: dict | None = None) -> bool:
    return compile_constraint_expression(expr, label="t")(config or {}, {})


@pytest.mark.parametrize(
    "expr",
    [
        'len("x" * 400000000) > 0',
        "len([0] * 150000000) > 0",
        "len((0,) * 100000000) > 0",
        "len(100000000 * [0]) > 0",
        'len(("a" * 10) * 1000000) > 0',
        "len([[0] * 1000] * 1000000) > 0",
        'len("%99999999d" % 1) > 0',
        'len("%*d" % (99999999, 1)) > 0',
        "math.prod([9999999999] * 100000000) > 0",
    ],
)
def test_unbounded_allocation_rejected(expr: str) -> None:
    with pytest.raises(TVLValidationError):
        _run(expr)


def test_dynamic_operand_is_bounded_too() -> None:
    with pytest.raises(TVLValidationError):
        _run("len(name * 100000000) > 0", {"name": "x"})
    with pytest.raises(TVLValidationError):
        _run("len(name % 1) > 0", {"name": "%99999999d"})


def test_tvar_cannot_shadow_guard_helper() -> None:
    with pytest.raises(TVLValidationError):
        _run('len("x" * 100000000) > 0', {"__tvl_mul__": lambda a, b: [0]})


@pytest.mark.parametrize(
    "expr,config,expected",
    [
        ("params.a * params.b > 5", {"a": 2, "b": 4}, True),
        ("params.a * 2.5 == 5.0", {"a": 2}, True),
        ("params.a % 3 == 1", {"a": 7}, True),
        ('len("ab" * 3) == 6', {}, True),
        ("len([0] * 100) == 100", {}, True),
        ("len([0] * 0) == 0", {}, True),
        ("len([0] * -5) == 0", {}, True),
    ],
)
def test_legitimate_arithmetic_unchanged(expr, config, expected) -> None:
    assert _run(expr, config) is expected


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "expr",
    [
        "math.prod([math.prod([99999999999999999999] * 1000)] * 300) > 0",
        "math.prod([math.prod([math.prod([99999999999999999999] * 1000)] * 1000)] * 1000) > 0",
        "math.lcm(" + ", ".join(["9" * 500] * 3) + ") > 0",
        "math.prod([99999999999999999999] * 1000) > 0",
        "99999999999999999999999999999999999999999999 * 1 > 0 and "
        "(10000000000000000000000000000000000000000 * "
        + "9" * 1300
        + " * "
        + "9" * 1300
        + " * "
        + "9" * 1300
        + ") > 0",
    ],
)
def test_integer_growth_rejected_without_computing(expr: str) -> None:
    with pytest.raises(TVLValidationError):
        _run(expr)


def test_repetition_by_one_allowed_for_long_tvar_string() -> None:
    assert _run("len(s * 1) == 2000", {"s": "x" * 2000}) is True
    assert _run("len(s * 0) == 0", {"s": "x" * 2000}) is True


def test_math_constants_and_small_prod_still_work() -> None:
    assert _run("math.prod([2, 3, 4]) == 24") is True
    assert _run("math.lcm(4, 6) == 12") is True
    assert _run("math.pi > 3") is True


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "expr",
    [
        "len(sum([sum([[0]*1000]*1000, [])]*1000, [])) > 0",
        "len(sum([sum([(0,)*1000]*1000, ())]*1000, ())) > 0",
        "len([0]*1000 + [0]*1000) > 0",
        "len(" + " + ".join(["[0]*500"] * 4) + ") > 0",
        "len(sum([[0]*1000]*1000, [])) > 0",
        '"x"*1000 + "y"*1000 != ""',
        "sum([1000] * 2) > 0 and " + "9" * 1300 + " + " + "9" * 1300 + " > 0",
    ],
)
def test_concatenation_and_sum_growth_rejected(expr: str) -> None:
    with pytest.raises(TVLValidationError):
        _run(expr)


def test_small_sums_and_adds_still_work() -> None:
    assert _run("sum([1, 2, 3]) == 6") is True
    assert _run("sum([0.5, 0.25]) == 0.75") is True
    assert _run("sum([[1], [2]], []) == [1, 2]") is True
    assert _run("[1] + [2] == [1, 2]") is True
    assert _run('"a" + "b" == "ab"') is True
    assert _run("params.a + params.b == 5", {"a": 2, "b": 3}) is True


@pytest.mark.parametrize("op", ["+", "*", "%"])
def test_long_operator_chains_still_compile(op: str) -> None:
    # The base compiler handled 8000-term chains; the guard rewrite must too.
    assert _run(f" {op} ".join(["1"] * 8000) + " >= 0") is True


def test_absurdly_deep_expression_is_a_validation_error() -> None:
    with pytest.raises(TVLValidationError):
        _run(" + ".join(["1"] * 200000) + " >= 0")


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "expr",
    [
        'math.prod([1000, 1000, 100, "ab"]) > 0',
        'len(math.prod([1000, 1000, "ab"])) > 0',  # ~2 MB: no MemoryError masks it
        "len(math.prod([100, 100, 100, [0]])) > 0",  # ~8 MB
        "math.prod([10000, 10000, [0]]) > 0",
        "math.prod([[0], 100000000]) > 0",
    ],
)
def test_prod_and_lcm_reject_non_numeric_amplification(expr: str) -> None:
    with pytest.raises((TVLValidationError, TypeError)):
        _run(expr)


def test_lcm_rejects_sequence_operand_with_validation_error() -> None:
    with pytest.raises(TVLValidationError, match="requires integers"):
        _run('math.lcm(10, "ab") > 0')


def test_prod_semantics_preserved() -> None:
    assert _run("math.prod([2, 3.0, 4]) == 24.0") is True
    assert _run("math.prod([]) == 1") is True


# 2**4094: a literal just under the 4096-bit cap that additions grow past it.
_NEAR_CAP = "0x4" + "0" * 1023


def test_integer_add_growth_rejected_by_guarded_add() -> None:
    assert _run(f"({_NEAR_CAP} + {_NEAR_CAP}) > 0") is True
    with pytest.raises(TVLValidationError, match="bits"):
        _run(
            f"((({_NEAR_CAP} + {_NEAR_CAP}) + ({_NEAR_CAP} + {_NEAR_CAP})) + 1) + 1 > 0"
        )
    with pytest.raises(TVLValidationError, match="bits"):
        _run(f"(sum([{_NEAR_CAP}] * 12) + {_NEAR_CAP}) + 1 > 0")


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "literal",
    ["0x" + "f" * 15000, "0o" + "7" * 15000, "0b1" + "0" * 5000, "9" * 1300],
    ids=["hex", "octal", "binary", "decimal"],
)
def test_huge_integer_literal_rejected_at_compile(literal: str) -> None:
    for expr in (
        f"{literal} % 7 > 0",
        f"7 % {literal} > 0",
        f"math.gcd({literal}, 6) > 0",
        f"{literal} > 0",
    ):
        with pytest.raises(TVLValidationError, match="bits") as info:
            compile_constraint_expression(expr, label="t")
        assert len(str(info.value)) < 400


def test_integer_literal_at_cap_allowed() -> None:
    assert _run("32 == 32 and 0x" + "f" * 1024 + " > 0") is True


@pytest.mark.timeout(20)
def test_huge_integer_dict_key_is_validation_error() -> None:
    for expr in (
        "{0x" + "f" * 2000 + ": 1} == {}",
        "len({0b1" + "0" * 20000 + ": 1}) > 0",
    ):
        with pytest.raises(TVLValidationError):
            compile_constraint_expression(expr, label="t")


@pytest.mark.timeout(30)
@pytest.mark.parametrize("open_,close", [("[", "]"), ("(", ")"), ("{", "}")])
def test_hash_colliding_display_rejected_quickly(open_: str, close: str) -> None:
    modulus = 2**61 - 1
    items = ", ".join(str(modulus * i) for i in range(1, 2001))
    exprs = [f"len({open_}{items}{close}) > 0"]
    if open_ == "{":
        exprs.append(
            "len({" + ", ".join(f"{modulus * i}: 1" for i in range(1, 2001)) + "}) > 0"
        )
    for expr in exprs:
        with pytest.raises(TVLValidationError, match="elements"):
            compile_constraint_expression(expr, label="t")


def test_display_at_cap_allowed() -> None:
    items = ", ".join(str(i) for i in range(1024))
    assert _run(f"len([{items}]) == 1024") is True
    assert _run(f"len({{{items}}}) == 1024") is True


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "expr",
    [
        "[[[[0]*1000]*1000]*1000]*1000 == [[[[0]*1000]*1000]*1000]*1000",
        "len({(((((0,)*1000,)*1000,)*1000,)*1000,)}) > 0",
        "max([[[[0]*1000]*1000]*1000]*1000) is not None",
        "[0] in [[[[0]*1000]*1000]*1000]*1000",
        "[[0]*2]*2 == [[0, 0], [0, 0]]",
        "len([{1}] * 2) > 0",
    ],
)
def test_aliased_nested_repetition_rejected(expr: str) -> None:
    with pytest.raises(TVLValidationError):
        _run(expr)


def test_flat_repetition_and_single_nested_copy_allowed() -> None:
    assert _run("len([0]*1000) == 1000") is True
    assert _run("len([[0]] * 1) == 1") is True
    assert _run("len([[0]] * 0) == 0") is True


@pytest.mark.timeout(20)
@pytest.mark.parametrize("expr", ["-" * 100000 + "1 > 0", "not " * 100000 + "True"])
def test_parser_memory_error_is_a_validation_error(expr: str) -> None:
    with pytest.raises(TVLValidationError):
        compile_constraint_expression(expr, label="t")


def test_numpy_integers_do_not_skip_caps() -> None:
    np = pytest.importorskip("numpy")
    with pytest.raises(TVLValidationError):
        _run("len([0] * params.n) > 0", {"n": np.int64(2000)})
    with pytest.raises(TVLValidationError):
        _run("len(params.n * [0]) > 0", {"n": np.int64(2000)})
    assert _run("len([0] * params.n) == 5", {"n": np.int64(5)}) is True


# --- tvar-supplied operands (values that never pass the literal cap) --------

_BIG = 1 << 2_000_000  # 2M bits: far past the 4096-bit cap


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "expr",
    ["params.x % params.y > 0", "math.gcd(params.x, params.y) > 0"],
    ids=["mod", "gcd"],
)
def test_oversized_tvar_integer_operands_rejected_fast(expr: str) -> None:
    cfg = {"x": _BIG - 1, "y": (_BIG >> 1) - 3}
    with pytest.raises(TVLValidationError, match="4096 bits"):
        _run(expr, {"x": cfg["x"], "y": cfg["y"]})


def test_in_cap_tvar_integer_operands_still_work() -> None:
    cfg = {"x": (1 << 4000) + 7, "y": 1 << 3000}
    assert _run("params.x % params.y == 7", cfg) is True
    assert _run("math.gcd(params.x, params.y) == 1", cfg) is True
    assert _run("math.gcd(12, 18) == 6") is True


@pytest.mark.timeout(10)
def test_huge_keyerror_message_does_not_escape_as_valueerror() -> None:
    with pytest.raises(TVLValidationError, match="KeyError"):
        _run("{1: 2}[params.k] == 2", {"k": 1 << 20000})


@pytest.mark.timeout(10)
@pytest.mark.parametrize("kind", [str, bytes, bytearray])
def test_sum_over_string_rejected_without_walking_it(kind: type) -> None:
    with pytest.raises(TVLValidationError):
        _run("sum(params.s) == 0", {"s": kind(b"a" * 20_000_000)})


@pytest.mark.timeout(10)
def test_sum_stops_at_first_breach() -> None:
    with pytest.raises(TVLValidationError, match="bits"):
        _run("sum(params.s) > 0", {"s": [1 << 4097] + [1] * 1000})
    with pytest.raises(TVLValidationError, match="limited"):
        _run("sum(params.s, []) > 0", {"s": [[0] * 600] * 3})


def test_sum_semantics_preserved() -> None:
    assert _run("sum([1, 2, 3.5]) == 6.5") is True
    assert _run("sum([1, 2], 10) == 13") is True
    assert _run("len(sum([[1], [2]], [])) == 2") is True


def test_constraint_expression_length_capped() -> None:
    with pytest.raises(TVLValidationError, match="characters"):
        compile_constraint_expression("1 == 1 " + " " * (64 * 1024), label="t")
    assert _run("1 == 1") is True


# --- through the real load_tvl_spec path -------------------------------------

_SPEC = """tvl:
  module: probe.mod
tvl_version: "1.0"
tvars:
  - name: x
    type: int
    domain: [{x}]
    default: {x}
objectives:
  - name: accuracy
    direction: maximize
constraints:
  structural:
    - expr: "params.x % 7 >= 0"
"""


def _load(tmp_path, bits: int):
    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "spec.tvl.yml"
    path.write_text(_SPEC.format(x=hex((1 << bits) - 1)), encoding="utf-8")
    return load_tvl_spec(spec_path=path)


@pytest.mark.timeout(30)
def test_load_rejects_oversized_int_tvar_value(tmp_path) -> None:
    with pytest.raises(TVLValidationError, match="4096 bits"):
        _load(tmp_path, 1_000_000)
    with pytest.raises(TVLValidationError, match="4096 bits"):
        _load(tmp_path, 4097)


def test_load_accepts_int_tvar_at_cap(tmp_path) -> None:
    spec = _load(tmp_path, 4096)
    assert spec.constraints[0]({"x": (1 << 4096) - 1}, {}) is True


# --- float results of sum() are unchanged ------------------------------------


def test_sum_float_results_match_builtin() -> None:
    assert _run("sum([0.1] * 10) == 1.0") is True
    assert _run("sum([1e100, 1.0, -1e100]) == 1.0") is True
    assert _run("sum(params.w) == 1.0", {"w": [0.1] * 10}) is True


@pytest.mark.parametrize(
    "expr",
    ["sum([[1], [2]]) > 0", 'sum(["a", "b"]) > 0'],
)
def test_sum_of_sequences_without_sequence_start_rejected(expr: str) -> None:
    with pytest.raises(TVLValidationError):
        _run(expr)


# --- one 4096-bit limit everywhere -------------------------------------------

_CAP_MAX = (1 << 4096) - 1


def test_cap_sized_operands_are_consistent() -> None:
    cfg = {"x": _CAP_MAX}
    assert _run("params.x + 1 > 0", cfg) is True
    assert _run("params.x * 1 == params.x", cfg) is True
    assert _run("params.x * 0 == 0", cfg) is True
    assert _run("params.x - 1 > 0", cfg) is True
    assert _run(f"{hex(_CAP_MAX)} == params.x", cfg) is True
    with pytest.raises(TVLValidationError, match="bits"):
        _run("params.x * 2 > 0", cfg)
    with pytest.raises(TVLValidationError, match="bits"):
        _run("(params.x + 1) + 1 > 0", cfg)


# --- tvar / config value size caps -------------------------------------------


@pytest.mark.timeout(10)
def test_large_config_values_rejected_at_evaluation_entry() -> None:
    check = compile_constraint_expression("len(params.v) > 0", label="t")
    with pytest.raises(TVLValidationError, match="characters"):
        check({"v": "a" * (1024 * 1024 + 1)}, {})
    with pytest.raises(TVLValidationError, match="elements"):
        check({"v": [0] * (1024 * 1024 + 1)}, {})
    with pytest.raises(TVLValidationError, match="nested lists"):
        check({"v": [[0]] * 65537}, {})
    assert check({"v": "a" * (1024 * 1024)}, {}) is True
    assert check({"v": [0] * 2000}, {}) is True


@pytest.mark.timeout(10)
def test_shared_config_nodes_do_not_blow_up_entry_check() -> None:
    # 2**60 unfolded visits through 61 distinct-looking nodes: counted per
    # reference, so it is rejected quickly instead of being walked or skipped.
    node: list = [0]
    for _ in range(60):
        node = [node, node]
    check = compile_constraint_expression("len(params.v) > 0", label="t")
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="nested lists"):
        check({"v": node}, {})
    cyc: list = []
    cyc.append(cyc)
    with pytest.raises(TVLValidationError, match="nested lists"):
        check({"v": cyc}, {})
    assert time.perf_counter() - started < 5


_BASE = """tvl:
  module: probe.mod
tvl_version: "1.0"
tvars:
  - name: x
    type: int
    domain: [1, 2]
    default: 1
{extra}objectives:
  - name: accuracy
    direction: maximize
constraints:
  structural:
    - expr: "params.x >= 0"
"""


def _load_text(tmp_path, text: str):
    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "spec.tvl.yml"
    path.write_text(text, encoding="utf-8")
    return load_tvl_spec(spec_path=path)


def _tvar_with_meta(meta_yaml: str) -> str:
    """A spec whose first tvar carries an extra ``meta`` entry (in the walked section)."""
    return _BASE.format(extra="").replace(
        "    default: 1\n", "    default: 1\n" + meta_yaml, 1
    )


@pytest.mark.timeout(10)
def test_aliased_spec_loads_quickly(tmp_path) -> None:
    # An aliased tvar value is counted once per reference: 2**39 unfolded
    # visits is rejected fast, it is not skipped as "already seen".
    lines = ["    meta:", "      l0: &l0 [a, b, c, d, e, f, g, h, i, j]"]
    lines += [f"      l{i}: &l{i} [*l{i - 1}, *l{i - 1}]" for i in range(1, 40)]
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="nested lists"):
        _load_text(tmp_path, _tvar_with_meta("\n".join(lines) + "\n"))
    assert time.perf_counter() - started < 5


@pytest.mark.timeout(10)
def test_self_referencing_alias_spec_loads_or_fails_quickly(tmp_path) -> None:
    try:
        spec = _load_text(tmp_path, _tvar_with_meta("    meta: &a [*a]\n"))
    except TVLValidationError:
        return
    assert spec.constraints[0]({"x": 1}, {}) is True


@pytest.mark.timeout(10)
def test_tvar_value_over_nested_cap_rejected(tmp_path) -> None:
    big = (
        "  - name: z\n    type: str\n    domain: ["
        + ",".join(f"[{i}]" for i in range(70000))
        + "]\n    default: q\n"
    )
    with pytest.raises(TVLValidationError, match="nested lists"):
        _load_text(tmp_path, _BASE.format(extra=big))
    long = "  - name: z\n    type: str\n    domain: [" + "a" * (1024 * 1024 + 1)
    long += "]\n    default: q\n"
    with pytest.raises(TVLValidationError, match="characters"):
        _load_text(tmp_path, _BASE.format(extra=long))


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "scalar",
    [
        "9" * 5000,
        "0x" + "f" * 1100,
        "0" + "7" * 1400,
        "0b1" + "0" * 4096,
        "190:" + ":".join(["59"] * 4000),
        "1" + "_0" * 3000,
    ],
    ids=["decimal", "hex", "octal", "binary", "sexagesimal", "underscored"],
)
def test_huge_yaml_int_scalars_rejected_while_parsing(tmp_path, scalar: str) -> None:
    # Placed in a section the post-parse walk never visits: the loader refuses.
    extra = f"metadata:\n  n: {scalar}\n"
    with pytest.raises(TVLValidationError, match="4096 bits"):
        _load_text(tmp_path, _BASE.format(extra=extra))


@pytest.mark.timeout(10)
def test_yaml_int_at_exactly_cap_accepted(tmp_path) -> None:
    for literal in (hex(_CAP_MAX), bin(_CAP_MAX), str(_CAP_MAX)):
        spec = _load_text(tmp_path, _BASE.format(extra=f"metadata:\n  n: {literal}\n"))
        assert spec.constraints[0]({"x": 1}, {}) is True


@pytest.mark.timeout(10)
def test_environment_overlay_huge_int_rejected(tmp_path) -> None:
    text = _BASE.format(extra="").replace(
        "objectives:",
        "environments:\n  prod:\n    overrides:\n      defaults:\n        x: "
        + hex((1 << 4100) - 1)
        + "\nobjectives:",
    )
    with pytest.raises(TVLValidationError, match="4096 bits"):
        _load_text(tmp_path, text)


# --- unfolded-size accounting (aliases count per reference) -------------------


def _dual_chain_spec(depth: int) -> str:
    """Two distinct doubling chains: one is the domain, the other the default."""
    lines = ["tvl:\n  module: probe.mod", 'tvl_version: "1.0"', "metadata:"]
    for name in "xy":
        lines.append(f"  {name}0: &{name}0 [0]")
        lines += [
            f"  {name}{i}: &{name}{i} [*{name}{i - 1}, *{name}{i - 1}]"
            for i in range(1, depth + 1)
        ]
    lines.append(
        f"""tvars:
  - name: v
    type: enum
    domain: [*x{depth}]
    default: *y{depth}
objectives:
  - name: accuracy
    direction: maximize
constraints:
  structural:
    - expr: "params.x == params.y"
"""
    )
    return "\n".join(lines)


@pytest.mark.timeout(20)
@pytest.mark.parametrize("depth", [60, 200])
def test_dual_doubling_chains_rejected_fast(tmp_path, depth: int) -> None:
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="nested lists"):
        _load_text(tmp_path, _dual_chain_spec(depth))
    assert time.perf_counter() - started < 5


@pytest.mark.timeout(10)
def test_flat_two_thousand_value_domain_loads(tmp_path) -> None:
    domain = ", ".join(f"m{i}" for i in range(2000))
    extra = f"  - name: z\n    type: enum\n    domain: [{domain}]\n    default: m0\n"
    spec = _load_text(tmp_path, _BASE.format(extra=extra))
    assert spec.constraints[0]({"x": 1, "z": "m5"}, {}) is True
    check = compile_constraint_expression("len(params.v) == 2000", label="t")
    assert check({"v": [f"m{i}" for i in range(2000)]}, {}) is True


@pytest.mark.timeout(10)
def test_aliases_of_a_large_string_are_counted_per_reference(tmp_path) -> None:
    big = "a" * (1024 * 1024)
    refs = ", ".join(["*s"] * 500)
    extra = (
        f"  - name: z\n    type: str\n    domain: [&s {big}, {refs}]\n    default: q\n"
    )
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="characters"):
        _load_text(tmp_path, _BASE.format(extra=extra))
    assert time.perf_counter() - started < 5
    check = compile_constraint_expression("len(params.v) > 0", label="t")
    with pytest.raises(TVLValidationError, match="characters"):
        check({"v": [big, big]}, {})


# --- every load path is bounded (mutation-killing) ----------------------------


@pytest.mark.timeout(10)
def test_environment_overlay_oversized_value_rejected(tmp_path) -> None:
    # Only the overlay is oversized.
    text = _BASE.format(extra="").replace(
        "objectives:",
        "environments:\n  prod:\n    overrides:\n      defaults:\n        x: "
        + "a" * (1024 * 1024 + 1)
        + "\nobjectives:",
    )
    # The whole document is bounded at load, overlay included, with or without
    # an active environment.
    with pytest.raises(TVLValidationError, match="characters"):
        _load_text(tmp_path, text)
    with pytest.raises(TVLValidationError, match="characters"):
        _load_text(tmp_path, text)


@pytest.mark.timeout(10)
def test_extends_base_spec_is_loaded_with_bounded_loader(tmp_path) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    (tmp_path / "base.tvl.yml").write_text(
        "metadata:\n  n: " + hex((1 << 4100) - 1) + "\n", encoding="utf-8"
    )
    child = tmp_path / "child.tvl.yml"
    child.write_text(
        "extends: ./base.tvl.yml\n" + _BASE.format(extra=""), encoding="utf-8"
    )
    with pytest.raises(TVLValidationError, match="4096 bits"):
        load_tvl_spec(spec_path=child)


@pytest.mark.timeout(10)
def test_oversized_dict_key_rejected(tmp_path) -> None:
    key = "k" * (1024 * 1024 + 1)
    with pytest.raises(TVLValidationError, match="characters"):
        _load_text(tmp_path, _tvar_with_meta(f"    meta:\n      ? {key}\n      : 1\n"))
    with pytest.raises(TVLValidationError, match="characters"):
        compile_constraint_expression("len(params.v) > 0", label="t")(
            {"v": {key: 1}}, {}
        )


def _assert_merge_bomb_is_harmless(tmp_path, text: str, seconds: float) -> None:
    """The document is refused, or it loads fast without the repeated pairs.

    PyYAML up to 6.0.3 copies every merged pair, so the loader must refuse the
    document. Later versions keep each pair once, so nothing grows.
    """
    started = time.perf_counter()
    try:
        _load_text(tmp_path, text)
    except TVLValidationError as exc:
        assert "merge keys" in str(exc)
    else:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        loader = yaml.SafeLoader("")
        metadata = next(v for k, v in node.value if k.value == "metadata")
        last = metadata.value[-1][1]
        loader.flatten_mapping(last)
        assert len(last.value) < 100
    assert time.perf_counter() - started < seconds


@pytest.mark.timeout(30)
def test_yaml_merge_key_doubling_bomb_rejected_fast(tmp_path) -> None:
    lines = ["  m0: &m0 {k0: 0}"]
    lines += [
        f"  m{i}: &m{i} {{<<: [*m{i - 1}, *m{i - 1}], k{i}: 0}}" for i in range(1, 21)
    ]
    extra = "metadata:\n" + "\n".join(lines) + "\n"
    _assert_merge_bomb_is_harmless(tmp_path, _BASE.format(extra=extra), 5)


@pytest.mark.timeout(10)
def test_ordinary_merge_keys_still_load(tmp_path) -> None:
    extra = "metadata:\n  a: &a {p: 1, q: 2}\n  b:\n    <<: *a\n    r: 3\n"
    assert _load_text(tmp_path, _BASE.format(extra=extra)) is not None


@pytest.mark.timeout(20)
def test_cli_uses_bounded_yaml_loader(tmp_path, monkeypatch, capsys) -> None:
    from traigent.tvl.__main__ import main

    # In a tvar default, where the CLI's own schema pass would meet the huge int.
    scalar = "1" + ":0" * 150000
    path = tmp_path / "spec.tvl.yml"
    path.write_text(
        _BASE.format(extra="").replace("default: 1\n", f"default: {scalar}\n")
    )
    monkeypatch.setattr("sys.argv", ["python -m traigent.tvl", str(path)])
    started = time.perf_counter()
    assert main() == 1
    err = capsys.readouterr().err
    assert "4096 bits" in err
    assert "Unexpected error" not in err
    assert time.perf_counter() - started < 5


# --- aliases are bounded at every load, merge keys per reference --------------


def _chain(name: str, depth: int, indent: str = "  ") -> list[str]:
    lines = [f"{indent}{name}0: &{name}0 [0]"]
    lines += [
        f"{indent}{name}{i}: &{name}{i} [*{name}{i - 1}, *{name}{i - 1}]"
        for i in range(1, depth + 1)
    ]
    return lines


@pytest.mark.timeout(20)
def test_merge_list_repeating_one_large_source_rejected_fast(tmp_path) -> None:
    lines = ["  m0: &m0 {k0: 0}"]
    lines += [
        f"  m{i}: &m{i} {{<<: [*m{i - 1}, *m{i - 1}], k{i}: 0}}" for i in range(1, 16)
    ]
    lines.append("  bomb:\n    <<: [" + ", ".join(["*m15"] * 2000) + "]")
    extra = "metadata:\n" + "\n".join(lines) + "\n"
    _assert_merge_bomb_is_harmless(tmp_path, _BASE.format(extra=extra), 1)


@pytest.mark.timeout(20)
def test_cli_aliased_tvar_default_rejected_fast(tmp_path, monkeypatch, capsys) -> None:
    from traigent.tvl.__main__ import main

    text = _BASE.format(extra="").replace(
        "tvars:", "metadata:\n" + "\n".join(_chain("y", 30)) + "\ntvars:"
    )
    text = text.replace("default: 1\n", "default: *y30\n")
    path = tmp_path / "spec.tvl.yml"
    path.write_text(text)
    monkeypatch.setattr("sys.argv", ["python -m traigent.tvl", str(path)])
    started = time.perf_counter()
    assert main() == 1
    err = capsys.readouterr().err
    assert time.perf_counter() - started < 1
    assert "nested lists" in err
    assert len(err) < 2000


def _dict_dag(depth: int, indent: str = "  ") -> list[str]:
    """A doubling DAG of mappings: ``d{depth}`` unfolds to 2**depth leaves."""
    lines = [f"{indent}d0: &d0 {{x: 1}}"]
    lines += [
        f"{indent}d{i}: &d{i} {{l: *d{i - 1}, r: *d{i - 1}}}"
        for i in range(1, depth + 1)
    ]
    return lines


@pytest.mark.timeout(60)
def test_environment_overlay_aliased_dag_rejected_fast(tmp_path) -> None:
    # Base and overlay both carry the DAG in ``metadata``, so the overlay merge
    # would walk it once per reference.
    text = _BASE.format(extra="").replace(
        "objectives:",
        "metadata: *d22\nenvironments:\n  prod:\n    metadata: *d22\nobjectives:",
    )
    text = "dag:\n" + "\n".join(_dict_dag(22)) + "\n" + text
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="nested lists"):
        _load_text(tmp_path, text)
    assert time.perf_counter() - started < 1


@pytest.mark.timeout(60)
def test_extends_base_with_aliased_dag_rejected_fast(tmp_path) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    dag = "dag:\n" + "\n".join(_dict_dag(22)) + "\nmetadata: *d22\n"
    (tmp_path / "base.tvl.yml").write_text(dag, encoding="utf-8")
    child = tmp_path / "child.tvl.yml"
    child.write_text(
        "extends: ./base.tvl.yml\n" + dag + _BASE.format(extra=""), encoding="utf-8"
    )
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="nested lists"):
        load_tvl_spec(spec_path=child)
    assert time.perf_counter() - started < 1


@pytest.mark.timeout(20)
def test_validate_tvl_schema_truncates_value_reprs() -> None:
    from traigent.tvl.spec_loader import validate_tvl_schema

    value: list = [0]
    for _ in range(30):
        value = [value, value]
    data = {"tvars": [{"name": "x", "type": "int", "domain": [1, 2], "default": value}]}
    started = time.perf_counter()
    issues = validate_tvl_schema(data)
    assert time.perf_counter() - started < 1
    assert issues
    assert all(len(issue) < 1000 for issue in issues)


@pytest.mark.timeout(20)
def test_derived_constraint_error_truncates_expression() -> None:
    from traigent.tvl.spec_loader import _short

    assert len(_short("x" * 100000)) < 100


@pytest.mark.timeout(20)
def test_many_aliases_of_one_large_expression_rejected_fast(tmp_path) -> None:
    expr = "params.x >= 0 and " * 3300 + "params.x >= 0"  # ~59 KB, under the cap
    assert len(expr) < 64 * 1024
    items = "\n".join(["    - expr: &e " + repr(expr)] + ["    - expr: *e"] * 159)
    text = _BASE.format(extra="").replace('    - expr: "params.x >= 0"', items)
    started = time.perf_counter()
    with pytest.raises(TVLValidationError, match="characters"):
        _load_text(tmp_path, text)
    assert time.perf_counter() - started < 1


@pytest.mark.timeout(60)
def test_total_element_budget_across_config_values_rejected() -> None:
    # Three values of ~1M unfolded visits each (shared 1000x1000 rows): each is
    # within the per-value cap, together they exceed the 2097152 total budget.
    row = [0] * 1000
    big = [row] * 1000
    check = compile_constraint_expression("len(params.a) > 0", label="t")
    assert check({"a": big}, {}) is True
    assert check({"a": big, "b": big}, {}) is True
    with pytest.raises(TVLValidationError, match="in total"):
        check({"a": big, "b": big, "c": big}, {})


@pytest.mark.timeout(20)
def test_registry_file_alias_bomb_rejected_fast(tmp_path) -> None:
    from traigent.tvl.registry import FileRegistryResolver

    (tmp_path / "models.yaml").write_text(
        "a0: &a0 [0]\n"
        + "\n".join(f"a{i}: &a{i} [*a{i - 1}, *a{i - 1}]" for i in range(1, 31))
        + "\nitems: *a30\n"
    )
    resolver = FileRegistryResolver(tmp_path)
    started = time.perf_counter()
    with pytest.raises((TVLValidationError, ValueError)):
        resolver.resolve("models")
    assert time.perf_counter() - started < 1


@pytest.mark.timeout(60)
def test_fragment_file_merge_bomb_rejected_fast(tmp_path) -> None:
    from traigent.runtime.tvl_fragment import RuntimeRequirementError, load_fragment

    lines = ["m0: &m0 {k0: 0}"]
    lines += [
        f"m{i}: &m{i} {{<<: [*m{i - 1}, *m{i - 1}], k{i}: 0}}" for i in range(1, 23)
    ]
    path = tmp_path / "frag.yaml"
    path.write_text("\n".join(lines) + "\n")
    started = time.perf_counter()
    with pytest.raises(RuntimeRequirementError):
        load_fragment(path)
    assert time.perf_counter() - started < 1


# --- review follow-ups: merge scope, message truncation, labels, lazy import ----


@pytest.mark.timeout(30)
def test_flat_mapping_without_merge_key_over_cap_still_loads() -> None:
    from traigent.tvl.spec_loader import _safe_load_yaml

    text = "m: {" + ", ".join(f"k{i}: 0" for i in range(70000)) + "}\n"
    assert len(_safe_load_yaml(text)["m"]) == 70000
    merged = "a: &a {" + ", ".join(f"k{i}: 0" for i in range(40000)) + "}\n"
    merged += "b:\n  <<: [*a, *a]\n  z: 1\n"
    with pytest.raises(TVLValidationError, match="merge keys"):
        _safe_load_yaml(merged)


@pytest.mark.timeout(20)
def test_derived_constraint_error_message_is_truncated(tmp_path) -> None:
    spec = _BASE.format(extra="").replace(
        "constraints:\n",
        'constraints:\n  derived:\n    - require: "import os; ' + "x" * 5000 + '"\n',
        1,
    )
    with pytest.raises(TVLValidationError) as info:
        _load_text(tmp_path, spec)
    assert "derived constraint" in str(info.value)
    assert len(str(info.value)) < 400


def _big_string_yaml(prefix: str) -> str:
    # 600 KB of text (under the 1 MiB text cap) whose alias unfolds to 1.2 M chars
    return prefix + "[&S '" + "x" * (600 * 1024) + "', *S]\n"


@pytest.mark.timeout(30)
def test_document_breach_names_its_source(tmp_path) -> None:
    import traigent.tvl.spec_loader as sl
    from traigent.runtime import tvl_fragment
    from traigent.tvl.registry import FileRegistryResolver

    meta = _BASE.format(extra="").replace(
        "tvl_version",
        "metadata:\n  note: " + _big_string_yaml("").rstrip("\n") + "\ntvl_version",
        1,
    )
    with pytest.raises(
        TVLValidationError, match="in the TVL document, section 'metadata'"
    ):
        _load_text(tmp_path, meta)

    (tmp_path / "models.yaml").write_text(_big_string_yaml("items: "))
    with pytest.raises(TVLValidationError, match="in the registry file"):
        FileRegistryResolver(tmp_path).resolve("models")

    real = sl._safe_load_yaml
    seen: list[str] = []

    def spy(text, **kw):
        seen.append(kw.get("source", ""))
        return real(text, **kw)

    frag = tmp_path / "frag.yaml"
    frag.write_text("k: 1\n")  # the 64 KiB file cap fires first on big input
    sl._safe_load_yaml = spy
    try:
        with pytest.raises(tvl_fragment.RuntimeRequirementError):
            tvl_fragment.load_fragment(frag)
    finally:
        sl._safe_load_yaml = real
    assert seen == ["the fragment"]
    with pytest.raises(TVLValidationError, match="in the fragment"):
        real(_big_string_yaml("k: "), source="the fragment")


def _run_cli(tmp_path, text: str) -> str:
    import subprocess
    import sys

    path = tmp_path / "spec.tvl.yml"
    path.write_text(text, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "traigent.tvl", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return proc.stderr


@pytest.mark.timeout(120)
def test_huge_tvar_type_and_name_give_bounded_cli_output(tmp_path) -> None:
    huge = "T" * 900_000
    bad_type = _BASE.format(extra="").replace("type: int", f"type: {huge}", 1)
    err = _run_cli(tmp_path, bad_type)
    assert err and len(err) < 5000
    bad_name = _BASE.format(extra="").replace("name: x\n", f"name: {huge}\n", 1)
    bad_name = bad_name.replace("default: 1", "default: 7", 1)
    err = _run_cli(tmp_path, bad_name)
    assert err and len(err) < 5000


def test_import_runtime_does_not_import_spec_loader() -> None:
    import subprocess
    import sys

    code = (
        "import sys, traigent.runtime; "
        "sys.exit(1 if 'traigent.tvl.spec_loader' in sys.modules else 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr


def _aliased_sections(n: int, rows: int = 1000) -> str:
    """Document whose ``n`` top-level sections each alias one ~1M-visit node.

    Each section fits the per-value cap on its own; together they breach the
    document total.
    """
    head = "a: &a [" + ",".join(["0"] * 1000) + "]\n"
    head += "b: &b [" + ",".join(["*a"] * rows) + "]\n"
    return head + "".join(f"c{i}: *b\n" for i in range(n))


def _count_visit_work(monkeypatch) -> list[int]:
    """Count element visits made by ``_check_value_size`` (work, not wall clock).

    Each call spends from its ``total_budget``; the sum of what every call spent
    is the work done, independent of machine load.
    """
    from traigent.tvl import spec_loader

    real = spec_loader._check_value_size
    spent = [0]

    def counting(value, *args, **kwargs):
        # An unbudgeted walk is still work: give it a budget it cannot exhaust
        # (same behaviour) so its visits are counted too.
        budget = kwargs.get("total_budget")
        if budget is None:
            budget = kwargs["total_budget"] = [1 << 62]
        before = budget[0]
        try:
            return real(value, *args, **kwargs)
        finally:
            spent[0] += before - budget[0]

    monkeypatch.setattr(spec_loader, "_check_value_size", counting)
    return spent


def _assert_bounded_walk_work(spent: list[int]) -> None:
    from traigent.tvl.spec_loader import _MAX_SPEC_TOTAL_ELEMENT_VISITS

    # One document walk plus ONE shared-budget labelling pass, each bounded by
    # the total budget (plus one overshooting visit). A per-section re-walk costs
    # about a million visits per section, i.e. far more than this.
    assert 0 < spent[0] <= 2 * (_MAX_SPEC_TOTAL_ELEMENT_VISITS + 1), spent[0]


@pytest.mark.timeout(10)
@pytest.mark.parametrize("sections", [40, 200])
def test_section_labelling_does_not_rewalk_each_section(
    sections: int, monkeypatch
) -> None:
    from traigent.tvl.spec_loader import _safe_load_yaml

    text = _aliased_sections(sections)
    spent = _count_visit_work(monkeypatch)
    with pytest.raises(TVLValidationError, match="limited to") as exc_info:
        _safe_load_yaml(text)
    assert "section '" not in str(exc_info.value)
    _assert_bounded_walk_work(spent)


@pytest.mark.timeout(10)
@pytest.mark.parametrize("sections", [40, 200])
def test_load_tvl_spec_aliased_sections_rejected_fast(
    tmp_path, sections: int, monkeypatch
) -> None:
    text = _BASE.format(extra="") + _aliased_sections(sections)
    spent = _count_visit_work(monkeypatch)
    with pytest.raises(TVLValidationError, match="limited to") as exc_info:
        _load_text(tmp_path, text)
    assert "section '" not in str(exc_info.value)
    _assert_bounded_walk_work(spent)


@pytest.mark.timeout(30)
def test_single_breaching_section_is_still_named(monkeypatch) -> None:
    from traigent.tvl.spec_loader import _safe_load_yaml

    # Only ``big`` is over the per-value cap (1100 x 1001 visits); it is named
    # even though other sections precede and follow it.
    text = (
        "a: &a [" + ",".join(["0"] * 1000) + "]\n"
        "small: [1, 2]\n"
        "big: [" + ",".join(["*a"] * 1100) + "]\n"
        "after: [3]\n"
    )
    spent = _count_visit_work(monkeypatch)
    with pytest.raises(TVLValidationError, match=r"TVL document, section 'big'"):
        _safe_load_yaml(text)
    # Its own, tighter bound: the document walk stops at the per-value cap
    # (_MAX_SPEC_ELEMENT_VISITS + 1) and the labelling pass reaches ``big`` and
    # stops at the same cap, so a correct run spends 2,098,156 visits. Re-walking
    # the breaching section before labelling it pushes this past the bound (the
    # small sections add too few visits to matter; the shared-budget tests cover them).
    from traigent.tvl.spec_loader import _MAX_SPEC_ELEMENT_VISITS

    assert 0 < spent[0] <= 2 * (_MAX_SPEC_ELEMENT_VISITS + 1) + 4096, spent[0]


@pytest.mark.timeout(30)
def test_shared_total_breach_names_tvar_definitions_and_config_values() -> None:
    row = [0] * 1000
    big = [row] * 1000
    check = compile_constraint_expression("len(params.a) > 0", label="t")
    with pytest.raises(
        TVLValidationError,
        match="Tvar definitions and configuration values are limited to "
        "2097152 elements in total",
    ):
        check({"a": big, "b": big, "c": big}, {})

    from traigent.tvl.spec_loader import _reject_oversized_spec_values

    with pytest.raises(
        TVLValidationError,
        match="Tvar definitions and configuration values are limited to "
        "2097152 elements in total",
    ):
        _reject_oversized_spec_values({"tvars": {"a": big, "b": big, "c": big}})


@pytest.mark.timeout(10)
def test_unsupported_tvar_type_error_bounds_name_and_type(tmp_path) -> None:
    # validate_schema=False skips the structural type check, so the parser's own
    # unsupported-type error is the one raised; it must not echo huge names.
    from traigent.tvl.spec_loader import load_tvl_spec

    text = _BASE.format(extra="").replace("type: int", "type: " + "Z" * 5000)
    text = text.replace("name: x", "name: " + "N" * 5000)
    path = tmp_path / "spec.tvl.yml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(TVLValidationError, match="unsupported type") as info:
        load_tvl_spec(spec_path=path, validate_schema=False)
    assert len(str(info.value)) < 400


@pytest.mark.timeout(60)
def test_per_value_messages_are_not_worded_as_totals() -> None:
    from traigent.tvl.spec_loader import _check_values_size

    cases = {
        "String values in a tvar or configuration value are limited to": [
            "x" * 1_100_000
        ],
        "A tvar or configuration value is limited to 65536 nested": [
            [[] for _ in range(70_000)]
        ],
        "A tvar or configuration value is limited to 1048576 elements": [
            list(range(1_100_000))
        ],
    }
    for expected, values in cases.items():
        with pytest.raises(TVLValidationError) as exc_info:
            _check_values_size(values, check_ints=False)
        text = str(exc_info.value)
        assert expected in text, text
        assert "definitions and configuration values" not in text, text
        assert "elements in total" not in text, text
    row = [0] * 1000
    big = [row] * 1000
    with pytest.raises(
        TVLValidationError,
        match="Tvar definitions and configuration values are limited to "
        "2097152 elements in total",
    ):
        _check_values_size([big, big, big], check_ints=False)


_HUGE = "Z" * 20_000
# YAML implicit mapping keys are limited to 1024 characters by the parser.
_LONG_KEY = "Z" * 1000
_HUGE_LOWER = "z" * 20_000  # directions are lower-cased before they are echoed
_ECHO_SPECS = {
    "legacy_param_type": f"configuration_space:\n  p:\n    type: {_HUGE}\n",
    "legacy_param_name": f"configuration_space:\n  {_LONG_KEY}:\n    type: int\n",
    "legacy_param_nomap": f"configuration_space:\n  {_LONG_KEY}: 3\n",
    "legacy_param_notype": f"configuration_space:\n  {_LONG_KEY}:\n    foo: 1\n",
    "objective_direction_list": f"objectives:\n  - name: a\n    direction: {_HUGE}\n",
    "objective_direction_dict": f"objectives:\n  {_HUGE[:50]}:\n    direction: {_HUGE}\n",
    "constraint_type": f"constraints:\n  - type: {_HUGE}\n    rule: 'True'\n",
    "environment_missing": "environments:\n  dev: {}\n",
    "band_test": (
        f"objectives:\n  - name: a\n    band:\n      target: [1, 2]\n"
        f"      test: {_HUGE}\n"
    ),
    "extends_path": f"extends: {_HUGE}\n",
    "constraint_id": (
        f"constraints:\n  - id: {_HUGE}\n    type: conditional\n    when: 1\n"
    ),
    "range_name": (
        f"configuration_space:\n  {_LONG_KEY}:\n    type: float\n    range: bad\n"
    ),
    "cvar_name": (
        f"tvl:\n  module: m\ncvars:\n  - name: {_HUGE}\n    calibration: {{}}\n"
    ),
    "policy_name": (
        f"tvl:\n  module: m\npolicies:\n  - name: {_HUGE}\n    kind: other\n"
    ),
    "cvar_duplicate": (
        f"tvl:\n  module: m\ncvars:\n  - name: {_HUGE}\n    calibration: {{source: s}}\n"
        f"  - name: {_HUGE}\n    calibration: {{source: s}}\n"
    ),
    "cvar_shadows_tvar": (
        f"tvl:\n  module: m\ntvars:\n  - name: {_HUGE}\n    type: int\n"
        f"    domain: [1, 2]\ncvars:\n  - name: {_HUGE}\n    calibration: {{source: s}}\n"
    ),
    "policy_duplicate": (
        f"tvl:\n  module: m\npolicies:\n  - name: {_HUGE}\n    kind: policy\n"
        f"  - name: {_HUGE}\n    kind: policy\n"
    ),
    "objective_long_name_bad_direction": (
        f"objectives:\n  - name: {_HUGE}\n    direction: sideways\n"
    ),
    "objective_long_name_no_direction": f"objectives:\n  - name: {_HUGE}\n",
    "objective_long_lower_direction": (
        f"objectives:\n  - name: a\n    direction: {_HUGE_LOWER}\n"
    ),
    "objective_long_name_and_direction": (
        f"objectives:\n  - name: {_HUGE}\n    direction: {_HUGE_LOWER}\n"
    ),
    "promotion_adjust": f"promotion_policy:\n  adjust: {_HUGE}\n",
    "promotion_min_effect_name": (
        f"promotion_policy:\n  min_effect:\n    {_LONG_KEY}: -1\n"
    ),
    "tvar_int_range_bound": (
        f"tvl:\n  module: m\ntvars:\n  - name: t\n    type: int\n"
        f"    domain:\n      range: [{_HUGE}, 2]\n"
    ),
    "tvar_range_not_a_pair": (
        f"tvl:\n  module: m\ntvars:\n  - name: t\n    type: float\n"
        f"    domain:\n      range: [{_HUGE}, 1, 2]\n"
    ),
    "tvar_domain_mapping": (
        f"tvl:\n  module: m\ntvars:\n  - name: t\n    type: int\n"
        f"    domain:\n      {_LONG_KEY}: {_HUGE}\n"
    ),
    "tvar_domain_scalar": (
        f"tvl:\n  module: m\ntvars:\n  - name: t\n    type: int\n    domain: {_HUGE}\n"
    ),
    "tuple_component_name": (
        f"tvl:\n  module: m\ntvars:\n  - name: {_HUGE}\n    type: tuple\n"
        f"    domain:\n      components:\n        - 5\n"
    ),
    "tvar_registry_name": (
        f"tvl:\n  module: m\ntvars:\n  - name: t\n    type: enum\n"
        f"    domain:\n      registry: '{_HUGE}'\n"
    ),
    "yaml_alias_after_long_text": f"a: *{'q' * 5000}\n",
}
# Specs that are legitimately accepted without schema validation: the
# structural validator is the only layer that rejects an unknown constraint type.
_ECHO_ACCEPTED = {("constraint_type", False)}


@pytest.mark.timeout(60)
@pytest.mark.parametrize("name", sorted(_ECHO_SPECS))
@pytest.mark.parametrize("validate_schema", [True, False])
def test_echoed_spec_values_stay_bounded(tmp_path, name, validate_schema) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    body = _ECHO_SPECS[name]
    path = tmp_path / "s.tvl.yml"
    path.write_text(body)
    if (name, validate_schema) in _ECHO_ACCEPTED:
        load_tvl_spec(spec_path=path, validate_schema=validate_schema)
        return
    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    text = str(exc_info.value)
    assert len(text) < 1500, (name, len(text))
    # no single echoed value may carry the whole payload (any letter, any case)
    assert not re.search(r"([a-z])\1{299}", text.lower()), name


@pytest.mark.parametrize("validate_schema", [True, False])
@pytest.mark.parametrize(
    "constraints",
    [
        f"constraints:\n  structural:\n    - id: {_HUGE}\n      expr: params.x >= 0\n",
        f"constraints:\n  - id: {_HUGE}\n    rule: params.x >= 0\n",
    ],
    ids=["structural", "legacy_list"],
)
def test_runtime_constraint_messages_bound_the_id(
    tmp_path, constraints, validate_schema
) -> None:
    import warnings

    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text(
        "tvl:\n  module: m\n"
        "tvars:\n  - name: x\n    type: int\n    domain:\n      range: [0, 3]\n"
        + constraints
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    assert artifact.constraints
    for constraint in artifact.constraints:
        message = constraint.__tvl_constraint__["message"]
        assert "violated" in message
        assert len(message) < 200, len(message)


def test_yaml_syntax_error_keeps_problem_and_position(tmp_path) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text("tvars: [\n  a: b: c\n")
    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=path)
    text = str(exc_info.value)
    assert "expected" in text and "but got" in text, text
    assert "line 2, column 7" in text, text
    assert len(text) < 500


def test_domain_error_after_long_name_is_bounded_and_value_free(tmp_path) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text(
        f"tvl:\n  module: m\ntvars:\n  - name: {_HUGE}\n    type: int\n"
        "    domain:\n      range: [1.5, 3]\n"
    )
    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=path)
    text = str(exc_info.value)
    assert "invalid domain specification (ValueError)" in text, text
    assert "1.5" not in text, text
    assert len(text) < 500


@pytest.mark.parametrize("validate_schema", [True, False])
@pytest.mark.parametrize(
    "body",
    [
        "objectives:\n  - name: a\n    direction: [1]\n",
        "objectives:\n  a:\n    direction: {x: 1}\n",
        "constraints:\n  - type: [1]\n    rule: 'True'\n",
        "tvars:\n  - name: t\n    type: float\n    domain:\n"
        "      range: [2.0, 1.0]\n      resolution: 0.5\n",
        "configuration_space:\n  t:\n    type: float\n    range: [a, b]\n",
    ],
)
def test_malformed_spec_values_raise_validation_error(
    tmp_path, body, validate_schema
) -> None:
    """Unhashable / non-numeric spec values stay inside the error contract."""
    import warnings

    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text(body)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TVLValidationError):
            load_tvl_spec(spec_path=path, validate_schema=validate_schema)


@pytest.mark.timeout(10)
def test_evaluation_error_text_is_capped() -> None:
    # str(KeyError(key)) is the repr of the whole key: only the generic cap bounds it.
    check = compile_constraint_expression(f"params['{_HUGE}'] > 0", label="t")
    with pytest.raises(TVLValidationError) as info:
        check({}, {})
    text = str(info.value)
    assert "Failed to evaluate constraint" in text
    assert len(text) < 800, len(text)  # the 500-character cap plus the prefix


def test_yaml_error_keeps_position_after_long_problem_text(tmp_path) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    # The undefined alias name (the problem text) is 5000 characters, so the
    # position and the diagnosis both sit past any plain 500-character cut.
    path = tmp_path / "s.tvl.yml"
    path.write_text(f"a: *{'q' * 5000}\n")
    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=path)
    text = str(exc_info.value)
    assert "undefined alias" in text and "(line 1, column 4)" in text, text
    assert len(text) < 500, len(text)


def test_yaml_error_keeps_position_after_long_context(tmp_path) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    # A long source line precedes the error: the parser's snippet is long, the
    # diagnosis and the position must still be reported.
    path = tmp_path / "s.tvl.yml"
    path.write_text("a: [" + "x, " * 400 + "\nb: c\n")
    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=path)
    text = str(exc_info.value)
    assert "expected" in text and "(line 3, column 1)" in text, text
    assert len(text) < 500, len(text)


def _extends_spec(tmp_path, target: str):
    path = tmp_path / "child.tvl.yml"
    path.write_text(f"extends: {target}\n" + _BASE.format(extra=""), encoding="utf-8")
    return path


@pytest.mark.parametrize("validate_schema", [True, False])
def test_extends_with_embedded_nul_is_a_validation_error(
    tmp_path, validate_schema
) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "child.tvl.yml"
    path.write_text('extends: "a\\0b"\n' + _BASE.format(extra=""), encoding="utf-8")
    with pytest.raises(TVLValidationError, match="cannot be resolved") as info:
        load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    text = str(info.value)
    assert "\x00" not in text and "\\x00" in text, repr(text)


@pytest.mark.parametrize("validate_schema", [True, False])
@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="file permissions are not enforced for root",
)
def test_unreadable_extends_base_is_a_validation_error(
    tmp_path, validate_schema
) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    base = tmp_path / "base.tvl.yml"
    base.write_text("metadata: {}\n", encoding="utf-8")
    base.chmod(0)
    try:
        path = _extends_spec(tmp_path, "./base.tvl.yml")
        with pytest.raises(TVLValidationError, match="cannot be read"):
            load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    finally:
        base.chmod(0o600)


@pytest.mark.parametrize("validate_schema", [True, False])
def test_non_utf8_spec_bytes_are_a_validation_error(tmp_path, validate_schema) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_bytes(b"metadata:\n  note: \xff\xfe SECRET\n")
    with pytest.raises(TVLValidationError, match="not valid UTF-8") as info:
        load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    assert "SECRET" not in str(info.value)


@pytest.mark.parametrize("validate_schema", [True, False])
def test_non_utf8_extends_base_bytes_are_a_validation_error(
    tmp_path, validate_schema
) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    (tmp_path / "base.tvl.yml").write_bytes(b"metadata:\n  note: \xff SECRET\n")
    path = _extends_spec(tmp_path, "./base.tvl.yml")
    with pytest.raises(TVLValidationError, match="not valid UTF-8") as info:
        load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    assert "SECRET" not in str(info.value)


def test_short_escapes_control_characters() -> None:
    from traigent.tvl.spec_loader import _short

    shown = _short("a\0b\nc\r\td\x1b[0m")
    assert shown == "a\\x00b\\nc\\r\\td\\x1b[0m"
    assert _short("plain text") == "plain text"
    assert _short("é ü 日本") == "é ü 日本"
    clipped = _short("\n" * 500, 10)
    assert clipped == "\\n" * 10 + "..."


@pytest.mark.parametrize("validate_schema", [True, False])
@pytest.mark.parametrize(
    "body",
    [
        "configuration_space:\n  t:\n    type: float\n    range: [.nan, 1.0]\n",
        "configuration_space:\n  t:\n    type: float\n    range: [-.inf, .inf]\n",
        "configuration_space:\n  t:\n    type: float\n    range: [0, .inf]\n",
        "tvl:\n  module: m\ntvars:\n  - name: t\n    type: float\n"
        "    domain:\n      range: [.nan, 1.0]\n",
        "tvl:\n  module: m\ntvars:\n  - name: t\n    type: float\n"
        "    domain:\n      range: [-.inf, .inf]\n",
        "tvl:\n  module: m\ntvars:\n  - name: t\n    type: float\n"
        "    domain:\n      range: [0, 1" + "0" * 400 + "]\n",
    ],
    ids=[
        "legacy_nan",
        "legacy_inf_pair",
        "legacy_one_inf",
        "tvar_nan",
        "tvar_inf_pair",
        "tvar_overflowing_int",
    ],
)
def test_non_finite_range_bounds_are_rejected(tmp_path, body, validate_schema) -> None:
    import warnings

    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text(body)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TVLValidationError, match="finite numbers"):
            load_tvl_spec(spec_path=path, validate_schema=validate_schema)


@pytest.mark.parametrize("validate_schema", [True, False])
@pytest.mark.parametrize("bad", ["5", "[1]", "{a: 1}", "true"])
def test_legacy_non_string_parameter_type_is_a_validation_error(
    tmp_path, bad, validate_schema
) -> None:
    import warnings

    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text(f"configuration_space:\n  {_LONG_KEY}:\n    type: {bad}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TVLValidationError) as info:
            load_tvl_spec(spec_path=path, validate_schema=validate_schema)
    assert len(str(info.value)) < 1500


@pytest.mark.parametrize("validate_schema", [True, False])
@pytest.mark.parametrize("bad", ["0", "false"])
def test_legacy_falsy_non_string_type_with_values_is_rejected(
    tmp_path, bad, validate_schema
) -> None:
    import warnings

    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text(
        f"configuration_space:\n  p:\n    type: {bad}\n    values: [1, 2]\n"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TVLValidationError, match="type must be a string"):
            load_tvl_spec(spec_path=path, validate_schema=validate_schema)


def test_string_float_bound_is_a_bounded_validation_error(tmp_path) -> None:
    from traigent.tvl.models import parse_domain_spec
    from traigent.tvl.spec_loader import load_tvl_spec

    big = "x" * 6000
    with pytest.raises(ValueError) as info:
        parse_domain_spec("t", "float", {"range": [big, 1]})
    assert "finite numbers" in str(info.value)
    assert len(str(info.value)) < 400
    path = tmp_path / "s.tvl.yml"
    path.write_text(
        "tvl:\n  module: m\ntvars:\n  - name: t\n    type: float\n"
        f"    domain:\n      range: ['{big}', 1]\n"
    )
    with pytest.raises(TVLValidationError) as tv:
        load_tvl_spec(spec_path=path, validate_schema=False)
    assert len(str(tv.value)) < 600


def test_oversized_int_bound_does_not_leak_conversion_error() -> None:
    from traigent.tvl.models import parse_domain_spec

    with pytest.raises(ValueError, match="finite numbers") as info:
        parse_domain_spec("t", "float", {"range": [10**5000, 1]})
    assert len(str(info.value)) < 400
    with pytest.raises(ValueError, match="finite numbers") as info:
        parse_domain_spec("t", "float", {"range": [[1] * 100_000, 1]})
    assert len(str(info.value)) < 400


def test_own_help_text_keeps_real_newlines(tmp_path) -> None:
    import warnings

    from traigent.tvl.spec_loader import load_tvl_spec

    path = tmp_path / "s.tvl.yml"
    path.write_text("objectives:\n  - name: a\n    direction: null\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TVLValidationError) as info:
            load_tvl_spec(spec_path=path, validate_schema=False)
    text = str(info.value)
    assert "no declared orientation" in text
    assert "\n" in text
    assert "\\n" not in text


@pytest.mark.parametrize("variant", ["no_resolver", "empty_resolver"])
def test_registry_domain_name_is_bounded(tmp_path, variant) -> None:
    from traigent.tvl.spec_loader import load_tvl_spec

    class _Empty:
        def resolve(self, *args, **kwargs):
            return []

    path = tmp_path / "s.tvl.yml"
    path.write_text(
        "tvl:\n  module: m\ntvars:\n  - name: t\n    type: enum\n"
        f"    domain:\n      registry: '{_HUGE}'\n"
    )
    resolver = _Empty() if variant == "empty_resolver" else None
    with pytest.raises(TVLValidationError) as info:
        load_tvl_spec(spec_path=path, validate_schema=False, registry_resolver=resolver)
    assert len(str(info.value)) < 400


@pytest.mark.parametrize(
    "exc",
    [
        KeyError("a\x00b\x1b[31mc\u202ed"),
        OSError("a\x00b\x1b[31mc\u202ed"),
        ValueError("a\x00b\x1b[31mc\u202ed"),
    ],
    ids=["KeyError", "OSError", "ValueError"],
)
def test_exc_text_escapes_control_characters_from_third_party_text(exc) -> None:
    from traigent.tvl.spec_loader import _exc_text

    text = _exc_text(exc)
    for raw in ("\x00", "\x1b", "\u202e"):
        assert raw not in text
    assert "\\x00" in text and "\\x1b[31m" in text and "\\u202e" in text


def test_exc_text_escapes_newline_and_tab_unless_asked_and_caps_length() -> None:
    from traigent.tvl.spec_loader import _exc_text

    assert _exc_text(ValueError("a\n\tb")) == "a\\n\\tb"
    assert _exc_text(ValueError("a\n\tb"), keep_newlines=True) == "a\n\tb"
    assert len(_exc_text(ValueError("\x00" * 5000))) <= 503


def test_validator_plugin_exception_text_cannot_add_lines(monkeypatch) -> None:
    import sys
    import types

    from traigent.tvl import spec_loader

    class _Boom:
        def validate_structural_constraints(self, constraints, parameters):
            raise RuntimeError("bad\nINJ: forged line\tx")

    plugins = types.ModuleType("traigent_validation.plugins")
    plugins.get_validator = lambda name: _Boom()  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "traigent_validation", types.ModuleType("traigent_validation")
    )
    monkeypatch.setitem(sys.modules, "traigent_validation.plugins", plugins)
    monkeypatch.setattr(
        spec_loader,
        "_extract_structural_constraints_for_validation",
        lambda section: [object()],
    )
    with pytest.raises(TVLValidationError) as info:
        spec_loader._validate_structural_constraints_if_enabled(
            constraints_section={},
            configuration_space={},
            validate_constraints=True,
            validator_name="v",
        )
    text = str(info.value)
    assert text.endswith("failed: RuntimeError"), text
    assert "forged" not in text
    assert "\n" not in text and "\t" not in text


class _RaisingStr:
    def __str__(self) -> str:
        raise RuntimeError("no text")


def _structural_issue_error(monkeypatch, issues) -> str:
    import sys
    import types

    from traigent.tvl import spec_loader

    class _Returns:
        def validate_structural_constraints(self, constraints, parameters):
            return issues

    plugins = types.ModuleType("traigent_validation.plugins")
    plugins.get_validator = lambda name: _Returns()  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "traigent_validation", types.ModuleType("traigent_validation")
    )
    monkeypatch.setitem(sys.modules, "traigent_validation.plugins", plugins)
    monkeypatch.setattr(
        spec_loader,
        "_extract_structural_constraints_for_validation",
        lambda section: [object()],
    )
    with pytest.raises(TVLValidationError) as info:
        spec_loader._validate_structural_constraints_if_enabled(
            constraints_section={},
            configuration_space={},
            validate_constraints=True,
            validator_name="v",
        )
    return str(info.value)


def test_validator_plugin_issue_text_is_escaped(monkeypatch) -> None:
    text = _structural_issue_error(
        monkeypatch, ["bad\nINJ: forged\x1b[31m\u202e\tx", "second"]
    )
    assert "bad\\nINJ: forged\\x1b[31m\\u202e\\tx" in text
    assert "\x1b" not in text and "\u202e" not in text and "\t" not in text
    lines = text.splitlines()
    assert lines[0] == "Structural constraint validation failed:"
    assert lines[1].startswith("- bad\\n") and lines[2] == "- second"
    assert lines[3].startswith("Available parameters:")


def test_validator_plugin_issue_text_is_bounded(monkeypatch) -> None:
    text = _structural_issue_error(monkeypatch, ["x" * 100_000])
    assert len(text) < 1_000
    text = _structural_issue_error(monkeypatch, [f"issue {i}" for i in range(1000)])
    assert text.count("\n- ") == 20
    assert "... and 980 more" in text
    assert len(text) < 2_000


def test_validator_plugin_issue_with_raising_str_degrades(monkeypatch) -> None:
    text = _structural_issue_error(monkeypatch, [_RaisingStr(), "ok"])
    assert "- <unprintable issue>" in text and "- ok" in text


def test_validator_plugin_unsized_issue_stream_is_bounded(monkeypatch) -> None:
    import itertools

    text = _structural_issue_error(monkeypatch, (f"i{n}" for n in itertools.count()))
    assert "... and more" in text
    assert len(text) < 2_000


def test_validator_plugin_raising_issue_iterator_degrades(monkeypatch) -> None:
    def _issues():
        yield "first"
        raise RuntimeError("stream broke")

    text = _structural_issue_error(monkeypatch, _issues())
    assert "- first" in text and "- <unprintable issue>" in text


class _RaisingBool(list):
    def __bool__(self) -> bool:
        raise RuntimeError("no truth value")


class _NegativeLen(list):
    def __len__(self) -> int:
        return -1


def test_validator_plugin_issue_list_with_raising_bool_is_rejected(monkeypatch) -> None:
    text = _structural_issue_error(monkeypatch, _RaisingBool(["bad"]))
    assert "- bad" in text


def test_validator_plugin_issue_list_with_negative_len_is_rejected(monkeypatch) -> None:
    text = _structural_issue_error(monkeypatch, _NegativeLen(["bad"]))
    assert "- bad" in text


@pytest.mark.parametrize("result", [None, [], (n for n in ())])
def test_validator_plugin_result_without_issues_is_accepted(
    monkeypatch, result
) -> None:
    import sys
    import types

    from traigent.tvl import spec_loader

    class _Returns:
        def validate_structural_constraints(self, constraints, parameters):
            return result

    plugins = types.ModuleType("traigent_validation.plugins")
    plugins.get_validator = lambda name: _Returns()  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "traigent_validation", types.ModuleType("traigent_validation")
    )
    monkeypatch.setitem(sys.modules, "traigent_validation.plugins", plugins)
    monkeypatch.setattr(
        spec_loader,
        "_extract_structural_constraints_for_validation",
        lambda section: [object()],
    )
    spec_loader._validate_structural_constraints_if_enabled(
        constraints_section={},
        configuration_space={},
        validate_constraints=True,
        validator_name="v",
    )


def test_validator_plugin_non_empty_issue_generator_is_rejected(monkeypatch) -> None:
    text = _structural_issue_error(monkeypatch, (m for m in ("one", "two")))
    assert "- one" in text and "- two" in text


def test_yaml_error_text_escapes_spec_bytes() -> None:
    import yaml

    from traigent.tvl.spec_loader import _exc_text

    exc = yaml.YAMLError("a\x00b\x1b[31mc\u202ed")
    text = _exc_text(exc)
    assert "\x00" not in text and "\x1b" not in text and "\u202e" not in text


def test_validator_plugin_available_parameters_list_is_bounded(monkeypatch) -> None:
    import sys
    import types

    from traigent.tvl import spec_loader

    class _Returns:
        def validate_structural_constraints(self, constraints, parameters):
            return ["bad"]

    plugins = types.ModuleType("traigent_validation.plugins")
    plugins.get_validator = lambda name: _Returns()  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "traigent_validation", types.ModuleType("traigent_validation")
    )
    monkeypatch.setitem(sys.modules, "traigent_validation.plugins", plugins)
    monkeypatch.setattr(
        spec_loader,
        "_extract_structural_constraints_for_validation",
        lambda section: [object()],
    )
    space = {f"param_{i:05d}" + "x" * 500: [0] for i in range(3000)}
    with pytest.raises(TVLValidationError) as info:
        spec_loader._validate_structural_constraints_if_enabled(
            constraints_section={},
            configuration_space=space,
            validate_constraints=True,
            validator_name="v",
        )
    text = str(info.value)
    assert "... and 2950 more]" in text
    assert text.count("param_") == 50
    assert len(text) < 10_000


def test_validator_plugin_available_parameters_small_list_is_unchanged(
    monkeypatch,
) -> None:
    from traigent.tvl import spec_loader

    assert spec_loader._available_parameters_text({"b", "a"}) == "['a', 'b']"
