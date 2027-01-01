"""Tests for SE-friendly parameter range classes.

Tests cover:
- Range, IntRange, LogRange, Choices construction and validation
- Error cases (invalid bounds, empty choices, etc.)
- to_config_value() output format
- get_default() behavior
- is_inline_param_definition() edge cases
- normalize_configuration_space() merging and precedence
"""

import pytest

from traigent.api.parameter_ranges import (
    Choices,
    IntRange,
    LogRange,
    ParameterRange,
    Range,
    TextDocument,
    is_float_range_config_dict,
    is_inline_param_definition,
    is_int_range_config_dict,
    is_parameter_range,
    is_parameter_range_config_dict,
    normalize_config_value,
    normalize_configuration_space,
    normalize_parameter_value,
)


class TestRange:
    """Tests for Range class."""

    def test_basic_range(self):
        """Test basic float range construction."""
        r = Range(0.0, 1.0)
        assert r.low == 0.0
        assert r.high == 1.0
        assert r.step is None
        assert r.log is False
        assert r.default is None

    def test_range_to_config_value_simple(self):
        """Test simple range converts to tuple."""
        r = Range(0.0, 1.0)
        assert r.to_config_value() == {"type": "float", "low": 0.0, "high": 1.0}

    def test_range_to_tuple(self):
        """Test to_tuple() method."""
        r = Range(0.5, 2.5)
        assert r.to_tuple() == (0.5, 2.5)

    def test_range_with_step(self):
        """Test range with step emits dict format."""
        r = Range(0.0, 1.0, step=0.1)
        config = r.to_config_value()
        assert isinstance(config, dict)
        assert config["type"] == "float"
        assert config["low"] == 0.0
        assert config["high"] == 1.0
        assert config["step"] == 0.1
        assert "log" not in config  # Not set when False

    def test_range_with_log(self):
        """Test range with log emits dict format."""
        r = Range(0.001, 1.0, log=True)
        config = r.to_config_value()
        assert isinstance(config, dict)
        assert config["type"] == "float"
        assert config["log"] is True

    def test_range_with_default(self):
        """Test range with default value."""
        r = Range(0.0, 1.0, default=0.5)
        assert r.default == 0.5
        assert r.get_default() == 0.5

    def test_range_validation_low_ge_high(self):
        """Test validation: low must be less than high."""
        with pytest.raises(ValueError, match="must be less than"):
            Range(1.0, 0.0)

    def test_range_validation_equal_bounds(self):
        """Test validation: equal bounds not allowed."""
        with pytest.raises(ValueError, match="must be less than"):
            Range(0.5, 0.5)

    def test_range_validation_negative_step(self):
        """Test validation: step must be positive."""
        with pytest.raises(ValueError, match="step must be positive"):
            Range(0.0, 1.0, step=-0.1)

    def test_range_validation_zero_step(self):
        """Test validation: step cannot be zero."""
        with pytest.raises(ValueError, match="step must be positive"):
            Range(0.0, 1.0, step=0.0)

    def test_range_log_requires_positive_low(self):
        """Test validation: log requires positive low bound."""
        with pytest.raises(ValueError, match="positive bounds"):
            Range(-1.0, 1.0, log=True)

    def test_range_log_requires_positive_zero(self):
        """Test validation: log requires low > 0, not just >= 0."""
        with pytest.raises(ValueError, match="positive bounds"):
            Range(0.0, 1.0, log=True)

    def test_range_log_and_step_forbidden(self):
        """Test validation: log and step cannot be combined (Optuna limitation)."""
        with pytest.raises(ValueError, match="Cannot use log=True with step"):
            Range(0.01, 1.0, step=0.1, log=True)

    def test_range_default_outside_bounds(self):
        """Test validation: default must be within bounds."""
        with pytest.raises(ValueError, match="outside range"):
            Range(0.0, 1.0, default=2.0)

    def test_range_default_at_bounds(self):
        """Test default at boundary values is valid."""
        r_low = Range(0.0, 1.0, default=0.0)
        assert r_low.default == 0.0
        r_high = Range(0.0, 1.0, default=1.0)
        assert r_high.default == 1.0

    def test_range_is_parameter_range(self):
        """Test Range is a ParameterRange."""
        r = Range(0.0, 1.0)
        assert isinstance(r, ParameterRange)
        assert is_parameter_range(r)

    def test_range_is_frozen(self):
        """Test Range is immutable."""
        r = Range(0.0, 1.0)
        with pytest.raises(AttributeError):
            r.low = 0.5  # type: ignore[misc]

    def test_range_config_type_guard(self):
        """Float range config values should narrow correctly at runtime."""
        simple = Range(0.0, 1.0).to_config_value()
        advanced = Range(0.0, 1.0, step=0.1).to_config_value()

        assert is_float_range_config_dict(simple)
        assert is_float_range_config_dict(advanced)
        assert not is_float_range_config_dict((0.0, 1.0))

    def test_range_non_dividing_step_warns_unreachable_high(self):
        """Range(0, 1.0, step=0.4): step 0.4 does not divide span 1.0 — warns.

        Grid lands at 0.0, 0.4, 0.8 and the declared high 1.0 is effectively
        unreachable (probability ~0 via uniform(0,1) clamped at 1.0).
        This test would FAIL on pre-fix code that had no divisibility check.
        """
        with pytest.warns(UserWarning, match="does not evenly divide span"):
            Range(0.0, 1.0, step=0.4)

    def test_range_non_dividing_step_warns_overshot_high(self):
        """Range(0, 1.1, step=0.4): step 0.4 does not divide span 1.1 — warns.

        Grid lands at 0.0, 0.4, 0.8; the next cell 1.2 overshoots high 1.1
        and the clamp folds all draws in [1.05, 1.1] onto 1.1 with skewed
        probability.  This test would FAIL on pre-fix code.
        """
        with pytest.warns(UserWarning, match="does not evenly divide span"):
            Range(0.0, 1.1, step=0.4)

    def test_range_dividing_step_no_warning(self):
        """Range(0, 1.0, step=0.5): step 0.5 divides span 1.0 exactly — no warn."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Should NOT raise; step 0.5 divides span [0.0, 1.0] evenly (2 intervals).
            r = Range(0.0, 1.0, step=0.5)
        assert r.step == 0.5

    def test_range_non_dividing_step_warning_message_names_bounds(self):
        """Warning message for non-dividing step names the low, high, and step."""
        with pytest.warns(UserWarning, match=r"\[0\.0, 1\.0\]"):
            Range(0.0, 1.0, step=0.4)


class TestIntRange:
    """Tests for IntRange class."""

    def test_basic_int_range(self):
        """Test basic integer range construction."""
        r = IntRange(100, 4096)
        assert r.low == 100
        assert r.high == 4096
        assert r.step is None
        assert r.log is False

    def test_int_range_to_config_value_simple(self):
        """A step-less int range is discrete with step 1 (#3212)."""
        r = IntRange(1, 10)
        assert r.to_config_value() == {
            "type": "int",
            "low": 1,
            "high": 10,
            "step": 1,
        }

    def test_int_range_to_tuple(self):
        """Test to_tuple() method."""
        r = IntRange(100, 200)
        assert r.to_tuple() == (100, 200)

    def test_int_range_with_step(self):
        """Test int range with step emits dict format."""
        r = IntRange(0, 100, step=10)
        config = r.to_config_value()
        assert isinstance(config, dict)
        assert config["type"] == "int"
        assert config["step"] == 10

    def test_int_range_with_log(self):
        """Test int range with log emits dict format."""
        r = IntRange(1, 1000, log=True)
        config = r.to_config_value()
        assert isinstance(config, dict)
        assert config["log"] is True

    def test_int_range_config_type_guard(self):
        """Int range config values should narrow correctly at runtime."""
        simple = IntRange(1, 10).to_config_value()
        advanced = IntRange(1, 10, step=1).to_config_value()

        bare_tuple = (1, 10)  # user-supplied bare tuple stays a tuple

        assert is_int_range_config_dict(simple)
        assert is_int_range_config_dict(advanced)
        assert not is_int_range_config_dict(bare_tuple)

    def test_int_range_type_validation_float_low(self):
        """Test validation: bounds must be integers."""
        with pytest.raises(TypeError, match="must be integers"):
            IntRange(1.5, 10)  # type: ignore[arg-type]

    def test_int_range_type_validation_float_high(self):
        """Test validation: high must be integer."""
        with pytest.raises(TypeError, match="must be integers"):
            IntRange(1, 10.5)  # type: ignore[arg-type]

    def test_int_range_validation_low_ge_high(self):
        """Test validation: low must be less than high."""
        with pytest.raises(ValueError, match="must be less than"):
            IntRange(10, 5)

    def test_int_range_log_and_step_forbidden(self):
        """Test validation: log and step cannot be combined."""
        with pytest.raises(ValueError, match="Cannot use log=True with step"):
            IntRange(1, 100, step=10, log=True)

    def test_int_range_step_must_be_positive(self):
        """Test validation: step must be positive."""
        with pytest.raises(ValueError, match="step must be positive"):
            IntRange(1, 100, step=0)
        with pytest.raises(ValueError, match="step must be positive"):
            IntRange(1, 100, step=-5)

    def test_int_range_log_requires_positive_low(self):
        """Test validation: log=True requires positive low bound."""
        with pytest.raises(ValueError, match="log=True requires positive bounds"):
            IntRange(0, 100, log=True)
        with pytest.raises(ValueError, match="log=True requires positive bounds"):
            IntRange(-5, 100, log=True)

    def test_int_range_with_default(self):
        """Test int range with default value."""
        r = IntRange(1, 100, default=50)
        assert r.default == 50
        assert r.get_default() == 50

    def test_int_range_default_outside_range(self):
        """Test validation: default must be within range."""
        with pytest.raises(ValueError, match="default.*outside range"):
            IntRange(1, 100, default=0)
        with pytest.raises(ValueError, match="default.*outside range"):
            IntRange(1, 100, default=101)


class TestLogRange:
    """Tests for LogRange class."""

    def test_basic_log_range(self):
        """Test basic log range construction."""
        r = LogRange(1e-5, 1e-1)
        assert r.low == 1e-5
        assert r.high == 1e-1
        assert r.default is None

    def test_log_range_to_config_value(self):
        """Test log range always emits dict with log=True."""
        r = LogRange(0.001, 10.0)
        config = r.to_config_value()
        assert isinstance(config, dict)
        assert config["type"] == "float"
        assert config["low"] == 0.001
        assert config["high"] == 10.0
        assert config["log"] is True

    def test_log_range_to_tuple(self):
        """Test to_tuple() method (loses log info)."""
        r = LogRange(0.01, 1.0)
        assert r.to_tuple() == (0.01, 1.0)

    def test_log_range_validation_zero_low(self):
        """Test validation: low must be positive."""
        with pytest.raises(ValueError, match="positive bounds"):
            LogRange(0.0, 1.0)

    def test_log_range_validation_negative_low(self):
        """Test validation: low must be positive."""
        with pytest.raises(ValueError, match="positive bounds"):
            LogRange(-0.1, 1.0)

    def test_log_range_validation_negative_high(self):
        """Test validation: high must be positive."""
        with pytest.raises(ValueError, match="positive bounds"):
            LogRange(0.1, -1.0)

    def test_log_range_validation_low_ge_high(self):
        """Test validation: low must be less than high."""
        with pytest.raises(ValueError, match="must be less than"):
            LogRange(1.0, 0.1)

    def test_log_range_with_default(self):
        """Test log range with default value."""
        r = LogRange(0.001, 1.0, default=0.01)
        assert r.default == 0.01
        assert r.get_default() == 0.01

    def test_log_range_default_outside_range(self):
        """Test validation: default must be within range."""
        with pytest.raises(ValueError, match="default.*outside range"):
            LogRange(0.001, 1.0, default=0.0001)
        with pytest.raises(ValueError, match="default.*outside range"):
            LogRange(0.001, 1.0, default=10.0)


class TestChoices:
    """Tests for Choices class."""

    def test_basic_choices(self):
        """Test basic choices construction."""
        c = Choices(["gpt-4", "gpt-3.5"])
        assert c.to_list() == ["gpt-4", "gpt-3.5"]
        assert len(c) == 2

    def test_choices_to_config_value(self):
        """Test choices converts to list."""
        c = Choices(["a", "b", "c"])
        assert c.to_config_value() == ["a", "b", "c"]

    def test_parameter_range_config_dict_guard_excludes_choices(self):
        """Generic config guard should not classify choice lists as dict values."""
        config = Choices(["a", "b", "c"]).to_config_value()
        assert not is_parameter_range_config_dict(config)

    def test_choices_to_list(self):
        """Test to_list() method."""
        c = Choices([1, 2, 3])
        assert c.to_list() == [1, 2, 3]

    def test_choices_contains(self):
        """Test __contains__ method."""
        c = Choices(["a", "b", "c"])
        assert "a" in c
        assert "d" not in c

    def test_choices_iteration(self):
        """Test __iter__ method."""
        c = Choices([1, 2, 3])
        assert list(c) == [1, 2, 3]

    def test_choices_with_default(self):
        """Test choices with default value."""
        c = Choices(["a", "b", "c"], default="b")
        assert c.default == "b"
        assert c.get_default() == "b"

    def test_choices_empty_raises(self):
        """Test validation: choices must have at least one value."""
        with pytest.raises(ValueError, match="at least one value"):
            Choices([])

    def test_choices_string_raises(self):
        """Test validation: string is not valid (common mistake)."""
        with pytest.raises(TypeError, match="must be a list or tuple, not str"):
            Choices("abc")  # type: ignore[arg-type]

    def test_choices_bytes_raises(self):
        """Test validation: bytes is not valid."""
        with pytest.raises(TypeError, match="must be a list or tuple, not str/bytes"):
            Choices(b"abc")  # type: ignore[arg-type]

    def test_choices_invalid_default(self):
        """Test validation: default must be in choices."""
        with pytest.raises(ValueError, match="not in choices"):
            Choices(["a", "b"], default="c")

    def test_choices_with_booleans(self):
        """Test choices with boolean values."""
        c = Choices([True, False], default=True)
        assert c.to_list() == [True, False]
        assert c.default is True

    def test_choices_with_numbers(self):
        """Test choices with numeric values."""
        c = Choices([0.1, 0.5, 0.9])
        assert c.to_list() == [0.1, 0.5, 0.9]

    def test_choices_tuple_input(self):
        """Test choices accepts tuple input."""
        c = Choices(("a", "b", "c"))
        assert c.to_list() == ["a", "b", "c"]

    def test_choices_values_immutable(self):
        """Test choices values are converted to tuple (immutable)."""
        c = Choices(["a", "b"])
        assert isinstance(c.values, tuple)

    # Type enforcement tests (D-2 fix)
    def test_choices_mixed_types_raises(self):
        """Test validation: mixed types raise TypeError by default."""
        with pytest.raises(TypeError, match="consistent types"):
            Choices(["string", 123])  # str and int mixed

    def test_choices_mixed_str_bool_raises(self):
        """Test validation: mixing str and bool raises."""
        with pytest.raises(TypeError, match="consistent types"):
            Choices(["yes", True, "no", False])

    def test_choices_mixed_int_bool_raises(self):
        """Test validation: mixing int and bool raises (bool is subclass of int)."""
        with pytest.raises(TypeError, match="consistent types"):
            Choices([0, 1, True, False])

    def test_choices_int_float_allowed(self):
        """Test validation: int and float can coexist (both numeric)."""
        c = Choices([1, 2.5, 3, 4.0])  # Should not raise
        assert len(c) == 4

    def test_choices_none_with_type_allowed(self):
        """Test validation: None can coexist with any type."""
        c = Choices([None, "default", "option"])  # Should not raise
        assert None in c
        assert "default" in c

    def test_choices_all_none_allowed(self):
        """Test validation: all None values allowed."""
        c = Choices([None, None])
        assert len(c) == 2

    def test_choices_enforce_type_false(self):
        """Test enforce_type=False allows mixed types."""
        c = Choices(["string", 123, True], enforce_type=False)
        assert len(c) == 3
        assert "string" in c
        assert 123 in c
        assert True in c

    def test_choices_single_value_no_validation(self):
        """Test single value doesn't trigger type validation."""
        c = Choices([42])  # Single value, no type comparison needed
        assert len(c) == 1


class TestTextDocument:
    """Tests for trainable text-document sugar."""

    def test_text_document_behaves_like_single_string_choice(self):
        doc = TextDocument("base skill", name="doc")

        assert isinstance(doc, Choices)
        assert doc.values == ("base skill",)
        assert doc.to_config_value() == ["base skill"]
        assert normalize_config_value(doc) == ["base skill"]
        assert is_parameter_range(doc)
        assert doc.get_default() is None

    def test_text_document_has_no_dead_trainable_flag(self):
        """Regression for issue #2098: `trainable` had zero consumers and was
        removed; consumers detect a text-document parameter via isinstance."""
        doc = TextDocument("base skill", name="doc")

        assert not hasattr(doc, "trainable")

    def test_text_document_auto_naming(self):
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        doc = TextDocument("base skill")

        returned_param = _process_param_entry("skill_doc", doc, result, defaults)

        assert returned_param is not None
        assert returned_param.name == "skill_doc"
        assert result["skill_doc"] == ["base skill"]


class TestIsParameterRange:
    """Tests for is_parameter_range function."""

    def test_range_is_parameter_range(self):
        assert is_parameter_range(Range(0.0, 1.0))

    def test_int_range_is_parameter_range(self):
        assert is_parameter_range(IntRange(1, 10))

    def test_log_range_is_parameter_range(self):
        assert is_parameter_range(LogRange(0.01, 1.0))

    def test_choices_is_parameter_range(self):
        assert is_parameter_range(Choices(["a", "b"]))

    def test_tuple_is_not_parameter_range(self):
        assert not is_parameter_range((0.0, 1.0))

    def test_list_is_not_parameter_range(self):
        assert not is_parameter_range(["a", "b"])

    def test_dict_is_not_parameter_range(self):
        assert not is_parameter_range({"type": "float", "low": 0, "high": 1})

    def test_none_is_not_parameter_range(self):
        assert not is_parameter_range(None)

    def test_string_is_not_parameter_range(self):
        assert not is_parameter_range("test")


class TestIsInlineParamDefinition:
    """Tests for is_inline_param_definition function."""

    def test_range_is_inline_param(self):
        assert is_inline_param_definition(Range(0.0, 1.0))

    def test_int_range_is_inline_param(self):
        assert is_inline_param_definition(IntRange(1, 10))

    def test_choices_is_inline_param(self):
        assert is_inline_param_definition(Choices(["a", "b"]))

    def test_tuple_two_floats_is_inline_param(self):
        assert is_inline_param_definition((0.0, 1.0))

    def test_tuple_two_ints_is_inline_param(self):
        assert is_inline_param_definition((1, 100))

    def test_tuple_mixed_numeric_is_inline_param(self):
        assert is_inline_param_definition((1, 10.5))

    def test_non_empty_list_is_not_inline_param(self):
        # Lists are NOT treated as inline params to catch typos like `objectivs=[...]`
        # Users should use Choices([...]) for categorical parameters
        assert not is_inline_param_definition(["a", "b"])

    def test_list_of_numbers_is_not_inline_param(self):
        # Lists are NOT treated as inline params to catch typos
        assert not is_inline_param_definition([1, 2, 3])

    def test_empty_list_is_not_inline_param(self):
        assert not is_inline_param_definition([])

    def test_tuple_wrong_length_is_not_inline_param(self):
        assert not is_inline_param_definition((1, 2, 3))
        assert not is_inline_param_definition((1,))

    def test_tuple_non_numeric_is_not_inline_param(self):
        assert not is_inline_param_definition(("a", "b"))

    def test_string_is_not_inline_param(self):
        assert not is_inline_param_definition("test")

    def test_int_is_not_inline_param(self):
        assert not is_inline_param_definition(42)

    def test_none_is_not_inline_param(self):
        assert not is_inline_param_definition(None)

    def test_dict_is_not_inline_param(self):
        # Dicts are NOT inline params - they could be typos for other args
        assert not is_inline_param_definition({"type": "float"})


class TestNormalizeConfigValue:
    """Tests for normalize_config_value function."""

    def test_normalize_range(self):
        result = normalize_config_value(Range(0.0, 1.0))
        assert result == {"type": "float", "low": 0.0, "high": 1.0}

    def test_normalize_range_with_log(self):
        result = normalize_config_value(Range(0.01, 1.0, log=True))
        assert isinstance(result, dict)
        assert result["log"] is True

    def test_normalize_int_range(self):
        result = normalize_config_value(IntRange(1, 10))
        assert result == {"type": "int", "low": 1, "high": 10, "step": 1}

    def test_normalize_log_range(self):
        result = normalize_config_value(LogRange(0.01, 1.0))
        assert isinstance(result, dict)
        assert result["log"] is True

    def test_normalize_choices(self):
        result = normalize_config_value(Choices(["a", "b"]))
        assert result == ["a", "b"]

    def test_normalize_legacy_tuple(self):
        result = normalize_config_value((0.0, 1.0))
        assert result == (0.0, 1.0)

    def test_normalize_legacy_list(self):
        result = normalize_config_value(["a", "b"])
        assert result == ["a", "b"]

    def test_normalize_parameter_value_alias(self):
        result = normalize_parameter_value(Range(0.0, 1.0))
        assert result == {"type": "float", "low": 0.0, "high": 1.0}


class TestNormalizeConfigurationSpace:
    """Tests for normalize_configuration_space function."""

    def test_normalize_empty(self):
        result, defaults = normalize_configuration_space(None)
        assert result == {}
        assert defaults == {}

    def test_normalize_with_range(self):
        result, defaults = normalize_configuration_space(
            {
                "temperature": Range(0.0, 2.0),
            }
        )
        assert result["temperature"] == {"type": "float", "low": 0.0, "high": 2.0}
        assert defaults == {}

    def test_normalize_with_choices(self):
        result, defaults = normalize_configuration_space(
            {
                "model": Choices(["gpt-4", "gpt-3.5"]),
            }
        )
        assert result["model"] == ["gpt-4", "gpt-3.5"]

    def test_normalize_with_defaults(self):
        result, defaults = normalize_configuration_space(
            {
                "temperature": Range(0.0, 2.0, default=0.7),
                "model": Choices(["gpt-4", "gpt-3.5"], default="gpt-4"),
            }
        )
        assert defaults["temperature"] == 0.7
        assert defaults["model"] == "gpt-4"

    def test_normalize_mixed_syntax(self):
        """Test mixed old and new syntax."""
        result, defaults = normalize_configuration_space(
            {
                "temperature": (0.0, 1.0),  # Old syntax
                "model": Choices(["gpt-4"]),  # New syntax
                "max_tokens": [100, 500, 1000],  # Old syntax
            }
        )
        assert result["temperature"] == (0.0, 1.0)
        assert result["model"] == ["gpt-4"]
        assert result["max_tokens"] == [100, 500, 1000]

    def test_inline_overrides_config_space(self):
        """Test inline params override config_space entries."""
        result, defaults = normalize_configuration_space(
            config_space={"temp": (0.0, 1.0)},
            inline_params={"temp": Range(0.0, 2.0)},
        )
        assert result["temp"] == {"type": "float", "low": 0.0, "high": 2.0}

    def test_inline_merges_with_config_space(self):
        """Test inline params merge with config_space."""
        result, defaults = normalize_configuration_space(
            config_space={"model": ["gpt-4"]},
            inline_params={"temperature": Range(0.0, 1.0)},
        )
        assert "model" in result
        assert "temperature" in result

    def test_inline_only(self):
        """Test with only inline params."""
        result, defaults = normalize_configuration_space(
            config_space=None,
            inline_params={"temperature": Range(0.0, 1.0)},
        )
        assert result["temperature"] == {"type": "float", "low": 0.0, "high": 1.0}

    def test_inline_defaults_override(self):
        """Test inline param defaults override config_space defaults."""
        result, defaults = normalize_configuration_space(
            config_space={"temp": Range(0.0, 1.0, default=0.5)},
            inline_params={"temp": Range(0.0, 2.0, default=1.0)},
        )
        assert defaults["temp"] == 1.0


class TestParameterRangeImmutability:
    """Tests to verify parameter range objects are immutable."""

    def test_range_frozen(self):
        r = Range(0.0, 1.0)
        with pytest.raises(AttributeError):
            r.low = 0.5  # type: ignore[misc]

    def test_int_range_frozen(self):
        r = IntRange(1, 10)
        with pytest.raises(AttributeError):
            r.high = 20  # type: ignore[misc]

    def test_log_range_frozen(self):
        r = LogRange(0.01, 1.0)
        with pytest.raises(AttributeError):
            r.default = 0.1  # type: ignore[misc]

    def test_choices_frozen(self):
        c = Choices(["a", "b"])
        with pytest.raises(AttributeError):
            c.default = "a"  # type: ignore[misc]


class TestAutoNamingFromKwargs:
    """Tests for D-1: Auto-naming parameters from decorator kwargs."""

    def test_range_name_auto_assigned(self):
        """Test Range without name gets name from kwarg key."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        r = Range(0.0, 1.0)  # No name set
        assert r.name is None

        # Process entry - simulates what happens in normalize_configuration_space
        returned_param = _process_param_entry("temperature", r, result, defaults)

        # The returned param should have the name auto-assigned
        assert returned_param is not None
        assert returned_param.name == "temperature"
        assert result["temperature"] == {"type": "float", "low": 0.0, "high": 1.0}

    def test_int_range_name_auto_assigned(self):
        """Test IntRange without name gets name from kwarg key."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        r = IntRange(100, 4096)  # No name set
        assert r.name is None

        returned_param = _process_param_entry("max_tokens", r, result, defaults)

        assert returned_param is not None
        assert returned_param.name == "max_tokens"

    def test_choices_name_auto_assigned(self):
        """Test Choices without name gets name from kwarg key."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        c = Choices(["gpt-4", "gpt-3.5"])  # No name set
        assert c.name is None

        returned_param = _process_param_entry("model", c, result, defaults)

        assert returned_param is not None
        assert returned_param.name == "model"

    def test_log_range_name_auto_assigned(self):
        """Test LogRange without name gets name from kwarg key."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        r = LogRange(1e-5, 1e-1)  # No name set
        assert r.name is None

        returned_param = _process_param_entry("learning_rate", r, result, defaults)

        assert returned_param is not None
        assert returned_param.name == "learning_rate"

    def test_explicit_name_not_overwritten(self):
        """Test explicit name is preserved, not overwritten by kwarg key."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        r = Range(0.0, 1.0, name="temp")  # Explicit name set
        assert r.name == "temp"

        returned_param = _process_param_entry("temperature", r, result, defaults)

        # Explicit name should be preserved
        assert returned_param is not None
        assert returned_param.name == "temp"

    def test_auto_naming_preserves_other_attributes(self):
        """Test auto-naming doesn't affect other attributes."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}
        r = Range(0.0, 2.0, default=0.7, step=0.1, unit="ratio")

        returned_param = _process_param_entry("temp", r, result, defaults)

        assert returned_param is not None
        assert isinstance(returned_param, Range)
        assert returned_param.name == "temp"
        assert returned_param.low == 0.0
        assert returned_param.high == 2.0
        assert returned_param.default == 0.7
        assert returned_param.step == 0.1
        assert returned_param.unit == "ratio"

    def test_non_parameter_range_returns_none(self):
        """Test non-ParameterRange values return None."""
        from traigent.api.parameter_ranges import _process_param_entry

        result: dict = {}
        defaults: dict = {}

        # Tuple (legacy syntax)
        returned = _process_param_entry("temp", (0.0, 1.0), result, defaults)
        assert returned is None
        assert result["temp"] == (0.0, 1.0)

        # List (legacy syntax)
        result.clear()
        returned = _process_param_entry("model", ["a", "b"], result, defaults)
        assert returned is None
        assert result["model"] == ["a", "b"]


class TestChoicesModelFallback:
    """Fallback model table must not ship retired/404-ing IDs (#1932)."""

    @pytest.fixture(autouse=True)
    def _clear_model_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Ensure TRAIGENT_MODELS_* env overrides don't mask the fallback table.
        for provider in ("OPENAI", "DEFAULT"):
            for tier in ("FAST", "BALANCED", "QUALITY"):
                monkeypatch.delenv(f"TRAIGENT_MODELS_{provider}_{tier}", raising=False)

    def test_openai_quality_fallback_excludes_retired_o1_preview(self) -> None:
        models = Choices.model(provider="openai", tier="quality").to_list()
        assert "o1-preview" not in models, (
            "retired o1-preview must not be in the runtime fallback (#1932)"
        )
        assert models, "quality fallback must not be empty"

    @pytest.mark.parametrize("tier", ["fast", "balanced", "quality"])
    def test_openai_fallback_ids_are_in_shipped_snapshot(self, tier: str) -> None:
        # Every OpenAI fallback ID must exist in the shipped known-models
        # snapshot the SDK validates against, so it will not 404.
        from traigent.providers.validation import _KNOWN_MODELS

        snapshot = _KNOWN_MODELS["openai"]
        models = Choices.model(provider="openai", tier=tier).to_list()
        unknown = [m for m in models if m not in snapshot]
        assert not unknown, (
            f"OpenAI {tier} fallback ships IDs absent from the model "
            f"snapshot: {unknown}"
        )

    def test_no_openai_tier_returns_o1_preview(self) -> None:
        for tier in ("fast", "balanced", "quality"):
            models = Choices.model(provider="openai", tier=tier).to_list()
            assert "o1-preview" not in models


class TestChoicesModelUnknownProvider:
    """Unknown providers get no default, never an OpenAI model (#2650)."""

    def test_unknown_provider_raises_instead_of_openai_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRAIGENT_MODELS_ACME_BALANCED", raising=False)
        with pytest.raises(ValueError, match="TRAIGENT_MODELS_ACME_BALANCED"):
            Choices.model(provider="acme", tier="balanced")

    def test_unknown_provider_honours_env_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRAIGENT_MODELS_ACME_BALANCED", "acme-1")
        assert Choices.model(provider="acme").to_list() == ["acme-1"]


def test_int_range_accepts_numpy_integer_step() -> None:
    np = pytest.importorskip("numpy")
    assert IntRange(0, 10, step=np.int64(2)).step == 2
    with pytest.raises(ValueError):
        IntRange(0, 10, step=float("nan"))
    with pytest.raises(ValueError):
        IntRange(0, 10, step=float("inf"))


def test_numpy_int_step_becomes_python_int_and_passes_config_validation() -> None:
    np = pytest.importorskip("numpy")
    from traigent.utils.validation import validate_config_space

    r = IntRange(0, 10, step=np.int64(2))
    assert type(r.step) is int
    value = r.to_config_value()
    assert type(value["step"]) is int
    validate_config_space({"batch": value})
    # integral float steps are normalised too
    assert type(IntRange(0, 10, step=np.float64(2.0)).step) is int


class TestIntRangeUnevenStepWarning:
    """IntRange warns like Range when step does not divide the span."""

    def test_uneven_step_warns(self) -> None:
        with pytest.warns(UserWarning, match="does not evenly divide span"):
            IntRange(100, 4096, step=16)

    def test_dividing_step_does_not_warn(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            IntRange(100, 4084, step=16)
            IntRange(0, 10)
            IntRange(1, 3, step=1)

    def test_shipped_max_tokens_presets_do_not_warn(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for task in ("short", "medium", "long"):
                IntRange.max_tokens(task=task)

    def test_step_equal_to_span_does_not_warn(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            IntRange(0, 10, step=10)
        with pytest.warns(UserWarning, match="does not evenly divide span"):
            IntRange(0, 11, step=10)


class TestIntRangePresetsSmallArguments:
    """Presets accept their smallest legal argument; bad ones name the argument."""

    def test_few_shot_count_small_max_clamps_default(self) -> None:
        r = IntRange.few_shot_count(max_examples=2)
        assert (r.low, r.high, r.default) == (0, 2, 2)

    def test_few_shot_count_smallest_legal_max(self) -> None:
        r = IntRange.few_shot_count(max_examples=1)
        assert (r.low, r.high, r.default) == (0, 1, 1)

    def test_few_shot_count_default_unchanged_when_in_range(self) -> None:
        assert IntRange.few_shot_count().default == 3

    def test_few_shot_count_zero_names_argument(self) -> None:
        with pytest.raises(ValueError, match="max_examples"):
            IntRange.few_shot_count(max_examples=0)

    def test_k_retrieval_small_max_clamps_default(self) -> None:
        r = IntRange.k_retrieval(max_k=2)
        assert (r.low, r.high, r.default) == (1, 2, 2)

    def test_k_retrieval_one_names_argument(self) -> None:
        with pytest.raises(ValueError, match="max_k"):
            IntRange.k_retrieval(max_k=1)

    def test_batch_size_small_max_clamps_default(self) -> None:
        r = IntRange.batch_size(max_size=8)
        assert (r.low, r.high, r.default) == (1, 8, 8)

    def test_batch_size_explicit_default_out_of_range_names_argument(self) -> None:
        with pytest.raises(ValueError, match="default"):
            IntRange.batch_size(max_size=8, default=100)

    def test_batch_size_min_above_default_clamps_up(self) -> None:
        r = IntRange.batch_size(min_size=32, max_size=64)
        assert r.default == 32
