"""Unit tests for TVL options module."""

from pathlib import Path

import pytest

from traigent.tvl.options import TVLOptions


class TestTVLOptions:
    """Tests for TVLOptions class."""

    def test_basic_creation(self) -> None:
        """TVLOptions can be created with minimal args."""
        opts = TVLOptions(spec_path="test.tvl")
        assert opts.spec_path == "test.tvl"
        assert opts.validate_constraints is True
        assert opts.registry_resolver is None

    def test_all_options(self) -> None:
        """TVLOptions with all options specified."""
        opts = TVLOptions(
            spec_path="specs/my_spec.tvl",
            validate_constraints=False,
            apply_evaluation_set=False,
            apply_configuration_space=False,
            apply_objectives=False,
            apply_constraints=False,
            apply_budget=False,
        )

        assert opts.spec_path == "specs/my_spec.tvl"
        assert opts.validate_constraints is False
        assert opts.apply_evaluation_set is False
        assert opts.apply_configuration_space is False
        assert opts.apply_objectives is False
        assert opts.apply_constraints is False
        assert opts.apply_budget is False

    def test_path_coercion_from_string(self) -> None:
        """String path is preserved as string."""
        opts = TVLOptions(spec_path="path/to/spec.tvl")
        assert opts.spec_path == "path/to/spec.tvl"
        assert isinstance(opts.spec_path, str)

    def test_path_coercion_from_pathlib(self) -> None:
        """Pathlib Path requires string conversion before passing to TVLOptions."""
        # Pydantic requires string input; Path objects must be converted
        opts = TVLOptions(spec_path=str(Path("path/to/spec.tvl")))
        # The validator preserves string format
        assert isinstance(opts.spec_path, str)
        assert "spec.tvl" in opts.spec_path

    def test_extra_fields_forbidden(self) -> None:
        """Extra fields raise ValidationError."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TVLOptions(spec_path="test.tvl", unknown_field="value")  # type: ignore


class TestTVLOptionsNoEnvironment:
    """Multi-environment overlays are not canonical TVL; the option is gone."""

    def test_environment_option_rejected(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TVLOptions(spec_path="test.tvl", environment="dev")  # type: ignore[call-arg]


class TestTVLOptionsToKwargs:
    """Tests for TVLOptions.to_kwargs method."""

    def test_to_kwargs_basic(self) -> None:
        """to_kwargs returns loader kwargs."""
        opts = TVLOptions(spec_path="test.tvl")
        kwargs = opts.to_kwargs()

        assert kwargs["spec_path"] == "test.tvl"
        assert kwargs["validate_constraints"] is True
        assert kwargs["registry_resolver"] is None

    def test_to_kwargs_with_validate_constraints_false(self) -> None:
        """to_kwargs includes validate_constraints setting."""
        opts = TVLOptions(spec_path="test.tvl", validate_constraints=False)
        kwargs = opts.to_kwargs()

        assert kwargs["validate_constraints"] is False

    def test_to_kwargs_does_not_include_apply_flags(self) -> None:
        """to_kwargs only includes loader kwargs, not apply flags."""
        opts = TVLOptions(
            spec_path="test.tvl",
            apply_evaluation_set=False,
            apply_configuration_space=False,
        )
        kwargs = opts.to_kwargs()

        # Only loader-relevant kwargs
        assert set(kwargs.keys()) == {
            "spec_path",
            "validate_constraints",
            "registry_resolver",
        }
